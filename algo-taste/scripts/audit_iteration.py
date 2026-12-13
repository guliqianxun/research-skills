#!/usr/bin/env python3
"""Deterministic Comparator-boundary & AST Patch-Tax auditor for algorithm/ML iterations.

Zero third-party dependencies. Computes from git state + Python AST:
1. Yardstick Integrity: detects whether trusted evaluation files (`Challenge`) and
   candidate implementation files (`Solution`) were mutated in the same iteration.
2. Patch-Tax Ledger: computes net LOC, hyperparameter/knob delta, control-flow branch
   delta, newly injected magic numeric literals, and downstream symptom-patching ops.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass, field
import fnmatch
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Iterable

CHALLENGE_DIR_NAMES = {
    "eval", "evals", "evaluation", "benchmark", "benchmarks",
    "metric", "metrics", "splits", "comparator", "challenge",
}

CHALLENGE_FILE_GLOBS = (
    "*eval*.py", "*metric*.py", "*benchmark*.py", "*_skill.py", "*showcase*.py",
    "Challenge.lean", "Challenge/*.lean", "Statement.lean", "EndStatement.lean",
    "comparator*.json",
)

TEST_DIR_NAMES = {"test", "tests"}
TEST_FILE_GLOBS = (
    "test_*.py", "*_test.py", "*_test.go", "*_test.rs", "*.spec.ts", "*.test.ts", "conftest.py",
)

DOC_DIR_NAMES = {"docs", "doc", "paper", "papers", "figures"}
DOC_GLOBS = (
    "*.md", "*.rst", "*.txt", "*.docx", "*.pdf", "*.tex", "*.drawio",
    "*.png", "*.jpg", "*.gif", "*.zip",
    "LICENSE*", "NOTICE*", ".gitignore", ".editorconfig",
)

CODE_EXTS = {
    ".py", ".cpp", ".cc", ".cxx", ".cu", ".c", ".h", ".hpp",
    ".rs", ".go", ".ts", ".tsx", ".js", ".jsx", ".lean", ".jl",
}

BENIGN_INTS = set(range(-16, 17)) | {
    20, 24, 30, 32, 48, 50, 60, 64, 90, 96, 100, 120, 128, 180,
    200, 255, 256, 360, 384, 500, 512, 768, 1000, 1024, 2048, 3600, 4096,
}

BENIGN_FLOATS = {-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 10.0, 100.0}

SYMPTOM_CALL_NAMES = {
    "clamp", "clamp_", "clamp_min", "clamp_max", "clip",
    "nan_to_num", "nan_to_num_", "where", "heaviside",
    "gaussian_filter", "median_filter", "uniform_filter",
}

CONFIG_CLASS_SUFFIXES = ("Config", "Args", "Params", "HParams", "Options", "Settings")


def is_benign_number(val: int | float) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, int):
        return val in BENIGN_INTS
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return False
        if val in BENIGN_FLOATS:
            return True
        if val > 0:
            log10 = math.log10(val)
            if abs(log10 - round(log10)) < 1e-9 and -12 <= round(log10) <= 9:
                return True
        return False
    return True


def classify_path(rel_posix: str, extra_challenge_globs: Iterable[str] = ()) -> str:
    p = PurePosixPath(rel_posix)
    parts_lower = [part.lower() for part in p.parts[:-1]]
    name = p.name

    for pat in extra_challenge_globs:
        if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat):
            return "challenge"
    if any(part in DOC_DIR_NAMES for part in parts_lower):
        return "docs"
    for pat in DOC_GLOBS:
        if fnmatch.fnmatch(name, pat):
            return "docs"
    if any(part in TEST_DIR_NAMES for part in parts_lower):
        return "tests"
    for pat in TEST_FILE_GLOBS:
        if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat):
            return "tests"
    if any(part in CHALLENGE_DIR_NAMES for part in parts_lower):
        return "challenge"
    for pat in CHALLENGE_FILE_GLOBS:
        if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat):
            return "challenge"
    return "solution"


@dataclass
class PySnapshot:
    knobs: set[str] = field(default_factory=set)
    branches: int = 0
    magic_literals: Counter[tuple[str, str]] = field(default_factory=Counter)
    magic_locations: dict[tuple[str, str], int] = field(default_factory=dict)
    symptom_ops: Counter[tuple[str, str]] = field(default_factory=Counter)
    symptom_locations: dict[tuple[str, str], int] = field(default_factory=dict)


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        left, right = test.left, test.comparators[0]
        if isinstance(left, ast.Name) and left.id == "__name__":
            if isinstance(right, ast.Constant) and right.value == "__main__":
                return True
    return False


def _is_dataclass_or_config(node: ast.ClassDef) -> bool:
    if node.name.endswith(CONFIG_CLASS_SUFFIXES):
        return True
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = target.attr if isinstance(target, ast.Attribute) else (
            target.id if isinstance(target, ast.Name) else ""
        )
        if name in {"dataclass", "pydantic_dataclass"}:
            return True
    for base in node.bases:
        bname = base.attr if isinstance(base, ast.Attribute) else (
            base.id if isinstance(base, ast.Name) else ""
        )
        if bname in {"BaseModel", "TypedDict", "NamedTuple"}:
            return True
    return False


def _strip_docstring_ids(body: list[ast.stmt]) -> set[int]:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        if isinstance(body[0].value.value, str):
            return {id(body[0].value)}
    return set()


def analyze_python_source(source: str) -> PySnapshot | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    snap = PySnapshot()
    ignored_const_ids: set[int] = _strip_docstring_ids(tree.body)
    subscript_const_ids: set[int] = set()

    # Collect module-level UPPER_CASE numeric knobs
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name.isupper() and _is_numeric_expr(stmt.value):
                snap.knobs.add(f"CONST:{name}")
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Constant):
                        ignored_const_ids.add(id(sub))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            if name.isupper() and stmt.value is not None and _is_numeric_expr(stmt.value):
                snap.knobs.add(f"CONST:{name}")
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Constant):
                        ignored_const_ids.add(id(sub))

    def walk_scope(nodes: list[ast.stmt], scope_prefix: str, in_function: bool) -> None:
        for stmt in nodes:
            if isinstance(stmt, ast.If) and not in_function and _is_main_guard(stmt):
                continue

            if isinstance(stmt, ast.ClassDef):
                ignored_const_ids.update(_strip_docstring_ids(stmt.body))
                cls_scope = f"{scope_prefix}.{stmt.name}" if scope_prefix else stmt.name
                is_cfg = _is_dataclass_or_config(stmt)
                if is_cfg:
                    for item in stmt.body:
                        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                            if not item.target.id.startswith("_"):
                                snap.knobs.add(f"{cls_scope}.{item.target.id}")
                            if item.value is not None:
                                for sub in ast.walk(item.value):
                                    if isinstance(sub, ast.Constant):
                                        ignored_const_ids.add(id(sub))
                walk_scope(stmt.body, cls_scope, in_function=False)
                continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ignored_const_ids.update(_strip_docstring_ids(stmt.body))
                fn_scope = f"{scope_prefix}.{stmt.name}" if scope_prefix else stmt.name
                if not stmt.name.startswith("test_"):
                    _collect_fn_default_knobs(stmt, fn_scope, snap, ignored_const_ids)
                walk_scope(stmt.body, fn_scope, in_function=True)
                continue

            # Branches & expressions inside this statement (excluding nested defs/classes handled recursively)
            _scan_statement_shallow(stmt, scope_prefix or "<module>", in_function, snap, ignored_const_ids, subscript_const_ids)

    walk_scope(tree.body, "", in_function=False)
    return snap


def _is_numeric_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_numeric_expr(node.operand)
    return False


def _extract_signed_number(node: ast.AST) -> tuple[int | float | None, set[int]]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value, {id(node)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
            return -node.operand.value, {id(node.operand)}
    return None, set()


def _collect_fn_default_knobs(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    fn_scope: str,
    snap: PySnapshot,
    ignored_const_ids: set[int],
) -> None:
    pos_args = list(fn.args.posonlyargs) + list(fn.args.args)
    n_defaults = len(fn.args.defaults)
    if n_defaults:
        for arg, dflt in zip(pos_args[-n_defaults:], fn.args.defaults):
            if arg.arg not in {"self", "cls"}:
                snap.knobs.add(f"{fn_scope}({arg.arg})")
            for sub in ast.walk(dflt):
                if isinstance(sub, ast.Constant):
                    ignored_const_ids.add(id(sub))
    for arg, dflt in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        if dflt is not None:
            snap.knobs.add(f"{fn_scope}({arg.arg})")
            for sub in ast.walk(dflt):
                if isinstance(sub, ast.Constant):
                    ignored_const_ids.add(id(sub))


def _scan_statement_shallow(
    root: ast.AST,
    scope: str,
    in_function: bool,
    snap: PySnapshot,
    ignored_const_ids: set[int],
    subscript_const_ids: set[int],
) -> None:
    stack = [root]
    while stack:
        node = stack.pop()
        if node is not root and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Nested scopes are traversed via walk_scope if statement-level
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ignored_const_ids.update(_strip_docstring_ids(node.body))
                nested_scope = f"{scope}.{node.name}"
                _collect_fn_default_knobs(node, nested_scope, snap, ignored_const_ids)
                for sub_stmt in node.body:
                    _scan_statement_shallow(sub_stmt, nested_scope, True, snap, ignored_const_ids, subscript_const_ids)
            continue

        if isinstance(node, (ast.If, ast.IfExp)):
            snap.branches += 1
        elif isinstance(node, ast.Match):
            snap.branches += len(node.cases)
        elif isinstance(node, ast.ExceptHandler):
            if _is_silent_handler(node):
                key = (scope, "silent_except")
                snap.symptom_ops[key] += 1
                snap.symptom_locations.setdefault(key, getattr(node, "lineno", 1))
        elif isinstance(node, ast.Subscript):
            for sub in ast.walk(node.slice):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, int):
                    subscript_const_ids.add(id(sub))
        elif isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname == "add_argument" and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    snap.knobs.add(f"cli:{first.value}")
                    for kw in node.keywords:
                        if kw.arg == "default" and kw.value is not None:
                            for sub in ast.walk(kw.value):
                                if isinstance(sub, ast.Constant):
                                    ignored_const_ids.add(id(sub))
            elif cname in SYMPTOM_CALL_NAMES:
                key = (scope, f"{cname}()")
                snap.symptom_ops[key] += 1
                snap.symptom_locations.setdefault(key, getattr(node, "lineno", 1))

        if in_function:
            val, used_ids = _extract_signed_number(node)
            if val is not None and not (used_ids & ignored_const_ids) and not (used_ids & subscript_const_ids):
                ignored_const_ids.update(used_ids)
                if not is_benign_number(val):
                    key = (scope, repr(val))
                    snap.magic_literals[key] += 1
                    snap.magic_locations.setdefault(key, getattr(node, "lineno", 1))

        for child in reversed(list(ast.iter_child_nodes(node))):
            stack.append(child)


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _is_silent_handler(handler: ast.ExceptHandler) -> bool:
    # OS/filesystem probes (`except OSError: pass`) are infra guards, not silent algorithm bug-masking
    if isinstance(handler.type, ast.Name) and handler.type.id in {
        "OSError", "FileNotFoundError", "PermissionError", "ImportError", "ModuleNotFoundError", "AttributeError",
    }:
        return False
    if len(handler.body) != 1:
        return False
    stmt = handler.body[0]
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Return):
        return stmt.value is None or isinstance(stmt.value, ast.Constant)
    return False


# Fallback regex scanner for non-Python code diffs
FALLBACK_BRANCH_RE = re.compile(r"\b(if|else\s+if|elif|switch|match)\b|\?.*:")
FALLBACK_SYMPTOM_RE = re.compile(r"\b(clamp|clip|nan_to_num|std::clamp)\s*\(")
FALLBACK_FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+\.\d+(?:e[+-]?\d+)?(?![A-Za-z0-9_])", re.I)


def run_git(repo: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def resolve_diff_context(repo: Path, base: str | None, head: str | None) -> tuple[str, str | None, str | None, list[tuple[str, str]]]:
    """Return (label, before_ref, after_ref, [(status, rel_posix_path), ...]).

    after_ref is None when reading the live working tree.
    """
    if base and head:
        res = run_git(repo, ["diff", "--name-status", f"{base}..{head}"])
        return f"{base}..{head}", base, head, _parse_name_status(res.stdout)

    if base:
        res = run_git(repo, ["diff", "--name-status", base])
        changes = _parse_name_status(res.stdout)
        changes.extend(_untracked_entries(repo, existing={p for _, p in changes}))
        return f"{base}..WORKTREE", base, None, changes

    # Auto-detect: working tree vs HEAD if dirty, else HEAD~1..HEAD
    has_head = run_git(repo, ["rev-parse", "--verify", "HEAD"]).returncode == 0
    if has_head:
        res = run_git(repo, ["diff", "--name-status", "HEAD"])
        changes = _parse_name_status(res.stdout)
        changes.extend(_untracked_entries(repo, existing={p for _, p in changes}))
        if changes:
            return "HEAD..WORKTREE", "HEAD", None, changes
        has_prev = run_git(repo, ["rev-parse", "--verify", "HEAD~1"]).returncode == 0
        if has_prev:
            res_prev = run_git(repo, ["diff", "--name-status", "HEAD~1..HEAD"])
            return "HEAD~1..HEAD", "HEAD~1", "HEAD", _parse_name_status(res_prev.stdout)
        res_root = run_git(repo, ["show", "--name-status", "--format=", "HEAD"])
        return "ROOT..HEAD", None, "HEAD", _parse_name_status(res_root.stdout)

    return "UNBORN..WORKTREE", None, None, _untracked_entries(repo, existing=set())


def _parse_name_status(output: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for raw in output.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split("\t")
        status = parts[0][0]
        path = parts[-1].replace("\\", "/")
        items.append((status, path))
    return items


def _untracked_entries(repo: Path, existing: set[str]) -> list[tuple[str, str]]:
    res = run_git(repo, ["ls-files", "--others", "--exclude-standard"])
    out: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        rel = line.strip().replace("\\", "/")
        if rel and rel not in existing:
            out.append(("A", rel))
    return out


def read_blob(repo: Path, ref: str | None, rel_posix: str) -> str:
    if ref is None:
        target = repo / Path(rel_posix)
        if not target.is_file():
            return ""
        try:
            return target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
    res = run_git(repo, ["show", f"{ref}:{rel_posix}"])
    return res.stdout if res.returncode == 0 else ""


def count_line_deltas(before_text: str, after_text: str) -> tuple[int, int]:
    """Simple multiset line diff approximation when git numstat is unavailable (e.g. untracked)."""
    b_lines = Counter(line for line in before_text.splitlines() if line.strip())
    a_lines = Counter(line for line in after_text.splitlines() if line.strip())
    added = sum((a_lines - b_lines).values())
    removed = sum((b_lines - a_lines).values())
    return added, removed


def audit_repository(
    repo: Path,
    base: str | None = None,
    head: str | None = None,
    extra_challenge_globs: Iterable[str] = (),
) -> dict:
    diff_label, before_ref, after_ref, entries = resolve_diff_context(repo, base, head)

    challenge_files: list[str] = []
    solution_files: list[str] = []
    test_files: list[str] = []
    doc_files: list[str] = []

    added_lines_total = 0
    deleted_lines_total = 0
    added_knobs: list[str] = []
    removed_knobs: list[str] = []
    branch_delta = 0
    new_magic: list[dict] = []
    new_symptom_ops: list[dict] = []

    extra_globs = tuple(extra_challenge_globs)

    for status, rel_posix in entries:
        role = classify_path(rel_posix, extra_globs)
        if role == "challenge":
            challenge_files.append(rel_posix)
            continue
        if role == "tests":
            test_files.append(rel_posix)
            continue
        if role == "docs":
            doc_files.append(rel_posix)
            continue

        solution_files.append(rel_posix)
        ext = PurePosixPath(rel_posix).suffix.lower()
        if ext not in CODE_EXTS:
            continue

        before_src = "" if status == "A" or before_ref is None else read_blob(repo, before_ref, rel_posix)
        after_src = "" if status == "D" else read_blob(repo, after_ref, rel_posix)

        add_n, del_n = count_line_deltas(before_src, after_src)
        added_lines_total += add_n
        deleted_lines_total += del_n

        if ext == ".py":
            b_snap = analyze_python_source(before_src) if before_src else PySnapshot()
            a_snap = analyze_python_source(after_src) if after_src else PySnapshot()
            if b_snap is not None and a_snap is not None:
                for k in sorted(a_snap.knobs - b_snap.knobs):
                    added_knobs.append(f"{rel_posix}:{k}")
                for k in sorted(b_snap.knobs - a_snap.knobs):
                    removed_knobs.append(f"{rel_posix}:{k}")
                branch_delta += a_snap.branches - b_snap.branches

                diff_magic = a_snap.magic_literals - b_snap.magic_literals
                for (scope, val_repr), count in sorted(diff_magic.items()):
                    new_magic.append({
                        "file": rel_posix,
                        "line": a_snap.magic_locations.get((scope, val_repr), 1),
                        "scope": scope,
                        "value": val_repr,
                        "count": count,
                    })

                diff_sym = a_snap.symptom_ops - b_snap.symptom_ops
                for (scope, op_name), count in sorted(diff_sym.items()):
                    new_symptom_ops.append({
                        "file": rel_posix,
                        "line": a_snap.symptom_locations.get((scope, op_name), 1),
                        "scope": scope,
                        "op": op_name,
                        "count": count,
                    })
                continue

        # Fallback for non-Python code files
        b_branches = sum(len(FALLBACK_BRANCH_RE.findall(ln)) for ln in before_src.splitlines())
        a_branches = sum(len(FALLBACK_BRANCH_RE.findall(ln)) for ln in after_src.splitlines())
        branch_delta += a_branches - b_branches

        b_sym = Counter(FALLBACK_SYMPTOM_RE.findall(before_src))
        a_sym = Counter(FALLBACK_SYMPTOM_RE.findall(after_src))
        for op_name, count in sorted((a_sym - b_sym).items()):
            new_symptom_ops.append({
                "file": rel_posix,
                "line": 1,
                "scope": "<file>",
                "op": f"{op_name}()",
                "count": count,
            })

        b_floats = Counter(FALLBACK_FLOAT_RE.findall(before_src))
        a_floats = Counter(FALLBACK_FLOAT_RE.findall(after_src))
        for lit, count in sorted((a_floats - b_floats).items()):
            try:
                fval = float(lit)
            except ValueError:
                continue
            if not is_benign_number(fval):
                new_magic.append({
                    "file": rel_posix,
                    "line": 1,
                    "scope": "<file>",
                    "value": lit,
                    "count": count,
                })

    if challenge_files and solution_files:
        yardstick = "CONTAMINATED_YARDSTICK"
    elif challenge_files:
        yardstick = "CLEAN_YARDSTICK"
    elif solution_files:
        yardstick = "CLEAN_SOLUTION"
    else:
        yardstick = "NO_CODE_CHANGES"

    knob_delta = len(added_knobs) - len(removed_knobs)
    net_loc = added_lines_total - deleted_lines_total

    signals: list[str] = []
    if yardstick == "CONTAMINATED_YARDSTICK":
        signals.append("[CONTAMINATED_YARDSTICK]")
    if knob_delta >= 2 or len(new_magic) >= 2 or (branch_delta >= 3 and deleted_lines_total < added_lines_total * 0.2):
        signals.append("[PATCH_TAX_HIGH]")
    if new_symptom_ops:
        signals.append("[SYMPTOM_LOCUS]")
    if solution_files and knob_delta <= 0 and not new_magic and not new_symptom_ops and (net_loc <= 0 or branch_delta < 0):
        signals.append("[COMPRESSION_WIN]")

    return {
        "diff_range": diff_label,
        "yardstick": yardstick,
        "signals": signals,
        "files": {
            "challenge": sorted(challenge_files),
            "solution": sorted(solution_files),
            "tests": sorted(test_files),
            "docs": sorted(doc_files),
        },
        "patch_tax": {
            "added_lines": added_lines_total,
            "deleted_lines": deleted_lines_total,
            "net_loc": net_loc,
            "knob_delta": knob_delta,
            "added_knobs": added_knobs,
            "removed_knobs": removed_knobs,
            "branch_delta": branch_delta,
            "magic_literals": new_magic,
            "symptom_ops": new_symptom_ops,
        },
    }


def format_markdown(report: dict) -> str:
    pt = report["patch_tax"]
    sig_text = " ".join(f"`{s}`" for s in report["signals"]) if report["signals"] else "`[NEUTRAL]`"
    lines = [
        f"## Algo-Taste Iteration Audit (`{report['diff_range']}`)",
        "",
        f"- **Yardstick Status**: `{report['yardstick']}`",
        f"- **Structural Signals**: {sig_text}",
        f"- **Solution Files ({len(report['files']['solution'])})**: "
        + (", ".join(f"`{p}`" for p in report["files"]["solution"][:8]) or "none"),
        f"- **Challenge / Eval Files ({len(report['files']['challenge'])})**: "
        + (", ".join(f"`{p}`" for p in report["files"]["challenge"][:8]) or "none"),
        "",
        "### Computed Patch-Tax Ledger",
        "",
        "| Metric | Value | Detail |",
        "| :--- | :--- | :--- |",
        f"| Net Solution LOC | `{pt['net_loc']:+d}` (`+{pt['added_lines']} / -{pt['deleted_lines']}`) | non-blank solution lines |",
        f"| Knob Delta | `{pt['knob_delta']:+d}` (`+{len(pt['added_knobs'])} / -{len(pt['removed_knobs'])}`) | "
        + (", ".join(f"`{k}`" for k in pt["added_knobs"][:5]) or "no new knobs") + " |",
        f"| Branch Delta | `{pt['branch_delta']:+d}` | `if / elif / match / ternary` count change |",
        f"| New Magic Literals | `{len(pt['magic_literals'])}` | "
        + (", ".join(f"`{m['file']}:{m['line']}={m['value']}`" for m in pt["magic_literals"][:5]) or "none") + " |",
        f"| Symptom-Patch Ops | `{len(pt['symptom_ops'])}` | "
        + (", ".join(f"`{s['file']}:{s['line']}:{s['op']}`" for s in pt["symptom_ops"][:5]) or "none") + " |",
    ]

    if report["yardstick"] == "CONTAMINATED_YARDSTICK":
        lines.extend([
            "",
            "> **[BLOCKING — Comparator Violation]** Trusted evaluation (`Challenge`) and candidate code (`Solution`) "
            "changed in the same iteration. Split into two commits and re-score frozen baselines on the updated "
            "yardstick before claiming any metric movement.",
        ])
    return "\n".join(lines)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=".", help="Target git repository path")
    ap.add_argument("--base", default=None, help="Base git ref (default: HEAD if dirty, else HEAD~1)")
    ap.add_argument("--head", default=None, help="Optional head git ref (default: working tree or HEAD)")
    ap.add_argument("--challenge-glob", action="append", default=[], help="Extra glob marking trusted eval files")
    ap.add_argument("--format", choices=("markdown", "json"), default="markdown")
    ap.add_argument("--strict-yardstick", action="store_true", help="Exit 2 on CONTAMINATED_YARDSTICK")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    if not (repo / ".git").exists() and run_git(repo, ["rev-parse", "--git-dir"]).returncode != 0:
        print(f"error: {repo} is not inside a git repository", file=sys.stderr)
        return 1

    report = audit_repository(
        repo=repo,
        base=args.base,
        head=args.head,
        extra_challenge_globs=args.challenge_glob,
    )

    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_markdown(report))

    if args.strict_yardstick and report["yardstick"] == "CONTAMINATED_YARDSTICK":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
