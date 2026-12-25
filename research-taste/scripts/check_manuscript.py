"""Deterministic pre-submission manuscript gate for research-taste.

Moves repeatable paper checks out of LLM context into code:
  1. Two-layer YAML/JSON domain lexicon (Layer 1 public discipline lexicon +
     Layer 2 project overrides & retracted-claim graveyard), scanned across
     manuscript text (with abstract-only scope support) AND plotting scripts.
  2. Placeholder and optional blind-review anonymization leak scan.
  3. LaTeX float-before-first-reference check (prevents figure-before-text in Word).
  4. 1-hop raw full-precision JSON number verification against manuscript text.
  5. Dual word-count reporting (English words + Word-equivalent CJK/token count).

Zero third-party dependencies (uses PyYAML if installed, otherwise a built-in
YAML subset parser for the lexicon schema).

Usage:
    python check_manuscript.py --manuscript manuscript/main.tex --domain meteorology
    python check_manuscript.py --manuscript manuscript/main.tex \\
        --lexicon manuscript/lexicon.project.yaml --scripts scripts/ \\
        --metrics-json results/metrics.json --claims-json manuscript/claims.json \\
        --check-float-order --check-blind
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parent.parent
BUILTIN_LEXICON_DIR = SKILL_DIR / "lexicons"

PLACEHOLDER_PATTERNS: list[tuple[str, str]] = [
    ("placeholder-marker", r"\b(?:TODO|TBD|FIXME|XXX)\b"),
    (
        "placeholder-bracket",
        r"\[(?:email|funding|grant|author|affiliation|placeholder|insert\s+[^\]]+)\]",
    ),
    ("placeholder-email", r"(?:your\.email@|example@example\.com|xxx@[a-z0-9.\-]+)"),
]


@dataclass
class LexiconRule:
    id: str
    pattern: str
    preferred: str = ""
    scope: str = "all"  # all | body | abstract | scripts
    lang: str = "both"
    note: str = ""
    source: str = ""


@dataclass
class Violation:
    gate: str
    rule_id: str
    location: str
    matched: str
    message: str


@dataclass
class GateReport:
    manuscript: str
    word_counts: dict[str, int] = field(default_factory=dict)
    claims_checked: int = 0
    floats_checked: int = 0
    rules_loaded: int = 0
    scripts_scanned: int = 0
    violations: list[Violation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


# ---------------------------------------------------------------------------
# Minimal zero-dependency YAML subset parser (for lexicon files)
# ---------------------------------------------------------------------------

def _strip_yaml_comment(line: str) -> str:
    """Remove unquoted # comments from a YAML line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        return json.loads(val)
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1].replace("''", "'")
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in inner.split(",")]
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.lower() in ("null", "~"):
        return None
    return val


def _split_kv(text: str) -> tuple[str, str] | None:
    """Split `key: value` on the first unquoted colon."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(text) or text[idx + 1].isspace():
                return text[:idx].strip(), text[idx + 1 :].strip()
    return None


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse the clean YAML subset used by research-taste lexicon files."""
    data: dict[str, Any] = {}
    current_key: str | None = None
    current_item: dict[str, Any] | None = None

    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.strip()

        if indent == 0:
            current_item = None
            kv = _split_kv(stripped)
            if kv is None:
                raise ValueError(f"Invalid top-level YAML line: {raw_line!r}")
            key, val = kv
            if val == "":
                data[key] = []
                current_key = key
            else:
                data[key] = _parse_yaml_scalar(val)
                current_key = None
            continue

        if current_key is None:
            raise ValueError(f"Unexpected indented YAML line: {raw_line!r}")

        if stripped.startswith("- "):
            item_body = stripped[2:].strip()
            kv = _split_kv(item_body)
            if kv is not None:
                k, v = kv
                current_item = {k: _parse_yaml_scalar(v)}
                data[current_key].append(current_item)
            else:
                current_item = None
                data[current_key].append(_parse_yaml_scalar(item_body))
        else:
            kv = _split_kv(stripped)
            if kv is None or current_item is None:
                raise ValueError(f"Invalid nested YAML line: {raw_line!r}")
            k, v = kv
            current_item[k] = _parse_yaml_scalar(v)

    return data


def load_structured_file(path: Path, *, force_stdlib: bool = False) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return obj
    if not force_stdlib:
        try:
            import yaml  # type: ignore

            obj = yaml.safe_load(text) or {}
            if not isinstance(obj, dict):
                raise ValueError(f"Expected YAML mapping in {path}")
            return obj
        except ImportError:
            pass
    return parse_simple_yaml(text)


# ---------------------------------------------------------------------------
# Two-layer lexicon resolution
# ---------------------------------------------------------------------------

def _resolve_domain_path(name: str, base_dir: Path | None) -> Path:
    candidate = Path(name)
    if candidate.is_file():
        return candidate
    if base_dir is not None:
        rel = base_dir / name
        if rel.is_file():
            return rel
        if not name.endswith((".yaml", ".yml", ".json")):
            for ext in (".yaml", ".yml", ".json"):
                if (base_dir / f"{name}{ext}").is_file():
                    return base_dir / f"{name}{ext}"
    for ext in ("", ".yaml", ".yml", ".json"):
        builtin = BUILTIN_LEXICON_DIR / f"{name}{ext}"
        if builtin.is_file():
            return builtin
    raise FileNotFoundError(
        f"Cannot resolve lexicon '{name}' (checked relative path and {BUILTIN_LEXICON_DIR})"
    )


def load_lexicon_stack(
    *,
    domains: list[str] | None = None,
    project_lexicon: Path | None = None,
    force_stdlib: bool = False,
) -> tuple[list[LexiconRule], list[str]]:
    """Load Layer 1 discipline lexicon(s) and merge Layer 2 project overrides."""
    rules_by_id: dict[str, LexiconRule] = {}
    rule_order: list[str] = []
    allowed_ids: set[str] = set()
    blind_terms: list[str] = []
    visited: set[Path] = set()

    def _ingest(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited:
            return
        visited.add(resolved)
        raw = load_structured_file(resolved, force_stdlib=force_stdlib)

        extends = raw.get("extends")
        if isinstance(extends, str) and extends.strip():
            extends = [extends.strip()]
        if isinstance(extends, list):
            for parent_name in extends:
                parent_path = _resolve_domain_path(str(parent_name), resolved.parent)
                _ingest(parent_path)

        for allowed in raw.get("allow") or []:
            allowed_ids.add(str(allowed))

        for term in raw.get("blind_terms") or []:
            t = str(term).strip()
            if t and t not in blind_terms:
                blind_terms.append(t)

        for entry in raw.get("banned") or []:
            if not isinstance(entry, dict):
                continue
            rid = str(entry.get("id") or "").strip()
            pat = str(entry.get("pattern") or "").strip()
            if not rid or not pat:
                raise ValueError(f"Lexicon rule in {resolved} missing 'id' or 'pattern'")
            rule = LexiconRule(
                id=rid,
                pattern=pat,
                preferred=str(entry.get("preferred") or ""),
                scope=str(entry.get("scope") or "all").lower(),
                lang=str(entry.get("lang") or "both").lower(),
                note=str(entry.get("note") or ""),
                source=resolved.name,
            )
            if rid not in rules_by_id:
                rule_order.append(rid)
            rules_by_id[rid] = rule

    for dom in domains or []:
        _ingest(_resolve_domain_path(dom, None))

    if project_lexicon is not None:
        _ingest(project_lexicon)

    active_rules = [
        rules_by_id[rid] for rid in rule_order if rid not in allowed_ids
    ]
    return active_rules, blind_terms


# ---------------------------------------------------------------------------
# Manuscript preprocessing, abstract extraction & word counts
# ---------------------------------------------------------------------------

def strip_tex_comments_preserve_lines(text: str) -> str:
    """Replace unescaped LaTeX `% ...` comments with spaces to preserve line numbers."""
    out_lines: list[str] = []
    for line in text.splitlines():
        cut = None
        escaped = False
        for idx, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == "%":
                cut = idx
                break
        if cut is not None:
            out_lines.append(line[:cut] + " " * (len(line) - cut))
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if text.endswith("\n") else "")


def line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def extract_abstract_spans(text: str, is_tex: bool) -> list[tuple[int, int]]:
    """Return character (start, end) spans corresponding to abstract sections."""
    spans: list[tuple[int, int]] = []
    if is_tex:
        for m in re.finditer(
            r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.S | re.I
        ):
            spans.append((m.start(1), m.end(1)))
        # Chinese ctex inline abstract style: 摘要：... 关键词 / \section
        for m in re.finditer(
            r"(?:摘\s*要|Abstract)\s*[：:](.*?)(?=关键词|Key\s*words|\\section|\\begin\{abstract\}|\Z)",
            text,
            re.S | re.I,
        ):
            span = (m.start(1), m.end(1))
            if not any(s <= span[0] and span[1] <= e for s, e in spans):
                spans.append(span)
    else:
        for m in re.finditer(
            r"^#{1,3}\s*(?:Abstract|摘\s*要)\s*\n(.*?)(?=^#{1,3}\s|\Z)",
            text,
            re.S | re.M | re.I,
        ):
            spans.append((m.start(1), m.end(1)))
    return spans


def compute_word_counts(clean_text: str, is_tex: bool) -> dict[str, int]:
    """Compute English word count, CJK character count, and Word-equivalent count."""
    txt = clean_text
    if is_tex:
        body_m = re.search(
            r"\\begin\{document\}(.*?)\\end\{document\}", txt, re.S
        )
        if body_m:
            txt = body_m.group(1)
        # Drop citation/label/ref keys & common layout commands without dropping text inside braces
        txt = re.sub(
            r"\\(?:cite|citep|citet|ref|eqref|autoref|cref|Cref|label|includegraphics|bibliography|bibliographystyle|usepackage|documentclass|vspace|hspace|setlength)\*?(?:\[[^\]]*\])?\{[^}]*\}",
            " ",
            txt,
        )
        txt = re.sub(r"\\(?:begin|end)\{[^}]+\}(?:\[[^\]]*\])?", " ", txt)
        txt = re.sub(r"\\[a-zA-Z]+\*?", " ", txt)
        txt = re.sub(r"[{}~$&^_]", " ", txt)

    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", txt))
    cjk_punct = len(re.findall(r"[，。、；：！？（）《》【】“”‘’—…～]", txt))
    en_tokens = len(re.findall(r"[A-Za-z0-9]+(?:[.\-'][A-Za-z0-9]+)*", txt))
    return {
        "en_words": en_tokens,
        "cjk_chars": cjk_chars,
        "word_equiv_total": cjk_chars + cjk_punct + en_tokens,
    }


# ---------------------------------------------------------------------------
# Individual gates
# ---------------------------------------------------------------------------

def check_lexicon_on_text(
    *,
    text: str,
    file_label: str,
    rules: list[LexiconRule],
    is_script: bool,
    abstract_spans: list[tuple[int, int]] | None = None,
) -> list[Violation]:
    violations: list[Violation] = []
    abstract_spans = abstract_spans or []

    for rule in rules:
        if is_script:
            if rule.scope not in ("all", "scripts"):
                continue
            targets = [(0, text)]
        else:
            if rule.scope == "scripts":
                continue
            if rule.scope == "abstract":
                targets = [(s, text[s:e]) for s, e in abstract_spans]
            elif rule.scope == "body":
                # Mask out abstract spans so line numbers remain intact
                masked = list(text)
                for s, e in abstract_spans:
                    for idx in range(s, e):
                        if masked[idx] != "\n":
                            masked[idx] = " "
                targets = [(0, "".join(masked))]
            else:
                targets = [(0, text)]

        flags = re.IGNORECASE if rule.lang == "en" else 0
        compiled = re.compile(rule.pattern, flags)
        for base_offset, chunk in targets:
            for m in compiled.finditer(chunk):
                abs_pos = base_offset + m.start()
                ln = line_number_at(text, abs_pos)
                hint = f" -> prefer: {rule.preferred}" if rule.preferred else ""
                violations.append(
                    Violation(
                        gate="lexicon",
                        rule_id=rule.id,
                        location=f"{file_label}:{ln}",
                        matched=m.group(0),
                        message=f"banned term ({rule.scope}, {rule.source}){hint}",
                    )
                )
    return violations


def check_placeholders(text: str, file_label: str) -> list[Violation]:
    violations: list[Violation] = []
    for rid, pat in PLACEHOLDER_PATTERNS:
        flags = re.IGNORECASE if rid != "placeholder-marker" else 0
        for m in re.finditer(pat, text, flags):
            ln = line_number_at(text, m.start())
            violations.append(
                Violation(
                    gate="placeholder",
                    rule_id=rid,
                    location=f"{file_label}:{ln}",
                    matched=m.group(0),
                    message="unresolved placeholder left in manuscript",
                )
            )
    return violations


def check_blind_terms(
    text: str, file_label: str, blind_terms: list[str]
) -> list[Violation]:
    violations: list[Violation] = []
    for term in blind_terms:
        pat = re.escape(term)
        for m in re.finditer(pat, text, re.IGNORECASE):
            ln = line_number_at(text, m.start())
            violations.append(
                Violation(
                    gate="blind",
                    rule_id="blind-leak",
                    location=f"{file_label}:{ln}",
                    matched=m.group(0),
                    message="anonymization leak detected in blind-review check",
                )
            )
    return violations


def check_tex_float_order(clean_tex: str, file_label: str) -> tuple[int, list[Violation]]:
    """Verify every figure/table environment appears AFTER its first \\ref mention."""
    violations: list[Violation] = []
    floats = list(
        re.finditer(
            r"\\begin\{(figure|table)\*?\}(.*?)\\end\{\1\*?\}",
            clean_tex,
            re.S,
        )
    )
    for fl in floats:
        env = fl.group(1)
        body = fl.group(2)
        float_start = fl.start()
        float_end = fl.end()
        float_line = line_number_at(clean_tex, float_start)
        labels = re.findall(r"\\label\{([^}]+)\}", body)
        for lbl in labels:
            ref_re = re.compile(
                r"\\(?:ref|autoref|cref|Cref|pageref)\{" + re.escape(lbl) + r"\}"
            )
            first_ref_pos = None
            for rm in ref_re.finditer(clean_tex):
                if float_start <= rm.start() < float_end:
                    continue
                first_ref_pos = rm.start()
                break
            if first_ref_pos is None:
                violations.append(
                    Violation(
                        gate="float-order",
                        rule_id="unreferenced-float",
                        location=f"{file_label}:{float_line}",
                        matched=f"{env}:{lbl}",
                        message=f"{env} '{lbl}' has no \\ref in body text",
                    )
                )
            elif float_start < first_ref_pos:
                ref_line = line_number_at(clean_tex, first_ref_pos)
                violations.append(
                    Violation(
                        gate="float-order",
                        rule_id="float-before-first-ref",
                        location=f"{file_label}:{float_line}",
                        matched=f"{env}:{lbl}",
                        message=(
                            f"{env} '{lbl}' starts at line {float_line} before first "
                            f"\\ref at line {ref_line} (breaks text-before-float order in Word)"
                        ),
                    )
                )
    return len(floats), violations


def _lookup_json_path(obj: Any, dotted_path: str) -> Any:
    cur = obj
    for part in dotted_path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            if part not in cur:
                raise KeyError(f"Missing key '{part}' in json_path '{dotted_path}'")
            cur = cur[part]
        else:
            raise KeyError(f"Cannot descend into '{part}' in json_path '{dotted_path}'")
    return cur


def check_claims_against_json(
    clean_text: str,
    file_label: str,
    metrics_path: Path,
    claims_path: Path,
) -> tuple[int, list[Violation]]:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    if not isinstance(claims, list):
        raise ValueError(f"Expected JSON array in {claims_path}")

    violations: list[Violation] = []
    for item in claims:
        label = str(item.get("label") or item.get("json_path"))
        jpath = str(item["json_path"])
        pat = str(item["pattern"])
        decimals = int(item.get("decimals", 2))
        scale = float(item.get("scale", 1.0))
        tol = item.get("tol")
        occurrence = item.get("occurrence", 0)

        try:
            raw_val = float(_lookup_json_path(metrics, jpath)) * scale
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            violations.append(
                Violation(
                    gate="claims-1hop",
                    rule_id="missing-metric",
                    location=str(metrics_path),
                    matched=jpath,
                    message=f"{label}: {exc}",
                )
            )
            continue

        expected_str = f"{raw_val:.{decimals}f}"
        matches = list(re.finditer(pat, clean_text))
        if not matches:
            violations.append(
                Violation(
                    gate="claims-1hop",
                    rule_id="claim-not-found",
                    location=file_label,
                    matched=label,
                    message=f"pattern {pat!r} not found (expected {expected_str} from {jpath})",
                )
            )
            continue

        selected = matches if occurrence == "all" else [matches[int(occurrence)]]
        for m in selected:
            captured = m.group(1) if m.lastindex else m.group(0)
            ln = line_number_at(clean_text, m.start())
            if tol is not None:
                try:
                    obs_val = float(captured)
                except ValueError:
                    ok = False
                else:
                    ok = math.isclose(obs_val, raw_val, rel_tol=0.0, abs_tol=float(tol))
            else:
                ok = captured == expected_str
            if not ok:
                violations.append(
                    Violation(
                        gate="claims-1hop",
                        rule_id="number-mismatch",
                        location=f"{file_label}:{ln}",
                        matched=captured,
                        message=(
                            f"{label}: manuscript has {captured!r}, raw JSON "
                            f"'{jpath}' yields {expected_str!r} (raw={raw_val})"
                        ),
                    )
                )
    return len(claims), violations


# ---------------------------------------------------------------------------
# Orchestration & CLI
# ---------------------------------------------------------------------------

def collect_script_files(script_args: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in script_args:
        p = Path(raw)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*.py")):
                if "__pycache__" not in child.parts:
                    files.append(child)
        else:
            raise FileNotFoundError(f"Script path not found: {raw}")
    return files


def run_gates(
    *,
    manuscript: Path,
    domains: list[str] | None = None,
    project_lexicon: Path | None = None,
    scripts: list[str] | None = None,
    metrics_json: Path | None = None,
    claims_json: Path | None = None,
    check_float_order: bool = False,
    check_blind: bool = False,
    extra_blind_terms: list[str] | None = None,
    check_placeholders_flag: bool = True,
    max_en_words: int | None = None,
    max_zh_words: int | None = None,
    force_stdlib_yaml: bool = False,
) -> GateReport:
    raw_text = manuscript.read_text(encoding="utf-8")
    is_tex = manuscript.suffix.lower() == ".tex"
    clean_text = strip_tex_comments_preserve_lines(raw_text) if is_tex else raw_text
    abstract_spans = extract_abstract_spans(clean_text, is_tex=is_tex)
    file_label = str(manuscript)

    rules, yaml_blind_terms = load_lexicon_stack(
        domains=domains,
        project_lexicon=project_lexicon,
        force_stdlib=force_stdlib_yaml,
    )
    report = GateReport(
        manuscript=file_label,
        word_counts=compute_word_counts(clean_text, is_tex=is_tex),
        rules_loaded=len(rules),
    )

    if rules:
        report.violations.extend(
            check_lexicon_on_text(
                text=clean_text,
                file_label=file_label,
                rules=rules,
                is_script=False,
                abstract_spans=abstract_spans,
            )
        )

    script_files = collect_script_files(scripts or [])
    report.scripts_scanned = len(script_files)
    for sp in script_files:
        stext = sp.read_text(encoding="utf-8", errors="replace")
        report.violations.extend(
            check_lexicon_on_text(
                text=stext,
                file_label=str(sp),
                rules=rules,
                is_script=True,
            )
        )

    if check_placeholders_flag:
        report.violations.extend(check_placeholders(clean_text, file_label))

    if check_blind:
        all_blind = list(dict.fromkeys(yaml_blind_terms + (extra_blind_terms or [])))
        report.violations.extend(check_blind_terms(clean_text, file_label, all_blind))

    if check_float_order and is_tex:
        n_floats, f_viols = check_tex_float_order(clean_text, file_label)
        report.floats_checked = n_floats
        report.violations.extend(f_viols)

    if metrics_json is not None or claims_json is not None:
        if metrics_json is None or claims_json is None:
            raise ValueError("Provide both --metrics-json and --claims-json together")
        n_claims, c_viols = check_claims_against_json(
            clean_text, file_label, metrics_json, claims_json
        )
        report.claims_checked = n_claims
        report.violations.extend(c_viols)

    if max_en_words is not None and report.word_counts["en_words"] > max_en_words:
        report.violations.append(
            Violation(
                gate="word-count",
                rule_id="max-en-words",
                location=file_label,
                matched=str(report.word_counts["en_words"]),
                message=f"English word count {report.word_counts['en_words']} exceeds cap {max_en_words}",
            )
        )
    if (
        max_zh_words is not None
        and report.word_counts["word_equiv_total"] > max_zh_words
    ):
        report.violations.append(
            Violation(
                gate="word-count",
                rule_id="max-zh-words",
                location=file_label,
                matched=str(report.word_counts["word_equiv_total"]),
                message=(
                    f"Word-equivalent count {report.word_counts['word_equiv_total']} "
                    f"exceeds cap {max_zh_words}"
                ),
            )
        )

    return report


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(
        description="Deterministic manuscript gate (two-layer lexicon, 1-hop JSON claims, float order, placeholders)."
    )
    ap.add_argument("--manuscript", required=True, help="Path to master .tex or .md manuscript")
    ap.add_argument(
        "--domain",
        action="append",
        default=[],
        help="Built-in Layer 1 domain lexicon name (e.g. meteorology); repeatable",
    )
    ap.add_argument(
        "--lexicon",
        help="Path to Layer 2 project lexicon YAML/JSON (may declare `extends:`)",
    )
    ap.add_argument(
        "--scripts",
        action="append",
        default=[],
        help="Plotting script file or directory to scan against lexicon; repeatable",
    )
    ap.add_argument("--metrics-json", help="Raw full-precision metrics JSON for 1-hop claim check")
    ap.add_argument("--claims-json", help="Claim-to-JSON mapping array for 1-hop check")
    ap.add_argument(
        "--check-float-order",
        action="store_true",
        help="Assert every .tex figure/table appears after its first \\ref mention",
    )
    ap.add_argument(
        "--check-blind",
        action="store_true",
        help="Check manuscript for anonymization leaks from blind_terms",
    )
    ap.add_argument(
        "--blind-term",
        action="append",
        default=[],
        help="Extra blind-review forbidden term; repeatable",
    )
    ap.add_argument(
        "--no-placeholders",
        action="store_true",
        help="Disable default TODO/TBD/[email] placeholder scan",
    )
    ap.add_argument("--max-en-words", type=int, help="Hard cap on English words")
    ap.add_argument("--max-zh-words", type=int, help="Hard cap on Word-equivalent total count")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    args = ap.parse_args(argv)

    try:
        report = run_gates(
            manuscript=Path(args.manuscript),
            domains=args.domain,
            project_lexicon=Path(args.lexicon) if args.lexicon else None,
            scripts=args.scripts,
            metrics_json=Path(args.metrics_json) if args.metrics_json else None,
            claims_json=Path(args.claims_json) if args.claims_json else None,
            check_float_order=args.check_float_order,
            check_blind=args.check_blind,
            extra_blind_terms=args.blind_term,
            check_placeholders_flag=not args.no_placeholders,
            max_en_words=args.max_en_words,
            max_zh_words=args.max_zh_words,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        payload = {
            "ok": report.ok,
            "manuscript": report.manuscript,
            "word_counts": report.word_counts,
            "rules_loaded": report.rules_loaded,
            "scripts_scanned": report.scripts_scanned,
            "floats_checked": report.floats_checked,
            "claims_checked": report.claims_checked,
            "violations": [v.__dict__ for v in report.violations],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        wc = report.word_counts
        verdict = "GATE PASS" if report.ok else f"GATE FAIL ({len(report.violations)} issues)"
        print(f"[{verdict}] {report.manuscript}")
        print(
            f"  rules={report.rules_loaded}  scripts={report.scripts_scanned}  "
            f"floats={report.floats_checked}  claims={report.claims_checked}"
        )
        print(
            f"  counts: en_words={wc['en_words']}  cjk_chars={wc['cjk_chars']}  "
            f"word_equiv_total={wc['word_equiv_total']}"
        )
        for v in report.violations:
            print(f"  - [{v.gate}/{v.rule_id}] {v.location}: {v.matched!r} — {v.message}")

    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
