#!/usr/bin/env python3
"""Self-tests for audit_iteration.py across Comparator split and AST Patch-Tax scenarios."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_iteration as ai  # noqa: E402


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _init_baseline_repo(tmp: Path) -> Path:
    _git(tmp, "init")
    _git(tmp, "config", "user.email", "test@example.com")
    _git(tmp, "config", "user.name", "Tester")

    (tmp / "eval").mkdir()
    (tmp / "models").mkdir()

    (tmp / "eval" / "metrics.py").write_text(
        "def compute_csi(pred, target):\n"
        "    hits = ((pred > 0.5) & (target > 0.5)).sum()\n"
        "    return hits\n",
        encoding="utf-8",
    )
    (tmp / "models" / "forecaster.py").write_text(
        "class Forecaster:\n"
        "    def __init__(self, hidden_dim: int = 64, dropout: float = 0.25):\n"
        "        self.hidden_dim = hidden_dim\n"
        "        self.dropout = dropout\n\n"
        "    def forward(self, x):\n"
        "        if x is None:\n"
        "            return 0.0\n"
        "        return x * 0.5\n",
        encoding="utf-8",
    )
    _git(tmp, "add", ".")
    _git(tmp, "commit", "-m", "baseline")
    return tmp


class AuditIterationTests(unittest.TestCase):
    def test_detects_contaminated_yardstick(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _init_baseline_repo(Path(td))
            # Mutate both eval/ and models/ simultaneously
            (repo / "eval" / "metrics.py").write_text(
                "def compute_csi(pred, target):\n"
                "    hits = ((pred > 0.3) & (target > 0.3)).sum()\n"
                "    return hits\n",
                encoding="utf-8",
            )
            (repo / "models" / "forecaster.py").write_text(
                "class Forecaster:\n"
                "    def __init__(self, hidden_dim: int = 128):\n"
                "        self.hidden_dim = hidden_dim\n",
                encoding="utf-8",
            )
            report = ai.audit_repository(repo)
            self.assertEqual(report["yardstick"], "CONTAMINATED_YARDSTICK")
            self.assertIn("[CONTAMINATED_YARDSTICK]", report["signals"])

    def test_detects_patch_tax_and_symptom_ops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _init_baseline_repo(Path(td))
            # Classic Goodhart patch: add 2 knobs, branches, magic constants, and clamp/where
            (repo / "models" / "forecaster.py").write_text(
                "import torch\n\n"
                "class Forecaster:\n"
                "    def __init__(self, hidden_dim: int = 64, dropout: float = 0.25, "
                "high_weight: float = 2.35, post_thresh: float = 0.42):\n"
                "        self.hidden_dim = hidden_dim\n"
                "        self.dropout = dropout\n"
                "        self.high_weight = high_weight\n"
                "        self.post_thresh = post_thresh\n\n"
                "    def forward(self, x):\n"
                "        if x is None:\n"
                "            return 0.0\n"
                "        out = x * 0.5\n"
                "        if out.mean() > 0.37:\n"
                "            out = out * 1.18\n"
                "        out = torch.where(out > 0.63, out * self.high_weight, out)\n"
                "        return torch.clamp(out, 0.0, 1.0)\n",
                encoding="utf-8",
            )
            report = ai.audit_repository(repo)
            self.assertEqual(report["yardstick"], "CLEAN_SOLUTION")
            self.assertIn("[PATCH_TAX_HIGH]", report["signals"])
            self.assertIn("[SYMPTOM_LOCUS]", report["signals"])
            pt = report["patch_tax"]
            self.assertEqual(pt["knob_delta"], 2)
            self.assertGreaterEqual(pt["branch_delta"], 1)
            magic_vals = {m["value"] for m in pt["magic_literals"]}
            self.assertIn("0.37", magic_vals)
            self.assertIn("1.18", magic_vals)
            self.assertIn("0.63", magic_vals)
            sym_ops = {s["op"] for s in pt["symptom_ops"]}
            self.assertIn("where()", sym_ops)
            self.assertIn("clamp()", sym_ops)

    def test_detects_compression_win(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = _init_baseline_repo(Path(td))
            # Subtractive / unifying mechanism: remove special-case branch and extra knob
            (repo / "models" / "forecaster.py").write_text(
                "class Forecaster:\n"
                "    def __init__(self, hidden_dim: int = 64):\n"
                "        self.hidden_dim = hidden_dim\n\n"
                "    def forward(self, x):\n"
                "        return x * 0.5\n",
                encoding="utf-8",
            )
            report = ai.audit_repository(repo)
            self.assertEqual(report["yardstick"], "CLEAN_SOLUTION")
            self.assertIn("[COMPRESSION_WIN]", report["signals"])
            self.assertEqual(report["patch_tax"]["knob_delta"], -1)
            self.assertEqual(report["patch_tax"]["branch_delta"], -1)


if __name__ == "__main__":
    unittest.main()
