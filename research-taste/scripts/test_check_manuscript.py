"""Unit tests for research-taste/scripts/check_manuscript.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import check_manuscript as cm  # noqa: E402


class CheckManuscriptTests(unittest.TestCase):
    def test_builtin_meteorology_yaml_parses_with_stdlib_and_default(self) -> None:
        rules_stdlib, _ = cm.load_lexicon_stack(
            domains=["meteorology"], force_stdlib=True
        )
        rules_default, _ = cm.load_lexicon_stack(
            domains=["meteorology"], force_stdlib=False
        )
        self.assertGreaterEqual(len(rules_stdlib), 12)
        self.assertEqual(
            [(r.id, r.pattern, r.scope) for r in rules_stdlib],
            [(r.id, r.pattern, r.scope) for r in rules_default],
        )

    def test_layer1_catches_domain_terms_and_scopes_abstract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "paper.tex"
            tex.write_text(
                "\n".join(
                    [
                        r"\begin{document}",
                        r"\begin{abstract}",
                        "基于受试者工作特征曲线下面积评估，降水开始前 3～1 h 液水增加，成因尚不能确定。",
                        r"\end{abstract}",
                        r"\section{Discussion}",
                        "成因尚不能确定，但液态水与相对作用特征曲线下面积在降水开始前 3 h 至前 1 h 表现稳健。",
                        "% 液水 in a TeX comment must be ignored",
                        r"\end{document}",
                    ]
                ),
                encoding="utf-8",
            )
            rep = cm.run_gates(
                manuscript=tex, domains=["meteorology"], force_stdlib_yaml=True
            )
            self.assertFalse(rep.ok)
            hit_ids = [v.rule_id for v in rep.violations]
            self.assertIn("zh-roc-clinical-mistranslation", hit_ids)
            self.assertIn("zh-liquid-water-shorthand", hit_ids)
            self.assertIn("zh-reverse-pre-window", hit_ids)
            # Abstract-only rule fires ONCE (in abstract), NOT in Discussion
            self.assertEqual(hit_ids.count("zh-abstract-meta-hedging"), 1)
            # Commented-out 液水 must not trigger a second hit
            self.assertEqual(hit_ids.count("zh-liquid-water-shorthand"), 1)

    def test_clean_manuscript_and_scripts_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tex = tmp_p / "clean.tex"
            tex.write_text(
                "\n".join(
                    [
                        r"\begin{document}",
                        r"\begin{abstract}",
                        "采用相对作用特征（ROC）曲线下面积（AUC）评估，降水开始前 3 h 至前 1 h 液态水路径抬升，r = 0.97。",
                        r"\end{abstract}",
                        r"\section{Results}",
                        r"结果如图~\ref{fig:1} 所示，共分析 183 次降水过程，起报时刻与准业务预警回算稳健。",
                        r"\begin{figure}\label{fig:1}\end{figure}",
                        r"\section{Discussion}",
                        "成因尚不能确定，有待外场观测试验进一步分析。",
                        r"\end{document}",
                    ]
                ),
                encoding="utf-8",
            )
            plot_py = tmp_p / "plot.py"
            plot_py.write_text(
                'ylabel = "液态水路径 (mm)"\n# 成因尚不能确定 is abstract-only so allowed here\n',
                encoding="utf-8",
            )
            metrics = tmp_p / "metrics.json"
            metrics.write_text(
                json.dumps({"sounding": {"iwv": {"r": 0.968}}, "n_events": 183}),
                encoding="utf-8",
            )
            claims = tmp_p / "claims.json"
            claims.write_text(
                json.dumps(
                    [
                        {
                            "label": "IWV r",
                            "json_path": "sounding.iwv.r",
                            "decimals": 2,
                            "pattern": r"r\s*=\s*([0-9]+\.[0-9]+)",
                        },
                        {
                            "label": "Event count",
                            "json_path": "n_events",
                            "decimals": 0,
                            "pattern": r"([0-9]+)\s*次降水过程",
                        },
                    ]
                ),
                encoding="utf-8",
            )

            rep = cm.run_gates(
                manuscript=tex,
                domains=["meteorology"],
                scripts=[str(plot_py)],
                metrics_json=metrics,
                claims_json=claims,
                check_float_order=True,
                max_zh_words=500,
            )
            self.assertTrue(rep.ok, msg=f"Unexpected violations: {rep.violations}")
            self.assertEqual(rep.claims_checked, 2)
            self.assertEqual(rep.floats_checked, 1)
            self.assertEqual(rep.scripts_scanned, 1)

    def test_layer2_extends_allow_retraction_scripts_blind_float_and_claims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            proj_yaml = tmp_p / "lexicon.project.yaml"
            proj_yaml.write_text(
                "\n".join(
                    [
                        "extends: meteorology",
                        "allow:",
                        "  - zh-ai-worth-noting",
                        "banned:",
                        "  - id: proj-retired",
                        '    pattern: "\\\\bOldIndex\\\\b"',
                        '    preferred: "retired metric"',
                        "    scope: all",
                        "blind_terms:",
                        '  - "Secret Institute"',
                    ]
                ),
                encoding="utf-8",
            )
            tex = tmp_p / "draft.tex"
            tex.write_text(
                "\n".join(
                    [
                        r"\begin{document}",
                        r"\begin{figure}\label{fig:early}\end{figure}",
                        "值得注意的是，作者来自 Secret Institute，使用 OldIndex 且 TODO 待补，r = 0.91。",
                        r"见图~\ref{fig:early}。",
                        r"\end{document}",
                    ]
                ),
                encoding="utf-8",
            )
            bad_plot = tmp_p / "plot_bad.py"
            bad_plot.write_text('plt.ylabel("液水路径")\n', encoding="utf-8")
            metrics = tmp_p / "m.json"
            metrics.write_text(json.dumps({"r": 0.97}), encoding="utf-8")
            claims = tmp_p / "c.json"
            claims.write_text(
                json.dumps(
                    [
                        {
                            "label": "corr",
                            "json_path": "r",
                            "decimals": 2,
                            "pattern": r"r\s*=\s*([0-9]+\.[0-9]+)",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            rep = cm.run_gates(
                manuscript=tex,
                project_lexicon=proj_yaml,
                scripts=[str(bad_plot)],
                metrics_json=metrics,
                claims_json=claims,
                check_float_order=True,
                check_blind=True,
                force_stdlib_yaml=True,
            )
            self.assertFalse(rep.ok)
            rule_ids = {v.rule_id for v in rep.violations}
            # Allowed rule must be suppressed
            self.assertNotIn("zh-ai-worth-noting", rule_ids)
            # All real defects must fire
            self.assertIn("proj-retired", rule_ids)
            self.assertIn("zh-liquid-water-shorthand", rule_ids)
            self.assertIn("placeholder-marker", rule_ids)
            self.assertIn("blind-leak", rule_ids)
            self.assertIn("float-before-first-ref", rule_ids)
            self.assertIn("number-mismatch", rule_ids)

    def test_cli_exit_codes_and_word_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "short.tex"
            tex.write_text(
                r"\begin{document}Humid haze reduces coastal visibility.\end{document}",
                encoding="utf-8",
            )
            rc = cm.main(
                [
                    "--manuscript",
                    str(tex),
                    "--domain",
                    "meteorology",
                    "--max-en-words",
                    "3",
                    "--json",
                ]
            )
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
