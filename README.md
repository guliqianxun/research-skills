# research-skills

**First-principles Agent Skills for rigorous ML and scientific research** — turning coding agents from metric-chasing patch generators into disciplined research collaborators.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158331.svg)](https://doi.org/10.5281/zenodo.25158331)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Skills: 9](https://img.shields.io/badge/Skills-9-2f6f4e.svg)](#skill-catalog)
[![Agent Compatible](https://img.shields.io/badge/Works%20With-Claude%20Code%20%7C%20Antigravity%20%7C%20Codex%20%7C%20Cursor-1f4e78.svg)](#quick-start)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](#verify-included-tools)

English | [简体中文](./README_zh.md)

---

## Why This Exists

AI coding agents are remarkably fast at running experiments and drafting papers — and remarkably prone to the same recurring failure modes:

| Recurring AI Research Failure | Skill | Mechanism |
|---|---|---|
| Stacking magic knobs, thresholds, and loss-soup to game a proxy metric | **[algo-taste](./algo-taste/SKILL.md)** | Zero-dependency AST diff auditor (`audit_iteration.py`) enforcing Yardstick Isolation (`Challenge` vs. `Solution`) and Patch-Tax accounting |
| Building on broken baselines, ignoring physical dimensions/causality, or writing "engineering-log" papers with AI-flavored abstracts | **[research-taste](./research-taste/SKILL.md)** | 4-branch router: Domain Skill-Tree Pre-Flight, zero-context parallel common-sense audit (`parallel-commonsense-audit.md`), two-layer YAML domain lexicons, zero-dependency `check_manuscript.py` gate, and EN/ZH drafting routes |
| Iterating blindly inside a bottleneck ceiling ("fix A, break B") | **[iteration-taste](./iteration-taste/SKILL.md)** | 6 Universal R&D Laws: first-principles tradeoffs, Seesaw Stop-Loss, Compression Ratio ranking, Ruler Sanity, and 1-Hop Source Hygiene |
| Unverified or hallucinated literature surveys with untraceable citations | **[literature-review](./literature-review/SKILL.md)** | Auditable multi-database funnel (`litreview.py` over OpenAlex/Crossref/Semantic Scholar) with evidence ledgers (`claims.tsv`) and automated audit checks |
| Drifted/double-rounded manuscript numbers, broken DOIs, or label leakage surviving review | **[paper-revision-cycle](./paper-revision-cycle/SKILL.md)** | Claim-to-code audit before prose edits, full-precision number & plotting-script checks, per-reviewer response letters, and submission bundles |
| Broken Chinese `ctex` LaTeX-to-Word exports (borderless tables, missing cross-refs, leaked `\zihao` commands) | **[latex-to-word](./latex-to-word/SKILL.md)** | 4-stage pipeline (`latex_to_docx.py`) producing editable `.docx` with live Word SEQ/REF fields, three-line tables, and project-local templates |
| Hand-wavy ML proofs, unverified math tutorials, or poorly profiled PyTorch architectures | **[math-proof](./math-proof/SKILL.md)** · **[math-exposition](./math-exposition/SKILL.md)** · **[torch-model-design](./torch-model-design/SKILL.md)** | Proof strategy matrices, verified-link expositions, and PyTorch 2.x / FSDP2 / `torch.compile` / `torchao` engineering references |

> **v2.0 Architecture Note:** The legacy FSM tracker `ai-research-manager` has been retired. Tracking status tables without governing premises or research taste created paperwork without catching bad baselines or patch-soup. v2.0 replaces it with the lean **`iteration-taste` → `algo-taste` + `research-taste`** protocol backed by deterministic code audits.

---

## Architecture

Every skill uses **progressive disclosure**: only YAML metadata stays in context; `SKILL.md` loads on trigger; `references/` and `scripts/` load or run strictly on demand.

```mermaid
flowchart TD
    IT["iteration-taste<br/>6 Universal R&D Laws & Domain Router"]

    IT --> AT["algo-taste<br/>Anti-Goodhart ML Iteration<br/>+ AST audit_iteration.py"]
    IT --> RT["research-taste<br/>Domain Pre-Flight & Manuscript Craft<br/>(Zero Hardcoded Journal Presets)"]

    RT --> EN["references/en-sci.md<br/>English SCI Route"]
    RT --> ZH["references/zh-journal.md<br/>Chinese Core / Operational Route"]
    RT --> PCA["references/parallel-commonsense-audit.md<br/>Zero-Context Domain-101 Reality Audit"]
    RT --> MG["references/manuscript-gate.md<br/>Two-Layer Lexicons + check_manuscript.py"]

    AT -.->|Models & Systems| TMD["torch-model-design<br/>PyTorch 2.x / FSDP2 / Profiling"]
    AT -.->|Theory & Bounds| MP["math-proof<br/>ML Theory Proofs"]
    MP -.->|Tutorials| ME["math-exposition<br/>Rigorous Math Exposition"]

    RT -.->|Literature Funnel| LR["literature-review<br/>OpenAlex/Crossref/S2 + litreview.py"]
    RT -.->|Post-Review Rebuttal| PRC["paper-revision-cycle<br/>Claim-to-Code Audit & Submission Pack"]
    ZH -.->|Editable .docx| L2W["latex-to-word<br/>ctex → Word + SEQ/REF + 3-Line Tables"]
```

---

## Skill Catalog

| Skill | Role | Executable Tools / Key References |
|---|---|---|
| **[iteration-taste](./iteration-taste/SKILL.md)** | Upper-layer R&D meta-protocol & domain router | 6 Universal Laws, Seesaw Stop-Loss, 30-Second Decision Handoff |
| **[algo-taste](./algo-taste/SKILL.md)** | ML & algorithm iteration hygiene (Floor vs. Compass) | [`audit_iteration.py`](./algo-taste/scripts/audit_iteration.py) (AST Patch-Tax & Yardstick Isolation), [`test_audit_iteration.py`](./algo-taste/scripts/test_audit_iteration.py), 3 phase sheets |
| **[research-taste](./research-taste/SKILL.md)** | Scientific framing, parallel common-sense audit & manuscript gate | [`check_manuscript.py`](./research-taste/scripts/check_manuscript.py) (2-layer YAML lexicons, 1-hop JSON claims, Word float order), [`test_check_manuscript.py`](./research-taste/scripts/test_check_manuscript.py), [`parallel-commonsense-audit.md`](./research-taste/references/parallel-commonsense-audit.md), [`manuscript-gate.md`](./research-taste/references/manuscript-gate.md), [`meteorology.yaml`](./research-taste/lexicons/meteorology.yaml), [`en-sci.md`](./research-taste/references/en-sci.md), [`zh-journal.md`](./research-taste/references/zh-journal.md) |
| **[literature-review](./literature-review/SKILL.md)** | Reproducible, auditable multi-database literature reviews | [`litreview.py`](./literature-review/scripts/litreview.py) (OpenAlex/Crossref/S2), strict writing protocol & claim-ledger audit |
| **[paper-revision-cycle](./paper-revision-cycle/SKILL.md)** | End-to-end journal peer-review revision workflow | Claim-to-code audit, response letter structure, submission bundle checklist |
| **[latex-to-word](./latex-to-word/SKILL.md)** | Chinese `ctex` LaTeX → editable Word (`.docx`) pipeline | [`latex_to_docx.py`](./latex-to-word/scripts/latex_to_docx.py), SEQ/REF postprocessors, OOXML three-line tables, [`failure-modes.md`](./latex-to-word/references/failure-modes.md) |
| **[math-proof](./math-proof/SKILL.md)** | Rigorous ML theory proof construction & verification | Proof templates, generative model theory (diffusion/flow matching), advanced tools |
| **[math-exposition](./math-exposition/SKILL.md)** | Rigorous bilingual mathematical concept exposition | Article scaffold template, figure sourcing & verified-link rules |
| **[torch-model-design](./torch-model-design/SKILL.md)** | PyTorch architecture, profiling, distributed & inference engineering | 6 deep reference guides (PyTorch 2.x, FSDP2, multimodal/temporal, `torchao`) |

---

## Quick Start

These skills are **tool-agnostic** Markdown + Python packages following the open Agent Skills convention (`<skill-name>/SKILL.md` with YAML frontmatter).

### Option 1: Clone and Link / Copy (Works Across All Agents)

```bash
git clone https://github.com/guliqianxun/research-skills.git
```

Copy or symlink the skill folders you need into your agent's skill directory:

| Agent / Tool | Skill Directory |
|---|---|
| **Claude Code** | `~/.claude/skills/` (global) or `<repo>/.claude/skills/` (project) |
| **Antigravity / Gemini / OpenCode / Codex** | `~/.agents/skills/` (global) or `<repo>/.agents/skills/` (project) |
| **Cursor / Windsurf / Cline** | Copy into project and reference `<skill>/SKILL.md` in custom rules |

> **Claude Code Marketplace:** This repository also includes [`.claude-plugin/marketplace.json`](./.claude-plugin/marketplace.json) so all 9 skills can be registered cleanly as a single plugin bundle.

### Verify Included Tools

Run the built-in tests and AST auditor directly (requires Python 3.10+, zero extra packages for `algo-taste` and `latex_to_docx.py` postprocessing; `pandoc` required for LaTeX → Word):

```bash
# Run algo-taste AST auditor tests
python -m pytest algo-taste/scripts/test_audit_iteration.py

# Run research-taste deterministic manuscript gate tests (zero third-party dependencies)
python research-taste/scripts/test_check_manuscript.py -v

# Audit your own ML repository against main for Patch-Tax & Yardstick Contamination
python algo-taste/scripts/audit_iteration.py --repo /path/to/your/repo --base main

# Run two-layer lexicon + float-order + placeholder check on a manuscript
python research-taste/scripts/check_manuscript.py --manuscript path/to/main.tex --domain meteorology --check-float-order
```

---

## Example Prompts

- **Pre-experiment & algorithm review:** *"Run `algo-taste` on my current branch against `main` — check if we accumulated patch-tax or contaminated the evaluation yardstick."*
- **Paper framing & adversarial self-review:** *"Use `research-taste` to run a domain fundamentals pre-flight on our baselines, check for statistical confounders, and audit whether the abstract reads like a human-authored paper."*
- **Literature review:** *"Run `literature-review` to scope, retrieve, screen, and audit a traceable survey on X."*
- **Journal revision:** *"We received R1 reviewer comments. Follow `paper-revision-cycle`: audit every claim against the code first, then plan the response letters."*
- **Chinese LaTeX → Word:** *"Export `manuscript.tex` to an editable `.docx` with `latex-to-word` using my journal's `template.docx` and verify cross-references and three-line tables."*

---

## Cite This Repository

Archived on Zenodo with a permanent DOI:
- **All versions (Concept DOI):** [`10.5281/zenodo.25158331`](https://doi.org/10.5281/zenodo.25158331)
- **Version `v2.0.0`:** [`10.5281/zenodo.25158332`](https://doi.org/10.5281/zenodo.25158332)

GitHub also renders APA and BibTeX automatically via [**`CITATION.cff`**](./CITATION.cff) (*"Cite this repository"* in the right sidebar):

```bibtex
@software{liu2026researchskills,
  author       = {Liu, Zhiheng},
  title        = {research-skills: First-Principles Agent Skills for Rigorous ML and Scientific Research},
  year         = {2026},
  version      = {2.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25158331},
  url          = {https://doi.org/10.5281/zenodo.25158331}
}
```

Or cite in Markdown / project docs:

```markdown
Research workflow powered by [research-skills](https://github.com/guliqianxun/research-skills) (`iteration-taste`, `algo-taste`, `research-taste`).
```

---

## Contributing & License

Contributions that improve first-principles rigor, deterministic checks, or cross-tool compatibility are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md).

Released under the [MIT License](./LICENSE).
