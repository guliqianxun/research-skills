---
name: research-taste
description: >-
  Scientific paper taste and pre-submission gate (child of iteration-taste):
  guards framing, parallel zero-context common-sense audits, two-layer domain
  lexicons, deterministic manuscript checks, and EN/ZH drafting/slimming.
  Trigger on paper framing, physical/meteorological sanity checks ("平行常识检查",
  "气象常识"), domain lexicons ("领域词袋", "术语检查", "去翻译腔"), manuscript
  gates ("check_manuscript", "投稿前机检"), drafting/slimming/blind review
  ("写论文", "审论文", "压字数", "改摘要", "去AI味", "独立审稿"), journal fit,
  or critique review. Hands off rebuttals to paper-revision-cycle, ML diffs to
  algo-taste, figures to scipilot-figure-skill, and Word export to latex-to-word.
---

# Research Taste (Domain Pre-Flight, Claim Discipline & Manuscript Craft)

> Extends [iteration-taste](../iteration-taste/SKILL.md) (6 Universal Laws). Applies first-principles discipline to scientific inquiry, parallel common-sense auditing, and publication — preventing weak premises, engineering-log manuscripts, terminology drift, and unverified claims.

---

## The 6 Research Taste Laws (Isomorphic to `iteration-taste`)

### 1. Domain Skill-Tree Pre-Flight (专业基本技能树前验 ← Law 1)
Before running formal experiments or locking claims, verify the target discipline's 101 fundamentals against raw data and physical reality:
- **Physical, Geometric & Dimensional Consistency**: Check SI dimensions, unit homogeneity, valid physical domains, viewing/sampling geometry (e.g., upwind coverage, elevation parity, near-field floor), time base, and known instrument artifacts. Fixing data-ingestion, timezone, or unit bugs is routine preprocessing (one sentence), never a scientific ablation.
- **Controlled Comparison (Ceteris Paribus)**: Hold information access (including domain-standard baselines such as persistence/climatology or standard statistical benchmarks), model capacity, and compute budget identical between baseline and treatment so only the tested mechanism varies.
- **Causality & Effective Sample Size**: Keep joins, scalers, and thresholds strictly causal with respect to deployment time; align training targets with downstream scoring windows; estimate uncertainty at the independent-unit/cluster level against a matched null rather than correlated sub-samples.

### 2. Falsify Before Polish & Scope Stop-Loss (先证伪再抛光 ← Law 2)
Stress-test the 2–3 load-bearing claims (confounders, out-of-time/out-of-domain generalization, and target-journal scope fit) in a cheap white-box loop *before* writing full prose or publication figures. If a draft's abstract stays contorted across edits, check whether two distinct theses were crammed into one paper — cut scope or downgrade the claim rather than piling on extra tables or rhetoric.

### 3. Clean-Slate Narrative Over Paper Patch-Tax (去工程化与极简叙事 ← Law 3)
A manuscript is a standalone scientific argument, not a development changelog:
- Strip code identifiers (`snake_case` columns/parameters), internal stage/revision labels (`Phase 0`, `P0`, `V1/V2`), raw database row counts, and dead-end ablations.
- Enforce the target discipline's standard lexicon across **both prose and plotting scripts** — never mix clinical/ML translationese with domain terminology.
- Prose explains mechanisms and headline takeaways; tables hold exact multi-decimal matrices and confidence intervals — avoid duplicating every cell in both places.

### 4. Parallel Zero-Context Audit & Audit the Auditor (平行零上下文审稿 ← Law 4)
The authoring session carries tunnel vision. Before submission, run **two separate** zero-context checks in an isolated thread or read-only subagent: (a) traditional peer review, and (b) an orthogonal **parallel common-sense audit** against raw data, maps, and discipline standards. Symmetrically, whenever a reviewer or collaborator gives substantive critique, verify each point objectively against code and raw data before editing.

### 5. 1-Hop Source Truth & Deterministic Gate (原始真值一跳锚定 ← Law 5)
Move repeatable verification out of LLM memory into deterministic scripts anchored 1 hop from immutable sources:
- **Numbers & figures**: verify programmatically against raw full-precision result JSON/NPZ files (eliminates double-rounding drift and hardcoded error bars).
- **Lexicon & retraction anti-regression**: assert zero hits on banned translationese, retired claims, and placeholders via two-layer YAML lexicons (`scripts/check_manuscript.py`).
- **References & templates**: verify every DOI/metadata entry and anchor formatting to the target journal's actual guidelines — never hardcode a journal preset into this skill.

### 6. Two-Register Discipline & Honest Verification Boundary (双语体纪律与诚实边界 ← Law 6)
- **Evidence-proportional body vs. human-authored Abstract/Conclusions**: Keep titles neutral and descriptive. Put confounders, alternative explanations, and limitations plainly in **Results & Discussion**. Write **Abstract and Conclusions** as crisp, declarative human prose stating the central scientific tension, scope, verified quantitative findings, and practical implication — never put meta-hedging (*"remains uncertain"*, *"成因尚不能确定"*) or raw operational dates into Abstracts or Conclusions.
- **Honest boundary**: Explicitly separate what was verified directly from what was not checked (e.g., paywalled/CNKI references, visual layout opened in Word/WPS, on-site terrain confirmation).

---

## Branch Router (Load Only the Active Sheet — Never Load All)

Keep context lean by loading **only** the reference sheet that matches the current task:

| Task / Mode | Reference to Load | Execution Scope |
| :--- | :--- | :--- |
| **Drafting / slimming an English SCI paper** | [references/en-sci.md](./references/en-sci.md) | Authoring session |
| **Drafting / slimming a Chinese core journal paper** (incl. PDF annotation loop & Word float order) | [references/zh-journal.md](./references/zh-journal.md) | Authoring session |
| **Parallel common-sense / domain-101 audit** (physical, geographic, temporal, attrition sanity) | [references/parallel-commonsense-audit.md](./references/parallel-commonsense-audit.md) | **Isolated zero-context session or read-only subagent only** |
| **Setting up or running deterministic manuscript checks & two-layer lexicons** | [references/manuscript-gate.md](./references/manuscript-gate.md) | Run [scripts/check_manuscript.py](./scripts/check_manuscript.py) + load domain YAML from `lexicons/` on demand |

---

## The 30-Second Research Taste Lens (Decision Handoff)

Before advancing from experiments to drafting, or from drafting to submission, report four crisp slices:

1. **Domain Pre-Flight & Common-Sense Audit**: Physical/geometric/geographic consistency, controlled comparison parity, causality, sample attrition funnel, and effective sample size pass/fail.
2. **Claim Fit & Paper Patch-Tax**: Whether any conclusion outruns its evidence, two theses are tangled in one draft, or engineering/changelog debris remains.
3. **Deterministic Gate & Independent Review**: Exit status of `check_manuscript.py` (1-hop numbers, two-layer lexicon, placeholders, word count) plus status of zero-context peer review and parallel common-sense audit.
4. **Honest Unverified Boundary**: Explicit list of items not directly verified (template rules, offline citations, native Word/WPS visual open, on-site ground truth).

---

## Hand-Offs (Zero Duplication)

- Algorithm/model iteration & AST Patch-Tax audit → **`algo-taste`**
- Formal journal reviewer-response cycle, rebuttals & submission bundle → **`paper-revision-cycle`**
- Publication figures → **`scipilot-figure-skill`** / **`geo-radar-figure`**
- Chinese `ctex` LaTeX → editable Word → **`latex-to-word`**
- ML theory proofs → **`math-proof`**
