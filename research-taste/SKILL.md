---
name: research-taste
description: >-
  Research discipline child branch of iteration-taste: guards scientific framing,
  domain-fundamentals pre-flight checks, experimental-control validity, academic
  manuscript drafting/slimming, and zero-context pre-submission review across
  English SCI and Chinese academic journals. Trigger whenever framing a research
  paper or hypothesis, checking whether baselines/claims hold up against domain
  fundamentals, drafting or slimming a manuscript or abstract, stripping engineering
  jargon or AI-sounding hedging, evaluating journal scope/tier fit, retargeting
  between English and Chinese journals, or running an independent pre-submission
  peer review ("写论文", "审论文", "压字数", "改摘要", "去AI味", "太像工程报告",
  "投哪个期刊", "不要依据强数据下结论", "独立审稿"). Routes to en-sci.md /
  zh-journal.md by publication language; hands off post-review rebuttals to
  paper-revision-cycle, ML iteration audits to algo-taste, figures to
  scipilot-figure-skill, and ctex→docx export to latex-to-word.
---

# Research Taste (Domain Pre-Flight, Claim Discipline & Manuscript Craft)

> Extends [iteration-taste](../iteration-taste/SKILL.md) (6 Universal Laws). Applies the same first-principles discipline to scientific inquiry, experimental validity, and publication — preventing weak premises, engineering-log manuscripts, and unverified claims.

---

## The 6 Research Taste Laws (Isomorphic to `iteration-taste`)

### 1. Domain Skill-Tree Pre-Flight (专业基本技能树前验 ← Law 1)
Before running formal experiments or drafting claims, verify the target discipline's 101 fundamentals so you neither misstate basic conventions nor overclaim trivial fixes:
- **Physical & Dimensional Consistency**: Check SI base dimensions ($L, M, T, I, \Theta, N, J$), unit homogeneity, valid physical domains, and the true degrees of freedom / known artifacts of the instrument or measurement. Fixing data-ingestion, timezone, or unit bugs is routine preprocessing (one sentence), never a scientific ablation.
- **Controlled Comparison (Ceteris Paribus)**: Hold information access (including domain-standard baselines such as persistence/climatology or standard clinical/statistical benchmarks), model capacity, and compute budget identical between baseline and treatment so only the tested mechanism varies.
- **Causality & Effective Sample Size**: Keep joins, scalers, and thresholds strictly causal with respect to deployment time; align training targets with downstream scoring windows; estimate uncertainty at the independent-unit/cluster level against a matched null rather than correlated sub-samples.

### 2. Falsify Before Polish & Scope Stop-Loss (先证伪再抛光 ← Law 2)
Stress-test the 2–3 load-bearing claims (confounders, out-of-time/out-of-domain generalization, and target-journal scope fit) in a cheap white-box loop *before* writing full prose or publication figures. If a headline thesis fails falsification, downgrade or re-scope immediately — never defend a broken premise by piling on extra tables or rhetoric.

### 3. Clean-Slate Narrative Over Paper Patch-Tax (去工程化与极简叙事 ← Law 3)
A manuscript is a standalone scientific argument, not a development changelog:
- Strip code identifiers (`snake_case` columns/parameters), internal stage/revision labels, raw database row counts, and dead-end ablations.
- Translate internal ML/engineering shorthand into the target discipline's standard terminology.
- Prose explains mechanisms and headline takeaways; tables hold exact multi-decimal matrices and confidence intervals — avoid duplicating every cell in both places.

### 4. Zero-Context Independent Review & Audit the Auditor (零上下文独立审稿 ← Law 4)
The authoring session carries confirmation bias. Before declaring a draft submission-ready, run a clean, zero-context adversarial review (separate thread or isolated worktree) that audits **code, raw outputs, plotting scripts, bibliography, and text jointly**. Symmetrically, when the author gives substantive critique on a draft, verify objectively which points hold up and which carry tradeoffs before bulk-editing files.

### 5. 1-Hop Source Truth (原始真值一跳锚定 ← Law 5)
Anchor every external fact directly to its immutable source — never copy or re-round from an earlier draft or memory:
- **Numbers**: verify programmatically against raw full-precision result files (eliminates double-rounding drift).
- **Figures**: every plotted error bar or uncertainty band must come from computed result files, never hardcoded constants.
- **References**: verify every DOI/metadata entry and confirm the cited source actually supports the specific claim attributed to it.
- **Journal formatting**: anchor to the journal's actual guidelines/template, never guesswork or hardcoded presets.

### 6. Two-Register Discipline & Honest Verification Boundary (双语体纪律与诚实边界 ← Law 6)
- **Evidence-proportional body vs. human-authored Abstract/Conclusions**: Keep titles neutral and descriptive. Put confounders, alternative explanations, and limitations plainly in **Results & Discussion**. Write **Abstract and Conclusions** as crisp, declarative human prose stating the central scientific tension, what was done, verified findings with numbers, and practical implication — never put meta-uncertainty ("cause cannot be determined", "remains uncertain") or stock AI filler into Abstracts or Conclusions.
- **Honest boundary**: Report explicitly what was verified vs. unverified (missing journal template, paywalled/domestic references left for author verification, Word layout not visually opened). Never claim "formatted and checked" when a gate was skipped.

---

## Publication Language Router (Load Only the Active Sheet)

| Target Venue | Reference to Load | Specific Journal Formatting Policy |
| :--- | :--- | :--- |
| **English SCI / international journals** | [references/en-sci.md](./references/en-sci.md) | Fetch the target journal's Author Guidelines / recent article; build a temporary per-project checklist (**never hardcode** into this skill). |
| **Chinese core / operational journals** | [references/zh-journal.md](./references/zh-journal.md) | **Actively ask the user** for the target journal's official template & 征稿简则 to build a temporary checklist (**never hardcode**); explicitly flag any unverified format items. |

---

## The 30-Second Research Taste Lens (Decision Handoff)

Before advancing from experiments to drafting, or from drafting to submission, summarize four slices:

1. **Domain Pre-Flight**: Physical/dimensional consistency, controlled comparison parity, causality, and effective sample size pass/fail.
2. **Claim Fit & Paper Patch-Tax**: Whether any conclusion outruns its evidence, or engineering/changelog debris remains in the narrative.
3. **1-Hop Audit & Independent Review**: Status of raw-precision number check, plotting-script check, DOI/claim check, and zero-context adversarial review.
4. **Honest Unverified Boundary**: Explicit list of items not directly verified (template, offline citations, visual render in Word/PDF).

---

## Hand-Offs (Zero Duplication)

- Algorithm/model iteration & AST Patch-Tax audit → **`algo-taste`**
- Formal reviewer-response cycle, rebuttals & submission bundle → **`paper-revision-cycle`**
- Publication figures → **`scipilot-figure-skill`** / **`geo-radar-figure`**
- Chinese `ctex` LaTeX → editable Word → **`latex-to-word`**
- ML theory proofs → **`math-proof`**
