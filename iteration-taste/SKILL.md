---
name: iteration-taste
description: >-
  Upper-layer meta-protocol and domain router for iterative R&D, technical route
  selection, first-principles tradeoff analysis, evaluation hygiene, and anti-patch-tax
  exploration across ANY engineering, AI-workflow, research, or creative-tooling domain.
  Trigger whenever selecting between competing technical routes, diagnosing why an
  approach hits a bottleneck or "impossible triangle" ("技术路线怎么选", "行业成熟方案是什么",
  "受限于工具/能力怎么选", "修A坏B/按住葫芦浮起瓢", "总是在打补丁"), designing an
  evaluation yardstick or auditing whether a detector/metric is trustworthy, running a
  multi-iteration retrospective ("复盘/沉淀规律"), or tackling a new domain that has no
  specialized `*-taste` child skill yet. Routes into domain child skills (`algo-taste`,
  `research-taste`, `visual-taste`, `code-invariants`, `architect`) when applicable, and
  falls back to its 6 Universal Laws directly when no domain skill exists. Do NOT use for routine bug
  fixes, simple API/syntax lookups, straightforward coding along an already-decided
  route, formatting/conversion tasks, or narrow pre-commit code reviews that should
  trigger `code-invariants` directly.
---

# Iteration Taste (Universal R&D Meta-Protocol & Domain Router)

Across ML research, game art pipelines, AI workflows, and systems engineering, iterations fail in the exact same way: teams skip understanding **why** a bottleneck exists, stack local patches against a structural ceiling, and trust lossy proxy metrics until complexity explodes.

This skill holds the **domain-agnostic laws** shared above specialized craft skills (`algo-taste`, `research-taste`, `visual-taste`, `code-invariants`, `architect`). Use it both as the **entry router** for route selection / exploration and as the **standalone fallback** whenever no domain-specific child skill exists.

---

## Domain Router (Check First — Fallback to the 6 Universal Laws)

Always apply **Law 1 (First-Principles Bottleneck & Tradeoff Map)** first during route selection, then check if a domain specialist exists:

| Task / Domain Signal | Specialist Child Skill to Load | How It Composes |
| :--- | :--- | :--- |
| **ML, models, losses, training dynamics, benchmarks** | [algo-taste](../algo-taste/SKILL.md) | Adds AST `audit_iteration.py`, hyperparameter co-adaptation, loss-soup & basin-width audits |
| **Game visuals, VFX, shaders, 2D/3D character & sprite animation** | `visual-taste` *(external, if installed)* | Adds `audit_visual_patch.py`, `audit_value_hierarchy.py`, SAFS axioms, 5-layer ladder & character/FX craft |
| **Codebase structure, dependencies, multi-file refactors, pre-commit review** | `code-invariants` *(external, if installed)* | Adds `route_diff_signals.py`, DAG, hierarchy, defaults vs. fake defense, lifecycle symmetry |
| **Backend, distributed systems, async workloads, compute isolation, deployment** | `architect` *(external, if installed)* | Adds failure resilience, API-first contracts, observability & container isolation |
| **Scientific papers, domain pre-flight, experimental validity, manuscript drafting & review** | [research-taste](../research-taste/SKILL.md) | Adds Domain Skill-Tree Pre-Flight (dimensions, controls, causality/$N_{\text{eff}}$), Two-Register discipline, EN/ZH routing & zero-context review |
| **Unmapped / New / Cross-Domain R&D** (AI agent workflows, audio/DSP, hardware, data pipelines, novel toolchains) | **No child skill — stay here** | **Fallback**: Execute the **6 Universal Laws** + **30-Second Universal Decision Handoff** below directly. Only spin out a new child skill after the domain repeats (`Rule of Three`). |

---

## The 6 Universal Laws

### 1. First-Principles Bottlenecks & Industry Priors (原理级 Tradeoff 与行业先验)
An "Impossible Triangle" is never mystical — it comes from a **concrete physical, mathematical, or architectural bottleneck** (e.g., 2D diffusion lacking temporal attention; isotropic triangle soup lacking joint edge-flow; pixel L2 averaging peaks under phase uncertainty; memory-bandwidth vs. latency physics).
- **Teach & Verify the Why**: Before experimenting, name the underlying bottleneck causing the tradeoff — beginners and agents alike must learn *why* the wall exists so they stop fighting physics with prompts or parameter tweaks.
- **Map Proven Industry Solutions**: Survey how mature industry routes each **deliberately sacrifice one corner** to make the other two scalable, so you don't spend days reinventing a 20-year-old solved (or disproven) wheel.
- **Match Owner Constraints**: Choose which corner *you* intentionally trade away given actual hardware, tooling, budget, and team skills — before writing production code.

### 2. Direction-Finding vs. Consolidation & Seesaw Stop-Loss (异构定方向，跷跷板停损)
Never mix **Direction-Finding Mode** (comparing structurally distinct route families) with **Consolidation Mode** (polishing inside a validated route).
- **Protected Exploration (Don't Kill Clean Ideas Too Early)**: Never auto-discard a zero-patch-tax structural mechanism just because Try #1 dipped on an un-tuned baseline.
- **Seesaw Stop-Loss (Don't Patch Past a Ceiling)**: Symmetrically, when fixing Failure Mode A reliably breaks Orthogonal Mirror B across `≥ 2` clean attempts (*"按住葫芦浮起瓢"* — e.g., parallel frames jump style/cloth vs. chained frames drift pose), diagnose an **architectural ceiling**. Stop local patching immediately and switch route family or renegotiate the tradeoff.

### 3. Floor vs. Compass & Mechanism over Patch-Tax (硬底线 vs 人罗盘，机制优于补丁税)
Separate **objective validity invariants** machines must auto-reject (**Hard Floor**: leakage, NaN, broken coordinates, license violations, truncated cycles) from **positive direction choice** reserved for the human (**Compass**).
- **Compression Ratio Ranking**: Prefer interventions maximizing $\frac{\text{Distinct Failure Modes Resolved}}{\text{New Degrees of Freedom (knobs / layers / clocks / branches)}}$ — subtractive fixes ($\Delta \le 0$) and upstream structural constraints beat downstream patch-soup.
- **Proxy-Free Statement Test**: State the proposed change in one sentence naming the physical/computational mechanism **without citing the target proxy metric or saying "to make it pop/score higher"**. If impossible, label it `[Proxy-Patch]`.

### 4. Clean Yardstick, Sub-Object Granularity & Ruler Sanity (尺子隔离、子对象粒度与验尺先于信尺)
- **Comparator Split (`Challenge` vs. `Solution`)**: Never mutate evaluator logic and candidate implementation in the same step/commit; separate **Hard Floor**, **1 Primary Driver**, and **Read-Only Orthogonal Mirrors + 3–5 fixed Golden Cases** instead of cramming everything into a weighted composite score.
- **Sub-Object / Slice Granularity**: Macro aggregate metrics (whole-image IoU, dataset RMSE/F1) hide localized catastrophes (a garment flipping Z-order in 1 frame, extreme peaks vanishing, rare slices collapsing). Promote critical sub-objects or failure slices to **first-class segmented verification objects**.
- **Audit the Auditor (Ruler Sanity Check)**: Every automated detector, vision model, or LLM judge is itself fallible. Before trusting a chart or score, spot-check its raw outputs/overlays on 3–5 Golden Cases and explicitly flag where the ruler itself misfires.

### 5. 1-Hop Clean Source Hygiene (原始真值一跳锚定)
Strictly separate **Canonical Clean Ground Truth**, **Derived Intermediates**, and **Failure/Counter-Example Media**.
- Anchor each iteration in **1 hop** directly to immutable clean source truth.
- Never feed failure-comparison artifacts or multi-hop degraded outputs (`v1 → v2 → v3`) back as reference inputs (prevents silent drift, error compounding, and model collapse).

### 6. White-Box Closure First & Honest Verification Scope (白盒闭环先行，边界如实汇报)
- **Decouple Structural Closure from High-Cost Polish**: Validate the end-to-end skeleton (complete action cycle, data/gradient flow, timing/trajectory, teardown symmetry) in a cheap white-box representation *before* spending heavy compute, API budget, or visual polish.
- **Internal Rejection & Honest Reporting**: Reject visibly broken or truncated candidates internally rather than dumping broken options on the user. Always state explicitly what was verified directly vs. unobserved (e.g., static sheet checked vs. live playback not watched; exit code 0 vs. real-world behavior).

---

## The 30-Second Universal Decision Handoff (Fallback Output Format)

When operating directly in `iteration-taste` (no child skill matched) or at any cross-paradigm fork, hand the human decision-maker four crisp slices — never invent a synthetic composite score:

1. **First-Principles Bottleneck & Tradeoff Map**: What physical/architectural constraint creates the tradeoff, what proven industry routes exist, and which corner each route trades away.
2. **Mechanism & Patch-Tax Verdict**: One proxy-free sentence stating what structurally changed, plus net complexity delta (new knobs, branches, stages, or dependencies) and whether a **Seesaw Ceiling** has been hit.
3. **Yardstick & Ruler Sanity**: Hard Floor pass/fail, Orthogonal Mirror & Golden-Case shift (including sub-object/slice checks), and any verified blind spots in the automated ruler itself.
4. **Honest Verification Boundary & Next Fork**: Clearly state what was vs. was not directly observed, and offer structurally distinct route options (never stealth patches or premature wrap-up).

---

## Behavioral Calibration (One-Shot vs. Negative-Shot)

Keep these two cross-domain contrasts as behavioral anchors (avoid overfitting to any single domain):

- **Route Ceiling & Seesaw Stop-Loss**:
  - ❌ *Negative*: Independent runs break cross-step consistency while chained runs drift structure — respond by writing longer prompts, adding post-hoc smoothing/clamps, and iterating `v12 → v20` inside the same paradigm.
  - ✅ *Positive*: Name the first-principles bottleneck (e.g., lack of shared state/temporal attention), call a **Seesaw Ceiling**, halt local patching, map 3 proven industry route families with the exact tradeoff corner each sacrifices, and match them to the owner's actual tools/constraints.
- **Sub-Object Granularity & Ruler Sanity**:
  - ❌ *Negative*: Report *"aggregate score rose and script exited 0"* as proof of quality, overlooking localized collapse on a key sub-object/slice or an automated detector/LLM-judge silently misfiring on hard inputs.
  - ✅ *Positive*: Promote the failing sub-object/slice into a standalone immutable verifier, inspect raw detector overlays on 3–5 Golden Cases *before* trusting charts (flagging unreliable segments inline), and state explicitly what was observed directly vs. unverified.
