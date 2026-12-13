---
name: algo-taste
description: >-
  Guard algorithmic and ML iterations against Goodhart's Law, proxy-metric gaming,
  patch-soup accumulation, and evaluation-drift interference while preserving human
  research taste. Trigger whenever proposing model/algorithm improvements, comparing
  candidate architectures or losses, changing evaluation metrics/benchmarks, reviewing
  an experiment diff or ablation result, or deciding whether to keep/drop a direction
  — including "怎么提点", "选哪个方案", "指标涨了但效果不对", "换评估维度", "掉点了要不要放弃",
  "有没有刷指标/打补丁", or pre-merge review of ML/algorithm code.
---

# Algo Taste (Floor vs. Compass Protocol)

> Extends [iteration-taste](../iteration-taste/SKILL.md) (universal first-principles tradeoffs, Seesaw Ceiling Stop-Loss, Ruler Sanity, and 1-Hop Source Hygiene). Load the parent when choosing across fundamentally different model/pipeline paradigms or tackling non-ML route tradeoffs.

Automated benchmarks in ML and algorithm engineering are **lossy projections**, never lossless Lean kernels. Turning a lossy metric into an automated selection gate forces local hill-climbing (threshold tweaking, loss-soup, edge-case branches) and kills clean structural ideas whose first un-tuned run dips slightly.

Separate **what machines must refuse (Hard Floor)** from **how directions are chosen (Human Compass)**:

1. **Comparator Split (`Challenge` vs. `Solution`)**: Never mutate evaluation code (`eval/`, metrics, splits, seeds, benchmarks) and candidate algorithm code in the same iteration.
2. **Direction-Agnostic Hard Floor**: Machines may auto-reject **only** objective validity breaches (eval contamination, train/val/temporal leakage, silent NaN/overflow, broken physical/coordinate invariants) — **never** a temporary dip on a business metric.
3. **Mechanism Over Patch-Tax**: Prefer upstream inductive-bias/representation fixes ($\Delta\text{degrees of freedom} \le 0$) over downstream symptom patching (`clip`/`clamp`, magic thresholds, extra loss weights $\lambda_i$, special-case `if/else`).
4. **Driver vs. Orthogonal Mirrors**: Optimize at most **one** clean driver objective; keep newly discovered failure dimensions in **read-only Orthogonal Mirrors + 3–5 fixed Golden Cases** instead of constantly mutating the optimization target.

---

## Phase Router (Load Only the Active Sheet)

| Current Moment | Action & Reference Sheet |
| :--- | :--- |
| **1. Proposing or comparing algorithm / model ideas** (before coding) | Apply the Metric-Free Statement Test & Compression Ranking → read [01-triage-and-compression.md](./references/01-triage-and-compression.md) |
| **2. Adding, changing, or debugging evaluation metrics / splits** | Enforce Two-Commit Yardstick Isolation & Orthogonal Mirrors → read [02-eval-hygiene-and-mirrors.md](./references/02-eval-hygiene-and-mirrors.md) |
| **3. Reviewing an implemented change or experiment outcome** | Run [audit_iteration.py](./scripts/audit_iteration.py) first, then apply [03-post-run-verdict.md](./references/03-post-run-verdict.md) |

---

## Deterministic Diff & Yardstick Audit

Before judging any implemented algorithm/model iteration, run the zero-dependency AST + git diff auditor on the target repository:

```bash
python <path-to-algo-taste>/scripts/audit_iteration.py --repo <target-repo>
# Compare against a specific baseline commit/branch:
python <path-to-algo-taste>/scripts/audit_iteration.py --repo <target-repo> --base main
```

What `audit_iteration.py` computes from code (zero self-reported fields):
- **Yardstick Integrity**: `CLEAN_SOLUTION`, `CLEAN_YARDSTICK`, or `[CONTAMINATED_YARDSTICK]` (blocks metric claims when `Challenge` and `Solution` files change together).
- **Patch-Tax Ledger**: AST-derived `knob_delta` (new hyperparameters/defaults/CLI args), `branch_delta` (`if/elif/match` complexity), `magic_literals` (non-trivial numeric constants injected inside logic/losses), and `symptom_ops` (`clamp`/`clip`/`where`/threshold/smoothing patches).

---

## The 30-Second Taste Lens (Decision Handoff)

Never invent a synthetic "taste score". At any directional fork or post-run review, hand the human engineer **only** these four slices so human intuition makes the positive bet:

1. **Metric-Free Mechanism (1 sentence)**: State what representation, symmetry, conservation law, bottleneck, or complexity bound changed — *forbidden from naming any evaluation metric or loss weight*. If impossible, label `[Proxy-Patch]`.
2. **Computed Patch-Tax**: Report exact `net LOC`, `knob_delta`, `branch_delta`, new `magic_literals`, and `symptom_ops` from `audit_iteration.py`.
3. **Failure-Mode Shift (Golden Cases + Orthogonal Mirrors)**: Did the core structural failure move on the 3–5 hardest Golden Cases without degrading read-only Orthogonal Mirrors, or did output merely smooth/shift thresholds to flatter the mean?
4. **Basin Width Check**: For any new hyperparameter, state whether perturbing it by $0.5\times / 2\times$ preserves the qualitative behavior (flat basin) or collapses (needle spike).
