# 02. Evaluation Hygiene & Orthogonal Mirrors (Changing the Yardstick)

When an existing metric reveals a blind spot (e.g., MSE rewards blurry predictions, accuracy hides tail latency, validation split misses regime shift), haphazardly editing the evaluation suite warps subsequent design choices.

## 1. The Comparator Split (`Challenge` vs. `Solution`)

Keep two physically distinct territories in the repository:

- **Trusted Yardstick (`Challenge`)**: Data splits, preprocessing constants, evaluation metrics, statistical tests, Golden Case IDs, and physical/numerical sanity assertions (`eval/`, `benchmarks/`, `tests/`).
- **Candidate Implementation (`Solution`)**: Model architecture, training losses, optimizers, inference algorithms (`src/`, `models/`, `train/`).

**Two-Commit Isolation Rule**:
Never edit `Challenge` and `Solution` in the same commit or experiment step. When adding or fixing an evaluation dimension:
1. Commit the `Challenge` update alone.
2. Re-score the frozen baseline(s) on the updated `Challenge` first.
3. Only after the baseline trajectory is re-anchored may `Solution` iterations resume.

## 2. Three-Tier Metric Architecture (Preventing Eval Drift)

Do **not** cram every newly discovered failure mode into a weighted composite score $S = w_1 M_1 + w_2 M_2 + w_3 M_3$ or into the training loss. Composite targets create arbitrary weight-sensitivity and encourage gaming whichever term has the steepest gradient.

Partition checks into three non-overlapping roles:

| Tier | Role | Automated Gate? | Examples |
| :--- | :--- | :--- | :--- |
| **1. Hard Floor** | Objective, direction-agnostic validity invariants | **YES (`exit 1`)** | Zero train/val/test overlap; pinned split hash; zero silent `NaN`/`Inf`; coordinate/unit/orientation match; `Challenge` untouched. |
| **2. Primary Driver** | The single clean objective steering training or search | **NO** (track trajectory) | Cross-entropy, proper scoring rule, CRPS, exact runtime complexity exponent. |
| **3. Orthogonal Mirrors + Golden Cases** | Read-only diagnostic lenses exposing Goodhart tradeoffs | **NO** (never optimize directly) | Peak intensity preservation vs. spatial RMSE; false-alarm ratio vs. hit rate across fixed thresholds; OOD regime error; P99 latency & parameter count; **3–5 fixed Golden Cases** rendered side-by-side. |

When domain understanding evolves, **add an Orthogonal Mirror or a new Golden Case** rather than mutating the Primary Driver every iteration. This preserves historical comparability while immediately exposing metric-gaming.

## 3. Sub-Object Granularity, Ruler Sanity & 1-Hop Source Hygiene

- **Sub-Object / Slice Granularity**: Macro aggregates (whole-dataset RMSE/F1, whole-frame IoU) hide localized collapse (extreme convective cores smeared out, tail slices failing, a secondary object breaking). Promote recurring localized failure modes into **explicit segmented/sliced verification objects**.
- **Audit the Auditor (Ruler Sanity Check)**: Never treat an automated metric, detector, or LLM judge as infallible — spot-check raw predictions/overlays on 3–5 Golden Cases to verify the evaluator itself isn't mis-aligning coordinates, swapping classes, or gaming tokenization, and explicitly flag unreliable regimes.
- **1-Hop Clean Source Hygiene**: Beyond train/val leakage, never feed multi-hop degraded synthetic intermediates (`v1 → v2 → v3`) or failure-comparison artifacts back as pseudo-ground-truth; anchor iterative training/distillation directly to immutable clean source truth.

## 4. Pre-Freeze Challenge Validity (Before Locking the Yardstick)

Comparator Split prevents mutating the yardstick mid-iteration, but cannot rescue a yardstick that was biased from day one. Before freezing `Challenge`:

1. **Physical & Dimensional Consistency**: Verify units, physical dimensions (SI base quantities), and valid ranges across all inputs and targets; data-parsing/unit fixes belong in preprocessing, never in method ablations.
2. **Controlled Comparison (Single-Variable Parity)**: Hold information access (including domain-standard baselines like persistence/climatology), model capacity, and compute budget identical across baseline and treatment so only the tested mechanism varies.
3. **Causal Alignment & Effective Sample Size**: Keep joins, scalers, and thresholds strictly causal with respect to deployment time, align training targets with downstream scoring windows, and estimate uncertainty at the independent-episode/cluster level rather than correlated sub-samples.

For full scientific framing and manuscript verification, compose with [research-taste](../../research-taste/SKILL.md).
