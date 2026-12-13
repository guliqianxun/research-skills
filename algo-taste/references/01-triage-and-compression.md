# 01. Idea Triage & Mechanism Compression (Pre-Code)

Strong models default to proposing high-probability local nudges ("add an auxiliary loss $\lambda L_{\text{aux}}$", "tune class weights", "add a post-processing threshold", "stack another attention block"). Intercept those habits before writing code.

## 1. The Metric-Free Statement Test

Every candidate idea must first be stated in **one sentence describing the underlying generative/computational mechanism**, without mentioning any evaluation metric (`CSI`, `F1`, `RMSE`, `BLEU`, `mAP`) or loss multiplier.

| Candidate Framing | Diagnosis | Verdict |
| :--- | :--- | :--- |
| *"Multiply gradients by 2.5 when target > 40 so high-value recall rises."* | Cannot explain *why* errors occur without naming the score target; bakes threshold bias into weights. | **`[Proxy-Patch]`** — Demote; use only as a temporary diagnostic probe. |
| *"Replace L2 regression in pixel space with transport/advection in velocity space so sharp cores translate instead of averaging toward zero."* | Explains the structural cause (conditional mean under phase uncertainty blurs peaks) independently of which metric measures sharpness. | **`[Mechanism]`** — Prioritize even if first prototype needs optimization tuning. |

## 2. Rank by Compression Ratio, Not Expected Nudge Speed

Order candidate directions by $\frac{\text{Distinct Failure Modes Explained}}{\text{New Tunable Degrees of Freedom}}$:

1. **Subtractive Fix (`knobs < 0` or `branches < 0`)**: Removing a broken normalization, leaky padding, aliasing downsample, or wrong independence assumption that caused downstream patches to exist in the first place.
2. **Zero-Knob Inductive Bias (`knobs == 0`)**: Enforcing a domain symmetry (equivariance, monotonicity, conservation, scale invariance, causal masking) or exact algorithmic reduction.
3. **Bounded Structural Addition (`knobs == 1`, interpretable physical/capacity scale)**: Adding one well-defined capacity or resolution parameter with predictable monotonic behavior.
4. **Additive Loss-Soup / Heuristic Branching (`knobs >= 2`)**: Combining competing penalties $\sum_i \lambda_i L_i$ or case-splitting input regimes. Reject during exploration unless upstream causes are provably exhausted.

## 3. Pre-Flight Premise Check & Ceiling Triage (Premises = Conclusions)

1. **First-Principles Bottleneck & Tradeoff Check**: Before building, name the concrete mathematical/architectural bottleneck behind any competing tradeoff (e.g., why L2 regression averages peaks under phase uncertainty, or why a fixed context window/architecture cannot hold long-range coherence) and verify which tradeoff mature baselines accepted.
2. **5-Minute Falsification Probe**: Name the **load-bearing premise** the idea rests on (e.g., *"bottleneck is spatial aliasing rather than temporal context"*) and design a **5-minute falsification probe** (synthetic toy input, oracle-feature upper bound, or gradient/spectrum inspection on 10 samples) to verify the premise before running multi-hour training.
3. **Seesaw Stop-Loss (Direction-Finding vs. Consolidation)**: If fixing Failure Mode A reliably degrades Orthogonal Mirror B across `≥ 2` clean attempts inside the same model/representation family, stop local loss/hyperparameter tuning — diagnose an **inductive-bias ceiling** and compare a structurally different route family.
