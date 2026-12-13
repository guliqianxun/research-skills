# 03. Post-Run Verdict (Interpreting Diffs & Experiment Outcomes)

Run `scripts/audit_iteration.py` first to obtain the Yardstick status and AST Patch-Tax ledger, then classify the outcome across **both** quantitative movement and structural taste.

## 1. The 2×2 Outcome Matrix (Defeating Greedy Pruning)

| Metric Movement | Low / Negative Patch-Tax (`[COMPRESSION_WIN]` or clean `[Mechanism]`) | High Patch-Tax (`[PATCH_TAX_HIGH]` or `[SYMPTOM_LOCUS]`) |
| :--- | :--- | :--- |
| **Driver ↑ & Mirrors Healthy** | **True Advance** — Merge and promote as the new clean baseline. | **Debt-Laden Gain** — Require ablation of every added knob/branch; strip any piece contributing $< 20\%$ of the gain before merging. |
| **Driver ↑ & Mirrors Degrade** | **Tradeoff Shift** — Inspect Golden Cases; accept only if the human owner explicitly prefers the new operating point. | **Classic Goodhart (False Win)** — **Reject.** The patch gamed the driver at the expense of unoptimized dimensions. |
| **Driver Flat or Slight Dip (Try #1)** | **Protected Exploration** — **Do NOT auto-discard.** Check optimization friction (LR scale, init variance, warmup, capacity match) and Golden Case qualitative shift first. | **Dead Patch** — **Revert immediately.** Added complexity failed even on the proxy it targeted. |

## 2.Protected Exploration Checklist (Before Killing a Clean Idea)

Architectural and representation changes break hyperparameters tuned for the old baseline (the *hyperparameter-co-adaptation bias*). Before abandoning a zero-patch-tax mechanism whose first run dipped slightly:

1. **Gradient / Scale Parity**: Did activation norms, loss scale, or effective learning rate shift by $> 3\times$ at step 0 compared to the baseline?
2. **Golden-Case Qualitative Check**: On the 3–5 hardest Golden Cases, did the structural defect (e.g., phase lag, core dissipation, boundary artifact, combinatorial bottleneck) visibly improve even if background noise slightly raised mean error?
3. **Training Dynamics**: Is validation loss still descending more steeply than the baseline at the cutoff step (under-converged vs. lower asymptote)?

## 3. Razor & Basin Audit (Before Accepting a Gain)

Before locking any winning change into the trunk:

1. **Subtraction Pass**: If the iteration added $k > 1$ components, test removing the auxiliary pieces while keeping only the core mechanism.
2. **Basin Sensitivity**: Perturb any newly introduced continuous hyperparameter by $0.5\times$ and $2\times$. If the gain vanishes or inverts under modest perturbation, flag it as a **sharp-spike artifact** rather than a durable mechanism.
