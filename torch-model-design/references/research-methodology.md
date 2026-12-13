# DeepMind-Style Research Practices

Comprehensive reference for conducting AI research with the rigor and methodology
practiced at top labs: DeepMind, OpenAI, Anthropic, Google Brain, and FAIR.
Covers experiment design, scaling analysis, evaluation, and the research-to-production pipeline.

---

## Research Philosophy

### The DeepMind Approach

DeepMind's research methodology is characterized by several distinctive patterns:

1. **Game-theoretic and mathematical foundations first.** Before AlphaGo, the team deeply
   understood Monte Carlo Tree Search and reinforcement learning theory. Before AlphaFold,
   they studied the biophysics of protein folding. The engineering follows the science.

2. **Principled use of compute.** Not brute force, but targeted compute. The Chinchilla
   paper showed that most LLMs were trained with too many parameters and too little data
   relative to compute-optimal ratios.

3. **Novel architectural contributions backed by theory.** Multi-head attention wasn't
   thrown in randomly — it's motivated by the idea that different heads can attend to
   different types of relationships. Perceiver formalized cross-attention to handle
   arbitrary input modalities.

4. **Exhaustive evaluation.** Results are tested across many settings, seeds, and ablations.
   Claims are only made when evidence is overwhelming.

5. **Openness about limitations.** Top labs explicitly state what doesn't work, what they
   tried and abandoned, and where the theory falls short.

---

## Experiment Design

### Hypothesis-Driven Research

Every experiment should follow this template:

```markdown
## Experiment: [Descriptive Name]

### Hypothesis
If [intervention], then [expected outcome], because [theoretical justification].

### Variables
- Independent: [what you're changing]
- Dependent: [what you're measuring]
- Controlled: [what you're holding constant]

### Baseline
- Model: [architecture, size]
- Data: [dataset, preprocessing]
- Training: [optimizer, lr, schedule, steps]
- Hardware: [GPUs, precision]

### Procedure
1. Train baseline to completion
2. Apply intervention (change ONE variable)
3. Train modified model with identical setup
4. Compare using pre-specified metrics

### Success Criteria
- Primary: [e.g., >1% improvement in accuracy]
- Secondary: [e.g., no more than 10% increase in training time]
- Statistical: [e.g., improvement consistent across 3 seeds]

### Results
[Fill in after running]

### Analysis
[What did we learn? What's the next experiment?]
```

### Ablation Study Design

For a model with components A, B, C, D:

| Experiment | A | B | C | D | Purpose |
|------------|---|---|---|---|---------|
| Full model | ✓ | ✓ | ✓ | ✓ | Baseline |
| -A         | ✗ | ✓ | ✓ | ✓ | Contribution of A |
| -B         | ✓ | ✗ | ✓ | ✓ | Contribution of B |
| -C         | ✓ | ✓ | ✗ | ✓ | Contribution of C |
| -D         | ✓ | ✓ | ✓ | ✗ | Contribution of D |
| Only A     | ✓ | ✗ | ✗ | ✗ | Sufficiency of A |
| A+B        | ✓ | ✓ | ✗ | ✗ | Interaction of A,B |

**Rules:**
- Match total compute budget across experiments when meaningful
- Report variance across seeds (minimum 3, ideally 5)
- Run to convergence, not just for N steps
- If removing a component doesn't hurt, remove it from the final model

### Hyperparameter Sensitivity

Report sensitivity for every key hyperparameter:

```python
# Template for systematic hyperparameter sweep
sweep_config = {
    "learning_rate": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
    "weight_decay": [0.0, 0.01, 0.1],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "warmup_fraction": [0.0, 0.01, 0.05, 0.1],
}

# Report: for each hyperparameter, plot metric vs. value with error bars
# Identify which hyperparameters are sensitive (>5% swing) vs robust
```

---

## Scaling Laws

### Conducting a Scaling Study

Following Kaplan et al. (2020) and Hoffmann et al. (2022):

```python
import numpy as np
from scipy.optimize import curve_fit

def scaling_law(x, a, b, c):
    """Power law: L(x) = a * x^(-b) + c
    where L is loss, x is compute/params/data, c is irreducible loss.
    """
    return a * np.power(x, -b) + c

# Collect data points at multiple scales
scales = {
    "10M":  {"params": 10e6,  "tokens": 2e9,   "loss": 3.85},
    "50M":  {"params": 50e6,  "tokens": 10e9,  "loss": 3.42},
    "200M": {"params": 200e6, "tokens": 40e9,  "loss": 3.12},
    "500M": {"params": 500e6, "tokens": 100e9, "loss": 2.91},
}

params = np.array([s["params"] for s in scales.values()])
losses = np.array([s["loss"] for s in scales.values()])

# Fit the scaling law
popt, pcov = curve_fit(scaling_law, params, losses, p0=[10, 0.5, 2.5], maxfev=10000)
a, b, c = popt

# Predict at target scale
target_params = 7e9
predicted_loss = scaling_law(target_params, *popt)
print(f"Predicted loss at {target_params/1e9:.0f}B params: {predicted_loss:.3f}")

# Verify prediction quality
for name, data in scales.items():
    pred = scaling_law(data["params"], *popt)
    actual = data["loss"]
    error = abs(pred - actual) / actual * 100
    print(f"{name}: predicted={pred:.3f}, actual={actual:.3f}, error={error:.1f}%")
```

### Chinchilla-Optimal Training

The key insight from Hoffmann et al. (2022):

$$C \approx 6 \times N \times D$$

where $C$ is compute (FLOPs), $N$ is parameters, $D$ is training tokens.

**Optimal allocation** (given compute budget $C$):

$$N_{\text{opt}} \propto C^{0.5}, \quad D_{\text{opt}} \propto C^{0.5}$$

This means **parameters and data should scale equally** with compute.

| Compute Budget (FLOPs) | Optimal Params | Optimal Tokens |
|------------------------|---------------|----------------|
| $10^{18}$ | ~90M | ~1.8B |
| $10^{19}$ | ~290M | ~5.8B |
| $10^{20}$ | ~0.9B | ~18B |
| $10^{21}$ | ~2.9B | ~58B |
| $10^{22}$ | ~9B | ~180B |
| $10^{23}$ | ~29B | ~580B |
| $10^{24}$ | ~90B | ~1.8T |

Rows follow from $C = 6ND$ at roughly 20 tokens per parameter: $N = \sqrt{C/120}$, $D = 20N$.

**How to use this in practice:**
1. Determine your compute budget (GPU-hours × FLOPs/GPU)
2. Look up the optimal parameter/data ratio
3. If you have more data than optimal → use a larger model
4. If you have less data than optimal → use a smaller model or get more data

---

## Architecture Design Decisions

### Decision Framework

When designing or choosing an architecture:

```
Question 1: What are the input/output modalities?
├─ Text → Text: Transformer (decoder for generation, encoder-decoder for seq2seq)
├─ Image → Label: ConvNet (EfficientNet) or ViT (scale-dependent)
├─ Image → Text: Vision encoder + LM decoder (cross-attention or prefix)
├─ Graph → Property: GNN (GIN for expressivity, GAT for attention)
├─ Multiple modalities: Perceiver / multimodal Transformer
└─ Time series: SSM (Mamba) or Transformer with positional encoding

Question 2: What are the computational constraints?
├─ Real-time (<10ms): MobileNet-scale, quantized, distilled
├─ Interactive (<100ms): Standard inference, possibly quantized
├─ Batch processing: Full-scale model, maximize quality
└─ Training budget limited: Use pre-trained backbone + fine-tuning

Question 3: What is the data regime?
├─ Few-shot (<1K): Meta-learning, in-context learning, retrieval-augmented
├─ Medium (1K-100K): Fine-tune pre-trained model, data augmentation critical
├─ Large (100K-10M): Train from scratch viable, architecture choice matters
└─ Web-scale (>10M): Scaling laws apply, compute-optimal allocation

Question 4: What invariances should the model respect?
├─ Translation: Convolutions or shared positional encoding
├─ Rotation: Group equivariant networks, data augmentation
├─ Permutation: Set-based architectures (DeepSets, Set Transformer)
├─ Scale: Multi-scale processing (U-Net, FPN)
└─ None obvious: General-purpose (Transformer, MLP-Mixer)
```

### Architecture Comparison Template

```markdown
## Architecture Selection: [Task Name]

| Criterion | Option A: [Name] | Option B: [Name] | Option C: [Name] |
|-----------|-----------------|-----------------|-----------------|
| Theoretical FLOPs | | | |
| Parameters | | | |
| Inductive bias match | | | |
| Pre-trained checkpoints | | | |
| Training stability | | | |
| Inference latency | | | |
| Memory footprint | | | |
| Scaling behavior | | | |
| Ease of implementation | | | |

**Recommendation:** [Architecture] because [reason tied to task requirements].
```

---

## Evaluation Protocols

### Standard Evaluation Checklist

1. **Correctness metrics** (task-specific)
   - Classification: accuracy, F1, AUC-ROC, precision/recall per class
   - Generation: perplexity, BLEU/ROUGE/METEOR (with caveats), human eval
   - Regression: MSE, MAE, R², calibration plots
   - Detection: mAP@IoU, recall@precision

2. **Robustness metrics**
   - Out-of-distribution performance (use established OOD benchmarks)
   - Adversarial robustness (PGD attack, AutoAttack)
   - Corrupted input performance (ImageNet-C style)
   - Distribution shift (DomainBed benchmarks)

3. **Calibration**
   - Expected Calibration Error (ECE)
   - Reliability diagrams
   - Selective prediction (accuracy@coverage curves)

4. **Efficiency metrics**
   - FLOPs per sample
   - Wall-clock latency (50th and 99th percentile)
   - Memory footprint
   - Energy consumption / CO₂ estimate

5. **Fairness (when applicable)**
   - Performance across demographic subgroups
   - Equal opportunity / demographic parity
   - Calibration across groups

### Statistical Significance

Don't report a single number — report distributions:

```python
import numpy as np
from scipy import stats

results_baseline = [0.823, 0.819, 0.827, 0.815, 0.821]  # 5 seeds
results_proposed = [0.841, 0.838, 0.845, 0.837, 0.843]  # 5 seeds

mean_b, std_b = np.mean(results_baseline), np.std(results_baseline)
mean_p, std_p = np.mean(results_proposed), np.std(results_proposed)

# Paired t-test (same seeds, same data splits)
t_stat, p_value = stats.ttest_rel(results_proposed, results_baseline)

print(f"Baseline: {mean_b:.3f} ± {std_b:.3f}")
print(f"Proposed: {mean_p:.3f} ± {std_p:.3f}")
print(f"Improvement: {(mean_p - mean_b):.3f} ({(mean_p - mean_b)/mean_b*100:.1f}%)")
print(f"p-value: {p_value:.4f} {'(significant)' if p_value < 0.05 else '(not significant)'}")
```

---

## Research Workflow

### Phase 1: Literature Survey (1-2 weeks)
- Read 15-30 papers in the area
- Create a comparison table of approaches
- Identify what hasn't been tried, or what can be combined

### Phase 2: Prototyping (1-2 weeks)
- Implement core idea at small scale (single GPU, small dataset)
- Verify basic correctness: does it train? does loss go down?
- Run initial ablations to confirm key components work

### Phase 3: Careful Experimentation (2-4 weeks)
- Full ablation study at moderate scale
- Hyperparameter sensitivity analysis
- Comparison against strong baselines (not just published numbers — rerun them)

### Phase 4: Scaling (1-2 weeks)
- Conduct scaling study (3-4 points)
- Train at target scale
- Full evaluation suite

### Phase 5: Writing & Reproducibility (1-2 weeks)
- Write paper with all details needed for reproduction
- Release code, configs, and (if possible) model weights
- Document negative results and failed approaches

---

## Code Organization for Research

```
project/
├── configs/              # YAML config files for experiments
│   ├── base.yaml
│   ├── ablation_no_component_a.yaml
│   └── scale_7b.yaml
├── src/
│   ├── model/
│   │   ├── __init__.py
│   │   ├── transformer.py    # Core model
│   │   ├── attention.py      # Attention variants
│   │   └── layers.py         # Custom layers
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   └── tokenizer.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   ├── optimizer.py
│   │   └── scheduler.py
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       └── benchmark.py
├── scripts/
│   ├── train.py             # Training entry point
│   ├── evaluate.py          # Evaluation entry point
│   ├── profile.py           # Profiling utilities
│   └── ablation_sweep.py    # Run all ablations
├── tests/
│   ├── test_model.py        # Unit tests for model components
│   ├── test_data.py
│   └── test_training.py     # Gradient checks, loss computation
├── notebooks/
│   └── analysis.ipynb       # Result analysis and visualization
├── pyproject.toml
└── README.md
```

### Logging Best Practices

```python
import logging
import json
from datetime import datetime
from pathlib import Path

class ExperimentLogger:
    """Structured experiment logging following DeepMind conventions."""

    def __init__(self, experiment_name: str, log_dir: str = "logs"):
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir) / experiment_name / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # File logger
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(self.log_dir / "experiment.log"),
                logging.StreamHandler(),
            ]
        )
        self.logger = logging.getLogger(experiment_name)

    def log_config(self, config: dict):
        """Log experiment configuration at the start."""
        config_path = self.log_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, default=str)
        self.logger.info(f"Config saved to {config_path}")

    def log_metrics(self, step: int, metrics: dict):
        """Log training metrics."""
        metrics["step"] = step
        metrics["timestamp"] = datetime.now().isoformat()
        with open(self.log_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(metrics) + "\n")

    def log_system_info(self):
        """Log hardware and software environment."""
        import torch
        info = {
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                         if torch.cuda.is_available() else [],
        }
        with open(self.log_dir / "system_info.json", "w") as f:
            json.dump(info, f, indent=2)
```

---

## Common Failure Modes and Solutions

| Symptom | Likely Cause | Solution |
|---------|-------------|----------|
| Loss NaN after K steps | Learning rate too high or numerical instability | Reduce lr, add grad clipping, check for division by zero |
| Loss plateaus early | Underfitting: model too small or lr too low | Increase model capacity, tune lr with warmup |
| Train loss low, eval high | Overfitting | More data, dropout, weight decay, early stopping |
| Training very slow | I/O bottleneck or bad batch size | Profile with torch.profiler, increase num_workers, tune batch size |
| OOM on backward pass | Activation memory | Gradient checkpointing, reduce batch size, mixed precision |
| Results not reproducible | Missing seed control | Set all seeds: torch, numpy, random, CUDA deterministic |
| Metrics disagree | Evaluation bug | Unit test your metrics on synthetic known examples |

### Reproducibility Checklist

```python
import torch
import numpy as np
import random

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For fully deterministic behavior (may reduce performance):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

Report in every paper/experiment:
- [ ] Random seed(s)
- [ ] Exact software versions (PyTorch, CUDA, Python, key libraries)
- [ ] Hardware used (GPU model, count, memory)
- [ ] Training duration (wall-clock hours)
- [ ] Exact hyperparameters (config file committed alongside results)
- [ ] Data preprocessing steps
- [ ] Evaluation protocol (splits, metrics, post-processing)

---

## Task Decomposition and Inference

### Decision: How to Decompose?

The decomposition strategy follows from the problem structure. Ask these questions in order:

```
1. Can the problem be split into independent sub-problems with separate evaluation?
   (e.g., "detect objects" and "classify objects" can be trained/evaluated independently)
   ├─ YES → Modular decomposition
   │        Each module gets its own data, loss, and metrics.
   └─ NO ↓

2. Does the problem have natural resolution/granularity levels?
   (e.g., coarse layout → fine details, or draft → refinement)
   ├─ YES → Hierarchical decomposition
   │        Each level reduces uncertainty for the next.
   └─ NO ↓

3. Is there a natural processing order where each stage's output feeds the next?
   (e.g., ASR: audio → features → tokens → language model → text)
   ├─ YES → Sequential decomposition (pipeline)
   │        Design clear interface contracts between stages.
   └─ NO ↓

4. Default → Ensemble decomposition
   Train multiple approaches, combine via voting/averaging/learned fusion.
```

### Architecture Selection: Beyond the Textbook

The basic mapping (sequences→Transformer, images→ConvNet/ViT, graphs→GNN) is well-known.
What matters is the **non-obvious decisions**. Use these heuristics:

| Situation | Non-obvious choice | Why |
|----------|-------------------|-----|
| Sequence length > 8K tokens | SSM (Mamba) or linear attention over vanilla Transformer | Quadratic attention becomes the dominant cost; sub-quadratic alternatives trade a small accuracy loss for 5-10x throughput |
| Tabular data, <10K samples | Gradient-boosted trees (XGBoost/LightGBM) over any neural approach | Neural nets need more data to learn feature interactions that trees get from splitting |
| Small labeled dataset + large unlabeled | Pre-train with self-supervised objective, then fine-tune | Self-supervised pre-training on domain data typically beats ImageNet transfer for specialized domains |
| Multi-modal input (text + image + table) | Separate encoders → shared latent space → task head | Shared trunk forces all modalities through the same bottleneck; late fusion preserves modality-specific features |
| Strict latency budget (<10ms) | Distill a large model → small model, not design a small model from scratch | Distilled small models consistently outperform architectures designed small from the start |

### Experiment Design Workflow

Every experiment must answer a specific question. Before running:

1. **Write the hypothesis**: "Adding [component X] to [baseline Y] will improve [metric Z] by [threshold] because [mechanism]"
2. **Define the ablation**: The experiment without X must run on the same compute budget
3. **Set the decision rule**: "If metric Z improves by ≥ [threshold] with p < 0.05 across 3 seeds, we keep X"
4. **Estimate compute**: Hours × GPUs × cost/hour. If > 10% of total budget, run a pilot at 1/10 scale first.

See [Experiment Design](#experiment-design), [Scaling Laws](#scaling-laws), and [Evaluation Protocols](#evaluation-protocols) above for the full experiment template, ablation matrices, and scaling law analysis code.

