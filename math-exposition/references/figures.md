# Figures for math exposition — sourcing first, generation as fallback

Most math you'll explain is classic and already has mature, well-tested illustrations. So the default
is to **find and reuse an established, verified image**; only generate a diagram when the picture must
match your own specific example. This file covers both, in that order.

## Contents
- Default — source an established, verified image
- When to generate instead
- Embedding & verifying (applies to both)
- Fallback matplotlib recipes (A: secant/tangent, B: eigen-directions, C: CLT convergence)
- Font handling for generated figures

---

## Default — source an established, verified image

For a standard concept (a canonical diagram) or a historical portrait, a good image almost certainly
already exists and has been vetted by many eyes. Prefer it over drawing your own.

1. **Search a freely-licensed, authoritative source — Wikimedia Commons first**
   (`https://commons.wikimedia.org`), which has clear licensing (Public Domain / CC). Good queries:
   the concept name ("mean value theorem", "eigenvectors", "central limit theorem"), or the
   mathematician's name for a portrait. Wikipedia article images are usually hosted on Commons — click
   through to the Commons *file page* to get the license and the direct file URL.
2. **Check the license permits reuse** and note it: Public Domain, CC0, CC BY, or CC BY-SA (the CC BY*
   ones require attribution). Skip anything with unclear or non-commercial-only terms.
3. **Confirm the file URL resolves** (WebFetch/WebSearch) and **download it into a `figures/` folder**
   beside the article — do not hot-link a remote URL, which may break offline or rot later.
4. **Embed locally and attribute** in the caption or the references:
   `![均值定理：割线与切线平行（Wikimedia Commons, CC BY-SA 4.0, author）](figures/mvt_diagram.png)`
5. If no suitable, clearly-licensed image exists, either generate one (below) or omit the figure — a
   missing figure beats a rights problem or a misleading picture.

Prefer SVG/PNG diagrams that are legible at article width; avoid low-resolution or watermarked scans.

## When to generate instead

Draw it yourself **only** when the illustration is specific to *your* content and no established image
fits — e.g. a plot of the exact function in your worked example, a particular matrix's action, or a
simulation with your chosen parameters. In that case use the recipes below.

## Embedding & verifying (both cases)

- Put every image in a `figures/` folder **beside the article `.md`**; embed with a relative path and a
  Chinese caption: `![说明 caption](figures/name.png)`.
- **Always confirm the file is actually on disk** (exists, non-trivial size) before you embed it —
  never reference an image you didn't verify.

---

## Fallback matplotlib recipes

Run the script with a Python environment that has `matplotlib` installed:

```bash
python your_figure_script.py
```

Standard header (headless backend + crisp output):

```python
import matplotlib
matplotlib.use("Agg")            # no display needed
import matplotlib.pyplot as plt
import numpy as np

def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
```

### Recipe A — function with secant & tangent (mean-value-type theorems)

```python
xs = np.linspace(0, 3, 400)
f  = lambda x: 0.4*x**3 - 1.8*x**2 + 2*x + 1
df = lambda x: 1.2*x**2 - 3.6*x + 2
a, b = 0.3, 2.7
slope = (f(b)-f(a))/(b-a)
cand = xs[(xs>=a)&(xs<=b)]
xi = cand[np.argmin(np.abs(df(cand)-slope))]   # point where f'(x)=secant slope

fig, ax = plt.subplots(figsize=(5.5,4))
ax.plot(xs, f(xs), lw=2, label="y = f(x)")
ax.plot([a,b], [f(a),f(b)], "--", color="tab:orange", label="secant")
t = np.linspace(xi-0.7, xi+0.7, 2)
ax.plot(t, f(xi)+slope*(t-xi), color="tab:green", label="tangent at ξ")
ax.scatter([a,b,xi], [f(a),f(b),f(xi)], color="black", zorder=5)
ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.legend(); ax.grid(alpha=.3)
save(fig, "figures/mvt_secant_tangent.png")
```

### Recipe B — linear map showing eigen-directions

```python
A = np.array([[2.0, 1.0],[1.0, 2.0]])
w, V = np.linalg.eigh(A)                 # symmetric → real eigenpairs
th = np.linspace(0, 2*np.pi, 200)
circle = np.stack([np.cos(th), np.sin(th)])
ellipse = A @ circle

fig, ax = plt.subplots(figsize=(5,5))
ax.plot(*circle, color="gray", label="unit circle")
ax.plot(*ellipse, color="tab:blue", label="A·(unit circle)")
for i in range(2):
    v = V[:,i]
    ax.annotate("", xy=w[i]*v, xytext=(0,0),
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=2))
    ax.annotate(f"λ={w[i]:.0f}", xy=w[i]*v, textcoords="offset points", xytext=(5,5))
ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend()
ax.set_xlabel("x"); ax.set_ylabel("y")
save(fig, "figures/eigen_directions.png")
```

### Recipe C — standardized sums → normal curve (CLT / limit theorems)

```python
rng = np.random.default_rng(0)          # fixed seed → reproducible figure
n, trials = 30, 20000
samples = rng.exponential(scale=1.0, size=(trials, n))   # skewed source
mu, sigma = 1.0, 1.0
z = (samples.sum(axis=1) - n*mu) / (sigma*np.sqrt(n))

fig, ax = plt.subplots(figsize=(5.5,4))
ax.hist(z, bins=60, density=True, alpha=.6, label=f"standardized sum, n={n}")
xs = np.linspace(-4,4,300)
ax.plot(xs, np.exp(-xs**2/2)/np.sqrt(2*np.pi), "r", lw=2, label="N(0,1)")
ax.set_xlabel("z"); ax.set_ylabel("density"); ax.legend(); ax.grid(alpha=.3)
save(fig, "figures/clt_convergence.png")
```

(Use a fixed seed so the figure is reproducible.)

## Font handling for generated figures

matplotlib's default font renders Chinese as empty boxes. Two safe options:

1. **Preferred — English/LaTeX labels inside the plot**, Chinese only in the Markdown caption. Robust
   everywhere, no font dependency.
2. If you truly need Chinese *inside* a figure, set a CJK font present on Windows:
   ```python
   plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
   plt.rcParams["axes.unicode_minus"] = False
   ```
   Then verify the rendered PNG has no boxes; when in doubt, fall back to option 1.
