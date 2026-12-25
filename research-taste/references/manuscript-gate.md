# Manuscript Gate & Two-Layer Domain Lexicon

Load this sheet when setting up or running deterministic pre-submission verification for a manuscript repository. Move repeatable checks out of LLM memory into code so rules never suffer from context forgetting.

---

## 1. Single-Source `.tex` Master

Maintain **one** editable source manuscript (e.g., `manuscript/main.tex`). Derive all secondary outputs programmatically from it:
- Journal-template mirror (e.g., `snjnl.tex`),
- Anonymized review copy,
- Redline diff PDF against an earlier share snapshot,
- Editable Word export (via `latex-to-word`).

Never hand-edit derived copies; every edit goes into the master `.tex` and re-runs the gate.

---

## 2. Two-Layer Cascading Lexicon (Vale / ESLint Pattern)

Avoid re-searching discipline terminology on every paper and avoid leaking private project details into public skills. Split terminology into **two YAML layers** merged automatically by `../scripts/check_manuscript.py`:

| Layer | Location | Contents | Maintenance & Privacy Rule |
| :--- | :--- | :--- | :--- |
| **Layer 1: Public Discipline Lexicon** | `<skills-repo>/skills/research-taste/lexicons/<domain>.yaml` | Cross-paper discipline consensus (standard EN/ZH translations, domain distinctions like *mist* vs. *haze*, AI-filler bans) | Synced across machines via the public skills repo; **zero private stations, company names, or paper-specific details** |
| **Layer 2: Project Override & Retraction Graveyard** | `<paper-repo>/manuscript/lexicon.project.yaml` (or shared topic folder beside shared `references.bib`) | `extends: <domain>`, optional `allow:` overrides, project symbols, **retracted claims / wrong compass terms / dropped metrics** (prevents AI regressions across edits), and `blind_terms` for anonymized builds | Lives inside the private paper repo; never pushed to public skills |

### Promotion Discipline (Keep Layer 1 Lean)
1. During drafting, PDF annotation review, or parallel common-sense audits, log newly caught terms or retracted phrases straight into **Layer 2 (`lexicon.project.yaml`)** so regression blocking takes effect immediately.
2. When a manuscript wraps up, promote **only** genuine cross-paper discipline terms (3–5 verified items) into **Layer 1 (`lexicons/<domain>.yaml`)**.
3. Keep personal cross-paper metadata (author affiliation string, ORCID, email, funding numbers, COI boilerplate) in the paper repo or a private local file (e.g., `~/.config/research-taste/author.yaml`), **never** in a public skills repo.

---

## 3. Running the Deterministic Gate

Use the zero-dependency checker [scripts/check_manuscript.py](../scripts/check_manuscript.py) directly or call it from a project's `build_*.py`:

```bash
# Minimal lexicon + placeholder + word-count + Word float-order check
python <path-to-research-taste>/scripts/check_manuscript.py \
  --manuscript manuscript/main.tex \
  --lexicon manuscript/lexicon.project.yaml \
  --scripts scripts/plot_figures.py \
  --check-float-order

# Full gate adding 1-hop JSON number verification + anonymization leak check
python <path-to-research-taste>/scripts/check_manuscript.py \
  --manuscript manuscript/main.tex \
  --lexicon manuscript/lexicon.project.yaml \
  --scripts scripts/ \
  --metrics-json results/metrics.json \
  --claims-json manuscript/claims.json \
  --check-float-order \
  --check-blind
```

Exit code is `0` when every active gate passes and `1` on any violation.

---

## 4. Minimal Project Config Templates

### `manuscript/lexicon.project.yaml`

```yaml
extends: meteorology

allow:
  # Optional rule IDs from Layer 1 explicitly allowed in this paper
  - zh-ai-worth-noting

banned:
  - id: proj-retired-metric
    pattern: "\\bOldIndex\\b|legacy_baseline"
    preferred: "retired after R1 review; do not reintroduce"
    scope: all
  - id: proj-wrong-sector
    pattern: "\\b(SSE|NNW)\\b|open\\s+sea\\s+sector"
    preferred: "verified compass label from map/coordinate audit"
    scope: all
  - id: proj-abstract-ops-date
    pattern: "software\\s+upgrade\\s+on|版本\\s*[IⅡII]+"
    preferred: "keep operational maintenance details out of the abstract"
    scope: abstract

blind_terms:
  - "Author Name"
  - "Company or Institute Name"
```

### `manuscript/claims.json` (1-Hop Raw-JSON Number Anchor)

Each entry anchors a number in the manuscript directly to a dotted path inside `--metrics-json`:

```json
[
  {
    "label": "IWV correlation r",
    "json_path": "sounding.iwv.r",
    "decimals": 2,
    "pattern": "r\\s*=\\s*([0-9]+\\.[0-9]+)"
  },
  {
    "label": "Event count",
    "json_path": "dataset.n_events",
    "decimals": 0,
    "pattern": "([0-9]+)\\s*次降水过程"
  }
]
```

## 5. Six-Gate Checklist Summary

1. **1-Hop Numbers**: Every headline metric in `.tex` matches raw full-precision JSON (zero double-rounding drift).
2. **Two-Layer Lexicon (Prose + Plotting Scripts)**: Zero banned translationese, wrong discipline terms, or retracted claims in both `.tex` and figure scripts; abstract-scoped rules catch meta-hedging and operational dates inside the abstract.
3. **Placeholders & Anonymization**: Zero `TODO`, `TBD`, `FIXME`, `[email]`, `[funding]`, `XXX`, and zero author/institute leaks in `--check-blind` mode.
4. **Word-Export Float Order**: Every `\begin{figure}` and `\begin{table}` in `.tex` appears *after* its first `\ref{...}` (or explicit `图N`/`表N`/`Fig. N`) mention, preventing "figure before text" breakage in Word.
5. **Dual Word-Count Budget**: Reports both English word count and CJK/Word-equivalent full-text count for Chinese and English venue caps.
6. **Metadata & References**: Confirm author affiliation, COI, citation sequence, and DOI resolution (flagged explicitly when offline/CNKI entries remain for manual check).
