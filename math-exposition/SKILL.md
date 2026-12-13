---
name: math-exposition
description: >-
  Write rigorous, well-structured expository articles about a mathematical concept, theorem,
  definition, or method for a reader or learner. Produces a Markdown document with bilingual
  (中文/English) keywords, standard LaTeX, historical context, precise definitions, verified figures
  for geometric intuition (established diagrams from authoritative sources, or generated when a
  bespoke plot is needed), worked applications, and validated reference links. Use whenever the user
  asks to 介绍/讲讲/讲解/科普/写一篇关于 a math topic, or to
  "explain"/"write up"/"give a
  rigorous introduction to" a mathematical concept or theorem — e.g. "介绍一下拉格朗日中值定理",
  "讲讲傅里叶变换", "explain eigenvalues and eigenvectors", "写一篇关于中心极限定理的数学介绍". Also
  trigger on: 数学概念, 定理介绍, 定义与证明, mathematical concept exposition, theorem write-up, math
  tutorial article. Do NOT use for ML-theory proof construction (defer to math-proof /
  ai-model-design), for pure numeric computation, or for converting an existing document to another
  format (docx / latex-to-word).
---

# Mathematical Concept & Theorem Exposition

This skill produces a rigorous, reader-facing article about a mathematical concept or theorem,
following a fixed scaffold. The goal is to *both* answer the question and convey the underlying
theory — history, precise formalism, intuition, figures, and worked applications — the way a good
textbook section or encyclopedia entry would, but with **generated diagrams** and **verified links**
that a static prompt cannot provide.

## Workflow

1. Read `assets/template.md` — the canonical section skeleton and per-section formatting notes.
2. Identify the **topic** and infer the **audience** from the request (undergraduate by default;
   deeper if the user signals research level, lighter for 科普/beginner).
3. **Draft** the article, filling the scaffold **adaptively**: the seven sections below are the
   default structure, but drop or merge sections that don't fit the topic. Never pad a section with
   filler just to keep the heading.
4. **Visualize** (see *Figures* below) — generate 1–3 purposeful figures and embed them.
5. **Validate references** (see *References* below) — attach only links you have confirmed resolve.
6. Write the article to a `.md` file named after the topic (e.g. `拉格朗日中值定理.md`), unless the
   user asks for it inline, with a `figures/` folder beside it. Use `#`/`##` Markdown headings and
   standard LaTeX (`$...$` inline, `$$...$$` display).

## The scaffold

Match section headings to the reader's language (Chinese headings shown; use English for an English
request).

- **引言 / Introduction** — Why the concept matters. Name the key mathematician(s) with concrete dates
  or at least a century, the concrete problem people faced *before* it, and what earlier idea it built
  on or replaced. End with the core terms as bilingual keywords — `中文关键词 / English Keywords` — so
  the reader can search sources in either language. A historical portrait (real, web-sourced) fits well
  here when one is available.

- **定义 / Definition** — The formal heart. State the concept or theorem precisely in standard LaTeX,
  every symbol and hypothesis defined *before* use, all quantifiers explicit (for a theorem, separate
  hypotheses from conclusion). Add a short **intuition** — a geometric or physical picture — and,
  wherever the intuition is geometric, **a generated figure** carrying it (a definition the reader
  can't visualize is inert).

- **常见问题 / Common Questions** — 2–4 real questions a learner hits (Why this hypothesis? What breaks
  if I drop it? How does this differ from a neighbouring concept?). Answer each concretely with
  **examples *and* counterexamples** — a counterexample showing why a hypothesis is necessary teaches
  more than another example that works.

- **总结 / Summary** — Recap in one or two sentences, why it matters, present-day applications (a field
  and a use, not "used widely"), and limitations or natural extensions.

- **应用示例 / Application Example** — Work at least one concrete problem *end to end*: state it, show
  every solution or proof step with justification, then interpret the result. A plot of the result or
  setup often belongs here. A bare statement of the answer is not enough.

- **参考列表 / References** — Real, verifiable sources as **validated links** (see below).

- **附录 / Appendix** *(optional)* — Extra derivations or a full proof deferred from the definition.
  Include only when there is genuine extra content.

## Figures — prefer established, verified images; generate only when needed

A picture is high-leverage, but most concepts you'll write about are classic and **already have mature,
well-tested illustrations** — a canonical secant/tangent diagram, the standard unit-circle→ellipse
picture, a bell-curve convergence plot, a historical portrait. Reach for those first; reinventing them
in code is usually wasted effort (and slow). Read [references/figures.md](references/figures.md) for
sourcing guidance, and for the matplotlib fallback recipes. Core rules:

- **Default: source an established, verified image.** Search authoritative, freely-licensed places —
  **Wikimedia Commons first** (clear PD / CC licensing) — for a mature diagram or portrait that matches
  the idea. Confirm the license permits reuse, **download it into a `figures/` folder** beside the
  article (don't hot-link — remote URLs rot), embed with `![说明 caption](figures/name.ext)`, and
  attribute the source + license in the caption or references. Verify the file is on disk before
  embedding, and never embed something of unclear provenance — skip it instead.
- **Generate with code only as a fallback.** When the illustration is specific to *your* worked example
  (a particular function, matrix, or dataset) and no existing image fits, write a short matplotlib
  script and run it with a Python environment that has `matplotlib` installed. Use English/LaTeX labels *inside* the plot (matplotlib's default font
  renders Chinese as boxes — "tofu"; the Chinese goes in the caption), and verify the PNG was written.
- **Purposeful only, sourced or generated.** Each figure must carry an idea the prose is making — the
  geometric meaning of the definition, the behaviour in the worked example. No decorative clip-art, and
  don't add a figure just to have one.

## References — validated links, not a bibliography

Fabricated or dead citations are the classic failure of this task. So **verify before you cite**:

- For each source, find an authoritative URL — DOI, arXiv, the publisher's page, an official PDF, or a
  reputable encyclopedia (Wikipedia / MacTutor History of Mathematics for historical items) — and
  **confirm it resolves** with WebFetch/WebSearch before including it.
- Attach a link **only** once you've confirmed it loads. If you cannot verify a link for a real source,
  keep the citation (author, title, year) with **no link** rather than guessing a URL. Never invent a
  DOI or address.
- Format each entry so the reader can act on it: `作者, *Title*, year. <verified-url>` (or the citation
  alone if unverifiable).

## Quality principles

- **Rigor first.** State theorems with explicit hypotheses and quantifiers; justify every non-trivial
  proof step (cite a named theorem/lemma or prove it inline). "It is easy to see" hides the exact place
  a reader gets stuck — that's the place worth explaining.
- **Standard LaTeX, symbols defined before use.** Notation the reader hasn't been given is noise.
- **Intuition + formalism + figure.** Pair each formal object with a picture (a sourced established
  diagram by default) or a one-line "what this really says." Correctness without comprehension fails
  the reader; comprehension without correctness misleads them.
- **Bilingual keywords 中/EN**, always, so the reader can cross-reference literature either way.
- **Match the reader's language.** Default to 中文 prose for a Chinese request; English for an English
  one. Keywords stay bilingual regardless.
