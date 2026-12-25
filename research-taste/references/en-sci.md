# English SCI Journal Route

Load this sheet when framing, drafting, or pre-submission auditing a manuscript for an international English journal. Apply alongside the 6 laws in `../SKILL.md`.

## 1. Title & Abstract Craft
- **Title**: Descriptive and neutral (*"Evaluating X for Y"* rather than presupposing a causal win). Check that every modifier attaches to the right physical noun (e.g., latency belongs to a scanner, not to fog). Drop negative controls or side tasks from the title unless they are co-equal main contributions.
- **Abstract**: Single tight paragraph (typically 150–250 words; verify against the target journal's cap). Open with the **central scientific tension** in 1–2 sentences — never narrate pipeline stages (`Stage 1 / Stage 2 / Stage 3`) or raw operational maintenance dates. Follow with data/method scope (time span & sample/event count, not raw database row counts), key verified quantitative findings, and one clear practical takeaway. No meta-hedging (*"remains uncertain"*, *"cause cannot be determined"*) in the abstract.
- **Standalone acronyms**: Expand every non-trivial acronym at first mention separately in the Abstract and in the main text.

## 2. IMRAD Balance & Reproducibility
- **Avoid extended-abstract imbalance**: Every figure panel and table column cited in text needs substantive physical/scientific interpretation; Discussion should not shrink to a single paragraph beneath 20 sub-panels.
- **Reproducibility essentials**: State instrument/data provenance, co-located sensor geometry/elevation, key feature/model definitions, split scheme, sample-screening attrition counts, and uncertainty method cleanly so an independent researcher can reproduce the core table without reading the codebase.
- **No engineering leakage**: Replace `snake_case` identifiers, internal regime/experiment codes, and data-parsing bug fixes with standard domain notation and a single preprocessing sentence.
- **Domain terminology precision**: Verify discipline terms against the active lexicon (see `./manuscript-gate.md`) across both prose and plotting scripts — e.g., distinguish *mist* vs. *haze*, *monitoring* vs. *warning*, *coastal fog* vs. *sea fog*, and gauge-resolution limits vs. droplet diameters.

## 3. High-Frequency Peer-Review Red Flags
Check these before submitting:
1. **Journal scope fit**: Never stretch heuristic proxies to match a specialty journal's theme; pick a venue whose published articles match the paper's actual contribution.
2. **Out-of-time vs. cross-validation honesty**: Report out-of-time / out-of-domain skill (including negative skill scores vs. climatology/reference) openly alongside grouped CV.
3. **First submission vs. rebuttal**: Confirm whether earlier review notes in the workspace were internal self-reviews or formal journal reviews; never write a first submission or cover letter with revision-round jargon (`R1`, `newly added`, `legacy`).
4. **Bibliography & metadata hygiene**: Every DOI resolves to the exact cited title/year/journal; every in-text citation supports the specific claim attached to it; author affiliation, email, funding, and Conflict of Interest statements contain zero placeholders and stay consistent across manuscripts.

## 4. Temporary Per-Journal Checklist (Never Hardcode)
When a target journal is chosen, fetch its current Author Guidelines (or ask the user to supply them) and build a **project-local** checklist covering: word/page/abstract limits (confirm whether captions/tables/references count), section & citation style, figure column widths & font rules, blinding/anonymization policy, and required statements (Data/Code Availability, Conflict of Interest). List any unchecked guideline item explicitly.
