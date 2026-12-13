---
name: paper-revision-cycle
description: >-
  Run a journal reviewer-response revision cycle end to end: verify every claim in the
  manuscript against the code and data that produced it, run the additional experiments
  reviewers asked for, revise the paper, write the response letter, and assemble the
  submission package (clean PDF, track-changes PDF, per-reviewer response letters,
  reproducibility bundle). Use when the user has received reviewer comments, mentions
  major/minor revision, R1/R2, rebuttal, response to reviewers, 审稿意见, 返修, 回复审稿人,
  MDPI SuSy / Elsevier EM / ScholarOne submission, or asks to check whether a paper's
  claims actually match its code. Also trigger on "the reviewers want another ablation",
  "prepare the revision package", or "audit this repo against the paper". The
  highest-value step is the claim-to-code audit — it has caught real label leakage that
  would have survived review. Delegate LaTeX→Word conversion to latex-to-word, figures
  to scipilot-figure-skill, and proof construction to math-proof. Do NOT use for
  drafting a paper from scratch or for non-academic document review.
---

# Reviewer Response and Revision

A revision is four separable jobs. Do them in this order — revising prose before
verifying claims means rewriting the same paragraph twice.

## 1. Audit claims against the code (do this first)

Every quantitative claim in the manuscript must be traceable to a script and a run.
Build the map before touching the text:

| Claim (section, line) | Asserted value | Produced by | Verified |
|---|---|---|---|

Check specifically, because these are what reviewers and readers catch:

- **Label leakage.** Which features touched the target? A feature derived from the
  label, computed before the split, or normalized on the full dataset invalidates the
  headline number. State explicitly which features touched the target — this has
  caught a real leak that had already passed internal review.
- **Split hygiene.** Was the test set touched during model selection? Are splits
  temporal where the data is temporal?
- **Numbers that drifted or double-rounded.** Values in the abstract, tables, and
  conclusions often come from different runs or get re-rounded across drafts. Verify
  manuscript numbers programmatically against raw full-precision result outputs, not
  earlier drafts.
- **Plotting scripts & bibliography.** Inspect figure scripts for hardcoded CIs or
  summary values divorced from computed results. Verify every DOI against Crossref /
  source metadata and confirm cited papers actually support the claimed statement.
- **Internal vs. formal review boundary.** Confirm whether existing review files in the
  repo came from formal journal peer review or internal self-review. For an unsubmitted
  manuscript, write a clean first submission rather than carrying internal revision-log
  jargon forward.
- **Claims with no experiment at all.** Statements like "robust to X" that no reported
  result supports. Either run it or soften the claim.

Report what fails honestly, including when it weakens the paper. A retracted claim
found by the authors is a minor revision; found by a reviewer it is a rejection.

## 2. Run what the reviewers asked for

Treat each reviewer comment as a task with an explicit disposition — **accepted /
partially accepted / respectfully declined** — and never silently skip one. For each
new experiment, fix the compute budget against the baseline so the comparison is fair,
and run enough seeds to say something about variance.

Long runs die silently. Poll for exit status and check the output actually exists;
never assume a background job finished because time passed. If a run stalls, diagnose
it (`py-spy dump --pid <pid>`) rather than restarting blindly.

## 3. Write the response letter

- **One letter per reviewer**, in separate files. Most journals expect this, and it
  keeps a reviewer from reading arguments aimed at someone else.
- Structure per comment: quote the comment verbatim → state the disposition → describe
  the change → quote the revised text with its new location (page/line or section).
- Answer the comment that was written, not the one you wish had been written.
- Declining is legitimate when the request is out of scope or methodologically wrong —
  say so plainly with a reason. Reviewers accept reasoned disagreement; they do not
  accept being ignored.
- Thank the reviewers once, at the top. Not in every response.

## 4. Assemble the package

Typical required artifacts — confirm against the journal's own checklist, which wins
over this list:

- Clean manuscript PDF (no markup).
- Track-changes / diff PDF. For LaTeX, `latexdiff old.tex new.tex > diff.tex` then
  compile; check the diff compiles before assuming it worked, as `latexdiff` output
  frequently breaks on custom macros and figure environments.
- Response letter(s), one per reviewer.
- Updated figures — regenerate rather than editing exports, so the figures match the
  code that is being submitted.
- Reproducibility bundle if promised: pinned environment, data pointers, the exact
  scripts behind each table.

**MDPI SuSy** in particular expects the revised manuscript, the marked-up version, and
the point-by-point response uploaded as separate files, with the cover letter entered
in the web form rather than attached.

## Hand off

- Drafting, domain pre-flight, claim-to-evidence framing, or zero-context pre-submission review → **`research-taste`**.
- LaTeX → Word for a Chinese journal template → **`latex-to-word`**.
- New or redesigned figures → **`scipilot-figure-skill`**; radar/satellite fields →
  **`geo-radar-figure`**.
- A proof or bound that a reviewer challenged → **`math-proof`**.
- Tracking what is still unknown across sessions → a plain open-questions list in the repo.

## Before submitting

Re-read the reviewer comments against the final letter and confirm every numbered
comment has a response. Then verify the claim-audit table from step 1 has no
unverified rows left — the numbers in the submitted abstract must be the numbers the
submitted code produces.
