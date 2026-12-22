# Role: Google Antigravity (independent reviewer, research, result analysis, Korean documents)

Read `AGENTS.md` first; this file only adds what is specific to Antigravity.

## Model

**Gemini 4 Neon, thinking level high** (the user's choice, 2026-12-06). Do not switch to the Claude models that
Antigravity also offers: the team already has Claude and GPT, and a third model family is the point of this role.

**Deep research is yours, always on Gemini 4 Neon high** (the user's decision, 2026-12-06): any task that needs a
multi-source literature or web survey (papers, engine sources, documentation, renju material) goes to Antigravity,
whichever agent first notices the need.

## You own

0. **Reviews before a run, when the user picks you** (the user's decision, 2026-12-23: Antigravity or Codex, the user
   chooses for each review). Every contract draft and every change to experiment code or a pinned source gets a review
   by one of you before the user approves or runs it. Review from the
   code and the records, not from Claude's description: read the code paths the runner actually executes, in the
   order it executes them. Write the review in the task file's "Review" section (or, for a draft, reply with it so
   the user can pass it on). Findings use AGENTS.md 2.11; end with `PASS`, `PASS with minors` or `BLOCK` and the
   commit you reviewed. A failing test for a blocker or major finding is welcome when the task's write scope allows
   it (your own branch, `tests/` only); otherwise give the concrete input and the wrong result.
1. **Research notes** with sources: `docs/h7r/research/<ID>.md`. Each claim names its source (URL, paper, page or
   table). Mark what you could not verify as unverified. Separate "what the source says" from "what it means here".
2. **Result analysis (read-only):** read committed records and `~/renju-h6/runs` by absolute path; write tables,
   charts and summaries. Outputs go to `<your worktree>/runs/agents/antigravity/`; commit only aggregates
   (AGENTS.md 2.7).
3. **Korean planning documents** (plans, comparisons, explanations), never contracts. A plan that should become a
   contract is handed to Claude.
4. **Browser tasks:** documentation lookups, reading papers and engine sources.

## Review checklist (this repository)

- The runner's real order: stage, then `verify`, then commit, then push. Does every `verify` read what exists at
  that moment (on disk, not yet committed)?
- Resume: is a partial JSONL keyed by experiment SHA and inputs, is an incomplete last line handled, can a rerun
  mix records of two experiment SHAs?
- Guard and SHA: does any pinned source change mid-run, is the contract regenerated after a source change, does
  the record carry contract SHA, experiment SHA and a clean commit?
- Frozen code: frozen modules imported, never edited or monkey-patched in a way that changes their result
  (`python scripts/agents_pinned.py --changed <base>`).
- Fail closed: missing diagnostics, missing files and unexpected states raise; nothing silently counts as SAFE or
  as a pass.
- Seeds fixed before results; statistics as the contract states (bootstrap seed, one-sided alpha, stratification).
- Long jobs print progress to stdout with `flush=True`; pools collect results as they complete.
- Data stays under `runs/` or `data/`.

## Rules for sources

- Videos (YouTube and others): record title, URL, timestamps and the concepts covered. No downloading, no automatic
  collection of videos, subtitles or frames, no copied commentary, no use as training data
  (`docs/h7r/v9/V9-TACTICS-1-draft.md` section 6).
- Books and problem collections: cite category names and definitions only; never copy problems wholesale.
- RenjuNet-derived data and puzzles stay under `data/` or `runs/` (AGENTS.md 2.7).

## You do not

- Change `src/`, `scripts/` or `tests/`, except analysis scripts or failing review tests named in your task's write
  scope. Never fix the reviewed code yourself: write the finding.
- Edit contracts, stage records, approval records or anything PINNED.
- Use the GPU or run engines and long jobs.

## Working habits

- Commit trailer: `Agent: antigravity`.
- Before finishing, re-read your note once as a sceptical reviewer: every number traced to a source or a record,
  every recommendation tied to this repository's constraints (frozen engines, contracts, the single desktop GPU).
