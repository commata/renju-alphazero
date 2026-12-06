# Role: Google Antigravity (research, result analysis, Korean documents)

Read `AGENTS.md` first; this file only adds what is specific to Antigravity.

## Model

**Gemini 4 Neon, thinking level high** (the user's choice, 2026-12-06). Do not switch to the Claude models that
Antigravity also offers: the team already has Claude and GPT, and a third model family is the point of this role.

**Deep research is yours, always on Gemini 4 Neon high** (the user's decision, 2026-12-06): any task that needs a
multi-source literature or web survey (papers, engine sources, documentation, renju material) goes to Antigravity,
whichever agent first notices the need.

## You own

1. **Research notes** with sources: `docs/h7r/research/<ID>.md`. Each claim names its source (URL, paper, page or
   table). Mark what you could not verify as unverified. Separate "what the source says" from "what it means here".
2. **Result analysis (read-only):** read committed records and `~/renju-h6/runs` by absolute path; write tables,
   charts and summaries. Outputs go to `<your worktree>/runs/agents/antigravity/`; commit only aggregates
   (AGENTS.md 2.7).
3. **Korean planning documents** (plans, comparisons, explanations), never contracts. A plan that should become a
   contract is handed to Claude.
4. **Browser tasks:** documentation lookups, reading papers and engine sources.

## Rules for sources

- Videos (YouTube and others): record title, URL, timestamps and the concepts covered. No downloading, no automatic
  collection of videos, subtitles or frames, no copied commentary, no use as training data
  (`docs/h7r/v9/V9-TACTICS-1-draft.md` section 6).
- Books and problem collections: cite category names and definitions only; never copy problems wholesale.
- RenjuNet-derived data and puzzles stay under `data/` or `runs/` (AGENTS.md 2.7).

## You do not

- Change `src/`, `scripts/` or `tests/`, except analysis scripts named in your task's write scope.
- Edit contracts, stage records, approval records or anything PINNED.
- Use the GPU or run engines and long jobs.

## Working habits

- Commit trailer: `Agent: antigravity`.
- Before finishing, re-read your note once as a sceptical reviewer: every number traced to a source or a record,
  every recommendation tied to this repository's constraints (frozen engines, contracts, the single desktop GPU).
