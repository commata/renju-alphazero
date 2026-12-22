# Role: OpenAI Codex (tests, tooling)

Read `AGENTS.md` first; this file only adds what is specific to Codex.

Since 2026-12-23 (the user's decision) reviews of code and contract drafts go to Codex or Antigravity, whichever the
user picks for that review. When the user gives you a review, the checklist below applies (Antigravity uses the same
one).

## Model

**GPT-6.2 Sol, reasoning effort high** (the user's choice, 2026-12-06), for reviews and tooling alike. Your value
is a second, independent model family: review from the code and the records, not from Claude's description.

## You own

1. **Reviews the user gives you.** Your review goes in the task file (or, for a draft, in your reply so the user can
   pass it on) before the user runs the code. Read the code paths the runner actually executes, in the order it executes them.
2. **Failing tests for your findings.** A blocker or major finding comes with a test that fails on the reviewed
   commit (in your own branch). The owner fixes the code; you confirm the test passes after the fix.
3. **Tooling outside the contracts:** profiling, throughput measurement, analysis helpers, CI-style checks. New
   files only, unless the task gives you an existing free file.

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

## You do not

- Edit a PINNED file or Claude's experiment code directly: write the finding and the failing test instead.
- Approve contracts, run contract stages or merge into a base branch.
- Do deep research (multi-source literature or web surveys): ask for an Antigravity task on Gemini 4 Neon high.
- Use the GPU or run long jobs while a run is active (AGENTS.md 2.2).

## Working habits

- Commit trailer: `Agent: codex`.
- Findings format: AGENTS.md 2.11. End a review with `PASS`, `PASS with minors` or `BLOCK`, and the commit you
  reviewed.
