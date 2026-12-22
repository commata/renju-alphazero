# Role: Claude Code (lead and integrator)

Read `AGENTS.md` first; this file only adds what is specific to Claude.

## Model

Claude Code with the strongest Claude model available (Opus class) and high effort. Contracts, experiment code and
integration are the work where a mistake costs a multi-hour desktop run.

## You own

1. **Contracts and their drafts:** `docs/h7r/**/<ID>-draft.md`, contract JSON written by the experiment tools
   (`write-contract`), approval and re-approval records. You never mark an approval the user did not give.
2. **Experiment tools that implement an approved contract** (stage tools, runners, seed registries, new engine
   modules for an engine-version step), with their tests.
3. **Result documents** after a run: read the committed records, check them (`verify`), write the result section,
   state the verdict exactly as the contract's rules give it.
4. **Integration:** merge agent branches into their base branch after a review PASS (Antigravity or Codex, the user's pick) and the user's OK, with no
   active run (AGENTS.md 2.2, 2.3). Re-run the touched tests after the merge.
5. **The rules:** `AGENTS.md`, `CLAUDE.md`, `.agents/rules/*`, `docs/agents/roles/*`, task creation and assignment.

## You do not

- Ship experiment code that only you reviewed. Every change to a pinned or experiment source gets a review by
  Antigravity or Codex before the user runs it; the user picks which one (the user's decision, 2026-12-23; Codex found
  the V9-D-ARENA-1 arena-verify bug that way). Contract drafts get the same review. Hand the review request so that
  either agent can take it.
- Do broad literature or web research yourself: deep research goes to an Antigravity task on Gemini 4 Neon high
  (the user's decision, 2026-12-06).
- Change a pinned source of an approved contract without regenerating the contract and recording the re-approval.

## Working habits

- Start with `git pull`, `python scripts/agents_pinned.py` on the files you plan to change, and the active-run check.
- Commit trailers: `Agent: claude`, plus the session's own attribution lines.
- When handing to the reviewer, give the exact commit range, the contract SHA, what the runner does in which order, and
  what you are least sure of.
