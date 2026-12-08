# T-006: V9-D1 engine-version freeze

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (implementation; Antigravity if Codex has no quota) / user (draft approval, F1 run, merge) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-006-v9-d1-freeze` |
| Status | draft written; waiting for the user's approval of `docs/h7r/v9/V9-D1-FREEZE-draft.md` |
| Created | 2026-12-08 by claude (user decision after `V9-D-CONFIRM-1` `CONFIRMED`; Antigravity proposal and review) |

## Goal

V9-D1 exactly as the two contracts measured it becomes a frozen engine version: a versioned factory that only builds
it with the canonical models inside its certified scope (S400, CUDA, fast5), an identity that covers every file of its
import closure (including the lazily imported `e3_arms.py`, which no hash covers today), a runtime hash for later
runtime steps, rules that protect it, and a same-move replay (F1) proving the frozen factory plays the arena's moves.

## Write scope (after the draft is approved)

- `src/analysis/v9_d1_frozen.py`, `src/analysis/v9_d1_runtime.py` (new)
- `tests/v9_d1_frozen.sha256` (new; written only by `check_track_b_frozen.py --write-manifest v9-d1`)
- `scripts/v9_d1_freeze_replay.py`, `tests/test_v9_d1_frozen.py`, `tests/test_v9_d1_freeze_replay.py` (new)
- `scripts/check_track_b_frozen.py`, `scripts/agents_pinned.py` (V9-D1 items only)
- `AGENTS.md` section 1 (one paragraph, the user's approval of the draft)
- `docs/h7r/v9/V9-D1-FREEZE-draft.md`, this task file
- `docs/h7r/v9/V9-D1-FREEZE/replay.json` is written by the user's F1 run only

## Forbidden

- `src/analysis/v9_d1.py`, `src/analysis/v9_relevance.py` (pinned by finished contracts), every other PINNED file,
  `src/analysis/canonical.py`, `tests/tb_v3_frozen.sha256`, `tests/track_b_frozen.sha256`.
- Any engine behaviour change, new tactic or speed-up; the web line; self-play.
- Running F1 or any GPU job (the user runs F1 in the main checkout).

## Done criteria

- [ ] The user approved the draft (decisions ①–⑥ in its section 10).
- [ ] Sections 2–5 implemented; CPU tests and ruff pass; the finished contracts' experiment SHAs are unchanged.
- [ ] Codex (or Antigravity) review PASS.
- [ ] F1 `F1_PASS` recorded by the user's run; `check_track_b_frozen.py` all PASS including `v9-d1 replay`.
- [ ] Merged into `feat/v9` with the user's OK and no active run.

## Context

- `docs/h7r/v9/V9-D1-FREEZE-draft.md` (this step), `docs/h7r/v9/V9-D-CONFIRM-1-result.md`,
  `docs/h7r/v9/V9-D-CONFIRM-1-draft.md` section 11.
- The TB-V3 pattern: `src/analysis/tb_v3.py`, `src/analysis/tb_v3_runtime.py`, `scripts/check_track_b_frozen.py`.

## Log

- 2026-12-08 claude: draft written after Antigravity's proposal (new files only, manifest, checker, rules), Claude's
  five additions (e3_arms coverage gap: `v9_d1.py:193` imports it inside a function and no engine hash or manifest
  holds it; canonical-models-only factory; certified scope S400 + CUDA + fast5; a V9-D1 runtime hash for later
  runtime steps; a 20-game same-move replay F1), Antigravity's two additions (also `tb_v3_net`, `tb_v3_fast5`,
  `rt30.fast5` as lazily imported entries plus an AST test for missed lazy imports; out-of-scope calls refused by
  default, `allow_uncertified=True` to opt in) and the user's decisions ①–④. Waiting for the user's approval.

## Review
