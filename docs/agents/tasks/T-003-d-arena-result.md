# T-003: V9-D-ARENA-1 result review and the next step

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (records and verdict computation) / user (decision) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-003-d-arena-result` |
| Status | review (results written; Codex recomputation PASS with minors, fixed; the user's decision pending) |
| Created | 2026-12-06 by claude |

## Goal

When the user's run reaches `judge` (or stops at a gate): check every committed record with
`python scripts/v9_d_arena.py verify --stage <stage>`, write `docs/h7r/v9/V9-D-ARENA-1-draft.md` section 14.2
(results, verdict, time ratio, E1 gate) and propose the next step by the contract's rules (sections 7 and 11):
`STRONGER` leads to an independent confirmation contract draft; otherwise the next candidate category.

## Write scope

- `docs/h7r/v9/V9-D-ARENA-1-draft.md` (section 14 only)
- a new contract draft for the next step (only after the user's decision)
- this task file

## Forbidden

- Stage records and stage logs (written by the runner), the contract JSON of V9-D-ARENA-1.
- Pushing while the runner is active (AGENTS.md 2.2).

## Done criteria

- [ ] All stage records verified; the verdict recomputed by Codex from the committed records.
- [ ] Section 14.2 written; the user has decided the next step.

## Context

- `docs/h7r/v9/V9-D-ARENA-1-draft.md` sections 7, 11, 13, 14.1.

## Log

- 2026-12-06 claude: prepare, unit, equiv (`G0_PASS`) and suites recorded; e1-build onward runs with 10 workers.

- 2026-12-07 claude: the run finished at judge (`7812ffc`): `STRONGER`, P +3.46%p (one-sided lower +2.65%p),
  E1 gate PASS, time ratio 1.033, illegal 0. All nine records pass `check_stamp` here; the E1 gate and P recompute.
  Section 14.2 written. Open: Codex recomputes the judge from `~/renju-h6/runs` (read-only, desktop); the user decides
  on the independent confirmation contract.

- 2026-12-07 claude: Codex review PASS with minors (`afeb702` on `agent/codex/T-003-review`): all nine `verify`
  stages exit 0, `check_track_b_frozen.py` PASS, and an independent recomputation from the game JSONL (contract
  bootstrap seed 20261271, 20,000 resamples) reproduces P +3.4583%p, lower +2.646%p, a +3.333 / b +3.583%p,
  1229-108-1063, illegal 0, E1 PASS, `ratio_exact` 1.0329, `STRONGER`. Both minors (section 14.2 wording of
  `inconsistent_runs` and of the `verify` scope) fixed in section 14.2. The STRONGER verdict stands; the user decides
  on V9-D-CONFIRM-1.

## Review
