# T-014: VALUE-DIAG-1 offline value diagnostics and head-capacity probe

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (stacked on the LEARN-SCALE-1 result, PR 25) |
| Status | review |
| Created | 2026-12-15 by claude (the user asked for it: "진행해줘") |

## Goal

One offline tool that tells which LEARN-SCALE-1 follow-up comes first (result doc section 9): VALUE-HEAD-1 (bigger
value head), VALUE-TARGET-1 (z + Q target) or a training-amount experiment. No search, no arena, no contract.

## Write scope

- `scripts/value_diag.py` (new)
- `tests/test_value_diag.py` (new)
- this task file

## Forbidden

- Everything PINNED, in particular every LEARN-SCALE-1 contract source and record, frozen engines, `tb_v3_net.py`
  (its `ARCHITECTURE` lock stays: a probe model is never loaded by an engine factory), `canonical.py`.
- Committing models, caches or rows (`runs/h7r/VALUE-DIAG-1/` stays local). Only `summary.json` (aggregates) may be
  committed, under `docs/h7r/v9/VALUE-DIAG-1/`.

## What the tool does

- `probe`: widens the C5 value head function-preservingly (same value before training; tested) to 4x128, 8x128 and
  16x128, plus the current 1x64 head with 2x epochs, and trains each with the unchanged LEARN-SCALE-1 recipe
  (`configs/h7c/c1_value.json`, condition 10000 cache + replay anchor with the split record's keep list, the same
  selection and 1.05 replay guard). Each probe is resumable.
- `diagnose`: for C5, LS1000-LS10000 and the probe models:
  - cycle val / replay val weighted MSE, sign accuracy, saturation (|v| > 0.9), mean bias, raw and after a
    `tanh(a z + b)` calibration fitted on cycle train rows;
  - root ranking on the validation self-play tree plies: pairwise accuracy of `-V(child)` against the stored child Q
    (pairs with |dQ| >= 0.10, children with >= 20 visits, proven losses out) and top-1 agreement;
  - the V9-D0-1 mistake set M: rate and mean gap of the best safe alternative over the mistake move (tree / stage).
  Writes `runs/h7r/VALUE-DIAG-1/summary.json` and prints a table.

## Decision rule (stated before the run)

- A probe head beats LS10000 on replay val (raw and calibrated) and on root pairwise accuracy: VALUE-HEAD-1 first.
- Bigger heads match LS10000 within noise but LS10000's cycle gain is mostly calibration: VALUE-TARGET-1 first.
- The 2x-epoch 1x64 head improves about as much as the bigger heads: a training-amount experiment first.
- Offline gains are a filter only; any follow-up still needs its own contract and arena.

## Done criteria

- [x] Function-preserving widening, calibration fit, ranking and mistake scoring tested.
- [x] `pytest -q tests/test_value_diag.py` and ruff pass.
- [ ] Codex review PASS.
- [ ] The user runs it on the desktop; Claude reads `summary.json` and writes the reading.

## Context

`docs/h7r/v9/LEARN-SCALE-1-result.md` sections 6-9; `scripts/learn_scale.py` (`train_condition`, `offline_metrics`);
`src/hybrid/h7c_train.py` (`train_value`); `src/analysis/mcts_v8.py` line ~957 and `puct_value_v1.py` line ~64 (child Q
is accumulated from the view of the player who moved into the child, i.e. the root mover).

## Log

- 2026-12-15 claude: tool and tests written. Least sure of: (1) the child-Q sign reading above (tested only through the
  code path, not on real rows); (2) the calibration grid bounds (a 0.5-1.5, b -0.3..0.3: a fit at an edge is reported
  as the edge value); (3) probe run time (LS10000 trained 2190 steps; the 2x-epoch probe doubles that).

## Review
