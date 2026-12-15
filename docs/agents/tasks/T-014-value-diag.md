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

## Decision rule (stated before the run; `value_diag.decide`, first match wins)

Gains are against LS10000, positive = better: `replay_gain` = drop of the calibrated replay val WMSE, `pair_gain` =
rise of the root pairwise accuracy. Thresholds (`RULE`): replay 0.003 (about 2.5x the spread of the four LS
conditions, 0.5775-0.5787), pairwise 1.0 %p, cycle 0.005.

1. **VALUE-HEAD-1**: the best widened probe (lowest calibrated replay val WMSE) has replay_gain >= 0.003 and
   pair_gain >= 1.0 %p, and beats the 2x-epoch 1x64 head on both by at least half of those thresholds.
2. **TRAINING_AMOUNT**: the 2x-epoch 1x64 head has replay_gain >= 0.003 and pair_gain >= 1.0 %p.
3. **ALIGNMENT**: LS10000 or a probe improves the calibrated cycle val WMSE over C5 by >= 0.005 while its pairwise
   accuracy is >= 1.0 %p below C5's (fitting the targets better orders the children worse): look at the target and
   search alignment first (goes with VALUE-TARGET-1).
4. **VALUE-TARGET-1** otherwise.

Completeness: a decision is made only for a full run (no `--models`, `--max-positions` or `--skip-mistakes`) with C5,
LS10000 and a checked finished record of all four probes; otherwise `decision` is null and only metrics are printed.
A NO_CANDIDATE probe (no checkpoint passed the 1.05 replay guard) has no model and meets no gain threshold; if the
2x-epoch head is NO_CANDIDATE, rule 1 needs only the widened probe's own thresholds.

Caveats: the root Q of the validation run comes from the C5 search, so pairwise accuracy measures agreement with that
search, not strength. Offline gains are a filter only; any follow-up still needs its own contract and arena.

## Done criteria

- [x] Function-preserving widening, calibration fit, ranking and mistake scoring tested.
- [x] `pytest -q tests/test_value_diag.py` and ruff pass (36 tests after the review fixes).
- [x] Codex review PASS (c658bbf, one minor fixed after it).
- [ ] The user runs it on the desktop; Claude reads `summary.json` and writes the reading.

## Context

`docs/h7r/v9/LEARN-SCALE-1-result.md` sections 6-9; `scripts/learn_scale.py` (`train_condition`, `offline_metrics`);
`src/hybrid/h7c_train.py` (`train_value`); `src/analysis/mcts_v8.py` line ~957 and `puct_value_v1.py` line ~64 (child Q
is accumulated from the view of the player who moved into the child, i.e. the root mover).

## Log

- 2026-12-15 claude: tool and tests written. Least sure of: (1) the child-Q sign reading above (tested only through the
  code path, not on real rows); (2) the calibration grid bounds (a 0.5-1.5, b -0.3..0.3: a fit at an edge is reported
  as the edge value); (3) probe run time (LS10000 trained 2190 steps; the 2x-epoch probe doubles that).
- 2026-12-15 claude: Codex review BLOCK at 3dece2f (2 major, 4 minor) fixed:
  M1 every input is checked against its record: C5 (prepare `models.champion`), LS candidates (train record), recipe
  (`value_config_sha256`), cycle cache manifest and labels, replay labels (`replay_anchor_labels_sha256`) and replay
  train / val split SHA (split record), keep list, validation JSONL, V9-D0-1 manifest SHA and `m_total`; the trainer
  may drop no val row (`union_masking` all 0); a missing M stops `diagnose` unless `--skip-mistakes`.
  M2 a probe is reused only if its record has this format, head, config (device excluded), inputs and a consistent
  verdict / candidate with matching file SHA; model files without a record, or left beside a NO_CANDIDATE record,
  stop the tool; files are written via temp + rename, the record last; `diagnose` takes probes only from checked
  records. m1 an edge fit is refitted once on a fixed wide grid (a 0.10-3.00, b -1.00..1.00), both recorded.
  m2 the Q margin compares integers at the stored 6 decimals. m3 saturation at 0.90 and 0.95. m4 the rule above.
- 2026-12-15 claude: re-review BLOCK at d37aea2 fixed: decisions only for complete runs (all four probe records,
  verdicts matching the models), probe records need a CANDIDATE / NO_CANDIDATE verdict equal in summary and training
  record and zero `union_masking` drops on resume, the first calibration fit kept as `initial_a` / `initial_b`.
  36 tests pass.
- 2026-12-15 claude: the PASS minor fixed: `union_masking` must hold exactly `cycle_val_dropped` and
  `replay_val_dropped`, both 0.

## Review

- 2026-12-15 codex (via the user): BLOCK at 3dece2f: M1 input identity, M2 resume; m1 calibration edge, m2 Q margin
  float, m3 saturation threshold, m4 rule not quantitative. Child Q sign confirmed by black and white searches.
- 2026-12-15 codex (via the user): re-review BLOCK at d37aea2: M1 partial runs still decide, M2 resume accepts bad
  verdicts and val drops; m1 first calibration fit lost. M1 input identity, m2, m3 resolved.
- 2026-12-15 codex (via the user): PASS with minor at c658bbf (`union_masking` key set not checked; not blocking).
