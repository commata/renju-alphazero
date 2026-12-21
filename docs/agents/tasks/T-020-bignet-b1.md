# T-020: BIGNET-B1-1 tools (8x128 value head on the frozen N3 trunk vs the H3-trunk control)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (PR to `feat/v9`) |
| Status | done (code review PASS at 8d74889; contract written, approvals false) |
| Created | 2026-12-21 by claude (the user approved the draft decisions and "merge, then implement") |

## Goal

Implement the approved BIGNET-B1-1 contract draft (`docs/h7r/v9/BIGNET-B1-1-draft.md` v2): a stage tool, the
desktop runner and tests, so that after a Codex code review the contract JSON can be written and the user can run
B1 on the desktop.

## Write scope

- `scripts/bignet_b1.py`
- `scripts/bignet_b1_run.sh`
- `tests/test_bignet_b1.py`
- `docs/agents/tasks/T-020-bignet-b1.md`
- later, after the code review: `docs/h7r/v9/BIGNET-B1-1/bignet-b1-contract.json` (`write-contract`, approvals false;
  flags only on the user's word)

## Forbidden

- `src/hybrid/h6_value_train.py`, `src/hybrid/h7c_train.py`, `scripts/h7c_train_value.py`, `scripts/value_diag.py`,
  `scripts/value_head.py`, `scripts/h6_cross_eval.py`, `src/hybrid/h3_train.py` (PINNED / used unchanged).
- Every frozen engine file, `canonical.py`, AGENTS.md (no rule change in this contract: B1 is offline only).
- Running any stage or writing stage records (the user runs the runner).

## Done criteria

- [x] Stage tool with prepare, h6-a, h6-b, sp-a, sp-b, judge, verify, write-contract.
- [x] Head init per draft section 3.1: both Linear layers from `Generator(20261012)` (U(-1/sqrt(fan_in), +)), BN
      defaults, the first conv from `Generator(20261013)` (Kaiming normal); the common layers' SHA-256 is equal
      across arms (checked in prepare and again before stage 1).
- [x] Stage 1 through an `h6_value_train.Trainer` subclass only: 8x128 model swapped in, eval checkpoints kept,
      CPU-mapped resume with cleanup of later log lines / eval checkpoints and best restore; recipe unchanged.
- [x] Stage 2 through `h7c_train.train_value` unchanged (`configs/h7c/c1_value.json`); replay val = the 106,059-row
      keep-list set, union masking must drop 0 rows, frozen trunk / policy SHA checked.
- [x] Judge: raw weighted MSE, exact Fraction ratios, PASS / MIXED / FAIL / PASS_NO_CONTROL / STOP_RUNTIME,
      near_one flag (descriptive).
- [x] Cross-eval on val only (`h6_cross_eval.load_set` / `subsets`), SKIPPED without the v2 cache; a test-split read
      fails (test).
- [x] CPU threads fixed to 4 in every stage and verify process (B0 lesson); the runner exports `OMP_NUM_THREADS=4`.
- [x] Every stage re-verifies the earlier records (`verify_prior`); with runs/ the records recompute from the run
      folders; `--records-only` for cloud checks.
- [x] Tests run (output below). Codex code review: PASS at 8d74889 (after BLOCKs at 1384064 and 85356d3).

## Context

- Draft: `docs/h7r/v9/BIGNET-B1-1-draft.md` (v2, Codex PASS, decisions approved 2026-12-21).
- B0 result: `docs/h7r/v9/BIGNET-B0-1-result.md` (N3 trunk `runs/h7r/BIGNET-B0-1/n3/e10/best.pt`).

## Log

- 2026-12-21 claude: implemented. Choices the review should check:
  - Seeds are the recipe seeds (H6 20261012, sp 20261025), the same in both arms on purpose (draft decision 3);
    no new registry entry.
  - prepare records `STOP_RUNTIME` (instead of raising) on an identity error; the runner stops on anything but PASS.
  - A stage-1 non-finite loss records `STOP_RUNTIME` for that arm; sp of that arm then records `STOP_RUNTIME` and the
    judge gives STOP_RUNTIME.
  - Stage 2 does not resume: an interrupted run folder is moved aside and the arm restarts (about 10 minutes).
  - The judge measures the reference models (C5, LS10000, VALUE-HEAD-1 h8x128, H6v3 on H6 val) descriptively; verify
    recomputes the verdict from the two sp records and checks the reference names, not the GPU metrics.
  - verify with runs/ recomputes stage-1 summaries (evaluation steps, first-argmin best, best.pt equal to its eval
    checkpoint by tensors) and stage-2 eligibility (Fraction guard, best = lowest eligible objective); it does not
    re-run GPU metrics.
- Tests: `PYTHONPATH=src:scripts:. python -m pytest -q tests/test_bignet_b1.py` -> 13 passed (CPU, tiny caches);
  `ruff check --select E,F --line-length 120 scripts/bignet_b1.py tests/test_bignet_b1.py` -> clean;
  `bash -n scripts/bignet_b1_run.sh` -> clean.
- 2026-12-22 claude: Codex review of 1384064 fixed:
  - M1 sp writes `offline.json` (model SHA, device, prepare set digests, metrics) and records its SHA as
    `offline_source`; verify (with runs/) compares the file with the record, and records-only checks the model and set
    links. verify_sp now rebuilds the config from the recipe, the schedule (`sp_schedule`: rows, steps, warm-up,
    evaluation steps from the prepare cycle-train count), each objective, the guard (the trainer's float rule),
    `union_masking == {cycle_val_dropped: 0, replay_val_dropped: 0}` and the frozen SHA.
  - M2 the trainer subclass adds `bignet_b1` (experiment SHA, arm, head shape, init seeds, head init digests) to the
    snapshot identity; a snapshot of another experiment / arm, or one without it, is refused before any file changes.
  - M3 every sp STOP record carries `parent`, `device` and `config` (only a stage-1 stop has `parent: null`); a STOP
    needs a reason; `stop_if_nonfinite` turns NaN / infinity in h6 / sp records into STOP_RUNTIME with the values as
    strings (judge references scrubbed too); tests for CUDA OOM, NaN metrics, val rows in a train split and an empty
    guard set.
  - M4 prepare checks the H6 schedule (3 x (train rows // 1,024) = 7,860, `recipes.h6.total_steps` in the contract);
    h6 checks the trainer's splits, labels, total steps and the trunk files against prepare / the contract, and the
    LEARN-SCALE-1 set digests; sp re-hashes the sets and the cycle cache it trains on (`sp_inputs`); cross-eval checks
    `val_games.json` against prepare; verify_h6 takes the step count from the contract and requires the CUDA device;
    `verify --stage prepare` with runs/ re-hashes the sets.
  - m1 cross-eval batch 512 before the D4 x8 expansion (`recipes.cross_eval.batch_size`), both arms.
  - m2 h6 records `trunk_files` (checkpoint and best.json SHA) and checks them against prepare; verify with runs/
    re-hashes them.
  - Tests: 17 passed; ruff E,F clean.
- 2026-12-22 claude: Codex re-review of 85356d3 fixed:
  - M1 every offline reading (cycle / replay val, raw and calibrated) must cover the prepare row count
    (`offline_states_problem`), checked when the stage writes the record (else STOP_RUNTIME) and in verify.
  - M2 the parent load and everything after training (checkpoint, metadata, offline metrics: `sp_candidate`) are
    inside the stop handling: an OOM there gives a verifiable STOP_RUNTIME with the training run kept in the record.
    Stage-1 descriptive metrics and cross-eval failures are written as `{error}` and the arm stays TRAINED (they are
    descriptive by the contract; stage 2 reads only best.pt).
  - m1 offline.json has a fixed serialisation (`offline_text`), so records-only verify recomputes its SHA-256 from
    the record: a changed metric is refused without runs/.
  - Tests: 19 passed; ruff E,F clean.

## Review

- 2026-12-22 codex (via user): BLOCK at 1384064: M1 offline metrics not tied to a measured source, M2 snapshot of
  another experiment resumes, M3 STOP records fail verify / NaN fails publish, M4 data identity and H6 schedule not
  rebuilt from the contract; m1 D4 cross-eval batch, m2 N3 metadata SHA. The five listed choices: PASS (verify without
  GPU conditional on M1).
- 2026-12-22 codex (via user): re-review of 85356d3: BLOCK, M1 partial offline readings pass, M3 an OOM after
  training leaves no record; minor: records-only could recompute the offline.json SHA. M2, M4, m1, m2 PASS.
- 2026-12-22 codex (via user): final re-review of 8d74889: PASS (partial readings refused raw / calibrated, OOM in
  parent load / checkpoint save / offline metrics give STOP_RUNTIME, stage-1 descriptive failure goes on,
  records-only refuses a changed metric). write-contract with approvals false is OK.
