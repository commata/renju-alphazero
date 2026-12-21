# T-019: BIGNET-B0-1 tools (bigger-trunk RenjuNet policy training and its offline verdict)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (PR to `feat/v9`) |
| Status | done (run finished 2026-12-21, judge GO; result doc docs/h7r/v9/BIGNET-B0-1-result.md) |
| Created | 2026-12-21 by claude (the user approved the draft decisions and "merge, then implement") |

## Goal

Implement the approved BIGNET-B0-1 contract draft (`docs/h7r/v9/BIGNET-B0-1-draft.md` v3): a stage tool, the desktop
runner and tests, so that after a Codex code review the contract JSON can be written and the user can run B0-s and
B0 on the desktop.

## Write scope

- `scripts/bignet_b0.py`
- `scripts/bignet_b0_run.sh`
- `tests/test_bignet_b0.py`
- `docs/agents/tasks/T-019-bignet-b0.md`
- later, after the code review: `docs/h7r/v9/BIGNET-B0-1/bignet-b0-contract.json` (`write-contract`, approvals false;
  flags only on the user's word)

## Forbidden

- `src/hybrid/h3_train.py`, `src/hybrid/h3_cache.py`, `scripts/eval_h3_gate.py` (PINNED / unchanged by the draft).
- Every frozen engine file, `canonical.py`, AGENTS.md (no rule change in this contract).
- Running any stage or writing stage records (the user runs the runner).

## Done criteria

- [x] Stage tool with prepare, smoke, train-<c>, select, extend-<c>, choose, test, judge, verify, needs,
      write-contract.
- [x] Training through a `Trainer` subclass only: CPU-mapped resume with cleanup of later log lines / eval
      checkpoints and best restore, eval checkpoints kept; loop, order, augmentation, schedule, selection unchanged.
- [x] Smoke: 300 steps on the 10-epoch schedule (stop by lowering `total_steps` after the schedule is built),
      batch 1,024 then 512 then NOT_MEASURED, each attempt in its own process; deterministic A / A2 / B resume test
      in separate processes with log / eval / checkpoint 50 / 150 / 150; no tolerance.
- [x] Draft rules: exact bands (fractions of integer counts), probes against H3's counts, convergence windows per
      batch row, auto finalists, choose seat rules (primary seat, replace-second, 512 removal, NO_PRIMARY_SELECTION),
      test demotion, main verdict from 10-epoch results only, EXT_* side verdicts, NOT_MEASURED / STOP_RUNTIME.
- [x] Every stage re-verifies the earlier records (`verify_prior`), the records recompute from runs/ on the desktop.
- [x] Tests run (output below). Codex code review: PASS at 5d6ddb8 (after BLOCKs at ed2be14 and a18b9b1).

## Context

- Draft: `docs/h7r/v9/BIGNET-B0-1-draft.md` (v3, Codex PASS, decisions approved 2026-12-21).
- Plan: `docs/h7r/v9/V9-BIGNET-PLAN.md`. H3 records: `docs/mcts-v8-results/h3_*.json(l)`.

## Log

- 2026-12-21 claude: implemented. Choices the review should check:
  - n0b seed 20261290 (20261220 / 20261240 / 20261250 collide through seed + 1 with committed records; checked by
    `seed_conflicts` against every registry and committed JSON).
  - prepare records `STOP_RUNTIME` (instead of raising) when the cache identity differs; the runner stops there, so
    the judge's STOP_RUNTIME row covers the training-side cases (NaN in every judged candidate).
  - A train / extend NaN records `STOP_RUNTIME` for that candidate only; judge treats it like NOT_MEASURED unless
    no judged candidate trained.
  - test reads the finalist's `best.pt` by its recorded SHA-256 and evaluates once; verify recomputes the band
    arithmetic from the recorded counts and the model SHA, not the test pass itself (GPU re-evaluation skipped).
  - verify with runs/ recomputes run summaries (eval steps, selection, best = eval checkpoint, window, probes on CPU)
    and the resume comparison; `--records-only` exists for cloud checks without the cache.
  - The resume test traces the LR of every step with `optimizer.register_step_pre_hook` (no wrapper, no scheduler
    warning).
- Tests: `PYTHONPATH=src:scripts:. python -m pytest -q tests/test_bignet_b0.py` -> 19 passed (CPU, tiny cache);
  `ruff check --select E,F --line-length 120 scripts/bignet_b0.py tests/test_bignet_b0.py` -> clean;
  `bash -n scripts/bignet_b0_run.sh` -> clean.

- 2026-12-21 claude: Codex review of ed2be14 fixed:
  - M1 verify test: device, verdict, data identity (contract test SHA and states), counts over the test split.
  - M2 verify smoke: exact candidate set, attempt order (512 only after a 1,024 OOM), each entry rebuilt, resume
    candidates and LR trace length, summary fields; train / extend batch and recipe deviation come from the smoke
    record, NOT_MEASURED only where smoke measured nothing, STOP_RUNTIME needs reason and step; val counts against
    the contract val split.
  - M3 choose: a removed 512 seat passes to the next 10-epoch GO by compute (`succeed`), the 1.0pp rule is not
    re-applied.
  - M4 runner: an unlisted `extend-<c>` as LAST stops right after select; a failing `needs` stops; choose arguments
    after a recorded choose stop the run.
  - M5 strict `use_deterministic_algorithms(True)`; resume test on n0b and n3 only; n3 not measured or a failed /
    crashed phase gives `resume_allowed: false` (no substitute candidate).
  - m1 cleanup drops a cut-off JSONL line; best.pt / best.json always come back from the snapshot's best and its
    eval checkpoint unless both already equal it.
  - m2 the probe record keeps the per-kind summaries (correct_mass, top-3, lifts).
  - Tests: 24 passed; ruff clean; `bash -n` clean.
- 2026-12-21 claude: Codex re-review of a18b9b1 fixed: verify (with runs/) rebuilds every smoke attempt from the
  child's `result.json` (missing file, success recorded as OOM, an untried 512 attempt and a 512 folder after a
  working 1,024 are refused); the resume comparisons must hold exactly A_A2 / B_A with lr_trace, state, train_log,
  val_log booleans. Small default-ruff items fixed (explicit `check=False`, set literal, parenthesised string
  concatenations, unused variable, merged `with`); the import order and `noqa: E402` follow the other stage tools.
  Tests: 25 passed; ruff E,F clean.
- 2026-12-21 claude: the user ran the contract (records d6a882e..00075ab). The first run's train-n0b verify failed:
  probe summary `value_mean` (untrained value head) differs in the last bits at 8 CPU threads vs the 4 used in
  training. No code change; the runner was re-run with `OMP_NUM_THREADS=4`. All 9 records pass
  `verify --records-only` in the cloud. Judge GO (N3 128x10, val +2.677pp, test +2.970pp; N1/N2 stopped by the
  tactical condition). Next contract tools must fix the probe thread count.

## Review

- 2026-12-21 codex (via user): BLOCK at ed2be14: M1 test record not checked against the contract, M2 smoke / train
  linkage, M3 512 seat succession, M4 runner LAST past an unlisted extension, M5 determinism weaker than the draft;
  m1 interrupted writes, m2 probe summaries. Seed, cache STOP, single-candidate NaN, hook: PASS.
- 2026-12-21 codex (via user): re-review of a18b9b1: BLOCK, M1 smoke attempts not checked against result.json,
  minor empty resume comparisons pass records-only; the other six findings PASS.
- 2026-12-21 codex (via user): final re-review of 5d6ddb8: PASS (smoke attempts vs result.json, complete resume
  comparisons; reproduced refusals and the 1,024 OOM -> 512 path). write-contract with approvals false is OK.
