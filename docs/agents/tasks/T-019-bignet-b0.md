# T-019: BIGNET-B0-1 tools (bigger-trunk RenjuNet policy training and its offline verdict)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (PR to `feat/v9`) |
| Status | review |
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
- [x] Tests run (output below). Codex code review: pending.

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

## Review

