# T-021: BIGNET-B2-1 tools (big-network move time vs H3 + C5, factory gates, fast6 re-certification)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | antigravity or codex, the user's pick (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (PR to `feat/v9`) |
| Status | done (code review PASS at 714d2bc; contract written, approvals false) |
| Created | 2026-12-23 by claude (the user approved the seven draft decisions and "merge, then implement") |

## Goal

Implement the approved BIGNET-B2-1 contract draft (`docs/h7r/v9/BIGNET-B2-1-draft.md` v3): the new factory, a stage
tool, a seed registry, the desktop runner and tests, so that after an Antigravity code review the contract JSON can be
written and the user can run B2 on the desktop.

## Write scope

- `src/analysis/tb_v3_bignet.py` (shown PINNED by the `tb_v3*.py` pattern; the file is named in the draft section 7
  and its rule line is section 9 decision 6, both approved by the user on 2026-12-23 00:11 KST)
- `src/hybrid/bignet_b2_seeds.py`
- `scripts/bignet_b2.py`
- `scripts/bignet_b2_run.sh`
- `tests/test_tb_v3_bignet.py`, `tests/test_bignet_b2.py`
- `AGENTS.md` section 1: one line for `tb_v3_bignet` (draft section 9 decision 6, approved)
- `docs/agents/tasks/T-021-bignet-b2.md`
- later, after the code review: `docs/h7r/v9/BIGNET-B2-1/bignet-b2-contract.json` (`write-contract`, approvals false;
  flags only on the user's word)

## Forbidden

- Every frozen engine and runtime file (TB-V3, fast5, fast6, fast6g, fast7*), `canonical.py`, the checker manifests.
- `src/analysis/tb_v3_net.py`, `tb_v3_head_net.py`, `tb_v3_fast6_net.py`, `scripts/learn_scale.py`,
  `scripts/h7c_selfplay.py`, `scripts/h7c_arena.py` (used unchanged).
- Running any stage or writing stage records (the user runs the runner).

## Done criteria

- [x] Factory `analysis.tb_v3_bignet` per draft 2.1: policy 64 x 4 / 128 x 10, value heads 1 x 64 / 8 x 128, pair keys
      equal, trunk and policy head bit-equal to the paired policy, `parent_h3_checkpoint_sha256` = the policy's SHA-256,
      factors 1 / 8 / 12 / 16 / 24, the stage table (`GATE`), the certification key (four model SHA-256, runtime, its
      hash, factor), fast6 marked uncertified without its key; `make_agent` only with a passed key (fast6) or an
      allowed model and G0 (fast5); never canonical.
- [x] Stage tool with prepare, g0, r1, measure, judge, verify, write-contract; the contract checked in full against
      the checkout; every stage verifies the earlier records (raw files included) before it runs.
- [x] prepare: model files against the B0 / B1 / LEARN-SCALE-1 records and the factory model checks for all four
      pairs, the LEARN-SCALE-1 R1 raw file SHA-256, the fast6 evidence, seeds, an empty runs folder, one smoke game of
      the big network on fast5 and fast6 with an estimate.
- [x] g0: G0-a factory k = 1 vs `analysis.canonical` (fast5), G0-b factory k = 8 fast5 / fast6 vs the LEARN-SCALE-1 R1
      raw games 10-29 (`pass` stripped); `learn_scale.compare_passes`; identity failure = STOP_RUNTIME.
- [x] r1: big network k = 8 fast5 vs fast6 on G2 games 10-69, 8 workers; R1_PASS (certification key recorded) /
      R1_FAIL (equality) / STOP_*.
- [x] measure: plan by the R1 verdict; per configuration a fresh pool, warm-up game per worker, barrier, all 40 measured
      games, filler games stopped between moves after the last measured game; per-configuration resume; T as the ratio
      of sums, game bootstrap (seed fixed), G, descriptive route times, calls and VRAM.
- [x] judge: draft 4.1 order with exact fractions, MATCHED ties to the smaller k, NON_MONOTONIC warning; draft 4.2 B3
      hours and CPU_POLICY_OK / GPU_POLICY_FIRST.
- [x] Runner: the BIGNET-B1-1 runner with these stages; continues only on PASS / G0_PASS / R1_PASS / R1_FAIL /
      MEASURED; builds the native cores and runs `check_track_b_frozen.py` before the first stage.
- [x] Tests (no GPU): factory checks on tiny CPU checkpoints, stage table and entry points, contract body, seeds,
      comparison verdicts, measure plan, a measure pool with stand-in workers, summary / bootstrap, judge rules,
      runner order and stops.

## Context

- Draft: `docs/h7r/v9/BIGNET-B2-1-draft.md` (v3, approved); plan `docs/h7r/v9/V9-BIGNET-PLAN.md`.
- Records used: `docs/h7r/v9/BIGNET-B0-1/{judge,train-n3}.json`, `docs/h7r/v9/BIGNET-B1-1/{prepare,sp-a,sp-b,judge}.json`,
  `docs/h7r/v9/LEARN-SCALE-1/prepare.json` (R1 identities, raw SHA-256 `bcea53b9…`).

## Log

- 2026-12-23 claude: implemented. Choices the reviewer should check:
  - The runner does not export `OMP_NUM_THREADS` (B1 did): the engine workers run the policy on 1 thread, as in the
    LEARN-SCALE-1 R1 runs that G0-b replays; the parent sets 4 torch threads and records no numbers of its own.
  - A worker's identity in a game record is `learn_scale.worker_identity` plus the factory's `model_hash`, `cert_key`
    and `uncertified`; the canonical side of G0-a has budget [50, 100] and no key. The LEARN-SCALE-1 rows are checked
    against `learn_scale.expected_worker` of today's checkout (a changed runtime hash is an identity STOP).
  - Filler games end by an exception at their next move (`Stoppable`); queued fillers are cancelled. The measured wall
    time is descriptive only.
  - A finished measure configuration is kept only if its summary file names this experiment, the raw file SHA-256
    and the same configuration; otherwise both files are removed and it is measured again.
- Verification: `python -m pytest -q tests/test_tb_v3_bignet.py tests/test_bignet_b2.py` (see the PR); ruff E,F clean.
- 2026-12-23 claude: review of a1493a3 (BLOCK, 4 major / 3 minor) fixed:
  - M1: `g0_plan` / `r1_plan` / `measure_side` rebuild every pass identity, worker identity and certification key
    from the contract; verify demands them of the record and recomputes with them; `config_result` checks each row's
    pass identity and its game / opening seeds (run seed 9211, games 0-39); `verify_prior` refuses an earlier stage
    whose verdict ends the experiment.
  - M2: an identity STOP from `compare_passes` (and a FAIL) carries the comparison reasons as `reason`.
  - M3: move times finite and >= 0, at least one engine move, game seconds, T, G and the wall time finite and
    positive (else a measure STOP); judge stops on a non-finite or non-positive G and writes non-finite numbers as
    strings, so the record publishes with `allow_nan=False`.
  - M4: `certified_keys` adds the LEARN-SCALE-1 R1 key (H3 + C5, fast6, k = 8, on its recorded runtime hash):
    h3c5-s400 on fast6 is certified, S600+ and H3 + B1 a are not; an unreadable or mismatched kept configuration
    (experiment, device, configuration, SHA-256, identities) is measured again instead of stopping.
  - m1: `tb_v3_fast6_evidence.py`, `h7c_targets.py`, `h7r_ledger.py` added to SOURCES. m2: `make_agent` checks the
    allowed models on fast6 too. m3: prepare frees the parent's models (and the CUDA cache) before the smoke games;
    the smoke game's worker identity, pass identity and move count are checked.
  - Tests: 39 passed (`tests/test_tb_v3_bignet.py tests/test_bignet_b2.py`, 17 subtests); ruff E,F clean.

## Review

- 2026-12-23 reviewer (pasted by the user; Antigravity-format review): BLOCK at a1493a3, 4 major / 3 minor (verify
  trusted the record instead of the contract; identity stops without a reason; non-finite timing values; LEARN-SCALE-1
  R1 key and kept-configuration recovery; sources, fast6 allowed models, smoke checks). Fixed in 714d2bc.
- 2026-12-23 reviewer: PASS at 714d2bc (re-review of 78685ac..714d2bc; all seven findings confirmed with their
  regression tests; a corrupted gzip kept file returns None and is measured again).
