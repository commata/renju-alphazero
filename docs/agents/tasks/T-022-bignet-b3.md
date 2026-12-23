# T-022: BIGNET-B3-1 tools (big network vs H3 + C5 at equal simulations, then at equal time)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | antigravity or codex, the user's pick (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (PR to `feat/v9`) |
| Status | done (code review PASS at 141b249; contract written, approvals false) |
| Created | 2026-12-23 by claude (the user approved the eight draft decisions and "merge, then implement") |

## Goal

Implement the approved BIGNET-B3-1 contract draft (`docs/h7r/v9/BIGNET-B3-1-draft.md` v2.1): the new factory, a stage
tool, a seed registry, the desktop runner and tests, so that after a code review (Antigravity or Codex) the contract
JSON can be written and the user can run B3 on the desktop.

## Write scope

- `src/analysis/tb_v3_bignet_b3.py` (shown PINNED by the `tb_v3*.py` pattern; draft 2.3 and section 9 decision 1,
  approved by the user on 2026-12-23 12:11 KST)
- `src/hybrid/bignet_b3_seeds.py`
- `scripts/bignet_b3.py`
- `scripts/bignet_b3_run.sh`
- `tests/test_tb_v3_bignet_b3.py`, `tests/test_bignet_b3.py`
- `AGENTS.md` section 1: one line for `tb_v3_bignet_b3` (draft section 9 decision 8, approved)
- `docs/agents/tasks/T-022-bignet-b3.md`
- later, after the code review: `docs/h7r/v9/BIGNET-B3-1/bignet-b3-contract.json` (`write-contract`, approvals false;
  flags only on the user's word)

## Forbidden

- Every frozen engine and runtime file (TB-V3, fast5, fast6, fast6g, fast7*), `canonical.py`, the checker manifests.
- `src/analysis/tb_v3_bignet.py`, `scripts/bignet_b2.py`, `src/hybrid/bignet_b2_seeds.py` (pinned by the B2
  contract: editing them would leave the B2 records unverifiable), `scripts/learn_scale.py`,
  `scripts/value_head_confirm.py`, `scripts/h7c_selfplay.py`, `scripts/h7c_arena.py` (all used unchanged).
- Running any stage or writing stage records (the user runs the runner).

## Done criteria

- [x] Factory `analysis.tb_v3_bignet_b3` per draft 2.3: factors 8 / 24 / 28 / 32 / 36 (S400-S1800), the B2 factory's
      model checks, runtime check, runtime hash and certification key unchanged (k = 8 gives B2's key), pair
      architectures big 128 x 10 + 8 x 128 and h3c5 64 x 4 + 1 x 64, the `GATE` table (prepare smoke row included),
      an arena-stage fast6 agent refused without its key, other stages marked uncertified; `side_info` for game rows.
- [x] Stage tool with prepare, g0, suites, arena-s, judge-s, calibrate, r1, arena-t, judge, verify, write-contract;
      the contract checked in full against the checkout; every stage verifies the earlier records (raw files included)
      before it runs; the chain stages (prepare, g0, suites) must have passed.
- [x] prepare: model files and pair checks, the BIGNET-B2-1 records verified records-only by the B2 tool (judge
      CPU_POLICY_OK), the B2 R1 and LEARN-SCALE-1 R1 raw file SHA-256 and their games 10-29, today's fast6 runtime
      hash equal to both recorded runs, the fast6 evidence, seeds, an empty runs folder, one smoke game (big, fast6).
- [x] g0: the new factory k = 8 fast6 against the B2 R1 fast6 raw games 10-29 (big) and the LEARN-SCALE-1 R1 fast6
      raw games 10-29 (h3c5), identity before equality; any failure STOP_RUNTIME with its reason.
- [x] suites: O1-b3-a / O1-b3-b, no class shared with an earlier suite, a contract sample or each other (the
      exclusion list pinned at a commit, as VALUE-HEAD-CONFIRM-1, plus its two suites and contract).
- [x] arena-s / arena-t: B3-own arena chunk; every game records both sides' loaded models, budget, runtime, runtime
      hash, factor and key read from the built agents; checked live, on resume, in R3 and in verify; R3 first 10
      pairs per suite on fast5. arena-t opponent at k_eq, keys from the r1 record.
- [x] judge-s (S_PASS / S_FAIL / S_STOP); calibrate, r1, arena-t record SKIPPED when the plan says so.
- [x] calibrate: B2's measure method with this contract's seeds; exact `Fraction` selection (1/10 MATCHED, 1/5 APPROX,
      ties to the larger k, a bad T STOP_RUNTIME); a corrupt or foreign kept configuration is measured again.
- [x] r1: h3c5 at k_eq fast5 vs fast6 on G2 games 10-69: R1_PASS / R1_FAIL / STOP_RUNTIME / STOP_ILLEGAL.
- [x] judge: draft section 5 in order (BIGNET_STRONGER, BIGNET_APPROX_STRONGER, NET_BETTER_SLOW with T_NOT_SIGNIFICANT /
      T_NOT_MATCHED / T_R1_FAILED / T_STOPPED, NOT_STRONGER, the arena-s STOP).
- [x] Runner: the B2 runner with these stages; suites commits its two files; a chain stop ends the run; a later
      STOP_* pauses it and `finish` records the rest.
- [x] Code review PASS (Codex, 141b249), then `write-contract` (approvals false).

## Log

- 2026-12-23 claude: tools written. Verification below.
- 2026-12-23 claude: verification at f3f0f51: `pytest -q tests/test_tb_v3_bignet_b3.py tests/test_bignet_b3.py` 41
  passed; `tests/test_agents.py tests/test_agents_pinned.py tests/test_tb_v3_bignet.py` 24 passed; ruff E,F clean;
  `bignet_b2.py verify --stage judge --records-only` still passes.

## Review

- 2026-12-23 codex (code review of 9163b06..f3f0f51, pasted by the user): BLOCK, 3 major + 1 minor.
  - M1 R1 passed with wrong derived seeds on both passes -> `seed_problems` recomputes every game's seeds (g0 both
    references and passes, r1, smoke) live and from the raw file; wrong seeds give STOP_RUNTIME; g0 / r1 refuse a pass
    set other than the planned one.
  - M2 records-only accepted a PASS without its evidence (empty R3, `comparison_verdict([])`) -> `check_comparison`
    (exact passes, game counts, completion, equal counts against the verdict) for g0, r1 and R3; arena records now
    carry their pair tables, checked by `check_tables` (two suites, 600 pairs each, valid scores) and the bootstrap
    block is recomputed from them in both verify modes (raw mode also rebuilds the tables).
  - M3 `finish` could start a full run -> the runner's `finish_ready` needs a committed STOP_* of arena-s, calibrate,
    r1 or arena-t, and every stage gets `--finish`, with which the tool refuses to play or measure.
  - m1 a filler error after the last measured game -> checked again after the pool shut down.
  - Kept as reviewed: G0 reference identities from the recorded runs; calibrate errors become STOP (no retry).
  - After the fixes: `pytest -q tests/test_tb_v3_bignet_b3.py tests/test_bignet_b3.py` 48 passed; ruff E,F clean.
- 2026-12-24 codex (re-review of f3f0f51..85c042f, pasted by the user): BLOCK, 1 major left (M1, M3, m1 PASS).
  - M2 remainder: `check_tables` did not tie the pair score to the two results -> each pair must be the picked opening
    of its suite in pick order with its class, both results known, `pair_score` = the mean of their scores and
    `score_split` = score != 0.5 (`h7r_eval.pair_table`'s rule); a set-aside pair must be an opening of the suite.
    Regression cases: loss/loss scored 1, win/loss scored 0.75, a wrong split, a foreign or reordered opening, a
    wrong class, an unknown result, a foreign set-aside pair. `pytest -q tests/test_tb_v3_bignet_b3.py
    tests/test_bignet_b3.py` 48 passed; ruff E,F clean.
- 2026-12-24 codex (final re-review of 85c042f..141b249, pasted by the user): PASS, no further findings.
