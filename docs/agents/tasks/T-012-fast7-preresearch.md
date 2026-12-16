# T-012: fast7 pre-research: re-measure fast6's residual bottlenecks and decide GO / NO-GO

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user (plan and verdict) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-012-fast7-preresearch` |
| Status | review passed (Codex PASS at `ef7cdac`); merge after LEARN-SCALE-1 ends with the user's OK, then the desktop run |
| Created | 2026-12-13 by claude (user request: run LEARN-SCALE-1 on fast6 now, develop fast7 in parallel) |

## Goal

A measured split of fast6's remaining S400 self-play time (tree-move groups with the solver broken down by
function, plus the non-tree routes) and, from it, a conservative and a nominal speed-up estimate for each fast7
candidate, ending in a GO / NO-GO verdict against the threshold in `docs/h7r/v9/V9-FAST7-PLAN.md` section 5.
No runtime code (no fast7) is written in this task.

## Write scope

- `docs/h7r/v9/V9-FAST7-PLAN.md` (the plan; result section after the measurement)
- `scripts/fast7_probe.py` (new; working name) and `tests/test_fast7_probe.py` (new)
- `runs/agents/claude/t012/**` (git-ignored outputs)
- this task file

## Forbidden

- Everything PINNED, in particular: `FAST6_SOURCES` (`src/analysis/puct_value_lazy.py`, `src/rt30/fast6.py`,
  `src/rt30/treecore/`, `src/rt30/native/forbidden.c`), `src/analysis/tb_v3_fast6.py`,
  `src/analysis/tb_v3_fast6_evidence.py`, `src/analysis/tb_v3_fast6_net.py`, all `tb_v3*.py`, fast5 files, frozen
  engine files (AGENTS.md section 1).
- LEARN-SCALE-1: its draft, contract JSON, tools and seeds, and the PR 21 branch `claude/project-thread-hwrls8`.
- Existing measurement tools `scripts/selfplay_perf_profile.py`, `scripts/selfplay_tree_probe.py`,
  `scripts/selfplay_throughput_s400.py`, `scripts/fast6_g*.py` (import only).
- Any desktop run, GPU use or long CPU job while the AGENTS.md 2.2 check is not idle. The desktop measurement runs
  only in a window the user picks (plan section 4.2, decision 2) and never delays LEARN-SCALE-1.
- Merging into `feat/v9` while LEARN-SCALE-1's runner is active.

## Done criteria

- [x] User reviewed the plan (section 9 decisions approved 2026-12-13, recorded below).
- [ ] `scripts/fast7_probe.py` plays games on the fast6 runtime (canonical models only) without rebinding names
      (observes function objects via `sys.monitoring`, as T-008). Every pass checks
      `rt30.fast6.installed_parts() == PARTS` and `tb_v3_fast6.check_bound()`; `frozen_bindings()` is a fast5-process
      check and is expected to be false here. Hooks follow the fast6 path (`puct_value_lazy._search_lazy`,
      `rt30.fast6.search_candidates` with direct and fallback answers split, deferred / skipped expansions). Three
      passes with identical game records; time outside the PUCT search split by function (Python vs C); non-tree
      route shares.
- [ ] C5 analysed from existing records only (LEARN-SCALE-1 `prepare.json` R1, and the self-play JSONL via
      `scripts/selfplay_time_profile.py` after the run, read only). No C5 probe without a separate approval
      (AGENTS.md section 1 limits candidate models on fast6 to `learn_scale` tools).
- [x] Unit tests (random weights, CPU) and ruff pass; Codex review PASS before the desktop run (PASS at `ef7cdac`).
- [ ] Desktop measurement done by the user in an idle window; aggregates written into the plan's result section.
- [ ] Verdict stated exactly by plan section 5; next step proposed (`V9-FAST7-1-draft.md` or deferral).

## Context

- `docs/h7r/v9/V9-FAST7-PLAN.md` (this task's plan)
- `docs/h7r/v9/V9-FAST6-1-draft.md` sections 2.3 (process isolation), 6.1 (G2 result), 9 (fast7 candidates)
- `docs/agents/tasks/T-008-tree-probe.md` (probe design, Codex findings on estimates vs bounds)
- `docs/h7r/v9/research/V9-SPEED-RESEARCH.md` (T-007 candidates, exactness classes)
- `docs/h7r/v9/LEARN-SCALE-1-draft.md` sections 5 (fast6 re-certification), 7 (schedule), 9 decision 7 (workers)
- `docs/h7r/v9/V9-FAST6-1/g2.json` (`v8_tree_seconds` vs `tree_seconds` vs `all_seconds`), `docs/h7r/v9/LEARN-SCALE-1/prepare.json` (R1)

## Log

- 2026-12-13 claude: task and plan draft v1 created at the user's request. No approvals recorded.
- 2026-12-13 claude: Codex review of v1 (`80f3b59`, relayed by the user; Codex's own record is `624315a` on the local
  branch `agent/codex/T-012-review`): BLOCK, 4 majors. All four checked against the code and records and addressed
  in plan v2 (plan section 10): P2 dropped (`h4_policy.py:33` already calls the policy head only); P3 / P4 premises
  corrected (fast6 computes value on the first visit and policy on the second selection; `legal_black_points` already
  pre-counts axes); probe hooks and checks moved to the fast6 path, C5 limited to existing records; time split
  recomputed from `g2.json` (PUCT search 60.3 %, tree-move time outside the search 28.1 %, non-tree routes 11.6 %)
  and the C5 baseline taken from R1 (fast6, 8 workers, 499 games/h). Priority now S1 > P1 > P4 > P3.
- 2026-12-13 claude: Codex re-review of v2 (`79afc1d`, relayed by the user; Codex record `2c67a71`, local): PASS with
  minors. Plan v3 addresses the three minors: resumed self-play runs mark worker utilisation and total throughput as
  not computable (JSONL holds every game, `wall_seconds` only the resumed part); P1's 1.09x is labelled nominal and the
  conservative-estimate costs and discounts are fixed before the measurement; `v8_tree_seconds` is defined as the
  search plus its immediate diagnostics, with the total outside-search time (858.7 -> 774.8 s). The probe
  implementation starts after the user's OK on the plan.

- 2026-12-13 claude: user approval recorded. On the decision card "fast7 계획 v3의 §9 결정 다섯 가지를 권고안대로
  승인할까요?" the user chose "권고안대로 모두 승인" (all five section 9 decisions as recommended in v3 `5d2be47`,
  including the section 5 conservative-estimate rules). Merge into `feat/v9` waits for LEARN-SCALE-1 to end.
- 2026-12-13 claude: implemented `scripts/fast7_probe.py` and `tests/test_fast7_probe.py`.
  - Passes: baseline (no events), timed (`NestedTimer`: inclusive and exclusive time of every BOUNDARIES call, `in` /
    `out` of the fast6 loop `puct_value_lazy._search_lazy`; exclusive times plus rest partition each move), cprofile
    (per-route self time, native functions apart, native self time by calling Python function). Game records of the
    three passes must be identical. Workers load fast6 through `fast6_g2.load_pass('fast6', ...)`, then check
    `installed_parts() == PARTS` and `tb_v3_fast6.check_bound()` (again after every game); the parent checks the
    canonical models (`tb_v3.MODELS`) and `check_fast6_evidence()`.
  - No T-008-style cache simulation pass: P1's hit rate is T-008's (fast6 is exact); P3's reuse count is the policy
    calls inside the loop.
  - Verification (container, Python 3.13.18, no torch, CPU):
    `PYTHONPATH=src:. python -m pytest -q tests/test_fast7_probe.py` -> 9 passed;
    with `tests/test_selfplay_tree_probe.py tests/test_selfplay_perf_profile.py` in the same session -> 41 passed;
    `ruff check --select E,F --line-length 120 scripts/fast7_probe.py tests/test_fast7_probe.py` -> All checks passed.
  - Smoke (not a measurement): one game, 14 plies, budget factor 1, fake policy / value, fast4 + fast6 installed in
    process, all three modes through `play_task` / `merge_passes` / `summarize`: records equal, the loop inside
    `v8_tree_seconds`, cprofile overhead about 3.4x. The torch adapters (`h4_policy`, `h6_value_leaf`, encoding,
    masking) were not loaded there, so their boundary resolution is only checked by the worker at run time.
  - For Codex: least sure of (1) whether BOUNDARIES misses a Python hot path outside the loop (the smoke's top
    cProfile entries were `analysis/threats.py` generator expressions and `renju/rules.py:run_length`, both reached
    through the solver boundaries, so they land in `solver`); (2) the `in` / `out` rule for calls nested in a
    boundary that itself started outside the loop; (3) `check_fast6_worker` after each game (the G2 loader's
    `TreeTimed` wrapper stays in place).
- 2026-12-13 claude: added thread CPU time next to wall time in the timed pass (`thread_time_ns`; `self_cpu_seconds`,
  `inclusive_cpu_seconds`, `groups_cpu`, `cpu_share_of_wall`), at the request of the fast8 design thread (Codex's
  fast8 review: the value wall time includes the CUDA synchronisation wait, which must not be costed as CPU work).
  Measurement only, inside the approved scope. A spinning wait still counts as CPU time.
  - Verification: `PYTHONPATH=src:. python -m pytest -q tests/test_fast7_probe.py tests/test_selfplay_tree_probe.py
    tests/test_selfplay_perf_profile.py` -> 43 passed; ruff on both files -> All checks passed; smoke as before.
  - Smoke observation for review: `search/mcts_v321.py` generator expressions still rank high in cProfile under fast6,
    so some candidate-scoring helpers run outside the patched `_search_candidates_v321` (root preparation); the
    timed pass shows where.
- 2026-12-13 claude: Codex code review of the probe (`79afc1d..bb49bcc`, relayed by the user): BLOCK, 2 majors and 3
  minors, all addressed:
  - M1 (P3 overstated): P3 is now counted exactly per search. Positions whose value call ran `encode_game` without a
    mask are kept; each policy call in the loop is root / reusable / value_cache_hit / no_value, and reusable calls
    whose position had an earlier policy call in the game are also counted as `p1_overlap`. The plan uses
    `reusable - p1_overlap` for the conservative estimate.
  - M2 (CPU device accepted): `check_device` refuses anything but `cuda`, and `check_certified_runtime` compares the
    runtime hash to be run with the CUDA hash certified by `check_fast6_evidence()`; both run in the parent and in
    every worker before any game.
  - m1: docstring and plan say wall minus CPU is time off the CPU (GPU wait, scheduling, I/O), not all removable.
  - m2: the CPU clock is now read inside the wall interval (start: wall then CPU; end: CPU then wall), and
    `calibrate()` records the timer's floor per empty boundary pair in the report.
  - m3: legal-move / mask / encoding time split by nearest caller (policy, value, other); `_expand` and
    `leaf_evaluation` added as boundaries (group `puct_loop`) for the expansion counts.
  - Regression tests added for the review's list: root policy only (P3 0), exact leaf then deferred expansion (0),
    value cache hit then deferred expansion (0), value-encoded node expanded later (1), P1 overlap across moves,
    CPU device refused, runtime hash mismatch refused, clock read order, calibration.
  - Verification: `PYTHONPATH=src:. python -m pytest -q tests/test_fast7_probe.py tests/test_selfplay_tree_probe.py
    tests/test_selfplay_perf_profile.py` -> 52 passed (20 in test_fast7_probe); ruff E,F -> All checks passed;
    `git diff --check` clean; the in-process smoke (fake models, fast4 + fast6) still runs all three passes with equal
    records.
- 2026-12-13 claude: Codex re-review of `bb49bcc..8d58ad7` (relayed by the user): BLOCK, 1 major. P3 keyed nodes by
  position (board, side to move, last move), so a transposition (two move orders, one position) let a node whose value
  came from the cache count as reusable on the other order's mask. P3 now keys by the node's move sequence
  (`game.history`); P1's overlap keeps the position key. Regression test `test_p3_transposition_is_two_nodes` (fails on
  `8d58ad7`, passes now). Verification: the three probe test files -> 53 passed; ruff E,F clean; `git diff --check`
  clean.
- 2026-12-14 claude: Codex re-review of `8d58ad7..ef7cdac` (relayed by the user): PASS, no further findings. Next,
  in order: LEARN-SCALE-1 ends; merge into `feat/v9` with the user's OK while no run is active (the probe needs a
  clean checkout); the user runs on the desktop (AGENTS.md 2.2 check idle):
  `python -u scripts/fast7_probe.py --policy-checkpoint <H3 canonical> --value-checkpoint <H6 v3 canonical>
  --device cuda --games 10 --output runs/agents/claude/t012/probe.json` (about 45-60 min).
- 2026-12-14 claude: CI on `13bd185` showed the probe in `test_tb_v3_net.test_never_a_canonical_path`'s user list
  (that test already fails on the base). `check_canonical` now hashes the four model files itself and compares them
  with `tb_v3.MODELS`, so the probe no longer names the candidate-model module; behaviour is unchanged (same keys,
  same check). 53 tests, ruff and `git diff --check` pass. `tests/test_fast7_probe.py` still needs pytest, which the
  CI unittest runner lacks, like the existing probe tests (`test_selfplay_tree_probe`, `test_selfplay_cprofile`);
  that CI gap belongs to T-013. Small post-PASS change: Codex may want to glance at it before the merge.
- 2026-12-16 claude: desktop probe done (2026-12-15, `b8d2705`, 10 games, three records equal, timed overhead 0.3%).
  Result section `V9-FAST7-PLAN.md` §12: Python solver 35.2% of fast6 time (mostly `threats.py`), NN 40.6%,
  `legal_moves` + mask 11.4%. Conservative throughput (§5 rules): S1 1.29x, S1+P4 1.42x, S1+P4+P1 1.56x -> GO.
  C5 route mix matches the probe games (tree 47.0% vs 45.3%). Needs Codex review of the arithmetic before the
  `V9-FAST7-1` draft.
- 2026-12-16 claude: Codex review of `0935d5f` addressed. Major 1: §12 now calls the 1.42x / 1.56x conditional on
  the whole solver and legal/mask groups being ported, and adds a break-even table (S1 alone needs >= 79.2 s of
  ported time; with all of P4, S1 needs >= 44.6 s). Major 2: C5 transfer marked provisional; C5 time-share profile
  (`selfplay_time_profile.py`) before the V9-FAST7-1 draft, C5 speed-up measured in its own re-certification.
  Minor 1: P3 total 32,282 = tree 31,844 + own_vct2 438 (per-route sums), text corrected. Minor 2: spin wait
  phrased as a possible cause. First implementation scope S1 + P4; P1 deferred.
- 2026-12-16 claude: C5 time profile run by the user (feat/v9 36eb050, 10,000 games, 397,267 moves): route time
  shares match the probe games (tree 91.2% vs 89.6%, stage4 5.0% vs 6.4%, own_vct2 2.6% vs 2.7%); 8-worker C5
  mean move 1.14 s vs 0.70 s single-process. Probe v2 (plan §12.8): port-target boundaries (threats decision /
  _after_move / ordered_moves / _board_key, v321 pattern features, tactics.winning_points, mcts_v8 vcf, Game.play /
  undo, rules._classify_black_stone) and the S1 / P4 sums fixed before measuring. New test on a real ThreatSolver
  call; 54 tests (three probe files), ruff and `git diff --check` pass. Needs Codex review, then the desktop run.
- 2026-12-16 claude: Codex review of `36eb050..ad6b5cd` (relayed by the user): Major 1 (`_classify_black_stone` not
  in `OWNED`, so its time dropped out of the per-caller split) fixed with a regression test that fails on `ad6b5cd`;
  Minor 1: §12.8 now gives the exact S1 threshold (1 - 1/1.2) / 0.64 = 26.0416...% and says the verdict uses the
  unrounded formula. 55 tests (three probe files), ruff, `git diff --check` pass.
- 2026-12-16 claude: probe v2 desktop run (`24147b8`, 10 games, records equal, timed overhead 5.3%): plan §12.9.
  Pre-registered S1 port target 170.9 s = 30.26% of 564.7 s (threshold 26.0417%) -> S1 alone 1.240x, S1 + P4
  1.374x, both GO. The run is ~1.86x slower than v1 (value CPU/wall 0.95 -> likely another job on the desktop);
  only shares are used. `ordered_moves` + v321 pattern features are ~75% of S1.
- 2026-12-16 claude: Codex review of `24147b8..0f2b5b7` (relayed by the user): arithmetic PASS. Fixed in §12.9: the
  slowdown is now "cause and effect on the S1 share not established" (no contention claim); the 660 ns floor is no
  longer used as an overhead correction; the two first functions alone (22.58%, 1.169x) are marked below the
  threshold; raw in/out aggregates (incl. `game_play_undo` out-only) listed for re-derivation.

## Review

- 2026-12-14 codex (relayed by the user): probe code review of `8d58ad7..ef7cdac`: PASS. The transposition
  counter-example now gives root 1 / reusable 6 / value cache hit 1 / P1 overlap 0, as expected; 53 tests, ruff and
  `git diff --check` pass; no frozen source changed. Earlier rounds: `79afc1d..bb49bcc` BLOCK (2 majors, 3 minors),
  `bb49bcc..8d58ad7` BLOCK (1 major), all addressed in the Log.
- 2026-12-15 codex (relayed by the user): final re-review of `ef7cdac..a98a950`: PASS, 0 major, 0 minor. The four
  model SHA-256 keys, paths, hashes, and the refusal of a tampered or missing file match the former
  `tb_v3_net.model_identity()`; 53 tests, ruff and `git diff --check` pass; no frozen source changed. The user chose
  to merge PR 22 after this re-review (decision card, 2026-12-15); LEARN-SCALE-1 has ended and the desktop is idle.
- 2026-12-16 codex (relayed by the user): result review of `0935d5f`: arithmetic PASS (S1 1.291x, S1+P4 1.424x,
  S1+P4+P1 1.555x), GO agreed, first scope S1 + P4. Fix before merge: 2 majors (conditional estimate / port scope,
  C5 transfer provisional), 2 minors (P3 total, spin-wait wording).
- 2026-12-16 codex (relayed by the user): re-review of `0935d5f..25f6b96`: PASS, merge OK. Both majors and both
  minors resolved; break-even recomputed (79.21875 s / 44.61875 s). Nit: P3 nominal 4.73 s with the corrected
  denominator (fixed). C5 time-share profile and the port-target re-measurement come before the V9-FAST7-1 draft;
  expect games 10,000 and engine_moves 397,267 in the profile.
- 2026-12-16 codex (relayed by the user): probe v2 review of `36eb050..ad6b5cd`: fix then PASS. Major 1
  `_classify_black_stone` missing from `OWNED`; Minor 1 unrounded GO threshold. Boundaries, recursion, S1/P4
  overlap, exclusions, play/undo split, runtime checks: PASS; 54 tests.
- 2026-12-16 codex (relayed by the user): re-review of `ad6b5cd..8cd26e6`: PASS, merge OK (PR 32 merged at
  `24147b8`). Per-caller split of `_classify_black_stone` sums to its self time; unrounded threshold 26.041666...%.
- 2026-12-16 codex (relayed by the user): probe v2 result review of `24147b8..0f2b5b7`: arithmetic PASS (S1
  1.240x, S1 + P4 1.374x, first two functions 1.169x); merge after fixing the contention wording and checking the
  raw aggregates (`game_play_undo` out only).
- 2026-12-16 codex (relayed by the user): re-review of `0f2b5b7..da38b68`: document PASS (S1 170.89 s, 30.26%,
  1.240x; S1 + P4 1.374x); combined share is 42.52% at full precision (fixed). Raw JSON cross-check pending.
