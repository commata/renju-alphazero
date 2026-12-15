# T-016: V9-LITEV-1 (fast6g, value CUDA Graph) implementation

- Owner: claude
- Base branch: feat/v9 (work branch `claude/project-thread-h9rlsj`)
- Reviewer: codex
- Contract / plan: `docs/h7r/v9/V9-LITEV-1-draft.md` v3, approved by the user on 2026-12-15 (decision card
  "승인 (문턱 1.15/1.05, 8 worker)").
- Status: environment pinned (2026-12-15); step 2 (graph leaf, runtime module, evidence, gates G0 / G1 / G2) written,
  awaiting Codex code review. No gate has run.

## Write scope

- `src/rt30/value_graph.py` (environment snapshot now; `GraphValueLeaf` after the pinning)
- `scripts/fast6g_gate.py` (`env` now; `g0`, `g1`, `g2`, `verify` later)
- `tests/test_fast6g_gate.py`, later `tests/test_fast6g.py`
- later: `src/analysis/tb_v3_fast6g.py`, `src/analysis/tb_v3_fast6g_evidence.py` (they match the `tb_v3*.py` PINNED
  pattern; the approved draft section 2.1 names them as new files of this step)
- `docs/h7r/v9/V9-LITEV-1-draft.md` (status, pinned environment values), this task file
- later, only with the user's separate OK: the `scripts/check_track_b_frozen.py` entry and the AGENTS.md section 1
  paragraph (draft section 2.2)

## Forbidden

All frozen and PINNED files of AGENTS.md section 1, in particular `src/analysis/tb_v3*.py` other than the two new
files above, `src/rt30/fast*.py`, `src/hybrid/h6_value_leaf.py`, `h4_policy.py`, the fast6 gate tools and records,
`canonical.py`, every contract JSON.

## Done criteria (this step)

- `env` reads the draft section 1 table (GPU name and compute capability, driver, torch, CUDA, cuDNN, the two TF32
  flags, float32 matmul precision, cuDNN benchmark / deterministic, deterministic algorithms,
  `CUBLAS_WORKSPACE_CONFIG`, `NVIDIA_TF32_OVERRIDE`) and changes none of them.
- It refuses CUDA when no driver version can be read, and CPU unless `--allow-cpu` (smoke only).
- Tests pass on CPU without numpy; ruff E,F clean.

## Log

- 2026-12-15 claude: `env` step (`src/rt30/value_graph.py`, `scripts/fast6g_gate.py env`, 7 tests). Verified with
  `PYTHONPATH=src:. python3 -m pytest -q tests/test_fast6g_gate.py` (7 passed) and
  `ruff check --select E,F --line-length 120` on the three files (clean). Codex review range: `d15464f..aefc1ee`.

- 2026-12-15 claude: Codex BLOCK (`d15464f..7b25359`, M1: `driver_version()` took the first word of any output, so
  `N/A`, `[Not Supported]`, `No devices were found` passed). Fixed: `is_driver_version` (dotted numeric only, every
  GPU line valid and equal), the WSL path is tried when the first answer is invalid, `env` refuses anything else and
  writes no file. 10 tests (17 subtests) pass; ruff clean. Re-review range `7b25359..bfe5cf3`.

- 2026-12-15 claude: desktop `env` (at `2d8a5b6`) matched the expected values; pinned in
  `rt30.value_graph.PINNED_ENVIRONMENT` and the draft (section 3) before any gate.
- 2026-12-15 claude: step 2. `src/rt30/value_graph.py` (`GraphValueLeaf`, shadow mode, environment check),
  `src/analysis/tb_v3_fast6g.py` (runtime identity, arena / S400 builders, gate / production entries),
  `src/analysis/tb_v3_fast6g_evidence.py` (correctness evidence, adoption), `scripts/fast6g_gate.py` g0 / g1 / g2,
  `tests/test_fast6g.py`. `agents_pinned --changed` lists `tb_v3_fast6g.py`, `tb_v3_fast6g_evidence.py` (the
  `tb_v3*.py` pattern) and `value_graph.py` (named by the new SHA table): all three are new files of draft
  section 2.1, approved with the draft. Verified: `PYTHONPATH=src:. python3 -m pytest -q tests/test_fast6g.py
  tests/test_fast6g_gate.py` (30 passed, 48 subtests) and ruff E,F on the changed files (clean). CUDA paths (graph
  capture, the three gates) are not run in the cloud. Not yet done (needs the user's OK, draft section 2.2):
  the `check_track_b_frozen.py` entry and the AGENTS.md section 1 paragraph. Review range `733c42f..516c400`.
- 2026-12-15 claude: Codex BLOCK on `733c42f..d07f40a` (M1 gate order, M2 records not re-derived, M3 G2 worker
  count; m1 G1 resume, m2 production checks per agent, m3 G2 game time distribution). Fixed: G1 needs the official
  G0 PASS record and G2 those of G0 and G1, checked by `tb_v3_fast6g_evidence.verify_record` before any worker and
  named by SHA-256 in the new record (`prior`), which the evidence check links to the committed files; G0 is
  re-derived from `per_game`, G1 from per-game `rows` (both E runs' keys, moves, arena and run SHA-256, worker
  mismatches, replays per worker), G2 from derived seeds, pass identities, `games_by_worker` (8 workers, each with
  games) and `replays_by_worker`; `g2_analyze` fails unless 8 workers played in each pass; `game_seconds` quantiles
  per pass; production `make_agent` checks the records once per runtime hash and record bytes. m1 (G1 resume) left
  as is (Codex: acceptable). 35 tests (58 subtests) pass; ruff clean. Re-review range `d07f40a..e6e43f4`.
- 2026-12-15 claude: Codex re-review BLOCK on `d07f40a..f4af91b` (G2: pass identity checked on 3 fields only;
  both passes on the same wrong seeds passed). Fixed: `tb_v3_fast6g_evidence.g2_identity` builds the whole pass
  identity (selfplay run identity for the canonical models on CUDA, cycle 1, seed 8800, S400, runtime), the gate
  writes it and the evidence compares it exactly; `derived_seeds` gives the pre-registered seeds, `g2_analyze` and
  `g0_verdict` check every game's seeds against them (`seed_mismatch_games`), and the evidence checks G0 per-game
  seeds and G2's empty seed mismatches. Regression tests for the five cases. 35 tests (66 subtests) pass; ruff clean.
  Re-review range `f4af91b..1ee044e`.

## Review

- 2026-12-15 codex: BLOCK at `d07f40a` (major 3, minor 3); graph capture, G0 cache balance, G1 pairing and G2
  timing window found sound.
- 2026-12-15 codex: BLOCK at `f4af91b` (M2 remainder: G2 identity and seeds); M1, M3, minors resolved.

- 2026-12-15 codex: BLOCK at `7b25359` (major 1, driver version validation); section 1 coverage and no-mutation PASS.
- 2026-12-15 codex: PASS at `2d8a5b6` (re-review `7b25359..2d8a5b6`; driver validation, WSL fallback, no file on
  failure; 10 tests + 12 extra failure scenarios). Desktop `env` run may proceed.
- 2026-12-15 claude: Codex re-review of `f4af91b..aba0eeb`: PASS (identity tampering 14/14 rejected, the same wrong
  seeds in both passes caught 60 + 60 with G2_FAIL; 35 CPU tests, ruff). Next: official G0 -> G1 -> G2 on the desktop
  (worktree `~/renju-wt/fast8` at `aba0eeb` or later docs-only commits, records to `runs/agents/claude/litev/`,
  committed afterwards by Claude), only once VALUE-HEAD-1 has finished and the idle check passes.
- 2026-12-15 claude: official gates ran on the desktop at `56995e3` (clean tree). G0_PASS (84,678 replays, 0 mismatches,
  max diff 0), G1_PASS (200 games, 3,201 moves, counters equal, 76,017 replays), G2_PASS (60/60 equal, speed-up
  1.438, SPEED_PASS). Records committed under `docs/h7r/v9/V9-LITEV-1/` with `adoption.json` (adopt, by rule).
  `check_fast6g_evidence()` and `check_fast6g_adoption()` pass on the committed files. Open: the
  `check_track_b_frozen.py` entry and the AGENTS.md section 1 paragraph (user's OK), then the PR to `feat/v9`.
- 2026-12-15 claude: user chose (card) the rules and checker step, then a PR to `feat/v9`. Merged `origin/feat/v9`
  (0ab53b6) into the branch (fast6g runtime hash unchanged, evidence re-checked). Added the fast6g checks to
  `scripts/check_track_b_frozen.py` (runtime + evidence/adoption, pending until the records exist) and the AGENTS.md
  section 1 paragraph. `check_track_b_frozen.py --no-models` PASS in the cloud (native cores built); tests
  `test_fast6g*.py` 35 passed, `test_track_b_guard.py` 6 passed.
- 2026-12-15 claude: Codex review of PR 28 (`336b7a6..90d8f50`): BLOCK, 1 major (fast6g records missing gave PENDING
  and a passing checker). Fixed: `check_track_b_frozen.check_fast6g_records` always checks the four records (a missing
  one raises), no `allow_pending`; tests `CheckerRecordsTest` (each record missing, checker row FAIL). Also for the
  torch-free CI job: torch-needing fast6g / fast8 test classes skip with the exact reason "requires torch", and
  `test_fast8_bench` restores the torch flags `fast8_bench` sets (it broke `test_fast8_lite_bench` in one process).
  Tests: fast6g, fast6g_gate, fast8_bench, fast8_lite_bench 55 passed; fast8_infer + track_b_guard 17 passed; the five
  files torch-free: 0 errors, skips all "requires torch"; checker `--no-models` PASS.
- 2026-12-15 claude: Codex re-review of `90d8f50..41a7466`: PASS with minor (`CUBLAS_WORKSPACE_CONFIG` left set by
  the fast8 bench tests). Fixed: the bench test class restores it after the class (the bench sets it on import and
  its tests check it). fast8_bench + fast8_lite_bench in one process: 18 passed, variable back to unset. Merge waits
  for the user's OK and for VALUE-HEAD-1 to finish (its runner pushes to `feat/v9`).
