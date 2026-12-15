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
  the `check_track_b_frozen.py` entry and the AGENTS.md section 1 paragraph. Review range `2d8a5b6..<step 2>`.

## Review

- 2026-12-15 codex: BLOCK at `7b25359` (major 1, driver version validation); section 1 coverage and no-mutation PASS.
- 2026-12-15 codex: PASS at `2d8a5b6` (re-review `7b25359..2d8a5b6`; driver validation, WSL fallback, no file on
  failure; 10 tests + 12 extra failure scenarios). Desktop `env` run may proceed.
