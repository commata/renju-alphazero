# T-016: V9-LITEV-1 (fast6g, value CUDA Graph) implementation

- Owner: claude
- Base branch: feat/v9 (work branch `claude/project-thread-h9rlsj`)
- Reviewer: codex
- Contract / plan: `docs/h7r/v9/V9-LITEV-1-draft.md` v3, approved by the user on 2026-12-15 (decision card
  "승인 (문턱 1.15/1.05, 8 worker)").
- Status: step 1 (`env` sub-command) written, awaiting Codex review; then the desktop `env` run and the pinning of
  its values in the draft (section 3) before anything else.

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
  `ruff check --select E,F --line-length 120` on the three files (clean). Codex review range: `d15464f..<this commit>`.

## Review
