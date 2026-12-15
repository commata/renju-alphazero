# T-015: fast8 lite step, bench 6 (in-worker CUDA Graphs, policy on the GPU)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-h9rlsj` (session branch) |
| Status | bench 6 extended (lite-V, TF32 control); Codex review pending |
| Created | 2026-12-15 by claude (user decision in the fast8 thread: "가벼운 방식 먼저 (서버 없음)") |

## Goal

T-012 showed the neural network takes 40% of fast6 S400 time (policy on the CPU 2.0 ms per call, value eager on
CUDA 1.17 ms per forward) and a demand of about 1,100 requests/s, a tenth of the measured GPU / server capacity
(`/mnt/project-files/fast8/prebench/`). The user chose the lite step first: no server, every worker keeps its
networks but replays the value from a CUDA Graph and runs the policy on the GPU from a CUDA Graph (plan section 12).
This task adds bench 6, which checks the two things the lite estimate rests on: whether the value graph is bit
identical to today's eager value (then the value half keeps the same moves), and the per-call latency when 8 worker
processes share the GPU. No runtime step, no contract, no engine change.

## Write scope

- `scripts/fast8_lite_bench.py`, `tests/test_fast8_lite_bench.py` (new)
- `docs/h7r/v9/V9-FAST8-PLAN.md` (section 12)
- this task file

## Forbidden

As T-014: everything PINNED (frozen engines, fast4 / fast5 / fast6 sources, `src/analysis/tb_v3*.py`,
`src/rt30/fast*.py`, `h4_policy.py`, `h6_value_leaf.py`), contracts, merging into `feat/v9`, desktop runs by agents.

## Done criteria

- `equiv` and `contention` run on CPU smoke (tests), refuse bad arguments, and write nothing when a worker fails.
- Production settings: no torch flags, no `CUBLAS_WORKSPACE_CONFIG`, models loaded as `tb_v3_fast6_net` does.
- Codex review; the user runs both on the idle desktop; Claude analyses the records.

## Log

- 2026-12-15 claude: `scripts/fast8_lite_bench.py` (`equiv`: value graph vs eager bit identity, policy GPU vs CPU
  difference and top-move changes, single-process latency of four paths; `contention`: P spawned processes, today's
  calls then lite calls, barrier per phase, T-012 call mix 39 : 61, p50 / p99 per kind, calls/s). Verification:
  `python -m pytest -q tests/test_fast8_lite_bench.py` -> 4 passed (CPU, no NumPy); ruff E,F at 120 clean;
  `agents_pinned.py` free for all files.
- 2026-12-15 claude: codex BLOCK fixes (`6ae8cc5` -> this commit):
  - M1: every output is validated (value: float32, shape [1], finite, in [-1, 1]; policy: finite, non-negative,
    sums to 1, zero on illegal moves) and an invalid one raises `BenchError`; `all_identical` needs both the first
    and the repeated comparison to match on every position.
  - M2: phases never overlap (today warm-up, barrier, timed, barrier, lite warm-up, barrier, timed, barrier); the
    parent re-checks with system-wide monotonic times and computes calls/s over first start to last end.
  - m1: each worker reports the four model SHA-256 (checkpoints and metadata), torch flags, thread count and the
    `CUBLAS_WORKSPACE_CONFIG` value it saw (read only); the parent refuses workers that differ.
  - m2 / m3: an `interpretation` field in both records and plan section 12 limit the claims (network-call only,
    saturated load, equiv is evidence of a possible A-class value graph, certification needs a search replay).
  - Tests: NaN on both paths, invalid policy, run-to-run mismatch, slow worker with phases kept apart.
    `python -m pytest -q tests/test_fast8_lite_bench.py` -> 8 passed; ruff E,F at 120 clean.
- 2026-12-15 claude: codex re-review fixes (`f408ee5` -> this commit): timed-call outputs are kept and validated
  after the clock stops (equiv per path; contention per phase after the phase barrier), and every contention round
  must report the same models and settings as the first. Tests: NaN only in timed equiv calls, NaN only in timed
  contention calls (hidden `--test-nan-after`), rounds with other models. `pytest -q tests/test_fast8_lite_bench.py`
  -> 11 passed; ruff E,F at 120 clean.
- 2026-12-15 claude: bench 6 extension after the desktop run (user plan step 1): `contention` now runs four
  configurations in order (`CONFIGS`: today, lite_v = CPU policy + value graph, lite_vp, lite_vp_fp32 = policy graph
  captured with TF32 off), each fenced and validated as before; `equiv` adds the TF32-off policy control (CPU vs GPU
  with TF32 off, GPU eager vs graph) and the latency of GPU policy logits without `masked_softmax`. Tests 11 passed.
- 2026-12-15 claude: codex minors on `cdc1e3e`: (1) before and after capturing the TF32-off policy graph, the
  value (eager and graph) on 4 probe positions and all torch flags must be bit / value identical, recorded as
  `tf32_guard`, else `BenchError`; (2) the TF32-off block restores the cuDNN flag and the float32 matmul precision
  string (covers `medium`) and fails if any flag is not back; its docstring names both uses (the fp32 capture and
  the fp32 eager calls of `equiv`). Flags now include `float32_matmul_precision`; the environment records
  `NVIDIA_TF32_OVERRIDE` (read only). Tests 12 passed.

## Review

- 2026-12-15 codex (user-forwarded): BLOCK at `6ae8cc5`, major 2 (NaN / repeat mismatch counted as identical;
  contention phases could overlap) and minor 3 (model identity and worker settings, interpretation, scope of the
  identity claim). Graph capture of `ValueLeaf._fn` with D4 and the int32 bit comparison confirmed.
- 2026-12-15 codex (user-forwarded): BLOCK at `f408ee5`, major 1 (outputs of the timed calls not validated) and
  minor 1 (no model identity check across process-count rounds). M2, m2, m3 resolved.
- 2026-12-15 codex (user-forwarded): PASS at `4d4bc56` (timed-output validation and cross-round identity check
  resolved; CPU tests 11/11, ruff, diff check). Desktop bench 6 may run on an idle desktop.
- 2026-12-15 codex (user-forwarded): PASS with minor at `cdc1e3e` (direct before/after value check around the
  TF32 switch; describe both TF32-off uses and restore non-boolean matmul precision). Desktop run allowed.
