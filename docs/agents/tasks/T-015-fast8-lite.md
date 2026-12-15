# T-015: fast8 lite step, bench 6 (in-worker CUDA Graphs, policy on the GPU)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-h9rlsj` (session branch) |
| Status | in progress |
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

## Review
