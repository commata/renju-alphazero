# T-001: S400 self-play cost profile and steady-state throughput tool

| Field | Value |
|---|---|
| Owner | codex |
| Reviewer | claude |
| Base branch | `feat/v9` |
| Work branch | `agent/codex/T-001-selfplay-profiling` |
| Status | open |
| Created | 2026-12-06 by claude (user request: three-agent setup) |

## Goal

Two measurement tools for `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5, written and unit-tested now, run on the
desktop only after the V9-D-ARENA-1 run has finished:

1. a profiler that plays a few S400 TB-V3 self-play games under `cProfile` and reports how the tree-move time
   splits into value-network calls, policy calls, solver / safety checks and the rest (Python);
2. a steady-state throughput sweep for S400 self-play over worker counts (6 / 8 / 10 / 12 / 14) that fixes the
   measurement flaws recorded in `docs/h7-c1.md` (2026-10-23 review): at least workers x 8 games per setting, timing
   starts when every worker is ready, and every worker count must play identical games.

## Write scope

- `scripts/selfplay_cprofile.py` (new)
- `scripts/selfplay_throughput_s400.py` (new)
- `tests/test_selfplay_cprofile.py`, `tests/test_selfplay_throughput_s400.py` (new)
- this task file (Log)

## Forbidden

- Every PINNED file (`python scripts/agents_pinned.py`), in particular `scripts/h7c_selfplay.py`,
  `scripts/h7c_throughput.py` (import them, do not edit) and all engine / runtime files.
- GPU runs while a run is active (AGENTS.md 2.2). Unit tests must run on CPU with fake agents.
- Run seed: use the throughput seed 8800 only, as `scripts/h7c_selfplay.py` reserves it for measurements.

## Done criteria

- [ ] Both tools follow AGENTS.md section 1 (progress to stdout with `flush=True`, results collected as they
      complete).
- [ ] The profiler output groups cumulative time by module families (`h6_value_leaf` / `h4_policy` / solver modules /
      rest) and per route, as JSON.
- [ ] The sweep refuses to report a throughput when the games differ between worker counts.
- [ ] Unit tests pass on CPU; `ruff check --select E,F --line-length 120` clean.
- [ ] A desktop run command for each tool in this file, to run after the arena.

## Context

- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6 (tree moves are 95.4% of self-play time).
- `scripts/h7c_selfplay.py`, `scripts/h7c_throughput.py`, `scripts/h7c_budget.py` (`make_budget_agent`).
- `docs/h7-c1.md` "재현성 · 처리량 결과 검토" (2026-10-23).

## Log

## Review
