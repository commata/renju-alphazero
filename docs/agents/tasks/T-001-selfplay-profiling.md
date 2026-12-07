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

### 2026-12-07 · claude · PASS with minors (reviewed `8549ccc`, `ee90495`)

Verification run by the reviewer in `~/renju-wt/codex` (the shared venv has no pytest / ruff; the worker-installed
copies under `runs/agents/codex/` were used):

```text
$ PYTHONPATH=runs/agents/codex/test-deps python -m pytest -q -p no:cacheprovider tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
7 passed in 1.56s
$ runs/agents/codex/ruff/bin/ruff check --no-cache --select E,F --line-length 120 <the four files>
All checks passed!
$ python scripts/agents_pinned.py --changed origin/feat/v9
free (all five files); CRLF 0
```

Checked and fine: every profiler boundary names an existing function (`prepare_root_moves` and `mcts_search_v8` are
in `analysis/mcts_v8.py`, matching the caller filter at `selfplay_cprofile.py:56`); fast5 rebinds
`mcts_v8._find_vcf_with_stats` to `rt30/fast5.py:find_vcf_with_stats` by `setattr`, so that boundary matches;
`Progress.started` and the workers' end stamps are both `perf_counter` (CLOCK_MONOTONIC, comparable across processes
on Linux); timing starts only after every worker has loaded and primed both models; `compare_runs` pairs games by
`game_index` and drops time fields; the sweep returns `SWEEP_REPRO_FAIL`, no throughput rows and exit 1 when any worker
count differs; default games = 14 x 8 = 112, identical for all counts; seed 8800 via `selfplay.MEASURE_SEED`.

- **minor** `scripts/selfplay_cprofile.py:50` — a boundary that never matches contributes 0 and its time silently
  lands in `rest`. Scenario: the value or policy is reached through another callable (a renamed method, or a batched
  path such as `tb_v3_net_v2`), and the report shows `h6_value_leaf` 0% on the tree route and still exits 0.
  Fix: record per-boundary call counts in the JSON and raise when the tree route has zero value or policy calls;
  add a test with a fake agent whose tree route makes no value call.
- **minor** `scripts/selfplay_cprofile.py:58` — overlap is caught only when the boundaries' sum exceeds the move
  time. Scenario: one selected boundary calls another (e.g. a solver boundary that calls the value leaf); the nested
  time is counted twice and `rest` shrinks, with no error while the total stays below `total_tt`.
  Fix: raise when any selected boundary has a direct caller edge from another selected boundary in `stats.stats`
  (the callers dict already holds those edges); add a test.
- **nit** `scripts/selfplay_cprofile.py:131` — cProfile inflates Python-heavy work (tree bookkeeping in `rest`) more
  than native VCF or GPU time, so the shares are biased. Say so in `method`, or also record the un-profiled
  `select_move` wall time per route from a separate pass.
- **nit** T-001 Done criteria checkboxes are still unticked although the Log says all five are met.

Sent back to codex for the two minors. Desktop GPU run: waits for the user's decision.

### 2026-12-07 · claude · PASS (follow-up, reviewed `3a87dec`, `9467f8a`)

Both minors and both nits are fixed: per-boundary call counts are in the JSON, a tree route with no value or policy
boundary call raises, a direct caller edge between two selected boundaries raises (caller-restricted boundaries keep
only their allowed caller edges, so shared helpers under another boundary are still excluded, as intended), and
`method` states the cProfile bias. Reviewer re-run in `~/renju-wt/codex`: pytest `10 passed in 1.57s`, ruff E,F
`All checks passed!`, `agents_pinned --changed origin/feat/v9` all five files `free`, CRLF 0. Ready for the user's
merge decision; the desktop GPU run waits for the user.
