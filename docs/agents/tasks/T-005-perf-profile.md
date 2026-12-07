# T-005: Unbiased S400 tree-move cost split (perf_counter boundary timing)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | antigravity (code; the user's decision 2026-12-07, Codex not used for this task) / user |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-005-perf-profile` |
| Status | review (implementation done; Antigravity review pending; desktop run after V9-D-CONFIRM-1) |
| Created | 2026-12-07 by claude (user request: work to do while the V9-D-CONFIRM-1 runner is busy) |

## Goal

T-001's cProfile run (342 moves, `f043ecc`) split a tree move into value 6.4%, policy 14.5%, solver / safety 13.9%
and rest 65.2%, but cProfile hooks every Python call, so "rest" is an upper bound and the network a lower bound
(profiled tree moves took 9.9 s against about 4.5 s unprofiled). This task adds a measurement tool that times the
same boundaries without per-call hooks, so the choice between batched inference and a native tree
(`docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6) rests on an unbiased split.

## Write scope

- `scripts/selfplay_perf_profile.py` (new)
- `tests/test_selfplay_perf_profile.py` (new)
- this task file

## Forbidden

- Every PINNED file, all engine / runtime files, `scripts/selfplay_cprofile.py` and
  `scripts/selfplay_throughput_s400.py` (imported, not edited).
- Any desktop run while V9-D-CONFIRM-1 (or another runner) is active (AGENTS.md 2.2); measurement seed 8800 only.

## Done criteria

- [x] Same boundaries, groups and caller restrictions as `selfplay_cprofile.py` (imported, not copied).
- [x] Only the boundary functions are hooked (`sys.monitoring` local PY_START / PY_RETURN; PY_UNWIND global,
      filtered); only the outermost boundary is timed, so the groups partition the move.
- [x] Each game is played twice by one worker, timed and baseline (no events), order alternating by game index; the
      two records must be identical (`h7c_throughput.compare_runs`); the report gives the per-route overhead.
- [x] Progress to stdout through `run_chunks` (AGENTS.md section 1); JSON report like the cProfile tool.
- [x] CPU unit tests with fake boundaries; ruff clean.
- [ ] Review PASS (Antigravity).
- [ ] Desktop run after V9-D-CONFIRM-1, result recorded here and in the plan's section 6.

## Context

- T-001 (`docs/agents/tasks/T-001-selfplay-profiling.md`, Review 2026-12-07: desktop profile and its reading).
- `scripts/selfplay_cprofile.py` (`BOUNDARIES`, `GROUPS`), `scripts/selfplay_throughput_s400.py`.

## Log

- 2026-12-07 claude: implemented `scripts/selfplay_perf_profile.py` and its tests.
  - Design: `boundary_codes()` finds, after the agent factory has loaded the engine and runtime, every live function
    whose file and name the cProfile tool keys as a boundary (`gc`), keyed by code identity (code objects compare
    by value; a value-keyed dict silently dropped the events of an equal second code object, caught by a test).
    `BoundaryTimer` keeps a stack, times only the outermost selected boundary, counts nested ones apart, applies
    the cProfile tool's direct-caller restriction (`analysis/mcts_v8.py` caller name) from the frame, and never
    raises inside a callback (errors are raised after the move). Generators / coroutines as boundaries are refused.
  - Needs Python 3.12+ (`sys.monitoring`); the desktop venv is 3.12 or later.
  - In this container (no torch) every solver / safety boundary resolves against the real modules, none is a
    generator; the two network adapters resolve only where torch is installed (checked by `_init_worker`, which
    refuses to run without them).
  - Verification (cloud container, Python 3.13):

```text
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_perf_profile.py   # five repeats
11 passed
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
14 passed in 1.77s
$ ruff check --select E,F --line-length 120 scripts/selfplay_perf_profile.py tests/test_selfplay_perf_profile.py
All checks passed!
```

  - For the reviewer, least sure of: (1) whether `sys.monitoring` events on `RootPolicy.__call__` /
    `ValueLeaf.__call__` fire on the desktop exactly as on plain functions (they are ordinary methods; the
    `_init_worker` check and the tree-route check fail closed if not); (2) whether any frozen-source check reads
    instrumented bytecode (CPython returns de-instrumented `co_code`; a failing check stops the run, it cannot pass
    silently); (3) cache warmth of the second play biasing the overhead (the order alternates by game index).
  - Desktop command, only after V9-D-CONFIRM-1 has finished, this branch is merged into `feat/v9` and the
    active-run check is idle. Same models as T-001. Each game is played twice, so expect roughly T-001's 25.6 min
    for 10 games or less (no cProfile):

```bash
cd ~/renju-h6 && git pull && source .venv/bin/activate
pgrep -af 'v9_d_arena|v9_d_confirm|_run\.sh|v9_observe|v9_d0|h7r_|h7c_|run_mcts_v8_benchmark|selfplay_' || echo idle
(cd src && python -m rt30.vcfcore.build --if-stale) && python scripts/check_track_b_frozen.py
mkdir -p runs/agents/claude/t005
python -u scripts/selfplay_perf_profile.py --games 10 --device cuda \
  --policy-checkpoint runs/h3_policy_64x4/best.pt --value-checkpoint runs/h7c/c5/value/best.pt \
  --output runs/agents/claude/t005/perf.json
```

- 2026-12-07 claude: the user chose Antigravity as this task's reviewer instead of Codex. T-005 is a measurement
  tool, not a pinned or contract source, so the Codex-review rule for experiment sources does not apply. The review
  is read-only plus the CPU unit tests of this task (no GPU, no engine runs, AGENTS.md 2.2).

## Review
