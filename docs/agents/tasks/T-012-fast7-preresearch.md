# T-012: fast7 pre-research: re-measure fast6's residual bottlenecks and decide GO / NO-GO

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user (plan and verdict) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-012-fast7-preresearch` |
| Status | open: plan draft v1 awaiting the user's review (no approvals recorded) |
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

- [ ] User reviewed the plan (section 9 decisions recorded here with the user's words; none marked otherwise).
- [ ] `scripts/fast7_probe.py` plays games on the fast6 runtime without rebinding names (observes function objects
      via `sys.monitoring`, as T-008), so `rt30.fast6.frozen_bindings()` / `tb_v3_fast6.check_bound` stay valid;
      three passes with identical game records; solver split by function; non-tree route shares.
- [ ] Unit tests (random weights, CPU) and ruff pass; Codex review PASS before the desktop run.
- [ ] Desktop measurement done by the user in an idle window; aggregates written into the plan's result section.
- [ ] Verdict stated exactly by plan section 5; next step proposed (`V9-FAST7-1-draft.md` or deferral).

## Context

- `docs/h7r/v9/V9-FAST7-PLAN.md` (this task's plan)
- `docs/h7r/v9/V9-FAST6-1-draft.md` sections 2.3 (process isolation), 6.1 (G2 result), 9 (fast7 candidates)
- `docs/agents/tasks/T-008-tree-probe.md` (probe design, Codex findings on estimates vs bounds)
- `docs/h7r/v9/research/V9-SPEED-RESEARCH.md` (T-007 candidates, exactness classes)
- `docs/h7r/v9/LEARN-SCALE-1-draft.md` sections 5 (fast6 re-certification), 7 (schedule), 9 decision 7 (workers)

## Log

- 2026-12-13 claude: task and plan draft v1 created at the user's request. No approvals recorded.

## Review
