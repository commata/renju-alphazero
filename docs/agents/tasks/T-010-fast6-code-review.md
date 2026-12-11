# T-010: Codex code review of the fast6 implementation (V9-FAST6-1)

| Field | Value |
|---|---|
| Owner | codex |
| Reviewer | claude (merge) / user |
| Base branch | `agent/claude/T-009-fast6-lazy` (review only; no code change on it) |
| Work branch | `agent/codex/T-010-fast6-code-review` (this file's Review section only) |
| Status | open |
| Created | 2026-12-11 by claude (T-009 done criterion "Codex review PASS") |

## Goal

A review verdict (PASS / PASS with minors / BLOCK) on the fast6 code against the approved contract draft v5, before
the user runs any gate on the desktop.

## What to review

- Commit range: `da93be8..839b042` on `agent/claude/T-009-fast6-lazy` (`06eda1c` L, `76d3729` C + installer +
  identity, `37e7e71` gate tools + evidence, `839b042` AGENTS.md + T-009 log). Base: `feat/v9` at `932d727`.
- Contract: `docs/h7r/v9/V9-FAST6-1-draft.md` v5 at `5a182b5` (approved; status line updated in `da93be8`).
  The code must implement it as written; a deviation needs a new approval, so report each one.
- Runtime hash on this checkout (cuda): `638be475...` (`tb_v3_fast6.runtime_hash('cuda')`).

## Order the user will run (desktop, main checkout, after this review and the merge)

1. `(cd src && python -m rt30.treecore.build --if-stale)`; `scripts/check_track_b_frozen.py` (fast6 runtime PASS,
   evidence PENDING).
2. G0-b: `scripts/fast6_g0.py shadow` (CUDA, canonical models, every timing position, budgets arena and S400; frozen
   loop answers, lazy loop with the counted C generator alongside; writes the tree positions file).
3. G0-c: `scripts/fast6_g0.py candidates` (CPU, 200,000 random positions seed 8707, the two corpus files, G0-b's
   tree positions; three-way list comparison).
4. G1: `scripts/fast6_g1.py` (E4-v2 arena replay, E arm, both seeds, on fast6; own comparator).
5. G2: `scripts/fast6_g2.py` (seed 8800, cycle 1, index 10-69, passes fast5 / fast6 / lazy / candidates, 6
   workers, S400 400 / 800; metric sum of `plies[].seconds` over `route == 'tree'`; pass if fast6 / fast5 <= 0.60).
6. Records committed under `docs/h7r/v9/V9-FAST6-1/`; `check_fast6_evidence()` must pass.

## Where I am least sure (please look first)

1. `src/rt30/treecore/tree_core.c` against `search/mcts_v321.py:_search_candidates_v321` and the fast5-bound pattern
   function (`rt30.fast_extensions`): scores, both sort keys, the legality test (`legal_for`), the fallback
   conditions (None -> frozen Python). Integer-only; ties broken by (row, col).
2. `src/analysis/puct_value_lazy.py` against `puct_value_v1.search_tree_puct_value` and `puct_v8._expand`: the
   childless re-expansion, the stats, and that value calls happen in the same order.
3. `src/rt30/fast6.py` `PATCH_SITES` / `install` / `uninstall` / `frozen_bindings`: a site missed, or a fast5
   process that could carry a fast6 binding.
4. The G0-b counter rule in `scripts/fast6_g0.py shadow_search` (calls == deferred + childless re-expansions;
   at least one native list over the run) and the G0-a comparison rules (`compare_trees`, `compare_stats`).
5. `scripts/fast6_g2.py`: S400 budget check in every pass, a fresh process per pass, identity fields checked per
   pass then left out of the content comparison, and the metric.
6. `src/analysis/tb_v3_fast6_evidence.py`: does every record field it reads exist in what the tools write
   (`runtime_identity()` is splatted into every record), and can a record from another runtime hash or a dirty tree
   pass.

## Write scope

- This file's Review section. Findings with a failing test may go on the work branch as a new test file
  `tests/test_fast6_review.py` (not merged unless claude adopts it).

## Forbidden

- Any change to the T-009 files (every `FAST6_SOURCES` file and `tb_v3_fast6.py` are in the runtime hash).
- Running any gate stage or writing a record under `docs/h7r/v9/V9-FAST6-1/`.
- GPU use on the desktop while a run is active (AGENTS.md 2.2).

## Done criteria

- [ ] Review section filled with a verdict and findings (severity, `file:line`, failure scenario, suggested fix or
      failing test), and the commands run with their results.

## Context

- `docs/agents/tasks/T-009-fast6-lazy.md` (Log: what was verified in the cloud container, and what was not).
- Tests: `PYTHONPATH=src:. python -m pytest -q tests/test_fast6.py` (41 tests; needs the tree core built).

## Log

- 2026-12-11 claude: opened.

## Review
