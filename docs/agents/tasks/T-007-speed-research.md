# T-007: Deep research on self-play / engine speed-ups, including a Rust port

| Field | Value |
|---|---|
| Owner | antigravity |
| Reviewer | claude (document) / user |
| Base branch | `feat/v9` (this task file is on `agent/claude/T-007-task`) |
| Work branch | `agent/antigravity/T-007-speed-research` |
| Status | open |
| Created | 2026-12-08 by claude (user request after the V9-D1 freeze) |

## Goal

A Korean research report that ranks every credible way to make S400 self-play and engine moves faster on this
project's hardware, each with its expected gain (tied to the measured cost split), its exactness class and its
cost, and that answers whether porting part of the engine to Rust (PyO3 / maturin) is worth it compared with the
existing C path (fast5) and with Cython / mypyc / Numba / C++.

## Write scope

- `docs/h7r/v9/research/V9-SPEED-RESEARCH.md` (new, the report, Korean)
- `runs/agents/antigravity/**` (git-ignored scratch: micro-benchmarks, notes)
- this task file: Log only

## Forbidden

- Every file under `src/`, `scripts/`, `tests/`; every PINNED file; `AGENTS.md`; contracts and stage records.
- Running anything on the GPU, any contract stage, or any CPU job longer than a few minutes while a run is active
  (AGENTS.md 2.2). Micro-benchmarks only, in your own worktree, with no active run.
- Writing into `~/renju-h6` (read only).

## Done criteria

- [ ] The report answers every question of the prompt, cites its sources (papers, engine repositories, docs) with
      links, and separates measured facts from estimates.
- [ ] Every proposal has: target cost share, expected speed-up with an Amdahl bound from the T-005 split,
      exactness class (A / B / C below), effort, risk, and what in this repository it touches.
- [ ] A Rust section with a clear recommendation (do / do not / later) and the conditions under which it changes.
- [ ] Any micro-benchmark is reproducible (command, machine, numbers) and lives under `runs/agents/antigravity/`.
- [ ] Log updated; pushed to `agent/antigravity/T-007-speed-research` only.

## Exactness classes (use them for every proposal)

- **A, exact:** the same moves and records bit for bit (same root visits). Goes in as a runtime step with a
  same-move gate, like fast5 (G0 differential, G1 replay, G2 speed). No contract on strength.
- **B, equivalent but not bit-exact:** e.g. a different float summation order, GPU batch size, quantization,
  threads that change visit order. Moves can differ, so it needs an arena contract to show no strength loss, and a
  new runtime identity.
- **C, changes the engine:** a different search (tree reuse across moves, virtual loss, transposition merging,
  other budgets). A new engine version and its own contract.

## Context

- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` §6 (cost split §6.1.1–§6.1.2, options D1–D8, measurements §6.5).
- `docs/agents/tasks/T-005-perf-profile.md`, `scripts/selfplay_perf_profile.py` (how the split was measured).
- Code: `src/analysis/puct_value_v1.py`, `src/analysis/puct_v8.py` (PUCT loop, frozen), `src/analysis/mcts_v8.py`,
  `src/hybrid/h4_policy.py` (CPU policy), `src/hybrid/h6_value_leaf.py` (CUDA value, cache, D4 averaging),
  `src/search/mcts_v321.py` (candidate generation), `src/renju/` (rules), `src/rt30/fast5.py` and
  `src/rt30/vcfcore/vcf_core.c` (the existing native VCF core and how it is bound and verified),
  `src/analysis/tb_v3_fast5.py` (runtime identity), `docs/h7/tb_v3_fast5_*.json` (its gate records).
- `docs/h7r/v9/V9-D1-FREEZE-draft.md` (V9-D1 frozen; speed-ups must keep its engine hash).

## Log

- 2026-12-08 claude: task created at the user's request.
- 2026-12-08 antigravity: completed research report `docs/h7r/v9/research/V9-SPEED-RESEARCH.md` on branch
  `agent/antigravity/T-007-speed-research` (status: ready for review).
  - Read all required repository docs (`V9-POST-LEARN-PLAN.md` §6, `T-005-perf-profile.md`, `V9-D1-FREEZE-draft.md`,
    `V9-D-CONFIRM-1-result.md`, `SELFPLAY-SCALE-1.md` §4, `tb_v3_fast5_*.json`) and engine/runtime sources.
  - Ran a short CPU-only micro-benchmark (`runs/agents/antigravity/t007_microbench.py`, git-ignored, zero GPU,
    desktop idle, `fast5` active, PyTorch 2.14.0+cu130 1-thread) on i5-12600K WSL2: discovered that
    `_search_candidates_v321` takes 7.37–8.01 ms/call (>2× `RootPolicy` 3.42 ms/call) while `Game.play()+undo()`
    is only 3.4–5.2 us/call, and verified `policy_head(trunk(x))` is bit-identical (`0.000e+00`, Class A) whereas
    `channels_last`, `TorchScript optimize_for_inference`, `B=8`, and `threads=2` all introduce `~1e-5` diffs
    (Class B).
  - Recommended staged Class A `fast6` roadmap first (D8 lazy expansion + `_search_candidates_v321`/`legal_mask`
    pure-integer C port reusing `forbidden.c` + D6 policy cache & `policy_head`-only + leaf mask sharing, estimated
    `tree` 2.5×–3.0× without any arena contract), followed by 12600K `taskset`/worker resweep, then conditional
    Class B D4 GPU server only if post-`fast6` re-profiling shows `policy+value` >50%.
  - Rust (`PyO3`+`maturin`) verdict: do not adopt now (use existing zero-dep C `fast5` pipeline); revisit only if
    a future v10+ Class C rewrite moves to a multi-thousand-line native multithreaded MCTS engine.
  - Open / unverified items recorded in §7 of the report (exact 10-game `visits==1` leaf ratio, post-D8 D6 cache
    hit rate, WSL2 `taskset` throughput delta, ORT/OpenVINO/TRT/INT8 and GPU-batch measurements, SER5 speedup).
  - Verification: `python scripts/agents_pinned.py --changed origin/feat/v9`, `git status --short`, LF check.

## Review
