# T-008: Stage-0 tree probe (what lazy expansion, a policy cache and candidate speed-ups would remove)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-008-tree-probe` |
| Status | review |
| Created | 2026-12-08 by claude (user request: "둘 다 진행해줘", after the T-007 report) |

## Goal

Measure, on the T-005 measurement games and without changing a move, the four numbers that decide the first exact
runtime step after fast5 (`docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5 item 4; T-007 report
`docs/h7r/v9/research/V9-SPEED-RESEARCH.md`, recommendation "stage 0"):

1. (a) the share of tree-move time in candidate generation (`_search_candidates_v321` called by the PUCT tree);
2. (b) lazy leaf expansion (D8): expansions whose node ends its search with one visit, and the candidate and
   policy time they cost;
3. (c) a policy cache (D6) keyed by (board, side to move, last move): its hit rate per search, move, agent and
   game, before and after lazy expansion, and whether a hit ever returns a different result (conflict);
4. (d) duplicate `Game.legal_moves()` calls and the `legal_moves_to_mask` calls.

## Write scope

- `scripts/selfplay_tree_probe.py` (new)
- `tests/test_selfplay_tree_probe.py` (new)
- this task file; after the desktop run, the result in `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5

## Forbidden

- Every PINNED file, all engine and runtime files (the probe only reads arguments, return values and visit counts).
- `scripts/selfplay_perf_profile.py`, `scripts/selfplay_cprofile.py`, `scripts/selfplay_throughput_s400.py`
  (imported, not edited: T-005's record must stay reproducible).
- Any desktop run while a runner is active (AGENTS.md 2.2); measurement seed 8800 only (as T-005).

## Done criteria

- [x] Three passes (baseline, timed, probe), each a fresh single-worker process playing the games in the same
      order; the three game records must be identical (`selfplay_perf_profile.record_digest`).
- [x] Timed pass: T-005's boundaries plus a `candidates` group (only calls whose direct caller is
      `puct_value_v1.search_tree_puct_value`), outermost boundary only, so the groups still partition the move.
- [x] Probe pass: `sys.monitoring` events on six functions only (`search_tree_puct_value`, `puct_v8._expand`,
      `_search_candidates_v321`, `H4 RootPolicy.__call__`, `Game.legal_moves`, `legal_moves_to_mask`); a node is
      lazily removable when it is an inner node expanded once whose final visit count is 1.
- [x] Soft cross-checks in the report: tree policy calls of the move's last search equal the engine's
      `v8_puct_nn_calls`, one root expansion per search, no tree move without a search.
- [x] Progress to stdout through `run_chunks` (AGENTS.md section 1).
- [x] CPU tests on the real PUCT value tree with fake adapters; ruff clean.
- [ ] Codex review PASS.
- [ ] Desktop run; result recorded here and in the plan's section 6.5.

## Context

- T-005 (`docs/agents/tasks/T-005-perf-profile.md`): the timer, the two-pass design and the tree split
  (value 11.4%, policy 28.4%, solver 13.2%, rest 47%).
- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` D6, D8 and section 6.5; T-007 report sections on lazy expansion and the
  candidate generator.

## Log

- 2026-12-08 claude: implemented `scripts/selfplay_tree_probe.py` and its tests.
  - Design: the timer is T-005's `BoundaryTimer` with a `candidates` group and caller restrictions that carry their
    own file (the new boundary's caller is in `puct_value_v1.py`, the old ones in `mcts_v8.py`). The probe is a
    separate pass so its per-call work (a 230-byte position key and a result hash per call) never biases the timed
    split; its own times (inclusive, probe clock) are used only as ratios.
  - Lazy expansion (D8) is judged per search when `search_tree_puct_value` returns: the expansions recorded at
    `_expand` keep their node until then, and a non-root node expanded once with `visits == 1` had its children
    and priors never read. The candidate call that built its child list (the argument of that `_expand`) and the
    policy calls inside it are the removable work.
  - Cache simulation: unbounded, reset at each scope id (search / move / agent / game); calls outside a search have
    no search scope. A hit whose result hash differs from the first call's is a conflict (an inexact cache). The
    same simulation gives the duplicate `legal_moves` calls (key: board, side to move, done, initial position) and
    a candidate-list cache over the tree's candidate calls.
  - `estimates`: upper-bound shares of tree-move time, combining the timed group shares with the probe's removable
    and hit time ratios (lazy expansion; policy cache per scope; both together).
  - Hooked calls between moves (the game loop's `legal_moves`) are counted in `outside_moves`, not recorded.

### Verification

```
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_tree_probe.py tests/test_selfplay_perf_profile.py tests/test_selfplay_perf_profile_review.py
30 passed
$ ruff check --select E,F --line-length 120 scripts/selfplay_tree_probe.py tests/test_selfplay_tree_probe.py
All checks passed!
```

### Desktop run (after the Codex PASS, with no active run)

About 40 minutes (T-005's two passes took about 25; this adds a probe pass). After the merge into `feat/v9`, in the
main checkout (`git pull`, clean tree, native core built: `(cd src && python -m rt30.vcfcore.build --if-stale)`):

```bash
mkdir -p runs/agents/claude/t008
python -u scripts/selfplay_tree_probe.py --games 10 --device cuda \
  --policy-checkpoint runs/h3_policy_64x4/best.pt --value-checkpoint runs/h7c/c5/value/best.pt \
  --output runs/agents/claude/t008/probe.json
```

## Review
