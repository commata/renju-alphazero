# T-011: LEARN-SCALE-1, the per-generation S400 self-play game-count curve (value training)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user (contract) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-011-learn-scale` |
| Status | open (2026-12-13): contract draft v1 written, waiting for the user's decisions (draft section 9) |
| Created | 2026-12-13 by claude (user request after the fast6 certification: resume learning with actor (가) TB-V3 + fast6) |

## Goal

An approved LEARN-SCALE-1 contract and its tools: one TB-V3 + fast6 S400 self-play run of 10,000 games (plus a
common 500-game validation set) from H3 + C5, value-only training on the 1,000 / 3,000 / 5,000 / 10,000-game
prefixes, offline curves, and two S400 arenas (10,000 vs champion, 10,000 vs 1,000), as in
`docs/h7r/v9/LEARN-SCALE-1-draft.md`.

## Write scope

Now (draft stage):

- `docs/h7r/v9/LEARN-SCALE-1-draft.md`
- `docs/agents/tasks/T-011-learn-scale.md`

After the user's approval (implementation stage):

- `scripts/learn_scale.py`, `scripts/learn_scale_run.sh` (new)
- `src/analysis/tb_v3_fast6_net.py` (new, candidate-model fast6 S400 factory)
- `src/hybrid/learn_scale_seeds.py` (new)
- `tests/test_learn_scale.py` (new)
- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` (update after fast6)
- `AGENTS.md` section 1 (branch rule and the fast6 candidate-model scope; only the wording the user approves)
- the contract JSON written by `learn_scale.py write-contract`, after the Codex review

## Forbidden

- Everything PINNED, unless listed here with the user's recorded approval.
- The fast6 runtime sources and `tb_v3_fast6.py` (certified runtime hash `b1baf662e015…`), `tb_v3_net.py`,
  `canonical.py`, every frozen engine / runtime file.
- The h7c tools pinned by finished contracts (`h7c_selfplay.py`, `h7c_labels.py`, `h7c_train_value.py`,
  `src/hybrid/h7c_train.py`, `h7c_arena.py`, `h7c_budget.py`, `build_h6_value_cache.py`): import, never edit.
- Stage records under `docs/h7r/v9/LEARN-SCALE-1/` and `stage-logs/` (the user's runner writes them).

## Done criteria

- [ ] The user approves the draft decisions (section 9); the approval is recorded in the draft and here.
- [ ] Tools and tests implemented; pytest and ruff output in the Log.
- [ ] Codex code review PASS.
- [ ] Contract JSON written and committed; the user runs the runner.
- [ ] Result section and verdicts written from the committed records.

## Context

- `docs/h7r/v9/LEARN-SCALE-1-draft.md` (this contract)
- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` sections 5–7
- `docs/h7r/research/SELFPLAY-SCALE-1.md` section 6.1 (T-002)
- `docs/h7r/r3/R3-S400-ACTOR-1/actor-contract.json` and its records (recipe, start models, arena rules)
- `docs/h7r/v9/V9-FAST6-1-draft.md` section 6.1, `scripts/fast6_g2.py` (fast6 S400 factory pattern)

## Log

- 2026-12-13 claude: draft v1. Checked the reviewer's claim that the fast6 certified value model (H6 v3,
  `a0fcccc4…`) differs from the ACTOR-1 start champion C5 (`4e28a62a…`): true. The draft adds a
  candidate-model fast6 factory and fast5-vs-fast6 identity checks (C5 at prepare, each candidate before the
  arenas). No new deep research: `SELFPLAY-SCALE-1` (T-002) was written for this experiment; its points
  (record train wmse and the gap, epoch-fixed volume, the early-stop trap) are in the draft, and with no early
  stop the spacing caveat does not apply. Label time from the ACTOR-1 c1 log: 1,000 games, proofs 0.6 min.

## Review

