# T-017: V9-FAST7-1 (fast7 / fast7g, native solver and legal moves)

- Owner: claude
- Base branch: feat/v9 (work branch `agent/claude/T-017-fast7-draft`)
- Reviewer: codex
- Contract / plan: `docs/h7r/v9/V9-FAST7-1-draft.md` (v1, not approved). Evidence: `V9-FAST7-PLAN.md` section 12
  (T-012, probe v1 / v2).
- Status: draft v1 written, awaiting Codex document review and the user's decisions (draft section 10). No code yet.

## Write scope

- This step: `docs/h7r/v9/V9-FAST7-1-draft.md`, this task file.
- After approval (draft section 3.1): `src/rt30/solvercore/`, `src/rt30/fast7.py`, `src/analysis/tb_v3_fast7.py`,
  `src/analysis/tb_v3_fast7g.py`, `src/analysis/tb_v3_fast7_evidence.py`, `scripts/fast7_gate.py`,
  `tests/test_fast7.py`, `tests/test_fast7_gate.py`.
- Only with the user's separate OK: the `scripts/check_track_b_frozen.py` entry and the AGENTS.md section 1 paragraph.

## Forbidden

All frozen and PINNED files of AGENTS.md section 1 (in particular `analysis/threats.py`, `search/mcts_v321.py`,
`search/tactics.py`, `renju/rules.py`, `src/rt30/fast*.py` other than the new `fast7.py`, `rt30/treecore/`,
`rt30/value_graph.py`, the fast6 / fast6g runtime modules, gate tools and records, `canonical.py`, every contract
JSON).

## Done criteria (this step)

- Draft covers scope with measured shares, exactness argument, files, entries, gates (G0-a / G0-b / G1 / G2 per
  runtime), verdicts and decisions; Codex document review PASS; the user's decisions recorded.

## Log

- 2026-12-16 claude: draft v1. Recommends stage 1 only (S1: `ordered_moves`, v321 pattern features,
  `winning_points`, `_board_key`; P4: `legal_black_points` incl. `_classify_black_stone`, mask indices) = 38.17% of
  probe v2 time, 1.323x under the section 5 rules; stage 2 (ThreatSolver recursion) deferred. fast7g = fast7 +
  unmodified `GraphValueLeaf`; G2 speed metric fast6g / fast7g with 1.15 / 1.05 (proposed). Review range
  `8e40583..HEAD`.

## Review
