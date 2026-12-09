# T-009: fast6, an exact TB-V3 runtime: lazy leaf expansion (D8) + candidate generation in C

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user (contract) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-009-fast6-lazy` |
| Status | draft v2: contract draft revised to L + C (user decision "(가)"), waiting for the user's approval (no code yet) |
| Created | 2026-12-09 by claude (user request: "merge하고 D8 계약 초안 진행해줘", after the T-008 result) |

## Goal

A new exact runtime of TB-V3, fast6 = fast5 + lazy leaf expansion in the PUCT value tree (L) + a C port of
`search.mcts_v321._search_candidates_v321` (C), certified on CUDA by the gates G0 / G1 / G2 of
`docs/h7r/v9/V9-FAST6-1-draft.md`, with the engine hash and every frozen file unchanged.

## Write scope

Now (draft stage):
- `docs/h7r/v9/V9-FAST6-1-draft.md`, this task file

After the user's approval of the draft (section 7), and only then:
- new: `src/analysis/puct_value_lazy.py`, `src/rt30/treecore/{tree_core.c,build.py,__init__.py}`,
  `src/rt30/fast6.py`, `src/analysis/tb_v3_fast6.py`, `scripts/fast6_g0.py`, `scripts/fast6_g1.py`,
  `scripts/fast6_g2.py`, `tests/test_fast6.py`
- changed (listed in the draft, section 2): `src/analysis/canonical.py` (`RUNTIMES` only),
  `scripts/check_track_b_frozen.py`, `scripts/h7_timing.py` (`restore_fast_mode`), `.gitignore` (tree core build
  outputs), `AGENTS.md` section 1

## Forbidden

- Every PINNED file not listed above; every frozen engine and runtime file (`puct_value_v1.py`, `puct_v8.py`,
  `mcts_v8.py`, `search/mcts*.py`, `rt30/native/*` (`forbidden.c` is included, never edited), `tb_v3.py`, the
  fast4 / fast5 sources, `scripts/tb_v3_promotion.py`).
- `canonical.CANONICAL_RUNTIME`, the web line, V9-D1 files.
- Writing gate records (`docs/h7r/v9/V9-FAST6-1/*.json`): the user runs the gates on the desktop.

## Done criteria

- [ ] User approval of the draft (section 7 items 2-7; item 1 decided), recorded in the draft's status line and here.
- [ ] Implementation (L, then C, then the gate tools); G0-a tests and ruff clean.
- [ ] Codex review PASS; merged into `feat/v9` with the user's OK and no active run.
- [ ] Desktop G0-c, G0-b, G1, G2 run by the user; result section written; `CERTIFICATION['cuda']` set only on PASS.

## Context

- T-008 result: `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5 item 4, `docs/agents/tasks/T-008-tree-probe.md`.
- fast5 approval and gates: `docs/h6-value.md` ("실행 최적화 승인", "X2-F 구현: fast5 실행판").

## Log

- 2026-12-09 claude: wrote the contract draft `docs/h7r/v9/V9-FAST6-1-draft.md`.
  - Checked before writing: downstream code reads only (move, visits, mean_value) of the root children
    (`mcts_v8._root_order`, `_verify_root_choice`, `_vct2_veto`, `v9_d1.root_order`, `h7c_targets.raw_visits`);
    `mcts_v8` looks `search_tree_puct_value` up as a module global, so a rebinding like fast5's works; the self-play
    record has no `nn_calls`, the arena move record has `tree.nn_calls` and `tree.prior_fallbacks` (the only fields
    besides times allowed to differ); `RootPolicy.calls` / `seconds` are not read by any decision.

- 2026-12-09 claude: revised the draft to v2 after the user chose option (가): fast6 = L (lazy expansion) + C (the
  candidate generator in C), following T-007's recommendation without D6 (left for fast7).
  - Checked for C: the candidate code is integer-only; both sort keys end in (row, col), so the result does not
    depend on sort stability or on the iteration order of the Python set in `_neighborhood_pool`; black legality
    reuses the frozen `rt30/native/forbidden.c` (as `vcf_core.c` does); the fallback through `game.legal_moves()`
    (33 tree calls in T-008), finished / initial positions and unusual arguments go to the frozen Python function.
  - fast2+ already rebinds `_fast_winning_extensions_in_direction` in `search.mcts_v321` (`rt30.fast_extensions`),
    so G0-c compares the C port with both the frozen original and the fast5-bound Python.
  - Gates: G0-a (unit, both parts), G0-b (shadow with real models), G0-c (200k random + corpus + shadow positions),
    G1 (3,201-move replay), G2 (60 S400 games, fast5 / fast6 / L only / C only, threshold fast6 / fast5 <= 0.60).

## Review
