# T-009: fast6, an exact TB-V3 runtime: lazy leaf expansion (D8) + candidate generation in C

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user (contract) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-009-fast6-lazy` |
| Status | approved (2026-12-11, draft v5 `5a182b5`); implementation in progress |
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
  `src/rt30/fast6.py`, `src/analysis/tb_v3_fast6.py`, `src/analysis/tb_v3_fast6_evidence.py`,
  `scripts/fast6_g0.py`, `scripts/fast6_g1.py`,
  `scripts/fast6_g2.py`, `tests/test_fast6.py`
- changed (listed in the draft, section 2.2): `scripts/check_track_b_frozen.py`, `scripts/h7_timing.py` (`restore_fast_mode`), `.gitignore` (tree core build
  outputs), `AGENTS.md` section 1

## Forbidden

- Every PINNED file not listed above; every frozen engine and runtime file (`puct_value_v1.py`, `puct_v8.py`,
  `mcts_v8.py`, `search/mcts*.py`, `rt30/native/*` (`forbidden.c` is included, never edited), `tb_v3.py`, the
  fast4 / fast5 sources, `scripts/tb_v3_promotion.py`).
- `src/analysis/canonical.py` (no fast6 registration in this step, draft section 2.2), the web line, V9-D1 files.
- `scripts/h7c_*`, `scripts/selfplay_throughput_s400.py` (imported by the G2 tool, not edited).
- Editing `tb_v3_fast6.py` or any `FAST6_SOURCES` file once a gate record exists (it changes the runtime hash).
- Writing gate records (`docs/h7r/v9/V9-FAST6-1/*.json`): the user runs the gates on the desktop.

## Done criteria

- [x] User approval of the draft v5 (section 7 items 2-7; item 1 decided), recorded in the draft's status line and here.
- [ ] Implementation (L, then C, then the gate tools); G0-a tests and ruff clean.
- [ ] Codex review PASS; merged into `feat/v9` with the user's OK and no active run.
- [ ] Desktop G0-b, G0-c, G1, G2 run by the user in that order; records committed; `check_fast6_evidence()` passes;
      result section written.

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

- 2026-12-11 claude: applied the review of v2 (`4cfdb4a` against `feat/v9` `932d727`, passed on by the user) as
  draft v3. Each finding was checked against the code first; all six hold (draft section 11):
  - 1 blocker: `tb_v3_fast5.runtime_hash` hashes its own file, so a `CERTIFICATION` edit after the gates changes the
    measured hash. v3 drops the constant; `tb_v3_fast6_evidence.check_fast6_evidence()` (outside the hash, locked by
    AGENTS.md) requires the four records on the same runtime hash.
  - 2 blocker: `canonical.factory()` / `provenance()` branch on `fast5` only, so `RUNTIMES` alone would hand out the
    fast4 agent; `fast5.installed()` checks only the VCF bindings, so a fast6 process passes the fast5 checks. v3
    leaves `canonical.py` alone, uses the fast6 entry points directly, isolates runtimes per process and adds
    `fast6.frozen_bindings()` checks.
  - 3 major: gate order fixed to G0-a, G0-b, G0-c, G1, G2.
  - 4 major: reproduced that `tb_v3_promotion.compare` reports `record: ['tree']` when only `nn_calls` drops
    (470 -> 150). v3 gives `fast6_g1.py` its own replay loop and comparator.
  - 5 major: G2 injects the S400 factory (400 / 800 checked), verifies then excludes the identity fields, builds the
    index 10-69 tasks itself and fixes the metric to the sum of `plies[].seconds` over `route == 'tree'` plies.
  - 6 major: `_expand` marks an empty-candidate node expanded without a policy call; the checksum now counts the
    policy calls of the omitted expansions, and `expanded` may differ only on non-root nodes with one visit.

- 2026-12-11 claude: applied the second review (of v3 `7256782`) as draft v4; each point checked against the draft
  and the code first, all hold (draft section 11):
  - `frozen_bindings()` now checks a fixed list `fast6.PATCH_SITES` (the `mcts_v8` call site and six candidate
    aliases) instead of every loaded module, which would have flagged the defining modules; tests for a clean fast5
    process, each part left installed, a single site left patched, and after uninstall.
  - The lazy loop body `_search_lazy` takes the candidate function as an argument; G0-b passes a counted C function
    and checks its calls equal the lazy expansions, so the shadow search really runs L + C.
  - G0-a tree comparison stops at an allowed omission (frozen children all at 0 visits) and compares child order only
    where both expanded; stats compare the decision fields only (no `value_seconds`, no lazy-only fields).
  - G2 games fixed by seed 8800, cycle 1 (as `selfplay_throughput_s400.CYCLE`), index 10-69.

- 2026-12-11 claude: applied the third review (of v4 `4d6505e`) as draft v5. Reproduced on the frozen loop: one root
  move that wins at once, 50 simulations, 50 terminal leaves, 0 non-root candidate calls. G0-b now requires per
  search only that the candidate calls equal the non-root expansions, and over the whole run at least one call where
  C returned a list itself (not the fallback). The status line had still said v3; fixed.

- 2026-12-11 claude: Codex document review of v5 (`5a182b5`): PASS (relayed by the user). The user then approved
  section 7 items 2-7 as written, item 3 as (가) ("②–⑦ 그대로 승인", asked directly). Recorded in the draft's status
  line and section 7. The approval covers the v5 text; a change to it during implementation needs a new approval.

## Review
