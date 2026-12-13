# T-009: fast6, an exact TB-V3 runtime: lazy leaf expansion (D8) + candidate generation in C

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user (contract) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-009-fast6-lazy` |
| Status | done (2026-12-13): all four gates PASS, `check_fast6_evidence()` PASS; fast6 is certified for TB-V3 / CUDA (self-play and training experiments only) |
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
- [x] Implementation (L, then C, then the gate tools); G0-a tests and ruff clean.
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

- 2026-12-11 claude: implemented the approved v5 on this branch (commits `06eda1c` L, `76d3729` C + installer +
  identity, and the gate-tool commit after them).
  - L `src/analysis/puct_value_lazy.py`: `_search_lazy` takes the candidate function; stats add
    `deferred_expansions`, `childless_reexpansions` (the empty-candidate re-expansion of draft section 1.1, counted so
    the G0-b counter rule is exact) and `skipped_expansions`.
  - C `src/rt30/treecore/tree_core.c` (includes the frozen `rt30/native/forbidden.c`), builder, `src/rt30/fast6.py`
    (`PATCH_SITES`: the `mcts_v8` call site and six candidate aliases; `install` refuses a stray alias outside the
    list; `uninstall` raises unless `frozen_bindings()` holds afterwards). C returns None (the frozen Python answers)
    for a finished or initial game, unusual arguments, no stones, or fewer local legal moves than twice the limit.
  - Identity `src/analysis/tb_v3_fast6.py` (no certification constant; runtime hash on this checkout `638be475...`
    for cuda), evidence `src/analysis/tb_v3_fast6_evidence.py` (outside the hash).
  - Gate tools `scripts/fast6_g0.py` (`shadow` = G0-b, `candidates` = G0-c; G0-a is `tests/test_fast6.py`),
    `scripts/fast6_g1.py`, `scripts/fast6_g2.py`. G0-c random positions use the fixed seed 8707 (the h7_timing / fast5
    G0 seed, not a game seed; 8801-8999 are H7-c run seeds).
  - Changed: `scripts/check_track_b_frozen.py` (checks `tb-v3 fast6 runtime` and `tb-v3 fast6 evidence`, the latter
    PENDING until the records exist), `scripts/h7_timing.py` (`restore_fast_mode` also puts fast6 back),
    `.gitignore`, `AGENTS.md` section 1 (the fast6 lock paragraph).
  - Verified here (cloud container, CPU, no torch, no models):
    - `PYTHONPATH=src:. python -m pytest -q tests/test_fast6.py`: 41 passed (L 14, C 12, runtime 8, gate tools and
      evidence 11 with the stand-in models of `tests/test_h7_timing.py`, including an arena-style replay through
      `fast6_g1.replay_game` and mutation cases: a wrong lazy loop, a generator not injected, reversed C lists, and
      13 tampered evidence records).
    - `tests/test_h7_timing.py` 4 passed, `tests/test_fast5.py` 13 passed (same as the base).
    - `ruff check --select E,F --line-length 120` on every new file: clean (the two changed scripts keep their
      pre-existing findings on lines not touched).
    - `scripts/check_track_b_frozen.py --no-models`: `tb-v3 fast6 runtime` PASS (bound and put back), fast6 evidence
      PENDING, every other identity, runtime and replay check PASS. The three `code` closure checks fail here and on
      the base alike because their subprocess imports torch, which this container lacks; no frozen module imports a
      fast6 file (grep), so the closures are unchanged. `tests/test_track_b_guard.py` 2 failures, same on the base,
      same cause.
    - Smoke runs on stand-in models (CPU): G0-b 12 searches 0 mismatches (lazy 767 C calls, policy calls 2983 -> 779);
      G0-c 600 random + timing corpus + 2621 tree positions, 0 mismatches.
    - C speed in this container: 11.4 ms (Python) vs 317 us (C) per candidate call, about 36x (the draft assumed
      30-80 us per call from the research; the G2 threshold 0.60 still leaves room, to be measured on the desktop).
  - Not run here: anything with CUDA or the real models (G0-b, G1, G2 are the user's desktop runs).
  - Least sure of: (1) the C port on positions the tests and G0-c corpus do not reach (G0-c's 200k random positions
    and G0-b's tree positions are the check); (2) the G2 worker setup (fresh spawn pool per pass, warm-up, budget
    check) on the desktop, which only a real run shows.

- 2026-12-12 claude: applied the Codex code review (T-010, BLOCK at `839b042`). Merged the review branch
  (`76556e0`: the Review and `tests/test_fast6_review.py`) into this branch and reproduced 16 of its 17 cases
  failing; every finding held (draft section 11, 2026-12-12). Fixed:
  - official vs practice runs in all four gate tools (practice reasons, git state and practice in the resume
    fingerprint, nothing changed between start and end), the JSONL resume rules, the entry checks of sources and
    build, the build record (exactly one module with its digest; the loaded file is that one), the exact binding
    check (`fast6.bound_exactly`), the G1 comparator (key sets, integer counters), G2 (worker-read identity per game,
    all four passes, identity keys of other passes, finite times, a positive denominator), the evidence checker
    (committed records, practice, counts against the inputs, the arena's E runs, G2 passes and ratio), the G0-c
    sample (stratum drawn once, game-ending moves put back, exactly 20,000 alternates drawn in advance; the old
    per-game retry would stall: 521 retries on average at 130 crowded stones), the G0-c `exceptional` count,
    `skipped_expansions` required, G0-a sizes (L: 200+ positions x 5 budgets, C: 2,000 positions), the C tables as
    compile-time constants.
  - V9-D1: its frozen runtime check cannot see fast6 (draft section 3 said otherwise). Without editing a frozen file,
    `fast6.install` now refuses V9-D1 in its process (rebinds `analysis.v9_d1.install_runtime` to a raising function,
    or makes its import raise), `uninstall` takes it away and `frozen_bindings()` is false meanwhile. The draft's
    section 3 sentence is corrected as v6; that correction waits for the user's approval.
  - `FAST6_SOURCES` updated (`fast6.py`, `tree_core.c`, `build.py` changed), so the runtime hash changed; no gate
    record exists yet.
  - Draft section 10 now has the implementation notes and the desktop procedure.
- 2026-12-12 claude: Codex re-review `a6e397e` (BLOCK, 9 of 11 partial) fast-forwarded into this branch; its 10 new
  tests failed as reported, and each finding was checked against the code. Fixed (draft section 11, re-review table):
  - (1) every resumable gate checks the run state before keeping a row; a change writes a void marker and stops,
    and `read_jsonl` refuses a voided file whatever its fingerprint. The four model files are in the state of
    G0-b, G1 and G2 (`model_files`).
  - (2) the evidence check requires the fingerprint of G0-b / G0-c / G1 and matches it against the record, checks
    G0-b `per_position` and G1 `rows` against the totals, the module name and digest format, and `loaded`.
  - (3) G2 needs finite time sums and a ratio > 0, and the raw gzip carries each game's `worker_identity`.
  - (5) the V9-D1 guard also rebinds `make_v9_d1_agent`, `assemble` and `V9D1Agent.select_move`; guarded needs
    the finder and every loaded entry, `frozen_bindings` needs none of it.
  - (6) `install` checks the build for either part; the runtime identity carries the loaded binary's SHA-256.
  - (7) the journal tail is repaired from its last byte; a whole last row gets its newline.
  - (8) alternates redraw the engine pair; the stone count is one uniform draw.
  - (11) an argument beyond the C long range counts as exceptional.
  - (10) and the V9-D1 scope are draft text: v6 corrections of sections 2.1, 2.3 and 3, waiting for the user.
  - `FAST6_SOURCES['src/rt30/fast6.py']` updated, so the runtime hash changed again; no gate record exists.
  - New tests in `tests/test_fast6.py` (journal void and tail, run state, V9-D1 entries and agents, build check for
    either part, alternates, uniform stone counts, long radius, zero G2 numerator, 16 more evidence tampers).
- 2026-12-13 claude: Codex second re-review `bd38e4e` (BLOCK) fast-forwarded; its 6 new tests failed as reported.
  Fixed (draft section 11, second re-review table):
  - (1) inputs are read once (`read_input`): work, fingerprint and run state come from the same bytes. Every row
    carries the identity its worker read (runtime hash, loaded tree core, tool, models loaded with a before /
    after SHA-256 check) and the parent matches it. Voiding writes a whole `<file>.void` first.
  - (2) G1: fingerprint models / device must equal the record; games and moves per E run are pinned
    (`G1_RUNS`, from the review's reading of the run files) and must equal both the tool's `run_counts` and the
    rows. Tree module names must be native extensions.
  - (3) G2 needs tree and total time > 0 in every pass, as the evidence check.
  - (5) a loaded V9-D1 must have all four entries (else `install` refuses); `frozen_bindings` is false while
    anything saved remains.
  - (6) `rt30.fast6.LOADED_SHA256`: the binary hashed before and after its import; records, `check_build` and
    the G2 worker identity use it; the disk file is a separate run-state item.
  - Docs: v6 corrections reworded per the review (sections 2.1, 3, the install text); failed records go to
    `runs/v9/fast6/failed/`; section 10 says what the run-state checks catch and where they stop.
  - `FAST6_SOURCES['src/rt30/fast6.py']` updated again (runtime hash changes); no gate record exists.
- 2026-12-13 claude: user approved the v6 corrections ("v6정정 승인할게", after Codex's third re-review `3c2fc7a`);
  recorded in the draft status line. Fixed the third re-review (draft section 11):
  - #1: run-state checks read the disk every time (no reuse of the first input hash); worker identity carries the
    code SHAs (`code`) and, in G1, the G0 helper SHA; model files: stat and SHA-256 before and after the load;
    resumed rows are checked against the worker identity. Section 10 boundary rewritten to match.
  - #2: G1 evidence requires each run's key set to equal the real game keys (`G1_KEY`, checked against the 200 keys
    of `docs/h7/tb_v3_fast5_g1.json`).
  - #6: a tree core taken from `sys.modules` has no `LOADED_SHA256`; `check_build` refuses it.
  - Adapted one Codex test (`test_g1_evidence_rejects_an_unknown_game_key`) whose key parsing assumed the old
    fixture keys; the defect it checks is unchanged.
  - `FAST6_SOURCES['src/rt30/fast6.py']` updated again (runtime hash changes); no gate record exists.
- 2026-12-13 claude: fixed the fourth re-review (`4980a83`, draft section 11):
  - G0-b S400: the worker's checked models are put into `h7c_arena._MODELS` before `make_budget_agent`, and the
    agent must run on those objects (it reloaded the policy by path before).
  - Model load check: the file stat now includes `st_ctime_ns`, so a replacement put back by rename or link is
    refused. Added a link-based test. Section 10 boundary updated (parent directory swap and clock changes are out
    of scope; how G2 checks its models).
  - Only `scripts/fast6_g0.py` changed among the tool sources; FAST6_SOURCES and the runtime hash are unchanged.
- 2026-12-13 claude: fixed the fifth re-review (`9e07a86`, draft section 11):
  - Model stats follow every symbolic link on the four paths (`_link_chain`: inode, ctime, target).
  - A run state that cannot be read counts as a change: the journal is voided before the error (`_changed_now`,
    also used by G2's end check). G2's run state uses the resolved model paths the loaders read.
  - Section 10: conservative refusal of metadata changes, native binary boundary, G2 model check and comparison.
  - Tool sources only (`scripts/fast6_g0.py`, `scripts/fast6_g2.py`); runtime hash unchanged.
- 2026-12-13 claude: fixed the sixth re-review (`87e8bcf`, draft section 11):
  - `_link_chain` resolves like the kernel (left to right, links expanded where met, `..` after a link goes to the
    real parent); relative paths are joined to the cwd without lexical folding.
  - G2 refuses to start unless the start state's four model SHAs equal `tb_v3.MODELS`.
  - Tool sources only (`scripts/fast6_g0.py`, `scripts/fast6_g2.py`); runtime hash unchanged.
- 2026-12-13 claude: Codex seventh re-review PASS with minors (`08480b6`). The three minors and the nit are wording;
  fixed in draft sections 10 and 11 only (link order limited to valid model paths; G2 guarantee narrowed to the
  start / end SHA; the late runtime-identity read in all four gates; "two budgets"). No code change after the PASS.
- 2026-12-13 claude: merged into `feat/v9` (`bbb43ae`, user's OK, no active run). The user ran the gates in the
  main checkout: G0-b `0cb6863` G0B_PASS, G0-c `560bd48` G0C_PASS, G1 `dd170ff` G1_PASS, G2 `fb038ec` G2_PASS
  (tree ratio fast6 / fast5 0.367; L only 0.527, C only 0.554). The first G2 attempt was cut by a terminal close
  during the fast6 pass and left no record; G2 was rerun from the start. Checked here: `check_fast6_evidence()`
  PASS and `check_track_b_frozen.py --no-models` reports `tb-v3 fast6 evidence` PASS. Result in draft section 6.1.

## Review
