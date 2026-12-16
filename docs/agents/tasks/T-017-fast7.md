# T-017: V9-FAST7-1 (fast7 / fast7g, native solver and legal moves)

- Owner: claude
- Base branch: feat/v9 (work branch `agent/claude/T-017-fast7-draft`)
- Reviewer: codex
- Contract / plan: `docs/h7r/v9/V9-FAST7-1-draft.md` (v1, not approved). Evidence: `V9-FAST7-PLAN.md` section 12
  (T-012, probe v1 / v2).
- Status: draft v2 approved by the user on 2026-12-16 (decision card "권고안대로 모두 승인": stage 1 only, G2
  fast6g / fast7g 1.15 / 1.05, seeds 90-109 and 110-119, three G2 passes). Implementation next.

## Write scope

- This step: `docs/h7r/v9/V9-FAST7-1-draft.md`, this task file.
- After approval (draft section 3.1): `src/rt30/solvercore/`, `src/rt30/fast7.py`, `src/analysis/tb_v3_fast7.py`,
  `src/analysis/tb_v3_fast7g.py`, `src/analysis/tb_v3_fast7_evidence.py`, `scripts/fast7_gate.py`,
  `tests/test_fast7.py`, `tests/test_fast7_gate.py`.
- `.gitignore`: the three solver core build lines (user OK, decision card 2026-12-16).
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
- 2026-12-16 claude: draft v2 for Codex's document review of `8e40583..cdc0daa` (3 majors). M1: estimate uses
  only the self time of functions actually ported (197.21 s, 34.92%, 1.288x from the probe v2 raw file); the broad
  P4 group (1.323x) is a conditional scenario; the fast6g-base gain is marked a hypothesis. M2: wrapper input
  checks, `native` / `handled` counters (native 0 fails), one binding list for shadow and production, G0-c paired
  production run (index 110-119), mask / pattern edge inputs, g0g replay identity, per-worker replay and native
  counts in G1 / G2. M3: G2 timed from a common start after all 8 workers are ready, in-timing checks fixed, the
  evidence checker re-derives every verdict and the SHA chain; fast7-alone G1 / G2 left to a separate contract.
- 2026-12-16 claude: the user approved draft v2 and all section 10 recommendations (decision card). Recorded in the
  draft status; PR 34 merged with this record.

## Review

- 2026-12-16 codex (relayed by the user): document review of `8e40583..cdc0daa`: fix then re-review (M1 estimate
  includes unported time, M2 native path execution, M3 G2 timing boundary and evidence re-derivation). Agrees with
  stage 1 only, fast6g / fast7g at 1.15 / 1.05, seeds 90-109, three G2 passes.
- 2026-12-16 codex (relayed by the user): re-review of `cdc0daa..45230ad`: PASS (1.288x reproduced; native counts,
  G0-c, g0g identity, per-worker replay; common-start timing, re-derived verdicts, SHA chain). Two wording fixes
  (section 1.1 last paragraph, section 3.3 production entry fast7g only) done before the decision card.
- 2026-12-16, claude: implementation step 1 (approved scope): `src/rt30/solvercore/` (`solver_core.c` with the six
  stage-1 functions; the pattern code is copied unchanged from the frozen `tree_core.c`; `build.py` mirrors
  `rt30.treecore.build`), `src/rt30/fast7.py` (`BINDINGS`, native and shadow wrappers with `native` / `handled`
  counters, oracles `renju.rules.legal_black_points` and `model.masking.legal_moves_to_mask` left frozen, install on
  top of fast6, `stray_aliases` / `spread_aliases`), `tests/test_fast7.py` (21 tests: each wrapper against the frozen
  function, off and fast4; edge inputs; shadow; install / aliases). `agents_pinned` reports `src/rt30/fast7.py` as
  PINNED by the `src/rt30/fast*.py` rule: it is a new file named in the approved draft section 3.1. Outside the
  listed scope: three `.gitignore` lines for the solver core build outputs (`*.so`, `*.pyd`, `build_info.json`).
- 2026-12-16, codex (relayed by the user): review of `b0ff9f1..6da85dd`: changes requested. Major: `install` accepted
  a solver core loaded before `rt30.fast7` (no loaded hash). Minor: the shadow mask consumed a one-shot iterable
  twice; native counters rose before the C call returned. Confirmed: the pattern wrapper uses the original's
  `forbidden_reason` binding; the copied C pattern block is byte-identical; rejecting inputs outside the engine domain
  is acceptable (keep the domain explicit in the contract). `.gitignore` lines are outside the write scope.
- 2026-12-16, claude: fixed. `install` now calls `check_loaded` (loaded path and import-time SHA-256 must be the build
  record's; None is refused); the shadow mask gives both calls the same elements (a tuple of a one-shot iterable);
  every counter rises after the C call (and the tensor write) returned. Tests: unverified loaded core refused, shadow
  mask with a generator, rejected calls not counted (23 pass). The `.gitignore` lines are taken out of this change and
  wait for the user's OK.
- 2026-12-16, claude: step 2 (runtime, evidence, gate tool). `src/analysis/tb_v3_fast7.py` (gate entry only;
  mode native / shadow in the runtime hash), `tb_v3_fast7g.py` (unchanged `GraphValueLeaf`; production entry
  `make_agent` needs the fast6 certification, all six fast7 records and `adoption.json`),
  `tb_v3_fast7_evidence.py` (re-derives each verdict from the record's rows, the SHA chain diff -> g0 / g0g ->
  g0c -> g1 -> g2), `scripts/fast7_gate.py` (diff, g0, g0g, g0c, g1, g2, verify). Deviation from draft section 6
  G0-a, decided by the user (card, 2026-12-16): the real positions come from fast6 G2's raw games 10-19 (the file
  named by SHA-256 in `docs/h7r/v9/V9-FAST6-1/g2.json`), because no move lists of the draft's games 0-9 are
  stored; the tool checks the file's SHA-256 and each game's pre-registered seeds. G0-a also plays 1,000 random
  games (seed 20261217) with 24 children per real position. A local G0-a run on stand-in games: 0 mismatches,
  every part >= 14,770 comparisons, native > 0. Tests: `tests/test_fast7_gate.py` 14 passed,
  `tests/test_fast7.py` 23 passed; ruff E,F clean. CUDA gates not run (desktop only).
- 2026-12-16, codex (relayed by the user): review of `4ba05e3..fa4e129`, desktop gates on hold. B1 `check_prior`
  read only the direct predecessor and looked its own predecessors up in the still empty `prior` (G0-c refused a
  good G0). B2 G2 built two agents per game through the checked gate builders (`agents=2`) while `g2_analyze`
  wanted 1; the check cost also differs per pass. M3 G0-c / G1 / G2 evidence trusted the stored difference lists,
  did not open the raw file, and G2's raw lacked worker identity and check counts.
- 2026-12-16, claude: fixes. B1: `prior_closure` (every gate a gate depends on, in gate order); `check_prior` reads
  and re-derives each in that order, each linked to the ones already read, rebuilds the raw file of each paired
  record (`verify_raw`), and names only the direct predecessors. B2: G2 runs `runtime_check()` (the pass's own checks
  as its builders run them, section 6 "checks inside the timing") once at the start of each game and builds both
  agents with `build_s400` (one construction for all three passes, budget checked); the record keeps checks (1)
  and agents (2) per game. M3: per pass and game an entry (`game_entry` / `g1_entry`: SHA-256 of the untimed
  content, the tree counters and the worker identity, seeds, plies, worker, counts, G2 checks / agents); the
  evidence re-derives equality, seeds, workers (against the record's `worker_identities`, which it checks for
  pass, runtime hashes, models, native, no shadow leaf) and the G2 worker and check counts from the entries;
  `verify_raw` rebuilds every entry from the raw file named by SHA-256; the raw lines keep row, counters, worker,
  pid, counts and checks. `fast7_gate.py verify --raw GATE=PATH` does it for committed records. Tests 21 + 23 pass.
- 2026-12-16, codex (relayed by the user): re-review of `fa4e129..fb188d2`: B1, B2 PASS; M3 open, gates on hold.
  (1) `verify_raw` took the expected passes from the file (an empty gzip with a matching SHA passed G0-c and G2) and
  G1 overwrote duplicate rows. (2) `_worker_identities` did not check the environment or loaded binaries against
  the contract (a CPU environment and a wrong loaded hash passed); G2's raw is checked by no later gate and
  `verify --raw` is optional.
- 2026-12-16, claude: fixes. (1) `raw_expected` gives each gate's passes and games from the contract (G1: the 200
  game keys of both E runs); `verify_raw` rejects a pass outside it, a game twice, a missing or an extra game before
  it rebuilds the entries. (2) `expected_worker` rebuilds every worker identity from the contract (pass, runtime
  hashes, canonical models, pinned environment, fast7 mode, leaf) and the record's checked builds (the fast6 tree
  core by fast6's rule, the solver core), runtime code (`worker_code`, this checkout's sources) and tools (the gate
  tool, `scripts/fast6_g0.py` at the record's commit); G0-b rows now carry their worker SHA-256 too. G0-c / G1 /
  G2 re-read their raw file from disk and rebuild the record before writing it (`raw_self_check`). New
  `fast7_gate.py adopt` writes `adoption.json` only after the six records pass and all three raw files rebuild them
  (mandatory); `check_fast7g_adoption` requires the adoption to name each raw file's SHA-256. Tests 23 + 23 pass.
- 2026-12-16, codex (relayed by the user): re-review of `fb188d2..b9793a9`, gates still on hold. Major: G1's raw
  graph replays and fast7 counts are not compared with the record; G0-c / G2 raw identity fields are not compared
  (only the content without them). Minor: the adoption check accepts missing raw SHA-256 on both sides.
- 2026-12-16, claude: fixes. `g1_entry` keeps the graph replays and fast7 counts (rebuilt from the raw file); the
  G1 check takes the per-worker sums from the fast7g entries and requires the row values to be the entry's.
  `game_entry` keeps `identity_sha256` (every identity key of the record's passes, `<absent>` when missing); the
  check requires it to be the pass identity's, so a raw game with another identity fails `verify_raw`. The adoption
  check requires a valid SHA-256 for each raw file. Tests 24 + 23 pass.
- 2026-12-16, codex (relayed by the user): re-review of `b9793a9..2ecddbd` PASS (G1 counters, game identity,
  adoption SHA); proceed to the desktop gates. Gate sheet: project file `fast7/fast7-gate-commands.md`
  (diff -> g0 -> g0g -> g0c -> g1 -> g2, records to the git-ignored `runs/agents/claude/fast7/`).
- 2026-12-16, user: first desktop G0-a at `ee1dd49`: DIFF_FAIL, 0 mismatches, but order, board_key, legal_black
  and mask reached 7,755 comparisons (< 10,000): fast6 G2's games 10-19 are short (~25 plies), so real positions
  x 24 children plus 1,000 random end positions fell short. Record not kept.
- 2026-12-16, claude: G0-a compares every position of each of the 1,000 random games (seed unchanged), not only
  its last one: about 47,000 random positions (counted locally with the same seed), every part well above 10,000.
  Real games, children and the patterns sampling unchanged. Local timing: 200 random games 24 s.
- 2026-12-17, user: all six official gates at `6712d95` on the desktop. Claude committed the records to
  `docs/h7r/v9/V9-FAST7-1/` and re-derived them in the cloud: `check_fast7_evidence` and `check_fast7g_evidence`
  pass. G0-a 53,257 comparisons per part (patterns 864,960), 0 mismatches; G0-b fast7 / fast7g 0 mismatches
  (fast7g 80,021 graph replays = comparisons = cache misses); G0-c 10 games equal; G1 200 games / 3,201 moves
  equal; G2 60 games x 3 passes equal, wall fast6 291.8 s, fast6g 219.6 s, fast7g 124.1 s: speed-up fast6g /
  fast7g 1.770 (SPEED_PASS), fast6 / fast7g 2.352 (1,741 games/hour at 8 workers). Raw files stay on the desktop;
  next: the user runs `fast7_gate.py adopt` (raw re-verification, then adoption.json).
- 2026-12-17, user: adoption.json written on the desktop at `07f7014` (SPEED_PASS by rule, raw files of G0-c / G1 /
  G2 verified); committed `63d4922`, `check_fast7g_adoption` passes. User OK (card 2026-12-17) for the
  `check_track_b_frozen.py` entries and the AGENTS.md section 1 paragraph, and a PR to feat/v9; both added, the
  checker reports PASS for the fast7 / fast7g runtime and fast7g evidence.
- 2026-12-17 codex (relayed by the user): code review of `63d4922..8649a45` plus the G0-a change `ee1dd49..6712d95`:
  PASS. Checker entries, required gate / adoption records, AGENTS.md section 1 paragraph and the widened G0-a sample
  (pass rule unchanged) all accepted; 47 tests pass, `check_track_b_frozen.py --no-models` PASS, each of the 7 records
  removed in turn is rejected. CUDA games and real checkpoints were not re-run in the cloud. Recommends a normal
  merge into feat/v9 once the desktop is idle.
