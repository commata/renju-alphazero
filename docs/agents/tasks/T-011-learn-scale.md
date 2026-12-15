# T-011: LEARN-SCALE-1, the per-generation S400 self-play game-count curve (value training)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user (contract) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-011-learn-scale` |
| Status | done (2026-12-15): run complete; main and aux verdicts NOT_ESTABLISHED; result in docs/h7r/v9/LEARN-SCALE-1-result.md (the draft is pinned) |
| Created | 2026-12-13 by claude (user request after the fast6 certification: resume learning with actor (가) TB-V3 + fast6) |

## Goal

An approved LEARN-SCALE-1 contract and its tools: one TB-V3 + fast6 S400 self-play run of 10,000 games (plus a
common 500-game validation set) from H3 + C5 (not the fast6-certified H6 v3 value; C5 and the arena candidates are
re-certified in-contract, draft section 5), value-only training on the 1,000 / 3,000 / 5,000 / 10,000-game
prefixes, offline curves, and two S400 arenas (10,000 vs champion, 10,000 vs 1,000), as in
`docs/h7r/v9/LEARN-SCALE-1-draft.md`.

## Write scope

Now (draft stage):

- `docs/h7r/v9/LEARN-SCALE-1-draft.md`
- `docs/agents/tasks/T-011-learn-scale.md`
- `docs/h7r/v9/LEARN-SCALE-1/learn-scale-contract.draft.json` (draft only, `status: draft`, every `approved` false)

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

- [x] The user approves the draft decisions (section 9); the approval is recorded in the draft and here (2026-12-13, draft section 9.1).
- [x] Tools and tests implemented; pytest and ruff output in the Log.
- [x] Codex code review PASS (5d5f5df, 2026-12-13).
- [x] Contract JSON written and committed (approvals all false).
- [x] The user approves the stages and runs the runner (2026-12-14/15).
- [x] Result section and verdicts written from the committed records (`docs/h7r/v9/LEARN-SCALE-1-result.md`).

## Context

- `docs/h7r/v9/LEARN-SCALE-1-draft.md` (this contract)
- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` sections 5–7
- `docs/h7r/research/SELFPLAY-SCALE-1.md` section 6.1 (T-002)
- `docs/h7r/r3/R3-S400-ACTOR-1/actor-contract.json` and its records (recipe, start models, arena rules)
- `docs/h7r/v9/V9-FAST6-1-draft.md` section 6.1, `scripts/fast6_g2.py` (fast6 S400 factory pattern)

## Open questions for the user

- Draft section 9 decision 1: start A (H3 + C5 + re-certification R1-R3, recommended), B (H3 + H6 v3) or C (fast5).
- Decisions 2-10 as listed in the draft.
- Whether the `AGENTS.md` section 1 wording in draft section 8 (fast6 with a non-canonical value needs an
  in-contract same-move re-certification) is acceptable.

## Log

- 2026-12-13 claude: draft v1. Checked the reviewer's claim that the fast6 certified value model (H6 v3,
  `a0fcccc4…`) differs from the ACTOR-1 start champion C5 (`4e28a62a…`): true. The draft adds a
  candidate-model fast6 factory and fast5-vs-fast6 identity checks (C5 at prepare, each candidate before the
  arenas). No new deep research: `SELFPLAY-SCALE-1` (T-002) was written for this experiment; its points
  (record train wmse and the gap, epoch-fixed volume, the early-stop trap) are in the draft, and with no early
  stop the spacing caveat does not apply. Label time from the ACTOR-1 c1 log: 1,000 games, proofs 0.6 min.
- 2026-12-13 claude: draft v2 on PR 19's branch. Pinned the start model to H3 + C5 and answered the review
  finding in draft section 5: which fast6 records carry over (only G0-c is model-free), re-certification R1 (C5,
  the G2 60-game set fast5 vs fast6 at prepare), R2 (each arena candidate, same 60 games), R3 (first 20 pairs of
  each arena replayed on fast5), a factory that refuses value checkpoints R1 / R2 did not pass, STOP_RUNTIME on any
  mismatch, `tb_v3_fast6_evidence.py` unchanged. Added the draft contract JSON (approved all false; config SHA and
  replay anchor copied from the ACTOR-1 contract and checked; arena seeds 9134-9137 tentative). Verified: JSON
  parses, `agents_pinned.py --changed origin/feat/v9` all free. No code changed, so no pytest / ruff.
- 2026-12-13 claude: addressed the user's review of `dd48a68` (BLOCK, 4 findings) in draft v2: one `selfplay`
  stage from one clean generator commit with no commit until both runs finish (`rows_source` needs one source);
  run split plus a common val mask built once against the full 10,000 games and replay train, with the trainer's
  `union_masks` required to drop 0 rows and equal val row count / weight sum / SHA-256 across conditions;
  `AUX_NO_CANDIDATE` instead of the champion stand-in; the factory check list with the merged budget dict,
  process isolation and identity-before-content comparison. Draft JSON updated, approvals still all false.
  Implementation scope adds a `split` stage to `scripts/learn_scale.py` (no new file).
- 2026-12-13 claude: draft v3 for the user's review of PR 20 (`4d11657`, BLOCK, 2 findings; start model A
  recommended). Split the factory into `make_recert_agent` (R1 / R2 fast6 side only: the contract's C5 or the
  train record's candidate SHA) and `make_agent` (selfplay: R1-passed; arena / R3: R1- or R2-passed), with four
  refusal tests. Unmasking restores weight with value_mask (proof 1.0, outcome 0.1) only for rows flagged
  exactly `cross_split_duplicate`; `learn_scale.py train` re-runs `h7c_train_value.run`'s checks and calls
  `train_value` directly with the verified replay cache and the common replay val, and checks the val tensors
  actually passed are equal across conditions. Approvals still all false.
- 2026-12-13 claude: recorded the user's approval of all ten section 9 decisions (decision 1: option A, H3 + C5
  with re-certification) and of the merge order PR 20 -> PR 19 -> `feat/v9` after the desktop active-run check.
  The actual experiment run needs a separate approval.
- 2026-12-13 claude: implementation on `claude/project-thread-hwrls8` (PR into `feat/v9`). New:
  `src/hybrid/learn_scale_seeds.py` (registry; `conflicts(repo)` empty against every prior registry),
  `src/analysis/tb_v3_fast6_net.py` (candidate fast6 S400 factory: `make_recert_agent('r1'|'r2', value_sha256)` and
  `make_agent(passed)`; merged budget dict 400 / 800, identity, runtime sources, fast6 binding, evidence and model
  checks before the agent is built), `scripts/learn_scale.py` (stages prepare … judge, verify, write-contract),
  `scripts/learn_scale_run.sh` (desktop runner after `v9_d_confirm_run.sh`; no commit / push / pull while selfplay
  runs, HEAD must equal the generator commit), `tests/test_learn_scale.py`. Edited `AGENTS.md` section 1 (draft
  section 8 wording) and `docs/h7r/v9/V9-POST-LEARN-PLAN.md` (status after fast6). The contract JSON is not written
  yet (after the Codex PASS). Optional 3,000 / 5,000 arenas are not implemented (a later decision, draft section 6).
  Verification (cloud, no models / GPU / data): `python3 -m pytest -q tests/test_learn_scale.py` -> 25 passed;
  `ruff check --select E,F --line-length 120` on the four new Python files -> All checks passed; `bash -n
  scripts/learn_scale_run.sh` OK. Engine stages (R1 / R2 / R3, selfplay, train, arena) were not run here: they need
  the desktop. Least sure: resume paths of selfplay / train / arena after an interrupt, the R3 fast5 replay
  comparison on content minus time fields, and the train_value direct call mirroring `h7c_train_value.run` checks.
- 2026-12-13 claude: fixes for the Codex code review BLOCK on `0d3f303` (all seven). B1: a stage refuses to start
  after any STOP_* record (`check_not_stopped` in `_begin`); the runner checks every stage's recorded verdict, also
  for an already recorded stage, and stops at STOP_* (loop moved into `run_all`, sourceable for tests). B2: `verify`
  recomputes R1 (prepare), R2 (eval) and R3 (arenas) from the raw files: file SHA, the contract / train record model,
  recomputed identities and derived seeds, the exact game set, fast5 vs fast6 and the worker check compared again,
  verdict, passed models and worker choice recomputed; R3 feeds the recomputed r3_ok into the verdict; arena models,
  signatures, suites and seeds checked. `compare_passes` iterates rows in key order so live and raw-file results are
  identical. M1: every side carries its expected four SHA-256; fast6 checks `agent.learn_scale_models`, fast5 the
  hashed loaded files. M2: a resumed condition must match format, cycle, config, every input SHA, the experiment SHA,
  condition, cache manifest, val digests, and its candidate files and metadata; `record.json` written atomically.
  M3: `terminate_last_line` before every append (selfplay, arena). Minor: block reading uses the contract delta
  (same as the verdict); prepare always runs the 8-worker fast6 pass and picks 8 only if equal and faster; with no
  10,000 candidate no R2 runs (`SKIPPED_NO_10000`). Verification: `python3 -m pytest -q tests/test_learn_scale.py`
  -> 40 passed (15 new regression tests); ruff on the four Python files -> All checks passed; `bash -n` OK;
  `git diff --check` OK. CI `full-tests` on `0d3f303` fails with the same 19 failures / errors as on `a37c376`
  (feat/v9 content before this PR: missing pytest in that job, shallow-clone `git show`, frozen-hash checks);
  every `test_learn_scale` test passes there.
- 2026-12-13 claude: fixes for the Codex re-review BLOCK on `aa66634`. Major 1: `verify_arena` takes each suite's
  path and SHA from the committed suites record (and the file SHA), rebuilds `arena_identity` from the contract,
  the train / prepare records and the record's git and compares it and the arm name; `check_game_list` checks the
  raw fast6 game list before it becomes a dict (each task key exactly once, no other key, every worker identity
  fast6 / 400-800); duplicate keys in the R3 replay file are refused. Major 2: `recert_plan` fixes the passes from
  the contract (R1 `{fast5: 6, fast6: 6, fast6_w8: 8}` with the 8-worker check; R2 fast5 and fast6 with prepare's
  worker count, no check); `recompute_recert` refuses any other record. Verification: `python3 -m pytest -q
  tests/test_learn_scale.py` -> 48 passed (8 new); ruff -> All checks passed; `bash -n`, `git diff --check` OK.
  CI `full-tests` on `aa66634`: the same 19 failures / errors as on `a37c376` (diffed from the job logs; every
  `test_learn_scale` test passes there). The 19, for an independent check:
  - `ERROR: test_contract_schema_and_confirmation_values (test_v9_d_confirm.ContractTest.test_contract_schema_and_confirmation_values)`
  - `ERROR: test_fast6_review (unittest.loader._FailedTest.test_fast6_review)`
  - `ERROR: test_selfplay_cprofile (unittest.loader._FailedTest.test_selfplay_cprofile)`
  - `ERROR: test_selfplay_perf_profile (unittest.loader._FailedTest.test_selfplay_perf_profile)`
  - `ERROR: test_selfplay_perf_profile_review (unittest.loader._FailedTest.test_selfplay_perf_profile_review)`
  - `ERROR: test_selfplay_throughput_s400 (unittest.loader._FailedTest.test_selfplay_throughput_s400)`
  - `ERROR: test_selfplay_tree_probe (unittest.loader._FailedTest.test_selfplay_tree_probe)`
  - `ERROR: test_stages (test_v9_d_confirm.StagesInTempRepoTest.test_stages)`
  - `ERROR: test_tbv3_identity_fails_closed (test_external_engine.RunnerTest.test_tbv3_identity_fails_closed)`
  - `ERROR: test_tbv3_without_the_frozen_models_never_plays (test_external_engine.RunnerTest.test_tbv3_without_the_frozen_models_never_plays)`
  - `ERROR: test_v9_d1_frozen (unittest.loader._FailedTest.test_v9_d1_frozen)`
  - `ERROR: test_v9_d_confirm_rereview (unittest.loader._FailedTest.test_v9_d_confirm_rereview)`
  - `ERROR: test_v9_d_confirm_review (unittest.loader._FailedTest.test_v9_d_confirm_review)`
  - `FAIL: test_checker_without_models (test_track_b_guard.GuardTest.test_checker_without_models)`
  - `FAIL: test_never_a_canonical_path (test_tb_v3_net.ModelIdentityTest.test_never_a_canonical_path)`
  - `FAIL: test_no_committed_record_uses_a_v2_seed (test_h7r_seeds_v2.RegistryTest.test_no_committed_record_uses_a_v2_seed)`
  - `FAIL: test_no_source_outside_analysis_imports_it (test_analysis_threats.AnalysisIsolationTest.test_no_source_outside_analysis_imports_it)`
  - `FAIL: test_no_source_outside_hybrid_imports_it (test_renjunet.TrackIsolationTest.test_no_source_outside_hybrid_imports_it)`
  - `FAIL: test_seed_registry_is_sound (test_v9_d_arena.ContractTest.test_seed_registry_is_sound)`
- 2026-12-13 claude: fix for the Codex re-review BLOCK on `7b70e90`: `verify_prepare` refuses a prepare record whose
  device is not the contract's `cuda` and recomputes R1 with `DEVICE`, never the recorded device. Test added (a CPU
  record is refused); `python3 -m pytest -q tests/test_learn_scale.py` -> 48 passed; ruff -> All checks passed.
  Open (outside this task, reviewer's note): the already failing isolation tests `test_never_a_canonical_path` and
  `test_no_source_outside_hybrid_imports_it` also list `tb_v3_fast6_net.py` / `learn_scale.py`; their allow lists
  should be updated in a separate CI maintenance task.
- 2026-12-13 claude: Codex final code review PASS on `5d5f5df` (reviews: `0d3f303` BLOCK 7, `aa66634` BLOCK 2,
  `7b70e90` BLOCK 1, `5d5f5df` PASS 0 open; recorded on Codex's local branch `agent/codex/T-011-review`, `04f86d2`).
  Wrote the contract with `python3 scripts/learn_scale.py write-contract`:
  `docs/h7r/v9/LEARN-SCALE-1/learn-scale-contract.json`, status `fixed`, experiment SHA-256
  `0f874c6c5e54b22ac871214c6c437226da9d12bb0dc937d9a20a3e4091e4d413`, every `approved` false; `load_contract`
  reads it back with the same experiment SHA. From here every source it pins (learn_scale.py,
  tb_v3_fast6_net.py, learn_scale_seeds.py and the imported h7c / h7r tools) changes only with a new experiment
  SHA and a recorded re-approval. CI maintenance split off as T-013.
- 2026-12-14 claude: the user approved the prepare stage ("승인할게", 2026-12-14 00:12 KST, after the merge of
  PR 21 with no active run). Only `approved.prepare` set true in `learn-scale-contract.json`; the experiment SHA
  stays `0f874c6c5e54b22ac871214c6c437226da9d12bb0dc937d9a20a3e4091e4d413`. Later stages stay false until approved.
- 2026-12-14 claude: prepare PASS (`ff8cc85`: R1 60/60 equal, CUDA, workers 8 after the equal and faster 8-worker
  pass). The user then approved the remaining five stages (suites, selfplay, train, eval, arena; decision card,
  2026-12-14 01:57 KST). All six `approved` flags true; experiment SHA unchanged (`0f874c6c…`).
- 2026-12-15 claude: the run finished (records `ff8cc85`..`c35819d`, all from clean commits, each verified by the
  runner on the desktop). Main (10,000 vs C5): P -0.90%p [-1.98, +0.21], NOT_ESTABLISHED; aux (10,000 vs 1,000):
  -0.31%p [-1.35, +0.75], NOT_ESTABLISHED; R1, R2, R3 all PASS; no illegal moves. Offline cycle-val wMSE improves
  with games (0.3213 C5 -> 0.2985 at 10,000), replay val flat. Re-ran `verify` here for suites, split, train and
  judge (pass; the rest need the raw files under runs/). Result written in `docs/h7r/v9/LEARN-SCALE-1-result.md` (the draft is pinned by the contract).

## Review

- 2026-12-13 codex (relayed by the user): re-review of PR 20 at `1dc60ca`: **PASS** (document review, before
  implementation). Both BLOCK findings of `4d11657` resolved (recert entry points with four refusal tests;
  unmask weight restore reproduced with `mask_cross_split`; common replay val via verified cache and direct
  `train_value`; val tensor SHA and zero extra `union_masks` drops). Section 9: decision 1 option A recommended,
  2-10 agreed. JSON parses, all six approval flags false, `git diff --check` clean. No training or CUDA run.
  A separate code review is required after implementation. Not the user's contract approval or merge OK.
- 2026-12-13 codex (relayed by the user): PASS at `5d5f5df`; earlier BLOCKs at `0d3f303`, `aa66634`, `7b70e90` all
  resolved (AGENTS.md 2.11).
