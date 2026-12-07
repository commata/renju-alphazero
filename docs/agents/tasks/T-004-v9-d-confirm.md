# T-004: V9-D-CONFIRM-1 implementation (independent confirmation of V9-D1)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (implementation, before the user runs it; user decision 19:41 after both quota stops) / user (decision) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-004-v9-d-confirm` (branched from `agent/claude/T-003-d-arena-result` at `102c80e`, which carries the approved draft) |
| Status | review (seventh review majors fixed; scoped Codex check and the user's re-approval pending) |
| Created | 2026-12-07 by claude (the user approved the V9-D-CONFIRM-1 draft revision 2 with every §12 item as recommended) |

## Goal

Implement the approved contract `docs/h7r/v9/V9-D-CONFIRM-1-draft.md` (revision 2): the stage tool, runner, seed
registry, tests and the contract JSON, so the user can run the confirmation on the desktop after a Codex PASS.

## Write scope

- `scripts/v9_d_confirm.py`, `scripts/v9_d_confirm_run.sh` (new)
- `src/hybrid/h7r_suite_seeds_v9c.py` (new)
- `tests/test_v9_d_confirm.py` (new)
- `docs/h7r/v9/V9-D-CONFIRM-1/confirm-contract.json` (written by the tool)
- `docs/h7r/v9/V9-D-CONFIRM-1-draft.md` (approval record, §13)
- `AGENTS.md` section 2.2 run-check pattern only (approval item 7, the user's OK 2026-12-07)
- this task file

## Forbidden

- Every frozen or PINNED file; in particular `scripts/v9_d_arena.py`, `tests/test_v9_d_arena.py`,
  `src/analysis/v9_d1.py`, `src/hybrid/h7r_suite_seeds_v9.py` and the V9-D-ARENA-1 records (import / read only).
- Running any contract stage (the user runs the runner in the main checkout); GPU.

## Done criteria

- [x] Tool, runner, registry, tests and contract JSON written; every §9.2 fixture of the draft covered.
- [x] `python -m pytest -q tests/test_v9_d_confirm.py tests/test_v9_d1.py` and ruff pass (output in the Log).
- [ ] Codex implementation review PASS (the four implementation checks of draft §9.2 included).
- [ ] The user runs `bash scripts/v9_d_confirm_run.sh` on the desktop.

## Context

- `docs/h7r/v9/V9-D-CONFIRM-1-draft.md` (§1–§13), the Codex draft reviews in `T-003` (`37bf7b2`, `1b7e8ac`,
  `4317a21`).
- `docs/h7r/v9/V9-D-ARENA-1-draft.md` §13, `scripts/v9_d_arena.py`, `tests/test_v9_d_arena.py`.

## Log

- 2026-12-07 claude: implemented. Contract `docs/h7r/v9/V9-D-CONFIRM-1/confirm-contract.json`: experiment SHA
  `fdffbb9514b4535b25410173f0cc2fa536e1f543dd020da3434ff87ff46ddc37`, 38 sources (4 new files, the 31 V9-D-ARENA-1
  sources, the 3 seed-derivation files), V9-D1 engine hash `e0d5cb2ce39f…`, fast5 CUDA runtime hash `7c727150922d…`.
- Verification in `~/orca/workspaces/renju-h6/feat-v9` (shared venv has no pytest / ruff: the tools installed under
  `~/renju-wt/codex/runs/agents/codex/` were used; `runs/h7r` linked read-only to `~/renju-h6/runs/h7r` so the
  prior-judge reproduction test runs):

  ```text
  $ ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py src/hybrid/h7r_suite_seeds_v9c.py
  All checks passed!
  $ bash -n scripts/v9_d_confirm_run.sh
  (ok)
  $ python -m pytest -q tests/test_v9_d_confirm.py tests/test_v9_d1.py
  30 passed in 160.04s
  ```

- Pre-existing failure, not touched (pinned file of a finished contract): `tests/test_v9_d_arena.py`
  `test_seed_registry_is_sound` fails on `79a1e7c` and later because `h7r_suite_seeds_v9.conflicts` excludes only
  `docs/h7r/v9/V9-D-ARENA-1/`, while that contract's own suites `docs/h7r/suites/O1-v9-a/b.json` (committed by its
  suites stage) carry 202612061 / 202612062. The new registry excludes its own two suite files for this reason.
- Deviation from the draft text, recorded in draft §13.2: the V9-D-ARENA-1 folder is not an exclusion folder (its
  openings are exactly O1-v9-a/b, which are excluded; its stage records break `h7r_dev_suites.source`).

### For the reviewer (codex)

- Commit range: `102c80e..` this branch head (the draft before it was reviewed in T-003).
- Runner order per stage: `python scripts/v9_d_confirm.py <stage> --workers N` → `verify --stage <stage>` (record on
  disk, not committed yet) → commit records → push. prepare stops the run on `IDENTITY_FAIL`, equiv on `G0_FAIL`,
  e1-build on `INVALID_INSUFFICIENT_E1P`.
- Least sure of:
  1. `assembly_of` / `expected_config`: that the attribute set read from `MCTSV8Agent` (every `V8_DEFAULTS` key plus
     `root_vcf_table`) is what decides the search, and that the real factories pass on the desktop (tested here only
     with dummy policy / value callables).
  2. `environment()`: whether any field changes between the parent and the spawned workers in a legitimate run
     (they are compared exactly), e.g. torch flags set while importing modules.
  3. e1-build resume: the three journals are bound, but `build_e1_manifest_from_batches` itself is reused unchanged.
  4. Reuse boundary: which `v9_d_arena` functions are still called (§9.2 classes (a)–(c)), and whether any of them
     still reads a V9-D-ARENA-1-bound constant.

- 2026-12-07 claude: the Codex review worker hit its usage limit before starting (no work done; dispatch stopped).
  The user decided to have Antigravity review instead, with the Claude Opus 5.5 model (high), in place of Codex
  (branch `agent/antigravity/T-004-review`). Note: the reviewer and the implementer are then the same model family,
  so this review is not the cross-family check AGENTS.md / README section 2 intend; recorded as the user's decision.

- 2026-12-07 claude: Antigravity (Claude Opus 5.5) also hit its quota (about 5 h to reset) after setting up its
  branch, before any review; dispatch stopped. At 19:41 the user chose Codex again: the implementation review runs
  on `agent/codex/T-004-review` (gpt-6.2-sol, high), base `96eb942`. The cross-family review intent is restored.

- 2026-12-07 claude: Codex implementation review BLOCK (`6137136`: 7 major, 2 minor, 10 failing tests in
  `tests/test_v9_d_confirm_review.py`). All nine checked against the code and accepted; fixes listed in draft §13.4.
  New contract (regenerated, `approved` all false until the user re-approves): experiment SHA
  `8a8dd2d1c087377fc955dd0f62aac21e823adb0f9580730c8087a06df91eb9a1`, 38 sources, 28 pinned exclusion files.
  Verification (desktop idle; the T-001 profile had finished):

  ```text
  $ ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py src/hybrid/h7r_suite_seeds_v9c.py
  All checks passed!
  $ python -m pytest -q tests/test_v9_d_confirm_review.py   (Codex's file, run from a local copy, not committed here)
  10 passed
  $ python -m pytest -q tests/test_v9_d_confirm.py
  20 passed
  $ python -m pytest -q tests/test_v9_d1.py
  11 passed in 112.40s
  $ bash -n scripts/v9_d_confirm_run.sh
  (ok)
  ```

- 2026-12-07 claude: Codex re-review BLOCK (`d66e720`, repeated on the unchanged branch as `e87acf8`): three new
  majors, all accepted and fixed (draft §13.5): e1-eval verify replays the evaluator's seed-ordered truths
  (`recompute_row`), refuses `truths_added` that overwrite a manifest truth or hold keys no run needed, and checks
  `pre`; the runner's start-up push checks that every local commit above origin only adds stage record files.
  Regression tests `E1TruthOrderTest` and `RunnerRetryTest` (6 of 7 fail on `93343f1`, all pass now). Contract
  regenerated, `approved` all false: experiment SHA
  `b01570ef063a1f58c4abbaa51d23074eb1be6e8b3008b9dba64d108bd52ddcbc`, 38 sources (changed:
  `scripts/v9_d_confirm.py`, `scripts/v9_d_confirm_run.sh`, `tests/test_v9_d_confirm.py`, the draft). Work moved off Orca to
  the user's direct sessions. Verification (cloud container, no torch):

  ```text
  $ PYTHONPATH=src:scripts python -m pytest -q tests/test_v9_d_confirm.py tests/test_v9_d_confirm_review.py tests/test_v9_d_confirm_rereview.py
  2 failed, 37 passed, 1 skipped   (both failures: ModuleNotFoundError torch; the skip needs runs/h7r)
  $ ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py src/hybrid/h7r_suite_seeds_v9c.py
  All checks passed!
  $ bash -n scripts/v9_d_confirm_run.sh
  (ok)
  ```

  The two torch tests, `tests/test_v9_d1.py` and `check_track_b_frozen.py` need the desktop (Codex review).

- 2026-12-07 claude: Codex fourth review BLOCK (`4fbd334`, on `9848347`): the two E1 majors are resolved; the
  runner's retry still accepted stray logs, another stage's logs and suite / E1 manifest files committed without
  their stage record. Fixed (draft §13.6): each local commit must add exactly one stage record, only that stage's
  outputs (suites: the two suites; READY e1-build: the E1 manifest) and its `<stage>-XXXXXXXX` log / manifest
  pairs directly under `stage-logs/`, all as new files; then the stage's `verify` must pass before the push.
  `RunnerRetryTest` covers 2 accepted, 1 verify failure and 10 refused cases (8 of the 10 fail on `9848347`);
  Codex's four fourth-review cases pass. Behaviour change: Codex's earlier
  `test_runner_retries_publication_of_a_stage_that_was_committed_locally` stubs every tool call to fail, so it now
  stops at the record's verify (allowing `scripts/v9_d_confirm.py` in its stub makes it pass). Contract
  regenerated, `approved` all false: experiment SHA `93573061bb16940ff3de49a14e6e6b9409917efeb0467501661e98380c9da35b`. Verification (cloud container, no torch):

  ```text
  $ PYTHONPATH=src:scripts python -m pytest -q tests/test_v9_d_confirm.py
  1 failed, 25 passed, 1 skipped, 10 subtests passed   (the failure: ModuleNotFoundError torch)
  $ (Codex's review / re-review files and the four fourth-review cases, local copies)
  all pass except the torch test and the stub test above
  $ ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py
  All checks passed!
  $ bash -n scripts/v9_d_confirm_run.sh
  (ok)
  ```

- 2026-12-07 claude: Codex fifth review BLOCK (`4115a3c`, on `64964a9`): two new majors, both fixed (draft
  §13.7). The runner fixes the local tip before checking, checks and pushes exactly that SHA (also in the normal
  stage push) and stops if the branch moved; a retried suites / READY e1-build record must carry its outputs as new
  files in the same commit, and `verify --stage e1-build` requires `manifest_path` to be the contract's path. Two
  new `RunnerRetryTest` cases fail on `64964a9`; Codex's review and re-review files pass here except the torch test.
  Contract regenerated, `approved` all false: experiment SHA `814dca299e2824887b4515685e8140f5fe2bb25490273b2433468575015dd29e`. Verification (cloud container, no torch):
  `tests/test_v9_d_confirm.py` 1 failed (torch), 27 passed, 1 skipped; ruff E,F clean; `bash -n` ok.

- 2026-12-07 claude: Codex sixth review BLOCK (`3a66314`, on `33a8f7e`): three majors. Reviews three to six all
  hit the record publication path, so it was redesigned rather than patched (draft §13.8): one commit checker
  (`check_record_commit`, read from the commit: added regular files only, one stage record, its required outputs,
  its log pairs) for the normal and the retry path; the retry verifies only while HEAD and the checkout are the
  fixed tip (checked before and after) and pushes that SHA; the normal path checks that the new commit's parent and
  tree are the verified ones before pushing it. verify now accepts only the tool's own ends: e1-build READY (contract
  path, regular file, manifest counts and batches equal to the record) or INVALID_INSUFFICIENT_E1P (all 10 batches,
  E1-P below 5, no manifest), suites at their output paths, prepare verdict None / IDENTITY_FAIL, unit a passing run.
  New `E1BuildRecordTest` and `RunnerRetryTest` cases. Contract regenerated, `approved` all false: experiment SHA
  `9d997183c4e2eeb7aecd561683eb17211ad09e73f374c6dc38317ad4d9f9e487`. Verification (cloud container, no torch), with Codex's review and re-review files as local copies:

  ```text
  $ PYTHONPATH=src:scripts python -m pytest -q tests/test_v9_d_confirm.py tests/test_v9_d_confirm_review.py tests/test_v9_d_confirm_rereview.py
  2 failed, 62 passed, 1 skipped, 21 subtests passed   (both failures: ModuleNotFoundError torch)
  $ ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py
  All checks passed!
  $ bash -n scripts/v9_d_confirm_run.sh
  (ok)
  ```

- 2026-12-07 claude: Codex seventh review BLOCK (`e5bfe37`, on `5d15cb2`): two majors about a concurrent git
  commit in the same checkout. By the user's decision only these and the negative-count minor were fixed (draft
  §13.9): the runner keeps the last checked SHA (`EXPECTED_HEAD`), starts each stage only at it and pushes a record
  commit only when its parent is it; after the retry push HEAD must still be the fixed tip. `e1_p_found` /
  `batches_used` must be non-negative ints. The hand-edited prepare JSON minor is accepted, not fixed (user
  decision). Codex's two seventh-review reproductions and the new `RunnerRetryTest` case fail on `5d15cb2` and pass
  now. Contract regenerated, `approved` all false: experiment SHA `8b0ad00d9a10c65148b8ed23db8ffab45eac6efad834083e1133cc7c644a939c`. Verification (cloud container, no torch),
  with Codex's review files as local copies: 2 failed (both torch), 65 passed, 1 skipped; ruff E,F clean; `bash -n` ok.

## Review
