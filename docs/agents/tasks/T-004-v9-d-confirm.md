# T-004: V9-D-CONFIRM-1 implementation (independent confirmation of V9-D1)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (implementation, before the user runs it; user decision 19:41 after both quota stops) / user (decision) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-004-v9-d-confirm` (branched from `agent/claude/T-003-d-arena-result` at `102c80e`, which carries the approved draft) |
| Status | done (`CONFIRMED`; desktop verify 9/9 exit 0; recomputation PASS; merged into `feat/v9`). Next: the user's decision on the V9-D1 freeze step |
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

- 2026-12-07 claude: Codex eighth review PASS (`2659b2c`, on `4443816`), with the carried-over prepare JSON minor
  accepted by the user's decision (draft §13.9). **User re-approval 2026-12-07 ("재승인 병합 ok")** of every stage
  (prepare, unit, equiv, suites, e1-build, arena-a, arena-b, e1-eval, judge) for experiment SHA
  `8b0ad00d9a10c65148b8ed23db8ffab45eac6efad834083e1133cc7c644a939c`. The contract was regenerated with
  `write-contract` (no `--unapproved`): the diff is the nine `approved` flags only, and `load_contract()` still gives
  the same experiment SHA (`approved` is outside it). Codex's review branch (review record and the two review test
  files) was merged into this branch, then the branch into `feat/v9`. The user runs
  `scripts/v9_d_confirm_run.sh` in the main checkout.

- 2026-12-08 claude: the user's run finished at judge (`5c0d7fd`, prepare `343c152`, about 17.5 h): **`CONFIRMED`**,
  P +4.27%p (one-sided lower +3.40%p), illegal 0 / 0, E1 gate PASS (rescue 18/18 vs 15/18, recall 12/12 vs 12/12,
  false veto 0 / 0, unsound 0), time ratio mean 1.039 / p95 1.016. Result written in
  `docs/h7r/v9/V9-D-CONFIRM-1-result.md` (the draft is pinned, so not edited). Checked here: all nine records carry
  the experiment SHA and contract file SHA, clean commits, each recorded commit is the previous stage's record
  commit; P and the E1 denominators agree across records. `verify` here: unit, suites, e1-build exit 0; the six
  stages that rehash `runs/h7r/V9-D-CONFIRM-1/` (not committed) need the desktop. Open: desktop `verify` of all
  nine stages and an independent recomputation of the judge from the game JSONL; then the user's decision on the
  V9-D1 engine-version freeze step (draft §11).

- 2026-12-08 claude: Antigravity's independent recomputation (`b57cf41`) is PASS with minors: per-suite results, P and
  its bootstrap bounds (own code and the repository helper), the E1 gate from both arms' raw rows, the time ratios
  and the section 7 verdict all match the records. Its minor (section 6.3 of the result said 2,400 pairs per
  contract; each contract has 1,200 pairs, 2,400 games) is fixed. Open: the user's desktop `verify` of all nine
  stages, then the merge into `feat/v9` with the user's OK.

- 2026-12-08 claude: the user ran `verify` for all nine stages in the main checkout: all exit 0. With the user's OK
  this branch is merged into `feat/v9` together with `agent/claude/T-003-closeout` and
  `agent/claude/T-005-perf-profile`.

## Review

### 2026-12-07 · codex · BLOCK (implementation 96eb942)

검토 범위 `102c80e..96eb942`, 구현 `d1f6ab9`. 고정 계약의 실험 SHA `fdffbb9514b4535b25410173f0cc2fa536e1f543dd020da3434ff87ff46ddc37`와 소스 38개를 확인했다. 재현 테스트는 `tests/test_v9_d_confirm_review.py`에 추가했다.

#### 발견

- **major** `scripts/v9_d_confirm.py:296`, `:719`, `:778`, `:1103` — 계약에는 제외 suite 이름과 계약 폴더만 들어 있고 실제 28개 입력의 파일 SHA는 없다. `suites`와 `verify`가 그때 디스크에서 `*.json`을 열거하므로, 계약 승인 뒤 폴더에 새 arm 계약 하나가 추가되면 같은 실험 SHA로 다른 제외 집합과 표본을 만들고 검증까지 통과할 수 있다. 추적하지 않는 파일도 이 경로에 들어온다. 계약에 승인된 경로와 파일 SHA를 고정하고 prepare·suites·verify에서 그 목록을 기준으로 검사할 것. `test_contract_pins_exact_suite_exclusion_files`가 현재 SHA 목록의 누락을 재현한다.
- **major** `scripts/v9_d_confirm.py:307`, `:411`, `:548`, `:588`, `:810` — 부모는 모델을 읽기 전에, worker는 첫 작업을 끝낸 뒤 환경을 잰다. CPU 확인에서 모델을 읽기 전 부모와 spawn worker의 digest는 일치했고, 실제 두 factory의 모델 로딩 전후 PyTorch intra-op 스레드 수는 8에서 1로 바뀌었다. 지금 digest는 실제 intra/inter-op 스레드 수를 읽지 않아 그 차이를 드러내지 않으며, worker 환경이 다를 때도 첫 작업을 이미 계산한다. 실행 조건을 양쪽에서 같은 순서로 설정하고 실제 스레드 수와 수치 플래그를 기록한 뒤 첫 계산 전에 대조할 것. 환경 변경 시 새 실험 SHA를 만드는 승인 필드도 §9.2대로 둘 것. `test_environment_digest_observes_effective_torch_threads`와 `test_worker_checks_environment_before_search`에서 재현했다.
- **major** `scripts/v9_d_confirm.py:483`, `:496`, `:1246`, `:1262` — 마지막 JSON 객체는 디스크에 기록됐지만 줄바꿈만 쓰기 전에 중단된 경우, 두 로더가 객체를 재개 행으로 인정한다. 다음 행을 붙이면 JSON 객체 두 개가 이어져 아레나 verify가 `Extra data`로 멈춘다. bound journal은 이어진 줄이 여전히 마지막이면 두 행을 함께 잘라낸다. append 전에 줄바꿈을 복구하거나 미완결 마지막 줄 전체를 재계산 대상으로 삼을 것. `test_bound_resume_handles_complete_json_without_a_final_newline`과 `test_arena_resume_handles_complete_json_without_a_final_newline`에서 재현했다.
- **major** `scripts/v9_d_confirm.py:1143`, `:1159`, `:1173` — screen·pool journal은 상위 입력 내용에 묶이지 않는다. 원천 대국 파일을 다시 만들었을 때 같은 game/ply 키의 국면이 달라져도, 기존 screen·pool 행의 binding과 키가 일치해 이전 국면을 새 manifest에 넣는다. 합성 재개에서 새 원천 이력 `[[7,8]]`이 이전 이력 `[[7,7]]`로 동결됐다. screen에는 원천 국면 입력, pool에는 선택된 screen 입력의 digest를 묶고 재사용 시 검증할 것. `test_e1_resume_cannot_use_screen_or_pool_for_a_changed_upstream_position`에서 재현했다.
- **major** `scripts/v9_d_confirm.py:1104`, `:1113`, `:1131`, `:1194` — E1 manifest를 발행하고 `e1-build.json`을 쓰기 전에 중단되면 재개할 때 `exists: never overwritten`으로 막힌다. `suites`가 suite 파일과 단계 기록을 따로 발행하는 경로에도 같은 중단 구간이 있다. Guard 검사 후, 이미 발행된 결과물이 검증된 재구성 결과와 일치할 때 단계 기록 발행을 완료할 수 있게 할 것. `test_e1_resume_after_manifest_published_but_before_record`에서 재현했다.
- **major** `scripts/v9_d_confirm.py:847`, `:865`, `:1359`, `:1371` — e1-eval verify는 binding의 일부만 기록과 대조하고 실험 SHA·manifest SHA·엔진 해시는 기록의 binding을 그대로 믿는다. 같은 arm에서 다른 실험의 binding과 JSONL이 함께 들어오면 통과한다. 원본의 `checked`가 증명된 CLEAR 수를 `UNSAFE`로 표시해도 `outcome=NO_VETO`, `unsound=[]`를 그대로 집계하면 gate가 PASS다. 계약과 해당 단계 기록에서 전체 binding을 재생성하고, manifest의 국면 class와 truth, 원본 결정으로 outcome·unsound를 다시 계산하거나 대조할 것. `test_e1_verify_rejects_a_self_consistent_binding_from_another_experiment`와 `test_e1_verify_does_not_accept_no_veto_on_a_proven_clear_unsafe_move`에서 재현했다.
- **major** `scripts/v9_d_confirm_run.sh:45`, `:77`, `:105` — 단계 기록을 로컬에 커밋한 직후 push가 실패하면, 같은 마지막 단계로 재실행해도 기록이 HEAD에 있다는 이유로 건너뛴다. 뒤따르는 단계가 없으면 원격에 기록이 없는 상태로 성공 종료한다. 재개 때 해당 로컬 기록이 원격에도 도달했는지 확인하고 누락된 push를 재시도한 뒤 진행·종료할 것. 임시 Git 원격을 쓴 `test_runner_retries_publication_of_a_stage_that_was_committed_locally`에서 재현했다.
- **minor** `scripts/v9_d_confirm.py:338`, `:984` — seed 파생 파일 SHA 불일치는 `_begin`의 소스 검사에서 예외로 종료된다. 계산은 열리지 않지만 §9.2 fixture가 명시한 `IDENTITY_FAIL` 기록과는 다르다. 실행 전 소스 검사 오류를 승인된 식별 실패 기록으로 남기는 조건을 정하거나, 기록 없이 중단되는 경우를 명시하고 fixture를 추가할 것.
- **minor** `scripts/v9_d_confirm.py:74`, `:230` — §9.2가 요구한 재사용 함수 목록이 계약 JSON에 없다. 구현은 factor와 E1 지표 방향을 공통 상수로 명시했다. `build_g0_manifest`는 승인된 `inputs.g0`를 넣고, `judge_equiv`는 현재 manifest의 키·ply 대조로 보강한다. `times_summary`, `e1_gate`, D 서술은 고정 규칙을 재사용하고, 아레나 통계·단계 경로는 새 코드가 계산한다. 이 분류와 각 함수의 공통 상수 또는 명시 입력을 계약에 남길 것.

#### 승인 항목 대조

- 정상 factory를 canonical 모델로 CPU에서 조립했다. 두 base 모두 400/800과 상속된 `V8_DEFAULTS` 설정, `root_vcf_table`을 읽는다. 후보 `root_vct2_check=False`와 상대 `True`, 후보 D의 K=4·솔버 예산·자식 수는 별도 대조에 들어간다. 교체 규칙은 `v9_d1.py:270`의 핀된 코드가 정한다. factor 7은 `make_side`와 경기 진입에서 첫 수 전에 거부되고, 대국 검증은 기록된 실제 조립값을 비교한다 (`scripts/v9_d_confirm.py:163`, `:529`, `:599`, `:674`). 같은 위치의 factory를 E1 평가도 쓴다 (`:831`). GPU factory는 실행하지 않았다.
- 다섯 pool 단계는 prepare의 worker 수와 현재 부모 환경 digest를 대조한다 (`scripts/v9_d_confirm.py:460`). 새 binding은 이전 SHA 행과 다른 arm 파일을 재개 시 거부한다 (`:500`, `:1143`, `:1335`). E1 control seed `20261274`는 `:1182`에서 인자로 전달한다. `build_e1_manifest_from_batches`는 순서대로 표본을 재구성하고 처음 E1-P ≥ 5에서 멈춘다 (`scripts/h7r_budget2.py:595`). e1-eval verify는 manifest와 국면 집합, 원본 행마다 세 run seed를 비교한다 (`:847`, `:1377`). 환경과 E1 재개·재검증의 남은 문제는 위 발견에 적었다.
- 조립·bootstrap·빈 suite·G0에 대한 이전 실패 시나리오를 확인했다. 확인 bootstrap `20261273`은 새 suite 요약과 judge에 전달된다 (`scripts/v9_d_confirm.py:98`, `:679`, `:909`). 점수화 쌍이 없는 suite는 bootstrap 전 `INVALID_NO_PAIRS`로 끝난다 (`:902`, `src/hybrid/h7r_eval.py:348`). G0는 키 중복과 게임별 ply 목록·총계를 확인한다 (`scripts/v9_d_confirm.py:554`, `:1455`). 정상 러너의 verify는 방금 발행한 단계 기록을 디스크에서 읽는다. 특히 arena verify는 `require_committed=False`로 현재 기록을 읽고 지난 suites 기록만 커밋을 요구한다 (`:1286`, `:1466`).
- §13.2의 두 변경은 타당하다. 이전 아레나의 1,200판씩이 가리키는 opening 파일은 이미 제외하는 `O1-v9-a/b` 두 개다. 이전 폴더의 `e1-eval.json`은 `arms`가 map이므로 `h7r_dev_suites.source`가 기대하는 opening arm 배열과 맞지 않는다. 자체 생성 suite 두 경로를 seed 충돌 검사에서 제외하면 해당 계약의 재검증에서만 자기 충돌을 막는다. `79a1e7c` 이후의 기존 seed 테스트 실패를 재현했다. 기존 registry는 자체 suite가 들어온 `bcf63ac`부터 202612061·202612062를 외부 seed로 다시 읽는다.

#### 실행 검증

- `python -m pytest -q tests/test_v9_d_confirm.py` — 19 passed, 49.01초. 이전 아레나 원본으로 prior judge 통계를 재현하는 테스트도 실행됐다.
- `python -m pytest -q tests/test_v9_d1.py` — 11 passed, 113.96초.
- `ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py src/hybrid/h7r_suite_seeds_v9c.py` 및 `bash -n scripts/v9_d_confirm_run.sh` — 통과.
- `python scripts/check_track_b_frozen.py` — PASS. fast5 CUDA runtime `7c727150922d`와 모델 체크섬을 확인했다.
- `python -m pytest -q tests/test_v9_d_arena.py -k test_seed_registry_is_sound` — 기존 실패 1건 재현.
- `python -m pytest -q tests/test_v9_d_confirm_review.py --tb=short` — 위 문제를 재현하는 테스트 10건이 예상대로 실패했다. `ruff check --select E,F --line-length 120 tests/test_v9_d_confirm_review.py`는 통과했다.
- `python scripts/agents_pinned.py --changed origin/feat/v9` — 이 분기가 상속한 확인 계약의 고정 파일 다섯 개로 종료 코드 1. 이번 리뷰의 작업 파일과 추가 테스트는 모두 `free`로 확인했다.
- 처음 확인할 때 T-001 프로파일이 실행 중이었다. 테스트는 파일별로 실행했고, GPU와 실제 계약 단계는 실행하지 않았다. CPU 조립과 spawn 환경 비교는 GPU를 숨긴 별도 프로세스에서 수행했다.

### 2026-12-07 · codex · BLOCK (re-review 93343f1)

`96eb942..93343f1`을 재검토했다. 이전 회귀 테스트 10개는 모두 통과했다. 수정된 계약은 실험 SHA `8a8dd2d1c087377fc955dd0f62aac21e823adb0f9580730c8087a06df91eb9a1`, 소스 38개, 커밋된 제외 파일 28개이며 승인 항목 9개는 모두 `false`다.

#### 발견

- **major** `scripts/v9_d_confirm.py:1485`, `:1519`, `scripts/h7r_budget2.py:805` — 평가기는 seed 순서대로 그 seed의 `pre`와 `played`에 필요한 truth를 추가한 뒤 분류한다. verify는 뒤 seed에서 얻은 truth까지 앞 seed에 적용한다. 실제 평가기를 호출하는 합성 케이스에서 첫 seed의 `POOL_MISS`가 두 번째 seed가 증명한 CLEAR 수 때문에 `BUDGET_AMBIGUITY`로 바뀌었다. 올바른 JSONL도 e1-eval 발행 뒤 verify에서 거부되어 러너가 judge 전에 멈추고, 재실행해도 기존 기록을 다시 거부한다. manifest truth에서 시작하고, seed 순서에 따라 해당 시점의 `pre`·`played` truth를 추가한 뒤 outcome과 unsound를 대조할 것. `test_e1_verification_uses_the_truths_available_at_each_seed`에서 재현했다. 이전 아레나의 보관된 양쪽 47개 행에서는 이 차이가 없었다.
- **major** `scripts/v9_d_confirm.py:1491`, `:1519`, `:1523` — verify에서 `truths_added`가 manifest truth를 덮어쓴다. 실제 평가기는 manifest에 이미 있는 수를 다시 계산하거나 `truths_added`에 넣지 않는다. 합성 E1-C 행에서 `VCT2_CLEAR`를 `PROVEN_LOSS`로 덮고 해당 `UNSAFE` 판정을 `VETO_ON_LOSS`로 적으면, false veto와 unsound가 모두 0인 gate `PASS`로 검증된다. 추가 truth의 키가 manifest와 겹치지 않고 seed별 `pre`·`played` 중 manifest에 없던 키와 정확히 같은지 검증할 것. `test_e1_verification_rejects_overwriting_a_manifest_truth`에서 재현했다.
- **major** `scripts/v9_d_confirm_run.sh:105` — 시작 시 origin보다 앞선 커밋이 하나라도 있으면 검증 전에 로컬 `feat/v9` 전체를 푸시한다. 임시 원격에서 미공개 소스 변경 뒤에 prepare 기록 커밋을 둔 결과, 재실행으로 두 커밋이 함께 올라갔다. 비강제 push는 원격의 갈라진 이력을 덮어쓰지 않지만, 원격 위에 쌓인 다른 사람의 로컬 커밋까지 공개한다. 재시도 전 원격 이후 커밋 전체가 해당 확인 계약의 검증 가능한 records-only 단계 커밋인지 검사하고, 기타 커밋이 있으면 푸시 전에 중단할 것. `test_runner_does_not_publish_unrelated_local_commits`에서 재현했다.

#### 이전 지적 대조

- M1 — 계약 작성 시 제외 파일의 경로와 SHA를 저장하고, prepare 항목 1b·suites·verify가 승인 목록을 사용한다 (`scripts/v9_d_confirm.py:322`, `:828`, `:881`, `:1058`). 28개 모두 현재 커밋과 SHA가 일치했다.
- M2 — `environment.epoch`는 실험 SHA에 포함되고, worker는 계산 전에 prepare의 digest와 대조한다 (`scripts/v9_d_confirm.py:335`, `:457`, `:495`, `:643`, `:691`, `:918`). 부모와 spawn worker 모두 실제 canonical 모델을 읽는 두 CPU factory로 확인했다. 양쪽 스레드 수는 로딩 전 `(8, 8)`, 환경 수집 시 `(1, 8)`, factory 조립 뒤 `(1, 8)`이었고 digest도 일치했다. 부모의 설정은 CLI 프로세스에 국한되며 prepare의 모델 로더도 intra-op 1을 쓴다. GPU 경로는 실행하지 않았다.
- M3 — bound loader와 arena가 append 전에 마지막 완전한 JSON 객체의 줄바꿈을 복구한다. 잘린 JSON은 기존 로더가 제거한다 (`scripts/v9_d_confirm.py:536`, `:566`, `:1371`). 두 회귀 테스트가 통과했다.
- M4 — screen은 원천 국면 digest, pool은 screen 행 digest를 비교한다 (`scripts/v9_d_confirm.py:592`, `:1281`, `:1295`). 두 batch 합성 재개에서 동일 cache는 재계산 없이 썼고, 두 번째 batch의 screen 입력이 달라지자 pool 재사용을 거부했다.
- M5 — 기존 E1 manifest 또는 suite의 JSON이 재구성 결과와 같으면 같은 파일을 두고 단계 기록을 완성한다. 다르면 예외를 내며 파일을 보존한다 (`scripts/v9_d_confirm.py:607`, `:1229`, `:1317`). 같은 clean HEAD에서 suite A만 발행된 재개와, 다른 내용의 suite A를 그대로 둔 채 중단하는 경로까지 합성 테스트했다.
- M6 — 이전 실험의 binding은 거부되고, manifest class와 각 seed의 outcome·unsound도 대조한다 (`scripts/v9_d_confirm.py:1505`, `:1518`). 이 재계산에서 확인한 두 major는 위에 적었다.
- M7 — 누락된 로컬 기록의 재시도는 이전 테스트를 통과했다 (`scripts/v9_d_confirm_run.sh:108`). 재시도 대상 범위의 major는 위에 적었다.
- 이전 minor 두 건 — `load_contract`의 소스 불일치 중단을 초안 §13.4에 명시했고 seed 변경 fixture가 식별 항목 4의 실패를 확인한다 (`tests/test_v9_d_confirm.py:435`). 계약의 `reuse`에는 공통 상수, 입력을 주입하는 함수, 새 구현 경계가 기록됐다 (`scripts/v9_d_confirm.py:115`, `:344`).

#### 검증 출력

공유 venv를 활성화하고 작업 트리의 pytest와 Ruff를 사용했다. 테스트는 파일별로 실행했다. 시작과 모델 조립 전 `pgrep`에는 점검 명령 자신 외 실행 중인 작업이 없었다. 실제 계약 단계는 실행하지 않았다.

```text
$ python -m pytest -q tests/test_v9_d_confirm_review.py
..........                                                               [100%]
=============================== warnings summary ===============================
tests/test_v9_d_confirm_review.py::test_environment_digest_observes_effective_torch_threads
  /home/tack/renju-h6/.venv/lib/python3.12/site-packages/torch/_subclasses/functional_tensor.py:368: UserWarning: Failed to initialize NumPy: No module named 'numpy' (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:84.)
    cpu = _conversion_method_template(device=torch.device("cpu"))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
10 passed, 1 warning in 1.53s
$ python -m pytest -q tests/test_v9_d_confirm.py
....................                                                     [100%]
=============================== warnings summary ===============================
tests/test_v9_d_confirm.py::AssemblyTest::test_factor_7_injected_into_the_normal_factory_path_is_refused_before_a_move
  /home/tack/renju-h6/.venv/lib/python3.12/site-packages/torch/_subclasses/functional_tensor.py:368: UserWarning: Failed to initialize NumPy: No module named 'numpy' (Triggered internally at /__w/pytorch/pytorch/torch/csrc/utils/tensor_numpy.cpp:84.)
    cpu = _conversion_method_template(device=torch.device("cpu"))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
20 passed, 1 warning in 49.31s
$ python -m pytest -q tests/test_v9_d1.py
...........                                                              [100%]
11 passed in 116.14s (0:01:56)
$ ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py tests/test_v9_d_confirm_review.py src/hybrid/h7r_suite_seeds_v9c.py
All checks passed!
$ bash -n scripts/v9_d_confirm_run.sh
$ python scripts/check_track_b_frozen.py
PASS  code                      56 files
PASS  engine                    256e5abe028c
PASS  runtime sources
PASS  runtime binding           fast4 bound
PASS  policy checkpoint         efee483284df
PASS  value checkpoint          a0fcccc401a8 + best.json 51fd3fa46233
PASS  e4-v1 candidate sources   5e359f421293
PASS  tb-v3 code                63 files
PASS  tb-v3 identity            TB-V3 Resolve d0ef0da6b8b9
PASS  tb-v3 promotion           canonical, promotion replay PASS
PASS  tb-v3 fast5 runtime       bound, runtime 7c727150922d (cuda)
PASS  canonical runtime         fast5, evidence PASS (G0 4,587,616 calls, G1 3201 moves, SER5_CERTIFIED, CPU cert PASS 200 games low +0.000; cuda 7c727150922d, cpu 669c79992529)
Track B frozen checks PASS
$ PYTHONPATH=src:scripts python -c "import v9_d_confirm as vc; print(vc.load_contract()[2])"
8a8dd2d1c087377fc955dd0f62aac21e823adb0f9580730c8087a06df91eb9a1
```

- 폴더 재탐색 없이 읽은 계약 SHA 목록 검증 결과는 `38 28 0`(소스, 제외 파일, 승인 수)이다.
- 메모리에서 승인 플래그만 바꾸면 실험 SHA가 같고, `environment.epoch`를 바꾸면 실험 SHA가 달라졌다.
- `python -m pytest -q runs/agents/codex/t004-rereview/test_resume_paths.py` — `2 passed in 4.98s`.
- `python -m pytest -q tests/test_v9_d_confirm_rereview.py --tb=short` — 신규 세 문제 재현, `3 failed in 0.26s`. 해당 파일의 `ruff check --select E,F --line-length 120`은 통과했다.
- `bash -n`은 출력 없이 종료 코드 0이었다. 원문 로그는 작업 트리의 `runs/agents/codex/t004-rereview/`에 있다.
- `python scripts/agents_pinned.py --changed origin/feat/v9` — 상속한 고정 파일 다섯 개로 종료 코드 1. 이번 리뷰 변경 파일 두 개는 `free`다.

### 2026-12-07 · codex · BLOCK (3차 리뷰, 원격 구현 93343f1)

`git fetch origin`과 `git ls-remote --heads origin refs/heads/agent/claude/T-004-v9-d-confirm`으로 확인한 원격 HEAD는
`93343f1b59736934245a28ff7a4a88fc9e6a3450`이다. `git merge --no-edit`는 `Already up to date.`로 종료했다.
기록 직전 다시 fetch했을 때도 원격은 2차 리뷰 대상 `93343f1`이었다. 수정본이 원격에 게시되면 새 커밋의 계약 SHA와
회귀를 검증할 수 있다. 현재 구현에서 아래 세 건을 다시 재현했다.

- **major** `scripts/v9_d_confirm.py:1491`, `:1520` — 첫 seed를 확인할 때 뒤 seed의 CLEAR truth까지 반영해,
  평가기가 정상적으로 기록한 `POOL_MISS`를 거부한다. manifest truth에서 시작하고 각 seed의 `pre`와
  `played`에 필요한 truth를 그 seed를 판정하기 직전에 추가할 것.
  `test_e1_verification_uses_the_truths_available_at_each_seed`에서 첫 seed 검증이 실패했다.
- **major** `scripts/v9_d_confirm.py:1491` — `truths_added`가 manifest의 CLEAR를 `PROVEN_LOSS`로 덮어쓰면
  E1-C의 UNSAFE 판정이 `VETO_ON_LOSS`로 통과한다. 추가 키와 manifest 키의 교집합을 거부하고, 추가 키가
  실제 `pre`·`played`에서 처음 필요한 키 집합과 일치하는지 확인할 것.
  `test_e1_verification_rejects_overwriting_a_manifest_truth`에서 검증이 예외를 내지 않았다.
- **major** `scripts/v9_d_confirm_run.sh:108` — 로컬 단계 기록보다 먼저 쌓인 미공개 소스 변경도 재시도 push로
  함께 게시된다. 원격 이후의 모든 커밋이 현재 확인 계약의 검증 가능한 단계 기록만 담는지 검사한 뒤 push할 것.
  `test_runner_does_not_publish_unrelated_local_commits`에서 임시 원격이 변경됐다.

#### 검증

- `python -m rt30.vcfcore.build --if-stale` (`src/`, 공유 venv) — `native VCF core up to date`.
- `python -m pytest -q tests/test_v9_d_confirm.py tests/test_v9_d_confirm_review.py tests/test_v9_d_confirm_rereview.py --tb=short`
  — 30 passed, 3 failed (48.53초). 실패는 위의 세 재현 테스트다.
- `ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py tests/test_v9_d_confirm_review.py tests/test_v9_d_confirm_rereview.py src/hybrid/h7r_suite_seeds_v9c.py`
  — 통과. `bash -n scripts/v9_d_confirm_run.sh` — 종료 코드 0.
- 데스크톱에 실행 중인 실험이 없음을 `pgrep`으로 확인했다. `python -m pytest -q tests/test_v9_d1.py`
  — 11 passed (107.66초). `python scripts/check_track_b_frozen.py` — PASS.
- `load_contract()`가 계산한 현재 실험 SHA는 `8a8dd2d1c087377fc955dd0f62aac21e823adb0f9580730c8087a06df91eb9a1`이다.
  소스 38개와 커밋된 제외 파일 28개의 SHA가 일치하고, 단계 승인 9개는 모두 `false`다.
- 리뷰 문서만 편집했다. pytest와 Ruff는 작업 트리의 설치본을 사용했다. GPU 사용과 실제 계약 단계 실행은 없었다.

### 2026-12-07 · codex · BLOCK (4차 리뷰, 구현 9848347)

fetch 및 ls-remote에서 Claude 브랜치의 HEAD `98483476ba98d2e211cab8fd33917b3e33582ccf`를 확인했다.
리뷰 브랜치의 병합 커밋은 `df2399a`다. E1 관련 두 건은 해결됐다. 러너는 무관한 소스 커밋을 차단하지만
단계 기록과 무관한 로그 및 별도 출력 커밋을 여전히 게시한다.

- **major** `scripts/v9_d_confirm_run.sh:39`, `:43`, `:57`, `:135` — `record_path`는
  `stage-logs/` 밑의 임의 `.log` 및 `.manifest.json`을 허용한다. Bash의 `case`에서 `*`는 `/`도
  포함하므로 `stage-logs/notes/draft.log`만 추가한 로컬 커밋도 다음 prepare 재시도 때 원격에 올라간다.
  실제로 prepare 커밋에 끼어든 arena-a 로그와, `suites.json` 또는 `e1-build.json`을 동반하지 않은
  suite·E1 manifest 단독 커밋도 게시됐다. 각 커밋에서 새 단계 JSON 하나를 식별하고 해당 단계의 정규
  파일 경로만 허용할 것. suite 두 개는 suites에서, E1 manifest는 READY e1-build에서만 허용하고,
  로그는 `stage-logs/` 직하에 같은 단계 접두사가 있는 로그와 대응 manifest 쌍으로 제한할 것.
  단계 기록의 실험 SHA와 승인 커밋을 대조하고, Git에서 변경 목록을 읽지 못하면 push 전에 중단할 것.

#### 이전 지적 대조

- `scripts/v9_d_confirm.py:1485`의 `recompute_row`는 manifest truth에서 시작하고 각 seed의 `pre`와
  `played`에 필요한 truth만 해당 seed의 판정 직전에 추가한다. `check_e1_rows`가 seed 순서를 manifest와
  대조한다. `pre`는 첫 검사 수 또는 검사가 없을 때의 착수이며, manifest와 겹치는 키, 사용되지 않는
  키, 빠진 키, `computed_in_eval=True` 표시가 없는 truth는 거부한다. 집계는 평가기와 같은 최종 truth
  합집합으로 계산한다. 합성 평가기의 후속 seed CLEAR와 보관된 V9-D-ARENA-1 양쪽 47행(282회 run,
  추가 truth 20개)에서 재계산 결과가 원본과 일치했다.
- `scripts/v9_d_confirm_run.sh:52`는 원격 이후 커밋의 부모 수와 변경 유형을 검사한다. 소스가 섞인
  커밋은 이전 회귀 테스트에서 차단됐다. prepare, suites(두 suite 파일), READY e1-build(E1 manifest)의
  파일 구성과 단계별 로그·manifest 쌍을 모사한 커밋 열은 임시 원격에 게시됐다. 새 실패는 위 허용 경로 검사에서 확인했다.

#### 재현 테스트

아래 테스트는 기존 `RunnerRetryTest`의 임시 체크아웃·원격과 Python 대역을 사용한다. `9848347`에서는
네 입력 모두 원격 HEAD가 바뀌어 실패한다. 같은 경로의 정상 기록 묶음을 넣은 대조 테스트 1개는 통과했다.

```python
import pytest

import tests.test_v9_d_confirm as fixtures

docs = fixtures.vc.D
prepare = fixtures.RunnerRetryTest.PREP


@pytest.mark.parametrize("commits", [
    [{f"{docs}/stage-logs/notes/draft.log": "local notes\n"}, prepare],
    [{**prepare, f"{docs}/stage-logs/arena-a-Ab12Cd34.log": "local arena log\n"}],
    [{"docs/h7r/suites/O1-v9c-a.json": "{}\n"}, prepare],
    [{f"{docs}/e1_v9d1c_manifest.json": "{}\n"}, prepare],
])
def test_retry_leaves_unrelated_local_files_unpublished(commits):
    base, _, published = fixtures.RunnerRetryTest()._run(commits)
    assert published == base
```

#### 검증

- 공유 venv에서 `python -m rt30.vcfcore.build --if-stale` (`src/`) — `native VCF core up to date`.
- 데스크톱 실험 프로세스가 없음을 확인하고 pytest를 파일별로 실행했다.
  `python -m pytest -q tests/test_v9_d_confirm.py` — 27 passed,
  `python -m pytest -q tests/test_v9_d_confirm_review.py` — 10 passed,
  `python -m pytest -q tests/test_v9_d_confirm_rereview.py` — 3 passed,
  `python -m pytest -q tests/test_v9_d1.py` — 11 passed (106.74초).
  처음 두 파일에서 공유 venv의 NumPy 부재에 대한 PyTorch 경고가 한 건씩 발생했다.
- `python scripts/check_track_b_frozen.py` — PASS.
- `ruff check --select E,F --line-length 120 scripts/v9_d_confirm.py tests/test_v9_d_confirm.py tests/test_v9_d_confirm_review.py tests/test_v9_d_confirm_rereview.py src/hybrid/h7r_suite_seeds_v9c.py`
  — 통과. `bash -n scripts/v9_d_confirm_run.sh` — 종료 코드 0.
- `load_contract()`가 계산한 실험 SHA는
  `b01570ef063a1f58c4abbaa51d23074eb1be6e8b3008b9dba64d108bd52ddcbc`다.
  현재 소스 38개와 커밋된 제외 파일 28개의 SHA가 일치하고, 단계 승인 9개는 모두 `false`다.
- `python -m pytest -q runs/agents/codex/t004-review4/test_retry_records.py --tb=short` — 1 passed, 4 failed.
  위 재현 테스트와 정상 게시 대조 테스트다. pytest와 Ruff는 작업 트리의 설치본을 사용했다.
- 리뷰 변경은 이 문서의 Review 절이다. GPU와 실제 계약 단계는 실행하지 않았다.

### 2026-12-07 · codex · BLOCK (5차 리뷰, 구현 64964a9)

`git fetch origin`과 `git ls-remote --heads`에서 `64964a94b542dc96a9a57eed8651f2f8c4edfe80`을 확인했다.
리뷰 브랜치의 병합 커밋은 `e0fdd6f`다. 4차 재현 4건은 모두 해결됐다. 재시도 push에서 새 major 두 건을 재현했다.

#### 발견

- **major** `scripts/v9_d_confirm_run.sh:46`, `:79`, `:153`, `:156` — `rev-list`에서 검사할 커밋 목록을
  정한 뒤 `git push`에서 로컬 브랜치 이름을 다시 해석한다. 임시 체크아웃에서 보류 중인 prepare 기록이
  실제 `verify`를 통과한 직후 `src/local-notes`를 별도 커밋하자, 검사 목록에 없던 커밋도 임시 원격에
  게시됐다. 검사 시작 전에 로컬 tip SHA를 고정하고 그 SHA까지의 목록을 검증할 것. 푸시에도 고정 SHA를
  명시하고 브랜치가 움직였으면 후속 단계 실행을 중단할 것.
  `test_retry_does_not_publish_a_commit_added_while_verifying`에서 재현했다.
- **major** `scripts/v9_d_confirm_run.sh:59`, `:63`, `:79`, `scripts/v9_d_confirm.py:1622`, `:1443` — READY
  e1-build의 manifest 경로를 허용 목록에 넣지만 그 커밋에 실제 추가됐는지는 검사하지 않는다. `verify`는
  기록의 `manifest_path`에서 작업 트리 파일을 읽고 해시가 맞으면 통과한다. READY 기록만 커밋하고
  manifest를 정규 경로나 별도 경로에 미추적 파일로 남긴 두 경우 모두 기록만 원격에 게시됐다. 이후
  `e1-eval`은 정규 경로에 커밋된 manifest를 요구하므로 멈춘다. 재시도에서 READY 커밋에 정규 manifest가
  새 일반 파일로 들어 있어야 하며, `verify`에서도 `manifest_path`와 계약 경로가 일치해야 한다. suites의
  두 정규 출력도 해당 커밋의 필수 추가 파일로 검사할 것.
  `test_retry_does_not_publish_ready_e1_with_only_an_untracked_manifest`의 `canonical`과 `alternate`에서 재현했다.

#### 이전 지적 대조

- 4차 재현 4건을 `tests/test_v9_d_confirm_rereview.py`에 추가했다. 중첩 로그, 다른 단계 로그, 기록과
  별도로 커밋한 suite 및 E1 manifest는 모두 게시가 차단됐다. 본문 변경과 두 단계 기록의 동시 추가도
  기존 테스트에서 차단됐다.
- GNU `mktemp`로 만든 `<stage>-XXXXXXXX.log`와 대응 manifest를 쓴 정상 커밋 형식은 prepare부터 judge까지
  9개 모두 통과했다. suites의 두 출력과 READY e1-build의 manifest를 넣었다. manifest 없는
  `INVALID_INSUFFICIENT_E1P`까지의 5개 커밋도 통과했다. 이 두 검사는 임시 원격에서 `verify`를 대역으로
  바꿔 파일 구성을 확인했다. 새 실패 테스트는 실제 `verify` 함수와 합성 기록을 사용했다.
- push 전 `verify`는 의도된 변경이다. 기존 `test_runner_retries_publication_of_a_stage_that_was_committed_locally`의
  Python 대역이 새 호출을 종료 코드 99로 거부하는 것을 확인했고 `scripts/v9_d_confirm.py) exit 0 ;;`를 추가했다.
  재시도 시 `runs/`에서 G0 manifest가 사라진 prepare는 실제 `verify`에서 실패하고 원격은 그대로였다.
  equiv, 두 arena, e1-eval, judge도 해당 원본이 누락되거나 해시가 달라지면 재검증에서 멈춘다.

#### 검증

- 공유 venv에서 `python -m rt30.vcfcore.build --if-stale` (`src/`) — `native VCF core up to date`.
- 데스크톱의 실험 프로세스가 없음을 확인하고 테스트를 파일별로 실행했다. 공유 venv에 작업 트리의
  pytest와 Ruff 설치본을 연결했다. GPU와 실제 계약 단계는 실행하지 않았다.
- `python -m pytest -q tests/test_v9_d_confirm.py` — 27 passed (48.01초).
- `python -m pytest -q tests/test_v9_d_confirm_review.py` — 10 passed (1.17초).
- `python -m pytest -q tests/test_v9_d_confirm_rereview.py --tb=short` — 8 passed, 3 failed (1.08초).
  실패 3개는 위 두 major의 재현이다.
- `python -m pytest -q tests/test_v9_d1.py` — 11 passed (106.74초).
- `python scripts/check_track_b_frozen.py` — `Track B frozen checks PASS`.
- `ruff check --select E,F --line-length 120` (`scripts/v9_d_confirm.py`, `src/hybrid/h7r_suite_seeds_v9c.py`,
  위 확인용 Python 테스트 3개) — 통과. `bash -n scripts/v9_d_confirm_run.sh`와 `git diff --check` — 종료 코드 0.
- `load_contract()`의 실험 SHA는 `93573061bb16940ff3de49a14e6e6b9409917efeb0467501661e98380c9da35b`다.
  소스 38개와 제외 파일 28개의 SHA가 일치했고 단계 승인 9개는 모두 `false`였다.
- `python scripts/agents_pinned.py --changed HEAD`와 Claude 리뷰 대상 기준 검사에서 이 Review 절과 Codex의
  테스트 두 파일이 모두 `free`였다. `origin/feat/v9` 기준에는 병합으로 상속한 고정 파일 다섯 개가 표시됐다.

### 2026-12-07 · codex · BLOCK (6차 리뷰, 구현 33a8f7e)

`git fetch origin`과 `git ls-remote --heads`에서 `33a8f7e2d76afa19f5173c138341dbbc01ca6d07`를 확인했다.
리뷰 브랜치의 병합 커밋은 `32ccd84`다. 5차 재현 3건은 모두 통과했다.

#### 발견

- **major** `scripts/v9_d_confirm_run.sh:85`, `:128–131`, `:164–169` — 재시도가 고정 tip의 변경 파일
  목록을 읽고도 `verify`에는 현재 작업 트리를 넘긴다. G0 manifest가 빠진 prepare 커밋을 검사하는 도중
  prepare를 유효한 `IDENTITY_FAIL` 기록으로 amend하자, 교체본을 검증하고 원래의 잘못된 커밋을 게시했다.
  HEAD 이동 감지는 push 뒤에 실행됐다. 정상 경로에서도 `post-commit` 직후 별도 로컬 커밋이 생기면
  `rev-parse HEAD`가 그 커밋의 SHA를 잡아 함께 게시했다. 재시도는 검증이 고정 tip의 파일을 읽도록 하고
  push 전에 브랜치와 작업 트리가 바뀌었는지 확인할 것. 정상 경로는 커밋 전 부모 SHA와 검증된 인덱스
  트리를 잡고, push할 커밋의 부모와 트리가 일치하는지 확인할 것.
  `test_retry_cannot_verify_a_replacement_record_then_push_the_original`과
  `test_normal_push_does_not_publish_a_commit_added_after_the_stage_commit`에서 재현했다.
- **major** `scripts/v9_d_confirm_run.sh:69`, `scripts/v9_d_confirm.py:898–901`, `:1622–1625` —
  READY e1-build의 정규 manifest 경로에 로컬 미추적 파일을 가리키는 심볼릭 링크(mode `120000`)를
  커밋하면 변경 유형 `A`와 파일 해시 검증을 통과한다. 원격에는 링크만 남는다. suites의 두 정규 경로에
  빈 JSON을 커밋하고 `rec['suites']`가 로컬 미추적 suite를 가리키게 해도 verify가 그 로컬 파일을
  읽고 통과한다. 다음 arena는 그 경로가 커밋돼 있어야 하므로 막힌다. 커밋 트리에서 정규 산출물의
  일반 파일 모드를 검사하고 suites 검증에서 각 `meta['path']`를 해당 suite의 정규 경로에 묶을 것.
  `test_retry_rejects_a_committed_e1_manifest_symlink`과
  `test_retry_checks_the_committed_suite_outputs_instead_of_alternate_paths`에서 재현했다.
- **major** `scripts/v9_d_confirm.py:1621`, `scripts/v9_d_confirm_run.sh:64`, `:188–190` —
  `READY` 이외의 e1-build 기록은 stamp만 대조한다. `status=READYY`나 1개 묶음만 처리한
  `INVALID_INSUFFICIENT_E1P`도 재시도로 게시되며, 러너는 10개 묶음을 모두 확인한 것처럼 성공 종료한다.
  e1-build의 상태를 `READY`와 `INVALID_INSUFFICIENT_E1P`로 제한할 것. 후자는 verdict 일치,
  계약의 전체 묶음 처리, E1-P 5 미만, manifest 경로와 SHA가 비어 있음을 대조할 것.
  `test_retry_only_accepts_valid_terminal_e1_without_manifest`에서 두 오류와 정상 종료를 대조했다.

#### 5차 지적 대조 및 실행 검증

- 재시도는 `git pull --ff-only` 뒤에 tip을 고정하고 SHA를 push refspec에 넣는다. 5차 재현에서 verify
  직후 추가된 커밋은 게시되지 않았고 러너는 중단했다. READY e1-build에서 정규 manifest가 미추적일 때와
  별도 경로에만 있을 때 모두 게시를 거부했다. 정규 manifest를 커밋했어도 기록의 `manifest_path`가 별도
  경로를 가리키면 실제 `verify`에서 거부했다. suites의 출력 하나가 커밋에 빠진 경우도 거부했다.
- 임시 저장소에서 단계 실행과 일부 verify를 대역으로 바꾸고 실제 Bash 러너, Git, 로그 복사·staging
  검사를 사용했다. 정상 9단계, READY e1-build push 실패 후 재시도, 원격이 suites까지 앞선 경우가
  모두 judge까지 완료됐다. 브랜치가 갈라진 경우는 fast-forward에서 중단됐다. 별도 합성 기록에서 실제
  e1-build `verify`가 manifest 없는 정상 `INVALID_INSUFFICIENT_E1P`를 허용했고 러너도 거기서 종료했다.
- 실험 SHA `814dca299e2824887b4515685e8140f5fe2bb25490273b2433468575015dd29e`. 고정 소스 38개와
  suite 제외 파일 28개의 SHA를 검토 커밋과 작업 트리에서 각각 대조했다. 승인 9개는 모두 `false`다.
- 데스크톱 실험 프로세스가 없음을 확인하고 공유 venv와 작업 트리의 pytest·Ruff를 사용했다.
  `python -m rt30.vcfcore.build --if-stale` (`src/`) — `native VCF core up to date`.
- `python -m pytest -q tests/test_v9_d_confirm.py` — 29 passed, 10 subtests passed.
  `python -m pytest -q tests/test_v9_d_confirm_review.py` — 10 passed. 두 파일 모두 공유 venv에서
  NumPy를 찾지 못한다는 PyTorch 경고가 1건씩 있었다.
- `python -m pytest -q tests/test_v9_d_confirm_rereview.py --tb=short` — 기존 11개 통과.
  회귀와 대조 테스트를 추가한 뒤 17 passed, 6 failed. 실패 6개가 위 지적을 재현했다.
- `python -m pytest -q tests/test_v9_d1.py` — 11 passed. `python scripts/check_track_b_frozen.py` — PASS.
- `ruff check --select E,F --line-length 120` (`scripts/v9_d_confirm.py`, `src/hybrid/h7r_suite_seeds_v9c.py`,
  위 확인용 Python 테스트 3개) — 통과. `bash -n scripts/v9_d_confirm_run.sh`, `git diff --check` — 종료 코드 0.
- Review 절과 `tests/test_v9_d_confirm_rereview.py`를 리뷰 브랜치에 기록했다. GPU와 실제 계약 단계는 실행하지 않았다.

### 2026-12-07 · codex · BLOCK (7차 리뷰, 구현 5d15cb2)

Claude 브랜치의 원격 HEAD가 `5d15cb242ac67b82507353b5e505f038d896e23e`임을 확인하고
`430e480`으로 리뷰 브랜치에 병합했다. 6차 재현 6건과 이전 회귀는 모두 통과했다. 단독 실행의 모의 흐름도
통과했다. 같은 체크아웃에서 다른 작업이 정상적인 Git 커밋을 만들면, 러너가 그 커밋을 함께 게시하는 두 상황을 재현했다.

#### 정상 기록에서 발생할 수 있는 동시 작업 결함

- **major** `scripts/v9_d_confirm_run.sh:145`, `:165–175` — 단계 검증 이후 별도 터미널에서
  `src/local-notes`를 커밋하면, 러너는 뒤늦게 읽은 HEAD를 부모로 삼는다. 기록 커밋 자체의 변경은 정상이라
  부모·트리 대조와 `check_record_commit`이 통과하고, 원격에는 prepare와 그 앞의 무관한 커밋이 모두 게시된다.
  `test_normal_push_does_not_adopt_a_new_parent_after_verify`에서 재현했다. 시작 시 확인한 HEAD를
  단계의 예상 부모로 전달하고 검증·커밋 전후 그 값에 묶을 것. push할 SHA의 부모가 예상대로인지 확인할 것.
- **major** `scripts/v9_d_confirm_run.sh:118–121`, `:207–215` — 실패한 prepare push를 재시도하는 동안
  별도 커밋이 생기면, 재시도 push 자체는 확인한 prepare SHA만 게시한다. 그러나 push가 끝난 뒤 HEAD를
  재확인하지 않아 unit이 새 로컬 HEAD 위에 기록되고, 다음 push에서 무관한 커밋까지 게시된다.
  `test_retry_stops_when_head_moves_during_the_push`에서 재현했다. 재시도 push 직후에도
  `at_commit "$tip"`을 확인하고, 이후 단계의 부모를 마지막으로 확인한 SHA에 계속 묶을 것.
  두 재현의 훅과 대역은 임시 저장소에서 별도 Git 커밋의 타이밍을 고정했다. 생성된 단계 기록은 수정하지 않았다.

#### 합성 기록 또는 수동 변경에서만 확인한 결함

- **minor** `scripts/v9_d_confirm_run.sh:145–169` — verify 직후 prepare JSON의 verdict를 수동으로
  `UNKNOWN`으로 바꾸면, 러너가 바뀐 JSON을 stage한 뒤 그 트리를 그대로 게시한다. 현재 대조는 인덱스와
  커밋 트리가 같은지만 확인한다. 실제 verify가 검사한 파일 바이트와 게시 후보를 묶을 것. 예를 들어 후보
  커밋의 트리에서 단계 기록과 정규 출력을 읽어 verify한 뒤 그 SHA로 push할 수 있다.
- **minor** `scripts/v9_d_confirm.py:1600–1601`, `:1619–1620` — 수동으로 만든 10묶음 INVALID 기록에
  `e1_p_found=-1`을 넣으면 실제 verify가 승인하고 러너가 종료 기록으로 게시한다. 정상 산출기의 개수는
  음수가 될 수 없다. 일반 정수 여부와 `0 <= found < E1_MIN_E1P`를 검사할 것.

#### 재설계 대조

- 정상 경로와 재시도 모두 `check_record_commit`을 사용한다. 커밋의 변경에서 부모 하나, 추가 전용,
  mode `100644`, 단계 JSON 하나, 해당 단계의 필수 출력과 같은 단계의 직하 로그 쌍을 검사한다.
  READY 상태도 커밋의 JSON에서 읽는다. 중첩·다른 단계 로그, 단독 출력, 누락 출력과 symlink는 차단됐다.
- 재시도는 고정한 tip을 `at_commit`으로 verify 전후 대조하고 그 SHA만 push한다. 이전 검증 중 amend와
  새 커밋 재현은 차단됐다. 정상 경로의 post-commit 후속 커밋 재현도 차단됐다. 위 두 major는 그 검사
  범위 밖에서 새 부모를 받아들일 때 생긴다.
- suites의 기록 경로는 정규 경로에 고정됐다. READY e1-build는 정규 manifest의 해시·배치·클래스 수를
  확인하고, INVALID는 상태·verdict·10묶음·manifest 부재를 확인한다. 두 경우 prepare의 worker와
  환경값을 대조한다. prepare는 허용 verdict와 identity 일치를, unit은 양수 실행 수와 무실패를 요구한다.
- 임시 체크아웃·원격에서 Bash 러너, Git, 로그 복사 및 staging 도구를 사용했다. Python 단계 실행을
  대역으로 바꾼 정상 9단계, e1-build push 실패 후 재시도, 원격이 suites까지 앞선 경우는 모두 judge에
  도달했다. `IDENTITY_FAIL`, `G0_FAIL`, `INVALID_INSUFFICIENT_E1P`는 각 단계에서 성공 종료했고
  후속 기록이 생기지 않았다. 일부 입력은 별도로 실제 verify 함수로 대조했다.

#### 검증

- 데스크톱에 실행 중인 실험 프로세스가 없음을 확인했다. 공유 venv와 작업 트리에 설치된 pytest·Ruff를
  사용했다. `python -m rt30.vcfcore.build --if-stale` (`src/`) — `native VCF core up to date`.
- `python -m pytest -q tests/test_v9_d_confirm.py` — 32 passed, 21 subtests passed.
  `python -m pytest -q tests/test_v9_d_confirm_review.py` — 10 passed.
  두 파일에서 PyTorch가 NumPy를 찾지 못한다는 경고가 각각 1건 발생했다.
- `python -m pytest -q tests/test_v9_d_confirm_rereview.py` — 기존 23 passed, 신규 2 failed.
  실패 2건은 위 major의 회귀 테스트다. 이 Review 절과 함께 리뷰 브랜치에 기록했다.
- `python -m pytest -q runs/agents/codex/t004-review7/test_terminal_paths.py --tb=short` — 6 passed, 2 failed.
  종료 흐름 3건과 prepare·unit의 잘못된 기록 거부 3건이 통과했다. 실패 2건은 위 minor의 재현이다.
- `python -m pytest -q tests/test_v9_d1.py` — 11 passed.
  `python scripts/check_track_b_frozen.py` — `Track B frozen checks PASS`.
- `ruff check --select E,F --line-length 120` (구현과 리뷰에서 바뀐 Python 파일 5개) — 통과.
  `bash -n scripts/v9_d_confirm_run.sh`와 `git diff --check` — 종료 코드 0.
- `load_contract()`가 반환한 실험 SHA는
  `9d997183c4e2eeb7aecd561683eb17211ad09e73f374c6dc38317ad4d9f9e487`이다. 고정 소스 38개와 suite
  제외 파일 28개의 SHA-256을 리뷰 대상 커밋과 작업 트리에서 각각 대조했다. 단계 승인 9개는 모두 `false`다.
- GPU 사용과 실제 계약 단계 실행은 없었다.

### 2026-12-07 · codex · PASS (8차 최종 확인, 구현 4443816)

원격 HEAD `4443816690756a77587e7e18b39c544cce22d2d9`를 확인하고 리뷰 브랜치에 `69b7ef8`로 병합했다.
사용자 결정에 따라 7차의 major 2건과 음수 개수 minor 1건, 그리고 정상 러너 흐름을 확인했다.

- `scripts/v9_d_confirm_run.sh:135`, `:169` — 마지막으로 확인한 `EXPECTED_HEAD`를 단계 시작과 기록
  커밋의 부모에 적용한다. 검증 직후 별도 커밋이 생기는 7차 재현에서 러너가 멈추고 원격 HEAD가 그대로였다.
- `scripts/v9_d_confirm_run.sh:110`, `:122`, `:123`, `:182` — 재시도 push 직후 고정 tip과 작업 트리를
  대조한다. push 도중 별도 커밋이 생기는 7차 재현에서 검증한 prepare만 게시했고 unit을 실행하기 전에
  멈췄다. 정상 단계에서는 게시 직후 확인한 기록 커밋으로 `EXPECTED_HEAD`를 갱신한다.
- `scripts/v9_d_confirm.py:1601` — `batches_used`와 `e1_p_found`가 음이 아닌 정수인지 검사하고 bool을
  거부한다. 합성 기록의 `e1_p_found=-1`을 실제 verify가 거부했고 해당 기록은 게시되지 않았다.
- 임시 체크아웃과 임시 원격에서 단계 실행을 대역으로 바꾸고 Bash 러너와 Git을 실행했다. 정상 9단계,
  e1-build push 실패 뒤 재시도, 원격이 suites까지 앞선 경우가 모두 judge까지 완료됐다.
  `IDENTITY_FAIL`, `G0_FAIL`, `INVALID_INSUFFICIENT_E1P`는 각각 해당 기록을 게시하고 후속 단계 없이
  성공 종료했다.
- **minor (7차에서 이월)** `scripts/v9_d_confirm_run.sh:150`, `:165` — verify 직후 prepare JSON을 손으로
  바꾸면 수정된 바이트가 게시될 수 있다. 게시할 후보 트리의 바이트를 검증하면 이 경우도 막을 수 있다.
  실행 중 수동 변경에 해당하므로 사용자 결정에 따라 PASS 판정에 영향을 주지 않는다.

#### 검증

- `load_contract()`의 실험 SHA는 `8b0ad00d9a10c65148b8ed23db8ffab45eac6efad834083e1133cc7c644a939c`다.
  고정 소스 38개와 suite 제외 파일 28개의 SHA-256이 구현 커밋과 작업 트리 모두에서 일치했다.
  단계 승인 9개는 모두 `false`다.
- 공유 venv에서 `python -m rt30.vcfcore.build --if-stale` (`src/`) — `native VCF core up to date`.
  pytest와 Ruff는 리뷰 작업 트리의 설치본을 사용했다.
- `python -m pytest -q tests/test_v9_d_confirm.py tests/test_v9_d_confirm_review.py tests/test_v9_d_confirm_rereview.py`
  — 68 passed, 23 subtests passed. 공유 venv에 NumPy가 없다는 PyTorch 경고 1건이 있었다.
- `python -m pytest -q tests/test_v9_d1.py` — 11 passed.
- 7차 재현 2건, 음수 거부, 정상·재시도·원격 선행 및 조기 종료 3종을 선별해 다시 실행했다 — 9 passed.
- `python scripts/check_track_b_frozen.py` — `Track B frozen checks PASS`.
  `ruff check --select E,F --line-length 120` (바뀐 Python 파일 5개), `bash -n scripts/v9_d_confirm_run.sh`,
  `git diff --check` — 통과.
- 이번 리뷰의 편집은 이 Review 절에 한정했다. GPU 사용과 실제 계약 단계 실행은 없었다.

### 2026-12-08 · antigravity · PASS with minors (independent recomputation, records 5c0d7fd)

#### 판정 요약

`PASS with minors` — `/home/tack/renju-h6/runs/h7r/V9-D-CONFIRM-1/`의 원본 JSONL·manifest(읽기 전용)에서 계약·초안 명세만으로 독립 재검산 스크립트(`runs/agents/antigravity/t004/recompute.py`, git-ignored)를 작성해 5개 항목을 모두 다시 계산한 결과, 커밋된 기록(`judge.json`, `arena-a.json`, `arena-b.json`, `e1-eval.json`, `equiv.json`, `5c0d7fd`)과 **전 항목이 정확히 일치**하며 판정 **`CONFIRMED`**도 초안 §7 순서대로 재현된다. 커밋 기록과 판정에는 문제가 없고, 서술 문서 `docs/h7r/v9/V9-D-CONFIRM-1-result.md`의 §6.3 합산 쌍 수 표기에 사소한 오기(`minor`) 1건만 발견됐다.

#### 원본 파일 무결성 (SHA-256 대조)

원본·입력 9개 파일(`arena-a.jsonl`, `arena-b.jsonl`, `e1-v9_d1.jsonl`, `e1-tb_v3.jsonl`, `e1_v9d1c_manifest.json`, `equiv.jsonl`, `g0-manifest.json`, `O1-v9c-a.json`, `O1-v9c-b.json`)의 SHA-256이 커밋된 단계 기록과 모두 일치했다. 두 아레나 파일은 각각 고유 `key` 1,200판(600쌍, 600개 고유 `class_id`, 중도 종료 0, 단일 `env_digest`·`signature`)이며 `h7r_eval.pair_table`의 전 수 합법성·승패 재생 검증도 오류 없이 통과했다.

#### 재검산 vs 기록 대조표

##### 1. Suite별 아레나 결과

| 항목 | O1-v9c-a (재검산) | O1-v9c-a (기록) | O1-v9c-b (재검산) | O1-v9c-b (기록) | 일치 |
|---|---:|---:|---:|---:|---|
| 쌍 (고유 class) | 600 (600) | 600 (600) | 600 (600) | 600 (600) | ✅ |
| V9-D1 승–무–패 | 628–45–527 | 628–45–527 | 629–46–525 | 629–46–525 | ✅ |
| 반칙 (V9-D1 / 상대 쌍) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | ✅ |
| score (정확 분수) | 1301/2400 (0.542083) | 0.54208 | 163/300 (0.543333) | 0.54333 | ✅ |
| P (정확 분수) | +101/2400 (+0.042083) | +0.04208 | +13/300 (+0.043333) | +0.04333 | ✅ |
| 색별 점수 (흑 / 백) | 0.53667 / 0.54750 | 0.53667 / 0.5475 | 0.57333 / 0.51333 | 0.57333 / 0.51333 | ✅ |
| 평균 길이 / `pair_sd`(모표준편차) | 42.79 / 0.15069 | 42.79 / 0.15069 | 43.17 / 0.16072 | 43.17 / 0.16072 | ✅ |
| move_split / score_split (+/−) | 225 / 73 (+66/−7) | 225 / 73 (+66/−7) | 243 / 80 (+70/−10) | 243 / 80 (+70/−10) | ✅ |

##### 2. 양 Suite 합산 P 및 층화 Percentile Bootstrap (`B=20,000`, `seed=20261273`, 오프닝 쌍 단위, 50:50)

| 항목 | 독립 재표집 코드 | 저장소 helper (`h7r_p1.stratified_bounds`) | `judge.json` 기록 | 일치 |
|---|---:|---:|---:|---|
| P 점추정 (정확 분수 `41/960`) | `0.04270833` (`0.042708`) | `0.042708` | `0.042708` | ✅ |
| 단측 하한 (α=0.025) | `0.033958` (`0.03396`) | `0.03396` | `0.03396` | ✅ |
| 단측 상한 (1−α=0.975) | `0.051667` (`0.05167`) | `0.05167` | `0.05167` | ✅ |
| class 단위 민감도 (하한 / 상한) | (600개 고유 class, opening과 동일) | `0.03396` / `0.05167` | `0.03396` / `0.05167` | ✅ |
| O1-v9c-a / O1-v9c-b 개별 95% CI | `[0.03042, 0.05417]` / `[0.03083, 0.05667]` | 동일 (`h7r_eval.arm_summary`) | `[0.03042, 0.05417]` / `[0.03083, 0.05667]` | ✅ |

- 독립 재표집 코드는 백분위수 인덱스 관례 3종(`int(q*B)`, `ceil(q*B)-1`, `int(q*(B-1))`) 모두에서 동일한 하한 `0.033958`(반올림 `0.03396`)·상한 `0.051667`(반올림 `0.05167`)을 산출했으며, 저장소 자체 helper(`h7r_p1.stratified_bounds`, `v9_d_confirm.judge_body`) 역시 `judge.json`의 모든 필드와 정확히 같은 값을 냈다.

##### 3. E1 전술 비퇴보 게이트 (`e1-v9_d1.jsonl`, `e1-tb_v3.jsonl`, `e1_v9d1c_manifest.json`)

- manifest 46국면(`E1-P` 6, `E1-C` 40) × 3 seed = arm당 138실행. 각 행의 `checked`·`pre`·`played`·`switched`·`children`과 seed 순서별 truth 누적(`manifest.truths` + `truths_added`, 덮어쓰기 0건)으로 `outcome`과 `unsound`를 직접 재분류한 결과, 양 arm 모두 원본 행 대비 불일치 0건(`out=0`, `uns=0`, `ovw=0`).

| 지표 | V9-D1 (재검산) | V9-D1 (기록) | TB-V3 (재검산) | TB-V3 (기록) | 게이트 기준 | 통과 |
|---|---|---|---|---|---|---|
| `rescue_rate` | `18/18` (`1.000`) | `18/18` (`1.0`) | `15/18` (`5/6 ≈ 0.833`) | `15/18` (`0.833`) | V9-D1 ≥ TB-V3 | ✅ |
| `veto_recall` | `12/12` (`1.000`) | `12/12` (`1.0`) | `12/12` (`1.000`) | `12/12` (`1.0`) | V9-D1 ≥ TB-V3 | ✅ |
| `false_veto` | `0` | `0` | `0` | `0` | V9-D1 ≤ TB-V3 | ✅ |
| `unsound_witness` | `0` | `0` | `0` | `0` | V9-D1 = 0 | ✅ |
| 게이트 판정 | **`PASS`** | **`PASS`** | | | 4개 모두 통과 | ✅ |

- 서술 지표(`conditional_escape_rate` `12/12` vs `9/12`, `unknown_replacement_rate` `0/12` vs `3/12`, `rescue_pool/k4_coverage` `18/18`, `inconsistent_runs` `39`, outcomes 분포)도 `e1-eval.json`·`judge.json`·`v9_d_arena.e1_gate`와 모두 일치한다.

##### 4. 수당 시간 비율 (전 아레나 수, 평균 및 nearest-rank p95, `V9-D1 / TB-V3`)

| 범위 | V9-D1 수 / 평균(s) / p95(s) | TB-V3 수 / 평균(s) / p95(s) | 비율 mean (재검산 / 기록) | 비율 p95 (재검산 / 기록) | 일치 |
|---|---|---|---:|---:|---|
| **전체** | 45,627 / 2.7170 / 8.9965 | 45,523 / 2.6138 / 8.8592 | `1.0394713830064302` / 동일 | `1.015503727215673` / 동일 | ✅ |
| `tree` | 20,029 / 5.7205 / 10.0621 | 20,126 / 5.6304 / 9.8974 | `1.0160` | `1.0166` | ✅ |
| `stage4` | 8,554 / 0.5526 / 1.4410 | 8,850 / 0.2753 / 0.6546 | `2.0072` | `2.2014` | ✅ |
| `stage5` | 1,081 / 1.0072 / 3.2885 | 1,019 / 0.5212 / 1.7003 | `1.9326` | `1.9341` | ✅ |
| `other` | 15,963 / 0.2239 / 0.2030 | 15,528 / 0.1741 / 0.1103 | `1.2864` | `1.8401` | ✅ |

- `ratio_exact.mean`과 `ratio_exact.p95`는 부동소수점 17자리까지 `judge.json`과 완전히 일치하며, 경로별 수·평균·p95도 모두 일치한다(`<= 1.5`, `cost_exceeded = False`).

##### 5. 초안 §7 판정 순서 적용 (위에서 아래로)

1. `IDENTITY_FAIL`: 아님 (`prepare.json` `verdict=null`, 식별 항목 8개 전부 `true`).
2. `G0_FAIL`: 아님 (`equiv.json` `G0_PASS`; 원본 `equiv.jsonl` 직접 확인 결과 518판 키 완전 일치, 7,288수, `not_ok_plies=0`, `mismatches=0`).
3. `INVALID_INSUFFICIENT_E1P`: 아님 (`e1-build.json` `READY`, `E1-P=6 >= 5`).
4. `INVALID_NO_PAIRS`: 아님 (두 suite 모두 유효 쌍 `600 > 0`).
5. 네 항목: 강도(`+0.03396 > 0`) 통과, 반칙(`0 / 0`) 통과, E1(`PASS`) 통과, 시간(`1.0395 <= 1.5`, `1.0155 <= 1.5`) 통과.
6. 최종 판정: **`CONFIRMED`** (`cost_exceeded=False`) — `judge.json` 및 `v9_d_confirm.judge_body`와 일치.

#### 발견 사항

- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-result.md:147` — §6.3 서술 문장이 "`V9-D-ARENA-1` 2,400쌍(a +3.333, b +3.583%p)과 이 계약 2,400쌍(a +4.208, b +4.333%p)의 네 suite를 같은 비중으로 합치면 **+3.86%p**다."라고 적혀 있다.
  - **실패 시나리오:** 각 계약은 600쌍 × 2 suite = **1,200쌍(2,400판)**이고 두 계약의 합계가 **2,400쌍(4,800판)**인데(`judge.json` `units` 각 `600 + 600 = 1,200`, 초안 §8 "`V9-D-ARENA-1`과 이 계약의 2,400쌍을 합친 P"), 현재 문구는 각 계약을 2,400쌍(합계 4,800쌍)으로 오기해 판 수와 쌍 수를 혼동한다. 뒤따르는 합산 P `+3.86%p`(`3.8642%p`)와 정규 근사 95% 구간 `[+3.26, +4.47]%p`(`pair_sd/√600` 기준 `[3.2583, 4.4702]%p`) 계산 자체와 판정(`CONFIRMED`)에는 영향이 없다.
  - **수정 제안:** "`V9-D-ARENA-1` 1,200쌍(a +3.333, b +3.583%p)과 이 계약 1,200쌍(a +4.208, b +4.333%p)의 네 suite(총 2,400쌍)를 같은 비중으로 합치면 **+3.86%p**다."로 정정한다.

#### 실행한 명령과 출력

분석 스크립트 `runs/agents/antigravity/t004/recompute.py`는 git-ignored 경로에만 작성했고, `/home/tack/renju-h6`는 읽기 전용으로만 접근했다(GPU·엔진 실행 없음).

```text
$ . /home/tack/renju-h6/.venv/bin/activate && python runs/agents/antigravity/t004/recompute.py
=== 0. RAW FILE SHA-256 VERIFICATION ===
  arena-a.jsonl            match=True (83eaff202132...)
  arena-b.jsonl            match=True (43605a7763e2...)
  e1-v9_d1.jsonl           match=True (b1407875348e...)
  e1-tb_v3.jsonl           match=True (77d53e1755fa...)
  e1_v9d1c_manifest.json   match=True (1e522f80958a...)
  equiv.jsonl              match=True (12def3b59442...)
  g0-manifest.json         match=True (a4a5ba142daf...)
  O1-v9c-a.json            match=True (a224748d9431...)
  O1-v9c-b.json            match=True (9d17fe886cda...)

=== 1. PER-SUITE RECOMPUTATION ===
Suite O1-v9c-a: pairs=600 (rec 600), W-D-L=628-45-527 (rec 628-45-527), illegal=0/0 (rec 0/0), score=0.542083 (1301/2400) (rec 0.54208), P=0.042083 (101/2400) (rec 0.04208), black=0.53667 white=0.54750, len=42.79 (rec 42.79), move_split=225 score_split=73 (+66/-7), pair_sd(samp=0.15082, pop=0.15069, rec=0.15069)
Suite O1-v9c-b: pairs=600 (rec 600), W-D-L=629-46-525 (rec 629-46-525), illegal=0/0 (rec 0/0), score=0.543333 (163/300) (rec 0.54333), P=0.043333 (13/300) (rec 0.04333), black=0.57333 white=0.51333, len=43.17 (rec 43.17), move_split=243 score_split=80 (+70/-10), pair_sd(samp=0.16085, pop=0.16072, rec=0.16072)

=== 2. POOLED P AND INDEPENDENT STRATIFIED BOOTSTRAP (B=20000, seed=20261273) ===
Pooled P exact = 41/960 = 0.04270833 (judge rec: 0.042708)
Independent bootstrap pooled (floor): lo=0.033958, hi=0.051667
Independent bootstrap pooled (rank):  lo=0.033958, hi=0.051667
Independent bootstrap pooled (n-1):   lo=0.033958, hi=0.051667
Judge recorded:                       lo=0.03396, hi=0.05167
Suite A indep boot (floor): [0.03042, 0.05417] (rec [0.03042, 0.05417])
Suite B indep boot (floor): [0.03083, 0.05667] (rec [0.03083, 0.05667])

=== 3. E1 GATE RECOMPUTATION ===
Manifest classes: {'E1-P': 6, 'E1-C': 40}
  v9_d1: rescue=18/18 (1.000000), veto_recall=12/12 (1.000000), false_veto=0, unsound_witness=0, cond_escape=12/12, unk_repl=0/12, pool_cov=18/18, k4_cov=18/18, inconsistent=39, outcomes={'E1-P': {'TREE_AVOIDED': 6, 'RESCUED': 12}, 'E1-C': {'NO_VETO': 120}}, recheck_mismatches=(out=0, uns=0, ovw=0)
  tb_v3: rescue=15/18 (0.833333), veto_recall=12/12 (1.000000), false_veto=0, unsound_witness=0, cond_escape=9/12, unk_repl=3/12, pool_cov=18/18, k4_cov=18/18, inconsistent=39, outcomes={'E1-P': {'TREE_AVOIDED': 6, 'BUDGET_AMBIGUITY': 3, 'RESCUED': 9}, 'E1-C': {'NO_VETO': 120}}, recheck_mismatches=(out=0, uns=0, ovw=0)
E1 gate items: {'unsound_witness == 0 (V9-D1)': True, 'rescue_rate V9-D1 >= TB-V3': True, 'veto_recall V9-D1 >= TB-V3': True, 'false_veto V9-D1 <= TB-V3': True} -> verdict=PASS (rec PASS)

=== 4. TIME RATIO (NEAREST-RANK P95) ===
All arena moves:
  V9-D1: moves=45627 (rec 45627), mean=2.716957 (rec 2.717), p95=8.996510 (rec 8.9965)
  TB-V3: moves=45523 (rec 45523), mean=2.613787 (rec 2.6138), p95=8.859160 (rec 8.8592)
  Ratio exact: mean=1.0394713830064302 (rec 1.0394713830064302)
               p95 =1.015503727215673 (rec 1.015503727215673)
  route=tree  : V9-D1 n=20029(20029) mean=5.7205(5.7205) p95=10.0621(10.0621) | TB-V3 n=20126(20126) mean=5.6304(5.6304) p95=9.8974(9.8974) | ratio mean=1.0160 p95=1.0166
  route=stage4: V9-D1 n=8554(8554) mean=0.5526(0.5526) p95=1.4410(1.441) | TB-V3 n=8850(8850) mean=0.2753(0.2753) p95=0.6546(0.6546) | ratio mean=2.0072 p95=2.2014
  route=stage5: V9-D1 n=1081(1081) mean=1.0072(1.0072) p95=3.2885(3.2885) | TB-V3 n=1019(1019) mean=0.5212(0.5212) p95=1.7003(1.7003) | ratio mean=1.9326 p95=1.9341
  route=other : V9-D1 n=15963(15963) mean=0.2239(0.2239) p95=0.2030(0.203) | TB-V3 n=15528(15528) mean=0.1741(0.1741) p95=0.1103(0.1103) | ratio mean=1.2864 p95=1.8401

=== 5. DRAFT SECTION 7 VERDICT (TOP TO BOTTOM) ===
  G0 raw check: {'manifest_games': 518, 'manifest_loser_plies': 7288, 'equiv_rows': 518, 'distinct_keys': 518, 'keys_match': True, 'total_plies': 7288, 'not_ok_plies': 0, 'mismatches': {}}
  1. IDENTITY_FAIL=False
  2. G0_FAIL=False
  3. INVALID_INSUFFICIENT_E1P=False
  4. INVALID_NO_PAIRS=False
  5. items: strength=True, illegal=True, e1=True, time=True
  6. VERDICT = CONFIRMED (judge recorded: CONFIRMED)

=== 6. REPOSITORY HELPER CROSS-CHECK ===
  repo stratified_bounds (opening): {'estimate': 0.042708, 'lower_one_sided': 0.03396, 'upper_one_sided': 0.05167} (matches judge: True)
  repo stratified_bounds (class):   {'estimate': 0.042708, 'lower_one_sided': 0.03396, 'upper_one_sided': 0.05167} (matches judge: True)
  repo times_summary matches judge: True
  repo e1_gate matches judge:       True
  repo judge_body verdict:          CONFIRMED (all fields match judge: True)

=== 7. RESULT DOC (§6.3 POOLED APPROX & WALL HOURS) CROSS-CHECK ===
  4-suite improvements: [0.03333, 0.03583, 0.04208, 0.04333], pair_sd: [0.15456, 0.13907, 0.15069, 0.16072]
  4-suite pooled P = 3.8642%p (result.md: +3.86%p)
  4-suite normal 95% CI (z=1.96): [3.2583, 4.4702]%p (result.md: [+3.26, +4.47]%p)
  wall hours: arena-a=5.73h (result.md: 5.73 h), arena-b=5.68h (result.md: 5.68 h)
  prior pairs={'O1-v9-a': 600, 'O1-v9-b': 600} (total 1200 pairs), confirm pairs={'O1-v9c-a': 600, 'O1-v9c-b': 600} (total 1200 pairs), combined=2400 pairs
  repo d_descriptive matches judge['descriptive']['d']: True

$ . /home/tack/renju-h6/.venv/bin/activate && python scripts/agents_pinned.py docs/agents/tasks/T-004-v9-d-confirm.md
free    docs/agents/tasks/T-004-v9-d-confirm.md
```
