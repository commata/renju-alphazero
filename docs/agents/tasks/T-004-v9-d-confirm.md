# T-004: V9-D-CONFIRM-1 implementation (independent confirmation of V9-D1)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (implementation, before the user runs it; user decision 19:41 after both quota stops) / user (decision) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-004-v9-d-confirm` (branched from `agent/claude/T-003-d-arena-result` at `102c80e`, which carries the approved draft) |
| Status | review (BLOCK fixed; Codex re-review and the user's re-approval pending) |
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
