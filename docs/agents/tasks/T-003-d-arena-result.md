# T-003: V9-D-ARENA-1 result review and the next step

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (records and verdict computation) / user (decision) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-003-d-arena-result` |
| Status | done (STRONGER verified; the user chose V9-D-CONFIRM-1, implemented and run under T-004) |
| Created | 2026-12-06 by claude |

## Goal

When the user's run reaches `judge` (or stops at a gate): check every committed record with
`python scripts/v9_d_arena.py verify --stage <stage>`, write `docs/h7r/v9/V9-D-ARENA-1-draft.md` section 14.2
(results, verdict, time ratio, E1 gate) and propose the next step by the contract's rules (sections 7 and 11):
`STRONGER` leads to an independent confirmation contract draft; otherwise the next candidate category.

## Write scope

- `docs/h7r/v9/V9-D-ARENA-1-draft.md` (section 14 only)
- a new contract draft for the next step (only after the user's decision)
- this task file

## Forbidden

- Stage records and stage logs (written by the runner), the contract JSON of V9-D-ARENA-1.
- Pushing while the runner is active (AGENTS.md 2.2).

## Done criteria

- [x] All stage records verified; the verdict recomputed by Codex from the committed records.
- [x] Section 14.2 written; the user has decided the next step.

## Context

- `docs/h7r/v9/V9-D-ARENA-1-draft.md` sections 7, 11, 13, 14.1.

## Log

- 2026-12-06 claude: prepare, unit, equiv (`G0_PASS`) and suites recorded; e1-build onward runs with 10 workers.

- 2026-12-07 claude: the run finished at judge (`7812ffc`): `STRONGER`, P +3.46%p (one-sided lower +2.65%p),
  E1 gate PASS, time ratio 1.033, illegal 0. All nine records pass `check_stamp` here; the E1 gate and P recompute.
  Section 14.2 written. Open: Codex recomputes the judge from `~/renju-h6/runs` (read-only, desktop); the user decides
  on the independent confirmation contract.

- 2026-12-07 claude: Codex review PASS with minors (`afeb702` on `agent/codex/T-003-review`): all nine `verify`
  stages exit 0, `check_track_b_frozen.py` PASS, and an independent recomputation from the game JSONL (contract
  bootstrap seed 20261271, 20,000 resamples) reproduces P +3.4583%p, lower +2.646%p, a +3.333 / b +3.583%p,
  1229-108-1063, illegal 0, E1 PASS, `ratio_exact` 1.0329, `STRONGER`. Both minors (section 14.2 wording of
  `inconsistent_runs` and of the `verify` scope) fixed in section 14.2. The STRONGER verdict stands; the user decides
  on V9-D-CONFIRM-1.

- 2026-12-07 claude: this branch (`5eef458`) and the Codex review (`0ed0030`) merged into `feat/v9` with the
  user's OK. Open: the user's decision on V9-D-CONFIRM-1.

- 2026-12-07 claude: the user decided to proceed; `docs/h7r/v9/V9-D-CONFIRM-1-draft.md` written (draft, not
  approved). Same V9-D1 engine hash and verdict rules, new suites `O1-v9c-a/b` (202612091/2), game seeds 9132/9133,
  new E1 sample (202612101-110), G0 replaced by an engine-identity check. Seven approval items in its section 12.
  No tools, seed registry or contract JSON before approval.

- 2026-12-07 claude: Codex reviewed the draft `f75355b`: BLOCK (4 major, 4 minor, `37bf7b2` on
  `agent/codex/T-003-review`). All eight checked against the code and accepted. Revision 1 of the draft re-runs G0
  in the current environment instead of skipping it (the earlier run did not record enough of its environment),
  widens the identity checks, adds a confirmation-only bootstrap seed path, fixes the worker count for every stage
  and resume, binds the E1 resume journals to the experiment SHA, and covers the four minors. Sent back to codex.

- 2026-12-07 claude: Codex re-review of revision 1: BLOCK (3 major, 3 minor, `1b7e8ac`); six of the eight earlier
  findings confirmed fixed. All six new findings checked against the code and accepted. Revision 2 re-collects the
  run environment at every GPU stage and resume, checks the budget on the agents the arena and E1 factories really
  assemble, binds the e1-eval journal to arm, seed and environment with a verify that recomputes the gate from raw
  rows, fixes the `h7c_targets.py` path, adds the equiv run commit, completes the reuse table, and makes G0 verify
  check exact game keys and plies. Sent back to codex.

- 2026-12-07 claude: Codex re-review of revision 2: PASS with minors (`4317a21`). The four minors are
  implementation checks and are listed in the draft section 9.2. The draft is ready for the user's approval
  (section 12); no tools before that.

- 2026-12-07 claude: closed. Codex reviewed the V9-D-CONFIRM-1 draft (revision 2 PASS with minors, merged here from
  `agent/codex/T-003-review` at `4317a21`); the user approved it, and its implementation, re-approval and run moved
  to T-004.

## Review

### 2026-12-07 · codex · PASS with minors

판정 커밋 `7812ffc`와 결과 기록 커밋 `89df67c`를 검토했다. 계약의 게이트 네 항목을 원본에서
재계산해 `STRONGER`와 독립 확인 단계로의 분기를 재현했다. 결과 문서 14.2절에 경미한 수정 사항 두 건이 있다.

README 1.3 점검에서 `core.autocrlf`는 미설정, CRLF는 0개였고, 시작 시 `git status --short`는 비어
있었다. 고정 파일 검사기는 `AGENTS.md`를 `free`, `scripts/v9_d_arena.py`를 `PINNED`로 확인했다.
fast5와 동결 검사에 필요한 fast4의 네이티브 코어를 리뷰 worktree에서 빌드했다.

`python scripts/v9_d_arena.py verify --stage <stage>`의 아홉 실행 결과다.
`verdict`가 `null`인 단계는 해당 기록의 주요 집계를 함께 적었다.

| 단계 | 종료 코드 | verify 출력과 기록 요약 |
|---|---:|---|
| prepare | 0 | `null`, G0 manifest 518판·7,288수 |
| unit | 0 | `null`, 기록상 테스트 11개 통과 |
| equiv | 0 | `G0_PASS`, 불일치 0 |
| suites | 0 | `null`, 두 suite 각 600 opening 결정론적 재생성 일치 |
| e1-build | 0 | `null`, `READY` manifest SHA 일치, E1-P 7·E1-C 40 |
| arena-a | 0 | `null`, 600쌍, 613승 54무 533패 |
| arena-b | 0 | `null`, 600쌍, 616승 54무 530패 |
| e1-eval | 0 | `null`, JSONL SHA 일치, 기록 지표에서 gate `PASS` 재현 |
| judge | 0 | `STRONGER` |

`python scripts/check_track_b_frozen.py`는 종료 코드 0, `Track B frozen checks PASS`였다. 12개 검사에서
동결 코드·엔진·모델, fast4 결속, TB-V3 승격 기록, fast5 결속과 canonical 증거(SER5·CPU 인증 포함)를
확인했다.

독립 스크립트는 대국 JSONL의 승자와 색으로 득점을 계산하고 두 색을 opening별로 짝지었다. 계약의
seed 20261271, 20,000회, 단측 α 0.025, suite 가중치 50:50을 적용했다. 1,200 opening의 대칭류가
모두 달라 class 단위의 점추정과 양쪽 경계가 opening 단위와 같았다. E1은 manifest의 전술 판정과 두
arm의 JSONL을 대조해 분수를 복원했다. `verify` 열은 대조한 단계 기록의 값이며, 전체 시간비 수치의
출처는 `judge.json`이다. `verify --stage judge`는 재계산한 시간비로 게이트 통과 여부를 대조한다.

| 항목 | 기대값 | verify 대조 기록 | 독립 재계산 |
|---|---|---|---|
| P | +3.46%p | +3.4583%p | +3.4583%p |
| 단측 하한 / 상한 | +2.65%p / +4.31%p | +2.646%p / +4.313%p | +2.646%p / +4.313%p |
| suite a / b P | +3.33%p / +3.58%p | +3.333%p / +3.583%p | +3.3333%p / +3.5833%p |
| 합계 승 / 무 / 패 | 1,229 / 108 / 1,063 | 1,229 / 108 / 1,063 | 1,229 / 108 / 1,063 |
| V9-D1 반칙 / 상대 반칙 쌍 | 0 / 0 | 0 / 0 | 0 / 0 |
| E1 | PASS | PASS | PASS |
| E1 rescue / recall (V9-D1 대 TB-V3) | 12/21 대 6/21, 12/15 대 9/15 | 동일 | 동일, 양쪽 false veto 및 unsound witness 0 |
| `ratio_exact` 평균 / p95 | 1.033 / 1.018 | 1.0328750125373307 / 1.0175292467032384 | 1.0328750125373307 / 1.0175292467032384 |
| 최종 판정 | STRONGER | STRONGER | STRONGER |

- **minor** `docs/h7r/v9/V9-D-ARENA-1-draft.md:286` — `inconsistent_runs=39`를 세 seed의 결과가
  엇갈린 국면 수로 설명한다. 각 엔진에서 E1 구축 때의 착수와 평가 때 veto 전 착수가 달랐던 실행이
  39회였다. 이 실행은 13국면에 걸쳐 있었고, seed별 결과 분류가 엇갈린 국면은 0개였다.
  `scripts/h7r_budget2.py:803`과 `scripts/e1_evaluate.py:173`의 정의대로 분모와 단위를 명시해
  “각 엔진에서 141회 중 39회(13국면)의 veto 전 착수가 E1 구축 때와 달랐다”로 고치면 된다.
- **minor** `docs/h7r/v9/V9-D-ARENA-1-draft.md:291` — 단계별 `verify`가 모두 JSONL에서 집계를
  다시 만드는 것으로 읽힌다. 예를 들어 E1 원본을 그대로 두고 기록의 arm 지표와 gate를 서로 일치하게
  바꾸면 `scripts/v9_d_arena.py:1360`의 검증을 통과한다. 14.2절에 prepare·unit은 기록의 SHA와 승인 정보를,
  e1-build는 manifest SHA를, e1-eval은 JSONL SHA와 기록 지표로 계산한 gate를 확인한다고 명시하고
  E1 원본 집계는 이번 독립 재계산의 결과로 인용하면 된다.

리뷰는 완료했다. 새 표본의 독립 확인 계약을 열지는 사용자 결정으로 남아 있다.

### 2026-12-07 · codex · BLOCK (V9-D-CONFIRM-1 draft f75355b)

기준 `79a1e7c`에서 초안 `f75355b`를 검토했다. 표본·판정 구조는 기존 계약과 일치한다. 승인 전에
G0를 대신할 실행 환경의 동일성 기준, 확인 전용 bootstrap 설정, worker 고정 방식, E1 재개 조건을
명시해야 한다.

#### 승인 전 수정

- **major** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:29`, `:119` — §1의 두 SHA 검사와 §8의
  fast5 결속·모델 SHA 확인만으로는 이전 실험과 같은 대국 경로 및 실행 환경을 확인할 수 없다.
  `src/analysis/v9_d1.py:67`은 V9-D1 파일 2개와 D 설정, TB-V3 engine hash를 묶는다.
  `src/analysis/tb_v3.py:73`은 동결 manifest를 확인한다. 그러나 상대 S400의 예산은
  `scripts/h7c_budget.py:64`와 `:96`에서 조립하고, 대국 난수 파생은
  `scripts/v9_d_arena.py:551`이 외부에서 가져온다. 예를 들어 새 래퍼가 상대 factory에 factor 7을
  전달하면 양쪽 engine hash와 fast5 runtime hash가 같은 상태에서 상대는 350/700으로 탐색한다.
  `src/analysis/tb_v3_fast5.py:56`의 runtime hash는 소스·장치 종류를 식별한다. `:69`의 결속과
  `src/rt30/vcfcore/build.py:43`의 freshness 검사는 현재 빌드를 검사한다. 이전 바이너리·PyTorch·
  CUDA 환경과의 비교는 별도다. 기존 `scripts/h7r_budget.py:219`의
  `CUBLAS_WORKSPACE_CONFIG` 거부도 확인 경로에 명시해야 한다.
  G0 생략 조건에 이전 계약·G0 증거의 SHA, 후보·상대 factory와 예산 등 기존 대국 경로의 SHA,
  이전 기록의 fast5 CUDA runtime hash, 모델 파일·메타데이터 4개 SHA를 넣는다. E1 원천과 대국의
  seed 파생·샘플링을 담당하는 `run_mcts_v8_benchmark.py`, `h7c_selfplay.py`, `h7c_targets.py`는
  기존 31개 목록 밖이므로 새 계약에 명시하고 이전 실행 커밋의 파일과 대조한다. 기준
  `79a1e7c`에서 이 세 파일은 관련 실행 커밋과 같았다. 네이티브
  바이너리와 빌드 정보, GPU·Python·PyTorch·CUDA 및 수치 설정의 허용 범위를 고정한다.
  그 범위가 달라지거나 이전 정보가 부족하면 대국 전에 동등성 증거를 요구한다. 상대 예산과 환경
  조건을 바꾼 작은 입력에서 `IDENTITY_FAIL`로 끝나는 테스트를 둔다.
- **major** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:136` — 그대로 쓰라고 지정한
  `judge_body()`는 `scripts/v9_d_arena.py:813`–`:818`에서 이전 seed `20261271`을 읽는다.
  suite별 `games_summary()`도 `:703`–`:711`에서 같은 `STATS`를 사용한다. 이전 기록 재현
  테스트는 이 혼입과 이전 verdict·next step 문자열 재사용을 잡지 못한다. 두 suite에 각각 7쌍,
  3쌍의 점수 1과 4쌍의 점수 0을 넣은 합성 입력에서 하한은 이전 seed로 −0.28571, 새 seed로
  −0.35714였다. 확인 계약의 `stats`를 인자로 받는 새 judge와 suite 요약을 정의하고
  `h7r_p1.stratified_bounds`·`ev.arm_summary`를 재사용한다. 두 seed에서 값이 갈리는 fixture로
  확인 계약의 점추정·경계·verdict·next step을 검사한다. 이전 기록 재현도 회귀 검사로 둔다.
- **major** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:60`–`:63` — prepare에 worker 수만
  기록하면 arena-a/b 또는 재개 전후에 실제 worker 수가 달라도 시간 기록이 합쳐질 수 있다.
  `scripts/v9_d_arena.py:714`–`:724`의 서명에 worker 수가 없고, `:1172`에서 기존 행을 읽은
  뒤 `:1178`에서 이번 worker 수를 선택하며, `:1195`에는 이번 값만 남긴다. 예를 들어 같은
  수의 착수에서 첫 구간 평균 V9-D1/TB-V3가 1.49/1.00초, 재개 구간이 3.02/2.00초면 혼합
  비율은 1.5033이므로 시간 게이트가 바뀐다. E1 truth도
  `scripts/h7r_budget2.py:330`–`:345`의 360초 벽시계 제한 때문에 부하에 따라 TIMEOUT이 날
  수 있다. h7-c1 `REPRO_PASS`는 TB-V3 자가대국 4판의 1·12 worker 비교 근거다. T-001도
  자가대국 처리량과 동일 수열을 비교한다. 운영 값의 선택은 유지하고 prepare에서 한 번 정한
  값을 양쪽 suite와 재개에 강제한다. E1 단계의 실제 설정도 기록하고 같은 샘플의 재개에서
  변경을 거부한다. worker와 실행 환경을 journal identity에 넣고, 시간비는 그 부하에서 얻은
  측정값으로 해석한다.
- **major** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:72`, `:127`, `:137` — E1 구축의
  partial/cache 재개를 정의하지 않았다. `scripts/v9_d_arena.py:1069`–`:1099` 경로를 그대로
  옮기면 원천 대국은 game index, screen·pool은 position key로만 재사용된다. 같은 seed로
  중단한 뒤 screen 코드 변경을 재승인하면 새 실험 SHA에서도 옛 screen/pool 판정이 섞여
  E1-P가 5개에 도달하는 묶음이나 최종 표본이 달라질 수 있다. 원천·screen·pool journal을 실험
  SHA, 입력·제외 manifest SHA, seed와 실행 조건에 묶고, 식별자가 다른 행은 거부한다. 마지막
  줄이 잘린 경우의 재개 의미도 고정한다. 이전 E1 기록 세트를 남긴 채 실험 SHA를 바꾼 fixture와
  같은 SHA의 중단·재개 fixture를 둔다.

#### 경미한 수정

- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:41`–`:49` — 제안한 16개 seed는 기준
  커밋에서 충돌 0이다. 9132·9133은 9101–9140 Arena 블록에 있다. 다만 이미 쓰는 범위에서
  9112–9114를 뺀 이유는 스칼라 키 검색의 범위다. 이 값들은
  `docs/h7r/budget/TB-V3-BUDGET-1/budget-contract.json:46`의 timing map에 예약돼 있다.
  `src/hybrid/h7r_suite_seeds_v9.py:45`, `:86`의 정규식만 복제하면 이 map과
  `e1.sources.seeds` 배열의 충돌을 놓친다. 커밋된 JSON의 스칼라·배열·seed map을 읽고
  기존 네 registry와 v9 registry, v1 예약·학습·측정·S1 범위, 내부 중복도 검사한다. 9112와
  배열 속 제안 seed의 거부 fixture를 추가한다. 202612110은 suite의 `Random(seed)`와 E1의
  정수 seed 파생에 쓰이며 달력 날짜로 파싱하는 경로는 없다.
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:39`, `:137`–`:143` — 섞임
  방지를 새 구현 테스트에 직접 묶는다. `scripts/v9_d_arena.py:68`의 `SOURCE_SUITES`에는
  `O1-v9-a/b`가 없고 `:960`은 두 계약 디렉터리만 훑는다. `:1034`의 검증을 옮기면
  기록에서 선행 suite를 누락한 상태로도 누락 목록을 이용한 재생성이 일치할 수 있다. §2의
  전체 선행 suite·계약 집합을 승인 입력으로 확정하고 검증에서 완전성을 대조한다. 이전
  `ARENA`를 읽는 `:1152`·`:1216`, contract ID/format을 쓰는 `:717`·`:1321`,
  `RUNS`·`CONTRACT`를 쓰는 `:134`·`:1170`·`:1259`, 이전 E1 제외 네 개를 읽는
  `:746`도 확인용 설정을 받게 한다. `v9c-a/b`, 9132/9133, 다섯 manifest, 확인용 경로를
  확인하고, 선행 suite의 D4 복제와 아레나의 record/journal을 확인 쪽에 넣으면 거부하는
  fixture를 둔다.
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:94`–`:106` — 점수화 가능한 쌍이
  양쪽 suite에 있으면 기존 §7과 판정 순서가 일치한다. 다만 한 suite의 모든 쌍에서 상대 반칙이
  나면 `src/hybrid/h7r_eval.py:318`이 그 쌍을 전부 빼고 `scripts/h7r_p1.py:563`이
  0으로 나눈다. 두 strata의 최소 입력을 검사하고, 점수화 가능한 쌍이 없는 경우의 무판정
  종료와 반칙 집계 기록을 사전에 정의한다. 합성 빈 suite로 기존 helper의
  `ZeroDivisionError`를 확인했다.
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:75` — UNKNOWN·TIMEOUT을 실패로
  센다는 문구의 범위를 명확히 한다. 예를 들어 E1-C 최종 수가 TIMEOUT이고 veto가 없으면
  `scripts/e1_evaluate.py:63`은 `NO_VETO`로 분류한다. 같은 파일 `:155`–`:165`에서
  E1-P의 최종 수가 미증명이면 rescue 점수를 받지 않고, recall은 veto 전 수가
  `PROVEN_LOSS`인 실행을 분모로 삼는다. 같은 기준을 유지하려면 어떤 지표에서 어떻게
  반영하는지 이 정의를 적는다. 미증명 자체를 별도 게이트로 쓸 경우에는 판정 규칙 변경을
  사전에 승인받는다.

#### 수치 대조

- E1 제외 목록의 기존 네 개에 이전 manifest를 더하면 47국면(E1-P 7, E1-C 40)이 추가된다.
  첫 `E1-P ≥ 5` 묶음에서 멈추고 최대 10묶음에서 부족하면 무판정으로 종료하는 규칙은
  기존과 같다. 이전 300판의 7국면을 그대로 외삽한 단순 포아송 근사는 1,000판 내 5개
  이상을 약 99.9999%로 계산한다. 100판당 기대 1개 또는 0.5개로 낮아지면 약 97.1%와
  56.0%다. 한 번의 조기 종료 표본이라 국면 군집과 D4 추가 제외를 고려한 예측에는
  근거가 부족하다.
- judge 기록의 P는 +3.4583%p, 하한 +2.646%p, 상한 +4.313%p다. 하방 폭 0.8123%p에서
  SE 0.41%p와 초안 §10 확률표를 얻는 근사는 타당하다. suite별 기록의 pair SD를 직접 합치면
  SE 0.4244%p, 정규근사 임계점 0.8318%p다. 참 효과 +3.46/+2.00/+1.50/+1.00%p에서
  강도 통과 확률은 약 1.000/0.997/0.942/0.654다. 이 확률은 강도 항목에 한정된다.

`git fetch origin && git merge --ff-only origin/feat/v9`는 `79a1e7c`로 전진했고,
`git show f75355b:docs/h7r/v9/V9-D-CONFIRM-1-draft.md`와 기준 코드·기록을 읽었다.
`git grep -l -E`와 `PYTHONPATH=src python runs/agents/codex/check_confirm_draft.py`로 seed
16개, 이전 sources 31개 SHA, E1 집계와 검정력 계산을 확인했다. `git diff --exit-code`로 기존
대국·E1 실행 커밋과 기준의 seed 파생·샘플링 파일에 차이가 없음을 확인했다. 별도 `python -c` 합성 입력으로
두 bootstrap seed의 하한 차이, 빈 suite 예외, E1-C TIMEOUT 분류를 재현했다. `pgrep -af`로
T-001 GPU 측정이 진행 중임을 확인해 검토 범위는 읽기와 짧은 계산으로 제한했다.

열린 질문은 §1에서 환경 차이를 허용할 범위와, 이전 환경 기록이 부족한 경우에 요구할 동등성
증거의 범위다. 수정 초안에서 이를 정하면 G0 생략안을 다시 판단할 수 있다.

### 2026-12-07 · codex · BLOCK (V9-D-CONFIRM-1 draft revision 1 a4186b3)

개정 `a4186b3`를 `f75355b`와 비교했다. G0 재실행을 채택한 방향은 타당하다. 승인 전에 현재
실행 환경과 G0의 결속, 실제 worker factory의 예산 대조, E1 평가 journal과 원본 검증을 명시해야 한다.

| 이전 발견 | 개정에서 확인한 조치 |
|---|---|
| major 1 · G0 대체 | G0 복구, 기존 증거·코드·모델·fast5 식별 추가. 실제 상대 조립과 G0 이후 환경 검사는 아래에 남음 |
| major 2 · bootstrap | 해소. 확인 계약 `stats`를 judge 및 suite 요약에 전달하고, 20261271·20261273에서 하한이 갈리는 fixture 지정 |
| major 3 · worker | worker는 prepare에서 고정. 현재 환경의 재측정과 equiv·e1-eval partial 검증은 아래에 남음 |
| major 4 · E1 구축 재개 | 해소. 원천·screen·pool을 실험 SHA 및 입력에 묶고 마지막 잘린 줄 처리 지정. E1 평가 단계의 별도 문제는 아래에 기록 |
| minor · seed 충돌 | 해소. 배열·map·v1 예약과 내부 중복을 포함하고 9112와 배열의 신규 seed 거부 fixture 지정 |
| minor · 선행 집합 | 해소. O1-v9-a/b와 선행 계약을 명시하고 승인 목록의 완전성을 대조. 기존 suite helper 결합은 아래에 남음 |
| minor · 빈 suite | 해소. bootstrap 전에 빈 strata를 확인해 `INVALID_NO_PAIRS`를 기록 |
| minor · E1 미증명 | 해소. rescue·recall·NO_VETO의 기존 지표별 의미를 명시 |

#### 남은 발견

- **major** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:49`–`:51`, `:87`, `:100`–`:105` —
  G0는 해당 518판에서 V9-D1 쪽의 비교를 수행한다. `scripts/v9_d_arena.py:427`–`:449`는
  기록을 강제로 두며 진 쪽의 agent만 호출한다. `:475`–`:479`는 기록된 쌍별 모델로 후보를
  만든다. 상대 TB-V3 S400의 새 대국·E1 수열을 확인한 것으로 해석할 수 없다. 또한 §4는
  prepare 환경 digest를 journal에 넣도록 하지만 재개할 때 현재 프로세스의 환경을 다시 읽어
  대조한다는 규칙이 없다. 예를 들어 prepare와 G0 이후 다른 PyTorch로 바꿔도 같은 checkout·
  CUDA runtime hash·worker를 유지하면서 예전 digest를 복사하면 아레나가 열린다. G0 도중
  재개할 때도 기존 `v9_d_arena.py:931`, `:942`는 실험 SHA와 manifest만 확인한다.
  모든 GPU 단계와 재개에서 현재 환경을 다시 수집해 prepare와 대조하고
  `CUBLAS_WORKSPACE_CONFIG` 거부를 적용한다. equiv·arena·e1-build·e1-eval의 partial 및 검증
  기록에 실제 digest를 묶고, 같은 코드와 worker에서 환경만 바꾼 fixture가 계산 전에
  거부되는지 확인한다. §1과 §3의 표현은 G0가 재검사한 표본과 경로의 범위로 한정한다.
- **major** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:39`–`:41`, `:214` — 상대 factor 7을
  막는 주체는 §1-3이다. 다만 괄호의 `h7c_budget.budget(8)`과 계약의 factor를 검사하는
  방식으로 구현하면 정상 경로에 연결되지 않는다. `scripts/h7c_budget.py:64`–`:71`의 helper는
  400/800 두 값만 주고, 솔버 한도는 `:96`–`:98`의 실제 `MCTSV8Agent` 조립에서 주입된다.
  이전 `arena-contract.json:155`–`:159`의 상대 항목은 hash·factor·factory만 기록한다.
  prepare에서 `budget(8)`을 확인한 뒤 arena/E1 래퍼만 factor 7로 호출하면 350/700을 쓰고,
  `v9_d_arena.py:572`, `:615`의 기록·검증은 실제 계산량과 무관하게 고정 factor 8을 사용한다.
  확인 계약에 양쪽 실제 400/800 및 고정 solver 설정의 출처를 명시하고, arena와 E1에서
  사용하는 같은 factory 경로의 조립 결과를 검증한다. 정상 호출 경로에 factor 7을 주입하는
  fixture가 첫 수 전에 거부되는 조건을 §9.2에 적는다. 이 검사가 있으면 상대 factor 7을 잡기
  위한 별도 G0는 필요하지 않다.
- **major** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:118`–`:123`, `:187`–`:188`, `:217` —
  새 E1 journal 규칙은 원천·screen·pool에 적용된다. 완료된 manifest를 쓰는 `e1-eval` partial은
  `v9_d_arena.py:1258`–`:1273`을 따를 경우 양쪽 arm이 같은 실험 SHA·manifest SHA·position
  key를 공유한다. 상대 partial을 후보 파일로 잘못 복사하면
  `scripts/v9_d0.py:1135`–`:1139`가 통과하고 후보 측도 상대 결과로 집계돼 E1의 비교 항목이
  동률 PASS가 될 수 있다. 메모리 fixture로 기존 로더가 다른 arm과 환경 digest의 행을
  받아들이는 것을 확인했다. `e1-eval` journal에도 arm·국면별 seed·환경·worker를 묶고,
  `verify`에서 manifest와 두 arm 원본으로 집계와 gate를 계산한 값과 대조한다. 기존
  `v9_d_arena.py:1360`–`:1363`은 원본 SHA와 기록 집계끼리의 일치만 검사한다.
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:43`–`:45` — 대상의 실제 경로는
  `src/hybrid/h7c_targets.py`다(`scripts/h7r_budget2.py:431`에서 import). 문서대로
  `scripts/h7c_targets.py`를 고정하면 파일 SHA를 얻을 수 없다. 실제 경로로 수정한다.
  세 파일 모두 `79a1e7c`와 기록의 arena-a `33cd85d`, arena-b `5031f04`, e1-build
  `bcf63ac`에서 일치했다. G0를 다시 열므로 `derive_seed`를 쓰는 equiv의 실행 커밋
  `80143db`도 대조 대상을 명시한다. 그 커밋에서도 세 파일의 차이는 없었다.
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:201`–`:210` — 표의 경계가 실제
  호출 그래프와 다르다. `play_game`(`v9_d_arena.py:554`, `:558`, `:572`)과
  `check_game → check_times`(`:614`–`:627`)는 factory 기본값 및 factor·엔진 라벨을
  읽는다. `times_summary`(`:637`, `:658`–`:665`)와 `d_descriptive`(`:673`)도
  고정 경로 분류·시간 한도에 의존한다. 이 값이 두 계약에서 같은 경우에는 그대로 쓰는
  불변 상수로 명시할 수 있다. 반면 `build_suites`(`:977`)와
  `suite_checks`(`:1000`)의 이전 `SUITE_ORDER`는 확인 suite만 받으면 `KeyError`가 난다.
  두 확인 레이블을 넣은 작은 fixture에서 `KeyError('v9-a')`를 확인했다.
  `stamp`, `record_format`, `committed_record`, `_begin`, `check_stamp`
  (`:280`–`:309`, `:1318)는 이전 계약 ID·형식·단계 순서에 묶인다.
  `_load_g0_manifest`(`:906`)는 이전 prepare 경로를 열고,
  `build_g0_manifest`(`:483`)는 이전 계약의 `inputs.observe/d0` 구조를 요구한다.
  이 함수들과 `_chunk`(`:595`), `_e1_task`(`:766`)의 factory 호출을 표에 추가해
  이전 설정을 의도적으로 쓰는 경우와 확인 설정으로 바꿀 경우를 명시한다.
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:84`–`:87`, `:222` — 복구된 G0
  검증에서 match한 작업 수뿐 아니라 각 게임 및 ply가 완전한지 확인한다. 이전
  `v9_d_arena.py:527`, `:1344`–`:1350`은 verify에서 행 수만으로 완결성을 정한다.
  동일 키 두 개와 빈 ply 목록을 넣은 합성 입력이 `G0_PASS`가 됐다. SHA로 고정된 이전
  계약의 samples·replay·D0 입력에서 manifest를 구성하고, verify에서 정확한 게임 키와
  각 게임의 비교 대상 ply, 합계 518판·7,288수를 대조한다.

검정력 표의 SE 0.424%p, 임계점 0.832%p와 확률은 앞선 재계산과 일치한다. 이번에는
`pgrep -af`로 T-001 GPU 프로파일링을 확인했다. `git fetch origin`, `git show a4186b3:…`,
`git diff f75355b a4186b3`, `git ls-tree`, `jq`, `rg`, 실행 커밋별 `git diff --exit-code`와
짧은 `python -c` 메모리 fixture를 사용했다. 대국·G0·실험 단계는 실행하지 않았다.

### 2026-12-07 · codex · PASS with minors (V9-D-CONFIRM-1 draft revision 2 3f69bb1)

개정 `3f69bb1`과 이전 `a4186b3`의 차이, 동결 코드의 호출 경로를 검토했다. 설계 단계의
BLOCK은 해소됐다. 아래 항목은 계약 JSON을 작성하고 구현을 리뷰할 때 확인한다.

| 개정 1 발견 | 개정 2 대조 |
|---|---|
| 환경과 G0 결속 | §1-8에서 다섯 GPU 단계의 시작·재개마다 현재 환경을 수집하고 prepare와 대조하며 CUBLAS 검사도 다시 한다. §3은 G0 증거를 보관된 518판의 V9-D1 쪽으로 한정한다. |
| 실제 factory 예산 | §1-3과 §9.2에서 실제 아레나·E1 경로의 조립 결과를 첫 수 전에 비교하고 판마다 검사한다. factor 7 주입과 실제 예산 기록이 명시됐다. 후보 쪽 의도적 override 표기는 아래에 남긴다. |
| E1 평가 partial 및 verify | §5는 두 arm의 ID·hash·seed·worker·환경 등으로 행을 구별하고 manifest와 원본 행에서 gate를 다시 계산한다. 실제 결과의 완결성 확인은 아래에 구체화했다. |
| 선행 소스 경로와 커밋 | `src/hybrid/h7c_targets.py`와 equiv 실행 커밋 `80143db`가 들어갔다. equiv·e1-build·arena-a/b의 네 실행 커밋 모두 세 소스 파일이 `79a1e7c`와 일치했다. |
| 재사용 함수 결합 | §9.2 표에 suites seed 순서, 계약 ID·형식, G0 입력·경로, 실제 worker factory 결합이 들어갔다. (가)의 상수는 이번 양쪽 계약의 공통값이며, 함수별 책임 표기를 아래에 보완했다. |
| G0 완결성 | §3에서 manifest 대비 중복 없는 게임 키, 게임별 ply 목록과 518판·7,288수를 대조한다. 이전 개정의 중복 키·빈 ply 반례를 fixture 목록에 추가했다. |

#### 경미한 수정과 구현 확인

- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:47`–`:53` — 두 base agent에
  `솔버 설정 = TB_V2_VALUE`를 문자 그대로 적용하면 올바른 V9-D1이 거부된다.
  `src/analysis/tb_v2_value.py:43`의 `root_vct2_check` 기본값은 `True`지만
  `src/analysis/v9_d1.py:373`–`:376`은 후보 base의 값을 `False`로 덮고 D veto를
  조립한다. 추론 없는 CPU 조립에서 후보 base의 400/800, 루트 veto `False`, VCF table
  `True`를 확인했다. 양쪽 모두 S400 및 공통 solver 한도·옵션을 확인하되, 상대 base의
  veto `True`와 후보 base의 `False` 및 D 검사 설정을 각자의 기대 설정으로 명시한다.
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:229`–`:248` — (가)의 `e1_gate`는
  경로 분류 대신 비교 지표의 이름·방향(`scripts/v9_d_arena.py:89`–`:90`, `:779`–`:792`)을
  쓴다. `d_descriptive`와 `times_summary`는 공통 `CHECKED_ROUTES`를,
  `times_summary`는 `TIME_CAP=1.5`도 쓴다. `check_times`는 특히 고정 factor 8과
  엔진 라벨을 검사한다(`:614`–`:618`). 합성 입력에서 factor 태그가 8이면 별도 예산
  필드의 350/700은 기존 `check_times`를 통과했다. 재사용 표에 factor를 적고, 재작성하는
  `check_game`이 실제 예산 필드를 별도로 필수 대조하도록 명시한다. E1 구축에서도
  `scripts/h7r_budget2.py:585`–`:598`의 기본 control seed 대신 확인값 `20261274`를
  명시적으로 전달한다(기존 호출은 `v9_d_arena.py:1114`–`:1116`).
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:62`–`:68` — 환경 변경 때 새 실험
  SHA를 발급하는 계약 필드를 정한다. 기존 `scripts/v9_d_arena.py:138`은 승인 플래그를
  제외한 계약 본문만 해시하므로, prepare 기록과 승인 플래그만 바꾸면 SHA가 같다.
  환경 digest 또는 승인된 실행 개정 값을 해시 대상 계약 본문에 넣고, 이전 equiv partial을
  포함해 예전 환경의 행이 거부되는지 확인한다. 환경 수집 시 버전과 바이너리 외에 수치·
  시간에 영향을 주는 실행 플래그의 포함 범위도 명시한다(`scripts/h7r_p1_diag.py:42`의
  TF32·CUDA 실행 플래그 등 참조).
- **minor** `docs/h7r/v9/V9-D-CONFIRM-1-draft.md:146`–`:150`, `:256` — E1 verify
  전에 각 arm의 정확한 manifest 국면 집합, 중복 없는 행, 각 행의 실제 `runs[].seed`
  세 개가 기대 목록과 일치하는지 확인한다. 예를 들어 첫 seed 결과만 있고 행 헤더에는 정상
  seed 목록을 적은 입력을 그대로 요약하면 `scripts/e1_evaluate.py:148`–`:165`는
  분모 1을 받아들인다. 합성 입력에서 양쪽이 같은 한 실행만 있으면 gate는 `PASS`였다.
  `scripts/h7r_budget2.py:791`의 `zip`도 입력 길이가 다르면 짧은 쪽에서 끝난다. 세 seed와
  두 arm이 모두 완전한지 검증하고, 한 seed가 빠진 fixture를 거부한다.

`pgrep -af`에서 T-001 GPU 프로파일링을 확인했다. `git fetch origin`, `git diff a4186b3
3f69bb1`, `git show 3f69bb1:…`, `rg`, `git ls-tree`, `jq`, 네 실행 커밋 상대
`git diff --exit-code`와 짧은 CPU `python -c` 조립·메모리 검사를 사용했다. 실험 단계와
GPU 추론은 실행하지 않았다.
