# T-003: V9-D-ARENA-1 result review and the next step

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (records and verdict computation) / user (decision) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-003-d-arena-result` |
| Status | review (results written; Codex recomputation PASS with minors, fixed; the user's decision pending) |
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

- [ ] All stage records verified; the verdict recomputed by Codex from the committed records.
- [ ] Section 14.2 written; the user has decided the next step.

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
