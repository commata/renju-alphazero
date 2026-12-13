# LEARN-SCALE-1: 세대당 S400 자가대국 판수 곡선 (value 학습) 계약 초안

- 상태: **초안 (미승인).** 실행·기록은 아무것도 하지 않았다. 사용자가 §9의 결정 항목을 승인한 뒤 도구를 구현하고, Codex 리뷰를 거쳐 계약 JSON을 고정한다.
- 작성일: 2026-12-13
- 근거:
  - 계획: `docs/h7r/v9/V9-POST-LEARN-PLAN.md` §5(판수 곡선), §6(시간 단축), §7(결정 항목)
  - 외부 조사: `docs/h7r/research/SELFPLAY-SCALE-1.md`(T-002, 이 실험을 위해 쓴 조사) §6.1, `docs/h7r/research/RL-SURVEY-1.md` §5
  - 직전 실험: `R3-S400-ACTOR-1`(S400 actor, 사이클당 1,000판, 3사이클 +1.08 / +0.50 / +0.71%p, 모두 `NOT_ESTABLISHED`, `END_BUDGET`)
  - 실행판: `V9-FAST6-1` 결과(`docs/h7r/v9/V9-FAST6-1-draft.md` §6.1, S400 자가대국 시간당 598판, fast5의 약 2.6배)
  - 사용자 전달 검토(2026-12-13): actor (가) TB-V3 + fast6, champion 모델 차이, 1,000판 대조군, 조기 중단 없음
- 범위: R3 개발 실험. champion, canonical, 웹은 바꾸지 않는다. `STRONGER`도 독립 확인 후보일 뿐이다.
- 작업 파일: `docs/agents/tasks/T-011-learn-scale.md`

---

## 0. 한 줄 요약

H3 + C5 champion에서 출발해, TB-V3 + fast6 S400 자가대국 10,000판을 한 번 두고 앞에서부터 1,000 / 3,000 / 5,000 / 10,000판을 잘라 각각 value를 한 번 학습한다. 같은 검증 500판으로 오프라인 곡선을 그리고, **10,000판 대 champion**(주 판정)과 **10,000판 대 1,000판**(필수 보조 판정)을 S400 1,200쌍 아레나로 판정한다.

## 1. 질문과 해석

- **질문:** 한 세대 value 학습에서 세대당 S400 자가대국 판수를 1,000에서 10,000으로 늘리면 value 품질과 기력이 좋아지는가? 오프라인 지표의 곡선은 어디서 꺾이는가?
- **해석의 범위:** 학습량 규칙이 epoch 고정(§4)이므로 판수가 늘면 학습 step도 같은 비율로 는다. 결과는 **데이터와 학습량을 함께 늘린 효과**다. 표본당 재사용률(행당 3회 노출)은 모든 조건이 같다(`SELFPLAY-SCALE-1` §6.1 2번).
- **1,000판 조건의 뜻:** `R3-S400-ACTOR-1` c1과 같은 actor(TB-V3 S400 + H3 + C5)·같은 학습 recipe·같은 판수다. 다른 것은 대국 시드와 검증셋(§4)뿐이다. 그래서 1,000판 조건은 ACTOR-1 c1의 재현이기도 하다.
- **주 판정이 보는 것:** 10,000판 모델이 champion보다 강한가(학습 뒤 기력 상승).
- **보조 판정이 보는 것:** 같은 출발점에서 10,000판이 1,000판보다 강한가(판수 확대의 직접 효과). 주 판정만으로는 "학습을 했다"와 "판수를 늘렸다"가 갈리지 않는다.

## 2. 무엇이 같고 무엇이 다른가

| 항목 | 값 | 비고 |
|---|---|---|
| 엔진 | TB-V3 (`d0ef0da6…`), 동결 | 바꾸지 않는다 |
| 실행판 | **fast6** (`b1baf662…`, cuda) | 인증 범위 밖의 모델(C5, 학습 후보)에 쓰므로 §5의 동일성 검사를 거친다 |
| 자가대국 예산 | S400 (factor 8, 400 / 800) | ACTOR-1과 같다 |
| 시작 모델 | H3 policy (`efee4832…`) + **C5 value** (`4e28a62a…`, meta `1fcb49ea…`) | ACTOR-1의 시작 champion과 같다. fast6 G2 인증 모델(H6 v3 `a0fcccc4…`)과 다르다 |
| 자가대국 규칙 | `h7c_selfplay.play_game` 그대로: opening 무작위 2수(radius 2), 처음 4수 온도 1.0 샘플링, 목표 `h7c-target-v1` | ACTOR-1과 같다 |
| 라벨·캐시 | `h7c_labels.py`(from_ply 5, outcome 0.1, proof 1.0, fast4 probe) → `build_h6_value_cache.py` | ACTOR-1과 같다. 분할만 §4 |
| 학습 | `h7c_train_value.py`, `configs/h7c/c1_value.json`(epochs 3, batch 1024, D4 증강, lr 2e-4), VALUE_ONLY, trunk·policy head 동결, cycle : replay(H6 v3 캐시) = 50 : 50, seed 20261025, 10회 평가 중 선택 규칙 그대로 | ACTOR-1과 같다 |
| 바뀌는 것 | **학습 자료의 판수**(1,000 / 3,000 / 5,000 / 10,000, 같은 자가대국의 접두) | 단일 변수 |

- replay 섞기: 학습기는 epoch마다 cycle train 행 전부와 같은 수의 replay train 행(H6 v3 캐시 268만 행에서 비복원 추출)을 섞는다. 10,000판 조건(약 37만 행 예상)도 replay가 충분하다. 판수가 늘면 보는 replay 행도 같이 는다. 이것도 "데이터와 학습량을 함께 늘린 효과"에 포함한다.

## 3. 자료

- **학습 자가대국:** run seed **8821**, cycle 1, game index 0–9,999. 대국 시드와 opening 시드는 `h7c_selfplay.game_seed` / `opening_seed`로 index마다 독립 파생된다(`check_seeds` 통과 필수). 접두 부분집합은 index 앞에서부터 자른다: 1,000 ⊂ 3,000 ⊂ 5,000 ⊂ 10,000.
- **검증 자가대국:** run seed **8822**, cycle 1, index 0–499, 같은 actor. 학습 자료와 겹치지 않는다. 네 조건이 모두 같은 500판을 쓴다.
- 두 시드는 지금까지 쓴 학습 run seed(8801–8814)와 겹치지 않고, 측정 시드 8800과 다르다. prepare가 예약 시드·suite 시드와의 충돌을 검사한다.
- 생성 순서: 검증 500판을 먼저, 그다음 학습 10,000판을 index 순서대로 묶음 단위로 생성한다. 중간에 멈춰도 재개 파일로 이어 간다.
- 조기 중단 규칙은 **두지 않는다**(§9 결정 3). 10,000판까지 생성한다. 5,000판 시점의 오프라인 지표는 기록만 하고 진행을 바꾸지 않는다.

## 4. 학습과 오프라인 평가

- **분할:** 각 조건은 자기 접두 판 전부를 train으로 쓰고, 공통 검증 500판을 val로 쓴다(test 없음). 기존 recipe의 게임 단위 5% 무작위 분할(ACTOR-1 c1은 val 47판)과 다르다. 조건마다 다른 val로 선택하면 판수 효과와 val 잡음이 섞이므로, 선택 규칙의 cycle val과 오프라인 곡선 모두 공통 500판을 쓴다(§9 결정 5).
- **학습량:** epoch 고정(3.0). step 수는 train 행 수에 비례한다.
- **선택 규칙:** recipe 그대로(10회 균등 평가, `replay_val.weighted_mse ≤ 1.05 × parent`인 것 중 objective 최소). 조건별 후보가 없으면 그 조건은 `NO_CANDIDATE`로 기록한다.
- **오프라인 지표 (네 조건 모두, 학습 뒤 별도 평가 단계):**
  - 공통 검증 500판: weighted MSE, 부호 정확도
  - H6 v3 replay val: weighted MSE(퇴보 감시)
  - **train weighted MSE**: 선택된 모델로 자기 train 자료 전체를 증강 없이 평가한다. 학습기(`h7c_train.py`, 고정 소스)는 train loss를 남기지 않으므로 학습 뒤 평가 단계에서 계산한다. `val − train` 차이를 과적합 지표로 기록한다(`SELFPLAY-SCALE-1` §6.1 1번, KataGomo 0.05 기준 참고).
  - 판수 대 지표 곡선과 로그 간격 기울기(서술용).
- 오프라인 지표는 판정에 들어가지 않는다(서술). 판정은 §6의 아레나만으로 한다.

## 5. fast6과 모델: 동일성 검사

fast6은 TB-V3 + 표준 모델(H6 v3)로 인증됐다. 지연 확장과 후보 생성 C의 정확성은 이론상 모델과 무관하지만(같은 국면이면 CPU policy와 value가 같은 출력을 낸다는 전제만 쓴다), 이 계약은 인증 밖의 모델을 쓰므로 짝 검사를 둔다.

- **후보 모델용 fast6 S400 factory:** 새 모듈(가칭 `src/analysis/tb_v3_fast6_net.py`)이 `tb_v3_net`의 모델 검사(`check_models`: 경로, 구조, value leaf SHA)와 fast6 검사(`tb_v3_fast6.check_sources`, `check_bound`)를 거쳐 `MCTSV8Agent(**TB_V2_VALUE, **budget(8), **ENGINE_OPTIONS)` + `E4v2AttackAgent`를 만든다. `scripts/fast6_g2.py`의 `make_fast6_budget_agent`와 같은 구성이다. fast6 runtime 파일과 `tb_v3_net.py`는 고치지 않는다.
- **검사 대상과 시점:**
  1. prepare: H3 + C5로 fast5 대 fast6 S400 자가대국 20판(측정 시드 8800, cycle 2, index 0–19)
  2. 학습 뒤 각 후보(네 조건): 같은 20판 검사를 아레나 전에
- **통과 조건:** 20판의 기록이 시간·identity 필드를 빼고 모두 같아야 한다(G2와 같은 비교). 다르면 그 모델은 fast6으로 쓰지 않고 실험을 멈춘다(`STOP_RUNTIME`).
- 비용: 검사당 약 8분(fast5 20판 약 5분 + fast6 약 2분).
- 모든 기록에 runtime hash와 모델 SHA 네 개를 따로 남긴다.

## 6. 아레나와 판정

- **아레나 구성:** S400 대 S400, 새 suite 둘(각 600쌍, 합 1,200쌍), worker 6, CUDA, 양쪽 모두 fast6 + 후보 factory. suite는 이 계약 전용으로 새로 만든다. ACTOR-1의 `O1-dev-e/f`는 세 번 쓰였으므로 쓰지 않는다. suite 시드·아레나 시드·bootstrap 시드는 새 시드 레지스트리에서 정하고 prepare가 충돌을 검사한다.
- **통계:** 쌍(opening pair) 단위, suite 가중 50 : 50, percentile bootstrap 20,000회, 단측 α = 0.025(ACTOR-1과 같다).
- **주 판정 (사전 등록): 10,000판 후보 대 champion(H3 + C5).**
  - 하한 > 0: `STRONGER` (독립 확인 후보)
  - 상한 < −0.02: `WEAKER`
  - 그 밖: `NOT_ESTABLISHED`
  - 반칙: 후보 반칙 > 0 또는 상대 반칙 쌍 > 0이면 `STOP_ILLEGAL`
- **필수 보조 판정: 10,000판 후보 대 1,000판 후보.** 같은 기준으로 `STRONGER` / `WEAKER` / `NOT_ESTABLISHED`를 적는다. 주 판정과 별개의 가설이며, 다중 비교 보정은 하지 않고 두 판정을 모두 보고한다(§9 결정 6).
- **선택 아레나 (3,000판, 5,000판 대 champion):** 주 판정이 `STRONGER`일 때만, 오프라인 곡선을 본 뒤 사용자가 정한다. 서술용이며 판정 규칙에 들어가지 않는다.
- 10,000판 조건이 `NO_CANDIDATE`면 주 판정은 `END_NO_CANDIDATE`다. 1,000판 조건이 `NO_CANDIDATE`면 보조 판정은 champion을 1,000판 자리에 둔다(같은 출발점이므로).

## 7. 단계와 예상 시간 (데스크톱, worker 6)

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| prepare | 모델·config·replay 캐시·시드 검사, 빈 runs 폴더, C5 동일성 검사(§5) | 약 15분 |
| suites | 새 suite 둘(각 600쌍) 생성 | 기존 suite 도구 기준 수 분 |
| selfplay-val | 검증 500판 | 약 0.8시간 |
| selfplay-train | 학습 10,000판 | 약 16.7시간 |
| labels, cache | 10,500판 라벨과 조건별 캐시 | 약 0.5시간 이하. ACTOR-1 c1 라벨(1,000판, 39,196국면, worker 12)의 증명 단계가 0.6분이었다. 캐시 시간은 기록이 없어 첫 실행에서 잰다 |
| train | 네 조건 | 합계 약 1.5–2시간(1,000 + 3,000 + 5,000 + 10,000 = 19,000판 분량, 계획의 WINDOW-1 추정 3,000판 약 15분에 비례. ACTOR-1 학습 로그에는 시간 기록이 없다) |
| eval | 오프라인 지표, 후보 동일성 검사 4회 | 약 1시간 |
| arena-main | 10,000판 대 champion, 1,200쌍 | 약 3.5–4시간(fast6 추정) / 약 9시간(fast5 기준 ACTOR-1 600쌍 4.5시간 × 2) |
| arena-aux | 10,000판 대 1,000판, 1,200쌍 | 같음 |
| judge | 판정 기록 | 수 분 |

- 합계(선택 아레나 제외): 약 27–31시간. 아레나의 fast6 시간은 추정이다(첫 아레나에서 확인).
- 자가대국 시간은 G2 실측(시간당 598판, 표준 모델)에서 낸 값이다. C5 모델은 대국 길이가 조금 다를 수 있다.
- 운영 값(계약 밖): 실행 전 worker 6과 8을 짧게 비교한다(§9 결정 7). worker 수는 대국 내용을 바꾸지 않는다(`REPRO_PASS`, `SWEEP_PASS`). 8이 빠르면 자가대국과 아레나에 8을 쓴다. 계약은 실행에 쓴 worker 수를 기록만 한다.

## 8. 도구와 파일

- 새 파일(구현 단계, 승인 뒤):
  - `scripts/learn_scale.py`: 단계 도구(prepare, suites, selfplay-val, selfplay-train, labels, cache, train, eval, arena-main, arena-aux, judge, verify). 기존 h7c 도구를 import해서 쓰고, 고정 소스는 고치지 않는다.
  - `scripts/learn_scale_run.sh`: 데스크톱 runner. 단계마다 기록을 커밋하고 push한다(V9-D-CONFIRM-1 runner와 같은 방식).
  - `src/analysis/tb_v3_fast6_net.py`: 후보 모델용 fast6 S400 factory(§5).
  - `src/hybrid/learn_scale_seeds.py`: 시드 레지스트리(run seed 8821 / 8822, suite·아레나·bootstrap 시드), 충돌 검사.
  - `tests/test_learn_scale.py`
- 고치는 기존 파일:
  - `AGENTS.md` §1: (1) LEARN-SCALE-1을 `feat/v9`에서 한다는 브랜치 규칙, (2) 후보 모델은 `tb_v3_net`(fast5)과 이 계약의 `tb_v3_fast6_net`(fast6, `learn_scale` 도구만)으로만 돈다는 규칙.
  - `docs/h7r/v9/V9-POST-LEARN-PLAN.md`: fast6 뒤 갱신(일정, actor 결정).
- 고치지 않는 파일: 동결 엔진·runtime 파일 전부, `h7c_selfplay.py`, `h7c_labels.py`, `h7c_train_value.py`, `src/hybrid/h7c_train.py`, `h7c_arena.py`, `h7c_budget.py`, `build_h6_value_cache.py`, `tb_v3_net.py`, `canonical.py`.
- 기록: `docs/h7r/v9/LEARN-SCALE-1/<stage>.json`, 실행 파일은 `runs/h7r/LEARN-SCALE-1/`(git 무시). RenjuNet 유래 자료는 커밋하지 않는다.

## 9. 결정이 필요한 항목

1. **actor와 시작 모델:** TB-V3 + fast6, S400, H3 + C5 champion. (권고, 사용자 전달 검토와 같음)
2. **판수 조건:** 1,000 / 3,000 / 5,000 / 10,000. (권고)
   - `SELFPLAY-SCALE-1` §6.1 3번은 조기 중단 규칙의 함정 때문에 등비 간격(1,250 / 2,500 / 5,000 / 10,000)을 권했다. 이 초안은 조기 중단을 두지 않으므로 그 함정이 없고, 1,000판이 ACTOR-1 c1과 같은 판수라 과거 기록과 바로 이어진다. 그래서 1,000 / 3,000 / 5,000 / 10,000을 권한다.
3. **조기 중단:** 두지 않는다. 10,000판까지 생성한다(추가 비용 약 8.4시간). (권고)
4. **학습량:** epoch 고정(3.0). (권고)
5. **검증셋과 분할:** 공통 검증 500판(run seed 8822)을 네 조건의 선택 규칙과 오프라인 곡선에 같이 쓴다. 각 조건의 접두 판은 전부 train이다. (권고)
6. **판정:** 주 판정 10,000판 대 champion, 필수 보조 판정 10,000판 대 1,000판, 아레나는 각 1,200쌍. 3,000·5,000판 아레나는 주 판정 `STRONGER`일 때만 선택. 보조 판정에 다중 비교 보정을 하지 않는다. (권고)
7. **worker:** 기본 6. 실행 전 6과 8을 운영 측정으로 비교하고 빠른 쪽을 쓴다. (권고)
8. **WINDOW-1:** 폐기하지 않고 "여러 actor 자료 섞기" 실험으로 보류한다.
9. **브랜치:** `feat/v9`. `AGENTS.md` §1을 §8대로 고친다.
10. **다음 실험:** V9-D1 교사 효과(actor만 V9-D1로 바꾸는 단일 변수 실험)는 이 실험 뒤 별도 계약. 그 준비(V9-D1 후보 모델 factory, V9-D1 + fast6 인증)는 병행할 수 있다. fast7은 학습 재개와 독립적으로 진행한다.

## 10. 리뷰와 순서

1. 사용자 승인(§9) → 2. 도구 구현과 시험 → 3. Codex 코드 리뷰 → 4. `write-contract`로 계약 JSON 고정(실험 SHA) → 5. 사용자가 runner로 실행 → 6. Claude가 결과 문서와 판정을 쓴다.

## 11. 검토 기록

(없음)
