# LEARN-SCALE-1: 세대당 S400 자가대국 판수 곡선 (value 학습) 계약 초안

- 상태: **초안 v2 (미승인).** 실행·기록은 아무것도 하지 않았다. 사용자가 §9의 결정 항목을 승인한 뒤 도구를 구현하고, Codex 리뷰를 거쳐 계약 JSON을 고정한다. 계약 초안 JSON(`docs/h7r/v9/LEARN-SCALE-1/learn-scale-contract.draft.json`)은 `approved`가 모두 `false`다.
- 작성일: 2026-12-13
- 근거:
  - 계획: `docs/h7r/v9/V9-POST-LEARN-PLAN.md` §5(판수 곡선), §6(시간 단축), §7(결정 항목)
  - 외부 조사: `docs/h7r/research/SELFPLAY-SCALE-1.md`(T-002, 이 실험을 위해 쓴 조사) §6.1, `docs/h7r/research/RL-SURVEY-1.md` §5
  - 직전 실험: `R3-S400-ACTOR-1`(S400 actor, 사이클당 1,000판, 3사이클 +1.08 / +0.50 / +0.71%p, 모두 `NOT_ESTABLISHED`, `END_BUDGET`)
  - 실행판: `V9-FAST6-1` 결과(`docs/h7r/v9/V9-FAST6-1-draft.md` §6.1, S400 자가대국 시간당 598판, fast5의 약 2.6배)
  - 사용자 전달 검토(2026-12-13): actor (가) TB-V3 + fast6, champion 모델 차이, 1,000판 대조군, 조기 중단 없음
- 범위: R3 개발 실험. champion, canonical, 웹은 바꾸지 않는다. `STRONGER`도 독립 확인 후보일 뿐이다.
- 작업 파일: `docs/agents/tasks/T-011-learn-scale.md`
- v2 변경: 리뷰 지적(fast6 G2 인증 value `a0fcccc4…` ≠ ACTOR-1 시작 champion C5 `4e28a62a…`)에 답해 시작 모델을 못박고(§2, §5.1), fast6 인증이 어디까지 C5에 넘어오는지와 필요한 재인증을 §5에 다시 썼다. 계약 초안 JSON을 추가했다.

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
| 시작 모델 | H3 policy (`efee4832…`, meta `5648b7fb…`) + **C5 value** (`runs/h7c/c5/value/best.pt`, `4e28a62a…`, meta `1fcb49ea…`) | ACTOR-1 계약의 `start`와 같다. fast6 인증 기록 네 개가 쓴 value(H6 v3 `a0fcccc4…`, meta `51fd3fa4…` = `tb_v3.MODELS`)와 **다르다**. 그래서 §5의 재인증을 거친다 |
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

## 5. fast6과 모델: 시작 모델과 재인증

### 5.1 시작 모델 (리뷰 지적에 대한 답)

- 리뷰 지적은 맞다. `docs/h7r/v9/V9-FAST6-1/g2.json`의 `models.value_checkpoint_sha256`는 `a0fcccc4…`(H6 v3, `tb_v3.MODELS`)이고, `docs/h7r/r3/R3-S400-ACTOR-1/actor-contract.json`의 `start.value.value_checkpoint_sha256`는 `4e28a62a…`(C5)다. policy는 둘 다 H3 `efee4832…`로 같다.
- **이 실험은 H3 + C5에서 출발한다.** 자가대국 actor, 학습의 parent value, 주 판정의 상대(champion)가 모두 H3 + C5다. 이유: (1) ACTOR-1 세 사이클의 고정 상대이자 현재 연구 champion이 C5다. (2) 1,000판 조건이 ACTOR-1 c1의 재현이 되려면 같은 출발점이어야 한다(§1). (3) H6 v3에서 출발하면 재인증은 필요 없지만, 과거 학습 기록과 끊기고 champion이 바뀐다(§9 결정 1의 대안 B).
- 따라서 fast6 인증은 그대로 쓸 수 없고, 아래 재인증을 계약 안에서 한다.

### 5.2 fast6 인증이 C5로 넘어오는 범위

| 인증 기록 | 쓴 모델 | C5·후보로 넘어오나 |
|---|---|---|
| G0-b shadow (`g0_shadow.json`) | 표준(H6 v3) | 아니다. 같은 국면이라도 모델이 다르면 트리가 다르다 |
| G0-c 후보 생성 대조 (`g0_candidates.json`) | 모델 없음(후보 생성 C 대 Python) | **넘어온다.** 모델과 무관한 국면 함수다 |
| G1 아레나 재생 (`g1.json`) | 표준 | 아니다 |
| G2 S400 자가대국 60판 (`g2.json`) | 표준 | 아니다 |

- 지연 확장이 정확하다는 논리는 "같은 국면이면 policy·value가 같은 값을 낸다"는 전제만 쓰므로 같은 구조의 어떤 체크포인트에도 성립한다. 하지만 인증은 실측으로 하는 것이 이 프로젝트의 규칙이고, 모델이 바뀌면 지나는 국면과 트리 모양이 달라진다. 그래서 모델에 걸린 G2를 C5와 아레나에 나갈 후보로 다시 잰다.
- 이 재인증은 **계약 안의 기록**이다. `tb_v3_fast6_evidence.check_fast6_evidence`는 표준 모델(`tb_v3.MODELS`)만 인정하므로 고치지 않고, 재인증 기록은 `learn_scale.py verify`가 검사한다. fast6의 runtime hash(`b1baf662…`)와 소스는 바뀌지 않는다. `canonical`·웹·벤치마크는 그대로 fast5다.

### 5.3 재인증 검사 (R1–R3)

모든 검사는 `scripts/fast6_g2.py`의 비교 규칙을 따른다: 대국 기록에서 시간 필드(`seconds`, `game_seconds`)와 identity 필드를 빼고 fast5 기록과 한 글자도 다르지 않아야 한다. fast5 쪽은 fast6 binding이 없는 별도 process에서 돈다(`rt30.fast6.frozen_bindings()`).

- **R1 (prepare, 출발 모델): C5-G2.** H3 + C5로 G2와 **같은 60판**(측정 시드 8800, cycle 1, index 10–69, `g2.json`의 `games.derived`와 같은 파생 시드)을 fast5와 fast6으로 둔다. 60판 모두 같아야 통과. 시간 비율(fast6 / fast5 트리 시간)도 기록하지만 서술용이다(G2의 0.6 기준은 판정에 쓰지 않는다). 자가대국 actor와 champion이 둘 다 H3 + C5이므로, 학습 자료 10,500판과 champion 쪽 아레나 수의 근거가 R1 하나다.
- **R2 (eval, 아레나 후보):** 아레나에 나가는 후보마다(필수: 10,000판·1,000판, 선택 아레나를 하면 3,000판·5,000판) 같은 60판 검사를 아레나 전에 한다. 오프라인 지표만 내는 후보는 탐색을 하지 않으므로 검사하지 않는다.
- **R3 (아레나 표본 검사):** G2는 자가대국 opening만 보았고 아레나는 suite opening에서 시작한다. 그래서 각 아레나가 끝난 뒤 그 아레나의 첫 20쌍(40판, 두 suite에서 각 10쌍)을 fast5로 다시 두고 fast6 기록과 비교한다(G1과 같은 재생 방식). 모두 같아야 그 아레나의 판정을 쓴다.
- **실패하면:** 해당 모델·단계에 `STOP_RUNTIME`을 적고 실험을 멈춘다. fast5로 다시 할지는 사용자가 새 결정(계약 재승인)으로 정한다. 자동으로 fast5로 넘어가지 않는다.
- **비용:** R1·R2는 검사당 약 25분(G2 실측: fast5 60판 15.5분, fast6 6.0분, 모델 적재 포함 여유), R3는 아레나당 약 15분(fast5 S400 40판). 필수 경로 합계 약 1.8시간.
- 모든 기록에 fast5·fast6 runtime hash, 모델 SHA 네 개(policy·value 체크포인트와 metadata), 파생 시드 목록, 원본 대국 파일의 SHA-256을 남긴다.

### 5.4 후보 모델용 fast6 S400 factory

- 새 모듈 `src/analysis/tb_v3_fast6_net.py`가 `scripts/fast6_g2.py`의 `make_fast6_budget_agent`와 같은 구성을 만든다: `tb_v3.check_identity`, `tb_v3_net.check_models`(경로, 구조, value leaf SHA), `track_b_guard.check_runtime_sources`, `tb_v3_fast5.check_sources`, `tb_v3_fast6.check_sources`, `tb_v3_fast6.check_bound(PARTS)`, 그다음 `MCTSV8Agent(**TB_V2_VALUE, **budget(8), **ENGINE_OPTIONS)` + `E4v2AttackAgent(attack=True, config=tb_v3.ATTACK)`.
- 차이는 하나: R1·R2를 통과한 모델 SHA 목록(계약 기록에서 읽는다)에 없는 value 체크포인트는 거부한다. 그래서 재인증 없이 fast6으로 도는 모델이 생기지 않는다.
- `fast6_g2.py`(인증 기록의 도구)와 fast6 runtime 파일, `tb_v3_net.py`는 고치지 않는다. 함수를 import하지 않고 같은 구성을 새 모듈에 둔다(스크립트 import를 피하고, 거부 규칙을 넣기 위해서).

## 6. 아레나와 판정

- **아레나 구성:** S400 대 S400, 새 suite 둘(각 600쌍, 합 1,200쌍), worker 6, CUDA, 양쪽 모두 fast6 + §5.4 factory(R1·R2를 통과한 모델만). suite는 이 계약 전용으로 새로 만든다. ACTOR-1의 `O1-dev-e/f`는 세 번 쓰였으므로 쓰지 않는다. suite 시드·아레나 시드·bootstrap 시드는 새 시드 레지스트리에서 정하고 prepare가 충돌을 검사한다. 아레나 시드는 v2 블록(`h7r_seeds.ARENA_SEEDS`, 9101–9140)의 남은 번호에서 고른다(초안 JSON은 9134–9137을 가안으로 적었다. 구현 때 레지스트리 검사로 확정).
- 아레나 판정은 그 아레나의 R3가 통과해야 쓴다. R3 실패는 `STOP_RUNTIME`.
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
| prepare | 모델·config·replay 캐시·시드 검사, 빈 runs 폴더, R1 C5-G2 60판(§5.3) | 약 35분 |
| suites | 새 suite 둘(각 600쌍) 생성 | 기존 suite 도구 기준 수 분 |
| selfplay-val | 검증 500판 | 약 0.8시간 |
| selfplay-train | 학습 10,000판 | 약 16.7시간 |
| labels, cache | 10,500판 라벨과 조건별 캐시 | 약 0.5시간 이하. ACTOR-1 c1 라벨(1,000판, 39,196국면, worker 12)의 증명 단계가 0.6분이었다. 캐시 시간은 기록이 없어 첫 실행에서 잰다 |
| train | 네 조건 | 합계 약 1.5–2시간(1,000 + 3,000 + 5,000 + 10,000 = 19,000판 분량, 계획의 WINDOW-1 추정 3,000판 약 15분에 비례. ACTOR-1 학습 로그에는 시간 기록이 없다) |
| eval | 오프라인 지표(네 조건), R2 후보 검사 2회(10,000·1,000판) | 약 1.3시간 |
| arena-main | 10,000판 대 champion, 1,200쌍 + R3 20쌍 | 약 3.5–4시간(fast6 추정) + 15분 / 약 9시간(fast5 기준 ACTOR-1 600쌍 4.5시간 × 2) |
| arena-aux | 10,000판 대 1,000판, 1,200쌍 | 같음 |
| judge | 판정 기록 | 수 분 |

- 합계(선택 아레나 제외): 약 28–32시간. 아레나의 fast6 시간은 추정이다(첫 아레나에서 확인).
- 자가대국 시간은 G2 실측(시간당 598판, 표준 모델)에서 낸 값이다. C5 모델은 대국 길이가 조금 다를 수 있다.
- 운영 값(계약 밖): 실행 전 worker 6과 8을 짧게 비교한다(§9 결정 7). worker 수는 대국 내용을 바꾸지 않는다(`REPRO_PASS`, `SWEEP_PASS`). 8이 빠르면 자가대국과 아레나에 8을 쓴다. 계약은 실행에 쓴 worker 수를 기록만 한다.

## 8. 도구와 파일

- 새 파일(구현 단계, 승인 뒤):
  - `scripts/learn_scale.py`: 단계 도구(prepare, suites, selfplay-val, selfplay-train, labels, cache, train, eval, arena-main, arena-aux, judge, verify). 기존 h7c 도구를 import해서 쓰고, 고정 소스는 고치지 않는다.
  - `scripts/learn_scale_run.sh`: 데스크톱 runner. 단계마다 기록을 커밋하고 push한다(V9-D-CONFIRM-1 runner와 같은 방식).
  - `src/analysis/tb_v3_fast6_net.py`: 후보 모델용 fast6 S400 factory(§5.4, 재인증 통과 모델만).
  - `src/hybrid/learn_scale_seeds.py`: 시드 레지스트리(run seed 8821 / 8822, suite·아레나·bootstrap 시드), 충돌 검사.
  - `tests/test_learn_scale.py`
- 고치는 기존 파일:
  - `AGENTS.md` §1: (1) LEARN-SCALE-1을 `feat/v9`에서 한다는 브랜치 규칙, (2) 후보 모델은 `tb_v3_net`(fast5)과 이 계약의 `tb_v3_fast6_net`(fast6, `learn_scale` 도구만)으로만 돈다는 규칙, (3) fast6 인증은 표준 모델에 대한 것이고, 다른 value 체크포인트로 fast6을 쓰려면 그 모델의 same-move 재인증(이 계약의 R1–R3 같은 것)이 계약 안에 있어야 한다는 규칙.
  - `docs/h7r/v9/V9-POST-LEARN-PLAN.md`: fast6 뒤 갱신(일정, actor 결정).
- 고치지 않는 파일: 동결 엔진·runtime 파일 전부, `h7c_selfplay.py`, `h7c_labels.py`, `h7c_train_value.py`, `src/hybrid/h7c_train.py`, `h7c_arena.py`, `h7c_budget.py`, `build_h6_value_cache.py`, `tb_v3_net.py`, `canonical.py`.
- 계약 초안 JSON: `docs/h7r/v9/LEARN-SCALE-1/learn-scale-contract.draft.json`(`status: draft`, `approved` 전부 `false`). 승인 뒤 `learn_scale.py write-contract`가 `learn-scale-contract.json`을 새로 쓰고, 초안 JSON은 기록으로 남긴다(ACTOR-1과 같은 방식).
- 기록: `docs/h7r/v9/LEARN-SCALE-1/<stage>.json`, 실행 파일은 `runs/h7r/LEARN-SCALE-1/`(git 무시). RenjuNet 유래 자료는 커밋하지 않는다.

## 9. 결정이 필요한 항목

1. **actor와 시작 모델:** TB-V3 + fast6, S400.
   - **A (권고):** H3 + C5에서 출발하고 §5.3의 재인증(R1 출발 모델, R2 아레나 후보, R3 아레나 표본)을 한다. 추가 비용 약 1.8시간.
   - B: H3 + H6 v3(fast6 인증 모델)에서 출발한다. R1이 필요 없지만 champion이 C5에서 바뀌고 ACTOR-1 c1 재현이 아니게 된다. 후보에는 R2·R3가 여전히 필요하다.
   - C: 학습 자가대국과 아레나 모두 fast5로 한다. 재인증이 필요 없지만 자가대국 약 45시간(G2 fast5 실측 시간당 232판으로 10,500판), 아레나 약 18시간으로 늘어난다.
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

- 2026-12-13, 사용자 전달 리뷰: "fast6 G2 인증 value 체크포인트(`a0fcccc4…`)가 ACTOR-1 시작 champion C5(`4e28a62a…`)와 다르다." 확인 결과 맞다(`g2.json` `models`, `actor-contract.json` `start`). v2에서 시작 모델을 H3 + C5로 못박고(§5.1), 인증이 넘어오는 범위(§5.2)와 재인증 R1–R3(§5.3), 재인증 통과 모델만 받는 factory(§5.4)를 적었다. §9 결정 1에 대안 B·C를 적었다.
