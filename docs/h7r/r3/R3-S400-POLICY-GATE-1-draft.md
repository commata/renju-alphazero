# R3-S400-POLICY-GATE-1: on-policy S400 자가대국 policy 학습 오프라인 gate 계약 초안 (승인)

- 작성일: 2026-12-05. 상태: **승인(2026-12-05, 단계 1), 재승인(같은 날, 아래). 계약 JSON 고정, 모든 단계 실행 승인**. 계획상 위치: `docs/h7r/v9/V9-ENTRY-2.md` §4의 P2a.
- **재승인 (2026-12-05, 브랜치 `feat/v9`)**: 승인 커밋 `49d1120`의 실험 SHA `d205950f616c…`가 `fdb6d12`의 sources 형식 수정(`h7r_p1.Guard`가 읽는 list 형식, 고정 SHA 갱신)으로 **`1b025ba2eb097acb21105d8e6ee51c97b813d93560efa6ac70ced857d03c957c`**로 바뀌었다. 학습·평가·gate 내용은 그대로다. v9 브랜치 정리에서 네 단계(prepare·train·eval·gate) 승인을 **이 실험 SHA에 대해 다시 확인**한다. 이전 SHA로 만든 단계 기록은 없다.
- 관련 결정: `R3-S400-REARENA-1`은 `INCONCLUSIVE`로 "policy 학습 보류, VALUE_ONLY 유지"를 정했다. 이 계약은 그 질문(예산 불일치)을 다시 판정하지 않는다. **학습 자료가 바뀐 새 질문**(S400이 직접 둔 대국, 3배 양)을 오프라인 지표만으로 먼저 걸러내는 것이다. 사용자가 2026-12-05 계획 범위에 포함했고, 계약 승인은 별도다.
- 범위: 학습과 오프라인 평가만 한다. 대국 아레나(P2b)는 이 gate를 통과한 뒤 별도 계약으로 연다.

---

## 0. 무엇이 새로운가 (정정 포함)

- 이전 policy 실험(`R2-S400-TRAIN`, `R2-S400-PRESERVE-1`, `R3-POLICY-LOOP-1`)도 S50 자가대국 국면을 **S400으로 재탐색한 방문 분포**를 목표로 썼다. 그러니 "S400 목표" 자체는 새롭지 않다.
- 새로운 것은 두 가지다.
  1. **on-policy 궤적**: S400 actor가 직접 둔 대국이라, S400이 실제로 가는 국면 분포에서 목표를 얻는다(이전은 S50이 간 국면).
  2. **양**: `R3-S400-ACTOR-1` c1–c3 합계 방문 행 55,456개, 증명 one-hot 행 16,986개(이전 R3 사이클당 학습 행 약 2.1–2.5만 개의 약 3배).
- 이전 L1은 자기 검증셋에서 S400 목표 top-1을 0.4835 → 0.4927(+0.9%p) 올렸지만 아레나에서 champion을 넘지 못했다. 따라서 이 gate는 **H3보다 나은지**뿐 아니라 **L1보다 의미 있게 더 나아졌는지**를 요구한다.

## 1. 학습 (R3-POLICY-LOOP-1 §4 / R2-S400-TRAIN 설정 그대로, 자료만 다름)

| 항목 | 값 |
|---|---|
| 초기 모델 · KL teacher · guard 기준 | 원본 H3 (`efee483284df`) |
| 자료 | c1–c3 `policy_rows.jsonl.gz` train split 합 (방문 행: S400 방문 분포, 증명 행: one-hot). 각 cycle 기록 SHA로 확인 |
| 설정 | batch 512, 2 epoch(step = round(2 × ceil(train 행 / 512))), lr 2e-4, wd 1e-4, min lr 0.05, kl_lambda 0.5, D4 증강, 평가 10회, BN eval |
| 선택 | guard(RenjuNet val top-1이 H3보다 0.02 이내)를 통과한 평가 중 cycle val objective 최소. 없으면 `NO_CANDIDATE` |
| 학습 seed | 1개. 계약 고정 때 registry 충돌 검사로 배정 |
| 결정론 설정 | R2-S400-TRAIN gate와 같음 |

## 2. 오프라인 평가

- **보류 검증셋**: c1–c3 val split 합(대국 단위, 학습과 겹치지 않음). 방문 행과 증명 행을 따로 집계한다.
- **비교 모델**: H3, L1(`R3-POLICY-LOOP-1` c1 후보 `d7ebb40bdb21`), 후보 P. 세 모델을 같은 검증셋에서 잰다.
- **지표**: S400 목표 top-1(`top1_vs_target_mode`), S400 방문 분포와의 CE·KL, 증명 행 top-1, RenjuNet val top-1(guard).
- **E1 전술**: `TB-V3-BUDGET-2`의 E1 표본(45국면 × 3 seed, fast5 B2 truth)에서, 후보 policy + c5 value를 S400으로 돌려 H3 + c5와 비교한다.
- 차이의 95% 구간은 대국 단위 bootstrap으로 보고한다(seed는 계약 고정 때 배정).

## 3. Gate (사전 고정, 모두 만족해야 PASS)

| # | 항목 | 기준 |
|---|---|---|
| G1 | S400 목표 top-1 개선 | P − H3 ≥ **+2.0%p**, 그 차이의 95% 하한 > 0 |
| G2 | L1보다 나은 개선 | (P − H3) − (L1 − H3) ≥ **+1.0%p** (같은 검증셋) |
| G3 | 원래 실력 보존 | RenjuNet val top-1 하락 ≤ 2%p (선택 규칙이 보장, 다시 확인) |
| G4 | 전술 비퇴보 (S400) | rescue_rate ≥ H3, veto_recall ≥ H3, false_veto ≤ H3, unsound_witness = 0 |

- **PASS**: P2b 아레나 계약 초안을 연다(후보 policy + c5 value 대 champion, 양쪽 S400, `O1-dev-i`·`O1-dev-j` 1,200쌍, `R3-S400-WINDOW-1` §3과 같은 통계·판정). P2b는 따로 승인받는다.
- **FAIL**: 이 구조(동결 TB-V3, 64ch 4-block)에서 policy 학습 트랙을 닫는다. policy가 루트 후보를 추가할 수 없다는 구조적 한계(`V9-ENTRY-2` §1.3)와 함께, v9 후보 생성(C1·C2) 방향의 근거로 기록한다.
- 오프라인 지표가 아레나 강도를 보장하지 않는다(L1 사례). 이 gate는 **필요조건**일 뿐이다.

## 4. 단계와 비용

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| prepare | 입력 기록·모델·설정 SHA, frozen 검사 | 수 분 |
| train | 2 epoch, 평가 10회 | 약 30–60분 (GPU) |
| eval | 세 모델 오프라인 지표 + E1 (S400) | 약 30분 |
| gate | §3 기계 판정 | 수 분 |

- 도구: `hybrid.h7r_p1_train.train_policy`를 그대로 호출하는 새 스크립트. 동결 파일과 기존 계약 도구는 건드리지 않는다.

## 5. 결과 (2026-12-06, 실험 SHA `1b025ba2eb09…`): `FAIL`

- 기록: `docs/h7r/r3/R3-S400-POLICY-GATE-1/` 의 `prepare.json`·`train.json`·`eval.json`·`gate.json`과 `stage-logs/`.
- 학습: `CANDIDATE`, 274 step(약 152초), 최선 checkpoint는 마지막 step. 검증 top-1은 step 110 무렵부터 약 0.52–0.527에서 정체했다.

| 항목 | 기준 | 결과 | 통과 |
|---|---|---|---|
| G1 | P − H3 ≥ +2.0%p, 하한 > 0 | **+1.98%p** (하한 +1.03%p) | ✗ (점추정이 0.02%p 모자람) |
| G2 | (P − H3) − (L1 − H3) ≥ +1.0%p | **+0.30%p** | ✗ |
| G3 | RenjuNet val top-1 하락 ≤ 2%p | 0.56%p 하락 | ✓ |
| G4 | E1 비퇴보 | 두 모델 모두 15/15, 12/12, false_veto 0, unsound 0 | ✓ |

- S400 visits 검증셋(111판, 1,973국면) top-1: H3 0.4916, L1 0.5084, P 0.5114. L1 − H3 = +1.67%p [0.59, 2.93], P − L1의 구간 [−0.72, 1.27]이 0을 포함한다. 새 자료(S400 on-policy 3,000판)가 L1에 더 얹은 것은 측정 오차 안이다.
- RenjuNet top-1: H3 0.5241, L1 0.5169, P 0.5185.
- E1의 `inconsistent_runs` 45(BUDGET-2는 42)는 구조적인 보고 항목이며 판정에 쓰지 않는다.

**판정과 다음 단계(§3 규칙 그대로).** 동결 TB-V3의 64ch 4-block 구조에서 policy 학습 트랙을 닫는다. G1은 경계선이지만 G2가 분명히 미달이라, 문턱 근처의 우연이 아니라 "자료를 바꿔도 policy가 더 나아지지 않는다"로 읽는다.

**V9-OBSERVE-1과 함께 본 해석 (서술).**
- FAIL은 원래 v9 후보 생성(C1·C2) 쪽 근거로 넘기기로 했다. 그런데 관측에서 C1은 5.8%, C2는 0%로 주원인이 아니다(`V9-OBSERVE-1` §8). 그래서 이 FAIL이 v9 방향에 주는 영향은 작다.
- 학습 쪽 몫인 C3(방문 열세)는 26.7%로 문턱을 넘었다. 그중 19/23은 VCT2 veto의 UNKNOWN 통과(C4-vct2)와 겹치므로 탐색 쪽 B1-vct2로도 다룰 수 있다. 순수하게 학습에만 남는 몫은 작다.
- 학습 쪽에 남은 입력은 P1(`R3-S400-WINDOW-1`, value window, 미실행)이다.
