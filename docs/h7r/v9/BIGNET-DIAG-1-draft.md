# BIGNET-DIAG-1: B4 자가대국 학습이 왜 기력으로 이어지지 않는지 기존 자료로 진단 (측정 계약)

- 작성 2026-12-28, 개정 v2.1 2026-12-28(재리뷰 PASS with minors의 3건 반영), v2 2026-12-28(Antigravity 설계 리뷰 반영: 라벨 규칙, 수 정의, Q 척도, 선택 val, S1200 시간과
  상태). 상태: **초안 v2.1, 설계 승인**(사용자 카드 2026-12-28 04:25 KST: §9 결정 7개 권고대로, "병합 후 구현"). 계약 JSON과 단계
  승인(prepare, run)은 도구(T-024) 리뷰 뒤 따로 받는다. 리뷰에서 부르던 이름은 `LEARN-DIAG-2`이다. AGENTS.md §1의 규칙(큰 망 factory는
  `bignet_*` 도구만 쓴다)에 맞추려고 계약 이름을 `BIGNET-DIAG-1`, 도구 이름을 `scripts/bignet_diag.py`로 정한다.
- 이 계약은 측정만 한다. 새 자가대국, 아레나, champion 변경은 없다. 결과는 다음 계약(아레나가 있는 학습 계약)을 고르는 데 쓴다.
- 판독은 모두 **개발 판독**이다. 기력의 확증이 아니다. 다음 계약은 새 suite 아레나로 따로 확인한다.

## 0. 근거

| 기록 | 내용 |
|---|---|
| `BIGNET-B4-1-result.md` (PR 54) | V −0.10%p `NOT_ESTABLISHED`, PV −1.83%p `WEAKER` → `GEN_NOT_STRONGER`. PV의 오프라인 val CE 1.906 → 1.699, top-1 54.9 → 57.6%는 좋아졌는데 아레나는 나빠졌다 |
| B4 아레나 쌍 기록 (`arena-v.json`, `arena-pv.json`) | 같은 오프닝끼리 PV − V −1.73%p(표준오차 0.79), 좋아짐 162 / 나빠짐 207 / 같음 831. 약해진 원인은 policy 쪽이다(사후 분석) |
| H7-c, R2, R3, LS-1, VALUE-HEAD, B4 | 자가대국 policy 학습은 매번 약해졌다. 자가대국 value 학습은 유의하게 약해진 적은 없지만 확인된 이득도 없다(c4, c5만 승격) |
| `R2-S400-VT-MEASURE-1` (64×4) | S400 루트 값의 Rapfi 고정 결과 오차가 C5 value보다 작다는 근거가 없었다(Q1, Q2 `INCONCLUSIVE`) |
| B4 `labels.json`, `split.json` | 새 자료의 value 가중치 62%가 proof 행이다. 무승부 137판(4%)이 목표 0인 행 27,681개(약 22%)를 만든다. 자가대국 라벨은 `prove_losses=False`라 가중치 1.0 증명 라벨의 82%가 이기는 쪽(+1)이다 |
| H6 v3 replay (`docs/h6/h6_1_report_v3.json`) | replay 자료는 `prove_losses=True`(끝에서 12수)로 만들었다. 자가대국 cycle 라벨과 증명 규칙이 다르다 |
| B4 `train-v.json` | B1 b의 cycle val 평균 예측 +0.068, 목표 평균 +0.016(replay val +0.097 대 +0.033). 학습 뒤에도 +0.063으로 거의 그대로다. replay 가드는 10번 평가에서 한 번도 걸리지 않았다 |

외부 리뷰 두 건(Codex, Antigravity, 2026-12-28 사용자 전달)이 공통으로 권한 것은 "같은 방식의 자가대국을 늘리기 전에, 기존 B4 자료로 학습
목표가 실제 착수 개선에 이어지는지 먼저 재라"는 것이다. 이 계약이 그 측정이다.

## 1. 질문

| | 질문 | 답이 바꾸는 것 |
|---|---|---|
| **P1 교사 품질** | champion B의 S400 탐색 최다 방문 수가 N3 prior 1순위와 다를 때, S400 쪽 수가 독립 판정(Rapfi)으로 더 좋은가 | S400 방문 분포를 policy 목표로 계속 쓸지 |
| **P2 깊은 탐색** | S1200 탐색의 수가 S400의 수와 다를 때 더 좋은가 | 더 깊은 탐색(또는 playout cap)으로 목표를 만들 가치가 있는지 |
| **P3 지표 검증** | 이 판정이 이미 결과를 아는 경우를 맞히는가: N3 prior가 H3 prior보다 좋고(B0 / B3에서 확인), PV prior가 N3보다 나쁜가(B4) | P4를 읽어도 되는지 |
| **P4 목표 분리** | proof 행을 뺀 policy(P-tree, visits 행만)의 prior 1순위가 N3 · PV보다 좋은가 | 다음 policy 계약에서 proof 행을 뺄지 |
| **V1 value 목표** | 학습 레시피만 바꾼 value 후보(§3.2)의 예측이 B1 b보다 독립 결과(Rapfi continuation)에 가까운가 | 다음 value 계약에서 어떤 변경을 아레나에 올릴지 |
| **V2 Q 목표** | S400 · S1200 루트 Q, 대국 결과 z, 그 혼합 가운데 무엇이 독립 결과에 가까운가 | z와 Q의 혼합(`VALUE-TARGET`)을 학습할 근거가 있는지 |

답하지 않는 것: 실제 기력, 승격, 다음 계약의 아레나 결과.

## 2. 표본: B4 검증 run (run 8842, 300판)

- B4 학습에 쓰지 않은 검증 run이다. 다만 train-v · train-pv의 checkpoint 선택에 쓴 자료라 개발 자료다. 독립 확인이라고 부르지 않는다.
- **집합 P (policy)**: B4 split의 policy val 가운데 `visits` 행(마스킹 뒤 정확히 3,167행). 탐색이 돈 국면이고, B4 train과 겹치는 국면
  (D4 기준)과 RenjuNet train과 겹치는 국면은 이미 빠져 있다.
- **집합 E (value)**: B4 split의 value val 가운데 `outcome` 행(마스킹 뒤 정확히 5,781행, 213대국, `split.json`). proof 행은 결과가 이미 증명되어 판정에 쓰지 않는다
  (by-kind 오차는 따로 보고한다).
- 도구는 커밋된 B4 기록(`split.json`, `labels.json`, `selfplay.json`)과 원자료(`runs/h7r/BIGNET-B4-1/`의 자가대국 journal, 라벨,
  split 결과)의 SHA-256, 그리고 V · PV checkpoint의 SHA-256을 `train-v.json` · `train-pv.json`과 대조한 뒤, 두 집합을 원자료에서
  다시 만들어 `split.json`의 행 수(3,167, 5,781)와 같아야 진행한다.
- **집합 P12 (S1200)**: P의 대국 목록을 game index 오름차순으로 정렬한 뒤 `random.Random(20262813).shuffle`로 섞어 앞에서부터 대국 단위로 더해, P 국면이 1,600개 이상이 되는 첫 대국 집합의
  P 국면 전부(§9 결정 4: 전체 P로 돌리면 약 5.3시간).
- 각 국면의 S400 결과(루트 자식 `(수, 방문, Q)`, 최종 착수, 증명된 패배수)는 자가대국 기록에 이미 있다. fast7g 실행분이지만 B4 g7이
  fast7g = fast6 = fast5 같은 수를 인증했으므로 그대로 쓴다.

## 3. 모델

### 3.1 기존 모델 (학습 없음)

| 이름 | 모델 | 쓰는 곳 |
|---|---|---|
| H3 | 동결 H3 policy (`efee4832…`) | P3 지표 검증(prior만) |
| N3 | BIGNET-B0-1 N3 policy (`dc3aea8b…`) | 기준 prior, S1200 탐색 |
| PV | B4 train-pv policy | P3, P4 비교(prior만) |
| B1 b | BIGNET-B1-1 b value (`d2d784cb…`) | 기준 value, S1200 탐색 |
| V | B4 train-v value (`e961a384…`) | V1 비교. 아레나 결과(−0.10%p)를 아는 사례 |

### 3.2 새로 학습하는 후보 (오프라인 지표만, 아레나 없음)

모든 value 후보는 B4 train-v와 같은 학습기(`h7c_train.train_value`, import만), 같은 설정(B1 b warm start, trunk 동결, 669 step, D4,
seed 20261025, replay H6 v3 50:50, 가드 1.05)으로 학습하고, **한 가지만** 바꾼다.

| 이름 | 바꾸는 것 | 겨냥한 가설 |
|---|---|---|
| VW | `w_proof = 0.3`, `w_outcome = (W_B4 − 0.3·N_proof) / N_outcome`(W_B4는 B4 train cycle 가중치 합 25,739.9, 합 보존) | proof 행이 가중치의 62%를 가져가 일반 국면 학습이 약하다 |
| VG | outcome 행이 하나 이상인 대국 수를 G_out, outcome 가중치 합을 W_out이라 할 때 대국 g의 outcome 행마다 `(W_out / G_out) / n_g`(proof 가중치 그대로, 합 보존) | 긴 무승부 대국이 목표 0 행을 과하게 만든다 |
| VL | B4 판의 증명을 H6 v3 규칙으로 다시 구한다: 지는 국면 증명은 끝 12수에서만(`last_n = 12`, `LOSS_BUDGET`). 나머지 그대로 | 이기는 쪽 증명만 가중치 1.0이라 value가 낙관적으로 치우친다. replay와 증명 규칙도 맞춘다 |
| VQ | tree 경로 outcome 행의 목표를 `0.75·z + 0.25·Q_root`로(둘 다 [−1, 1] 척도). proof 행, tree가 아닌 행은 그대로 | z의 잡음을 탐색 값으로 줄인다 |
| PT | policy: B4 train-pv와 같은 학습기(`h7r_p1_train.train_policy`, import만)와 설정에서 `proof_one_hot` 행을 train과 선택 val 모두에서 뺀다(visits 행만). 전체 optimizer step은 PV와 같은 294로 맞춘다(epochs = 294 / ⌈58,244 / 512⌉) | proof one-hot 행(22.5%)이 policy를 망친다 |

- **척도.** 학습 목표의 `Q_root = Σ N_a·Q_a / Σ N_a ∈ [−1, 1]`(방문한 루트 자식, Q는 루트 차례 쪽 관점). 점수 척도의
  `h7r_vt_measure.root_value = (Q_root + 1) / 2`는 §4.3의 값 지표에서만 쓴다. prepare는 모든 Q_root가 [−1, 1] 안인지, 흑 차례 · 백
  차례 각각 `corr(Q_root, z) > 0`인지 확인하고, 두 값의 평균과 표준편차를 기록한다.
- **VQ의 목표.** `h6_value_cache`는 목표가 −1 / 0 / 1이 아니면 거부하므로, 캐시 파일은 그대로 두고 학습 직전 메모리의 train 목표
  텐서(float32)만 바꿔 `train_value`에 넘긴다.
- **VL의 라벨.** `h7c_labels.build`(고정)는 `last_n`을 0으로 넘겨 모든 수에 지는 국면 증명을 돌리므로 H6 v3 규칙과 다르고 오래
  걸린다. 그래서 도구가 `build_h6_labels._proofs_chunk`(과제 다섯째 원소 `last_n = 12`, `LOSS_BUDGET`)와 `h6_labels.game_rows`를 직접
  부른다(둘 다 import만). 국면 (대국, ply)은 B4와 같으므로 B4 split의 run 분할과 국면별 마스크를 그대로 다시 적용하고, 종류가 바뀐 행
  수, by-kind 수, 예산이 끊긴 수를 기록한다.
- **선택 val은 모든 value 후보에서 B4 원본 그대로**(cycle val의 원래 라벨과 H6 v3 replay val). 바꾸는 것은 train뿐이다. 그래서
  `objective = 0.5·cycle_wmse + 0.5·replay_wmse`의 뜻이 후보마다 같다. 학습 내부 `union_masking` 탈락은 0이어야 한다(아니면 `STOP_SPLIT`).
- 후보 checkpoint와 metadata의 SHA-256, 학습 기록(평가 10회, 선택된 step)을 남긴다. 학습기의 `NO_CANDIDATE`(평가 10회가 모두 가드를
  넘음, 곧 eligible 0건)가 나오면 그 후보는 판독에서 빼고 그렇게 기록한다.

## 4. 측정

### 4.1 S1200 탐색 (P2, V2)

- champion B(N3 + B1 b)를 **fast5, S1200**(k = 24)으로 집합 P12의 각 국면에서 한 번 탐색한다. fast5를 쓰는 까닭: 큰 망의
  fast6 · fast7g 인증 키는 S400뿐이고, S1200 인증(R1)을 따로 하면 시간이 더 든다. fast5는 기준 실행판이라 인증이 필요 없다.
  - factory: `analysis.tb_v3_bignet.make_agent('fast5', 24, …)`(BIGNET-B2-1 factory, 수정 없음). fast5는 기준 실행판이라 인증 키가
    필요 없고, `g0_passed`는 커밋된 B2 g0 기록(`G0_PASS`)에서 읽는다. `allowed_models`는 champion B의 모델 해시 하나다.
  - **국면마다 독립 실행**: 국면마다 새 agent 상태(E4-v2 cooldown 비움)로, B4 자가대국과 같은 seed 규칙(`derive_seed(game_seed,
    color)`)을 쓴다. 대국의 다른 수를 거치지 않으므로 원래 대국의 cooldown과는 다를 수 있다(그래서 S1200에서 tree가 아닌 경로가 나올 수
    있고, 그 국면은 따로 센다). 재개와 재현 점검도 국면 단위다.
  - 기록: 루트 자식 `(수, 방문, Q)`, 증명된 패배수(`h7c_targets.proven_losses`), 최종 착수, 트리 선택, 경로. tree가 아닌 경로로
    끝난 국면, 그리고 tree여도 `visit_distribution`이 비는 국면(방문한 자식이 모두 증명된 패배수)은 P2 (주) 분모에서 빠지고 따로 센다.
- 재현 점검: 끝난 뒤 P12의 (대국, ply) 순서로 처음 20국면을 새 프로세스에서 다시 탐색해 기록과 같아야 한다(다르면 `STOP_RUNTIME`).
- worker 8, 메모리 점검과 멈춤 감시는 B4 도구의 규칙(MemTotal 18 GiB 문턱, 30분 무진행 시 워커 종료, 기록 없이 종료)을 그대로 쓴다.

### 4.2 Rapfi 판정 (P1–P4, V1, V2)

- R2-D4 · R2-S400-VT-MEASURE-1의 Rapfi 판정을 그대로 쓴다. identity(실행 파일 · 모델 · 설정 SHA, rule 4, `max_node=300`, thread 1,
  응답 상한 600초)는 R2-D4 계약의 값과 같아야 한다. 분기마다 새 프로세스, 모든 continuation을 재생 검증, INVALID 규칙 `h7r-invalid-v1`.
- **수 분기**(P1–P4): 국면 하나와 고정 수 하나. 고정 수를 둔 뒤 양쪽을 Rapfi가 끝까지 둔다. 점수는 고정 수를 둔 쪽 기준(승 1, 무
  0.5, 패 0). 같은 (국면, 수)는 한 번만 둔다. 후보 수의 정의:
  - **prior 1순위**(N3, H3, PV, PT): 엔진이 PUCT prior에 쓰는 것과 같은 `RootPolicy` 단일 방향 출력, 합법수 마스킹 softmax(흑 금수
    제외), 동률은 (확률 큰 순, row, col).
  - **목표 1순위**(S400, S1200): policy 목표와 같은 `h7c_targets.visit_distribution(visits, proven_losses)`(증명된 패배수 제외)의
    최다 방문 수, 동률은 (방문 많은 순, Q 큰 순, row, col).
  - **최종 착수**(S400은 자가대국 기록의 `engine_move`, S1200은 탐색 기록): 루트 전술 검사 뒤 실제로 두는 수.
- **위치 분기**(V1, V2): 집합 E의 각 국면에서 고정 수 없이 Rapfi가 끝까지 둔 결과 r(차례 쪽 점수).
- 판정 대상 수는 Rapfi 결과를 보기 전에 정해진다(모델 출력과 기록만으로).

### 4.3 지표

**수 지표 (P1–P4).** 두 후보 a, b의 수가 다른 국면만 모아 `delta = score(a) − score(b)`의 평균. 미해결 분기는 R2-D4와 같이
하한 · 상한으로 계산한다(`h7r_d4.selection_stats`). 구간은 **대국 단위 bootstrap**(국면을 대국으로 묶어 다시 뽑기) 20,000회의 2.5 / 97.5
백분위수, seed 20262812. bootstrap의 대국 집합은 그 판독의 분모에 행이 하나 이상 있는 대국이다. 모든 판독 기록에 구간,
서로 다른 수의 개수, 대국 수를 남긴다.

| 판독 | 비교 (a − b) | 분모 |
|---|---|---|
| P1 | S400 목표 1순위 − N3 prior 1순위 | P에서 두 수가 다른 국면 |
| P2 (주) | S1200 목표 1순위 − S400 목표 1순위 | P12에서 두 수가 다른 국면 |
| P2 (보조) | S1200 최종 착수 − S400 최종 착수, S1200 목표 1순위 − N3 prior 1순위 | 같음 |
| P3 | N3 − H3 prior, PV − N3 prior | 각각 두 수가 다른 국면 |
| P4 | PT − N3 prior, PT − PV prior | 각각 두 수가 다른 국면 |

**값 지표 (V1, V2).** 값은 차례 쪽 점수 척도 `(v + 1) / 2`. 국면마다 `d = (v_B1b − r)² − (v_X − r)²`, 양수면 X가 r에 더 가깝다. 구간은
위와 같은 대국 단위 bootstrap. 네트워크 값은 엔진과 같은 **D4 8방향 평균**(`ValueLeaf`)이다. X는 V, VW, VG, VL, VQ(배포할 수 있는 value), 그리고 정보용으로 S400 Q_root, S1200 Q_root, z,
`0.75·z + 0.25·Q_root`, `0.5·z + 0.5·Q_root`(tree 국면만). S400 Q_root는 E의 tree 국면에서, S1200 Q_root는 E ∩ P12의 S1200 tree
국면에서만 있으므로, S1200 Q_root는 그 분모에서 S400 Q_root · B1 b와 나란히 따로 보고한다.

**서술 지표 (판정 없음).**
- policy(N3, H3, PV, PT, 집합 P와 RenjuNet val): 모델끼리 prior 1순위가 다른 비율, prior 1순위가 엔진 후보 집합 밖인 비율,
  P12에서 `KL(π_S1200 ‖ p)`와 S1200 상위 3수에 준 확률 합, 엔트로피, 1순위 확률, 엔진 후보 집합(`candidate_limit` 20) 안의 확률 질량, 후보 집합
  안에서 다시 정규화한 S400 목표 CE, 증명된 패배수에 준 확률, RenjuNet val NLL과 top-1.
- value(B1 b, V, 후보들, B4 value val): 차례 색별 `평균 예측 − 평균 목표`, 포화율(`|v| > 0.95`), outcome 행 · proof 행 따로 wMSE,
  국면 단위와 대국 단위 가중치 합. 방문한 루트 자식이 셋 이상인 P12 국면에서 자식 국면의 value 순위와 S1200 자식 Q 순위의 Kendall τ.

## 5. 판독 규칙 (결과를 보기 전에 고정)

| 판독 | 규칙 |
|---|---|
| P1 | 하한 > 0 `VISITS_BETTER`, 상한 < 0 `VISITS_WORSE`, 그 밖 `VISITS_UNCLEAR` |
| P2 | 같은 규칙으로 `DEEPER_BETTER` / `DEEPER_WORSE` / `DEEPER_UNCLEAR` (S1200 − S400 기준) |
| P3 | `N3 − H3`의 하한 > 0 **이고** `PV − N3`의 점추정 < 0이면 `METRIC_VALID`, 아니면 `METRIC_UNPROVEN`. PV의 약화가 1순위 밖(2–5순위 분포)에서 왔다면 이 지표는 못 잡으므로, 서술 지표(KL, 상위 3수 확률 합)를 함께 적는다 |
| P4 | `METRIC_VALID`일 때만 읽는다. `PT − N3`와 `PT − PV`의 점추정이 둘 다 > 0이면 `PT_PROMISING`, 아니면 `PT_NOT_PROMISING` |
| V1 | 후보마다 하한 > 0 `CLOSER`, 상한 < 0 `FARTHER`, 그 밖 `UNCLEAR`. `CLOSER`이고 **B4 원본 cycle val outcome 5,781행**의 wMSE(원래 라벨, 모든 후보 같은 행)가 B1 b보다 크지 않으면 `VALUE_PROMISING` |
| V1 점검 | V(아레나 −0.10%p)가 `CLOSER`로 나오면 "Rapfi 값 지표가 기력을 과대 예측한다"고 기록하고, `VALUE_PROMISING` 후보는 개발 아레나(§7)를 거쳐야만 확증 아레나로 간다 |
| V2 | 정보용. 혼합 목표 각각의 구간을 보고하고, `VQ`의 V1 판독과 함께 쓴다 |

- `STOP_RUNTIME`(모델 · 입력 · identity 불일치, 재현 실패, CUDA 오류), `STOP_ILLEGAL`(반칙)이면 판독 없이 멈춘다. 미해결 분기가
  분모의 5%를 넘는 판독은 `UNRESOLVED`로 둔다.
- 최소 표본: 판독마다 서로 다른 수 100개 이상, 30대국 이상. 모자라면 그 판독은 `TOO_FEW`.

## 6. 단계와 시간

| 단계 | 하는 일 | 예상 시간 (RTX 5070, worker 8) |
|---|---|---|
| prepare | 입력 SHA 대조(B4 기록 · 원자료 · 모델 · B2 g0 기록 · Rapfi identity), 집합 P · E · P12 재구성과 행 수 대조, Q 척도 · 부호 점검, smoke(S1200 8국면 = worker 8 한 배치, Rapfi 수 분기 2개 · 위치 분기 2개) | 15–25분 |
| train | VW, VG, VQ, VL(재라벨링 포함), PT 학습 | 1–1.5시간 |
| search | S1200 champion B fast5, 집합 P12 약 1,600국면, 재현 점검 20국면 | 약 2.7시간 |
| rapfi | 수 분기(예상 4,000–7,000개)와 위치 분기(5,781개) | 약 1시간 |
| judge | 네트워크 평가, 통계, 판독 | 10–20분 |

- 합계 약 **5.5–6.5시간**(전체 P로 S1200을 돌리면 약 8–9시간). 아레나는 없다. S1200 시간은 B2 실측의 fast5 큰 망 **tree 수**
  평균 16.00초 × 3 ≈ 48초/국면에서 추정했다(P는 모두 tree 국면이다). prepare smoke 뒤 다시 적는다.
- 원자료(탐색 journal, 분기 기록, 후보 checkpoint)는 `runs/h7r/BIGNET-DIAG-1/`에 두고 커밋하지 않는다. 단계 기록, 로그, manifest를
  커밋한다. RenjuNet 파생 자료는 커밋하지 않는다.
- 재개: search와 rapfi는 국면 · 분기 단위 journal로 이어서 한다(같은 실행 identity만). 메모리 부족은 exit 2, 멈춤은 exit 3, 둘 다 기록 없이 종료한다(B4와 같음).

## 7. 결과에 따른 다음 계약 (미리 적어 둠, 구속력 없음)

| 결과 | 다음 |
|---|---|
| P1 `VISITS_WORSE` 또는 `VISITS_UNCLEAR` | S400 방문 분포를 policy 목표로 쓰는 실험을 멈춘다. P2가 `DEEPER_BETTER`이면 깊은 탐색 목표(또는 playout cap)를 별도 계약으로 검토 |
| P1 `VISITS_BETTER`, P4 `PT_PROMISING` | `POLICY-TARGET`: PT를 개발 아레나(200쌍) → 새 suite 1,200쌍 확증 |
| P1 `VISITS_BETTER`, P4 `PT_NOT_PROMISING` | policy 학습 방법(학습량, trunk 미세조정 범위, replay) 쪽을 진단 |
| P3 `METRIC_UNPROVEN` | 이 수 지표로 policy 후보를 거르지 않는다. 다음 계약은 아레나로만 판정 |
| V1 `VALUE_PROMISING` 후보 1–2개 | `VALUE-RECIPE`: 그 후보들로 개발 아레나 → 확증 아레나(Holm) |
| V1 모두 `UNCLEAR` / `FARTHER` | 동결 trunk 위 value head 미세조정은 한계로 보고, trunk 일부 해제 또는 지도학습 · 망 확대 쪽을 검토 |

개발 아레나와 확증 아레나는 오프닝 suite를 나눈다(VALUE-HEAD-1 → CONFIRM-1에서 효과가 줄어든 전례).

## 8. 위험과 한계

- **Rapfi의 판정력**: `max_node=300` Rapfi가 champion B보다 약하면 판정 잡음이 크다. P3(이미 아는 사례)로 지표가 쓸 만한지 먼저 본다.
- **prior 1순위 ≠ 탐색 결과**: policy의 좋고 나쁨은 탐색 안에서 나타나므로, prior 1순위 판정만으로 아레나를 예측하지 못할 수 있다.
  그래서 P3 검증 없이는 P4를 읽지 않는다.
- **선택 편향**: value 후보와 V는 같은 val로 checkpoint를 골랐다(목표는 z와 proof이지 Rapfi 결과가 아니어서 편향은 작다고 본다).
- **여러 후보**: value 후보 다섯 개를 같은 기준으로 본다. 판독은 다음 계약에 올릴 후보를 고르는 용도이고, 확증은 다음 계약의 Holm
  아레나가 한다.
- **R2와의 차이**: R2-S400-VT-MEASURE-1은 64×4, S50 경합 국면, H-dev였다. 이번은 128×10 champion B, B4 val run이다. 결과를 직접
  비교하지 않는다.

## 9. 사용자 결정 (권고)

1. **계약 이름과 factory**: `BIGNET-DIAG-1`, 도구 `scripts/bignet_diag.py`. S1200은 B2 factory `make_agent`(fast5, k 24)로 돌리고 새
   factory는 만들지 않는다. AGENTS.md는 바꾸지 않는다(`bignet_*` 규칙 안). — 권고: 승인
2. **표본**: B4 검증 run의 policy val visits 행(3,167)과 value val outcome 행(5,781). — 권고: 승인
3. **독립 판정**: R2-D4의 Rapfi identity와 규칙 그대로. — 권고: 승인
4. **S1200 탐색 범위**: P12(대국 단위 표본 약 1,600국면, 약 2.7시간). 전체 P(3,167국면)는 약 5.3시간, 빼면 P2와 S1200 Q가
   없어진다. — 권고: P12
5. **학습 후보 다섯**: VW(proof 0.3, 합 보존), VG(대국 균등, 합 보존), VL(지는 국면 증명, H6 v3의 끝 12수 규칙), VQ(λ 0.25,
   [−1, 1] 척도), PT(visits만, 294 step). 선택 val은 모두 B4 원본. — 권고: 승인
6. **판독 규칙**(§5): 대국 단위 bootstrap 95%, P3 지표 검증을 통과해야 P4를 읽음, V 점검. — 권고: 승인
7. **다음 계약 표**(§7)는 참고용이며 구속력이 없다. — 권고: 승인

## 10. 도구 (승인 뒤 T-024)

- `scripts/bignet_diag.py`: `prepare`, `train`, `search`, `rapfi`, `judge`, `verify [--records-only]`, `write-contract`.
- `scripts/bignet_diag_run.sh`: 활성 실행 점검, frozen 점검(`check_track_b_frozen.py`), 단계 순서, 기록 커밋 · 푸시(B4 러너와 같은 방식).
- `tests/test_bignet_diag.py`: 집합 재구성(3,167 / 5,781), P12 표본, 가중치 공식(VW, VG의 합 보존, outcome 없는 대국), Q 척도와
  부호, 수 정의와 동률 규칙(증명된 패배수 제외), VL 과제의 `last_n = 12`, 선택 val 불변, 수 분기 키와 중복 제거, 대국 단위 bootstrap,
  판독 규칙 표, STOP 처리, records-only 검증.
- import만 하는 고정 소스: `analysis.tb_v3_bignet`, `scripts/bignet_b4.py`(집합과 마스크), `h7c_train`, `h7r_p1_train`,
  `build_h6_labels`(`_proofs_chunk`) · `h6_labels`(`game_rows`), `h6_value_cache`, `h7c_targets`, `h7r_vt_measure` · `h7r_d4` · `h7r_evidence`(Rapfi 분기와 검증), `hybrid.progress`.
- 계약 `docs/h7r/v9/BIGNET-DIAG-1/bignet-diag-contract.json`(승인 플래그 `prepare`, `run`).
