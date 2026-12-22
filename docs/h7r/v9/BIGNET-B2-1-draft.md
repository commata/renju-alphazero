# BIGNET-B2-1 계약 초안: 큰 망(N3 + B1 value)의 런타임 측정

- 상태: **초안 v3, 설계 승인 (2026-12-23 00:11 KST, 사용자 결정 카드: §9 일곱 항목 모두 권고대로, 병합 후 구현).** 계약 JSON과
  단계 실행 승인은 아직 없다. v1 독립 설계 리뷰(Antigravity)와 v2 Codex 설계 리뷰(BLOCK: Major 3, Minor 2)를 반영했다(§10). 계약 JSON은 도구가 Codex 리뷰를 통과한 뒤에 쓴다(실행 승인은 별도).
- 계획: `docs/h7r/v9/V9-BIGNET-PLAN.md` §3 B2, §4 (런타임과 인증), §5 (B3 판정 기준)
- 앞 단계:
  - BIGNET-B0-1 `GO` (N3 128×10 policy, `docs/h7r/v9/BIGNET-B0-1-result.md`)
  - BIGNET-B1-1 `PASS` (N3 trunk 위 8×128 value, `docs/h7r/v9/BIGNET-B1-1-result.md`)
- 기준 브랜치: `feat/v9`. 과제 파일: T-021 (도구), 리뷰어: Codex

## 0. 한 줄 요약

N3 policy와 B1 value를 TB-V3 엔진에 얹는 새 factory를 만든다. 엔진 코드는 바꾸지 않는다. 그다음 세 가지를 한다.
- **G0:** 새 factory가 엔진을 바꾸지 않았는지 같은 수로 확인한다(S50은 canonical agent와, S400은 기록된 LEARN-SCALE-1 R1
  게임과).
- **R1:** N3 모델로 fast5와 fast6이 같은 수를 두는지 재인증한다.
- **측정:** 큰 망 S400 한 수에 걸리는 시간과, H3의 S400 / S600 / S800 / S1200 시간을 같은 조건에서 잰다.

결과로 B3 아레나의 "같은 시간" 상대 예산과, B3 전에 GPU policy가 필요한지를 정한다. 강도는 재지 않는다.

## 1. 질문

1. 큰 망 S400 한 수는 H3 S400보다 몇 배 걸리는가? 이 값과 가장 가까운 H3 예산은 S600 / S800 / S1200 중 무엇인가?
2. fast6(lazy expansion과 C 후보 생성기)이 큰 망에서도 같은 수를 두는가? 두면 얼마나 빨라지는가?
   - lazy expansion은 policy 호출을 줄인다. 큰 망에서 policy 비용이 커지므로 이득이 커질 것으로 예상한다.
3. 이 속도로 B3(같은 시뮬레이션 아레나 + 같은 시간 아레나)를 지금 하드웨어에서 감당할 수 있는가? 감당할 수 없다면
   B3 전에 B급 런타임(GPU policy)이 필요한가?

## 2. 모델과 런타임

| 쪽 | policy | value | 비고 |
|---|---|---|---|
| 큰 망 (B) | B0 N3 `dc3aea8b…` (128×10, CPU, 스레드 1) | B1 b 2단계 best (`runs/h7r/BIGNET-B1-1/b/sp/best.pt`, 8×128, CUDA) | SHA 출처는 아래 |
| H3 기준 | H3 `efee4832…` (64×4) | C5 `4e28a62a…` (1×64) | 지금 아레나의 champion 쪽 |
| H3 + 새 head (서술) | H3 | B1 a 2단계 best (8×128) | B3 대조군 후보, S400에서만 잰다 |

- **SHA 출처 (prepare가 기록끼리 대조한다):**
  - N3 `best.pt`: B0 `train-n3.json`과 B1 `prepare.json`(arm b `checkpoint_sha256`)이 같아야 한다.
  - N3 `best.json`: B0 기록에는 없으므로 B1 `prepare.json`(arm b `metadata_sha256`, `7f2bdafa…`)에서 읽는다.
  - B1 a / b value의 `best.pt`와 `best.json`: B1 `sp-a.json` / `sp-b.json`의 후보 기록에서 읽는다.
  - H3, C5, H6v3: `tb_v3.MODELS`와 LEARN-SCALE-1 / VALUE-HEAD-1 계약에 고정된 값.
- **엔진:** TB-V3 (`tb_v3.ATTACK`, `tb_v2_value` 설정) 그대로. 바뀌는 것은 모델과 예산(시뮬레이션 수)뿐이다.
- **런타임:**
  - fast5: 기준판. 새 factory의 기본 경로이다.
  - fast6: 정확한 속도 개선이다. 다만 인증은 canonical 모델에만 있으므로 N3 모델로 재인증한다(R1).
  - fast6g / fast7 / fast7g: 이 계약에서 쓰지 않는다. value CUDA Graph는 망 모양이 바뀌면 graph를 새로 잡아야 하고, 인증도
    canonical 모델에 묶여 있다(AGENTS.md §1). 필요하면 B3 뒤에 별도 런타임 단계로 한다(§9 결정 1).
- **GPU policy:** 이 계약에서 만들지 않는다. B급 최적화라 비열등 아레나가 필요하다(계획서 §4). §4.2의 규칙으로 필요 여부만
  판정한다.

### 2.1 새 factory `analysis.tb_v3_bignet`

- 지금 후보 모델 통로(`tb_v3_net`, `tb_v3_fast6_net`, `tb_v3_head_net`)는 모두 H3 trunk 동결을 확인하므로 N3를 받을 수 없다.
- 새 factory는 versioned factory이다. 엔진과 런타임 검사(`tb_v3.check_identity`, `track_b_guard.check_runtime_sources`,
  fast5 / fast6 binding 검사)는 `tb_v3_head_net`과 같은 순서로 한다. 다른 점은 모델 검사이다.
  - **policy:** `RootPolicy`로 읽는다. 메타데이터 `config`의 `(channels, blocks)`가 허용 목록 `{(64, 4) H3, (128, 10) N3}`에
    있어야 한다.
  - **value:** `ValueLeaf`(H6-2a 메타데이터)로 읽는다. value head `(value_channels, value_hidden)`이 허용 목록
    `{(1, 64), (8, 128)}`에 있어야 한다.
  - **짝 검사:** policy와 value의 `(board_size, input_planes, channels, blocks, policy_channels)`가 같아야 한다. value
    체크포인트의 trunk와 policy head 텐서는 짝지은 policy 체크포인트와 비트 단위로 같아야 한다.
  - **부모 검사:** value 메타데이터의 `parent_h3_checkpoint_sha256`은 필수이다(H6 학습기, `h7c_train_value`,
    `bignet_b1`이 모두 기록한다). 이 값은 `tb_v3.MODELS`(H3)가 아니라 **짝지은 policy의** `policy_checkpoint_sha256`과
    같아야 한다. 키가 없거나 다르면 거부한다.
  - 받는 모델 SHA는 호출자가 계약과 기록에서 읽어 넘긴다. factory 안에서 정하지 않는다.
  - 모델 신원은 4개 SHA(policy / value의 체크포인트와 메타데이터)로 기록한다.
- **예산:** `factor` k는 `{1, 8, 12, 16, 24}`만 받는다. 설정은 `{**TB_V2_VALUE, **h7c_budget.budget(k)}`(k = 1은 TB_V2_VALUE
  그대로, simulations 50 / tactical 100)이다. 만든 agent의 실제 예산을 `check_budget(agent, k)`로 확인하고, 모든 게임의
  `worker_identity`에 예산을 기록한다. 단위 시험도 둔다.
- **런타임 분리:** fast5 agent와 fast6 agent는 한 프로세스에 함께 둘 수 없다(`tb_v3_head_net`과 같은 검사). 그래서 모든
  단계는 런타임마다 별도 프로세스(풀)에서 돈다. 한 아레나 worker의 두 agent는 같은 런타임이어야 한다(`value_head`와 같은 규칙).
- 진입점은 둘이다. 허용 조합은 미리 고정한다.

  | 진입점 | stage | 런타임 | k | 모델 (policy, value) | 인증 표시 |
  |---|---|---|---|---|---|
  | `make_gate_agent` | prepare | fast5, fast6 (별도 프로세스) | 8 | (N3, B1 b) | `uncertified=True`, 1판 시간 시험 전용 |
  | `make_gate_agent` | g0 | fast5 | 1 | (H3, H6v3) | G0-a 대상 |
  | `make_gate_agent` | g0 | fast5, fast6 | 8 | (H3, C5) | G0-b 대상 |
  | `make_gate_agent` | r1 | fast5, fast6 | 8 | (N3, B1 b) | R1 대상 |
  | `make_gate_agent` | measure | 아래 §3.3의 런타임 규칙 | 8, 12, 16, 24 | §3.3의 구성 | 인증 키(아래)에 없으면 `uncertified=True` |
  | `make_agent` | (B3 이후) | fast5 또는 fast6 | 8, 12, 16, 24 | 계약 허용 모델 | 아래 규칙 |

  - `uncertified=True` agent는 시간 측정에만 쓴다. 같은 수 인증이 없어도 한 수당 시간은 잴 수 있기 때문이다. 아레나에는
    절대 쓰지 않는다. prepare의 1판 시험은 인증에도 공식 측정에도 들어가지 않는다.
- **인증 키:** fast6 인증은 (모델 신원 4개 SHA, 런타임 해시, 예산 k)의 조합 단위이다. 모델 쌍만으로는 열리지 않는다.
  - 이 계약에서 생길 수 있는 fast6 인증 키는 (N3 + B1 b, fast6, k = 8) 하나뿐이다(R1 통과 시).
  - 기존 인증 키: (H3 + C5, fast6, k = 8)은 LEARN-SCALE-1 R1에 있다. 다른 k는 인증되지 않았다.
  - `make_agent(..., passed)`는 fast6일 때 `passed`에 정확히 그 키가 있어야 만든다. B3가 S600 이상을 fast6으로 쓰려면 B3
    계약 안에서 그 예산으로 R1을 다시 통과해야 한다.
  - fast5는 기준판(정의상의 구현)이므로 같은 수 인증 대상이 아니다. `make_agent`는 계약 허용 모델과 허용 k에 대해 fast5
    agent를 만든다. 다만 G0-a와 G0-b가 통과한 factory에서만이다.
- canonical이 아니다. 웹, 벤치마크, `analysis.canonical`은 바뀌지 않는다. AGENTS.md §1에 한 줄이 는다(§9 결정 6).

## 3. 단계

### 3.1 G0: factory 동치 (같은 수)

- 이 검사는 새 factory의 엔진 경로가 기존 경로와 같다는 증거이다. 큰 망에 대해서는 아무것도 말하지 않는다.
- 게임 집합은 G2의 앞 20판이다(측정 시드 8800, cycle 1, index 10–29). 수 하나라도 다르면 STOP이고, 그 뒤 단계는 하지 않는다.
- **G0-a (S50):** 새 factory를 canonical 모델(H3 + H6v3 `a0fcccc4…`), k = 1, fast5로 만들고 canonical fast5 agent
  (`analysis.canonical`, S50 고정)와 20판을 각각 둔다. 모든 수가 같아야 한다.
  - 기존 후보 통로(`tb_v3_head_net` 등)는 AGENTS.md §1에서 쓸 수 있는 도구가 정해져 있어 여기서 쓰지 않는다. canonical
    agent는 기준으로 쓸 수 있다.
- **G0-b (S400):** 새 factory를 H3 + C5, k = 8로 fast5와 fast6 각각 만들어 같은 20판을 둔다. 결과를 LEARN-SCALE-1 R1의 원본
  게임(`runs/h7r/LEARN-SCALE-1/recert/r1.jsonl.gz`, SHA `bcea53b9…`, LEARN-SCALE-1 `prepare.json`과 대조)의 같은 index와
  비교한다. 시간과 신원 키를 뺀 게임 기록(`learn_scale.compare_passes`와 같은 규칙)이 같아야 한다.
  - 이것으로 k > 1 예산 병합과 비-canonical value 적재 경로가 기존 경로(`h7c_budget.make_budget_agent`)와 같다는 것을 확인한다.
  - 원본 파일이 없거나 SHA가 다르면 G0-b는 `STOP_RUNTIME`이다(그 뒤 단계 없음).
### 3.2 R1: N3 모델의 fast5 = fast6 재인증

- 큰 망(B), k = 8로 G2와 **같은 60판**(측정 시드 8800, cycle 1, index 10–69)을 fast5와 fast6으로 각각 둔다. 8 worker이다.
  60판 모두 같아야 통과이다(LEARN-SCALE-1 R1과 같은 방식: 신원 확인 뒤 시간 뺀 게임 기록 비교).
  - 시작 전에 CUDA 장치와 `no_cublas()` 조건을 `learn_scale._check_device`와 같은 방식으로 확인한다.
  - G2 시드(8800)는 `h7c_selfplay.check_seeds`의 측정 시드 규칙으로 확인한다.
- **결과는 셋으로 나눈다.**

  | R1 결과 | 조건 | 큰 망 측정 | H3 쪽 측정 | B3 런타임 |
  |---|---|---|---|---|
  | `R1_PASS` | 신원, 완료, 합법 수 확인 뒤 60판 모두 같음 | fast5, fast6 | fast6 | fast6 |
  | `R1_FAIL` | 신원, 완료, 합법 수 확인은 통과했지만 시간과 신원 필드를 뺀 게임 기록(수, 루트 방문 분포, value, 학습 목표 등)이 한 판 이상 다름 (`compare_passes`의 `failure='equality'`) | fast5 | **fast5** | fast5 |
  | `STOP_RUNTIME` / `STOP_ILLEGAL` | 신원 불일치, 끝나지 않은 게임, 기록 누락, 불법 수, 실행 오류 | 하지 않음 | 하지 않음 | 진행 금지 |

  - `R1_FAIL`이면 B3의 두 agent가 같은 런타임(fast5)으로 돌아야 하므로, H3 쪽 시간도 fast5로 잰다. 그래야 같은 시간 예산과
    48시간 판정이 실제 B3 조건과 맞는다.
  - `R1_FAIL`의 fast6 시간은 R1의 60판 기록에서 서술용으로만 인용한다.
- 같은 60판의 시간 비율(fast6 / fast5)도 기록하지만 서술용이다.
### 3.3 측정: 한 수당 시간

- **조건:** 8 worker(지금 아레나와 같다), CUDA value, CPU policy 스레드 1, 데스크톱에 다른 실행 없음(AGENTS.md 2.2).
  각 구성은 새 8-worker 프로세스 풀에서 따로 돈다.
- **시작 국면:** 새 측정 시드 블록(`src/hybrid/bignet_b2_seeds.py`)에서 만든다. `h7c_selfplay.check_seeds`는 8800만
  받으므로 이 블록은 `bignet_b2_seeds`가 기존 시드 레지스트리 전체와 충돌하는지 따로 검사한다.
  - 측정 게임 40판(모든 구성이 같은 40개 시작 국면을 쓴다), 워밍업 게임 8판, 채움 게임(아래)을 서로 다른 index 구간에서 만든다.
- **워밍업과 동시 출발:** `fast6_g2.py`와 같은 방식이다.
  - 각 worker는 initializer에서 모델 적재와 CUDA 준비를 마치고 워밍업 게임 1판을 둔다(시간 기록 안 함).
  - 8 worker가 모두 준비되면 배리어로 동시에 측정을 시작한다.
- **측정 게임:** 공용 대기열에서 40판을 가져간다. 40판 **전부**를 집계한다(빼는 판 없음).
- **동시성 유지:** 대기열이 비어 할 일이 없는 worker는 채움 게임을 둔다. 마지막 측정 게임이 끝나면 채움 게임은 수 사이에서
  멈춘다. 채움 게임의 시간은 집계하지 않는다. 그래서 측정 게임의 모든 수가 8 worker가 모두 돌 때 두어진다(꼬리 구간 없음).
- **재개:** 구성 단위이다. 구성 도중 끊기면 그 구성의 원본을 치우고 새 풀에서 처음부터 다시 잰다. 끝난 구성은 다시 재지 않는다.
- **구성:** 런타임 r은 R1 결과로 정한다(`R1_PASS`이면 fast6, `R1_FAIL`이면 fast5).

  | 구성 | 런타임 | 예산 | 비고 |
  |---|---|---|---|
  | 큰 망 B | fast5 | S400 | 항상 (fast5 기준판) |
  | 큰 망 B | fast6 | S400 | `R1_PASS`일 때만 |
  | H3 + C5 | r | S400 / S600 / S800 / S1200 | |
  | H3 + B1 a (서술) | r | S400 | |

  - `R1_PASS`이면 7개, `R1_FAIL`이면 6개 구성이다(`R1_FAIL`에서는 큰 망 fast5와 H3 쪽 fast5가 같은 런타임으로 비교된다).
  - 예산은 `h7c_budget.budget(k)`, k = 8 / 12 / 16 / 24 이다(simulations 50k, tactical_simulations 100k).
  - fast6 구성 중 인증 키가 없는 것(H3 + C5의 k = 12 / 16 / 24, H3 + B1 a)은 `uncertified=True`로 시간만 잰다(§2.1).
- **지표:**
  - 주 지표: T = (측정 게임 40판에서 엔진이 둔 모든 수의 시간 합) / (수의 개수). 경로(트리 / 솔버)는 가리지 않는다.
  - 판 단위 bootstrap 95% 구간: 40판을 복원 추출하고 같은 비율(시간 합 / 수 합)을 다시 계산한다(10,000회, 시드 고정).
    그래서 점추정과 구간이 같은 통계량이다.
  - 판당 시간 G = 측정 게임 판당 평균 시간(흑백 양쪽의 수를 모두 포함한 자가대국 한 판).
  - 서술 지표: 중앙값, 경로별 평균, 판당 수, policy와 value 호출 수, 최대 VRAM, 구성 전체 wall-clock, 처리량(수 / 초).

## 4. 판정 (미리 고정)

B2는 강도를 판정하지 않는다. 다음 세 가지를 기록으로 정한다.

### 4.1 같은 시간 상대 예산

- T_B = 큰 망 S400의 T, T_H(k) = H3 + C5의 T (k = 8, 12, 16, 24, 곧 S400 / S600 / S800 / S1200). 둘 다 런타임 r(§3.3)이다.
  곧 `R1_PASS`이면 둘 다 fast6, `R1_FAIL`이면 둘 다 fast5이다.
- d(k) = |T_H(k) / T_B − 1|. 비교는 반올림 전 값으로 한다.
- 규칙은 위에서부터 처음 맞는 것 하나를 기록한다.
  1. **비정상:** 어느 구성이라도 T가 NaN, 무한대, 0 이하이거나, 불법 수, 끝나지 않은 측정 게임, 신원 불일치가 있으면
     `STOP_RUNTIME`이다(불법 수는 `STOP_ILLEGAL`).
  2. **`MATCHED(k)`:** d(k) ≤ 0.10인 k가 있으면 d가 가장 작은 k이다. 같으면 작은 k이다.
  3. **`NON_MONOTONIC_REVIEW`:** (2에 해당하지 않고) T_H(8) < T_H(12) < T_H(16) < T_H(24)가 아니면 이것이다. 같은 시간
     예산 선택을 보류하고 사용자가 원인을 보고 정한다.
  4. **`FASTER`:** T_B < T_H(8)이면 이것이다(예상 밖). 같은 시간 아레나의 상대는 S400이다.
  5. **`OUT_OF_GRID_HIGH`:** T_B > T_H(24)이면 이것이다. B3 같은 시간 아레나에는 더 큰 H3 예산이 필요하다(사용자 결정).
  6. **`BETWEEN(k1, k2)`:** 그 밖이면 T_H(k1) < T_B < T_H(k2)인 이웃 k1 < k2이다(단조이므로 하나뿐이다). 시간에 맞춘 예산을
     보간할지 사용자가 정한다.
- `MATCHED(k)`인데 T_H가 단조가 아니면 판정은 그대로 두고 `NON_MONOTONIC` 경고를 함께 기록한다.

### 4.2 B3 비용과 GPU policy 필요 여부

- 자가대국 한 판(G)은 양쪽 수를 모두 담는다. 아레나 한 판은 한쪽이 B, 다른 쪽이 H이므로 그 시간은 약 (G_B + G_H) / 2 이다.
- 1,200쌍은 2,400판이고, 8 worker가 나눠 둔다. 그래서 다음과 같다.

  B3_hours = [2400 × (G_B + G_H(8)) / 2 + 2400 × (G_B + G_eq) / 2] / (8 × 3600)

  - 첫 항은 같은 시뮬레이션 아레나(B S400 대 H3 S400), 둘째 항은 같은 시간 아레나이다.
  - G_eq: `MATCHED(k)` → G_H(k), `FASTER` → G_H(8), `OUT_OF_GRID_HIGH`, `BETWEEN`, `NON_MONOTONIC_REVIEW` → G_B(같은 시간
    상대라는 정의에 따른 근사).
  - G_B와 G_H는 모두 런타임 r의 값이다(§3.3). `OUT_OF_GRID_HIGH`이면 이 근사라는 점을 결과에 함께 적는다.
- 운영 추정치이다. 자가대국(2수 무작위 시작 + 4수 T = 1 샘플링)과 아레나(O1 시작 국면, argmax)는 평균 판 길이가 다르다.
  참고로 VALUE-HEAD-1의 H3 S400 1,200쌍 아레나는 실측 4.0–4.1시간이었고, 같은 식(fast6 자가대국 판당 약 72초)으로는 약 6시간이
  나온다. 이 식은 보수적(길게) 추정하는 편이다.
- **규칙:** B3_hours ≤ 48이면 `CPU_POLICY_OK`이다. B3를 지금 런타임으로 진행한다.
- 48을 넘으면 `GPU_POLICY_FIRST`이다. B3 전에 B급 런타임 단계(GPU policy 또는 배치 서버, V9-FAST8-PLAN)를 권고한다.
  사용자가 정한다.
- 48시간은 운영 기준이다(§9 결정 5). 근거: 지금까지 가장 긴 단일 실행은 LEARN-SCALE-1 자가대국(학습 10,000판 15.8시간 +
  검증 500판 0.9시간, 약 16.7시간)이었다. 48시간은 그 약 3배로, 이틀 연속 실행의 상한이다.
### 4.3 런타임 인증

- `G0_PASS` / `G0_FAIL`(G0-a, G0-b 각각)과 R1 결과(§3.2의 셋 중 하나)를 기록한다.
  - G0 실패와 R1의 `STOP_*`은 계약 전체 STOP이다.
  - `R1_FAIL`은 측정과 B3를 모두 fast5로 두게 한다.
- 이 계약이 남기는 fast6 인증 키는 `R1_PASS`일 때의 (N3 + B1 b, fast6, k = 8) 하나이다(§2.1).

## 5. N2 재검토 조건

- B0 결과에서 N2(128×6)는 전술 조건으로 STOP이었지만 보존하기로 했다.
- `GPU_POLICY_FIRST`가 나오면 B2 결과 문서에 "N2로 비용을 줄이는 대안"을 서술로 적는다. N2는 연산량이 N3의 약 60%이다.
  N2를 다시 쓰려면 새 계약이 필요하다(전술 조건 재검토 포함).

## 6. 단계와 예상 시간 (RTX 5070, 8 worker)

| 단계 | 내용 | 예상 |
|---|---|---|
| prepare | 모델 SHA(§2 출처 대조), 엔진 / 런타임 검사, 시드 충돌 검사, LS R1 원본 SHA, 빈 runs 폴더, 큰 망 1판 시험(fast5, fast6) | 10–20분 |
| g0 | G0-a S50 20판 × 2, G0-b S400 20판 × 2 (fast5, fast6) | 약 15–25분 |
| r1 | 큰 망 60판, fast5와 fast6 | 약 1.5–3시간 (fast5 쪽이 길다) |
| measure | 7개(`R1_FAIL`이면 6개, 모두 fast5라 더 길다) 구성 × (워밍업 8판 + 측정 40판) | 약 2.5–4시간 (`R1_FAIL`이면 4–6시간) |
| judge | §4 계산 | 몇 초 |

- 합계 약 4.5–7.5시간(`R1_FAIL`이면 6–9.5시간). 가장 큰 불확실성은 fast5 큰 망의 policy 비용이다. fast5는 lazy expansion이 없어 리프마다 CPU 배치 1
  policy를 부르는데, N3는 연산량이 약 10배이다(H3 + C5 S400 fast5 60판이 24분이었다).
- prepare의 큰 망 1판 시험으로 r1과 measure의 예상 시간을 다시 계산해 로그에 적는다(판정에는 쓰지 않는다).

## 7. 도구와 파일

- `src/analysis/tb_v3_bignet.py`: 새 factory (§2.1)
- `scripts/bignet_b2.py`: 단계 도구 (prepare, g0, r1, measure, judge, verify, write-contract)
- `scripts/bignet_b2_run.sh`: 데스크톱 러너
- `tests/test_tb_v3_bignet.py`, `tests/test_bignet_b2.py`
- 측정 시드: 새 블록, `src/hybrid/bignet_b2_seeds.py`(측정 40판 / 워밍업 8판 / 채움 게임 구간, 기존 레지스트리와 충돌 검사)
- 기록: `docs/h7r/v9/BIGNET-B2-1/<stage>.json`, 원본 게임은 `runs/h7r/BIGNET-B2-1/`

## 8. 하지 않는 것

- 강도 측정. 아레나는 B3에서 한다.
- 모델 채택. canonical, 웹, 벤치마크는 그대로이다.
- 엔진, 런타임 소스, 고정 파일 수정. fast6g / fast7 / fast7g 경로 사용.
- GPU policy 개발.
- 큰 망의 GPU 배치 상한 측정(계획서 §4 "B2에서 다시 잰다"). policy가 CPU에 있는 이 계약에서는 의미가 없으므로 GPU policy
  (B급 런타임) 단계로 미룬다.

## 9. 결정이 필요한 항목

1. **런타임 범위:** fast5 + fast6(R1 재인증 포함)으로 한다. `R1_FAIL`이면 측정과 B3 모두 fast5이다. fast6 인증은 (모델,
   런타임, 예산) 단위이다. fast7g 계열은 B3 뒤로 미룬다. (권고)
   - 대안: fast5만 잰다(R1 생략, 1시간 이상 절약). 다만 B3도 fast5로 돌아야 해서 B3가 느려진다.
2. **G0:** G0-a S50(새 factory 대 canonical fast5 agent, H3 + H6v3 20판)과 G0-b S400(H3 + C5, fast5 / fast6, LEARN-SCALE-1 R1
   원본 20판과 비교), 모든 수 같음. (권고)
3. **측정 방식:** 8 worker 자가대국, 워밍업 1판 / worker 후 배리어 출발, 측정 40판 전부 집계, 채움 게임으로 동시성 유지,
   구성 단위 재개, 주 지표는 시간 합 / 수 합. (권고)
4. **같은 시간 상대:** H3 + C5 S400 / S600 / S800 / S1200 중 가장 가까운 예산, 허용 오차 10%(계획서 §5와 같음). 맞는 예산이
   없고 측정값이 비단조이면 `NON_MONOTONIC_REVIEW`로 보류. (권고)
5. **GPU policy 규칙:** §4.2 식의 B3 추정이 48시간 초과면 `GPU_POLICY_FIRST` 권고, 결정은 사용자. (권고)
   - 대안: 문턱을 24시간 또는 72시간으로 둔다.
6. **AGENTS.md §1 한 줄:** `tb_v3_bignet`은 `bignet_*` 도구만 쓰고 canonical이 아니라는 규칙. 구현 PR에 같이 넣는다. (권고)
7. **H3 + B1 a 측정:** S400에서만 서술용으로 잰다(약 15분). B3 대조군 선택은 B3 초안에서 정한다. (권고)

## 10. 검토 기록

- v1 `f95491d` 독립 설계 리뷰 (2026-12-22, Antigravity, 읽기 전용): **BLOCK**, Major 4, Minor 3. v2에서 반영:
  - M1 G0 예산: canonical은 S50 고정 → G0-a(S50, canonical 대조)와 G0-b(S400, LEARN-SCALE-1 R1 원본 대조)로 나눔.
    factory의 k 허용 집합과 `check_budget`, 진입점별 허용 조합 표 추가(§2.1, §3.1).
  - M2 B3 시간 식: 자가대국 판은 양쪽 수를 담으므로 아레나 판 = (G_B + G_H) / 2, 2,400판 / 8 worker 명시, G_eq 대입 규칙,
    운영 추정치임을 명시(§4.2).
  - M3 측정: 워밍업 분리와 배리어 출발, 40판 전부 집계, 채움 게임으로 꼬리 구간 제거, 구성 단위 재개(§3.3).
  - M4 factory 검사: value head 허용 목록, 짝 구조 검사, `parent_h3_checkpoint_sha256`은 짝 policy와 대조, `passed`는
    (policy, value) 쌍, N3 `best.json` SHA 출처는 B1 prepare(§2, §2.1).
  - m1 판정 순서, 동점, 비정상 값, ratio-of-sums bootstrap(§3.3, §4.1). m2 R1 실패 시 6개 구성, uncertified 목록, R1
    worker / no_cublas / 시드 검사(§2.1, §3.2). m3 §4.2 참조 오타, 16.7시간 정정, 예상 시간 상향과 prepare 1판 시험,
    배치 상한 측정은 GPU policy 단계로(§6, §8).
  - 저장소 규칙상 리뷰어는 Codex이므로 v2는 Codex 설계 리뷰를 받는다.
- v2 `d098b6f` Codex 설계 리뷰 (2026-12-22): **BLOCK**, Major 3, Minor 2. 이전 지적 반영은 모두 PASS. v3에서 반영:
  - M1 인증 범위: fast6 인증 키를 (모델 4 SHA, 런타임 해시, k)로 바꿈. S600 이상은 B3 안에서 재인증해야 열림. fast5 기준판
    허용은 G0 통과 factory와 계약 허용 모델로 따로 둠(§2.1, §4.3).
  - M2 R1 실패 시 런타임: `R1_PASS` / `R1_FAIL` / `STOP_*` 셋으로 나누고, `R1_FAIL`이면 H3 쪽도 fast5로 잼(B3 worker의 두
    agent는 같은 런타임). 런타임별 별도 프로세스 명시(§2.1, §3.2, §3.3, §4.1, §4.2, §6).
  - M3 비단조: 맞는 예산이 없고 T_H가 비단조이면 `NON_MONOTONIC_REVIEW`(같은 시간 예산 보류, G_eq = G_B)(§4.1, §4.2).
  - m1 prepare 1판 시험 행 추가(별도 프로세스, 인증 / 측정 제외). m2 `parent_h3_checkpoint_sha256` 필수, 예외 삭제(§2.1).
- v3 `7da436b` Codex 재검토 (2026-12-22): **PASS with minors**. Minor 1건(`R1_FAIL` 조건을 `compare_passes`의
  `failure='equality'`와 같게 표현)을 반영했다. §9 일곱 항목 모두 권고안에 동의.
