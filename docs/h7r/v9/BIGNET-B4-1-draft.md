# BIGNET-B4-1: 큰 망 자가대국 학습 한 세대 (계약 초안)

- 상태: **초안 v2.1, 설계 승인 (§9.1).** 실행 승인은 계약 JSON에서 따로 받는다. 계획서 `docs/h7r/v9/V9-BIGNET-PLAN.md` §3의 B4 첫 세대이다.
- 근거: BIGNET-B3-1 `BIGNET_STRONGER` (`docs/h7r/v9/BIGNET-B3-1-result.md`).
- 이미 정한 것(사용자 결정, 설계 방향이며 계약 승인은 아님):
  - 2026-12-25 프로젝트 대화: B4 설계 시작, "한 세대만 돌려 보고 강해질 때만 계속".
  - 2026-12-25 17:48 KST 결정 카드 "fast7g 포함 (계약 안 인증)": PR 36(V9-FAST7-1)을 먼저 병합하고, 이 계약 안에서 큰 망의 fast7g
    같은 수 인증을 거쳐 자가대국과 아레나를 fast7g로 둔다. 인증이 정상적으로 실패하면 fast6로 진행한다.
- 도구: T-023(예정). 이 초안이 승인된 뒤 구현한다. PR 36(fast7 / fast7g)은 feat/v9 `287bcb5`로 병합되었다.

## 0. 한 줄 요약

B3의 큰 망(N3 128×10 policy + B1 b 8×128 value, 이하 **champion B**)으로 TB-V3 S400 자가대국 3,000판(+ 검증 300판)을 두고, 그 자료로
후보 둘을 학습한다. **V**(value head만 다시 학습)와 **PV**(policy도 미세조정 + V의 value)이다. 두 후보를 champion B와 S400 1,200쌍씩
붙여 Holm 보정으로 판정한다. 하나라도 `STRONGER`이면 다음 세대(B4-2, 새 계약)로 가고, 아니면 루프를 멈춘다. 실행판은 계약 안에서
인증되면 fast7g, 아니면 fast6이다.

## 1. 질문과 범위

- **질문:** 큰 망이 자기 자가대국 한 세대로 학습하면 champion B보다 강해지는가? value만 바꾼 것과 policy까지 바꾼 것 중 어느 쪽이 되는가?
- **범위:**
  - 한 세대만 둔다. 다음 세대는 이 결과를 본 뒤 새 계약으로 정한다(같은 recipe를 그대로 반복할지 포함).
  - 판정은 개발 아레나까지이다. champion 교체, canonical, 웹, 벤치마크 변경은 하지 않는다.
  - 학습 seed는 후보마다 하나이다. seed 간 변동은 구간에 들어가지 않는다.

## 2. 근거: 지금까지의 자가대국 학습

| 실험 | 학습한 것 | 결과 |
|---|---|---|
| R2-S400-TRAIN, R2-S400-PRESERVE-1 | H3 policy (64×4) 한 번 | P −2.00%p, −3.75%p, `WEAKER` |
| R3-POLICY-LOOP-1 | H3 policy 3사이클 (사이클당 1,000판) | 세 사이클 모두 `WEAKER` |
| R3-S400-POLICY-GATE-1 | policy gate | FAIL → "이 구조에서는 policy 트랙 종료" |
| LEARN-SCALE-1 | C5 value (1×64 head) 10,000판 | −0.90%p, `NOT_ESTABLISHED` |
| VALUE-HEAD-1 / CONFIRM-1 | 8×128 value head (H3 trunk) | +3.33%p, 확인에서 +0.77%p `NOT_CONFIRMED` |
| BIGNET-B1-1 | 8×128 head (N3 trunk 고정), H6 + LS 10,000판 | 오프라인 오차 비율 0.88 / 0.93, `PASS` |

- 64×4에서는 policy를 자가대국으로 미세조정하면 매번 약해졌다. 128×10에서 같은 일이 일어날지는 모른다. 그래서 policy 후보(PV)를
  value 후보(V)와 따로 둔다. PV만 약해지면 "policy recipe 문제"로, 둘 다 약해지면 "자가대국 자료 문제"로 좁혀 볼 수 있다.
- B1 b의 value head는 H3 + C5가 둔 자가대국(LS 10,000판)으로 학습했다. 이번에는 처음으로 **큰 망 자신이 둔 대국**으로 학습한다.

## 3. 고정할 것

| 항목 | 값 |
|---|---|
| 엔진 | TB-V3 (`d0ef0da6…`), 동결 |
| 실행판 | g7 `G7_PASS`이면 **fast7g**, `G7_FAIL`이면 **fast6** (§6.2). 이 실행판을 이하 **R**이라 한다. R3 재생은 fast5 |
| champion B | policy `runs/h7r/BIGNET-B0-1/n3/e10/best.pt` (`dc3aea8b…`), value `runs/h7r/BIGNET-B1-1/b/sp/best.pt` (SHA는 B2 계약 기록) |
| champion B 인증 | fast6 S400(k = 8): B2 R1 키 `2df2af66…`(fast5 대 fast6 60판 같음). fast7g: 이 계약의 g7 |
| 자가대국 actor | champion B, S400 (400 / 800), 실행판 R |
| 자가대국 규칙 | `h7c_selfplay.play_game` 그대로 (opening 무작위 2수, 처음 4수 온도 1.0, 목표 `h7c-target-v1`) |
| 아레나 상대 | champion B, S400, 모든 후보에 같다 |
| factory | 새 `analysis.tb_v3_bignet_b4` (§6.1). B2 / B3 factory와 fast7g의 `make_agent`는 그 계약과 증거가 SHA를 고정하므로 고치지 않는다 |
| worker | 8 (§8.1, §9 결정 7) |

## 4. 자가대국과 자료

- **학습 자가대국:** 3,000판(§9 결정 2). **검증 자가대국:** 300판, 다른 run seed. 둘 다 한 단계, 같은 깨끗한 생성 커밋에서 만든다
  (LEARN-SCALE-1 §3.1과 같은 이유: `h7c_train.rows_source`가 생성 출처 하나를 요구한다).
- 재개: 끝난 판은 서명으로 이어 붙인다. HEAD나 작업 트리가 바뀌면 재개를 거부한다(`STOP_SOURCE`).
- **시드:** 학습 run과 검증 run의 seed는 `h7c_selfplay.RUN_SEEDS`(8801–8999) 안에서 고른다(`h7c_labels.check_games`가 이 범위와
  `purpose is None`을 요구한다). suite 둘, 아레나 넷, bootstrap 하나와 함께, 구현 때 기존 레지스트리와 커밋된 기록을 모두 검사해 겹치지
  않는 값으로 정하고 계약에 고정한다.
- **라벨:** 두 run을 한 번의 `h7c_labels.py` 호출에 넣는다(from_ply 5, outcome 0.1, proof 1.0, fast4 probe). 이 호출은 value 행과
  policy 행을 함께 만들고, 둘 다 salt `h7c-v1`로 5% val을 정한다.
- **run 분할 (value 행과 policy 행 모두):** `bignet_b4.py split`이 LEARN-SCALE-1 §4.1과 같은 방식으로 다시 나눈다.
  1. 학습 run 행은 전부 `train`, 검증 run 행은 전부 `val`.
  2. salt 분할 때문에 붙은 `cross_split_duplicate` 마스크만 푼다(value 행: `value_mask`와 `weight` 복원, LEARN-SCALE-1 §4.1 1번의 규칙;
     policy 행: `mask`와 flag만 되돌림). `probe_position` 등 다른 flag는 그대로 둔다. 복원 수를 라벨 보고서와 대조한다.
  3. 새 train 기준으로 val 중복을 한 번 다시 마스크한다: 검증 run 행 중 학습 run 3,000판(train) 또는 replay train(value: H6 v3 캐시,
     policy: RenjuNet H3 cache train split)에 있는 국면.
  4. **replay val 유지 목록은 B4에서 새로 만든다.** H6 v3 replay val 행 중 `B4 학습 run 국면 ∪ H6 v3 replay train 국면`에 있는 것을 뺀
     목록이다. B1의 `replay_val_keep.json`(LS 10,000판 기준)은 쓰지 않는다.
  5. 학습기 안의 `union_masks`는 이 분할 뒤 **0행을 지워야 한다.** 0이 아니면 `STOP_SPLIT`.
- **policy 행의 종류:** `kind = visits`(S400 방문 분포, KL 적용)와 `kind = proof_one_hot`(증명된 수, KL 없음)을 모두 쓴다. 이것이
  R3-POLICY-LOOP-1과 R2-S400-TRAIN이 쓴 행과 같은 구성이다. `kind = none`(강제 수)과 마스크된 행은 학습기가 원래대로 뺀다.
  actor가 이미 S400이므로 재탐색(retarget)은 하지 않는다.
- **예상 시간:** 근거 둘이 다르다. B3 calibrate의 큰 망 판당 평균은 73.2초(40판, 수당 2.22초)이고, B2 measure는 199.6초(수당 3.41초)였다.
  8 worker면 시간당 약 140–390판, 3,300판에 약 9–24시간(fast6 기준)이다. fast7g면 이보다 짧다(얼마나 짧은지는 g7과 첫 실행에서 잰다).

## 5. 후보 학습

### 5.1 V: value head만 다시 학습

- 시작: B1 b value 체크포인트(warm start). trunk(N3) 동결, value head 8×128만 학습한다.
- recipe: BIGNET-B1-1 stage 2와 같다(`configs/h7c/c1_value.json`: epochs 3, batch 1024, D4, lr 2e-4). cycle(이번 3,000판) : replay
  (H6 v3 캐시) = 50 : 50. 선택 규칙도 같다(10회 평가, replay val ≤ 1.05 × parent 중 objective 최소). 학습기는 `h7c_train.train_value`를
  import해서 부른다(LEARN-SCALE-1 §4.1의 경로).
- 공통 검증: 검증 300판(cycle val)과 §4의 B4 replay val 유지 목록.
- 후보가 없으면 `NO_CANDIDATE`, V 아레나는 `NOT_AVAILABLE`.

### 5.2 PV: policy 미세조정 + V의 value

- 학습기: `src/hybrid/h7r_p1_train.train_policy`(고정, import만). R3-POLICY-LOOP-1이 쓴 replay 학습기이다. `Replay(mu = 0.5,
  batch = 512, seed_offset = 1000003)`, replay 자료는 RenjuNet H3 cache train split.
- policy 시작(parent), KL teacher, guard 기준은 모두 **N3**이다(`train_policy`는 parent와 teacher를 인자로 받는다).
  `scripts/h7c_train_policy.py`는 teacher가 H3가 아니면 거부하므로 쓰지 않는다.
- 설정: R3-POLICY-LOOP-1과 같다(`configs/h7c/c1_policy.json` 기준 batch 512, 2 epoch, lr 2e-4, wd 1e-4, min lr 0.05, kl_lambda 0.5,
  D4, 평가 10회, BN eval). guard: RenjuNet val top-1이 N3보다 2%p 넘게 떨어진 평가는 제외(§9 결정 4).
- 출력 `best.json`은 `RootPolicy`의 계약을 따른다: `policy_trained: true`, `value_trained: false`, `config: {channels: 128, blocks: 10}`,
  `parent_checkpoint_sha256`과 `teacher_checkpoint_sha256` = N3.
- value는 V의 후보를 그대로 쓴다. 그래서 PV와 V는 policy만 다르다. V가 `NO_CANDIDATE`이면 PV는 champion B의 value(B1 b)를 쓰고, 기록에
  "PV = policy만 바뀐 비교"라고 남긴다.
- policy 후보가 없으면 `NO_CANDIDATE`, PV 아레나는 `NOT_AVAILABLE`.

### 5.3 오프라인 지표 (서술, 판정에 들어가지 않음)

- V: cycle val / replay val weighted MSE, 부호 정확도, parent(B1 b) 대비 비율.
- PV: RenjuNet val top-1(N3 55.088% 대비), cycle val CE / KL, 검증 300판에서 S400 방문 분포 top-1 일치율.

## 6. factory, 인증, 실행판

### 6.1 `analysis.tb_v3_bignet_b4`

- B3 factory와 같은 검사(엔진, 런타임 해시, 모델 SHA, 예산 표)를 하고, 예산은 S400(k = 8)만 둔다. fast5, fast6, fast7g를 만든다
  (한 프로세스에는 한 런타임만, 기존 규칙). fast7g leaf는 `rt30.value_graph.GraphValueLeaf`(고치지 않음)에 해당 value의 SHA를
  `expected_sha256`으로 넘기고, fast7g의 고정 환경(`value_graph.PINNED_ENVIRONMENT`)을 확인한다. 엔진은 `tb_v3_fast7.build_s400_agent`로
  만든다.
- fast7g 경로의 검사(T-023이 빠짐없이 넣는다):
  1. 인증 키의 런타임 해시는 `tb_v3_fast7g.runtime_hash('cuda')`이다(`value_graph.py`와 `tb_v3_fast7g.py`의 해시 포함;
     `tb_v3_fast7.runtime_hash`가 아님).
  2. `tb_v3_fast7_evidence.check_fast7g_evidence()`와 `check_fast7g_adoption()`, `tb_v3_fast7.check_sources()`와
     `check_bound('native')`, `tb_v3_fast7g.check_sources()`와 `check_leaf(leaf, shadow_allowed=False)`를 부른다.
  3. fast5와 fast6 프로세스에서는 `rt30.fast6.frozen_bindings()`와 함께 `rt30.fast7.frozen_bindings()`도 확인해 fast7 바인딩이
     섞이지 않게 한다.
  4. 러너는 시작할 때 `python -m rt30.solvercore.build --if-stale`(in `src/`)를 돌린다(미빌드로 g7이 `STOP_RUNTIME`이 되지 않게).
- **역할별 모델 규칙:**

| 역할 | policy | value | 검사 |
|---|---|---|---|
| champion B | N3 (`dc3aea8b…`) | B1 b | B2 factory와 같다: `parent_h3_checkpoint_sha256` = N3, 두 trunk와 policy head 비트 같음 |
| V | N3 | train-v 기록의 SHA | `parent_h3_checkpoint_sha256` = N3(동결 trunk), `parent_value_checkpoint_sha256` = B1 b(warm start), value trunk = N3 trunk 비트 같음 |
| PV | train-pv 기록의 SHA, `(128, 10)`, `policy_trained = true`, `value_trained = false`, parent = N3 | V의 SHA (V가 없으면 B1 b) | value trunk = **N3** trunk 비트 같음. policy trunk는 N3와 달라도 된다(엔진은 policy와 value를 따로 부른다) |

- **GATE 표 (단계 × 역할 × 런타임, 모두 S400):**

| 단계 | 역할 | 런타임 | 인증 조건 |
|---|---|---|---|
| prepare 스모크 | champion B | fast6 | B2 키 (공식 표본에서 제외) |
| g0 | champion B | fast6 | B2 키 |
| g7 | champion B | fast7g | 검사 중 (인증 대상) |
| selfplay | champion B | R | fast6: B2 키, fast7g: g7 키 |
| r1 | V, PV | fast5와 R | 검사 중 (인증 대상) |
| arena | champion B, 그 후보 | R (r1 `R1_FAIL`이면 둘 다 fast5) | 후보는 r1 키, champion B는 위와 같다 |
| R3 | champion B, 후보 | fast5 | fast5 |

### 6.2 인증 단계

- **g0:** 새 factory의 champion B(fast6, 판 사이 캐시 비우기 켬)를 B2 R1 fast6 원본(`55f86171…`) 20판과 비교한다. 모든 수가 같아야
  한다. 다르면 `STOP_RUNTIME`(새 factory나 캐시 비우기가 수를 바꿨다는 뜻이므로 실행을 멈춘다).
- **g7 (fast7g 인증):** champion B를 fast7g로 B2 R1의 60판(같은 게임 목록과 시드)을 두고, B2 R1 fast6 원본 60판과 비교한다. B2 R1에서
  fast6 = fast5였으므로 모든 수가 같으면 fast7g = fast5이다.
  - `G7_PASS`: 60판 모두 같음 → R = fast7g, 인증 키 기록.
  - `G7_FAIL`: 신원, 완료, 합법 수 검사는 통과했지만 수가 다름 → R = fast6. 실행은 계속한다.
  - `STOP_RUNTIME` / `STOP_ILLEGAL`: 신원 오류, 누락, 실행 오류, 반칙 → 멈춘다.
  - 판당 시간을 B2 R1 fast6 원본과 나란히 서술용으로 기록한다(같은 날 잰 것이 아니므로 판정에 쓰지 않는다).
- **r1 (후보마다):** 같은 후보를 fast5와 R로 G2 60판 두어 모든 수가 같아야 한다. 결과 구분은 g7과 같다(`R1_PASS` / `R1_FAIL` /
  `STOP_RUNTIME` / `STOP_ILLEGAL`). 비교는 시간과 신원 필드를 뺀 대국 기록 전체이다.
- **`R1_FAIL`인 후보의 아레나는 양쪽 모두 fast5로 둔다**(§9 결정 5). 이때 그 아레나의 R3는 `SKIPPED (fast5 arena)`로 기록한다.
- **R3 (아레나마다, R이 fast5가 아닐 때):** suite마다 10쌍을 fast5로 다시 두어 같은 수를 확인한다. 다르면 `STOP_RUNTIME`.

## 7. 아레나와 판정

- 후보(V, PV) 각각 대 champion B, S400 양쪽, 새 suite 둘(각 600쌍, 같은 suite를 두 아레나가 함께 씀) = 1,200쌍.
- **통계:** P = 후보 점수 − 0.5 (쌍 점수 평균, suite 50:50). 쌍 단위 층화 percentile bootstrap 20,000회(B3와 같음).
  p = (1 + #{P* ≤ 0}) / (1 + B).
- **유의수준:** 이 저장소의 이전 아레나 계약과 같이 **명목 단측 α 0.025**를 쓴다. 두 후보에 Holm을 건다: 작은 p를 0.0125, 큰 p를
  0.025와 비교한다(VALUE-HEAD-1과 같다). 가족 크기는 언제나 2이다. 후보가 없는 쪽은 p = 1로 둔다. p가 같으면 V를 먼저 비교한다.
- **먼저 확인 (fail-closed):** 어느 아레나든 반칙, R3 불일치, 신원 오류로 `STOP_ILLEGAL` / `STOP_RUNTIME`이면 judge 전체가 그 STOP이 되고
  세대 판정을 내리지 않는다. 사용자가 원인을 확인한 뒤 그 단계를 다시 둘지(기록을 지우는 것은 사용자의 결정) 정한다.
- **후보별 판정:**

| 상황 | 판정 |
|---|---|
| 후보 없음 (`NO_CANDIDATE`) | `NOT_AVAILABLE` |
| Holm 비교 통과 | `STRONGER` |
| 통과 못 함, 상한(97.5 백분위수) < 0 | `WEAKER` (서술 표시, Holm 보장 밖) |
| 그 밖 | `NOT_ESTABLISHED` |

- **세대 판정:**
  - `GEN_STRONGER`: 하나 이상 `STRONGER`. 다음 세대 actor 후보는 `STRONGER` 중 점추정이 큰 쪽(같으면 V, 바뀐 것이 적으므로).
  - `GEN_NOT_STRONGER`: `STRONGER`가 없음. 루프를 멈추고 원인(자료 양, recipe)을 따로 본다. 두 후보 모두 `WEAKER`이면 `GEN_WEAKER`
    표시를 덧붙인다.
- **오류율:** 확증 주장은 "V가 강하다", "PV가 강하다" 둘이고, Holm으로 가족단위 1종 오류를 0.025로 제어한다.
- **검출력 (B3 쌍 sd 0.26–0.28, SE 약 0.75%p):** 첫 비교(0.0125)에서 실제 +3%p면 약 96%, +2%p면 약 67%이다.

## 8. 단계와 예상 시간 (데스크톱, 8 worker)

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| prepare | 모델, 캐시, 시드, 메모리 점검(§8.1), 스모크 1판 | 약 10분 |
| g0 | champion B fast6 20판 대 B2 원본 | 약 10–25분 |
| g7 | champion B fast7g 60판 대 B2 원본 | 약 20–60분 |
| suites | suite 둘 | 수 분 |
| selfplay | 검증 300판 + 학습 3,000판, 같은 생성 커밋, 실행판 R | fast6 약 9–24시간, fast7g는 더 짧음 |
| labels, split | labels: 라벨(value 행과 policy 행). split: run 분할, 마스크, replay val 유지 목록, value 캐시, policy 텐서 | 약 0.5시간 |
| train-v | V 학습 | 약 20분 (B1 stage 2 기준) |
| train-pv | PV policy 학습 (128×10, 약 18만 행 × 2 epoch + replay) | 약 1시간 (추정, 첫 실행에서 잰다) |
| r1 | 후보 둘 (각 fast5 약 57분 + R 약 10–23분) | 약 2.5시간 |
| arena-v, arena-pv | 각 1,200쌍 + R3 | 각 약 17시간(fast6, B3 arena-t 실측 기준), fast7g는 더 짧음 |
| judge | 판정 | 수 분 |

- 합계는 fast6 기준 약 48–64시간이다. 단계마다 기록을 커밋하고, 중간에 멈추면 같은 커밋에서 이어 간다.
- 줄이는 방법(§9 결정 1): 후보 하나만 두면 아레나 하나(약 17시간)가 빠진다.

### 8.1 장시간 실행 안정성

B3 아레나는 세 번 멈췄다(arena-s b3-a 769판에서 약 7.5시간 멈춘 뒤 `BrokenProcessPool`, b3-b 740판에서 약 50분, arena-t b3-b
710판에서 약 7시간). 원인 조사 스레드는 WSL 메모리 부족으로 결론 냈다(세 번째 멈춤 직전 커널 기록에 python과 cuda-EvtHandlr의 page
allocation failure가 반복; WSL 한도 8 GB, PC RAM 32 GB). 데스크톱 WSL 한도는 2026-12-25에 20 GB로 올렸다(free -m: total 20001,
available 19043, swap 8192). B4 도구는 다음을 둔다(고정 파일 `h6_value_leaf.py`, `value_graph.py`와 B2 / B3가 SHA를 고정한
`progress.py`, `learn_scale.py`는 고치지 않고 새 파일에서):

1. **캐시 비우기:** 자가대국과 아레나의 worker가 한 판을 마칠 때마다, 그 판에 쓴 모든 value leaf(자가대국은 actor의 leaf, 아레나는
   양쪽 leaf; `GraphValueLeaf`도 `ValueLeaf`의 캐시를 쓴다)의 `_cache`를 비운다. 캐시는 같은 국면의 평가를 기억할 뿐이므로 수는 바뀌지
   않아야 하고, 이것을 g0와 R3가 확인한다.
2. **메모리 기록:** 진행 줄(약 1분마다)에 worker별 RSS, MemAvailable, 스왑 사용량을 남긴다.
3. **시작 전 메모리 점검 (pre-flight):** prepare와 대국이 있는 단계(g0, g7, selfplay, r1, arena)는 시작할 때 `/proc/meminfo`를 읽는다.
   MemTotal이 18 GB 미만이면 기록 JSON을 남기지 않고 exit 2로 끝난다(`STOP_MEMORY`, 영구 STOP이 아니며 한도를 고친 뒤 같은 계약으로
   다시 둔다). 통과하면 그 스냅샷을 단계 기록에 넣는다. 18 GB는 캐시를 비우지 않을 때의 최악치(시작 약 6 GB + 캐시 상한 약 8.5 GB
   = 약 14.5 GB, CUDA의 호스트 메모리 몫 제외)에 여유를 더한 보수적 문턱이다. 캐시를 비우면 실제 사용량은 시작치에 한 판 분량이 더해진
   정도일 것으로 본다(첫 실행의 메모리 기록으로 확인).
4. **멈춤 감시:** 정해진 시간(§9 결정 9, 권고 30분) 동안 끝난 판이 없으면, 부모가 풀의 worker 프로세스를 직접 `terminate`하고 몇 초 뒤
   남은 것을 `kill`한 다음(멈춘 CUDA worker가 GPU와 메모리를 붙잡은 채 남지 않게) 기록 없이 exit 3으로 끝난다. 러너는 자동으로 다시
   돌리지 않고 멈춰 보고한다. 끝난 판은 남으므로 같은 커밋에서 다시 돌리면 이어 간다.
5. 첫 실행에서 한 풀이 750판을 넘길 때(B3에서 멈춘 구간)의 메모리 기록을 결과 문서에 남긴다.

## 9. 결정이 필요한 항목

1. **후보 둘(V, PV)을 모두 둘지.** 권고: 둘 다. PV만 두면 약해졌을 때 원인을 가를 수 없고, V만 두면 계획서의 "policy + value 함께"를
   시험하지 않는다.
2. **자가대국 판수.** 권고: 학습 3,000판 + 검증 300판. 5,000판이면 자가대국 시간이 약 1.6배이다. POLICY-LOOP는 사이클당 1,000판,
   LEARN-SCALE-1은 10,000판까지 늘려도 value 아레나가 오르지 않았다. 첫 세대는 비용을 줄이고 결과를 본 뒤 B4-2에서 늘릴지 정한다.
3. **아레나 규모.** 권고: 후보마다 1,200쌍(B3와 같은 검출력). 600쌍이면 SE가 약 1.06%p가 되어 +3%p 검출력이 약 75%로 떨어진다.
4. **PV policy recipe.** 권고: R3-POLICY-LOOP-1 설정(`h7r_p1_train.train_policy`, replay μ 0.5, kl 0.5) + parent / teacher / guard = N3,
   guard 2%p, policy 행은 `visits`와 `proof_one_hot` 모두. 64×4에서 이 recipe는 약해졌으므로, 다른 recipe(KL을 키우거나 replay를
   늘림)는 이번 결과를 본 뒤 정한다.
5. **R1_FAIL 후보의 처리.** 권고: 그 후보의 아레나를 양쪽 모두 fast5로 둔다(R3는 `SKIPPED`). 시간이 약 2.7배 늘지만 결과는 유효하다.
   대안은 그 후보를 `NOT_AVAILABLE`로 두는 것이다.
6. **판정 규칙.** 권고: 명목 단측 α 0.025, Holm(0.0125 / 0.025), 가족 크기 2 고정, 어느 아레나든 STOP이면 판정 전체 중단, 세대 판정은
   `STRONGER` 하나 이상이면 다음 세대. v1의 α 0.05에서 이전 계약들과 같은 0.025로 되돌렸다(검출력은 +3%p 약 98% → 약 96%).
7. **worker 수와 메모리.** 권고: worker 8, WSL 한도 20 GB(적용됨), MemTotal 18 GB 미만이면 `STOP_MEMORY`(pre-flight, 기록 없음).
8. **AGENTS.md §1에 한 줄 추가.** `tb_v3_bignet_b4`(fast5 / fast6 / fast7g, 계약 안에서 인증된 큰 망 모델만)는 `bignet_b4` 도구만 쓰고,
   canonical이 아니며 웹, 벤치마크, `analysis.canonical`은 그대로라는 줄이다.
9. **멈춤 감시 시간.** 권고: 30분. B3 calibrate에서 가장 긴 한 판이 약 14.4분이었으므로, 8 worker가 30분 동안 한 판도 못 끝내면
   비정상이다.

### 9.1 승인 기록

- 2026-12-26 16:16 KST, 사용자 결정 카드 "권고대로 승인, 병합 후 구현": §9 결정 1–9를 모두 권고대로 승인했다. 후보 V와 PV, 학습
  3,000판 + 검증 300판, 후보마다 1,200쌍, PV recipe(R3-POLICY-LOOP-1 설정 + N3), R1_FAIL이면 양쪽 fast5, α 0.025 Holm, worker 8과
  STOP_MEMORY 18 GB, AGENTS.md §1 한 줄, 멈춤 감시 30분. 다음은 PR 52 병합과 도구 구현(T-023)이다.

## 10. 도구와 파일 (T-023, 예정)

- 선행(완료): PR 36(V9-FAST7-1, fast7 / fast7g)은 feat/v9 `287bcb5`로 병합되었다.
- 새 파일: `src/analysis/tb_v3_bignet_b4.py`, `src/hybrid/bignet_b4_seeds.py`, `scripts/bignet_b4.py`(prepare, g0, g7, suites, selfplay,
  labels, split, train-v, train-pv, r1, arena-v, arena-pv, judge, verify, write-contract), `scripts/bignet_b4_run.sh`, 시험 두 파일.
- import만 하는 고정 파일: `h7c_selfplay.py`, `h7c_labels.py`, `h7c_train.py`, `h7r_p1_train.py`, `build_h6_value_cache.py`,
  `learn_scale.py`, `tb_v3_fast7.py`, `tb_v3_fast7g.py`, `tb_v3_fast7_evidence.py`, `rt30/fast7.py`, `rt30/value_graph.py`, 그리고 `bignet_b3.py`의 아레나와 통계 함수(필요하면 B4 파일에 옮겨 고정).
  이들은 고치지 않는다.
- 자가대국 행, 캐시, 모델은 `runs/h7r/BIGNET-B4-1/`에만 둔다(RenjuNet에서 학습한 모델에서 나온 자료). 커밋은 집계만 한다.

## 11. 리뷰와 순서

1. 이 초안의 설계 리뷰(Antigravity 또는 Codex, 사용자 선택).
2. §9 결정 승인 → 도구 구현(T-023) → 코드 리뷰 → write-contract → 병합과 단계 승인.
3. 실행은 사용자가 데스크톱 main checkout에서 한다.

## 12. 검토 기록

- v1 `78225b8`, v1.1–v1.3 `07ef941`–`76cfc0c`: §8.1 실행 안정성(멈춤 원인 조사 반영).
- v1.3 설계 리뷰 (2026-12-25, 사용자가 붙여 넣음): **BLOCK**, Major 5, Minor 4. v2에서 반영:
  - M1 policy 학습기를 `h7r_p1_train.train_policy`(replay μ 0.5)로 바로잡음, policy 행도 run 분할, `proof_one_hot` 포함 (§4, §5.2)
  - M2 replay val 유지 목록을 B4에서 새로 계산 (§4 4번)
  - M3 STOP은 판정 전체 중단, Holm 세부(p 식, 가족 크기 2, 동률), α 0.025로 정리 (§7, §9 결정 6)
  - M4 g0 단계 추가, factory 역할별 모델 규칙과 GATE 표, R1_FAIL 아레나는 양쪽 fast5 + R3 `SKIPPED` (§6)
  - M5 `STOP_MEMORY`는 기록 없는 pre-flight, 18 GB 문턱의 근거 정리, 멈춤 감시 때 worker 강제 종료와 러너 중단 (§8.1)
  - m1 자가대국 시간 근거 정정(73.2초 / 199.6초 범위), m2 run seed 범위와 PV `best.json` 계약, m3 V가 없을 때 PV value, m4 문구
- v2 `a1db7f3`: 위 반영 + 사용자 결정에 따른 fast7g 계약 안 인증(g7, §6.2).
- v2 재리뷰 (2026-12-26, 사용자가 붙여 넣음): **PASS with minors** (Minor 3). v2.1(이 문서)에서 반영: m1 fast7g 검사 네 가지(§6.1),
  m2 parent 필드 이름 구분(§6.1 표), m3 단계 이름과 PR 36 병합 완료 문구. 구현 팁(policy val 대 H3 cache 중복은 val 쪽을 D4로
  펼쳐 대조)은 T-023에서 쓴다.
