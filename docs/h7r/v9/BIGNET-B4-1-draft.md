# BIGNET-B4-1: 큰 망 자가대국 학습 한 세대 (계약 초안)

- 상태: **초안 v1 (미승인).** 계획서 `docs/h7r/v9/V9-BIGNET-PLAN.md` §3의 B4 첫 세대이다.
- 근거: BIGNET-B3-1 `BIGNET_STRONGER` (`docs/h7r/v9/BIGNET-B3-1-result.md`). 사용자 결정(2026-12-25 프로젝트 대화): B4 설계 시작,
  "한 세대만 돌려 보고 강해질 때만 계속".
- 도구: T-023(예정). 이 초안이 승인된 뒤 구현한다.

## 0. 한 줄 요약

B3의 큰 망(N3 128×10 policy + B1 b 8×128 value, 이하 **champion B**)으로 TB-V3 + fast6 S400 자가대국 3,000판(+ 검증 300판)을 두고,
그 자료로 후보 둘을 학습한다. **V**(value head만 다시 학습)와 **PV**(policy도 미세조정 + V의 value)이다. 두 후보를 champion B와
S400 1,200쌍씩 붙여 Holm 보정으로 판정한다. 어느 하나라도 `STRONGER`이면 다음 세대(B4-2, 새 계약)로 가고, 아니면 루프를 멈춘다.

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
| 실행판 | fast6 (`b1baf662…`, cuda). R3 재생만 fast5 |
| champion B | policy `runs/h7r/BIGNET-B0-1/n3/e10/best.pt` (`dc3aea8b…`), value `runs/h7r/BIGNET-B1-1/b/sp/best.pt` (SHA는 B2 계약 기록) |
| champion B 인증 | fast6 S400(k = 8), B2 R1 키 `2df2af66…`. B3 G0에서도 같은 수 확인 |
| 자가대국 actor | champion B, S400 (400 / 800) |
| 자가대국 규칙 | `h7c_selfplay.play_game` 그대로 (opening 무작위 2수, 처음 4수 온도 1.0, 목표 `h7c-target-v1`) |
| 아레나 상대 | champion B, S400, 모든 후보에 같다 |
| factory | 새 `analysis.tb_v3_bignet_b4` (§6). B2 / B3 factory는 그 계약이 SHA를 고정하므로 고치지 않는다 |

## 4. 자가대국과 자료

- **학습 자가대국:** 3,000판(§9 결정 2). **검증 자가대국:** 300판, 다른 run seed. 둘 다 한 단계, 같은 깨끗한 생성 커밋에서 만든다
  (LEARN-SCALE-1 §3.1과 같은 이유: `h7c_train.rows_source`가 생성 출처 하나를 요구한다).
- 재개: 끝난 판은 서명으로 이어 붙인다. HEAD나 작업 트리가 바뀌면 재개를 거부한다(`STOP_SOURCE`).
- 라벨: `h7c_labels.py`(from_ply 5, outcome 0.1, proof 1.0, fast4 probe) → `build_h6_value_cache.py`. 분할은 LEARN-SCALE-1 §4.1처럼
  run으로 나눈다(학습 run 전부 train, 검증 run 전부 val, salt 분할 마스크만 푼다).
- policy 행: 자가대국 기록의 `target`(S400 방문 분포, `kind = visits`)을 그대로 쓴다. actor가 이미 S400이므로 재탐색(retarget)은 하지
  않는다.
- 시드: 학습 run, 검증 run, suite 둘, 아레나 넷, bootstrap 하나. 구현 때 기존 레지스트리와 커밋된 기록을 모두 검사해 겹치지 않는 값으로
  정하고 계약에 고정한다.
- 예상 시간: B3 calibrate 실측(큰 망 40판 900초, 8 worker)으로 판당 약 180초 → 약 160판/시간. 3,300판 약 21시간.
  worker 수는 "장시간 실행 멈춤 원인 찾기" 스레드 결과에 따라 정한다(§9 결정 7).

## 5. 후보 학습

### 5.1 V: value head만 다시 학습

- 시작: B1 b value 체크포인트(warm start). trunk(N3) 동결, value head 8×128만 학습한다.
- recipe: BIGNET-B1-1 stage 2와 같다(`configs/h7c/c1_value.json`: epochs 3, batch 1024, D4, lr 2e-4). cycle(이번 3,000판) : replay
  (H6 v3 캐시) = 50 : 50. 선택 규칙도 같다(10회 평가, replay val ≤ 1.05 × parent 중 objective 최소).
- 공통 검증: 검증 300판(cycle val)과 B1의 replay val을 쓴다. cycle val 마스크는 LEARN-SCALE-1 §4.1과 같다.
- 후보가 없으면 `NO_CANDIDATE`, V 아레나는 `NOT_AVAILABLE`.

### 5.2 PV: policy 미세조정 + V의 value

- policy 시작과 KL teacher, guard 기준은 모두 **N3**이다(`h7c_train.train_policy`는 teacher를 인자로 받는다. 학습기는 고치지 않고
  import해서 부른다).
- recipe: R3-POLICY-LOOP-1과 같은 설정(batch 512, 2 epoch, lr 2e-4, wd 1e-4, min lr 0.05, kl_lambda 0.5, D4, 평가 10회, BN eval),
  RenjuNet replay μ 0.5(H3 cache, train split). guard: RenjuNet val top-1이 N3보다 2%p 넘게 떨어진 평가는 제외(§9 결정 4).
- value는 V의 후보를 그대로 쓴다. 그래서 PV와 V는 policy만 다르다. V가 `NO_CANDIDATE`이면 PV는 B1 b value를 쓴다(기록에 남김).
- policy 후보가 없으면 `NO_CANDIDATE`, PV 아레나는 `NOT_AVAILABLE`.
- 주의: PV의 policy trunk는 바뀌고 value trunk는 N3 그대로이다. B2 factory는 두 trunk가 같기를 요구했지만, 엔진은 policy와 value를
  따로 부르므로(지금도 체크포인트가 둘) 실행에는 문제가 없다. 새 factory는 이 조합을 명시적으로 허용하고 둘 다 SHA로 기록한다.

### 5.3 오프라인 지표 (서술, 판정에 들어가지 않음)

- V: cycle val / replay val weighted MSE, 부호 정확도, parent(B1 b) 대비 비율.
- PV: RenjuNet val top-1(N3 55.088% 대비), cycle val CE / KL, 검증 300판의 S400 방문 분포 top-1 일치율.

## 6. factory와 fast6 재인증

- 새 `analysis.tb_v3_bignet_b4`는 B3 factory와 같은 검사(엔진, 런타임, 모델 SHA, 예산 표)를 하고, 계약 안에서 학습된 후보 체크포인트를
  **train 기록에 적힌 SHA로만** 받는다. 예산은 S400(k = 8)만 둔다.
- 후보마다 fast6로 아레나를 두기 전에 R1을 둔다: 같은 후보를 fast5와 fast6로 G2 60판 두어 모든 수가 같아야 한다(B2 / B3 R1과 같은
  규칙과 결과 구분: `R1_PASS` / `R1_FAIL` / `STOP_RUNTIME` / `STOP_ILLEGAL`). `R1_FAIL`인 후보의 아레나는 fast5로 둔다(시간 약 2.7배,
  §9 결정 5).
- 아레나마다 R3: suite마다 10쌍을 fast5로 다시 두어 같은 수를 확인한다.

## 7. 아레나와 판정

- 후보(V, PV) 각각 대 champion B, S400 양쪽, 새 suite 둘(각 600쌍, 같은 suite를 두 아레나가 함께 씀) = 1,200쌍.
- 통계는 B3와 같다: 쌍 점수, suite 단위 블록 bootstrap 20,000회, 개선 = 점수 − 0.5.
- **판정 (아레나마다, Holm, 단측 α 0.05):**
  - `STRONGER`: Holm 보정 p ≤ α (두 아레나 중 작은 p는 0.025, 큰 p는 0.05와 비교)
  - `WEAKER`: 단측 95% 상한 < 0
  - `NOT_ESTABLISHED`: 그 밖
  - `NOT_AVAILABLE`: 후보 없음, 또는 STOP
- **세대 판정:**
  - `GEN_STRONGER`: 하나 이상 `STRONGER`. 다음 세대 actor 후보는 `STRONGER` 중 점추정이 큰 쪽(같으면 V, 바뀐 것이 적으므로).
  - `GEN_NOT_STRONGER`: `STRONGER`가 없음. 루프를 멈추고 원인(자료 양, recipe)을 따로 본다.
  - 두 후보 모두 `WEAKER`이면 결과 문서에 따로 적는다(`GEN_WEAKER` 표시).
- 검출력(B3 쌍 sd 0.26–0.28 기준): SE 약 0.75%p. 실제 +3%p면 Holm 첫 비교(단측 0.025) 기준 약 98%, +2%p면 약 76%.

## 8. 단계와 예상 시간 (데스크톱, 8 worker 가정)

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| prepare | 모델, 캐시, 시드 검사, 스모크 1판 | 약 10분 |
| suites | suite 둘 | 수 분 |
| selfplay | 검증 300판 + 학습 3,000판, 같은 생성 커밋 | 약 21시간 |
| labels / split / cache | 라벨, run 분할, 공통 검증 마스크, 캐시, policy 행 | 약 0.5시간 |
| train-v | V 학습 | 약 20분 (B1 stage 2 실측 기준) |
| train-pv | PV policy 학습 (128×10, 약 18만 행 × 2 epoch + replay) | 약 1시간 (추정, 첫 실행에서 잰다) |
| r1 | 후보 둘 R1 (각 fast5 약 57분 + fast6 약 23분) | 약 2.7시간 |
| arena-v, arena-pv | 각 1,200쌍 + R3 | 각 약 17시간 (B3 arena-t 실측 기준) |
| judge | 판정 | 수 분 |

- 합계 약 60시간(약 2.5일). 단계마다 기록을 커밋하고, 중간에 멈추면 같은 커밋에서 이어 간다.
- 줄이는 방법(§9 결정 3): 후보 하나만 두면 약 43시간이다.

### 8.1 장시간 실행 안정성

B3 아레나는 세 번 멈췄다(arena-s b3-a 769판에서 약 7.5시간 멈춘 뒤 `BrokenProcessPool`, b3-b 740판에서 약 50분, arena-t b3-b
710판에서 약 7시간). 원인 조사 스레드는 WSL 메모리 부족으로 결론 냈다(세 번째 멈춤 직전 커널 기록에 python과 cuda-EvtHandlr의 page allocation
failure가 반복; PC RAM 32 GB). 데스크톱 `.wslconfig`가 WSL을 memory 8 GB, swap 8 GB로
제한하고, worker 8개는 시작할 때 이미 개당 약 0.75 GB(CPU 측정, CUDA 몫 제외)를 쓴다. 여기에 `ValueLeaf._cache`가 worker가 살아
있는 동안 leaf당 최대 20만 개(약 533 MB)까지 쌓이고, 아레나 worker는 leaf가 둘이라 8 worker면 최대 약 8.5 GB가 는다. 그래서 캐시를 비워도 8 GB에서는 여유가 거의 없고, B4
도구는 다음을 둔다(고정 파일 `h6_value_leaf.py`, B2 / B3가 SHA를 고정한 `progress.py`, `learn_scale.py`는 고치지 않고 새 파일에서):

1. worker가 판을 마칠 때마다 leaf의 캐시를 비운다. 캐시는 같은 국면의 평가를 기억할 뿐이므로 수는 바뀌지 않아야 한다. 이것은 G0(새
   factory가 B2 / B3 원본 게임과 같은 수를 두는지)와 R1, R3로 확인된다.
2. 진행 줄에 worker별 RSS, MemAvailable, 스왑 사용량을 남긴다(약 1분마다).
3. 시작 전 메모리 점검: prepare와 대국 단계마다 `/proc/meminfo`의 MemTotal과 MemAvailable을 기록하고, MemTotal이 18 GB 미만이면
   대국을 시작하지 않고 멈춘다(`STOP_MEMORY`). 8 worker의 예상 최대치는 시작 약 6 GB + 캐시 약 8.5 GB = 약 14.5 GB이다(CUDA의
   호스트 메모리 몫은 재지 않음). 데스크톱 WSL 한도는 2026-12-25에 20 GB로 올렸다(free -m: total 20001, available 19043, swap 8192).
4. 정해진 시간(§9 결정 9, 권고 30분) 동안 끝난 판이 없으면 풀을 멈추고 기록 없이 종료한다. 끝난 판은 남으므로 같은 커밋에서 다시 돌려
   이어 간다.

## 9. 결정이 필요한 항목

1. **후보 둘(V, PV)을 모두 둘지.** 권고: 둘 다. PV만 두면 약해졌을 때 원인을 가를 수 없고, V만 두면 계획서의 "policy + value 함께"를
   시험하지 않는다.
2. **자가대국 판수.** 권고: 학습 3,000판 + 검증 300판(약 21시간). 5,000판이면 약 33시간이다. POLICY-LOOP는 사이클당 1,000판,
   LEARN-SCALE-1은 10,000판까지 늘려도 value 아레나가 오르지 않았다. 첫 세대는 비용을 줄이고 결과를 본 뒤 B4-2에서 늘릴지 정한다.
3. **아레나 규모.** 권고: 후보마다 1,200쌍(B3와 같은 검출력). 600쌍으로 줄이면 SE가 약 1.06%p가 되어 +3%p 검출력이 약 80%로 떨어진다.
4. **PV policy recipe.** 권고: R3-POLICY-LOOP-1 설정 + teacher / guard = N3, guard 2%p. 64×4에서 이 recipe는 약해졌으므로, 다른 recipe
   (KL을 키우거나 replay를 늘림)는 이번 결과를 본 뒤 정한다.
5. **R1_FAIL 후보의 처리.** 권고: fast5로 아레나를 둔다(시간이 늘지만 결과는 유효). 대안은 그 후보를 `NOT_AVAILABLE`로 두는 것이다.
6. **판정 규칙.** 권고: Holm 단측 α 0.05, 세대 판정은 `STRONGER` 하나 이상이면 다음 세대.
7. **worker 수와 메모리.** 권고: worker 8 유지, WSL 한도 20 GB(PC RAM 32 GB), MemTotal 18 GB 미만이면 `STOP_MEMORY`. 한도를 올린 뒤의
   장시간 실행은 아직 검증하지 않았으므로, 첫 실행에서 한 풀이 750판을 넘길 때의 메모리 기록(B3에서 멈춘 구간)을 확인한다.
8. **AGENTS.md §1에 한 줄 추가.** `tb_v3_bignet_b4`는 `bignet_b4` 도구만 쓰고, canonical이 아니며 웹, 벤치마크, `analysis.canonical`은
   그대로라는 줄이다.
9. **멈춤 감시 시간.** 권고: 30분. 큰 망 한 판은 길어야 수 분이므로 8 worker가 30분 동안 한 판도 못 끝내면 비정상이다.

## 10. 도구와 파일 (T-023, 예정)

- 새 파일: `src/analysis/tb_v3_bignet_b4.py`, `src/hybrid/bignet_b4_seeds.py`, `scripts/bignet_b4.py`(prepare, suites, selfplay, labels,
  train-v, train-pv, r1, arena-v, arena-pv, judge, verify, write-contract), `scripts/bignet_b4_run.sh`, 시험 두 파일.
- import만 하는 고정 파일: `h7c_selfplay.py`, `h7c_labels.py`, `h7c_train.py`, `build_h6_value_cache.py`, `learn_scale.py`,
  `bignet_b3.py`의 아레나와 통계 함수(필요하면 B4 파일에 옮겨 고정). 이들은 고치지 않는다.
- 자가대국 행, 캐시, 모델은 `runs/h7r/BIGNET-B4-1/`에만 둔다(RenjuNet에서 학습한 모델에서 나온 자료). 커밋은 집계만 한다.

## 11. 리뷰와 순서

1. 이 초안의 설계 리뷰(Antigravity 또는 Codex, 사용자 선택).
2. §9 결정 승인 → 도구 구현(T-023) → 코드 리뷰 → write-contract → 병합과 단계 승인.
3. 실행은 사용자가 데스크톱 main checkout에서 한다.

## 12. 검토 기록

- v1 `78225b8`.
- v1.3 (이 문서): 멈춤 조사 결론 반영(worker 8, WSL 20 GB, MemTotal 18 GB 문턱, 스왑 기록).
- v1.2: §8.1 원인 갱신(WSL 8 GB 한도, 멈춤 세 번), 시작 전 메모리 점검, 결정 7 갱신.
- v1.1: §8.1 실행 안정성(판 사이 캐시 비우기, RSS 기록, 멈춤 감시), §9 결정 9. 멈춤 원인 조사 스레드의 중간 결과 반영.
