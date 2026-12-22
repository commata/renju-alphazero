# BIGNET-B2-1 계약 초안: 큰 망(N3 + B1 value)의 런타임 측정

- 상태: **초안 v1 (미승인).** 계약 JSON은 도구가 Codex 리뷰를 통과한 뒤에 쓴다(실행 승인은 별도).
- 계획: `docs/h7r/v9/V9-BIGNET-PLAN.md` §3 B2, §4 (런타임과 인증), §5 (B3 판정 기준)
- 앞 단계:
  - BIGNET-B0-1 `GO` (N3 128×10 policy, `docs/h7r/v9/BIGNET-B0-1-result.md`)
  - BIGNET-B1-1 `PASS` (N3 trunk 위 8×128 value, `docs/h7r/v9/BIGNET-B1-1-result.md`)
- 기준 브랜치: `feat/v9`. 과제 파일: T-021 (도구), 리뷰어: Codex

## 0. 한 줄 요약

N3 policy와 B1 value를 TB-V3 엔진에 얹는 새 factory를 만든다. 엔진 코드는 바꾸지 않는다. 그다음 세 가지를 한다.
- **G0:** 새 factory가 엔진을 바꾸지 않았는지 같은 수로 확인한다.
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
| 큰 망 (B) | B0 N3 `dc3aea8b…` (128×10, CPU, 스레드 1) | B1 b 2단계 best (`runs/h7r/BIGNET-B1-1/b/sp/best.pt`, 8×128, CUDA) | SHA는 B0 / B1 기록에서 읽는다 |
| H3 기준 | H3 `efee4832…` (64×4) | C5 `4e28a62a…` (1×64) | 지금 아레나의 champion 쪽 |
| H3 + 새 head (서술) | H3 | B1 a 2단계 best (8×128) | B3 대조군 후보, S400에서만 잰다 |

- **엔진:** TB-V3 (`tb_v3.ATTACK`, `tb_v2_value` 설정) 그대로. 바뀌는 것은 모델과 예산(시뮬레이션 수)뿐이다.
- **런타임:**
  - fast5: 기준판. 새 factory의 기본 경로이다.
  - fast6: 정확한 속도 개선이다. 다만 인증은 canonical 모델에만 있으므로 N3 모델로 재인증한다(R1).
  - fast6g / fast7 / fast7g: 이 계약에서 쓰지 않는다. value CUDA Graph는 망 모양이 바뀌면 graph를 새로 잡아야 하고, 인증도
    canonical 모델에 묶여 있다(AGENTS.md §1). 필요하면 B3 뒤에 별도 런타임 단계로 한다(§9 결정 1).
- **GPU policy:** 이 계약에서 만들지 않는다. B급 최적화라 비열등 아레나가 필요하다(계획서 §4). §6의 규칙으로 필요 여부만
  판정한다.

### 2.1 새 factory `analysis.tb_v3_bignet`

- 지금 후보 모델 통로(`tb_v3_net`, `tb_v3_fast6_net`, `tb_v3_head_net`)는 모두 H3 trunk 동결을 확인하므로 N3를 받을 수 없다.
- 새 factory는 versioned factory이다. 엔진과 런타임 검사(`tb_v3.check_identity`, `track_b_guard.check_runtime_sources`,
  fast5 / fast6 binding 검사)는 `tb_v3_head_net`과 같은 순서로 한다. 다른 점은 모델 검사이다.
  - policy: `RootPolicy`로 읽고, 구조가 허용 목록에 있어야 한다. 허용 목록은 `{64×4 (H3), 128×10 (N3)}`이다.
  - value: `ValueLeaf`(H6-2a 메타데이터)로 읽는다. value 체크포인트의 trunk와 policy head 텐서가 짝지은 policy 체크포인트와
    비트 단위로 같아야 한다(`tb_v3_head_net.check_trunk`과 같은 방식).
  - 받는 모델 SHA는 호출자가 계약과 기록에서 읽어 넘긴다. factory 안에서 정하지 않는다.
- 진입점은 둘이다.
  - `make_gate_agent(stage, ...)`: G0 / R1 / 측정 단계 전용. stage마다 허용 SHA가 정해져 있다.
    - 측정 단계는 fast6 인증이 없는 모델(B1 a, R1 전의 큰 망)도 fast6으로 만들 수 있다. 이때 agent에 `uncertified=True`를
      표시하고, 시간 측정에만 쓴다. 같은 수 인증이 없어도 한 수당 시간은 잴 수 있기 때문이다. 아레나에는 절대 쓰지 않는다.
  - `make_agent(..., passed)`: B3 이후용. R1 통과 기록이 담은 SHA만 받는다. 이 계약에서는 만들기만 하고 쓰지 않는다.
- canonical이 아니다. 웹, 벤치마크, `analysis.canonical`은 바뀌지 않는다. AGENTS.md §1에 한 줄이 는다(§9 결정 6).

## 3. 단계

### 3.1 G0: factory 동치 (같은 수)

- 새 factory를 canonical 모델(H3 + H6v3 `a0fcccc4…`)로 만들고, canonical fast5 agent(`analysis.canonical`)와 같은 수를
  두는지 비교한다.
  - 기존 후보 통로(`tb_v3_head_net` 등)는 AGENTS.md §1에서 쓸 수 있는 도구가 정해져 있어 여기서 쓰지 않는다. canonical
    agent는 기준으로 쓸 수 있다.
- 게임 수는 20판이다(G2 게임 집합의 앞 20판: 측정 시드 8800, cycle 1, index 10–29).
- 모든 수가 같아야 통과이다. 수 하나라도 다르면 STOP이고, 그 뒤 단계는 하지 않는다.
- 이 검사는 새 factory의 엔진 경로가 기존 경로와 같다는 증거이다. 큰 망에 대해서는 아무것도 말하지 않는다.

### 3.2 R1: N3 모델의 fast5 = fast6 재인증

- 큰 망(B)으로 G2와 **같은 60판**(측정 시드 8800, cycle 1, index 10–69)을 fast5와 fast6으로 각각 둔다. 60판 모두 같아야
  통과이다(LEARN-SCALE-1 R1과 같은 방식).
- 통과하면 B3에서 큰 망을 fast6으로 둘 수 있다. 실패하면 측정은 fast5로만 하고, B3도 fast5로 둔다(fast6 시간은 서술용으로만
  기록).
- 같은 60판의 시간 비율(fast6 / fast5)도 기록하지만 서술용이다.

### 3.3 측정: 한 수당 시간

- **조건:** 8 worker(지금 아레나와 같다), CUDA value, CPU policy 스레드 1, 데스크톱에 다른 실행 없음(AGENTS.md 2.2).
  각 구성은 자기 프로세스 풀에서 따로 돈다.
- **게임:** 자가대국(같은 구성끼리) 40판. 시작 국면은 새 측정 시드 블록에서 만든다(도구가 기존 시드 레지스트리와 충돌을
  검사한다). 모든 구성이 같은 40개 시작 국면을 쓴다.
  - worker마다 첫 판은 워밍업으로 시간에서 뺀다(모델 적재, CUDA 초기화).
- **구성 (7개):**

  | 구성 | 런타임 | 예산 |
  |---|---|---|
  | 큰 망 B | fast5 | S400 |
  | 큰 망 B | fast6 (R1 통과 시) | S400 |
  | H3 + C5 | fast6 | S400 / S600 / S800 / S1200 |
  | H3 + B1 a (서술) | fast6 | S400 |

  - 예산은 `h7c_budget.budget(k)`, k = 8 / 12 / 16 / 24 이다(simulations 50k, tactical_simulations 100k).
  - H3 쪽 런타임은 fast6이다. B3 아레나가 fast6으로 돌기 때문이다. H3 + C5의 fast6 인증(S400)은 LEARN-SCALE-1 R1에 있다.
    S600 이상과 B1 a는 같은 수 인증 대상이 아니다. 이 단계는 시간만 재므로 `uncertified` 표시로 충분하다(§2.1).
- **지표:**
  - 주 지표: 엔진이 둔 수 전체의 평균 초(경로 무관). 판 단위 bootstrap 95% 구간(10,000회, 시드 고정)도 함께 기록한다.
  - 서술 지표: 중앙값, 경로별(트리 / 솔버) 평균, 판당 시간, policy와 value 호출 수, 최대 VRAM.

## 4. 판정 (미리 고정)

B2는 강도를 판정하지 않는다. 다음 세 가지를 기록으로 정한다.

### 4.1 같은 시간 상대 예산

- T_B = 큰 망 S400의 평균 초 / 수. 런타임은 R1 통과 시 fast6, 아니면 fast5이다.
- T_H(k) = H3 + C5의 평균 초 / 수 (k = S400, S600, S800, S1200).
- **상대 예산:** |T_H(k) / T_B − 1|이 가장 작은 k이다. 그 차이가 10% 이하이면 `MATCHED(k)`로 기록한다.
- 10%를 넘으면 다음과 같이 기록한다.
  - T_B가 T_H(S1200)보다 10% 넘게 크면 `OUT_OF_GRID_HIGH`이다. B3 같은 시간 아레나에는 더 큰 H3 예산이 필요하다(사용자 결정).
  - T_B가 두 예산 사이에 있으면 `BETWEEN(k1, k2)`이다. 시간에 맞춘 예산을 보간할지 사용자가 정한다.
  - T_B가 T_H(S400)보다 작으면 `FASTER`이다(예상 밖). 같은 시간 아레나의 상대는 S400이다.

### 4.2 B3 비용과 GPU policy 필요 여부

- B3 추정 시간 = (같은 시뮬레이션 아레나 1,200쌍) + (같은 시간 아레나 1,200쌍).
  - 아레나 한 판의 시간은 두 쪽의 판당 시간 평균의 합이다. 8 worker 기준으로 계산한다.
- **규칙:** B3 추정이 48시간 이하이면 `CPU_POLICY_OK`이다. B3를 지금 런타임으로 진행한다.
- 48시간을 넘으면 `GPU_POLICY_FIRST`이다. B3 전에 B급 런타임 단계(GPU policy 또는 배치 서버, V9-FAST8-PLAN)를 권고한다.
  사용자가 정한다.
- 48시간은 운영 기준이다(§9 결정 5). 근거: 지금까지 가장 긴 단일 실행은 LEARN-SCALE-1 자가대국 약 21시간이었다.

### 4.3 런타임 인증

- `G0_PASS` / `G0_FAIL`, `R1_PASS` / `R1_FAIL`을 기록한다. G0 실패는 계약 전체 STOP이다. R1 실패는 B3를 fast5로 두게 할 뿐이다.

## 5. N2 재검토 조건

- B0 결과에서 N2(128×6)는 전술 조건으로 STOP이었지만 보존하기로 했다.
- `GPU_POLICY_FIRST`가 나오면 B2 결과 문서에 "N2로 비용을 줄이는 대안"을 서술로 적는다. N2는 연산량이 N3의 약 60%이다.
  N2를 다시 쓰려면 새 계약이 필요하다(전술 조건 재검토 포함).

## 6. 단계와 예상 시간 (RTX 5070, 8 worker)

| 단계 | 내용 | 예상 |
|---|---|---|
| prepare | 모델 SHA(B0 / B1 기록), 엔진 / 런타임 검사, 시드 충돌 검사, 빈 runs 폴더 | 몇 분 |
| g0 | H3 + H6v3 20판, 새 factory 대 canonical (fast5) | 약 15분 |
| r1 | 큰 망 60판, fast5와 fast6 | 약 1–1.5시간 (fast5 쪽이 길다) |
| measure | 7개 구성 × 40판 | 약 2–3시간 (큰 망 S400과 H3 S1200이 길다) |
| judge | §4 계산 | 몇 초 |

- 합계 약 3.5–5시간. 큰 망의 실제 속도에 따라 크게 바뀐다. 가장 큰 불확실성은 fast5 큰 망의 policy 호출 비용이다
  (CPU 배치 1, 연산량 약 10배).

## 7. 도구와 파일

- `src/analysis/tb_v3_bignet.py`: 새 factory (§2.1)
- `scripts/bignet_b2.py`: 단계 도구 (prepare, g0, r1, measure, judge, verify, write-contract)
- `scripts/bignet_b2_run.sh`: 데스크톱 러너
- `tests/test_tb_v3_bignet.py`, `tests/test_bignet_b2.py`
- 측정 시드: 새 블록, `src/hybrid/bignet_b2_seeds.py`(기존 레지스트리와 충돌 검사)
- 기록: `docs/h7r/v9/BIGNET-B2-1/<stage>.json`, 원본 게임은 `runs/h7r/BIGNET-B2-1/`

## 8. 하지 않는 것

- 강도 측정. 아레나는 B3에서 한다.
- 모델 채택. canonical, 웹, 벤치마크는 그대로이다.
- 엔진, 런타임 소스, 고정 파일 수정. fast6g / fast7 / fast7g 경로 사용.
- GPU policy 개발.

## 9. 결정이 필요한 항목

1. **런타임 범위:** fast5 + fast6(R1 재인증 포함)으로 한다. fast7g 계열은 B3 뒤로 미룬다. (권고)
   - 대안: fast5만 잰다(R1 생략, 1시간 이상 절약). 다만 B3도 fast5로 돌아야 해서 B3가 느려진다.
2. **G0:** 새 factory 대 canonical fast5 agent, H3 + H6v3 20판, 모든 수 같음. (권고)
3. **측정 방식:** 8 worker 자가대국, 구성당 40판, worker별 첫 판 제외, 주 지표는 평균 초 / 수. (권고)
4. **같은 시간 상대:** H3 + C5 S400 / S600 / S800 / S1200 중 가장 가까운 예산, 허용 오차 10%(계획서 §5와 같음). (권고)
5. **GPU policy 규칙:** B3 추정 48시간 초과면 `GPU_POLICY_FIRST` 권고, 결정은 사용자. (권고)
   - 대안: 문턱을 24시간 또는 72시간으로 둔다.
6. **AGENTS.md §1 한 줄:** `tb_v3_bignet`은 `bignet_*` 도구만 쓰고 canonical이 아니라는 규칙. 구현 PR에 같이 넣는다. (권고)
7. **H3 + B1 a 측정:** S400에서만 서술용으로 잰다(약 15분). B3 대조군 선택은 B3 초안에서 정한다. (권고)

## 10. 검토 기록

- (없음)
