# VALUE-HEAD-1 계약 초안 (v2): value head를 키우면 S400에서 강해지는가

- 상태: **초안**. 사용자 승인 전이고, 계약 JSON은 아직 없다. 모든 단계의 실행 승인은 `false`다.
- 브랜치: `feat/v9`
- 근거: `docs/h7r/v9/VALUE-DIAG-1-result.md`. 사용자가 2026-12-15 결정 카드에서 "VALUE-HEAD-1 초안 (h8x128, h16x128)"을 골랐다. 사전 규칙의 판정은 ALIGNMENT였으며, 이 선택은 그와 다르다.
- 담당: Claude(초안, 도구). 리뷰: Codex(설계, 코드). 승인과 실행: 사용자.
- v2: Codex 설계 리뷰 BLOCK(`c298c63`, Major 3, Minor 3)을 반영했다(§11).

## 0. 한 줄 요약

LEARN-SCALE-1의 10,000판 자료를 그대로 쓰고 바꾸는 것은 value head 크기 하나뿐이다. C5 head를 8×128과 16×128로 넓혀 계약 안에서 다시 학습하고, 각각 H3 + C5와 S400 아레나 1,200쌍을 둔다. 두 후보에는 Holm 보정을 적용한다.

## 1. 질문과 해석

- **질문:** trunk와 policy(H3), 자료(LEARN-SCALE-1 cond 10000 캐시 + replay anchor), 학습 설정(`configs/h7c/c1_value.json`), 선택 규칙을 모두 그대로 두고 value head만 키우면, TB-V3 S400에서 C5보다 강해지는가?
- **왜 지금인가:** VALUE-DIAG-1에서 head를 키우자 replay val이 처음으로 단조롭게 내려갔다(0.577 → 0.540 / 0.529). epoch만 2배로 늘리면 그대로였다. 반면 오프라인 순위 지표는 판별력이 약하다. 그래서 아레나로 확인한다.
- **해석 규칙(미리 고정):**
  - 다음 계약의 기본 head는 §6.2 표대로 정한다. 자가대국 actor 교체는 그 뒤 단계다.
  - 둘 다 `STRONGER`가 아니면, 오프라인 개선이 C5 대비 기력으로 이어졌다는 근거가 없는 것이다. 다음은 VALUE-TARGET-1(z + Q 타깃)과 과신 보정이다.
- **이 실험이 보여 줄 수 있는 범위:** C5 대비 `STRONGER`는 "같은 10k 자료로 다시 학습한 큰 head 후보가 현재 champion보다 강하다"는 근거다. head 확대 자체의 기여(같은 자료로 학습한 LS10000 대비)를 분리하지는 않는다. 그 비교가 필요하면 별도 아레나(후보 대 LS10000)로 한다. 결론 문구도 이 범위로 제한한다.

## 2. 무엇이 같고 무엇이 다른가

| 항목 | LEARN-SCALE-1 10k 후보 | VALUE-HEAD-1 후보 |
|---|---|---|
| policy, trunk | H3 (`efee4832…`), 동결 | 같음 |
| 학습 자료 | cond 10000 캐시 + replay anchor 50 : 50 | 같은 파일(SHA 대조) |
| 학습 설정, 선택 규칙 | `c1_value.json`, replay guard 1.05 | 같음 |
| parent | C5 (`4e28a62a…`) | C5를 출력이 같게 넓힌 것(VALUE-DIAG-1 `widen_value_head`) |
| value head | 1×64 (1.46만 매개변수) | **8×128 (약 23만), 16×128 (약 46만)** |
| 엔진, 예산 | TB-V3 + fast6, S400 / 전술 800 | 같음 |

## 3. 후보 모델: 계약 안에서 다시 학습한다

- VALUE-DIAG-1 탐침 파일은 쓰지 않는다. 메타데이터가 frozen `ValueLeaf`의 형식(`stage: H6-2a`, `trunk_frozen`, `parent_h3_checkpoint_sha256`)이 아니고, 계약 밖에서 만들어졌기 때문이다. 같은 코드로 계약의 `train` 단계에서 다시 학습한다.
- 넓히기: 새 채널은 기존 은닉 유닛으로 가는 가중치를 0, 새 은닉 유닛은 출력으로 가는 가중치를 0으로 둔다. 학습 전 출력이 C5와 같다(VALUE-DIAG-1 시험). 새 가중치 초기화 시드는 고정한다(0).
- 학습: `hybrid.h7c_train.train_value`를 그대로 부른다. 입력 검사는 LEARN-SCALE-1 `train_condition`과 같다.
  - cond 10000 캐시 manifest
  - replay 라벨과 분할 SHA
  - keep 목록
  - config SHA
  - C5 SHA
  - val 행 삭제 0건
- 후보 메타데이터: LEARN-SCALE-1 후보와 같은 H6-2a 형식에 `value_head: [channels, hidden]`와 `widened_from: C5 SHA`를 더한다.
- 학습 결과가 VALUE-DIAG-1 탐침과 비트까지 같을 필요는 없다(GPU 비결정성). 계약 기록에는 replay val과 cycle val을 탐침 값과 나란히 적되, 서술용으로만 쓴다.
- `NO_CANDIDATE`(replay guard를 통과한 checkpoint가 없음)이면 그 후보의 아레나는 `END_NO_CANDIDATE`로 생략한다.

## 4. 엔진에 올리기: 새 factory

- `tb_v3_net.ARCHITECTURE`는 `value_channels 1`, `value_hidden 64`로 잠겨 있다. 이 파일은 고치지 않는다(LEARN-SCALE-1 계약 소스, 엔진 경계). `tb_v3_net._build`는 기본 엔진 예산(50 / 100, `tb_v2_value.TB_V2_VALUE`)으로 만들고 `h7c_budget`은 구조 검사에서 큰 head를 거부하므로, 둘 다 이 계약에 쓰지 않는다(리뷰 M1).
- 새 모듈 `src/analysis/tb_v3_head_net.py`가 fast5와 fast6 **양쪽의 S400 agent**를 직접 만든다.
  - **예산:** 양쪽 모두 딕셔너리를 먼저 병합한다: `MCTSV8Agent(seed=…, root_policy=…, leaf_value=…, **{**tb_v2_value.TB_V2_VALUE, **budget(8)}, **tb_v2_value.ENGINE_OPTIONS)`. 그 위에 `E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)`를 씌운다. 만든 직후 `simulations == 400`, `tactical_simulations == 800`을 검사한다.
  - **runtime:** 양쪽 모두 `track_b_guard.check_runtime_sources()`와 `tb_v3_fast5.check_sources()`를 먼저 검사한다(`tb_v3_fast6_net`의 검사 순서). 그다음 fast5 쪽은 `tb_v3_fast5.check_sources()`, `check_bound()`와 `rt30.fast6.frozen_bindings()`를 검사한다. fast6 쪽은 `tb_v3_fast6_evidence.check_fast6_evidence()`, `tb_v3_fast6.check_sources()`, `check_bound(PARTS)`를 검사한다. 엔진 identity(`tb_v3.check_identity()`, `tb_v2_value.config_hash()`)는 양쪽 모두 검사한다.
  - **허용 모델(리뷰 M2):** 아래 셋만 받는다.

    | 대상 | value head | 허용 조건 |
    |---|---|---|
    | C5 | 1×64 | 계약에 고정된 C5 SHA(`4e28a62a…`)와 그 metadata SHA |
    | h8x128 | 8×128 | 이 계약 `train` 기록의 h8x128 후보 SHA(체크포인트, metadata) |
    | h16x128 | 16×128 | 이 계약 `train` 기록의 h16x128 후보 SHA |

    구조는 `ARCHITECTURE`에서 value head 두 값만 위 표대로 다를 수 있다. policy는 H3(`efee4832…`)만 받는다.
  - **trunk 동결 검사:** value 체크포인트의 trunk와 policy head 텐서가 H3 체크포인트와 비트까지 같아야 한다. 메타데이터만 믿지 않는다.
  - **나머지 검사:** 경로, leaf SHA, H6-2a 메타데이터(`tb_v3_net.check_models`의 구조 외 검사와 같다).
  - **진입점:**
    - `make_recert_agent(stage='r1', …)`: R1 짝 검사의 fast5·fast6 양쪽. 통과 기록을 읽지 않고, 계약 JSON과 train 기록만 읽는다.
    - `make_agent`: 아레나와 R3. 이 계약의 R1 통과 기록에 있는 모델만 받는다.
  - **모델 SHA 기록:** R1, R3, 아레나의 모든 대국 기록에 실제로 로드한 모델 SHA 네 개(policy·value 체크포인트와 metadata)를 남기고, 비교 전에 기대값과 대조한다.
  - **사용 범위:** `value_head` 도구만 import한다. `canonical`, 웹, 벤치마크는 그대로다.
- `ValueLeaf`(frozen `h6_value_leaf.py`)는 메타데이터의 `model_config`로 모델을 만들므로 큰 head도 그대로 읽는다. 고치지 않는다.

## 5. fast6 재인증 (AGENTS.md §1: 표준 모델 밖의 value는 계약 안에서 재인증)

- **R1 (C5, h8x128, h16x128 각각):** G2와 같은 60판(시드 8800, cycle 1, index 10–69)을 fast5와 fast6으로 둔다. 시간과 identity 필드를 빼고 모두 같아야 통과다. 비교 규칙과 process 격리는 LEARN-SCALE-1 R1·R2와 같다. C5도 이 계약에서 다시 잰다(리뷰 M2). LEARN-SCALE-1 R1 기록을 승계하는 규칙은 두지 않는다.
- **R3 (아레나마다):** suite마다 첫 10쌍씩, 합 20쌍(40판)을 fast5로 다시 두어 비교한다(LEARN-SCALE-1 R3와 같다).
- 실패하면 그 모델이 들어간 아레나는 `STOP_RUNTIME`이다. fast5로 자동 전환하지 않는다.

## 6. 아레나와 판정

- **구성:** 후보 h8x128 대 H3 + C5, 후보 h16x128 대 H3 + C5. 각 1,200쌍(새 suite 둘 × 600쌍), S400 대 S400, CUDA, fast6. worker는 LEARN-SCALE-1이 고른 8을 쓰되, 실행 전 같은 대국 동일성 비교로 다시 확인한다.
- **suite와 시드:** 이 계약 전용 새 suite 둘과 새 아레나·bootstrap 시드를 쓴다. 새 시드 레지스트리 `src/hybrid/value_head_seeds.py`가 이전 블록과의 충돌을 검사한다.
- **통계:** 쌍 단위, suite 가중 50 : 50, percentile bootstrap 20,000회. LEARN-SCALE-1과 같다.
- **bootstrap 단측 p값:** 후보 대 C5 점수 차(쌍 점수 평균, suite 가중)를 Δ, bootstrap 표본을 Δ*₁…Δ*_B(B = 20,000)라 하면 `p = (1 + #{b : Δ*_b ≤ 0}) / (1 + B)`다. Δ* = 0(동점)은 후보에 불리한 쪽으로 센다. percentile bootstrap의 꼬리 비율이라 근사 검정이다.
- **다중 비교 (Holm, 단측 α = 0.025 전체, 가족 크기 2 고정):**
  1. 두 후보의 p값을 구한다. 아레나가 없는 후보(`NO_CANDIDATE`)는 p = 1로 두고 가족 크기는 2를 유지한다.
  2. 작은 p를 0.0125와 비교한다(같으면 기각, `p ≤ 0.0125`). 기각하면 큰 p를 0.025와 비교한다(`p ≤ 0.025`). 작은 p를 기각하지 못하면 둘 다 기각하지 않는다. p가 같으면 h8x128을 먼저 둔다.
  - `STRONGER`: Holm 절차에서 기각
  - `WEAKER`: Δ*의 98.75 백분위수(단측 상한, α/2) < −0.02
  - 그 밖: `NOT_ESTABLISHED`
  - 이 규모(1,200쌍, Holm)에서는 +0.5%p 수준의 작은 기력 차이를 검출하기 어렵다는 점을 미리 받아들인다.

### 6.2 판정 상황별 처리 (리뷰 M3, 미리 고정)

| 상황 | 결과 |
|---|---|
| 어느 아레나든 `STOP_RUNTIME`(R1·R3 실패) 또는 `STOP_ILLEGAL` | 전체 판정 중단. 두 후보 모두 판정을 내지 않는다 |
| 둘 다 `NO_CANDIDATE` | `END_NO_CANDIDATE` |
| 하나만 `NO_CANDIDATE` | 그 후보 p = 1, 남은 후보는 Holm대로(사실상 0.0125에서 검정) |
| 둘 다 `STRONGER` | 다음 계약의 기본 head는 h8x128(작은 쪽). 두 후보 사이의 비교는 별도 계약 |
| 하나만 `STRONGER` | 그 후보의 head |
| 둘 다 `STRONGER`가 아님 | VALUE-TARGET-1 |

- **서술 지표:** 수가 갈린 쌍과 점수가 갈린 쌍의 비율, 대국 길이. 대국 중 value 포화율은 재지 않는다(리뷰 m1). frozen `ValueLeaf`는 값 분포를 기록하지 않고, 계측 래퍼를 엔진 경로에 넣지 않기 위해서다. 포화율은 `train` 단계의 오프라인 지표(VALUE-DIAG-1 방식, |v| > 0.90 / 0.95)로만 적는다.

## 7. 단계와 예상 시간 (LEARN-SCALE-1 실측 기준, worker 8)

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| prepare | 계약·소스·모델·자료 SHA 검사, 시드 충돌 검사. LEARN-SCALE-1 R1 기록은 참고용으로만 대조한다(인증 근거는 이 계약의 R1뿐) | 수 분 |
| suites | 새 suite 둘(각 600쌍) | 수 분 |
| train | 두 후보 학습 | 약 30분(LS1 train 네 조건 18분, 탐침 학습 시간은 `summary.json`이 오면 고쳐 적음) |
| recert | R1 세 모델(C5, h8x128, h16x128) | 약 75분(LS1 eval의 R2 두 번이 51분) |
| arena-h8 | 1,200쌍 + R3 20쌍 | 약 4.5–5시간(LS1 arena-main 4.5시간, aux 4.9시간) |
| arena-h16 | 같음 | 약 4.5–5시간 |
| judge | Holm 판정 기록 | 수 분 |

- 합계 약 11.5시간이다. 새 자가대국은 없다.

## 8. 도구와 파일

- 새 파일(승인 뒤 구현):
  - `scripts/value_head.py`: 단계 도구(prepare, suites, train, recert, arena-h8, arena-h16, judge, verify). `learn_scale.py`의 검증된 함수를 import한다.
  - `scripts/value_head_run.sh`: runner. LEARN-SCALE-1 runner처럼 STOP 판정이 나면 멈춘다.
  - `src/analysis/tb_v3_head_net.py` (§4)
  - `src/hybrid/value_head_seeds.py`
  - `tests/test_value_head.py`
- 고치는 기존 파일:
  - `AGENTS.md` §1에 한 줄을 더한다. 큰 head 후보는 `tb_v3_head_net`으로만 돌고, `value_head` 도구만 쓰며, `tb_v3_net`의 구조 잠금은 그대로라는 내용이다.
  - `scripts/value_diag.py`: 고치지 않는다. `widen_value_head`를 import한다.
- 고치지 않는 파일:
  - 동결 엔진과 runtime 전부
  - `tb_v3_net.py`, `tb_v3_fast6_net.py`, `learn_scale.py`와 LEARN-SCALE-1 계약 소스·기록 전부
  - `h6_value_leaf.py`, `canonical.py`
- 계약 초안 JSON `docs/h7r/v9/VALUE-HEAD-1/value-head-contract.draft.json`은 구현 때 도구가 만든다(승인 전부 `false`).

## 9. 결정이 필요한 항목

1. **후보 모델 출처:** **A (권고)** 계약 안에서 다시 학습한다(§3). B는 VALUE-DIAG-1 탐침 파일의 메타데이터를 H6-2a 형식으로 고쳐 쓰는 방식이다. 학습 30분을 아끼지만, 계약 밖에서 만든 모델이 된다.
2. **후보:** h8x128, h16x128 두 개. (사용자 선택)
3. **상대:** H3 + C5(현재 champion). LEARN-SCALE-1 10k 후보는 상대로 두지 않는다. C5 대비 점추정치가 낮았고(−0.90%p, 구간 [−1.98, +0.21]%p) 우월성이 확립되지 않았다. head 확대의 기여를 분리하는 비교는 이 계약 범위 밖이다(§1). (권고)
4. **다중 비교:** **A (권고)** Holm(§6). B는 h16x128을 주 판정, h8x128을 보조 판정으로 두고 보정하지 않는 방식이다(LEARN-SCALE-1 방식).
5. **runtime:** **A (권고)** fast6과 R1(C5 포함 세 모델)·R3 재인증. B는 fast5로, 아레나가 약 2배로 길어진다.
6. **과신 보정:** 이 계약에서는 하지 않는다. 바꾸는 변수를 head 크기 하나로 두기 위해서다. 포화율은 서술 지표로 적는다. (권고)
7. **쌍 수:** 아레나마다 1,200쌍. (권고)
8. **사전 규칙 이탈 기록:** VALUE-DIAG-1 결과 문서 §4와 이 초안 머리에 적는다. (권고)

### 9.1 승인 기록

- 2026-12-15 사용자(탁)가 결정 카드에서 "권고대로 승인, 병합 후 구현"을 골랐다. §9 결정 8개를 권고대로 승인한 것이다(① 재학습 A, ② h8x128·h16x128, ③ 상대 H3 + C5, ④ Holm A, ⑤ fast6 + 세 모델 재인증 A, ⑥ 과신 보정 제외, ⑦ 1,200쌍, ⑧ 이탈 기록). 같은 선택으로 PR 26 병합과 구현 착수를 승인했다.
- 근거 리뷰: Codex 설계 재검토 PASS with minor(`c822f1b`, minor는 `373ddce`에서 반영).
- 실험 실행 승인은 별도다. 구현, Codex 코드 리뷰, `write-contract`를 거친 뒤 단계별로 받는다.

## 10. 리뷰와 순서

1. 사용자 검토, 그리고 §9 결정
2. Codex 설계 리뷰
3. 구현과 Codex 코드 리뷰
4. `write-contract`
5. 단계 승인
6. 데스크톱 실행

## 11. 검토 기록

- 2026-12-15 Codex 설계 리뷰 BLOCK(`c298c63`), v2에서 반영:
  - M1: §4의 새 factory가 fast5·fast6 양쪽 S400 agent를 같은 예산 병합으로 만들고, 400 / 800과 모델 SHA를 검사한다.
  - M2: 허용 모델을 C5·h8x128·h16x128 표로 고정하고, C5도 R1을 다시 잰다.
  - M3: bootstrap p 계산식, 경계와 동점 처리, Holm 가족 크기 고정, 상황별 처리표를 넣었다(§6, §6.2).
  - m1: 대국 중 포화율을 빼고, 오프라인 지표로 한정했다.
  - m2: VALUE-DIAG-1 결과의 실수 M 해석을 대응 표본 기준으로 고쳤다.
  - m3: 결론 범위(§1)와 LS10000 표현(§9-3)을 고쳤다.
- 2026-12-15 Codex 설계 재검토 PASS with minor(`c822f1b`). 두 minor를 반영했다: R3는 suite마다 10쌍(합 20쌍, 40판), 양쪽 공통 runtime 소스 검사(`track_b_guard.check_runtime_sources()`, `tb_v3_fast5.check_sources()`). prepare의 LEARN-SCALE-1 R1 대조는 참고용이다. 구현 시험에 넣을 Holm 경계값: B = 20,000이면 `#{Δ* ≤ 0}` ≤ 249에서 0.0125 기각, ≤ 499에서 0.025 기각.
