# BIGNET-B3-1 계약 초안: 큰 망 아레나 (같은 시뮬레이션, 같은 시간)

- 상태: **초안 v2.1, 설계 승인 (2026-12-23 12:11 KST, 사용자 결정 카드: §9 여덟 항목 모두 권고대로, 병합 후 구현).** 계약 JSON과 단계 실행 승인은 아직 없다. v1 Codex 설계 리뷰(BLOCK: Major 3, Minor 3)와 v2 재검토(PASS with minors 2)를 반영했다(§10). 계약 JSON과 단계 실행 승인은 아직
  없다.
- 계획: `docs/h7r/v9/V9-BIGNET-PLAN.md` §3 B3, §4 (런타임과 인증), §5 (판정 기준)
- 앞 단계:
  - BIGNET-B0-1 `GO`: N3 128×10 policy (`docs/h7r/v9/BIGNET-B0-1-result.md`)
  - BIGNET-B1-1 `PASS`: N3 trunk 위 8×128 value, arm b (`docs/h7r/v9/BIGNET-B1-1-result.md`)
  - BIGNET-B2-1 `CPU_POLICY_OK`: 같은 시간 예산은 `OUT_OF_GRID_HIGH`, B3 추정 27.3시간 (`docs/h7r/v9/BIGNET-B2-1-result.md`)
- 설계 방향 (사용자 결정 카드, 2026-12-23 11:37 KST): 같은 시간 예산은 B3 안에서 다시 잰다. 대조군은 H3 + C5만 둔다.
- 기준 브랜치: `feat/v9`. 과제 파일: T-022 (도구, 예정)

## 0. 한 줄 요약

큰 망 쌍(N3 policy + B1 b value, 이하 "큰 망")을 TB-V3 S400으로 두고, H3 + C5와 두 아레나를 둔다.

- **아레나 S (같은 시뮬레이션):** 큰 망 S400 대 H3 + C5 S400. 망의 품질만 비교한다.
- **아레나 T (같은 시간):** 큰 망 S400 대 H3 + C5 S(k_eq). k_eq는 이 계약의 calibrate 단계에서 같은 조건으로 다시 재서
  고른다.

판정은 고정 순서다. 아레나 S를 먼저 두고 판정한다. S가 통과할 때만 calibrate, R1, 아레나 T로 넘어간다(§4.0). S와 T가 모두
통과하면, 시간이 10% 안으로 맞았을 때만 `BIGNET_STRONGER`다.

## 1. 질문과 해석

- **주 질문:** 큰 망은 같은 시뮬레이션 수(S400)에서 H3 + C5보다 강한가?
- **두 번째 질문:** 큰 망 S400은 한 수에 같은 시간을 쓰는 H3 + C5(S(k_eq))보다도 강한가?
- **비교 대상의 범위:** 큰 망과 H3 + C5는 policy trunk, value head 크기(8×128 대 1×64), value 학습 레시피(B1의 H6 라벨 →
  자가대국 10k 대 C5)가 모두 다르다. 판정은 "이 쌍이 저 쌍보다 강하다"는 뜻이다. trunk 효과만으로 읽지 않는다.
  - B1 결과에서 H3 trunk 위 8×128 head(arm a)도 C5보다 오프라인 오차가 작았다. head와 레시피 효과를 나누는 대조군(H3 + B1 a)은
    사용자 결정으로 이 계약에 넣지 않는다(§8).
- **해석 규칙 (미리 고정):**
  - `BIGNET_STRONGER` → 큰 망을 다음 자가대국 학습 계약(B4)의 출발 모델 후보로 쓴다. canonical 교체(승격)는 아니다.
  - `BIGNET_APPROX_STRONGER` → 시간이 10–20% 차이 나는 상대에게 이겼다는 뜻이다. B4 진출은 자동이 아니다. 추가 시간 보정 시험을
    두거나, 사용자가 따로 정한다.
  - `NET_BETTER_SLOW` → 큰 망을 B4에 바로 쓰지 않는다. 사유(§5)를 함께 기록한다. 사유가 `T_NOT_SIGNIFICANT`일 때만 "같은 시간에서
    이득이 확인되지 않았다"로 읽는다. 다른 사유(`T_NOT_MATCHED`, `T_R1_FAILED`, `T_STOPPED`)는 같은 시간 비교를 하지 못했다는
    뜻이고, 속도 때문에 졌다는 근거가 아니다.
  - `NOT_STRONGER` → 큰 망을 쓰지 않는다. 다음 방향은 사용자가 정한다. 아레나 T는 두지 않는다(§4.0).
  - "같은 시간"은 수당 평균 착수 시간을 맞춘 고정 시뮬레이션 예산이다. 실제 시간 제한 대국이 아니다.

## 2. 모델, 런타임, factory

### 2.1 모델 (모두 앞 계약 기록과 SHA 대조)

| 쪽 | policy | value | 대조 기록 |
|---|---|---|---|
| 큰 망 | `runs/h7r/BIGNET-B0-1/n3/e10/best.pt` (`dc3aea8b…`) | `runs/h7r/BIGNET-B1-1/b/sp/best.pt` (`d2d784cb…`) | B0 judge, B1 judge, B2 r1 |
| H3 + C5 | `runs/h3_policy_64x4/best.pt` (`efee4832…`) | C5 (`4e28a62a…`) | LEARN-SCALE-1 prepare, B2 prepare |

### 2.2 런타임과 인증

- 두 아레나 모두 양쪽 fast6, CUDA value, 8 worker다.
- 인증 키는 B2와 같은 정의다: SHA-256 of {models, runtime, runtime_hash, factor}.

| 구성 | fast6 인증 근거 |
|---|---|
| 큰 망 S400 (k = 8) | B2 R1 기록 (`docs/h7r/v9/BIGNET-B2-1/r1.json`, 키 `2df2af66…`). prepare가 기록을 다시 검사하고 오늘 checkout의 런타임 해시로 키를 다시 계산한다. |
| H3 + C5 S400 (k = 8) | LEARN-SCALE-1 R1 (B2와 같은 방식) |
| H3 + C5 S(k_eq) | 이 계약의 R1 (§4.3) |

- 각 아레나는 suite마다 처음 10쌍을 fast5로 다시 두고 fast6 대국과 같아야 한다(R3). 다르면 그 아레나는 `STOP_RUNTIME`이다.

### 2.3 factory: `analysis.tb_v3_bignet_b3` (새 파일)

- B2의 `tb_v3_bignet.py`는 고치지 않는다. B2 계약이 그 파일의 SHA를 고정하고 있어서, 고치면 끝난 B2 기록을 다시 검증할 수
  없다(AGENTS.md §2.5).
- 새 모듈은 `tb_v3_bignet`의 모델 로드, 쌍 검사, 런타임 바인딩, 인증 키 함수를 import해서 그대로 쓰고, 예산 표만 넓힌다.
  - factor: 8, 24, 28, 32, 36 (S400, S1200, S1400, S1600, S1800). 엔진 설정은 B2와 같다(`{**TB_V2_VALUE, **budget(k)}`, 전술
    시뮬레이션도 k배).
  - 인증 키 함수가 같으므로 B2 R1의 큰 망 키를 그대로 받는다.
- **단계 표 (GATE, 미리 고정):** 표에 없는 (단계, 쌍, 런타임, factor)는 factory가 거부한다.

| 단계 | 쌍 | 런타임 | factor | 쓰임 |
|---|---|---|---|---|
| prepare | 큰 망 | fast6 | 8 | 스모크 1판. 측정·인증·아레나 표본에 넣지 않는다. |
| g0 | 큰 망, H3 + C5 | fast6 | 8 | §2.4 |
| calibrate | 큰 망 | fast6 | 8 | 시간 측정 |
| calibrate | H3 + C5 | fast6 | 24, 28, 32, 36 | 시간 측정 (미인증 표시) |
| r1 | H3 + C5 | fast5, fast6 | k_eq | §4.3 |
| arena-s | 큰 망, H3 + C5 | fast6 (R3는 fast5) | 8 | §4.2 |
| arena-t | 큰 망 | fast6 (R3는 fast5) | 8 | §4.4 |
| arena-t | H3 + C5 | fast6 (R3는 fast5) | k_eq | §4.4 |

- 아레나 단계의 fast6 agent는 그 (모델, 런타임, factor) 인증 키가 통과 기록에 있을 때만 만들어진다.

### 2.4 G0 (새 factory 동일성)

k = 8에서 새 factory가 B2 factory와 같은 수를 두는지 기록된 원본 대국으로 확인한다.

- 큰 망 fast6 k8: B2 R1 fast6 원본 대국 10–29 (20판). 원본은 `runs/h7r/BIGNET-B2-1/r1/r1.jsonl.gz`, SHA-256 `55f86171…`이고,
  B2 r1 기록의 `raw.sha256`과 대조한다.
- H3 + C5 fast6 k8: LEARN-SCALE-1 R1 fast6 원본 대국 10–29 (20판, B2 G0-b와 같음). 원본 SHA를 LEARN-SCALE-1 기록과 대조한다.
- 두 원본 모두 대국 번호 10–29가 하나씩 정확히 있어야 한다. 누락이나 중복이 있으면 거부한다.
- 비교는 시간과 신원 필드를 뺀 대국 기록 전체의 동일성이다(B2 G0와 같음). 하나라도 다르면 `STOP_RUNTIME`.

### 2.5 AGENTS.md

§1에 한 줄을 더한다: 큰 망 쌍은 B3에서 `analysis.tb_v3_bignet_b3`(S400–S1800)로도 돌 수 있고, `bignet_b3` 도구만 쓴다.
canonical, 웹, 벤치마크는 그대로다. (사용자 OK 필요, §9)

## 3. suite와 시드

- 새 suite 둘: `O1-b3-a`(seed 202612231), `O1-b3-b`(seed 202612232), 각 600 오프닝.
  - 커밋된 이전 suite 전부(`O1-vhc-a/b`, `O1-vh-a/b`, `O1-ls-a/b` 포함)와 계약 표본, 그리고 서로와 대칭(회전·반전)과 수순전치
    동치 클래스가 겹치지 않아야 한다. suite 단계와 verify가 검사한다(VALUE-HEAD-CONFIRM-1과 같은 방식).
  - 두 아레나는 같은 suite를 쓴다. 쌍마다 오프닝 하나에 색을 바꾼 두 판이다.
- 아레나 시드: S-a 9221, S-b 9222, T-a 9223, T-b 9224.
- calibrate 측정 시드 9231 (측정 게임 0–39, 워밍업 40–47, 채움 50–249; B2 measure와 같은 배치).
- R1 대국: 측정 시드 8800, cycle 1, 게임 10–69 (V9-FAST6-1 G2 대국 집합, B2 R1과 같음).
- bootstrap seed 20262311 (20,000회, 쌍 단위, suite 50:50 층화 percentile). 아레나 S와 T는 같은 seed로 각각 따로 재표집한다.
- 새 시드 레지스트리 `src/hybrid/bignet_b3_seeds.py`가 이전 레지스트리 전부와 커밋된 JSON의 시드와 충돌하지 않음을 검사한다.

## 4. 단계

### 4.0 실행 순서 (미리 고정, 리뷰 제안 반영)

```
prepare → g0 → suites → arena-s → judge-s ─┬─ S 미통과 또는 STOP → judge (끝)
                                            └─ S 통과 → calibrate → r1 → arena-t → judge
```

- `judge-s`는 아레나 S의 판정(§5)만 계산해 기록한다. 이 기록이 S 통과가 아니면 러너는 calibrate부터 두지 않고 judge로 간다.
- 고정 순서 검정에서 T는 S가 통과할 때만 검정되므로, S 미통과 때 T를 두지 않아도 확증 판정은 같다. 잃는 것은 T의 서술용 수치뿐이다.
- 이 순서는 결과를 보기 전에 계약에 고정한다. S 결과를 본 뒤 순서나 규칙을 바꾸지 않는다.

### 4.1 prepare, g0, suites

- prepare: 계약, 소스, 시드, 입력 모델 SHA(앞 계약 기록 대조), B2 R1 기록과 인증 키 재계산, 두 R1 원본 파일 SHA(§2.4), fast6
  인증 근거, 빈 runs 폴더, 스모크 1판(§2.3 표의 prepare 행).
- g0: §2.4. suites: §3.

### 4.2 arena-s

- 큰 망 S400 대 H3 + C5 S400, 1,200쌍(suite당 600), R3 포함.

### 4.3 calibrate와 R1 (S 통과 뒤에만)

- **측정:** B2 measure와 같은 방법이다(fast6, 8 worker, 구성마다 새 spawn pool, worker마다 워밍업 1판, barrier, 측정 40판,
  채움 대국은 다음 수에서 끊음). 측정 구성은 다섯이다.
  - 큰 망 S400 (T_B를 같은 실행에서 다시 잰다)
  - H3 + C5 S1200 / S1400 / S1600 / S1800 (k = 24, 28, 32, 36, 시간 측정용 미인증 fast6)
- **선택 규칙 (미리 고정):** d(k) = |T_H(k) / T_B − 1|.
  - k_eq = d가 가장 작은 k. 같으면 큰 k(큰 망에 불리한 쪽).
  - d(k_eq) ≤ 0.10 → `MATCHED`
  - 0.10 < d(k_eq) ≤ 0.20 → `APPROX`. 아레나 T는 그 k로 둔다. 최고 판정은 `BIGNET_APPROX_STRONGER`다(§5).
  - d(k_eq) > 0.20 → `NOT_MATCHED`. R1과 아레나 T를 두지 않는다. 최고 판정은 `NET_BETTER_SLOW`(사유 `T_NOT_MATCHED`)다.
  - T_H가 k에 단조가 아니면 `NON_MONOTONIC` 경고를 붙이되 규칙은 그대로 적용한다.
  - **계산 방식:** d와 경계 비교는 부동소수점이 아니라 정확한 분수(`Fraction`)로 한다(B2 judge와 같음). 정확히 10%는
    `MATCHED`, 정확히 20%는 `APPROX`다. 측정값(T_B, T_H)이 NaN, 무한대, 0 이하이면 calibrate는 `STOP_RUNTIME`이다.
  - **calibrate 실패:** calibrate가 `STOP_RUNTIME` 또는 `STOP_ILLEGAL`이면 실행을 멈춘다. 아레나 S 판정은 기록에 남아 있다.
    정상적인 `NOT_MATCHED`와 구분한다. 다시 두지 않고 끝내면 판정은 `NET_BETTER_SLOW`, 사유 `T_STOPPED`다.
- **R1 (`MATCHED` 또는 `APPROX`일 때):** H3 + C5 S(k_eq)를 G2 60판으로 fast5와 fast6에서 둔다. 비교는 시간과 신원 필드를 뺀
  대국 기록 전체의 동일성이다. 결과는 B2 R1과 같은 방식으로 나눈다(`bignet_b2.py`의 신원 오류와 동치 실패 구분).

| R1 결과 | 뜻 | 처리 |
|---|---|---|
| `R1_PASS` | 60판 모두 같음 | 아레나 T 진행 |
| `R1_FAIL` | 두 패스가 정상으로 끝났고(신원, 모델, 예산, 대국 목록, 합법 수 모두 맞음) 대국 기록만 다름 | 아레나 T `NOT_AVAILABLE`, 판정은 `NET_BETTER_SLOW`(사유 `T_R1_FAILED`) |
| `STOP_RUNTIME` | 모델·예산·런타임 신원 불일치, 대국 누락·중복, CUDA 등 실행 오류 | 실행 중단, 원인 확인 (아레나 S 판정은 기록에 남아 있음) |
| `STOP_ILLEGAL` | 반칙 수 | 실행 중단 |

### 4.4 arena-t (R1_PASS 뒤에만)

- 큰 망 S400 대 H3 + C5 S(k_eq), 1,200쌍(같은 suite 둘), R3 포함.

### 4.5 양쪽 예산과 모델의 기록과 검사 (리뷰 M2)

- 아레나 T는 양쪽 예산이 다르다(예: 큰 망 400 / 전술 800 대 H3 1,600 / 3,200). 그래서 기존 `value_head`의 아레나 chunk와 factory
  호출을 그대로 쓰지 않는다. 기존 코드는 head 전용 factory를 쓰고, worker 신원을 마지막에 만든 agent 하나로 기록하며,
  `learn_scale`은 기대 예산을 [400, 800]으로 고정한다.
- B3 도구는 자기 `make_side`와 아레나 chunk를 갖는다. 대국 실행은 `h7c_arena.play_game`을 그대로 쓴다.
- 대국마다 양쪽 agent에서 실제 값을 읽어 따로 기록한다: 로드한 모델 SHA 4개, 일반·전술 시뮬레이션 수, runtime, runtime hash,
  factor, 그리고 그 실제 값으로 다시 계산한 인증 키.
- 아레나 본 대국, R3 재생, 재개, verify가 모두 이 값을 계약에서 만든 기대값과 쪽별로 대조한다.
- 회귀 시험: H3가 S1600으로 기록됐지만 실제로 S400으로 만들어진 경우, 양쪽 예산이 뒤바뀐 경우, 한쪽 모델 SHA가 바뀐 경우를 모두
  거부해야 한다.

### 4.6 judge

§5 규칙. judge-s 기록과 (있으면) calibrate, r1, arena-t 기록을 모두 다시 검증한다.

### 4.7 예상 시간 (B2 실측 기준)

| 단계 | 예상 |
|---|---|
| prepare, g0, suites | 약 20분 |
| arena-s (+ R3) | 약 7–11시간 |
| calibrate 측정 (5구성) | 약 2.5–3시간 |
| R1 (H3 + C5 S(k_eq), fast5 + fast6) | 약 1.5시간 |
| arena-t (+ R3) | 약 11–17시간 |
| 합계 | S 미통과면 약 7–12시간, 끝까지 가면 약 22–33시간 |

- 아레나 범위의 위쪽은 B2의 판당 시간 식이고, 아래쪽은 그 식의 약 2/3(VALUE-HEAD-1 실측 비율)이다. S1400 이상은 아직 실측이
  없어서 아레나 T 시간은 확정값이 아니다.
- 러너는 단계마다 기록을 커밋하고, 중단되면 이어서 둔다(앞 계약들과 같음).

## 5. 판정

- **통계:** P = 큰 망 점수 − 0.5 (쌍 점수 평균, suite 50:50). 쌍 단위 층화 percentile bootstrap 20,000회(seed 20262311).
  검정은 모두 명목 단측 α 0.025다. p = (1 + #{P* ≤ 0}) / (1 + B)는 서술용으로 적는다.
- **먼저 확인:** 반칙 0, G0 PASS, R3 PASS. 어긋나면 그 아레나는 `STOP_ILLEGAL` / `STOP_RUNTIME`이다.
- **아레나 S:** 하한(2.5 백분위수) > 0 이면 S 통과.
- **아레나 T (S 통과이고 아레나 T를 두었을 때만 검정):** 하한 > 0 이면 T 통과.
- **전체 판정 (위에서부터 처음 맞는 행):**

| 상황 | 판정 | 아레나 T 표시 |
|---|---|---|
| G0 STOP, 아레나 S STOP | 그 STOP (판정 없음) | `NOT_TESTED` |
| S 미통과 | `NOT_STRONGER` | `NOT_TESTED` (아레나 T를 두지 않음) |
| S 통과, calibrate, R1 또는 아레나 T가 STOP | `NET_BETTER_SLOW`, 사유 `T_STOPPED` (STOP 원인 함께 기록) | `NOT_AVAILABLE` |
| S 통과, calibrate `NOT_MATCHED` | `NET_BETTER_SLOW`, 사유 `T_NOT_MATCHED` | `NOT_AVAILABLE` |
| S 통과, R1 `R1_FAIL` | `NET_BETTER_SLOW`, 사유 `T_R1_FAILED` | `NOT_AVAILABLE` |
| S 통과, T 미통과 | `NET_BETTER_SLOW`, 사유 `T_NOT_SIGNIFICANT` | T 수치 |
| S 통과, T 통과, `APPROX` | `BIGNET_APPROX_STRONGER` | T 수치, d(k_eq) |
| S 통과, T 통과, `MATCHED` | `BIGNET_STRONGER` | T 수치, d(k_eq) |

- 계산 오류(CUDA 오류 등)로 calibrate, R1이나 아레나 T가 `STOP_RUNTIME`이면 러너가 멈춘다. 사용자가 원인을 확인한 뒤 같은 계약으로 그 단계를
  다시 두거나(기록을 지우고 재실행하는 것은 사용자의 결정), 위 표의 `T_STOPPED` 행으로 끝낸다.
- S 미통과 가운데 상한(97.5 백분위수) < −0.02이면 서술용으로 `WEAKER` 표시를 붙인다. 아레나 T도 같다.
- **오류율:** 확증 주장은 "S에서 강하다"와 "S와 T 모두에서 강하다" 둘뿐이다. T는 S를 기각해야 검정하는 고정 순서라서, 두 주장의
  가족단위 1종 오류는 0.025로 제어된다. 두 아레나가 같은 suite를 써도 이 결론은 같다. `WEAKER`는 이 보장 밖이다.
- **검출력 (계획용, 아레나 하나 기준):** VALUE-HEAD-1의 쌍 SD 약 0.26으로 구하면 P의 표준오차는 약 0.75%p, 하한 > 0이 되는 점추정
  임계는 약 +1.47%p다. 실제 효과 +3%p에서 검출력은 약 98%, +2%p에서 약 76%다. 두 아레나 모두 통과할 확률은 두 결과의 상관에 따라
  다르다. 큰 망 상대의 분산은 아직 재지 않았다.

## 6. 도구 (T-022 예정)

- `src/analysis/tb_v3_bignet_b3.py`: factory (§2.3), 시험 `tests/test_tb_v3_bignet_b3.py`.
- `scripts/bignet_b3.py`: prepare, g0, suites, arena-s, judge-s, calibrate, r1, arena-t, judge, verify, write-contract.
- `src/hybrid/bignet_b3_seeds.py`, `scripts/bignet_b3_run.sh`, `tests/test_bignet_b3.py`.
- **재사용 (import만, 고치지 않음):** `tb_v3_bignet`(모델 로드, 검사, 인증 키), `bignet_b2`의 측정 함수 가운데 계약에 묶이지 않은
  부분과 R1 결과 구분 방식, `learn_scale`의 worker pool과 대국 비교, `h7c_arena.play_game`, `value_head_confirm`의 suite 생성과
  제외 검사.
- **새로 쓰는 것:** 아레나 chunk와 `make_side`(§4.5), 계약에 묶인 함수(라벨, 시드, 승인 검사가 들어간 함수). 알고리즘이 같은 곳은
  회귀 시험으로 원래 함수와 결과가 같음을 확인한다.
- verify는 앞 계약들과 같이 기록의 신원, worker 신원, 인증 키를 계약에서 다시 만들어 대조하고, 앞 단계 판정을 확인한다.

## 7. 시간과 위험

- 가장 큰 위험은 아레나 T의 길이다. 상대 예산이 S1400–S1800이면 판당 시간이 큰 망과 비슷해서, 아레나 T 하나가 B2 측정 전체보다
  몇 배 길다. §4.0 순서로 S 미통과 때는 이 시간을 쓰지 않는다.
- calibrate의 T_B가 B2와 크게 다르면(예: 2.82–3.80초 구간 밖) 기록에 서술로 남긴다. 판정 규칙은 같은 실행 안의 비교만 쓴다.
- H3 + C5의 S1400 이상은 아직 어떤 계약에서도 대국을 두지 않았다. R1이 그 첫 확인이다.

## 8. 이 계약이 하지 않는 것

- H3 + B1 a 대조군은 두지 않는다(사용자 결정). 그래서 trunk 효과와 head·레시피 효과를 나누지 못한다. 필요하면 B3 결과를 본 뒤
  별도 계약으로 둔다.
- 학습하지 않는다. 승격이 아니다. 웹, 벤치마크, `analysis.canonical`은 그대로다.
- GPU policy나 fast6g / fast7g 큰 망 런타임을 쓰지 않는다. 그런 런타임은 큰 망으로 다시 인증해야 한다(계획서 §4).

## 9. 결정이 필요한 항목

1. **새 factory `tb_v3_bignet_b3`** (B2 factory는 고정 유지, factor 8 / 24 / 28 / 32 / 36, 단계 표 §2.3) — 권고: 승인.
2. **calibrate 격자와 선택 규칙** (k 24–36, T_B 재측정, 0.10 `MATCHED` / 0.20 `APPROX` / 그 밖 `NOT_MATCHED`, 같으면 큰 k) —
   권고: 승인.
3. **H3 + C5 S(k_eq)의 R1과 결과 구분** (G2 60판, `R1_FAIL`은 아레나 T `NOT_AVAILABLE`, 신원·실행 오류는 STOP) — 권고: 승인.
4. **아레나 규모** (각 1,200쌍, 같은 새 suite 둘, R3 suite당 10쌍) — 권고: 승인.
5. **판정** (고정 순서 S → T, 명목 단측 α 0.025, `APPROX` 승리는 `BIGNET_APPROX_STRONGER`, `NET_BETTER_SLOW` 사유 표시, §5 표) —
   권고: 승인.
6. **실행 순서** (§4.0: 아레나 S를 먼저 두고, S 통과일 때만 calibrate, R1, 아레나 T) — 권고: 승인. S 미통과 때 약 15–21시간을
   아끼고, 확증 판정은 같다.
7. **시드 블록** (suite 202612231 / 202612232, 아레나 9221–9224, calibrate 9231, bootstrap 20262311, 구현 시 충돌 검사) — 권고: 승인.
8. **AGENTS.md §1 한 줄** — 권고: 승인.

### 9.1 승인 기록

- 2026-12-23 12:11 KST, 사용자(결정 카드 "권고대로 승인, 병합 후 구현"): §9의 8건을 모두 권고대로 승인했다. 새 factory
  `tb_v3_bignet_b3`, calibrate 격자와 선택 규칙, R1과 결과 구분, 각 1,200쌍, 고정 순서 판정과 `APPROX` 분리, S 우선 실행 순서, 제안
  시드, AGENTS.md §1 한 줄이다. 계약 실행 승인(단계별)은 도구 구현, 코드 리뷰, write-contract 뒤에 따로 받는다.

## 10. 검토 기록

- 2026-12-23 Codex 설계 리뷰 (`a120dad..740b048`, 사용자가 전달): BLOCK (Major 3, Minor 3). 통계(고정 순서, 검출력)와 예상 시간은
  PASS. 반영:
  - M1: `APPROX`에서 S·T 모두 이기면 `BIGNET_APPROX_STRONGER`로 분리하고 B4 진출은 자동이 아니게 함(§1, §4.3, §5). B2 값이면
    S1200 상대에 d = 18.3%인데 큰 망이 22.4% 더 오래 쓴다는 지적.
  - M2: 아레나 T의 서로 다른 예산을 쪽별로 기록·검사하는 B3 전용 `make_side`와 아레나 chunk, 회귀 시험(§4.5, §6).
  - M3: R1 결과를 `R1_PASS` / `R1_FAIL` / `STOP_RUNTIME` / `STOP_ILLEGAL`로 나누고 비교 기준을 대국 기록 전체 동일성으로 명시
    (§4.3).
  - m1: prepare 스모크를 단계 표에 넣고 표본에서 제외(§2.3).
  - m2: B2 R1 원본 SHA(`55f86171…`)와 LEARN-SCALE-1 원본 SHA 대조, 대국 누락·중복 거부(§2.4).
  - m3: 판정표를 우선순위 순서로 바꾸고 `NET_BETTER_SLOW` 사유 네 가지를 기록(§5).
  - 제안: 아레나 S를 먼저 두고 S 통과일 때만 calibrate, R1, 아레나 T를 두는 순서를 계약에 고정(§4.0, §9 결정 6).
- 2026-12-23 Codex 재검토 (`740b048..d971c05`, 사용자가 전달): PASS with minors. 이전 6건 모두 해소, 실행 순서 변경 PASS, §9 여덟
  항목 모두 권고안에 동의. 반영 (v2.1):
  - m1: d와 경계 비교를 정확한 분수로 하고, 경계값과 비정상 측정값 규칙을 명시(§4.3). 구현 회귀 시험: 정확히 10% → `MATCHED`,
    정확히 20% → `APPROX`, 같은 d → 큰 k, NaN·무한대·0 이하 → `STOP_RUNTIME`.
  - m2: calibrate 자체의 STOP 처리를 명시(§4.3, §5 표).
