# V9-LITEV-1: fast6g, value를 CUDA Graph로 재생하는 TB-V3 정확 실행판 (초안)

- 상태: **초안 v3 승인 (2026-12-15, 사용자 결정 카드 "승인 (문턱 1.15/1.05, 8 worker)").** §8의 세 결정(lite-V 진행, 속도 문턱 1.15 / 1.05, G2 8 worker)이 권고대로 정해졌다. 구현은 §7 순서대로 `env`부터 하고, 공식 게이트는 Codex 코드 리뷰 PASS와 데스크톱 유휴(AGENTS.md 2.2) 뒤에 사용자가 돌린다.
  - v2: Codex 문서 검토(`f79eae4`, BLOCK, major 4 / minor 2)를 반영했다(§9).
  - v3: Codex 재검토(`370fe74`, PASS with minor 2)를 반영했다(§9).
- 근거:
  - T-012 프로브: 신경망이 fast6 S400 시간의 40%(value 19%)를 차지한다.
  - 벤치 6 `equiv`: value CUDA Graph와 지금의 eager가 256/256 비트 동일하다.
  - 위 내용과 상세 수치: `/mnt/project-files/fast8/prebench/`, `V9-FAST8-PLAN.md` §12.
- 상위 계획: 사용자 제안 "fast8 lite 단계별 개발 계획"(2026-12-15) 1–3단계. 4단계(lite-P)는 이 초안의 범위가 아니다.

## 0. 목적과 원칙

- fast6(TB-V3 / fast6 / CUDA 인증)에서 **value 호출 하나만** 바꾼다.
  - 지금: `ValueLeaf._fn`(D4 8대칭 전개, value forward, 평균)을 CUDA에서 eager로 부른다.
  - fast6g: 같은 `_fn`을 처음에 한 번 CUDA Graph로 캡처하고, 그 뒤로는 입력을 정적 버퍼에 복사해 재생한다.
- policy(CPU), 탐색, 솔버, 캐시, 기록은 그대로다. 그래서 **A급(같은 착수) 실행판**으로 인증한다. 아레나는 하지 않는다.
- 같은 착수가 하나라도 깨지면 인증하지 않는다. 그때는 lite-V를 B급으로 다시 설계할지 따로 정한다.
- 용도는 fast6과 같다. self-play와 학습 실험 전용이고, 새 학습 계약이 `fast6g`를 이름으로 지정한다. web, 벤치마크, `analysis.canonical`은 fast5를 유지한다.

**기대 효과 (추정, 판정은 §5의 G2 실측):**
- 프로세스 1개 기준: value 호출이 1.62 ms에서 0.31 ms로 줄어든다(벤치 6). value 비중 19%에 대입하면 약 1.18배다.
- 8 worker 운영에서는 지금 value가 GPU 경합으로 더 느리므로(벤치 6 포화 시험, 8프로세스에서 호출당 약 6 ms) 이득이 더 클 수 있다. 확장한 벤치 6(`cdc1e3e`, `lite_v` 구성)이 G2 전에 이 값을 먼저 보여 준다.

## 1. 왜 같은가

- 캡처하는 함수는 운영의 `ValueLeaf._fn` 객체 자체다. D4 전개와 평균까지 그래프 안에 들어간다.
- CUDA Graph는 캡처할 때 고른 커널을 그대로 다시 실행한다. torch 플래그는 운영 기본값 그대로 둔다(TF32 등을 건드리지 않는다).
- 캐시(`ValueLeaf._cache`), 호출 수와 적중 수, 반환 형식(`float`)은 바뀌지 않는다. `__call__` 경로는 동결 `h6_value_leaf.py`의 것을 그대로 쓰고 `_fn`만 바꾼다.
- 증거는 증명이 아니라 G0 / G1 / G2로 확인한다. 벤치 6의 무작위 국면 256개 일치는 사전 근거일 뿐이다.
- **환경 고정:** 비트 동일성은 하드웨어, 소프트웨어 버전, 연산 설정에 묶인다(벤치 6의 TF32 대조가 그 예다). 아래 값을 **읽기만 하고** 바꾸지 않는다. 운영 설정은 그대로 둔다.

| 구분 | 기록하고 대조하는 값 |
|---|---|
| GPU | 이름, compute capability |
| 소프트웨어 | 드라이버, torch, CUDA, cuDNN 버전 |
| TF32 | `torch.backends.cudnn.allow_tf32`, `torch.backends.cuda.matmul.allow_tf32` |
| FP32 matmul | `torch.get_float32_matmul_precision()` |
| cuDNN | `benchmark`, `deterministic` |
| 결정론 | `torch.are_deterministic_algorithms_enabled()` |
| 환경변수 | `CUBLAS_WORKSPACE_CONFIG`, `NVIDIA_TF32_OVERRIDE` |

- 이 환경이 맞아야 하는 시점은 셋이다.
  1. G0 / G1 / G2의 각 worker가 graph를 캡처하기 직전. 값은 이 초안이 승인될 때 사전 고정한다(§3).
  2. 커밋된 인증 기록을 검증할 때. 세 기록의 환경이 서로 같고 사전 고정값과 같아야 한다.
  3. 뒤의 학습 계약이 fast6g를 실제로 쓸 때. 운영 factory가 graph 캡처 직전에 인증 기록의 환경과 대조한다.
- CPU CI(`check_track_b_frozen.py`)는 기록끼리의 일관성과 소스 SHA만 본다. 실제 CUDA 환경 대조는 실행 factory가 한다.

## 2. 파일

### 2.1 새 파일

| 파일 | 내용 |
|---|---|
| `src/rt30/value_graph.py` | `GraphValueLeaf`: 동결 `ValueLeaf`를 상속한다. CUDA에서만 만들 수 있고, 생성 시 `_fn`을 [1,6,15,15] 정적 버퍼로 캡처한 뒤 `_fn`을 재생 함수로 바꾼다. 캡처 전 예열은 별도 스트림에서 3회. 그래프와 정적 버퍼는 인스턴스마다 하나다 |
| `src/analysis/tb_v3_fast6g.py` | runtime identity(`runtime = 'TB-V3 Resolve/fast6g'`, runtime hash = fast6 runtime hash + `value_graph.py` SHA-256 + 이 파일). fast6 설치와 검사를 거친 뒤 value leaf만 `GraphValueLeaf`로 바꾼다. **예산별 생성 경로 두 개**와 **용도별 진입점 두 개**를 둔다(아래) |
| `src/analysis/tb_v3_fast6g_evidence.py` | `check_fast6g_evidence()`: 커밋된 G0 / G1 / G2 기록의 **정확성 판정**이 모두 PASS이고, 지금 체크아웃의 같은 runtime hash에서 공식 실행으로 만들어졌으며, 세 기록의 환경이 같은지 확인한다. 속도 판정(§6)은 보지 않는다. 채택 여부는 `check_fast6g_adoption()`이 따로 본다 |
| `docs/h7r/v9/V9-LITEV-1/adoption.json` | 채택 기록(§6). G2 속도 판정과, `SPEED_MARGINAL`일 때는 사용자의 채택 결정을 남긴다. runtime hash 밖이다 |
| `scripts/fast6g_gate.py` | G0 그림자 실행, G1 재생, G2 짝 측정(§5). fast6 게이트 도구는 기록이 그 SHA를 잠그므로 고치지 않고, 필요한 함수만 import한다 |
| `tests/test_fast6g.py` | CPU 단위 시험: 두 생성 경로의 예산(50/100, 400/800), 두 진입점의 fail-closed(CPU 장치, 다른 모델, 다른 환경, 인증·채택 기록 없음), 캐시와 계수기 의미, identity |

**예산별 생성 경로 (Codex M1):**
- 아레나 예산 경로(G1 전용): `make_tb_v3_fast6g_arena_agent(policy, leaf, seed, …)`. fast6 G1이 쓰는 `tb_v3_fast6.make_tb_v3_fast6_agent`와 같은 구성(일반 50, 전술 100, E4-v2 공격 설정, 시드 파생)이고 value leaf만 `GraphValueLeaf`다.
- S400 경로(G0, G2, 학습): fast6 G2의 `make_fast6_budget_agent`와 같은 구성(일반 400, 전술 800)이고 value leaf만 다르다.
- 두 경로 모두 agent를 만든 직후 실제 예산을 검사하고, 다르면 멈춘다.

**용도별 진입점 (Codex m2):**
- 게이트 진입점: fast6 인증(`check_fast6_evidence`), 정식 모델 SHA 4개, 소스, 빌드, 사전 고정 환경(§1)을 확인한다. fast6g 인증 기록은 요구하지 않는다(처음 게이트를 돌 때는 아직 없다).
- 운영 진입점: 게이트 진입점의 검사에 더해 `check_fast6g_evidence()`와 `check_fast6g_adoption()`을 요구한다. 학습 계약은 이 진입점만 쓴다.

### 2.2 고치는 기존 파일 (Claude만, 이 초안의 승인으로)

- `scripts/check_track_b_frozen.py`: `tb-v3 fast6g runtime` 항목을 더한다. 기록이 커밋된 뒤에는 `check_fast6g_evidence()`도 부른다.
- `AGENTS.md` §1: fast6g 파일 잠금 문단(사용자 OK 필요, AGENTS.md 2.12).
- 고치지 않는 파일: 동결 엔진, fast4 / fast5 / fast6 소스와 게이트 도구, `h6_value_leaf.py`, `h4_policy.py`, `canonical.py`.

### 2.3 프로세스 격리

- fast6g는 모듈 바인딩을 바꾸지 않는다. fast6 설치 위에서 value leaf 객체만 다르다.
- 그래도 공식 게이트는 runtime마다 새 프로세스 풀에서 돈다(fast6 G2와 같은 규칙).

## 3. 범위 (인증)

- TB-V3 / fast6g / CUDA, S400(일반 400, 전술 800)과 G1의 E4-v2 아레나 예산.
- 모델은 정식 4개(`tb_v3.MODELS`)다. 다른 value 체크포인트로 쓰려면 fast6과 같이 계약 안에서 재인증한다.
- 인증 환경: 이 데스크톱의 RTX 5070과 §1 표의 값. 승인 뒤 `scripts/fast6g_gate.py env`를 **가장 먼저 구현**하고, 데스크톱에서 한 번 읽어 공식 게이트 전에 이 문서에 사전 고정값으로 적는다(§7). 벤치 6의 기록(torch 2.14.0+cu130, CUDA 13.0, cuDNN 92400, TF32: cuDNN 켜짐 / matmul 꺼짐, 결정론 꺼짐, 두 환경변수 없음)이 예상값이다.
- **사전 고정값 (2026-12-15, `env` at `2d8a5b6`, 공식 게이트 전):** 예상값과 모두 같다. 코드의 고정값은 `rt30.value_graph.PINNED_ENVIRONMENT`이고, 이 파일은 fast6g runtime hash에 들어간다.

| 항목 | 값 |
|---|---|
| device | `cuda` |
| GPU, compute capability | NVIDIA GeForce RTX 5070, [12, 0] |
| 드라이버 | 621.24 |
| torch / CUDA / cuDNN | 2.14.0+cu130 / 13.0 / 92400 |
| `cudnn.allow_tf32` / `matmul.allow_tf32` | true / false |
| `float32_matmul_precision` | highest |
| `cudnn.benchmark` / `cudnn.deterministic` / 결정론 알고리즘 | false / false / false |
| `CUBLAS_WORKSPACE_CONFIG` / `NVIDIA_TF32_OVERRIDE` | 없음 / 없음 |

## 4. 바뀌어도 되는 기록 필드 (사전 고정)

- **비교 기준은 언제나 fast6이다(짝 비교).** fast6g 기록과 같은 입력·시드의 fast6 기록을 비교한다.
- identity 필드(`runtime`, `runtime_hash` 등)와 시간 필드(`seconds`, `game_seconds`)만 다를 수 있다.
- 나머지 기록 전체가 같아야 한다. 수, `visits`, `target`, 결정 필드, 그리고 `tree.nn_calls`와 `tree.prior_fallbacks`도 포함한다.
- 두 카운터의 출처: G1 재생 기록에는 `tree` 진단이 들어 있다. self-play 기록(`h7c_selfplay._compact`)에는 두 카운터가 없으므로, G0 / G2에서는 게이트 도구가 agent를 감싸 **착수마다 원본 diagnostics에서 두 값을 따로 모은다**(self-play 도구는 고치지 않는다). 수집한 값이 fast6과 fast6g 중 한쪽이라도 비어 있으면, 양쪽이 똑같이 비어 있어도 불일치로 센다. fast6 G1이 원본 아레나 기록과 비교할 때 두 카운터의 감소를 허용한 것(지연 확장 때문)과 달리, fast6g는 fast6과 호출 수까지 같아야 한다.

## 5. 게이트 (G0 → G1 → G2, 앞이 통과해야 다음을 돈다)

### G0 그림자 실행 (데스크톱, 실제 탐색 국면)

- fast6 S400 self-play를 돌리면서, 캐시에 없는 value 호출마다 eager와 graph를 둘 다 계산해 비트 단위로 비교한다. agent에는 eager 값을 돌려준다(그래서 탐색은 fast6과 같다).
- graph 쪽은 **운영용 `GraphValueLeaf`의 재생 함수 그 자체**를 부른다. 그림자 전용 재구현을 쓰지 않는다. graph가 실패하면 eager로 대신하지 않고 G0를 멈춘다.
- 대국: 측정 시드 8800, cycle 1, index 70–89의 20판(G2와 겹치지 않는다. `check_seeds(..., measurement=True)` 통과). **20판이 모두 끝나야** 판정한다.
- 출력 검증: 두 값 모두 shape `[1]`, float32, 유한, [−1, 1] 안이어야 한다.
- **누락 방지 검산 (Codex m1):** 예열과 캡처 호출을 뺀 수로, `비교 횟수 = 실제 graph 재생 횟수 = value.calls − value.cache_hits`가 worker마다, 그리고 합계로 성립해야 한다. 동결 `ValueLeaf`의 `calls`와 `cache_hits`를 쓴다.
- 판정: 검산 성립, 비교 10,000회 이상, 불일치 0이면 `G0_PASS`. 비교 수, 불일치 수, 최대 차이를 보고한다.
- 예상 시간: 약 30분.

### G1 재생 (데스크톱, CUDA)

- 입력: fast6 G1과 같은 E4-v2 아레나 200대국, 3,201수(`docs/h7/h7_e4v2_arena.json`, SHA-256 확인).
- **두 패스의 짝 재생 (Codex M2):** 같은 입력과 같은 시드로
  1. fast6 패스: `tb_v3_fast6.make_tb_v3_fast6_agent`(아레나 예산 50/100) → 기준 기록
  2. fast6g 패스: 아레나 예산 경로(§2.1) → 비교 기록
  - 패스마다 새 프로세스 풀이다(§2.3).
- 비교: 수, 결정 필드, E4-v2 단계, `tree.nn_calls`, `tree.prior_fallbacks`, 그 밖의 시간 외 기록 전부가 두 패스에서 같아야 한다(§4).
- 원본 아레나 기록과의 비교는 보고만 한다. fast6 G1의 규칙(수·결정 일치, 두 카운터는 기준 이하)으로 fast6g 패스를 따로 확인하고 결과를 기록에 남긴다.
- fast6g 패스의 실제 graph 재생 횟수를 기록한다(0이면 실패).
- 판정: 짝 비교에서 수·결정·기록 불일치가 모두 0이면 `G1_PASS`.
- 예상 시간: 두 패스로 약 2시간.

### G2 짝 측정 (데스크톱, S400 self-play, 8 worker)

- 대국: fast6 G2와 같은 측정 시드 8800, cycle 1, index 10–69의 60판.
- worker 수: **8**(LEARN-SCALE-1 운영과 같음. fast6 G2의 6과 다르다). 패스마다 새 프로세스 풀, 같은 대국 순서, 준비 뒤 계시.
  1. fast6 (기준)
  2. fast6g (판정 대상)
- 동일성: 60판 기록이 fast6과 같아야 한다(§4, 두 카운터 포함). 하나라도 다르면 `G2_FAIL`이고 속도는 판정하지 않는다.
- fast6g 패스의 실제 graph 재생 횟수를 worker마다 기록한다(0이면 실패).
- 착수별 `nn_calls`, `prior_fallbacks`는 §4대로 게이트 도구가 따로 모아 두 패스를 비교한다.
- 속도 지표 (사전 고정): **패스 전체 경과 시간의 비** `fast6 / fast6g`(전체 가속비). tree 수 시간의 비, route별 시간, 판당 시간 분포, 대국 / 시간도 보고한다.
- 속도 판정 (사전 고정, 사용자 제안값):

| 전체 가속비 | 판정 | 권고 |
|---|---|---|
| ≥ 1.15 | `SPEED_PASS` | fast6g 채택 |
| ≥ 1.05, < 1.15 | `SPEED_MARGINAL` | 유지 비용과 학습 일정으로 사용자가 판단 |
| < 1.05 | `SPEED_LOW` | 채택하지 않음, lite 개발 우선순위 하향 |

- G2 기록은 두 판정을 따로 남긴다: 정확성(`G2_PASS` / `G2_FAIL`)과 속도(위 표).

- 예상 시간: 약 40분.

**모든 게이트 공통:** 깨끗한 트리, 도구 SHA-256, runtime hash, 모델 SHA-256, 입력 SHA-256, §1의 환경 전체(worker마다 캡처 직전 값), git 커밋을 기록한다. 환경이 사전 고정값과 다르면 worker가 캡처 전에 멈춘다. 공식 순서는 G0 → G1 → G2이고, 게이트 사이에 runtime 소스가 바뀌면 G0부터 다시 돈다. 진행 출력은 `run_chunks`와 `Progress`를 쓴다(AGENTS.md §1). 실행 전 활성 실행 확인과 `check_track_b_frozen.py`를 거친다.

## 6. 판정과 그 뒤

**정확성 인증과 운영 채택을 나눈다 (Codex M4):**

| 결과 | 정확성 인증 (`check_fast6g_evidence`) | 운영 채택 (`check_fast6g_adoption`) |
|---|---|---|
| G0 / G1 / G2 동일성 통과 + `SPEED_PASS` | PASS | 채택 (기록만으로) |
| 동일성 통과 + `SPEED_MARGINAL` | PASS | 사용자가 결정. `adoption.json`에 사용자 결정이 있을 때만 채택 |
| 동일성 통과 + `SPEED_LOW` | PASS | 채택하지 않음 |
| 동일성 실패 | FAIL | 금지 |

- 동일성이 통과하면 결과와 상관없이 세 기록을 커밋한다. 그래서 `check_track_b_frozen.py`의 evidence 검사는 속도 판정 때문에 실패하지 않는다.
- 운영 진입점(§2.1)은 정확성 인증과 채택을 둘 다 요구한다. `adoption.json`은 Claude가 사용자의 결정을 받아 쓰고, runtime hash에는 넣지 않는다.
- 동일성 FAIL: 채택하지 않는다. 불일치 국면과 환경을 보고하고 원인을 찾는다.
- 속도 기준은 사후에 바꾸지 않는다.
- 어느 경우든 그다음은 사용자 계획의 4단계(lite-P 개발 여부 결정)다.

## 7. 순서와 비용 (계획용)

1. 확장한 벤치 6(`cdc1e3e`) 데스크톱 실행, 약 5분. `lite_v` 구성의 8프로세스 이득을 먼저 본다. 이득이 거의 없으면 이 초안을 다시 검토한다.
2. 이 초안의 사용자 승인과 환경 고정 항목(§1 표) 확정.
3. `scripts/fast6g_gate.py env` 하위 명령을 먼저 구현한다(읽기만 하는 도구, Codex 리뷰).
4. 데스크톱에서 `env`를 실행해 값을 받고, 공식 게이트 결과를 보기 전에 이 문서(§3)에 사전 고정값으로 적는다.
5. 나머지 구현(약 3일), Codex 코드 리뷰.
6. 데스크톱 공식 게이트: G0 30분, G1 2시간(두 패스), G2 40분.

## 8. 사용자 결정이 필요한 것

1. 이 초안의 승인 여부.
2. G2 속도 문턱(1.15 / 1.05)을 사전 고정값으로 확정할지. Codex 권고: 유지.
3. G2를 8 worker로 잴지(이 초안), 아니면 fast6 G2와 같은 6 worker로 잴지. Codex 권고: 8 worker.

## 9. 검토 대응 (v2, Codex 문서 검토 `f79eae4`)

| 지적 | 대응 |
|---|---|
| M1 G1 예산과 factory 충돌 | 예산별 생성 경로 둘(아레나 50/100은 G1 전용, S400 400/800은 G0·G2·학습), 생성 직후 예산 검사(§2.1) |
| M2 G1 비교 기준 | G1을 fast6 대 fast6g 짝 재생으로 바꾸고 `nn_calls`, `prior_fallbacks`까지 완전 일치 요구. 원본 아레나 비교는 보고만(§4, §5 G1) |
| M3 환경 고정 항목 | TF32 두 플래그, matmul precision, cuDNN benchmark/deterministic, 결정론 설정, 두 환경변수, compute capability 추가. 세 시점에서 대조(§1, §3) |
| M4 MARGINAL과 인증 충돌 | 정확성 인증과 운영 채택 분리, `adoption.json`(runtime hash 밖)(§2.1, §6) |
| m1 G0 누락 방지 | 비교 = graph 재생 = calls − cache_hits 검산, 운영 재생 함수 사용, eager 대체 금지, 20판 완료, G1·G2 재생 횟수 기록(§5) |
| m2 진입점 구분 | 게이트 진입점과 운영 진입점 분리(§2.1) |
| (v3) m1 G2 카운터 출처 | self-play 기록에 두 카운터가 없으므로 게이트 도구가 착수별로 따로 수집, 한쪽이라도 비면 불일치(§4, §5 G2) |
| (v3) m2 환경 고정 순서 | `env` 하위 명령 먼저 구현 → 데스크톱 값 수집 → 사전 고정 → 나머지 구현 → 공식 게이트(§3, §7) |
| (v3) 속도 경계 | ≥ 1.15 / ≥ 1.05, < 1.15 / < 1.05 로 경계를 명시(§5 G2) |
