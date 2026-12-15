# V9-LITEV-1: fast6g, value를 CUDA Graph로 재생하는 TB-V3 정확 실행판 (초안)

- 상태: **초안 (2026-12-15). 승인 전.** 구현과 게이트 실행은 사용자 승인 뒤에 한다.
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
- **환경 고정:** 비트 동일성은 GPU, 드라이버, torch, CUDA, cuDNN 버전에 묶인다. 인증 기록에 이 값을 남기고, factory는 실행 환경이 인증 기록과 다르면 멈춘다(재인증 필요).

## 2. 파일

### 2.1 새 파일

| 파일 | 내용 |
|---|---|
| `src/rt30/value_graph.py` | `GraphValueLeaf`: 동결 `ValueLeaf`를 상속한다. CUDA에서만 만들 수 있고, 생성 시 `_fn`을 [1,6,15,15] 정적 버퍼로 캡처한 뒤 `_fn`을 재생 함수로 바꾼다. 캡처 전 예열은 별도 스트림에서 3회. 그래프와 정적 버퍼는 인스턴스마다 하나다 |
| `src/analysis/tb_v3_fast6g.py` | runtime identity(`runtime = 'TB-V3 Resolve/fast6g'`, runtime hash = fast6 runtime hash + `value_graph.py` SHA-256 + 이 파일), S400 factory `make_tb_v3_fast6g_agent`. fast6 설치와 검사(`tb_v3_fast6_net`과 같은 순서)를 거친 뒤 value leaf만 `GraphValueLeaf`로 만든다. 인증 환경 검사 포함 |
| `src/analysis/tb_v3_fast6g_evidence.py` | `check_fast6g_evidence()`: 커밋된 G0 / G1 / G2 기록이 모두 PASS이고 지금 체크아웃의 같은 runtime hash에서 공식 실행으로 만들어졌는지 확인한다(fast6 evidence와 같은 역할) |
| `scripts/fast6g_gate.py` | G0 그림자 실행, G1 재생, G2 짝 측정(§5). fast6 게이트 도구는 기록이 그 SHA를 잠그므로 고치지 않고, 필요한 함수만 import한다 |
| `tests/test_fast6g.py` | CPU 단위 시험: factory의 fail-closed(CPU 장치, 다른 모델, 다른 환경, 예산 400/800), 캐시와 계수기 의미, identity |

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
- 인증 환경: 이 데스크톱의 RTX 5070, 기록된 드라이버 / torch / CUDA / cuDNN 버전.

## 4. 바뀌어도 되는 기록 필드 (사전 고정)

- fast6과 같다. identity 필드(`runtime`, `runtime_hash` 등)와 시간 필드(`seconds`, `game_seconds`)만 다를 수 있다. 나머지 기록 전체(수, `visits`, `target`, 결정 필드)가 같아야 한다.

## 5. 게이트 (G0 → G1 → G2, 앞이 통과해야 다음을 돈다)

### G0 그림자 실행 (데스크톱, 실제 탐색 국면)

- fast6 S400 self-play를 돌리면서, 캐시에 없는 value 호출마다 eager와 graph를 둘 다 계산해 비트 단위로 비교한다. agent에는 eager 값을 돌려준다.
- 대국: 측정 시드 8800, cycle 1, index 70–89의 20판(G2와 겹치지 않는다. `check_seeds(..., measurement=True)` 통과).
- 출력 검증: 두 값 모두 유한한 float32이고 [−1, 1] 안이어야 한다.
- 판정: 비교 10,000회 이상, 불일치 0이면 `G0_PASS`. 비교 수와 불일치 수, 최대 차이를 보고한다.
- 예상 시간: 약 30분.

### G1 재생 (데스크톱, CUDA)

- fast6 G1과 같은 입력과 비교 규칙: E4-v2 아레나 200대국, 3,201수(`docs/h7/h7_e4v2_arena.json`).
- 대국마다 `make_tb_v3_fast6g_agent`로 아레나 시드에서 agent를 만들고 기록된 수순 위에서 수를 고르게 한다.
- 판정: 수 불일치 0, 결정 불일치 0, 기록 불일치 0이면 `G1_PASS`.
- 예상 시간: 1시간 안팎.

### G2 짝 측정 (데스크톱, S400 self-play, 8 worker)

- 대국: fast6 G2와 같은 측정 시드 8800, cycle 1, index 10–69의 60판.
- worker 수: **8**(LEARN-SCALE-1 운영과 같음. fast6 G2의 6과 다르다). 패스마다 새 프로세스 풀, 같은 대국 순서, 준비 뒤 계시.
  1. fast6 (기준)
  2. fast6g (판정 대상)
- 동일성: 60판 기록이 fast6과 같아야 한다(§4). 하나라도 다르면 `G2_FAIL`이고 속도는 판정하지 않는다.
- 속도 지표 (사전 고정): **패스 전체 경과 시간의 비** `fast6 / fast6g`(전체 가속비). tree 수 시간의 비, route별 시간, 판당 시간 분포, 대국 / 시간도 보고한다.
- 속도 판정 (사전 고정, 사용자 제안값):

| 전체 가속비 | 판정 | 권고 |
|---|---|---|
| 1.15배 이상 | `G2_PASS` | fast6g 채택 |
| 1.05~1.15배 | `G2_MARGINAL` | 유지 비용과 학습 일정으로 사용자가 판단 |
| 1.05배 미만 | `G2_LOW` | 채택하지 않음, lite 개발 우선순위 하향 |

- 예상 시간: 약 40분.

**모든 게이트 공통:** 깨끗한 트리, 도구 SHA-256, runtime hash, 모델 SHA-256, 입력 SHA-256, 인증 환경(GPU 이름, 드라이버, torch, CUDA, cuDNN), git 커밋을 기록한다. 공식 순서는 G0 → G1 → G2이고, 게이트 사이에 runtime 소스가 바뀌면 G0부터 다시 돈다. 진행 출력은 `run_chunks`와 `Progress`를 쓴다(AGENTS.md §1). 실행 전 활성 실행 확인과 `check_track_b_frozen.py`를 거친다.

## 6. 판정과 그 뒤

- **G0 / G1 PASS, G2_PASS:** 기록 세 개를 커밋한다. `check_fast6g_evidence()`가 통과하면 fast6g는 'TB-V3 / fast6g / CUDA 인증' 실행판이다. 다음 학습 계약이 이름으로 지정해 쓴다.
- **G2_MARGINAL:** 기록은 커밋하고, 채택 여부를 사용자가 정한다.
- **G0 / G1 / G2 동일성 FAIL:** 채택하지 않는다. 불일치 국면과 환경을 보고하고 원인을 찾는다.
- **G2_LOW:** 채택하지 않는다. 기준은 사후에 바꾸지 않는다.
- 어느 경우든 그다음은 사용자 계획의 4단계(lite-P 개발 여부 결정)다.

## 7. 순서와 비용 (계획용)

1. 확장한 벤치 6(`cdc1e3e`) 데스크톱 실행, 약 5분. `lite_v` 구성의 8프로세스 이득을 먼저 본다. 이득이 거의 없으면 이 초안을 다시 검토한다.
2. 이 초안의 Codex 문서 검토, 사용자 승인.
3. 구현(약 2–3일), Codex 코드 리뷰.
4. 데스크톱 게이트: G0 30분, G1 1시간, G2 40분.

## 8. 사용자 결정이 필요한 것

1. 이 초안의 승인 여부.
2. G2 속도 문턱(1.15 / 1.05)을 사전 고정값으로 확정할지.
3. G2를 8 worker로 잴지(이 초안), 아니면 fast6 G2와 같은 6 worker로 잴지.
