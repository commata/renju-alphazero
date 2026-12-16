# V9-FAST7-1: fast7 / fast7g, 솔버와 합법수를 C로 옮긴 TB-V3 정확 실행판 (초안 v1)

- 상태: **초안 v1 (2026-12-16), 승인 전.** Codex 문서 검토와 사용자 승인(§10의 결정) 뒤에 구현한다. 공식 게이트는 Codex 코드 리뷰 PASS와 데스크톱 유휴(AGENTS.md 2.2) 뒤에 사용자가 돌린다.
- 근거: `V9-FAST7-PLAN.md` §12(1단계 결과). 특히 §12.9의 프로브 v2 실측(사전 고정 합계, Codex PASS)이다.
  - S1 이식 대상 30.26%, P4 이식 대상 12.26%, 문턱 26.0417%.
  - §5 보수적 규칙의 처리량 배율은 S1 1.240배, S1 + P4 1.374배다.
- 상위 결정 (사용자, 2026-12-16):
  - fast7g(결합판)를 주력 인증 대상으로 둔다. fast7은 따로 동치 검증할 수 있는 기반 모듈로 둔다.
  - fast7g는 fast6g의 `GraphValueLeaf`를 수정 없이 재사용한다.
  - 개발 목표는 C5 기준 fast6의 2배(시간당 약 1,000판)다.
  - fast9라는 이름은 중앙 GPU 서버 같은 구조 변경용으로 남긴다.
- 작업 파일: `docs/agents/tasks/T-017-fast7.md`.

## 0. 목적과 원칙

- **fast7** = fast6(TB-V3 / fast6 / CUDA 인증) + 솔버와 합법수의 Python 함수 몇 개를 **같은 결과를 내는 C 함수로 바꿔 끼운 것**이다. 탐색, 신경망, 캐시, 기록은 그대로다.
- **fast7g** = fast7 + fast6g의 value CUDA Graph(`rt30.value_graph.GraphValueLeaf`, 수정 없이 import)다.
- 두 판 모두 **A급(같은 착수) 실행판**이다. 기준은 언제나 fast6이다. 같은 착수가 하나라도 깨지면 인증하지 않는다.
- 동결 파일(`threats.py`, `mcts_v321.py`, `tactics.py`, `rules.py` 등)은 고치지 않는다. fast4~fast6처럼, 원본은 그대로 두고 설치 시점에 정해진 모듈의 이름만 C 판으로 다시 묶는다.
- 용도는 fast6 / fast6g와 같다. self-play와 학습 실험 전용이고, 새 학습 계약이 `fast7g`(또는 `fast7`)를 이름으로 지정한다. web, 벤치마크, `analysis.canonical`은 fast5를 유지한다.

## 1. 이식 범위

### 1.1 대상 함수 (프로브 v2, §12.9의 자기 시간 몫)

| 단계 | 원본 함수 | 몫 | 비고 |
|---|---|---:|---|
| **1단 (S1)** | `analysis.threats.ordered_moves` (안의 `key`, generator 포함) | 14.6% | 정렬 키가 `move`로 끝나서 전순서다. 같은 리스트가 나와야 한다 |
| 1단 (S1) | `search.mcts_v321._fast_pattern_features_for_move` | 8.0% | fast6 `tree_core.c`의 `pattern_features`가 이미 한 줄씩 옮긴 코드다. 그 코드를 새 C 파일로 복사한다(`tree_core.c`는 fast6 잠금이라 고치지 않는다) |
| 1단 (S1) | `search.tactics.winning_points` | 2.3% | 정렬된 리스트 |
| 1단 (S1) | `analysis.threats._board_key` | 1.0% | 같은 tuple of tuple(사전 키로 쓰인다) |
| **1단 (P4)** | `renju.rules.legal_black_points` (안의 `_classify_black_stone` 포함) | 9.0% | 행 우선 순서의 같은 리스트. fast4의 C 금수 판정과 같은 판정이어야 한다 |
| 1단 (P4) | `model.masking.legal_moves_to_mask`의 인덱스 계산 | 2.7% | 같은 `torch.bool` [225] 텐서 |
| 2단 (S1, 선택) | `threats.ThreatSolver.decision` / `_after_move` 재귀, 그 안의 `Game.play` / `undo` | 4.4% | 재귀, 캐시, VCF 호출을 함께 C로 옮겨야 해서 구현과 동치 위험이 크다 |

- `Game.legal_moves`는 흑이면 `legal_black_points`를 부르고 백이면 빈칸을 모은다. 메서드 자체(자기 시간 0.6%)는 바꾸지 않는다. 그래도 §1.2의 P4 합계는 §12.8에서 사전 고정한 묶음(`legal_moves` + `legal_classify` + `mask`, 12.26%)을 그대로 쓴다. 남는 0.6%는 §5의 80% 규칙(이식 대상의 20%는 남는다고 본다) 안에 든다.

### 1.2 단계별 추정 (§5 보수적 규칙, fast6 기준 처리량)

| 범위 | 이식 대상 몫 | 처리량 배율 |
|---|---:|---:|
| 1단 S1만 (`ordered_moves`, 패턴, `winning_points`, 보드 키) | 25.91% | 1.199배 (문턱 바로 아래) |
| **1단 전체 (S1 + P4)** | **38.17%** | **1.323배** |
| 1단 + 2단 | 42.52% | 1.374배 |

- **권고: 1단 전체만 이 계약의 범위로 한다.** 함수 단위로 바꿔 끼우는 방식이라 동치 검증이 쉽고, 1.32배(추정)로 GO 문턱을 넘는다. 2단은 이득(약 0.05배)에 비해 위험이 크므로 fast7g의 G2 결과를 보고 따로 정한다(§10 결정 2).
- fast6g 위에서는 신경망 시간이 줄어든 만큼 남은 시간에서 솔버·합법수 몫이 커진다. 그래서 fast6g 대비 fast7g의 이득은 위 배율과 같거나 클 것으로 본다. 판정은 G2 실측으로 한다.

## 2. 왜 같은가

- 각 C 함수는 원본 Python의 계산을 한 줄씩 옮긴다. 반환 형식도 같게 만든다(리스트 순서, tuple 구조, `PatternFeatures` namedtuple, 상수 `_NO_PATTERN`은 원본 객체를 그대로 돌려준다).
- `_fast_pattern_features_for_move`의 흑 합법성 검사는 원본대로 `forbidden_reason` 경로를 따른다(fast4의 C 금수 판정과 같은 판정이다).
- 원본 함수는 바둑판을 잠깐 바꿨다가 되돌린다. C 판은 바둑판을 바꾸지 않는다. 호출 뒤의 바둑판은 같다.
- 증거는 증명이 아니라 G0(함수 차분, 그림자 실행), G1, G2로 확인한다.

## 3. 파일

### 3.1 새 파일

| 파일 | 내용 |
|---|---|
| `src/rt30/solvercore/solver_core.c`, `build.py`, `__init__.py` | 1단 함수의 C 구현. 빌드는 `python -m rt30.solvercore.build --if-stale`(in `src/`). `forbidden.c`(동결)를 포함한다 |
| `src/rt30/fast7.py` | `install(parts)`, `installed_parts()`, `stray_aliases()`, `frozen_aliases()`. `PARTS = ('order', 'patterns', 'winning_points', 'board_key', 'legal_black', 'mask')`. 다시 묶는 모듈은 명시한 목록(`ENGINE_MODULES`)으로 한정하고, 목록 밖 모듈에 원본 별칭이 남거나 C 판이 퍼지면 멈춘다 |
| `src/analysis/tb_v3_fast7.py` | fast7 runtime identity(`runtime = 'TB-V3 Resolve/fast7'`, runtime hash = fast6 runtime hash + `FAST7_SOURCES` SHA-256 + 이 파일). fast6 설치·검사 뒤 fast7 부분을 설치한다. S400 경로, 아레나 예산 경로, 게이트 진입점, 운영 진입점(§3.3) |
| `src/analysis/tb_v3_fast7g.py` | fast7g runtime identity(fast7 runtime hash + `value_graph.py` SHA-256 + 이 파일). fast7 위에서 value leaf만 `GraphValueLeaf`로 바꾼다. fast6g의 환경 고정(`value_graph.PINNED_ENVIRONMENT`)을 그대로 요구한다 |
| `src/analysis/tb_v3_fast7_evidence.py` | `check_fast7_evidence()`, `check_fast7g_evidence()`, `check_fast7g_adoption()`(정확성 인증과 운영 채택을 나눈다, §7) |
| `scripts/fast7_gate.py` | `diff`(G0-a), `g0`(그림자), `g1`, `g2`, `verify` |
| `tests/test_fast7.py`, `tests/test_fast7_gate.py` | CPU 단위 시험: 각 C 함수와 원본의 무작위·경계 국면 차분, 설치·해제·별칭 검사, identity, 예산, fail-closed |
| `docs/h7r/v9/V9-FAST7-1/` | `diff.json`, `g0.json`, `g0g.json`, `g1.json`, `g2.json`, `adoption.json` |

`FAST7_SOURCES` = `src/rt30/fast7.py`, `src/rt30/solvercore/`(C와 빌드), 동결 `rt30/native/forbidden.c`.

### 3.2 고치는 기존 파일 (Claude만, 이 초안의 승인으로)

- `scripts/check_track_b_frozen.py`: fast7 / fast7g runtime 항목과 evidence 검사(사용자 OK).
- `AGENTS.md` §1: fast7 / fast7g 잠금 문단(사용자 OK, AGENTS.md 2.12).
- 고치지 않는 파일: 동결 엔진, fast4 / fast5 / fast6 / fast6g 소스(`value_graph.py` 포함)와 그 게이트 도구, `canonical.py`.

### 3.3 진입점

- 생성 경로: fast6g와 같이 예산별로 둘이다. 아레나 예산(일반 50, 전술 100, G1 전용)과 S400(일반 400, 전술 800, G0·G2·학습). 생성 직후 예산을 검사한다.
- 게이트 진입점: fast6 인증, 정식 모델 SHA 4개, 소스, 두 C 코어 빌드(fast6 `treecore`, fast7 `solvercore`), fast7g는 사전 고정 환경까지 확인한다.
- 운영 진입점: 게이트 진입점의 검사에 더해 해당 판의 정확성 인증과 운영 채택(fast7g)을 요구한다. 학습 계약은 이 진입점만 쓴다.
- 각 runtime은 자기 프로세스에서만 돈다(fast6 규칙). fast5 프로세스에서는 `rt30.fast6.frozen_bindings()`와 같은 fast7 검사(`rt30.fast7.frozen_bindings()`)가 성립해야 한다.

## 4. 인증 범위

- TB-V3 / fast7 또는 fast7g / CUDA, S400과 G1의 E4-v2 아레나 예산.
- 모델은 정식 4개(`tb_v3.MODELS`)다. 다른 value 체크포인트(C5, 큰 head 등)는 fast6 / fast6g처럼 그 모델용 factory와 학습 계약 안의 same-move 재인증(fast6 대비, `LEARN-SCALE-1` R1–R3 방식)이 따로 필요하다.
- fast7g의 환경은 fast6g의 사전 고정값(`V9-LITEV-1-draft.md` §3)과 같아야 한다. torch, 드라이버 등이 바뀌면 fast6g와 함께 다시 고정하고 게이트를 다시 돈다. 그때 fast7(graph 없음)은 G1·G2를 마친 경우에만 대체판으로 쓸 수 있다(§6).

## 5. 바뀌어도 되는 기록 필드 (사전 고정)

- `V9-LITEV-1-draft.md` §4와 같다. 비교 기준은 언제나 같은 입력·시드의 fast6 기록이다.
- identity 필드와 시간 필드만 다를 수 있다. 수, `visits`, `target`, 결정 필드, `tree.nn_calls`, `tree.prior_fallbacks`는 같아야 한다. self-play 기록에 없는 두 카운터는 게이트 도구가 착수마다 따로 모으고, 한쪽이라도 비면 불일치다.

## 6. 게이트

| 게이트 | fast7 | fast7g | 내용 |
|---|---|---|---|
| G0-a 함수 차분 | 필수 | (fast7과 같은 코드) | 함수 하나씩 C 판과 원본을 비교 |
| G0-b 그림자 실행 | 필수 | 필수 | 실제 S400 탐색에서 호출마다 비교 |
| G1 아레나 짝 재생 | 보류 | 필수 | fast6 대 fast7g, 200대국 3,201수 |
| G2 짝 측정 (8 worker) | 선택 | 필수 | fast6 / fast6g / fast7g 세 패스, 60판 |
| 운영 사용 | G1·G2까지 마쳐야 가능 | 인증과 채택 뒤 가능 | |

### G0-a 함수 차분 (데스크톱 CPU, 약 20분 추정)

- 국면: (1) fast6 S400 측정 대국(시드 8800, cycle 1, index 0–9, 프로브와 같은 판)의 모든 착수 뒤 국면과, 각 국면에서 한 수씩 둔 자식 국면 (2) 무작위 합법 국면(시드 고정) (3) 손으로 고른 경계 국면(첫 수, 금수 주변, 장목, 4-4, 4-3, 꽉 찬 판 근처).
- 함수마다 원본과 C 판의 반환값이 같아야 하고(타입, 순서, 값), 호출 뒤 바둑판도 같아야 한다. `_fast_pattern_features_for_move`는 두 플레이어와 `assume_legal` 두 값을 모두 본다.
- 판정: 함수마다 비교 10,000회 이상, 불일치 0이면 `DIFF_PASS`.

### G0-b 그림자 실행 (데스크톱, CUDA, 약 40분 추정)

- fast6 S400 self-play를 돌리면서, 1단 함수의 호출마다 원본과 C 판을 둘 다 계산해 비교하고 **원본 값을 돌려준다**(그래서 탐색은 fast6과 같다).
- 대국: 측정 시드 8800, cycle 1, index 90–109의 20판(LITEV G0의 70–89, G2의 10–69와 겹치지 않는다. `check_seeds(..., measurement=True)` 통과).
- fast7g는 같은 방식에 value graph를 켠 패스(`g0g`)를 따로 돈다. graph 쪽은 LITEV G0처럼 eager와 비트 비교도 함께 한다.
- 판정: 20판 완료, 함수마다 비교 수 기록(0이면 실패), 불일치 0이면 `G0_PASS`.

### G1 아레나 짝 재생 (fast7g, 데스크톱, CUDA, 약 2시간)

- `V9-LITEV-1` G1과 같다. 입력은 E4-v2 아레나 200대국 3,201수(`docs/h7/h7_e4v2_arena.json`, SHA-256 확인).
- fast6 패스와 fast7g 패스(아레나 예산 경로)를 새 프로세스 풀에서 각각 돌려 수, 결정 필드, E4-v2 단계, 두 카운터를 포함한 시간 외 기록 전부를 비교한다.
- 판정: 불일치 0이면 `G1_PASS`.

### G2 짝 측정 (fast7g, 데스크톱, S400, 8 worker, 약 1.5시간)

- 대국: 측정 시드 8800, cycle 1, index 10–69의 60판(fast6 G2, LITEV G2와 같은 판).
- 패스 세 개, 각각 새 프로세스 풀, 같은 대국 순서, 준비 뒤 계시: (1) fast6 (2) fast6g (3) fast7g.
- 동일성: 세 패스의 60판 기록이 같아야 한다(§5). 하나라도 다르면 `G2_FAIL`이고 속도는 판정하지 않는다.
- 속도 지표 (사전 고정): **fast7g의 fast6g 대비 전체 가속비**(패스 전체 경과 시간의 비 `fast6g / fast7g`). fast6g가 지금의 운영 후보라서, fast7을 더할 가치는 이 비율로 정한다. fast7g의 fast6 대비 가속비(2배 목표)와 tree 시간 비, 판당 시간 분포도 함께 보고한다.
- 속도 판정 (사전 고정 제안, §10 결정 3):

| fast6g / fast7g | 판정 | 권고 |
|---|---|---|
| ≥ 1.15 | `SPEED_PASS` | fast7g 채택 |
| ≥ 1.05, < 1.15 | `SPEED_MARGINAL` | 유지 비용과 학습 일정으로 사용자가 판단 |
| < 1.05 | `SPEED_LOW` | 채택하지 않음 |

- 2배 목표는 판정 기준이 아니라 보고 항목이다. fast7g / fast6 실측과 함께 GPU 사용률과 value 호출당 지연을 기록해, GPU가 병목인지 본다(벤치 6b의 lite-V 상한은 8프로세스 초당 약 4,500건, 혼합 호출 벤치 기준).

**공통:** 깨끗한 트리, 도구·runtime·모델·입력 SHA-256, git 커밋, fast7g는 worker마다 캡처 직전 환경을 기록한다. 순서는 G0-a → G0-b → G1 → G2이고, 게이트 사이에 runtime 소스가 바뀌면 G0-a부터 다시 돈다. 앞 게이트의 공식 기록을 다음 게이트가 확인한다. 진행 출력은 `run_chunks`와 `Progress`(AGENTS.md §1). 실행 전 활성 실행 확인과 `check_track_b_frozen.py`.

## 7. 판정과 그 뒤

- 정확성 인증과 운영 채택을 나눈다(`V9-LITEV-1` §6과 같은 표). 동일성이 통과하면 속도와 상관없이 기록을 커밋한다. 채택은 `adoption.json`(runtime hash 밖)에 규칙 또는 사용자 결정으로 남긴다.
- 동일성 FAIL이면 인증하지 않는다. 불일치 함수, 국면, 호출을 보고하고 원인을 찾는다.
- 속도 기준은 사후에 바꾸지 않는다.
- fast7g가 채택되면 다음 학습 계약이 `fast7g`를 지정할 수 있다(모델 재인증은 그 계약 안에서).

## 8. 이후 후보 (이 계약 밖)

1. **P1** policy 캐시(A급). fast7g 뒤에는 CPU policy가 남은 시간의 가장 큰 덩어리라서 상대 가치가 커진다.
2. **중앙 GPU 추론 서버 (fast9)**: G2에서 GPU 경합이 실제 병목으로 보일 때.
3. **lite-P** (policy를 GPU로, B급): 벤치 6b에서 8 worker 처리량이 떨어졌으므로 경합 문제가 풀린 뒤.
4. 2단(ThreatSolver 재귀 이식): §1.2, 결정 2.

## 9. 순서와 비용 (계획용)

1. 이 초안의 Codex 문서 검토와 사용자 승인.
2. 구현: C 코어와 설치 모듈, 단위 차분 시험(약 3–4일), 런타임 모듈·evidence·게이트 도구(약 2일). Codex 코드 리뷰.
3. 데스크톱: G0-a 20분, G0-b 두 패스 약 1.3시간, G1 2시간, G2 1.5시간(모두 추정).
4. 결과 기록, `check_track_b_frozen.py`와 AGENTS.md §1 반영(사용자 OK), feat/v9 병합.

## 10. 사용자 결정이 필요한 것

1. 이 초안의 승인 여부.
2. 범위: **1단 전체(S1 4함수 + P4, 권고)**, 아니면 2단(ThreatSolver 재귀)까지.
3. G2 속도 판정: 지표를 fast6g 대비 fast7g로 하고 문턱 1.15 / 1.05로 할지(권고), 아니면 fast6 대비로 할지.
4. G0-b 시드 블록(8800 cycle 1, index 90–109)과 G2를 fast6g 포함 세 패스로 할지(권고).
