# V9-FAST7-1: fast7 / fast7g, 솔버와 합법수를 C로 옮긴 TB-V3 정확 실행판 (초안 v2)

- 상태: **초안 v2 승인 (2026-12-16, 사용자 결정 카드 "권고안대로 모두 승인").** §10의 결정: 1단 전체만, G2 속도는 fast6g 대비 fast7g 1.15 / 1.05, 시드 G0-b 8800 cycle 1 index 90–109와 G0-c 110–119, G2 세 패스. 구현은 §9 순서로 하고, 공식 게이트는 Codex 코드 리뷰 PASS와 데스크톱 유휴 뒤 사용자가 돌린다. (이전 상태: 승인 전.) v2는 Codex 문서 검토(`cdc0daa`, 재검토 권고, major 3)를 반영했다(§11). Codex 문서 검토와 사용자 승인(§10의 결정) 뒤에 구현한다. 공식 게이트는 Codex 코드 리뷰 PASS와 데스크톱 유휴(AGENTS.md 2.2) 뒤에 사용자가 돌린다.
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
| 1단 (P4) | `model.masking.legal_moves_to_mask`의 인덱스 계산 | (2.7%의 일부) | 같은 `torch.bool` [225] 텐서. 텐서 생성·대입은 torch에 남으므로 아래 추정에서는 0으로 친다 |
| 2단 (S1, 선택) | `threats.ThreatSolver.decision` / `_after_move` 재귀, 그 안의 `Game.play` / `undo` | 4.4% | 재귀, 캐시, VCF 호출을 함께 C로 옮겨야 해서 구현과 동치 위험이 크다 |

- `Game.legal_moves`는 흑이면 `legal_black_points`를 부르고 백이면 빈칸을 모은다. 메서드 자체(자기 시간 0.6%)는 바꾸지 않는다. 그래서 §1.2의 기준 추정은 이 메서드와 마스크 함수 전체를 이식 대상에서 뺀다. §12.8의 넓은 P4 묶음(12.26%)은 §1.2에서 참고용 조건부 시나리오로만 쓴다.

### 1.2 단계별 추정 (§5 보수적 규칙, fast6 기준 처리량, 프로브 v2 원본)

**실제로 C로 옮기는 함수의 자기 시간**만 이식 대상으로 센다(Codex M1). `Game.legal_moves` 메서드 자체(0.57%)와 마스크 함수 전체(2.67%)는 옮기지 않거나 일부만 옮기므로 넣지 않는다.

| 범위 | 이식 대상 | 몫 | 처리량 배율 |
|---|---:|---:|---:|
| 1단 S1만 (`ordered_moves`, 패턴, `winning_points`, 보드 키) | 146.29초 | 25.90% | 1.199배 (문턱 바로 아래) |
| **1단 전체, 실제 이식 범위** (위 + `legal_black_points` 자기 25.69초 + `_classify_black_stone` 25.23초) | **197.21초** | **34.92%** | **1.288배** |
| (참고) 1단 전체, §12.8의 넓은 P4 묶음 | 215.55초 | 38.17% | 1.323배 (조건부 시나리오) |
| (참고) 1단 + 2단 | 240.14초 | 42.52% | 1.374배 |

- **권고: 1단 전체만 이 계약의 범위로 한다.** 함수 단위로 바꿔 끼우는 방식이라 동치 검증이 쉽고, 실제 이식 범위로도 1.288배(추정)로 GO 문턱(1.20배)을 넘는다. 2단은 이득(약 0.05배)에 비해 위험이 크므로 fast7g의 G2 결과를 보고 따로 정한다(§10 결정 2).
- **가설 (검증 전):** fast6g 위에서는 신경망 시간이 줄어든 만큼 남은 시간에서 솔버·합법수 몫이 커지므로, fast6g 대비 fast7g의 이득이 위 배율과 같거나 클 수 있다. 근거는 몫의 산술뿐이고, 판정은 G2 실측으로 한다.

## 2. 왜 같은가

- 각 C 함수는 원본 Python의 계산을 한 줄씩 옮긴다. 반환 형식도 같게 만든다(리스트 순서, tuple 구조, `PatternFeatures` namedtuple, 상수 `_NO_PATTERN`은 원본 객체를 그대로 돌려준다).
- `_fast_pattern_features_for_move`의 흑 합법성 검사는 원본대로 `forbidden_reason` 경로를 따른다(fast4의 C 금수 판정과 같은 판정이다).
- 원본 함수는 바둑판을 잠깐 바꿨다가 되돌린다. C 판은 바둑판을 바꾸지 않는다. 호출 뒤의 바둑판은 같다.
- **입력 검사는 Python 래퍼가 먼저 한다 (Codex M2).** C 함수는 유효한 보드 인덱스를 전제로 한다. 래퍼가 범위 밖, 이미 둔 칸, (원본 경로대로) 흑 금수를 먼저 가려 원본 `_NO_PATTERN` 객체를 돌려주고, 나머지만 C로 보낸다. 마스크 래퍼는 원본과 같은 입력 처리(빈 입력, 중복 좌표, 잘못된 좌표에서 같은 결과나 같은 예외, `device` 보존)를 한다.
- **직접 실행과 대체를 따로 센다 (Codex M2).** 래퍼마다 두 계수기를 둔다: C가 직접 반환한 횟수(`native`)와 래퍼가 Python 쪽에서 답한 횟수(`handled`, 위의 입력 검사 결과). C 판이 원본 Python을 불러 대신 답하는 경로는 두지 않는다. 게이트는 두 수를 함수마다 기록하고, `native`가 0인 함수가 있으면 실패다.
- **설치 지점은 하나의 목록이다.** 다시 묶을 (모듈, 이름) 목록 `BINDINGS`를 `rt30.fast7`에 고정하고, 운영 설치와 그림자 설치가 같은 목록을 쓴다. 설치 뒤 목록의 모든 지점이 C 판(또는 그림자 래퍼)을 가리키고 목록 밖 모듈에 원본 별칭이 없는지 확인한다.
- 증거는 증명이 아니라 G0(함수 차분, 그림자 실행, 운영 짝 실행), G1, G2로 확인한다.

## 3. 파일

### 3.1 새 파일

| 파일 | 내용 |
|---|---|
| `src/rt30/solvercore/solver_core.c`, `build.py`, `__init__.py` | 1단 함수의 C 구현. 빌드는 `python -m rt30.solvercore.build --if-stale`(in `src/`). `forbidden.c`(동결)를 포함한다 |
| `src/rt30/fast7.py` | `install(parts)`, `installed_parts()`, `stray_aliases()`, `frozen_aliases()`. `PARTS = ('order', 'patterns', 'winning_points', 'board_key', 'legal_black', 'mask')`. 다시 묶는 모듈은 명시한 목록(`ENGINE_MODULES`)으로 한정하고, 목록 밖 모듈에 원본 별칭이 남거나 C 판이 퍼지면 멈춘다 |
| `src/analysis/tb_v3_fast7.py` | fast7 runtime identity(`runtime = 'TB-V3 Resolve/fast7'`, runtime hash = fast6 runtime hash + `FAST7_SOURCES` SHA-256 + 이 파일). fast6 설치·검사 뒤 fast7 부분을 설치한다. S400 경로, 아레나 예산 경로, 게이트 진입점(운영 진입점 없음, §3.3) |
| `src/analysis/tb_v3_fast7g.py` | fast7g runtime identity(fast7 runtime hash + `value_graph.py` SHA-256 + 이 파일). fast7 위에서 value leaf만 `GraphValueLeaf`로 바꾼다. fast6g의 환경 고정(`value_graph.PINNED_ENVIRONMENT`)을 그대로 요구한다 |
| `src/analysis/tb_v3_fast7_evidence.py` | `check_fast7_evidence()`, `check_fast7g_evidence()`, `check_fast7g_adoption()`(정확성 인증과 운영 채택을 나눈다, §7) |
| `scripts/fast7_gate.py` | `diff`(G0-a), `g0`(그림자, fast7 / fast7g), `g0c`(운영 짝), `g1`, `g2`, `verify` |
| `tests/test_fast7.py`, `tests/test_fast7_gate.py` | CPU 단위 시험: 각 C 함수와 원본의 무작위·경계 국면 차분, 설치·해제·별칭 검사, identity, 예산, fail-closed |
| `docs/h7r/v9/V9-FAST7-1/` | `diff.json`, `g0.json`, `g0g.json`, `g0c.json`, `g1.json`, `g2.json`, `adoption.json` |

`FAST7_SOURCES` = `src/rt30/fast7.py`, `src/rt30/solvercore/`(C와 빌드), 동결 `rt30/native/forbidden.c`.

### 3.2 고치는 기존 파일 (Claude만, 이 초안의 승인으로)

- `scripts/check_track_b_frozen.py`: fast7 / fast7g runtime 항목과 evidence 검사(사용자 OK).
- `AGENTS.md` §1: fast7 / fast7g 잠금 문단(사용자 OK, AGENTS.md 2.12).
- 고치지 않는 파일: 동결 엔진, fast4 / fast5 / fast6 / fast6g 소스(`value_graph.py` 포함)와 그 게이트 도구, `canonical.py`.

### 3.3 진입점

- 생성 경로: fast6g와 같이 예산별로 둘이다. 아레나 예산(일반 50, 전술 100, G1 전용)과 S400(일반 400, 전술 800, G0·G2·학습). 생성 직후 예산을 검사한다.
- 게이트 진입점: fast6 인증, 정식 모델 SHA 4개, 소스, 두 C 코어 빌드(fast6 `treecore`, fast7 `solvercore`), fast7g는 사전 고정 환경까지 확인한다.
- 운영 진입점: **fast7g에만** 둔다. 게이트 진입점의 검사에 더해 fast7g의 정확성 인증과 운영 채택을 요구한다. 학습 계약은 이 진입점만 쓴다. fast7은 이 계약에서 게이트 진입점만 갖는다(운영 인증은 별도 계약, §6).
- 각 runtime은 자기 프로세스에서만 돈다(fast6 규칙). fast5 프로세스에서는 `rt30.fast6.frozen_bindings()`와 같은 fast7 검사(`rt30.fast7.frozen_bindings()`)가 성립해야 한다.

## 4. 인증 범위

- TB-V3 / fast7 또는 fast7g / CUDA, S400과 G1의 E4-v2 아레나 예산.
- 모델은 정식 4개(`tb_v3.MODELS`)다. 다른 value 체크포인트(C5, 큰 head 등)는 fast6 / fast6g처럼 그 모델용 factory와 학습 계약 안의 same-move 재인증(fast6 대비, `LEARN-SCALE-1` R1–R3 방식)이 따로 필요하다.
- fast7g의 환경은 fast6g의 사전 고정값(`V9-LITEV-1-draft.md` §3)과 같아야 한다. torch, 드라이버 등이 바뀌면 fast6g와 함께 다시 고정하고 게이트를 다시 돈다. 그때 fast7(graph 없음)을 대체판으로 쓰려면 별도 계약으로 G1·G2를 정한다(§6).

## 5. 바뀌어도 되는 기록 필드 (사전 고정)

- `V9-LITEV-1-draft.md` §4와 같다. 비교 기준은 언제나 같은 입력·시드의 fast6 기록이다.
- identity 필드와 시간 필드만 다를 수 있다. 수, `visits`, `target`, 결정 필드, `tree.nn_calls`, `tree.prior_fallbacks`는 같아야 한다. self-play 기록에 없는 두 카운터는 게이트 도구가 착수마다 따로 모으고, 한쪽이라도 비면 불일치다.

## 6. 게이트

| 게이트 | fast7 | fast7g | 내용 |
|---|---|---|---|
| G0-a 함수 차분 | 필수 | (fast7과 같은 코드) | 함수 하나씩 C 판과 원본을 비교 |
| G0-b 그림자 실행 | 필수 | 필수 | 실제 S400 탐색에서 호출마다 비교 |
| G0-c 운영 짝 실행 | 필수 | (G1·G2가 대신함) | C 반환값을 실제로 쓰는 fast7과 fast6의 기록 비교 |
| G1 아레나 짝 재생 | — | 필수 | fast6 대 fast7g, 200대국 3,201수 |
| G2 짝 측정 (8 worker) | — | 필수 | fast6 / fast6g / fast7g 세 패스, 60판 |
| 운영 사용 | 이 계약에서는 인증하지 않음 | 인증과 채택 뒤 가능 | |

- fast7 단독을 운영 대체판(예: CUDA 환경 고정이 깨졌을 때)으로 쓰려면 G1·G2 실행 구성을 **별도 계약**으로 정한다. 이 계약은 fast7을 fast7g의 기반 모듈로만 검증한다.

### G0-a 함수 차분 (데스크톱 CPU, 약 20분 추정)

- 국면: (1) fast6 S400 측정 대국(시드 8800, cycle 1, index 0–9, 프로브와 같은 판)의 모든 착수 뒤 국면과, 각 국면에서 한 수씩 둔 자식 국면 (2) 무작위 합법 국면(시드 고정) (3) 손으로 고른 경계 국면(첫 수, 금수 주변, 장목, 4-4, 4-3, 꽉 찬 판 근처).
- 함수마다 원본과 C 판의 반환값이 같아야 하고(타입, 순서, 값), 호출 뒤 바둑판도 같아야 한다. `_fast_pattern_features_for_move`는 두 플레이어와 `assume_legal` 두 값을 모두 본다.
- 경계 입력: 패턴 함수의 범위 밖·점유·흑 금수 칸(원본 `_NO_PATTERN` 객체가 나와야 한다), 마스크의 빈 입력·중복 좌표·잘못된 좌표·`device` 보존.
- 판정: 함수마다 비교 10,000회 이상, `native` 1회 이상, 불일치 0이면 `DIFF_PASS`.

### G0-b 그림자 실행 (데스크톱, CUDA, 약 40분 추정)

- fast6 S400 self-play를 돌리면서, 1단 함수의 호출마다 원본과 C 판을 둘 다 계산해 비교하고 **원본 값을 돌려준다**(그래서 탐색은 fast6과 같다).
- 대국: 측정 시드 8800, cycle 1, index 90–109의 20판(LITEV G0의 70–89, G2의 10–69와 겹치지 않는다. `check_seeds(..., measurement=True)` 통과).
- fast7g는 같은 방식에 value graph를 켠 패스(`g0g`)를 따로 돈다. graph 쪽은 LITEV G0처럼 eager와 비트 비교도 함께 한다.
- 함수마다 `native`와 `handled`를 기록한다. `native`가 0인 함수가 있으면 실패다.
- `g0g`는 LITEV G0의 검산을 그대로 요구한다: worker마다, 그리고 합계로 **비교 수 = graph 재생 수 = value 호출 수 − 캐시 적중 수**(예열과 캡처 호출 제외).
- 판정: 20판 완료, 위 검산 성립, 불일치 0이면 `G0_PASS`.

### G0-c 운영 짝 실행 (fast7, 데스크톱, CUDA, 약 30분 추정)

- 그림자 모드는 원본 값으로 탐색을 이어 가므로, C 반환값을 실제로 쓰는 경로는 따로 본다.
- 측정 시드 8800, cycle 1, index 110–119의 10판을 fast6 패스와 fast7(운영 설치) 패스로 각각 새 프로세스에서 돌려 기록을 비교한다(§5). fast7 패스는 함수마다 `native` 수를 기록한다(0이면 실패).
- 판정: 10판 기록 일치, 모든 함수 `native` ≥ 1이면 `G0C_PASS`.

### G1 아레나 짝 재생 (fast7g, 데스크톱, CUDA, 약 2시간)

- `V9-LITEV-1` G1과 같다. 입력은 E4-v2 아레나 200대국 3,201수(`docs/h7/h7_e4v2_arena.json`, SHA-256 확인).
- fast6 패스와 fast7g 패스(아레나 예산 경로)를 새 프로세스 풀에서 각각 돌려 수, 결정 필드, E4-v2 단계, 두 카운터를 포함한 시간 외 기록 전부를 비교한다.
- fast7g 패스의 참여 worker마다 graph 재생 수와 함수별 `native` 수를 기록한다. 하나라도 0이면 실패다.
- 판정: 불일치 0이면 `G1_PASS`.

### G2 짝 측정 (fast7g, 데스크톱, S400, 8 worker, 약 1.5시간)

- 대국: 측정 시드 8800, cycle 1, index 10–69의 60판(fast6 G2, LITEV G2와 같은 판).
- 패스 세 개, 각각 새 프로세스 풀, 같은 대국 순서, 준비 뒤 계시: (1) fast6 (2) fast6g (3) fast7g.
- 동일성: 세 패스의 60판 기록이 같아야 한다(§5). 하나라도 다르면 `G2_FAIL`이고 속도는 판정하지 않는다.
- graph를 쓰는 두 패스(fast6g, fast7g)는 참여 worker마다 graph 재생 수가 1 이상이어야 하고, fast7g는 함수별 `native` 수도 1 이상이어야 한다.
- **계시 경계 (Codex M3, LITEV G2와 같음):** 각 패스는 8 worker가 모두 준비(모델 로드, 빌드·해시·환경 검사, graph 캡처, 예열)를 마친 뒤 공통 시작 신호부터 마지막 대국 완료까지 잰다. 준비 비용은 계시에 넣지 않는다.
- **계시 안의 검사:** 매 대국 뒤의 runtime 검사(설치 상태, 별칭, 예산)는 세 패스 모두 각자의 runtime 검사를 같은 시점(대국마다 한 번)에 한다. 검사 종류와 횟수를 기록에 남긴다.
- 속도 지표 (사전 고정): **fast7g의 fast6g 대비 전체 가속비**(패스 전체 경과 시간의 비 `fast6g / fast7g`). fast6g가 지금의 운영 후보라서, fast7을 더할 가치는 이 비율로 정한다. fast7g의 fast6 대비 가속비(2배 목표)와 tree 시간 비, 판당 시간 분포도 함께 보고한다.
- 속도 판정 (사전 고정 제안, §10 결정 3):

| fast6g / fast7g | 판정 | 권고 |
|---|---|---|
| ≥ 1.15 | `SPEED_PASS` | fast7g 채택 |
| ≥ 1.05, < 1.15 | `SPEED_MARGINAL` | 유지 비용과 학습 일정으로 사용자가 판단 |
| < 1.05 | `SPEED_LOW` | 채택하지 않음 |

- 2배 목표는 판정 기준이 아니라 보고 항목이다. fast7g / fast6 실측과 함께 GPU 사용률과 value 호출당 지연을 기록해, GPU가 병목인지 본다(벤치 6b의 lite-V 상한은 8프로세스 초당 약 4,500건, 혼합 호출 벤치 기준).

**공통:** 깨끗한 트리, 도구·runtime·모델·입력 SHA-256, git 커밋, fast7g는 worker마다 캡처 직전 환경을 기록한다. 순서는 G0-a → G0-b(fast7, fast7g) → G0-c → G1 → G2이고, 게이트 사이에 runtime 소스가 바뀌면 G0-a부터 다시 돈다. 앞 게이트의 공식 기록을 다음 게이트가 확인한다. 진행 출력은 `run_chunks`와 `Progress`(AGENTS.md §1). 실행 전 활성 실행 확인과 `check_track_b_frozen.py`.

## 7. 판정과 그 뒤

- 정확성 인증과 운영 채택을 나눈다(`V9-LITEV-1` §6과 같은 표). 동일성이 통과하면 속도와 상관없이 기록을 커밋한다. 채택은 `adoption.json`(runtime hash 밖)에 규칙 또는 사용자 결정으로 남긴다.
- **증거 검사기는 저장된 판정을 믿지 않고 다시 계산한다 (Codex M3).** `tb_v3_fast7_evidence`는 각 기록의 세부 항목에서 다음을 재검산한다: 패스별 runtime과 runtime hash, 로드한 모델 SHA-256, 시드와 대국 집합, 참여 worker와 worker별 대국 수, graph 재생 수와 함수별 `native` 수, 기록 비교 결과, G2 속도 비와 판정. 앞 게이트 기록의 SHA-256 연결(G0-b가 G0-a를, G0-c가 G0-b를, G1이 G0-b(fast7g)와 G0-c를, G2가 G1을 가리킴)도 확인한다. 하나라도 맞지 않으면 실패다.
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
3. 데스크톱: G0-a 20분, G0-b 두 패스 약 1.3시간, G0-c 30분, G1 2시간, G2 1.5시간(모두 추정).
4. 결과 기록, `check_track_b_frozen.py`와 AGENTS.md §1 반영(사용자 OK), feat/v9 병합.

## 10. 사용자 결정이 필요한 것

1. 이 초안의 승인 여부.
2. 범위: **1단 전체(S1 4함수 + P4, 권고)**, 아니면 2단(ThreatSolver 재귀)까지.
3. G2 속도 판정: 지표를 fast6g 대비 fast7g로 하고 문턱 1.15 / 1.05로 할지(권고), 아니면 fast6 대비로 할지.
4. G0-b 시드 블록(8800 cycle 1, index 90–109)과 G2를 fast6g 포함 세 패스로 할지(권고).

## 11. 검토 대응 (v2, Codex 문서 검토 `cdc0daa`)

| 지적 | 대응 |
|---|---|
| M1 추정에 이식하지 않는 시간 포함 | 실제 이식 함수의 자기 시간만 센 1.288배를 기준으로 하고, 넓은 P4 묶음의 1.323배는 조건부 시나리오로 분리. fast6g 위 이득은 가설로 표시(§1.2) |
| M2 C 경로 실행 확인 | 래퍼의 입력 검사와 `native` / `handled` 계수기, `native` 0이면 실패, 하나의 설치 목록, 운영 짝 실행 G0-c, 마스크·패턴 경계 입력, `g0g` 검산, G1·G2 worker별 재생·`native` 요구(§2, §6) |
| M3 계시 경계와 증거 재검산 | 8 worker 준비 뒤 공통 시작부터 계시, 계시 안 검사 고정, 증거 검사기의 세부 재검산과 SHA 연결, fast7 단독 G1·G2는 별도 계약(§6, §7) |
