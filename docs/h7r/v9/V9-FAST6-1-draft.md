# V9-FAST6-1: TB-V3 정확 실행판 fast6 (리프 지연 확장, D8) (초안)

- 상태: **초안 (2026-12-09). 승인 전.** 구현, 실행, 기록은 아무것도 하지 않았다.
- 근거:
  - T-008 탐침 결과 (`docs/h7r/v9/V9-POST-LEARN-PLAN.md` §6.5 4번, `docs/agents/tasks/T-008-tree-probe.md`)
  - D8 설명 (`V9-POST-LEARN-PLAN.md` §6.3), T-007 보고 (`docs/h7r/v9/research/V9-SPEED-RESEARCH.md`)
  - fast5 승인과 게이트 (`docs/h6-value.md` "실행 최적화 승인", "X2-F 구현: fast5 실행판")
- 작업 파일: `docs/agents/tasks/T-009-fast6-lazy.md`

## 0. 목적과 원칙

- TB-V3 tree 수의 PUCT 탐색에서 **리프 확장을 첫 방문이 아니라 두 번째 선택 직전으로 미룬다.** 수와 루트 방문 분포는 바꾸지 않고 시간만 줄인다.
- **기대 효과 (T-008 추정, 10판, 측정 시드 8800):** tree 시간의 49.0%가 줄어든다(호출 수 기준 49.2%, 상한 73.8%). tree 수당 약 1.96배, 전체 착수 기준 약 1.92배다. 이 값은 추정이고, 판정은 §5의 G2 실측으로 한다.
- **엔진은 바꾸지 않는다.** TB-V3의 엔진 해시(`d0ef0da6…`)와 63개 파일 manifest는 그대로다. fast5처럼 새 runtime identity만 더한다.
- **동결 파일은 1바이트도 바꾸지 않는다.** `puct_value_v1.py`, `puct_v8.py`, `mcts_v8.py`, fast5 파일, `tb_v3.py`는 그대로 둔다. 새 파일이 `analysis.mcts_v8`의 이름 하나를 바꿔 끼운다(fast5와 같은 방식).
- **승격이 아니다.** `canonical.CANONICAL_RUNTIME = 'fast5'`, 웹, SER5, V9-D1은 그대로다. fast6의 용도와 범위는 §7에서 정한다.
- **D6(후보·policy 캐시)는 넣지 않는다.** 한 단계에 한 가지 정확 가속만 넣어 원인을 가르기 쉽게 한다. 캐시는 fast6 뒤 별도 단계(가칭 fast7)로 둔다(§9).

## 1. 왜 정확한가

지금 루프(`puct_value_v1.search_tree_puct_value`)는 시뮬레이션마다 다음을 한다.

1. 루트에서 `node.expanded and node.children and not state.done`인 동안 `_select`로 내려간다.
2. 끝 노드가 종국이면 결과를 역전파한다.
3. 아니면 끝 노드를 **확장**한다(`_search_candidates_v321` 후보 생성, policy prior). 그다음 리프 값(`leaf_evaluation`: 정확한 5목 판정, 아니면 value)을 구해 역전파한다.

3에서 만든 자식과 prior는 그 노드가 **다시 선택돼 아래로 내려갈 때** 처음 읽힌다. 리프 값과 역전파는 확장과 무관하다.

**fast6 루프:**
- 처음 도달한 노드(방문 0)는 확장하지 않고 리프 값만 구해 역전파한다.
- 방문이 1 이상인데 확장되지 않은 노드에 다시 도달하면, 그 자리에서 확장하고 이어서 선택해 내려간다.
- 확장은 됐는데 자식이 없는 비종국 노드는 지금 루프와 똑같이 매번 다시 확장하고 평가한다. T-008에서는 0건이었다(`inner_without_moves`). Codex는 이 경로에서 이런 노드가 생길 수 없다고 확인했다. 그래도 같은 동작을 유지한다.

**같은 결과가 나오는 이유:**
- 미뤄진 확장도 지금 루프가 확장하던 바로 그 노드에서, 같은 수순(같은 `Game` 상태, 이력 포함)으로 일어난다. 후보 생성과 CPU policy가 그 상태의 함수인 한, 만들어지는 자식, 순서, prior가 같다.
- 리프 값은 같은 상태에서 같은 순서로 불린다. 그래서 value 호출 순서, 정확 리프 수, 종국 리프 수, 흑·백 value 합(부동소수 누적 순서 포함)이 같다.
- 선택 점수는 방문 수, 값 합, prior로만 정해지므로 모든 선택이 같다.
- 루트는 지금처럼 탐색 전에 확장한다. 그래서 `stats.root_prior`와 루트 자식이 같다.

**같은 것과 다른 것:**

| 같다 | 다를 수 있다 (진단 값) |
|---|---|
| 선택한 수, 루트 자식의 (move, prior, visits, value_sum) 비트 단위 | `PUCTStats.nn_calls`(줄어든다) |
| 두 루프가 모두 만든 노드의 상태 | `prior_fallbacks`(같거나 줄어든다) |
| `value_calls`, `exact_leaves`, `terminal_leaves`, 흑·백 리프 수와 value 합 | 방문 1회로 끝난 비루트 노드의 자식(fast6은 만들지 않는다) |
| `root_prior`, 하류(V8-C, VCT2, E4-v2, V9-D)가 읽는 `v8_root_visits` | 시간 필드 |

- 하류 코드는 루트 자식의 `move`, `visits`, `mean_value`만 읽는다(`mcts_v8._root_order`, `_verify_root_choice`, `_vct2_veto`, `v9_d1.root_order`, `h7c_targets.raw_visits`). 손자 노드나 `expanded`를 읽는 곳은 없다.
- **검산식:** policy prior에서 `nn_calls(frozen) − nn_calls(fast6)`는 frozen 트리에서 '한 번 확장됐고 최종 방문이 1인 비루트 노드' 수와 같아야 한다(T-008의 `removable` 정의). G0에서 이 등식도 확인한다.
- **전제와 위험:** 후보 생성, policy, value가 호출 순서에 따라 결과가 달라지는 프로세스 전역 상태를 쓰면 위 논증이 깨진다.
  - T-008은 같은 키 `(board, to_play, last_move)`에서 policy와 후보가 다른 결과를 낸 적이 없음을 6.9만 회 호출에서 확인했다(충돌 0).
  - fast6의 정확성은 이보다 약한 전제에 기댄다. 같은 수순의 같은 상태에서 같은 결과가 나오면 된다.
  - 그래도 이 전제는 증명이 아니라 G0 / G1로 확인한다.

## 2. 새 파일

| 파일 | 내용 |
|---|---|
| `src/analysis/puct_value_lazy.py` | `search_tree_puct_value_lazy`: `search_tree_puct_value`와 같은 서명과 반환값. `puct_v8`의 `PUCTNode`, `_select`, `_expand`, `child_priors`와 `puct_value_v1`의 `backup`, `leaf_evaluation`, `PUCTValueStats`를 그대로 import한다. 루프만 §1대로 다르다. 동결 파일의 코드를 복사하지 않고 함수를 가져다 쓰므로, 같은 결과가 나올 이유가 코드에 그대로 드러난다. 진단용 `PUCTLazyStats(PUCTValueStats)`에 `deferred_expansions`(미뤄진 뒤 실제로 한 확장), `skipped_expansions`(끝까지 하지 않은 확장)를 더한다. 이 둘은 기록에 넣지 않는다 |
| `src/rt30/fast6.py` | `install()`: fast5를 설치한 뒤(`tb_v3_fast5.install`) 로드된 모든 모듈에서 `puct_value_v1.search_tree_puct_value`를 가리키는 이름을 lazy 판으로 바꾼다. 지금은 `analysis.mcts_v8.search_tree_puct_value` 하나다. `installed()`는 fast5가 설치됐고 동결 판을 가리키는 별칭이 남지 않았을 때만 참이다. `uninstall()`은 동결 판을 되돌린다. fast5는 그대로 둔다. fast5의 `_bindings` 방식을 따른다 |
| `src/analysis/tb_v3_fast6.py` | runtime identity. `NAME = 'TB-V3 Resolve/fast6'`, `FAST_MODE = 'fast6'`. `FAST6_SOURCES`가 위 두 파일을 SHA-256으로 잠근다. `runtime_hash(device)`에는 fast5 runtime hash와 그 구성 전부, 이 파일, `FAST6_SOURCES`, value 장치가 들어간다. `make_tb_v3_fast6_agent`는 fast5 factory의 검사 전부(identity, 모델, 런타임 소스, native 빌드)에 fast6 소스와 설치 검사를 더한 뒤, 같은 agent(`tb_v3_runtime._build`)를 만든다. `CERTIFICATION = {'cuda': None, 'cpu': None}`는 G1 / G2 기록으로만 채운다 |
| `scripts/fast6_g0.py` | G0-b 그림자 실행(§5) |
| `scripts/fast6_g1.py` | G1 재생(§5). `scripts/tb_v3_promotion.py`는 고치지 않는다. 끝난 승격·fast5 G1 기록을 다시 검증할 수 있어야 하므로, 그 도구의 재생과 비교 함수를 import해서 쓴다 |
| `scripts/fast6_g2.py` | G2 짝 측정(§5) |
| `tests/test_fast6.py` | G0-a 단위 시험(§5), identity와 factory의 fail-closed |

**고치는 기존 파일** (Claude만, 이 초안의 승인으로):
- `src/analysis/canonical.py`: `RUNTIMES['TB-V3']`에 `'fast6'`을 더한다. `CANONICAL_RUNTIME`은 `'fast5'` 그대로다. `factory('TB-V3', 'fast6')`가 `make_tb_v3_fast6_agent`를 가리킨다.
- `scripts/check_track_b_frozen.py`: `tb-v3 fast6 runtime` 항목을 더한다(소스 잠금, 빌드돼 있으면 설치와 바인딩까지). G1 / G2가 통과하면 그 기록을 다시 확인하는 `check_fast6_evidence`도 더한다.
- `scripts/h7_timing.py`: `restore_fast_mode`가 fast6도 되돌리게 한다(fast5 때와 같은 수정).
- `AGENTS.md` §1: fast6 파일 잠금 문단을 더한다(사용자 OK 필요, AGENTS.md 2.12).

## 3. 범위 (인증)

- 엔진: TB-V3만. V9-D1은 `v9_d1_runtime`이 fast5를 명시적으로 검사하므로 fast6에서 돌지 않는다. V9-D1용은 따로 인증한다.
- value 장치: CUDA(데스크톱). CPU와 SER5는 인증하지 않는다. fast5의 CPU 인증이 넘어오지 않았던 것과 같은 규칙이다.
- 예산: G1은 E4-v2 아레나의 예산, G2는 S400(factor 8)이다. 두 예산에서 같은 수와 기록이 나와야 인증한다.
- tree 방식: `tree_mode == 'puct_value'`만 바꾼다. 롤아웃 PUCT(`search_tree_puct`)와 V5 트리는 건드리지 않는다.

## 4. 바뀌어도 되는 기록 필드 (사전 고정)

아레나·재생 기록(`run_mcts_v8_benchmark._move_record`) 기준이다.

- **달라도 된다:** 모든 `seconds` 필드, `tree.nn_calls`, `tree.prior_fallbacks`.
- **조건:** `tree.nn_calls(fast6) ≤ tree.nn_calls(기준)`, `tree.prior_fallbacks(fast6) ≤ tree.prior_fallbacks(기준)`. 위반은 불일치로 센다.
- **그 밖의 모든 필드는 같아야 한다.** 수, route, `changed`, `v7_move`, attack / vct / root / vct2의 상태·노드·호출·표, policy 필드, `tree.prior_entropy`, `tree.prior_top`, `tree.root_q`, `value.*`, E4-v2 단계가 여기에 든다.
- self-play 기록(`h7c_selfplay.play_game`)에는 `nn_calls`가 없다. 그래서 시간 필드를 뺀 **기록 전체가 같아야 한다.** 매 수의 `visits`(루트 자식의 방문 수, 평균값은 소수 6자리)와 학습 목표 `target`도 여기에 든다. 평균값의 비트 단위 비교는 G0에서 한다.

## 5. 게이트 (G0 → G1 → G2, 앞이 통과해야 다음을 돈다)

### G0 함수 차분

- **G0-a 단위 시험 (CPU, 모델 없음, `tests/test_fast6.py`):**
  - 실제 PUCT value 루프에 결정적인 가짜 policy / value / 후보 함수를 붙인다. 무작위 국면 수백 개와 여러 시뮬레이션 수(1, 2, 7, 64, 400)에서 frozen과 lazy를 같은 입력으로 돌린다.
  - 비교 1: 선택한 수와 루트 자식의 (move, prior, visits, value_sum)이 비트 단위로 같아야 한다.
  - 비교 2: lazy가 만든 모든 노드는 frozen 트리의 같은 경로 노드와 같아야 한다. frozen에만 있는 노드는 정확히 '확장 1회, 최종 방문 1인 비루트 노드'의 자식이어야 한다.
  - 비교 3: stats는 `nn_calls`와 `prior_fallbacks`를 빼고 같아야 하고, §1의 검산식이 맞아야 한다.
  - 경계 경우: 종국 리프, 5목 정확 리프, 자식 없는 확장 노드(가짜 후보 함수로 만든다), 루트 자식 1개, 시뮬레이션 1회.
  - identity와 factory의 fail-closed: 소스 변조, 미설치, fast5 미설치, 동결 별칭 잔존.
- **G0-b 그림자 실행 (데스크톱, 실제 모델, `scripts/fast6_g0.py`):**
  - TB-V3 / fast5 agent로 `docs/h7/h7_timing_positions.json`의 국면을 E4-v2 아레나 예산과 S400 두 예산으로 둔다.
  - tree 탐색이 불릴 때마다 frozen과 lazy를 같은 인자(상태는 복사)로 둘 다 돌려 G0-a의 비교 1–3을 한다. agent에는 frozen 결과를 돌려준다.
  - 불일치 0이면 `G0_PASS`. 기록: `docs/h7r/v9/V9-FAST6-1/g0.json`(수, 비교 항목별 불일치 수, 검산식 위반 수, 국면 SHA-256).

### G1 재생 (데스크톱, CUDA, `scripts/fast6_g1.py`)

- 입력: E4-v2 아레나 200대국, 3,201수. 승격 재생과 fast5 G1이 쓴 입력과 같다(`docs/h7/h7_e4v2_arena.json`, 실행 파일은 SHA-256으로 확인).
- 대국마다 `make_tb_v3_fast6_agent`로 아레나 시드에서 agent를 만들고, 기록된 수순 위에서 자기 차례마다 수를 고르게 한다.
- 비교: 수, 결정 필드, E4-v2 단계, 그리고 §4의 규칙으로 기록 필드 전부.
- 판정: 수 불일치 0, 결정 불일치 0, 기록 불일치 0이면 `G1_PASS`. 아니면 `G1_FAIL`.
- 기록: `docs/h7r/v9/V9-FAST6-1/g1.json`. `nn_calls` 감소율은 보고만 한다.

### G2 짝 측정 (데스크톱, S400 self-play, `scripts/fast6_g2.py`)

- 대국:
  - 측정 시드 8800, game index 10–69의 60판. T-005 / T-008이 잰 0–9번과 겹치지 않는다. 8800은 처리량 측정 전용 시드이고 학습 데이터가 되지 않는다(`h7c_selfplay.check_seeds`).
  - 대국 생성은 self-play 생성기(`h7c_selfplay.play_game`)를 그대로 쓴다. 모델은 canonical 4개(`tb_v3.MODELS`)다.
- 실행: fast5 패스, 그다음 fast6 패스를 각각 새 프로세스 풀에서 돈다. worker 수는 6(ACTOR-1과 같음)이고 대국 순서는 같다. 준비 뒤 계시는 T-001 / T-005 방식을 따른다.
- **동일성:** 60판 모두 시간 필드를 뺀 기록이 fast5와 같아야 한다(§4). 하나라도 다르면 `G2_FAIL`(동일성)이고 속도는 판정하지 않는다.
- **속도 기준 (사전 고정):** tree 수 시간 합의 비 `fast6 / fast5 ≤ 0.80`이면 `G2_PASS`.
  - 추정치 0.51에 추정 오차와 다중 worker 경합 여유를 둔 값이다. 20% 미만 단축이면 새 runtime을 유지하는 부담이 이득보다 크다고 본다.
  - 보고: 전체 착수 시간의 비, route별 시간, 수당 시간 분포(중앙값, p90, 최대), 대국 / 시간.
- 기록: `docs/h7r/v9/V9-FAST6-1/g2.json`.

**모든 게이트 공통:**
- 공식 실행에는 깨끗한 트리가 필요하다(`--allow-dirty`는 연습용 `NOT_OFFICIAL`).
- 결과 파일에 도구 SHA-256, runtime hash, 모델 SHA-256, 입력 SHA-256을 넣는다.
- 진행 출력은 `run_chunks`와 `Progress`를 쓴다(AGENTS.md §1).
- 실행 전 활성 실행 확인(AGENTS.md 2.2)과 `check_track_b_frozen.py`를 거친다.

**비용 (계획용):**
- G0-b: 약 30분.
- G1: fast5 G1과 같은 재생에 fast6 속도. 1시간 안팎으로 본다.
- G2: fast5 패스 약 20분, fast6 패스 약 12분이다. T-008의 단일 worker 수당 시간과 R1의 6 worker 경합 1.65배로 잡았다.

## 6. 판정과 그 뒤

- **G0 / G1 / G2 모두 PASS:** `tb_v3_fast6.CERTIFICATION['cuda']`에 G1 / G2 기록을 적는다. 그러면 fast6은 'TB-V3 / fast6 / CUDA 인증' 실행판이 된다.
  - `canonical.CANONICAL_RUNTIME`은 바꾸지 않는다.
  - fast6을 실제로 쓰는 범위는 §7 ②의 결정을 따른다.
- **G0 또는 G1 FAIL:** 채택하지 않는다. 불일치 국면에서 원인(전역 상태, 부동소수 순서, 경계 경우)을 찾는다. 고친 구현은 새 소스 SHA로 G0부터 다시 돈다.
- **G2 FAIL (속도):** 동일성이 맞아도 채택하지 않는다. 결과는 D6 / 후보 생성기 가속 설계의 자료로 쓴다.
- **되돌릴 곳:** fast5(현재 canonical runtime)와 fast4. 이 단계는 그 둘을 바꾸지 않는다.

## 7. 결정이 필요한 항목

1. **이름과 범위:** runtime 이름 `fast6`, 엔진 TB-V3만, CUDA만(§3). V9-D1 / CPU / SER5는 범위 밖이다.
2. **인증 뒤 사용 범위:** 다음 둘 중 하나를 고른다.
   - (가) 권고: self-play와 학습 실험 도구에서만 쓴다. 웹, 벤치마크, `analysis.canonical`은 fast5에 둔다.
     - 기존 h7c 도구는 `RUNTIME = 'fast5'`로 고정돼 있고, 끝난 계약이 그 소스를 SHA로 잡고 있다.
     - 그래서 fast6을 self-play에 쓰는 일은 새 학습 계약(가칭 `LEARN-SCALE-1`)이 runtime으로 `fast6`을 명시해서 한다.
     - 그 계약의 후보 모델 factory(`tb_v3_net`)와 fast6의 조합은 그 계약 안에서 짝 측정(fast5 대 fast6 기록 동일)을 한 번 더 한다.
   - (나) canonical runtime 승격까지 이 단계에서 한다. 그러면 SER5 / CPU 인증이 필요해 범위가 커진다. 권하지 않는다.
3. **G2 속도 기준:** `fast6 / fast5 ≤ 0.80`(tree 수 시간). 다른 값을 원하면 실행 전에 정한다.
4. **G2 대국 수와 시드:** 측정 시드 8800, index 10–69의 60판.
5. **D6 분리:** 캐시는 fast7로 따로 한다(§9). fast6에 같이 넣지 않는다.
6. **AGENTS.md / canonical.py 수정:** §2의 "고치는 기존 파일" 목록을 승인한다.

## 8. 리뷰와 순서

1. 사용자 승인(이 초안 §7). 승인 기록은 이 파일 상태 줄과 T-009 Log에 적는다.
2. Claude가 `agent/claude/T-009-fast6-lazy`에서 구현한다. 그다음 G0-a 시험과 ruff를 돌린다.
3. Codex 리뷰 과제를 연다. 가장 중요하게 볼 곳:
   - lazy 루프의 경계 경우(자식 없는 확장 노드, 루트)
   - `install`의 별칭 처리
   - G1 비교에서 허용 필드가 정확히 §4뿐인지
   - G2의 동일성 검사가 속도 판정보다 먼저 오는지
4. PASS와 사용자 OK, 활성 실행 없음을 확인한 뒤 `feat/v9`에 병합한다.
5. 사용자가 데스크톱에서 G0-b → G1 → G2를 돌린다(명령은 구현 뒤 이 문서 §10에 적는다).
6. Claude가 기록을 확인하고 결과 절을 쓴다.

## 9. 다음 단계 (이 초안의 범위 밖, 참고)

- **fast7 = fast6 + 후보·policy 공동 캐시 (D6):**
  - T-008 추정으로 D8 + 대국 범위 캐시는 52.6%다(policy만 캐시할 때). 후보까지 캐시하면 약 59%로 추정하지만, D8 뒤 후보 캐시 적중률은 아직 재지 않았다.
  - fast6 G2 뒤 fast6 위에서 다시 재고 따로 초안을 낸다.
  - 대국 범위 캐시는 두 agent가 같은 모델과 같은 후보 설정을 쓸 때만 정확하다. 그래서 키에 모델 식별자와 `(limit, radius)`를 넣는다.
- **후보 생성기 가속:** fast6 뒤 남는 tree 시간의 약 31%(추정)다. native 이식 후보다.

## 10. 구현 기록

(승인 뒤 작성)
