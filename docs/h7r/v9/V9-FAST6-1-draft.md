# V9-FAST6-1: TB-V3 정확 실행판 fast6 (리프 지연 확장 + 후보 생성 C 이식) (초안)

- 상태: **초안 v2 (2026-12-09). 승인 전.** 구현, 실행, 기록은 아무것도 하지 않았다.
  - v1(같은 날): D8 지연 확장만 넣은 안.
  - v2: 사용자 결정 "(가)"로 후보 생성 C 이식을 같은 단계에 묶었다. T-007 보고서의 권고 중 D6는 다음 단계로 남긴다.
- 근거:
  - T-008 탐침 결과 (`docs/h7r/v9/V9-POST-LEARN-PLAN.md` §6.5 4번, `docs/agents/tasks/T-008-tree-probe.md`)
  - T-007 보고서 (`docs/h7r/v9/research/V9-SPEED-RESEARCH.md` 방안 1-1, 1-2, §6 1단계)
  - fast5 승인과 게이트 (`docs/h6-value.md` "실행 최적화 승인", "X2-F 구현: fast5 실행판")
- 작업 파일: `docs/agents/tasks/T-009-fast6-lazy.md`

## 0. 목적과 원칙

TB-V3 tree 수의 PUCT 탐색에서 두 가지를 바꾼다. 수와 루트 방문 분포는 바꾸지 않고 시간만 줄인다.

| 부분 | 내용 | 줄이는 것 |
|---|---|---|
| **L (지연 확장, D8)** | 리프 확장을 첫 방문이 아니라 두 번째 선택 직전으로 미룬다 | 방문 1회로 끝나는 노드(비루트 확장의 66.8%)의 후보 생성과 policy 계산 |
| **C (후보 생성 C 이식)** | `search.mcts_v321._search_candidates_v321`을 같은 결과를 내는 C 함수로 바꿔 끼운다 | 남은 후보 생성의 거의 전부 |

**기대 효과 (추정, 판정은 §5의 G2 실측):**

| 구성 | tree 시간 남는 몫 | tree 수 배율 | 근거 |
|---|---:|---:|---|
| fast5 | 100% | 1.00× | T-008 분할: 후보 45.9 / policy 27.9 / 솔버 13.4 / value 10.8 / 나머지 2.1 |
| L만 | 51.0% | 1.96× | T-008 `estimates.tree.lazy_expansion` 49.0% |
| C만 | 약 55% | 약 1.8× | 후보 생성이 C에서 Python의 약 1%가 된다고 가정(T-007 추정 7.4ms → 30–80μs) |
| **L + C (fast6)** | **약 36%** | **약 2.8×** | L 뒤 남는 후보 15.7%p의 거의 전부. C가 10배만 빨라도 약 2.7× |

전체 착수 기준(tree 밖 경로 포함)으로는 약 2.7배다.

**원칙:**
- **엔진은 바꾸지 않는다.** TB-V3의 엔진 해시(`d0ef0da6…`)와 63개 파일 manifest는 그대로다. fast5처럼 새 runtime identity만 더한다.
- **동결 파일은 1바이트도 바꾸지 않는다.** `puct_value_v1.py`, `puct_v8.py`, `mcts_v8.py`, `search/mcts*.py`, `rt30/native/*`, fast5 파일, `tb_v3.py`가 여기에 든다. 새 파일이 로드된 모듈의 이름 두 개를 바꿔 끼운다(fast5와 같은 방식).
- **승격이 아니다.** `canonical.CANONICAL_RUNTIME = 'fast5'`, 웹, SER5, V9-D1은 그대로다. fast6의 용도와 범위는 §7에서 정한다.
- **두 부분은 따로 켤 수 있게 만든다(진단 전용).** 인증 대상인 실행판 `fast6`은 둘 다 켠 것 하나뿐이다. 따로 켜는 것은 G0 / G2 진단에서 원인을 가르고 몫을 재는 데만 쓴다.
- **D6(후보·policy 캐시), `policy_head` 단독 호출, `legal_mask` 공유는 넣지 않는다.** 다음 단계(가칭 fast7)로 둔다(§9).

## 1. 왜 정확한가

### 1.1 L: 지연 확장

지금 루프(`puct_value_v1.search_tree_puct_value`)는 시뮬레이션마다 다음을 한다.

1. 루트에서 `node.expanded and node.children and not state.done`인 동안 `_select`로 내려간다.
2. 끝 노드가 종국이면 결과를 역전파한다.
3. 아니면 끝 노드를 **확장**한다(후보 생성 + policy prior). 그다음 리프 값(`leaf_evaluation`: 정확한 5목 판정, 아니면 value)을 구해 역전파한다.

3에서 만든 자식과 prior는 그 노드가 **다시 선택돼 아래로 내려갈 때** 처음 읽힌다. 리프 값과 역전파는 확장과 무관하다.

**L 루프:**
- 처음 도달한 노드(방문 0)는 확장하지 않고 리프 값만 구해 역전파한다.
- 방문이 1 이상인데 확장되지 않은 노드에 다시 도달하면, 그 자리에서 확장하고 이어서 선택해 내려간다.
- 확장은 됐는데 자식이 없는 비종국 노드는 지금 루프와 똑같이 매번 다시 확장하고 평가한다. T-008에서는 0건이었고, Codex는 이 경로에서 이런 노드가 생길 수 없다고 확인했다. 그래도 같은 동작을 유지한다.

**같은 결과가 나오는 이유:**
- 미뤄진 확장도 지금 루프가 확장하던 바로 그 노드에서, 같은 수순(같은 `Game` 상태, 이력 포함)으로 일어난다. 후보 생성과 CPU policy가 그 상태의 함수인 한, 만들어지는 자식, 순서, prior가 같다.
- 리프 값은 같은 상태에서 같은 순서로 불린다. 그래서 value 호출 순서, 정확 리프 수, 종국 리프 수, 흑·백 value 합(부동소수 누적 순서 포함)이 같다.
- 선택 점수는 방문 수, 값 합, prior로만 정해지므로 모든 선택이 같다.
- 루트는 지금처럼 탐색 전에 확장한다. 그래서 `stats.root_prior`와 루트 자식이 같다.
- 하류 코드는 루트 자식의 `move`, `visits`, `mean_value`만 읽는다(`mcts_v8._root_order`, `_verify_root_choice`, `_vct2_veto`, `v9_d1.root_order`, `h7c_targets.raw_visits`). 손자 노드나 `expanded`를 읽는 곳은 없다.
- **검산식:** policy prior에서 `nn_calls(frozen) − nn_calls(L)`는 frozen 트리에서 '한 번 확장됐고 최종 방문이 1인 비루트 노드' 수와 같아야 한다(T-008의 `removable` 정의).

### 1.2 C: 후보 생성 C 이식

`_search_candidates_v321(game, limit, radius)`가 하는 일은 다음과 같다. 모두 정수 연산이고 부동소수는 없다.

1. **지역 후보:** 돌이 있는 칸에서 Chebyshev 거리 `radius` 안의 빈칸을 모은다(`mcts_v3._neighborhood_pool`).
2. **1차 정렬:** `_move_score` 키 `(−점수, 중앙 거리, row, col)`로 정렬한다. 점수는 거리 1 / 2의 돌에 둘 차례 기준 6/5, 2/1점이다(`mcts._LOCAL_SCORE_CELLS`).
3. **합법 검사:** 순서대로 둘 차례에 합법인지 본다. 흑은 금수 판정을 하고, 백은 빈칸이면 합법이다. 합법인 수를 `max(2·limit, limit)`개까지 모은다.
   - 모자라면 `game.legal_moves()`에서 채운다. 이것이 대체 경로다.
4. **2차 정렬:** 각 수의 키 `(−우선 점수, *_move_score)`로 정렬해 앞 `limit`개를 돌려준다.
   - 우선 점수(`_v321_priority_score`)는 자기와 상대의 패턴 특징(`_fast_pattern_features_for_move`: 즉시 승, 최대 연속, 4 방향 수, 열린 3 방향 수, 4-3)과 지역 성분(`mcts_v32._local_components`)에 색별 가중치를 곱한 정수다.

**C가 같은 결과를 내는 이유와 조건:**
- **완전한 순서:** 두 정렬 키 모두 끝에 `(row, col)`이 있어 같은 키가 둘일 수 없다. 그래서 정렬 알고리즘이나 Python `set`의 순회 순서(1의 `list(pool)`)와 관계없이 결과 목록이 하나로 정해진다.
- **금수 판정:** fast4 / fast5가 이미 쓰는 동결 `rt30/native/forbidden.c`를 `#include`한다(`vcf_core.c`와 같은 방식). fast4 G0에서 `forbidden_reason(...) is not None`과 같다고 확인된 분류기다.
- **패턴 함수:** `_run_info`, `_fast_winning_extensions_in_direction`, `_fast_open_three_in_direction`, `_black_overline_at`, `_is_winning_run`, `run_length`를 줄 단위로 옮긴다. 판을 잠시 바꿨다 되돌리는 Python 방식은 C에서 판 복사본 위에서 한다.
  - fast2 이후에는 `_fast_winning_extensions_in_direction`이 `rt30.fast_extensions`의 '두 칸 규칙' 판으로 바뀌어 있다. 그 판은 원본과 같은 집합을 돌려주므로 기준은 원본이다. G0는 원본과 fast5에 묶인 판 둘 다와 비교한다.
- **대체 경로와 예외 입력은 Python 원본이 맡는다:**
  - C는 지역 합법 후보가 `max(2·limit, limit)`개에 못 미치면 '대체 필요'를 돌려주고, 감싸는 Python 함수가 동결 원본을 그대로 부른다. T-008에서 tree 경로 33회였다.
  - 종국, 초기 국면(`game._is_initial_position()`), 돌 없는 판, `limit < 1`, `radius < 0`, 15×15가 아닌 판, 정수가 아닌 인자도 모두 원본으로 넘긴다. 그래서 C가 다루는 영역 밖의 동작은 원래 코드 그대로다.
- **상태 의존:** 함수는 판, 둘 차례, `done`, 초기 국면 여부만 읽는다. 이력의 나머지와 전역 상태는 읽지 않는다. C 함수에는 전역 캐시를 두지 않는다. `_LOCAL_SCORE_CELLS`, `_CENTER_DISTANCE` 같은 표는 컴파일 시 상수로 두고, 시험에서 Python 표와 비교한다.
- **바꿔 끼우는 범위:** fast5처럼 로드된 모든 모듈에서 동결 `_search_candidates_v321`을 가리키는 이름을 C 판으로 바꾼다. 대상은 `search.mcts_v321`, `search.mcts_v5`, `analysis.puct_v8`, `analysis.puct_value_v1`, `analysis.mcts_v8`, 새 lazy 모듈이다. T-008에서 TB-V3의 후보 호출은 모두 tree 안이었다. 다른 경로(V5 트리, rollout)도 같은 결과를 받으므로 범위를 좁힐 이유가 없다.

### 1.3 같은 것과 다른 것

| 같다 | 다를 수 있다 (진단 값) |
|---|---|
| 선택한 수, 루트 자식의 (move, prior, visits, value_sum) 비트 단위 | `PUCTStats.nn_calls`(L로 줄어든다) |
| 두 루프가 모두 만든 노드의 상태 | `prior_fallbacks`(같거나 줄어든다) |
| 모든 후보 목록(내용과 순서) | 방문 1회로 끝난 비루트 노드의 자식(L은 만들지 않는다) |
| `value_calls`, `exact_leaves`, `terminal_leaves`, 흑·백 리프 수와 value 합 | 저수준 Python 함수 호출 수(`legal_moves`, 금수 판정 등) |
| `root_prior`, 하류(V8-C, VCT2, E4-v2, V9-D)가 읽는 `v8_root_visits` | 시간 필드 |

**전제와 위험:**
- L은 후보 생성, policy, value가 호출 순서에 따라 결과가 달라지는 프로세스 전역 상태를 쓰지 않는다는 전제에 기댄다.
  - T-008에서 같은 키 `(board, to_play, last_move)`에 대해 policy와 후보가 다른 결과를 낸 적이 6.9만 회 호출에서 한 번도 없었다(충돌 0).
- C의 위험은 옮기는 과정의 실수다(경계 칸, 흑 장목, 상대가 흑일 때의 금수 처리, 대체 경로의 경계).
- 둘 다 증명이 아니라 G0 / G1로 확인한다.

## 2. 새 파일

| 파일 | 내용 |
|---|---|
| `src/analysis/puct_value_lazy.py` | `search_tree_puct_value_lazy`: `search_tree_puct_value`와 같은 서명과 반환값. `puct_v8`의 `PUCTNode`, `_select`, `_expand`, `child_priors`와 `puct_value_v1`의 `backup`, `leaf_evaluation`, `PUCTValueStats`를 그대로 import한다. 루프만 §1.1대로 다르다. 후보 함수는 `search.mcts_v321`에서 이름으로 가져와 C 판으로 바꿔 끼울 수 있게 한다. 진단용 `PUCTLazyStats(PUCTValueStats)`에 `deferred_expansions`, `skipped_expansions`를 더하되, 기록에는 넣지 않는다 |
| `src/rt30/treecore/tree_core.c` | 후보 생성 C 판. `#include "../native/forbidden.c"`. Python에 내놓는 함수는 둘이다. `candidates(board, to_play, limit, radius)`는 후보 목록(튜플 list) 또는 대체 필요(`None`)를 돌려준다. `move_keys(board, to_play, moves)`는 G0 진단용으로 각 수의 1차 / 2차 정렬 키를 돌려준다. 전역 가변 상태는 두지 않는다 |
| `src/rt30/treecore/build.py`, `__init__.py` | `rt30.vcfcore.build`와 같은 규칙(같은 컴파일러 탐색, `-O2 -shared -fPIC`, `build_info.json`에 두 소스 SHA-256, `--if-stale`). `rt30/native`, `rt30/vcfcore`의 빌드와 기록은 건드리지 않는다 |
| `src/rt30/fast6.py` | `search_candidates(game, limit, radius)`는 §1.2의 감싸는 함수다(예외 입력과 대체 필요는 동결 원본으로). `install(parts=('lazy', 'candidates'))`는 fast5를 설치한 뒤(`tb_v3_fast5.install`) 고른 부분의 이름을 바꿔 끼운다. lazy는 `analysis.mcts_v8.search_tree_puct_value`, candidates는 동결 `_search_candidates_v321`의 모든 별칭이다. `installed()`는 두 부분이 모두 켜졌고 동결 별칭이 남지 않았을 때만 참이다. `installed_parts()`는 진단용이다. `uninstall()`은 동결 판을 되돌리고 fast5는 그대로 둔다. 빌드가 없거나 낡았으면 실패한다(조용한 대체 없음) |
| `src/analysis/tb_v3_fast6.py` | runtime identity. `NAME = 'TB-V3 Resolve/fast6'`, `FAST_MODE = 'fast6'`, `PARTS = ('lazy', 'candidates')`. `FAST6_SOURCES`가 `puct_value_lazy.py`, `rt30/fast6.py`, `tree_core.c`, `forbidden.c`, `treecore/build.py`, `treecore/__init__.py`를 SHA-256으로 잠근다. `runtime_hash(device)`에는 fast5 runtime hash와 그 구성 전부, 이 파일, `FAST6_SOURCES`, value 장치가 들어간다. `make_tb_v3_fast6_agent`는 fast5 factory의 검사 전부에 fast6 소스, tree core 빌드, 두 부분 설치 검사를 더한 뒤 같은 agent(`tb_v3_runtime._build`)를 만든다. 한 부분만 켜진 프로세스에서는 거부한다. `CERTIFICATION = {'cuda': None, 'cpu': None}`는 G1 / G2 기록으로만 채운다 |
| `scripts/fast6_g0.py` | G0-b 그림자 실행, G0-c 후보 차분(§5) |
| `scripts/fast6_g1.py` | G1 재생(§5). `scripts/tb_v3_promotion.py`는 고치지 않는다. 끝난 승격과 fast5 G1 기록을 다시 검증할 수 있어야 하므로, 그 도구의 재생과 비교 함수를 import해서 쓴다 |
| `scripts/fast6_g2.py` | G2 짝 측정(§5) |
| `tests/test_fast6.py` | G0-a 단위 시험(§5), identity와 factory의 fail-closed |

**고치는 기존 파일** (Claude만, 이 초안의 승인으로):
- `src/analysis/canonical.py`: `RUNTIMES['TB-V3']`에 `'fast6'`을 더한다. `CANONICAL_RUNTIME`은 `'fast5'` 그대로다.
- `scripts/check_track_b_frozen.py`: `tb-v3 fast6 runtime` 항목(소스 잠금, 빌드돼 있으면 설치와 바인딩까지)을 더한다. G1 / G2가 통과하면 그 기록을 다시 확인하는 `check_fast6_evidence`도 더한다.
- `scripts/h7_timing.py`: `restore_fast_mode`가 fast6도 되돌리게 한다(fast5 때와 같은 수정).
- `.gitignore`: tree core 빌드 산출물(`src/rt30/treecore/_tree_core*`, `build_info.json`). vcfcore와 같은 규칙이다.
- `AGENTS.md` §1: fast6 파일 잠금 문단을 더한다(사용자 OK 필요, AGENTS.md 2.12).

## 3. 범위 (인증)

- 엔진: TB-V3만. V9-D1은 `v9_d1_runtime`이 fast5를 명시적으로 검사하므로 fast6에서 돌지 않는다. V9-D1용은 따로 인증한다.
- value 장치: CUDA(데스크톱). CPU와 SER5는 인증하지 않는다. fast5의 CPU 인증이 넘어오지 않았던 것과 같은 규칙이다. `treecore/build.py`는 vcfcore처럼 Windows에서도 빌드되게 쓰지만, SER5 빌드와 측정은 이 단계에 없다.
- 예산: G1은 E4-v2 아레나의 예산, G2는 S400(factor 8)이다. 두 예산에서 같은 수와 기록이 나와야 인증한다.
- L은 `tree_mode == 'puct_value'`만 바꾼다. C는 후보 함수를 부르는 모든 경로에 적용되지만 결과가 같다(§1.2).

## 4. 바뀌어도 되는 기록 필드 (사전 고정)

아레나·재생 기록(`run_mcts_v8_benchmark._move_record`) 기준이다.

- **달라도 된다:** 모든 `seconds` 필드, `tree.nn_calls`, `tree.prior_fallbacks`.
- **조건:** `tree.nn_calls(fast6) ≤ tree.nn_calls(기준)`, `tree.prior_fallbacks(fast6) ≤ tree.prior_fallbacks(기준)`. 위반은 불일치로 센다.
- **그 밖의 모든 필드는 같아야 한다.** 수, route, `changed`, `v7_move`, attack / vct / root / vct2의 상태·노드·호출·표, policy 필드, `tree.prior_entropy`, `tree.prior_top`, `tree.root_q`, `value.*`, E4-v2 단계가 여기에 든다.
- C는 기록 필드를 하나도 바꾸지 않는다. 후보 목록이 같으면 그 뒤의 모든 계산이 같기 때문이다.
- self-play 기록(`h7c_selfplay.play_game`)에는 `nn_calls`가 없다. 그래서 시간 필드를 뺀 **기록 전체가 같아야 한다.** 매 수의 `visits`(루트 자식의 방문 수, 평균값은 소수 6자리)와 학습 목표 `target`도 여기에 든다. 평균값의 비트 단위 비교는 G0에서 한다.

## 5. 게이트 (G0 → G1 → G2, 앞이 통과해야 다음을 돈다)

### G0 함수 차분

**G0-a 단위 시험 (CPU, 모델 없음, `tests/test_fast6.py`)**
- L:
  - 실제 PUCT value 루프에 결정적인 가짜 policy / value / 후보 함수를 붙인다. 무작위 국면 수백 개와 여러 시뮬레이션 수(1, 2, 7, 64, 400)에서 frozen과 L을 같은 입력으로 돌린다.
  - 비교 1: 선택한 수와 루트 자식의 (move, prior, visits, value_sum)이 비트 단위로 같아야 한다.
  - 비교 2: L이 만든 모든 노드는 frozen 트리의 같은 경로 노드와 같아야 한다. frozen에만 있는 노드는 정확히 '확장 1회, 최종 방문 1인 비루트 노드'의 자식이어야 한다.
  - 비교 3: stats는 `nn_calls`와 `prior_fallbacks`를 빼고 같아야 하고, §1.1의 검산식이 맞아야 한다.
  - 경계 경우: 종국 리프, 5목 정확 리프, 자식 없는 확장 노드(가짜 후보 함수로 만든다), 루트 자식 1개, 시뮬레이션 1회.
- C:
  - 무작위 국면 수천 개(흑·백 차례, 돌 수 5–150, 금수가 많은 흑 국면 포함)에서 `fast6.search_candidates`와 동결 원본(fast 모드 off)의 결과 목록이 같아야 한다.
  - 엔진 값(`limit=20`, `radius=2`) 외에 `limit` 1–40, `radius` 0–3에서도 비교한다.
  - `move_keys`가 원본의 `_move_score`, `_v321_priority_score`와 수마다 같아야 한다.
  - 대체 경로를 일부러 만드는 국면(거의 꽉 찬 판, 금수투성이 흑)과 예외 입력에서 원본과 같아야 한다.
  - C의 상수 표가 Python 표와 같아야 한다.
- 공통 fail-closed: 소스 변조, 미빌드 / 낡은 빌드, 미설치, 한 부분만 설치, fast5 미설치, 동결 별칭 잔존에서 factory가 거부해야 한다.

**G0-b 그림자 실행 (데스크톱, 실제 모델, `scripts/fast6_g0.py shadow`)**
- TB-V3 / fast5 agent로 `docs/h7/h7_timing_positions.json`의 국면을 E4-v2 아레나 예산과 S400 두 예산으로 둔다.
- tree 탐색이 불릴 때마다 frozen 루프(Python 후보)와 fast6 루프(L + C)를 같은 인자(상태는 복사)로 둘 다 돌려 G0-a의 비교 1–3을 한다. agent에는 frozen 결과를 돌려준다.
- 같은 실행에서 frozen 루프가 부른 모든 후보 호출의 국면을 C로도 계산해 목록을 비교한다. 이 국면들은 G0-c 입력 파일로도 남긴다(국면만, 학습 데이터 아님).
- 판정: 불일치 0이면 `G0B_PASS`.
- 기록: `docs/h7r/v9/V9-FAST6-1/g0_shadow.json`(수, 비교 항목별 불일치 수, 검산식 위반 수, 국면 SHA-256).

**G0-c 후보 차분 (CPU, 모델 없음, `scripts/fast6_g0.py candidates`)**
- 입력:
  - 무작위 국면 20만 개(고정 시드, 무작위 대국에서 뽑고 흑·백 차례와 돌 수를 고르게)
  - corpus 국면(`docs/h7/h7_timing_positions.json`, `docs/h7/h7_e4v2_costtest_positions.json`)
  - G0-b가 남긴 실제 tree 확장 국면 전부
- 국면마다 C, 동결 원본(fast off), fast5에 묶인 Python 판 셋의 목록이 같아야 한다. 엔진 값에서 비교하고, 무작위 국면의 10%는 다른 `limit` / `radius`에서도 비교한다.
- 판정: 불일치 0이면 `G0C_PASS`. 대체 경로 국면 수와 예외 입력 수도 보고한다.
- 기록: `docs/h7r/v9/V9-FAST6-1/g0_candidates.json`.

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
- 실행: 패스마다 새 프로세스 풀, worker 6(ACTOR-1과 같음), 같은 대국 순서, 준비 뒤 계시(T-001 / T-005 방식).
  1. fast5 (기준)
  2. **fast6 (L + C, 판정 대상)**
  3. 진단: L만
  4. 진단: C만
- **동일성:** 네 패스 모두 60판의 시간 필드를 뺀 기록이 fast5와 같아야 한다(§4). 하나라도 다르면 `G2_FAIL`(동일성)이고 속도는 판정하지 않는다.
- **속도 기준 (사전 고정):** tree 수 시간 합의 비 `fast6 / fast5 ≤ 0.60`이면 `G2_PASS`.
  - 추정치 0.36에 추정 오차와 다중 worker 경합 여유를 둔 값이다.
  - 0.60을 넘으면 두 부분 중 하나가 기대만큼 듣지 않는다는 뜻이다. 그때는 진단 패스로 원인을 본다.
  - 보고: 전체 착수 시간의 비, route별 시간, 수당 시간 분포(중앙값, p90, 최대), 대국 / 시간, 진단 패스 두 개의 비(부분별 몫).
- 기록: `docs/h7r/v9/V9-FAST6-1/g2.json`.

**모든 게이트 공통:**
- 공식 실행에는 깨끗한 트리가 필요하다(`--allow-dirty`는 연습용 `NOT_OFFICIAL`).
- 결과 파일에 도구 SHA-256, runtime hash, tree core 빌드 기록, 모델 SHA-256, 입력 SHA-256을 넣는다.
- 진행 출력은 `run_chunks`와 `Progress`를 쓴다(AGENTS.md §1).
- 실행 전 활성 실행 확인(AGENTS.md 2.2)과 `check_track_b_frozen.py`를 거친다.
- tree core 빌드: `(cd src && python -m rt30.treecore.build --if-stale)`.

**비용 (계획용):**
- 구현: L 1–2일, C 3–5일, 게이트 도구 2일, 합계 약 1–1.5주. 그 뒤 Codex 리뷰.
- 데스크톱:
  - G0-b 약 30분
  - G0-c 약 1시간(Python 원본이 국면당 5–8ms × 두 판)
  - G1 1시간 안팎
  - G2 약 50분(fast5 20분, fast6 8분, 진단 둘 12분씩)

## 6. 판정과 그 뒤

- **G0 / G1 / G2 모두 PASS:** `tb_v3_fast6.CERTIFICATION['cuda']`에 G1 / G2 기록을 적는다. 그러면 fast6은 'TB-V3 / fast6 / CUDA 인증' 실행판이 된다.
  - `canonical.CANONICAL_RUNTIME`은 바꾸지 않는다.
  - fast6을 실제로 쓰는 범위는 §7 ②의 결정을 따른다.
- **G0 또는 G1 FAIL:** 채택하지 않는다. 진단 설치(L만 / C만)로 어느 부분인지 가른 뒤 원인(전역 상태, 옮김 실수, 경계 경우)을 찾는다. 고친 구현은 새 소스 SHA로 G0부터 다시 돈다.
- **G2 FAIL (동일성):** G0 / G1이 놓친 경로가 있다는 뜻이다. 원인을 찾을 때까지 채택하지 않는다.
- **G2 FAIL (속도):** 채택하지 않는다. 진단 패스 결과로 한 부분만 쓰는 안을 새 초안으로 다시 낸다. 판정 기준은 사후에 바꾸지 않는다.
- **되돌릴 곳:** fast5(현재 canonical runtime)와 fast4. 이 단계는 그 둘을 바꾸지 않는다.

## 7. 결정이 필요한 항목

1. ~~fast6 범위~~ **결정됨 (2026-12-09, 사용자 "(가)"):** L + C. D6는 다음 단계다.
2. **이름과 인증 범위:** runtime 이름 `fast6`, 엔진 TB-V3만, CUDA만(§3). V9-D1 / CPU / SER5는 범위 밖이다. 권고는 이대로 두는 것이고, 필요할 때 따로 인증한다.
3. **인증 뒤 사용 범위:** 다음 둘 중 하나를 고른다.
   - (가) 권고: self-play와 학습 실험 도구에서만 쓴다. 웹, 벤치마크, `analysis.canonical`은 fast5에 둔다.
     - 기존 h7c 도구는 `RUNTIME = 'fast5'`로 고정돼 있고, 끝난 계약이 그 소스를 SHA로 잡고 있다.
     - 그래서 실제 투입은 새 학습 계약(가칭 `LEARN-SCALE-1`)이 runtime으로 `fast6`을 명시해서 한다.
     - 그 계약의 후보 모델 factory(`tb_v3_net`)와 fast6의 조합은 그 계약 안에서 짝 측정(fast5 대 fast6 기록 동일)을 한 번 더 한다.
   - (나) canonical runtime 승격까지 이 단계에서 한다. 그러면 SER5 / CPU 인증이 필요해 범위가 커진다. 권하지 않는다.
4. **G2 속도 기준:** `fast6 / fast5 ≤ 0.60`(tree 수 시간). 다른 값을 원하면 실행 전에 정한다.
5. **G2 대국 수와 시드:** 측정 시드 8800, index 10–69의 60판, 패스 넷(진단 둘 포함).
6. **G0-c 규모:** 무작위 국면 20만 개, corpus, G0-b 국면.
7. **고칠 기존 파일:** §2의 "고치는 기존 파일" 목록을 승인한다.

## 8. 리뷰와 순서

1. 사용자 승인(이 초안 §7). 승인 기록은 이 파일 상태 줄과 T-009 Log에 적는다.
2. Claude가 `agent/claude/T-009-fast6-lazy`에서 구현한다. 순서는 L → C → 게이트 도구이고, 각 단계마다 G0-a 시험과 ruff를 돌린다.
3. Codex 리뷰 과제를 연다. 가장 중요하게 볼 곳:
   - L 루프의 경계 경우(자식 없는 확장 노드, 루트)
   - C 이식의 줄 단위 대응: 흑 장목, 상대가 흑일 때의 금수 처리, 방향과 경계, 대체 경로의 개수 조건
   - 감싸는 함수가 예외 입력을 모두 원본으로 넘기는지
   - `install`의 별칭 처리와 한 부분만 켜진 프로세스의 거부
   - G1 비교에서 허용 필드가 정확히 §4뿐인지
   - G2의 동일성 검사가 속도 판정보다 먼저 오는지
4. PASS와 사용자 OK, 활성 실행 없음을 확인한 뒤 `feat/v9`에 병합한다.
5. 사용자가 데스크톱에서 G0-c → G0-b → G1 → G2를 돌린다. G0-c는 모델이 없어 먼저 돌 수 있다. 명령은 구현 뒤 이 문서 §10에 적는다.
6. Claude가 기록을 확인하고 결과 절을 쓴다.

## 9. 다음 단계 (이 초안의 범위 밖, 참고)

fast6 뒤 남는 tree 시간(약 36%)의 추정 구성은 솔버·안전 13.4%p, value 10.8%p, policy 9.1%p, 나머지 2.1%p다.

- **fast7 = fast6 + policy 쪽 A급 묶음:**
  - D6 policy 캐시: D8 뒤 대국 범위 적중률 38.9%, 약 3.6%p. 키에 모델 식별자를 넣는다.
  - `policy_head` 단독 호출: T-007 실측으로 비트 단위 동일, policy의 5.4%.
  - RootPolicy와 ValueLeaf 사이의 `legal_mask` 공유: 마스크 생성이 전체의 약 2%.
  - fast6 G2 뒤 fast6 위에서 다시 재고 따로 초안을 낸다.
- **솔버의 Python 몫:** `threats.ordered_moves` native(X2-B, `docs/h6-value.md`) 등이다. fast6 뒤 재프로파일링으로 크기를 먼저 잰다.
- **운영:** fast6 뒤 P-core `taskset` 고정과 worker 수 재스윕(T-007 방안 4-1).
- **B급:** D4 GPU 추론 서버는 위 단계 뒤 신경망 몫이 과반일 때 아레나 계약과 함께 검토한다(T-007 §6 3단계).

## 10. 구현 기록

(승인 뒤 작성)
