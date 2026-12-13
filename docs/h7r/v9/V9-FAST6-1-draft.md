# V9-FAST6-1: TB-V3 정확 실행판 fast6 (리프 지연 확장 + 후보 생성 C 이식) (초안)

- 상태: **승인됨 (2026-12-11, 사용자: "②–⑦ 그대로 승인", v5 `5a182b5`, Codex 문서 검토 PASS 뒤). v6 정정(§2.1, §2.3, §3)도 승인됨 (2026-12-13, 사용자: "v6정정 승인할게").** **결과 (2026-12-13): G0-b / G0-c / G1 / G2 모두 PASS, `check_fast6_evidence()` PASS. fast6은 TB-V3 / fast6 / CUDA 인증 실행판이다(§6.1).**
  - v1(2026-12-09): D8 지연 확장만 넣은 안.
  - v2(2026-12-09): 사용자 결정 "(가)"로 후보 생성 C 이식을 같은 단계에 묶었다. T-007 보고서의 권고 중 D6는 다음 단계로 남긴다.
  - v3(2026-12-11): v2 검토(사용자 전달, `4cfdb4a` 대 `feat/v9` `932d727`)의 blocker 2건과 major 4건을 반영했다. Claude가 코드와 소규모 재현으로 6건 모두 사실임을 확인했다(§11).
  - v4(2026-12-11): v3 재검토(`7256782`)의 major 3건과 G2 `cycle` 고정을 반영했다(§11).
  - v5(2026-12-11): v4 재검토(`4d6505e`)의 G0-b 판정 문구 정정을 반영했다(§11).
  - v6(2026-12-12, **승인됨 2026-12-13, 사용자: "v6정정 승인할게"**, Codex 세 번째 재검토 `3c2fc7a`의 문서 의견 뒤): 구현 코드 리뷰(T-010, BLOCK 두 번)에서 승인된 본문이 구현·실제 호출 경로와 다른 곳이 나왔다. 사실대로 고친 곳은 §3 V9-D1 격리(별도 프로세스 조건, 차단 범위와 범위 밖), §2.1 C 함수 목록(`tables()`), L의 `child_priors` 경로, 가변 상태 문구, 설치하는 별칭(고정 목록), §2.3 별칭 검색 범위(`src/`)와 L 단독 설치의 빌드 검사다. 나머지 지적은 코드만 고쳤고 승인된 v5 문구와 맞춘 것이다(§10, §11).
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
  - 이 단계에서는 `src/analysis/canonical.py`를 고치지 않는다(`RUNTIMES`에도 등록하지 않는다, §2.2).
  - 게이트 도구와 이후 학습 계약은 fast6 전용 진입점(`tb_v3_fast6`)을 직접 쓴다.
- **인증은 runtime 파일이 아니라 기록으로 한다.** fast5와 같은 방식이다(§6). runtime hash에 든 파일은 게이트 통과 뒤에도 1바이트도 바꾸지 않는다.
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
- **검산식:** `nn_calls(frozen) − nn_calls(L)`는 frozen 트리에서 '한 번 확장됐고 최종 방문이 1인 비루트 노드'의 확장이 **실제로 부른 policy 횟수의 합**과 같아야 한다. T-008의 `lazy_removed.policy` 정의와 같다.
  - 노드 수와 같다고 쓰면 틀린다. `puct_v8._expand`는 `expanded = True`를 먼저 세우고, 후보가 비면 policy를 부르기 전에 돌아간다. 그래서 후보가 빈 확장은 생략돼도 `nn_calls`가 줄지 않는다.
  - prior가 `policy`가 아닐 때(`uniform`, `heuristic`)는 policy 호출이 없으므로 차이가 0이어야 한다.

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
| 두 루프가 모두 만든 노드의 (move, player_just_moved, prior, visits, value_sum). 둘 다 확장한 노드의 자식 순서 | `prior_fallbacks`(같거나 줄어든다) |
| 모든 후보 목록(내용과 순서) | 방문 1회로 끝난 비루트 노드의 자식과 `expanded` 표시(L은 확장하지 않는다) |
| `value_calls`, `exact_leaves`, `terminal_leaves`, 흑·백 리프 수와 value 합 | 저수준 Python 함수 호출 수(`legal_moves`, 금수 판정 등) |
| `root_prior`, 하류(V8-C, VCT2, E4-v2, V9-D)가 읽는 `v8_root_visits` | 시간 필드 |

**전제와 위험:**
- L은 후보 생성, policy, value가 호출 순서에 따라 결과가 달라지는 프로세스 전역 상태를 쓰지 않는다는 전제에 기댄다.
  - T-008에서 같은 키 `(board, to_play, last_move)`에 대해 policy와 후보가 다른 결과를 낸 적이 6.9만 회 호출에서 한 번도 없었다(충돌 0).
- C의 위험은 옮기는 과정의 실수다(경계 칸, 흑 장목, 상대가 흑일 때의 금수 처리, 대체 경로의 경계).
- 둘 다 증명이 아니라 G0 / G1로 확인한다.

## 2. 파일

### 2.1 새 파일

| 파일 | 내용 |
|---|---|
| `src/analysis/puct_value_lazy.py` | `search_tree_puct_value_lazy`: `search_tree_puct_value`와 같은 서명과 반환값. `puct_v8`의 `PUCTNode`, `_select`, `_expand`와 `puct_value_v1`의 `backup`, `leaf_evaluation`, `PUCTValueStats`를 그대로 import한다. prior는 동결 `_expand`가 그 안에서 `child_priors`를 불러 정한다(v6 정정: v5는 `child_priors`도 직접 import한다고 적었다). 루프만 §1.1대로 다르다. 진단용 `PUCTLazyStats(PUCTValueStats)`에 `deferred_expansions`, `skipped_expansions`를 더하되, 기록에는 넣지 않는다.
  - 루프 본체는 내부 함수 `_search_lazy(..., candidates)`이고, 후보 함수를 **인자로 받는다**.
  - 공개 함수 `search_tree_puct_value_lazy`는 호출 시점의 모듈 전역 `_search_candidates_v321`(`search.mcts_v321`에서 가져온 이름)을 넘긴다. 그래서 `install`이 그 별칭을 C 판으로 바꾸면 공개 함수도 C를 쓴다.
  - G0-b는 내부 함수에 C 후보 함수를 직접 넘긴다(§5) |
| `src/rt30/treecore/tree_core.c` | 후보 생성 C 판. `#include "../native/forbidden.c"`. Python에 내놓는 함수는 셋이다(v6 정정: v5는 둘로 적었다). `candidates(board, to_play, limit, radius)`는 후보 목록(튜플 list) 또는 대체 필요(`None`)를 돌려준다. `move_keys(board, to_play, moves)`는 G0 진단용으로 각 수의 1차 / 2차 정렬 키를 돌려준다. `tables()`는 시험용으로 컴파일 시 상수 표(`CENTER`, `N_LOCAL`, `LOCAL`)를 돌려주고, 시험이 Python 표와 비교한다(§1.2). 후보 생성 쪽에는 전역 가변 상태를 두지 않는다. include한 동결 `forbidden.c`의 표는 모듈을 불러올 때 한 번 채워지고(`build_lines()`) 그 뒤로 바뀌지 않는다 |
| `src/rt30/treecore/build.py`, `__init__.py` | `rt30.vcfcore.build`와 같은 규칙(같은 컴파일러 탐색, `-O2 -shared -fPIC`, `build_info.json`에 두 소스 SHA-256, `--if-stale`). `rt30/native`, `rt30/vcfcore`의 빌드와 기록은 건드리지 않는다 |
| `src/rt30/fast6.py` | `search_candidates(game, limit, radius)`는 §1.2의 감싸는 함수다(예외 입력과 대체 필요는 동결 원본으로). `frozen_bindings()`는 엔진이 실제로 부르는 이름과 `install`이 바꾸는 별칭만 검사한다(§2.3). 정의 모듈(`rt30.fast6`, `analysis.puct_value_lazy`, `rt30.treecore`)이 fast6 함수를 갖고 있는 것은 정상이므로 검사하지 않는다. `install(parts=('lazy', 'candidates'))`는 fast5를 설치한 뒤(`tb_v3_fast5.install`) 고른 부분의 이름을 바꿔 끼운다. lazy는 `analysis.mcts_v8.search_tree_puct_value`, candidates는 고정 목록 `PATCH_SITES`에 있는 동결 `_search_candidates_v321`의 별칭 여섯 곳이다. `src/` 모듈에서 그 목록 밖의 별칭이 보이면 설치를 거부한다(§2.3). `installed()`는 두 부분이 모두 켜졌고 동결 별칭이 남지 않았을 때만 참이다. `installed_parts()`는 진단용이다. `uninstall()`은 두 부분의 동결 판을 모두 되돌리고 `frozen_bindings()`로 확인한다. fast5는 그대로 둔다. 빌드가 없거나 낡았으면 실패한다(조용한 대체 없음) |
| `src/analysis/tb_v3_fast6.py` | runtime identity. `NAME = 'TB-V3 Resolve/fast6'`, `FAST_MODE = 'fast6'`, `PARTS = ('lazy', 'candidates')`. `FAST6_SOURCES`가 `puct_value_lazy.py`, `rt30/fast6.py`, `tree_core.c`, `forbidden.c`, `treecore/build.py`, `treecore/__init__.py`를 SHA-256으로 잠근다. `runtime_hash(device)`에는 fast5 runtime hash와 그 구성 전부, 이 파일, `FAST6_SOURCES`, value 장치가 들어간다. `make_tb_v3_fast6_agent`는 fast5 factory의 검사 전부에 fast6 소스, tree core 빌드, 두 부분 설치 검사를 더한 뒤 같은 agent(`tb_v3_runtime._build`)를 만든다. 한 부분만 켜진 프로세스에서는 거부한다. 인증 상태는 이 파일에 두지 않는다(`CERTIFICATION` 상수 없음, §6) |
| `src/analysis/tb_v3_fast6_evidence.py` | `check_fast6_evidence()`: 커밋된 G0-b / G0-c / G1 / G2 기록이 모두 PASS이고, 모두 **지금 체크아웃의 같은 `tb_v3_fast6.runtime_hash('cuda')`**에서 공식 실행(깨끗한 트리)으로 만들어졌는지 확인한다. 기록마다 도구 SHA-256, 입력 SHA-256, tree core 빌드 소스 SHA도 확인한다. `canonical.check_fast5_evidence`와 같은 역할이다. 이 파일은 runtime hash에 넣지 않는다. 대신 AGENTS.md §1 문단으로 잠근다(§2.2) |
| `scripts/fast6_g0.py` | G0-b 그림자 실행, G0-c 후보 차분(§5) |
| `scripts/fast6_g1.py` | G1 재생(§5). `scripts/tb_v3_promotion.py`는 고치지 않는다(끝난 승격과 fast5 G1 기록을 다시 검증할 수 있어야 한다). 그 도구의 `replay_game`은 비교기 `compare`를 고정으로 부르고 `tree` dict를 통째로 비교하므로 쓰지 않는다. 입력 읽기와 `decision`, `_untimed`만 import하고, 재생 루프, 비교기, worker 초기화, agent factory는 이 파일에 따로 둔다 |
| `scripts/fast6_g2.py` | G2 짝 측정(§5). 두 S400 factory를 갖는다. fast5는 `h7c_budget.make_budget_agent(8, …)`를 그대로 import해서 쓴다. fast6은 같은 구성(`MCTSV8Agent(**TB_V2_VALUE, **budget(8), **ENGINE_OPTIONS)` + `E4v2AttackAgent`)을 fast6 검사 뒤에 만든다. `h7c_*` 파일은 고치지 않는다 |
| `tests/test_fast6.py` | G0-a 단위 시험(§5), identity와 factory의 fail-closed |

### 2.2 고치는 기존 파일과 고치지 않는 파일

**고치는 기존 파일** (Claude만, 이 초안의 승인으로):
- `scripts/check_track_b_frozen.py`: `tb-v3 fast6 runtime` 항목(소스 잠금, 빌드돼 있으면 설치와 바인딩까지)을 더한다. 기록이 커밋된 뒤에는 `tb_v3_fast6_evidence.check_fast6_evidence()`도 부른다.
- `scripts/h7_timing.py`: `restore_fast_mode`가 fast6도 되돌리게 한다(fast5 때와 같은 수정).
- `.gitignore`: tree core 빌드 산출물(`src/rt30/treecore/_tree_core*`, `build_info.json`). vcfcore와 같은 규칙이다.
- `AGENTS.md` §1: fast6 파일 잠금 문단을 더한다(사용자 OK 필요, AGENTS.md 2.12). `FAST6_SOURCES`의 파일, `tb_v3_fast6.py`, `tb_v3_fast6_evidence.py`가 대상이다.

**이 단계에서 고치지 않는 파일:** `src/analysis/canonical.py`.
- 지금 `factory()`와 `provenance()`는 `runtime == 'fast5'`만 따로 분기한다. 그 밖의 TB-V3 runtime은 `tb_v3_runtime`(fast4)의 factory와 provenance로 간다.
- 그래서 `RUNTIMES`에 `'fast6'`만 더하면 `factory('TB-V3', 'fast6')`가 fast4 agent를 돌려준다.
- §7 ③(가)에서는 canonical 경로로 fast6을 부를 일이 없다. 그러므로 등록은 미루고, 게이트 도구와 학습 계약은 `tb_v3_fast6.make_tb_v3_fast6_agent`와 `tb_v3_fast6.provenance`를 직접 쓴다.
- 나중에 canonical에 등록할 때는 두 함수에 fast6 분기를 함께 넣고, 그 분기를 시험한다.

### 2.3 프로세스 격리

- `fast5.installed()`와 `tb_v3_fast5.check_bound()`는 VCF 바인딩만 본다. 그래서 fast6을 켠 프로세스에서도 fast5 factory가 통과하고, 그 agent는 L과 C로 돈다. fast5 파일은 동결이라 이 검사를 바꿀 수 없다.
- 따라서 **공식 게이트 실행은 runtime마다 새 프로세스(새 worker 풀)**에서 한다. fast5 패스의 worker는 초기화 직후와 매 대국 시작 때 `fast6.frozen_bindings()`를 확인하고, 거짓이면 멈춘다.
- **`frozen_bindings()`의 검사 대상 (고정 목록):**
  - L: `analysis.mcts_v8.search_tree_puct_value`가 `analysis.puct_value_v1.search_tree_puct_value`(동결 함수 객체)와 같아야 한다. `mcts_v8`이 탐색을 부르는 유일한 이름이다.
  - C: 아래 모듈에서 `_search_candidates_v321` 이름이 로드돼 있으면, 그 값이 동결 함수 객체(`search.mcts_v321`이 처음 정의한 함수, `rt30.fast6`가 import 시 보관)와 같아야 한다. 대상 모듈은 `search.mcts_v321`, `search.mcts_v5`, `analysis.puct_v8`, `analysis.puct_value_v1`, `analysis.mcts_v8`, `analysis.puct_value_lazy`다.
  - 이 목록은 `install`이 바꾸는 별칭 목록과 같은 상수(`fast6.PATCH_SITES`)로 둔다. `install`은 이 목록 밖에서 동결 별칭을 찾으면 설치를 거부한다. 그래서 목록과 실제 바인딩이 어긋나면 설치 단계에서 드러난다.
  - (v6 정정) 이 검색은 `src/`에서 로드된 모듈만 본다(`rt30.fast6` 자신은 뺀다). 엔진과 게이트 도구가 후보 함수를 부르는 경로는 모두 `src/` 모듈을 거치고, `scripts/` 도구는 그 이름을 별칭으로 들고 있지 않다(grep으로 확인). `tests/`의 일부 시험 모듈은 동결 함수를 이름으로 import하므로, 프로세스 전체를 검색하면 한 pytest 세션에서 fast6 시험이 그 모듈 때문에 실패한다.
  - (v6 정정) `install`은 고른 부분이 L 하나여도 tree core 빌드가 있고 최신인지 먼저 확인한다. runtime hash가 tree core를 잠그므로, L만 켠 진단 패스도 같은 빌드 위에서 돈다.
  - 목록에 있지만 아직 로드되지 않은 모듈은 검사하지 않는다. `install`은 목록의 모듈을 먼저 import한다.
- G0-b 그림자 실행은 fast6을 설치하지 않는다. fast5 프로세스에서 frozen 루프와 fast6 함수를 **이름 바인딩이 아니라 함수 객체로 직접** 부른다.
  - lazy 쪽은 `puct_value_lazy._search_lazy(..., candidates=<C 후보 함수>)`로 C 후보를 명시적으로 넘긴다.
  - 실행 시작과 끝에 `frozen_bindings()`를 확인한다.
- `uninstall()` 뒤 두 바인딩이 모두 동결 판으로 돌아오는지는 G0-a에서 시험한다. 공식 실행이 설치와 해제를 섞는 일은 없다.

## 3. 범위 (인증)

- 엔진: TB-V3만. V9-D1용은 따로 인증한다.
  - (v6 정정) V9-D1의 동결 runtime 검사(`v9_d1_runtime.check_runtime`)는 VCF 바인딩과 fast5 runtime hash만 보므로 fast6이 설치된 프로세스에서도 통과한다(코드 리뷰에서 재현). v5의 "fast5를 명시적으로 검사하므로 fast6에서 돌지 않는다"는 사실이 아니었다. 동결 파일은 고치지 않는다.
  - **격리 조건:** V9-D1은 fast6을 한 번도 설치하지 않은 별도 프로세스에서만 돈다. fast6 게이트 도구와 학습 도구는 V9-D1을 import하지 않는다. 이 조건이 보장의 근거이고, 아래 장치는 같은 프로세스에서 섞였을 때 조용히 돌지 않고 멈추게 하는 안전장치다.
  - "fast6이 설치된 프로세스에서도 통과한다"는 아래 차단 장치가 없을 때의 이야기다. 동결 검사 자체는 fast6을 감지하지 못한다는 뜻이다.
  - **차단 범위:** `rt30.fast6.install`부터 `uninstall`까지 다음이 예외를 낸다.
    - `analysis.v9_d1`이 아직 로드되지 않은 프로세스에서 그것을 import하는 것(import finder). finder는 `sys.modules`에 없는 모듈의 import에만 작동한다.
    - 이미 로드된 V9-D1 모듈에서 지금 이름으로 찾는 진입점 넷: `install_runtime`(모든 V9-D1 factory와 runtime 검사가 거친다), `make_v9_d1_agent`, `assemble`(직접 조립), `V9D1Agent.select_move`(클래스의 속성이라, 설치 전에 만든 agent도 착수할 때 멈춘다).
    - 로드된 V9-D1 모듈에 넷 중 하나라도 없으면(초기화 도중이거나 바뀐 모듈) 차단할 수 없으므로 `install` 자체가 실패한다.
  - **범위 밖 (막지 않는 것):**
    - 설치 전에 다른 이름으로 보관해 둔 V9-D1 함수 객체나 바인딩된 메서드(예: `agent.select_move`를 미리 변수에 담아 둔 것). 그 함수가 본문에서 차단된 이름을 다시 찾으면 그 자리에서 멈추지만, 그렇지 않으면 그대로 돈다.
    - V9-D1이 이미 로드된 프로세스에서 `v9_d1_runtime`의 frozen factory가 `check_runtime`보다 먼저 하는 모델 로드와 검사. 그 뒤 `install_runtime`에서 멈춘다. 로드 전이면 첫 import에서 멈춘다.
    - 그래서 격리 조건이 보장의 근거다.
  - `uninstall`이 모든 차단을 되돌린다. `frozen_bindings()`는 finder가 없고, 되돌릴 대상이 남지 않았으며(모듈이 `sys.modules`에서 빠진 경우도 포함), 로드된 V9-D1의 진입점 중 차단된 것이 없을 때만 참이다. `tb_v3_fast6.check_bound`는 finder와 로드된 V9-D1의 진입점 넷이 모두 차단돼 있는지 확인한다.
  - V9-D1 쪽 검사 자체를 바꾸려면 V9-D1의 새 엔진 버전 단계가 필요하다(이 단계의 범위 밖).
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
  - 비교 2 (트리): 두 트리를 루트에서 같은 경로로 함께 내려가며 비교한다.
    - 두 쪽에 모두 있는 노드는 (move, player_just_moved, prior, visits, value_sum)이 비트 단위로 같아야 한다.
    - 두 쪽 모두 확장된 노드는 자식 목록(move 순서)이 같아야 하고, 자식으로 내려가 계속 비교한다.
    - frozen만 확장된 노드는 **허용된 생략**이다. 조건은 비루트이고 최종 방문이 1이며, L 쪽이 자식 없이 `expanded = False`인 것이다. 그 노드의 frozen 자식은 모두 방문 0이어야 한다. 비교는 그 노드에서 멈춘다(자식 순서를 비교하지 않는다).
    - L만 확장된 노드, 허용 조건을 벗어난 생략, 한쪽에만 있는 그 밖의 노드는 불일치다.
    - L의 `skipped_expansions`는 허용된 생략 수와 같아야 한다.
  - 비교 3 (stats): 결정에 쓰이는 공통 필드를 비교한다.
    - 같아야 한다: `simulations`, `root_prior`, `value_calls`, `exact_leaves`, `terminal_leaves`, `black_leaves`, `black_value_sum`, `white_leaves`, `white_value_sum`(합은 비트 단위).
    - 따로 검사한다: `nn_calls`는 §1.1의 검산식(생략된 확장이 실제로 부른 policy 횟수)으로, `prior_fallbacks`는 L이 frozen 이하인지로 본다.
    - 비교하지 않는다: `value_seconds`(경과 시간), L 전용 진단 필드(`deferred_expansions`, `skipped_expansions`는 비교 2에서만 쓴다).
  - 경계 경우: 종국 리프, 5목 정확 리프, 자식 없는 확장 노드(가짜 후보 함수로 만든다), 루트 자식 1개, 시뮬레이션 1회, prior `uniform` / `heuristic`.
  - 검산식 자체의 시험: 후보가 빈 리프와 시뮬레이션 1회로 `nn_calls` 차이가 0인 경우, 노드 수와 policy 횟수가 갈리는 경우.
- C:
  - 무작위 국면 수천 개(흑·백 차례, 돌 수 5–150, 금수가 많은 흑 국면 포함)에서 `fast6.search_candidates`와 동결 원본(fast 모드 off)의 결과 목록이 같아야 한다.
  - 엔진 값(`limit=20`, `radius=2`) 외에 `limit` 1–40, `radius` 0–3에서도 비교한다.
  - `move_keys`가 원본의 `_move_score`, `_v321_priority_score`와 수마다 같아야 한다.
  - 대체 경로를 일부러 만드는 국면(거의 꽉 찬 판, 금수투성이 흑)과 예외 입력에서 원본과 같아야 한다.
  - C의 상수 표가 Python 표와 같아야 한다.
- 공통 fail-closed: 소스 변조, 미빌드 / 낡은 빌드, 미설치, 한 부분만 설치, fast5 미설치, 동결 별칭 잔존에서 factory가 거부해야 한다.
- 설치와 해제: `install()` 뒤 동결 별칭이 하나도 없고, `uninstall()` 뒤 두 부분의 모든 별칭이 동결 판으로 돌아와 `frozen_bindings()`가 참이어야 한다.
- `frozen_bindings()` 자체의 시험:
  - 깨끗한 fast5 프로세스(정의 모듈 `rt30.fast6`, `analysis.puct_value_lazy`, `rt30.treecore`가 import된 상태 포함)에서 참.
  - L만 설치, C만 설치, 둘 다 설치에서 각각 거짓.
  - `PATCH_SITES`의 한 곳에만 L이나 C를 손으로 남긴 경우에도 거짓.
  - 해제 뒤 다시 참.
- G0-b 진입점의 시험: `_search_lazy`에 계수기를 단 후보 함수를 넘기면, 그 함수만 불리고 모듈 전역 후보 함수는 불리지 않아야 한다.
- 증거 검사: `check_fast6_evidence()`가 runtime hash가 다른 기록, 깨끗하지 않은 트리의 기록, 하나라도 빠진 기록을 거부해야 한다(가짜 기록으로 시험).

**G0-b 그림자 실행 (데스크톱, 실제 모델, `scripts/fast6_g0.py shadow`)**
- TB-V3 / fast5 agent로 `docs/h7/h7_timing_positions.json`의 국면을 E4-v2 아레나 예산과 S400 두 예산으로 둔다.
- tree 탐색이 불릴 때마다 frozen 루프(Python 후보)와 fast6 루프(L + C)를 같은 인자(상태는 복사)로 둘 다 돌려 G0-a의 비교 1–3을 한다. agent에는 frozen 결과를 돌려준다.
  - fast6 루프는 `_search_lazy(..., candidates=<계수기를 단 C 후보 함수>)`로 부른다(§2.1).
  - **탐색마다:** 계수기의 호출 수가 L의 비루트 확장 수(지연 확장 + 자식 없는 노드의 재확장)와 같아야 한다. 다르면 불일치로 센다.
    - 호출 0회는 그 자체로 실패가 아니다. 예를 들어 루트의 유일한 수가 즉시 승리하는 국면에서는 모든 시뮬레이션이 종국 리프로 끝나 비루트 확장이 0회다.
  - **G0-b 전체에서:** C 후보 함수가 실제로 후보 목록을 돌려준 호출(대체 경로로 넘긴 호출 제외)이 1회 이상 있어야 한다. 그 수와 대체 경로 수를 보고한다. 0회면 `G0B_FAIL`이다(그림자 탐색이 C 후보를 쓰지 않았다는 뜻).
- 같은 실행에서 frozen 루프가 부른 모든 후보 호출의 국면을 C로도 계산해 목록을 비교한다. 이 국면들은 G0-c 입력 파일로도 남긴다(국면만, 학습 데이터 아님).
- 판정: 불일치 0이면 `G0B_PASS`.
- 기록: `docs/h7r/v9/V9-FAST6-1/g0_shadow.json`(수, 비교 항목별 불일치 수, 검산식 위반 수, 국면 SHA-256).

**G0-c 후보 차분 (CPU, 모델 없음, `scripts/fast6_g0.py candidates`)**
- 입력:
  - 무작위 국면 20만 개(고정 시드, 무작위 대국에서 뽑고 흑·백 차례와 돌 수를 고르게)
  - corpus 국면(`docs/h7/h7_timing_positions.json`, `docs/h7/h7_e4v2_costtest_positions.json`)
  - G0-b가 남긴 실제 tree 확장 국면 전부(그래서 G0-c는 G0-b 뒤에 돈다. 입력 파일의 SHA-256을 G0-b 기록과 맞춰 본다)
- 국면마다 C, 동결 원본(fast off), fast5에 묶인 Python 판 셋의 목록이 같아야 한다. 엔진 값에서 비교하고, 무작위 국면의 10%는 다른 `limit` / `radius`에서도 비교한다.
- 판정: 불일치 0이면 `G0C_PASS`. 대체 경로 국면 수와 예외 입력 수도 보고한다.
- 기록: `docs/h7r/v9/V9-FAST6-1/g0_candidates.json`.

### G1 재생 (데스크톱, CUDA, `scripts/fast6_g1.py`)

- 입력: E4-v2 아레나 200대국, 3,201수. 승격 재생과 fast5 G1이 쓴 입력과 같다(`docs/h7/h7_e4v2_arena.json`, 실행 파일은 SHA-256으로 확인).
- 대국마다 `make_tb_v3_fast6_agent`로 아레나 시드에서 agent를 만들고, 기록된 수순 위에서 자기 차례마다 수를 고르게 한다.
- 비교 (이 도구의 비교기, `tb_v3_promotion.compare`가 아니다):
  - 수, 결정 필드(`tb_v3_promotion.decision`), E4-v2 단계는 그대로 같아야 한다.
  - 기록 필드는 `_untimed` 뒤 §4로 비교한다. `tree.nn_calls`와 `tree.prior_fallbacks`는 두 기록 모두에 있는지와 기준 이하인지를 따로 검사한다. 그다음 두 값만 뺀 나머지 전부(`tree`의 다른 키 포함)가 같아야 한다.
  - 두 카운터가 없거나 기준보다 크면 기록 불일치로 센다.
- worker 초기화는 fast6 설치(`tb_v3_fast6.install`)와 `make_tb_v3_fast6_agent`만 쓴다. `canonical.factory`는 쓰지 않는다.
- 판정: 수 불일치 0, 결정 불일치 0, 기록 불일치 0이면 `G1_PASS`. 아니면 `G1_FAIL`.
- 기록: `docs/h7r/v9/V9-FAST6-1/g1.json`. `nn_calls` 감소율은 보고만 한다.

### G2 짝 측정 (데스크톱, S400 self-play, `scripts/fast6_g2.py`)

- 대국:
  - 측정 시드 8800, **cycle 1**, game index 10–69의 60판. cycle은 기존 측정(`selfplay_throughput_s400.CYCLE = 1`)과 같다. 대국 시드와 오프닝 시드는 (시드, cycle, index)로 파생되므로(`h7c_selfplay.game_seed`, `opening_seed`) 셋을 모두 고정한다. T-005 / T-008이 잰 cycle 1 index 0–9와 겹치지 않는다. 8800은 처리량 측정 전용 시드이고 학습 데이터가 되지 않는다(`h7c_selfplay.check_seeds`).
  - 대국 생성은 self-play 생성기(`h7c_selfplay.play_game`)를 쓰되, **S400 factory를 주입한다**. 기본 factory(`_make_agent`, `tb_v3_net`)는 S400을 구성하지 않는다.
    - fast5 패스: `h7c_budget.make_budget_agent(8, …)`.
    - fast6 패스: §2.1의 fast6 S400 factory.
    - 진단 패스: 같은 구성에 진단 설치(한 부분만)를 쓴다.
    - 모든 패스는 만든 agent에서 일반 / 전술 시뮬레이션 예산이 400 / 800인지 확인하고, 아니면 멈춘다.
  - 과제는 `h7c_selfplay.check_seeds(8800, 1, range(10, 70), measurement=True)`를 통과한 index 10–69로 만든다. 기록에 시드, cycle, index와 파생된 두 시드를 남긴다. 기존 `selfplay_throughput_s400.measurement_tasks`는 index 0부터 만들므로 쓰지 않는다.
  - 모델은 canonical 4개(`tb_v3.MODELS`)다.
- 실행: 패스마다 새 프로세스 풀, worker 6(ACTOR-1과 같음), 같은 대국 순서, 준비 뒤 계시(T-001 / T-005 방식).
  1. fast5 (기준)
  2. **fast6 (L + C, 판정 대상)**
  3. 진단: L만
  4. 진단: C만
- **식별 정보:** 각 대국 기록에는 패스의 identity(`runtime`, `runtime_hash` 등)가 들어간다.
  - 먼저 패스마다 그 값이 기대한 runtime과 runtime hash인지 검증한다. fast5 패스는 fast5 hash, fast6 패스는 fast6 hash, 진단 패스는 진단 표시와 그 부분 구성이다.
  - 그다음 대국 내용 비교에서만 identity 필드를 뺀다.
- **동일성:** 네 패스 모두 60판의 기록이 fast5와 같아야 한다. identity 필드와 시간 필드(`seconds`, `game_seconds`)만 뺀다(§4). 하나라도 다르면 `G2_FAIL`(동일성)이고 속도는 판정하지 않는다.
- **속도 지표 (사전 고정):** 분자와 분모는 각 패스에서 `route == 'tree'`인 ply의 `plies[].seconds` 합이다. 이것은 `select_move` 전체 시간이다.
  - 기록이 같으므로 두 패스의 tree ply 집합도 같다.
  - T-005 / T-008의 'tree 수 시간'(route가 tree인 수의 착수 시간)과 같은 정의다. T-008의 추정치 0.36도 이 정의 위의 값이다.
  - `diag.v8_tree_seconds`(PUCT 탐색 구간만)는 self-play 기록에 없다. 도구가 agent를 감싸 따로 모아 **보고만** 한다. 판정에는 쓰지 않는다.
- **속도 기준 (사전 고정):** 위 지표의 비 `fast6 / fast5 ≤ 0.60`이면 `G2_PASS`.
  - 추정치 0.36에 추정 오차와 다중 worker 경합 여유를 둔 값이다.
  - 0.60을 넘으면 두 부분 중 하나가 기대만큼 듣지 않는다는 뜻이다. 그때는 진단 패스로 원인을 본다.
  - 보고: 전체 착수 시간의 비, route별 시간, 수당 시간 분포(중앙값, p90, 최대), 대국 / 시간, 진단 패스 두 개의 비(부분별 몫).
- 기록: `docs/h7r/v9/V9-FAST6-1/g2.json`.

**모든 게이트 공통:**
- 공식 실행에는 깨끗한 트리가 필요하다(`--allow-dirty`는 연습용 `NOT_OFFICIAL`).
- 결과 파일에 도구 SHA-256, runtime hash(`tb_v3_fast6.runtime_hash('cuda')`), tree core 빌드 기록, 모델 SHA-256, 입력 SHA-256, git 커밋과 dirty 여부를 넣는다. `check_fast6_evidence()`가 이 값으로 기록을 다시 확인한다.
- 공식 실행 순서는 **G0-a → G0-b → G0-c → G1 → G2**다. G0-c는 G0-b의 출력을 입력으로 쓴다.
- 모든 게이트 기록은 같은 runtime hash에서 만들어져야 한다. 게이트 사이에 `FAST6_SOURCES`나 `tb_v3_fast6.py`가 바뀌면 G0-b부터 다시 돈다.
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

- **G0 / G1 / G2 모두 PASS:** 네 기록(`g0_shadow.json`, `g0_candidates.json`, `g1.json`, `g2.json`)을 커밋한다. `check_fast6_evidence()`가 통과하면 fast6은 'TB-V3 / fast6 / CUDA 인증' 실행판이다.
  - **runtime 파일은 고치지 않는다.** `tb_v3_fast6.py`와 `FAST6_SOURCES`의 SHA-256은 기록이 측정된 runtime hash에 들어 있어서, 고치면 그 기록이 무효가 된다. fast5에서 `canonical.check_fast5_evidence`가 하는 방식과 같다.
  - fast6을 쓰는 도구(이후 학습 계약의 runner)는 시작할 때 `check_fast6_evidence()`를 부르고, 실패하면 멈춘다.
  - `canonical.CANONICAL_RUNTIME`과 `canonical.py`는 바꾸지 않는다.
  - fast6을 실제로 쓰는 범위는 §7 ②의 결정을 따른다.
- **G0 또는 G1 FAIL:** 채택하지 않는다. 진단 설치(L만 / C만)로 어느 부분인지 가른 뒤 원인(전역 상태, 옮김 실수, 경계 경우)을 찾는다. 고친 구현은 새 소스 SHA로 G0부터 다시 돈다.
- **G2 FAIL (동일성):** G0 / G1이 놓친 경로가 있다는 뜻이다. 원인을 찾을 때까지 채택하지 않는다.
- **G2 FAIL (속도):** 채택하지 않는다. 진단 패스 결과로 한 부분만 쓰는 안을 새 초안으로 다시 낸다. 판정 기준은 사후에 바꾸지 않는다.
- **되돌릴 곳:** fast5(현재 canonical runtime)와 fast4. 이 단계는 그 둘을 바꾸지 않는다.

### 6.1 결과 (2026-12-13, 데스크톱, CUDA)

사용자가 메인 체크아웃(`feat/v9`, merge `bbb43ae`)에서 §10 절차대로 돌렸다. 네 기록 모두 깨끗한 트리, 연습 사유 없음, runtime hash `b1baf662e015…`(cuda), 엔진 hash `d0ef0da6…`, 표준 모델 네 SHA다. Claude가 커밋된 기록을 읽고 `check_fast6_evidence()`와 `check_track_b_frozen.py`(`tb-v3 fast6 evidence` PASS)로 확인했다.

| 게이트 | 기록 커밋 (측정한 커밋) | 판정 | 내용 |
|---|---|---|---|
| G0-a | — | 통과 | `tests/test_fast6.py`, `tests/test_fast6_review.py` 전부 통과(사용자 실행) |
| G0-b | `0cb6863` (`bbb43ae`) | **G0B_PASS** | 국면 2,594, 탐색 3,180, 시뮬레이션 891,450. 수·트리·stats·카운터·후보 불일치 0. policy 호출 835,163 → 287,362(34.4%), 생략한 확장 547,801 = 생략한 policy 노드. C 직접 답 261,285회(대체 경로 22,897) |
| G0-c | `560bd48` (`0cb6863`) | **G0C_PASS** | 무작위 200,000, 다른 (limit, radius) 20,000, corpus 5,107, tree 국면 603,590, 합 828,697에서 C·원본·fast5 판 목록 불일치 0 |
| G1 | `dd170ff` (`560bd48`) | **G1_PASS** | E4-v2 아레나 200판 3,201 / 3,201수, 결정과 시간 외 기록 필드 전부 같음. policy 호출 37,134(기록 108,742의 34.1%), prior fallback 0 |
| G2 | `fb038ec` (`dd170ff`) | **G2_PASS** | 4패스 모두 60판 기록이 fast5와 같음(identity·worker 불일치 0). tree 수 시간 비 fast6 / fast5 = **0.367** ≤ 0.60 |

G2 상세 (시드 8800, cycle 1, index 10–69, worker 6, tree 수 809개):

| 패스 | tree 수 시간 합 (초) | 비 | tree 수 중앙값 / p90 (초) | 전체 착수 비 | 대국 / 시간 |
|---|---:|---:|---|---:|---:|
| fast5 | 4,699.7 | 1.000 | 5.45 / 9.36 | 1.000 | 232 |
| fast6 (L + C) | 1,724.3 | **0.367** | 2.01 / 3.39 | 0.388 | 598 |
| L만 (진단) | 2,477.1 | 0.527 | 2.99 / 4.29 | 0.540 | 430 |
| C만 (진단) | 2,602.4 | 0.554 | 2.93 / 5.16 | 0.570 | 399 |

- 추정과 비교: T-008 추정은 L 단독 0.51, L + C 0.36이었다. 실측은 0.527과 0.367로 거의 같다. 함께 켠 비(0.367)는 두 진단 비의 곱(0.527 × 0.554 ≈ 0.292)보다 크다. L이 확장을 줄이면 C가 줄일 후보 호출도 함께 줄기 때문으로 보인다(해석이며 따로 재지 않았다).
- S400 self-play 처리량은 시간당 232판에서 598판으로 약 2.6배다(같은 6 worker, 벽시계 기준).
- G2는 첫 시도가 fast6 패스 도중 터미널 종료로 끊겼다(기록 없음, 로그만 남음). 재개 파일이 없는 G2 규칙대로 처음부터 다시 돌렸고, 위 기록이 그 두 번째 실행이다.
- 남은 일(이 단계 밖):
  - fast6을 쓰는 첫 학습 계약은 `fast6`을 명시하고, runner가 시작할 때 `check_fast6_evidence()`를 부른다(§6). 웹, 벤치마크, `analysis.canonical`은 fast5 그대로다.
  - V9-D1, CPU, SER5에서 fast6을 쓰려면 각자의 인증 단계가 필요하다(§3).
  - 다음 속도 단계 후보는 §9(fast7: D6 캐시, `policy_head` 단독 호출, 합법수 마스크 공유)다. fast6 뒤 tree 시간의 구성을 다시 재고 정하는 것이 좋다.

## 7. 결정이 필요한 항목

**승인 (2026-12-11):** 사용자가 아래 ②–⑦을 v5 그대로 승인했다(③은 (가)). 이 승인은 v5(`5a182b5`)의 본문에 대한 것이다. 구현 중 본문을 바꿔야 하면 바뀐 부분을 다시 승인받는다.

1. ~~fast6 범위~~ **결정됨 (2026-12-09, 사용자 "(가)"):** L + C. D6는 다음 단계다.
2. **이름과 인증 범위:** runtime 이름 `fast6`, 엔진 TB-V3만, CUDA만(§3). V9-D1 / CPU / SER5는 범위 밖이다. 권고는 이대로 두는 것이고, 필요할 때 따로 인증한다.
3. **인증 뒤 사용 범위:** 다음 둘 중 하나를 고른다.
   - (가) 권고: self-play와 학습 실험 도구에서만 쓴다. 웹, 벤치마크, `analysis.canonical`은 fast5에 둔다.
     - 기존 h7c 도구는 `RUNTIME = 'fast5'`로 고정돼 있고, 끝난 계약이 그 소스를 SHA로 잡고 있다.
     - 그래서 실제 투입은 새 학습 계약(가칭 `LEARN-SCALE-1`)이 runtime으로 `fast6`을 명시해서 한다.
     - 그 계약의 후보 모델 factory(`tb_v3_net`)와 fast6의 조합은 그 계약 안에서 짝 측정(fast5 대 fast6 기록 동일)을 한 번 더 한다.
   - (나) canonical runtime 승격까지 이 단계에서 한다. 그러면 SER5 / CPU 인증이 필요해 범위가 커진다. 권하지 않는다.
4. **G2 속도 기준:** `fast6 / fast5 ≤ 0.60`(tree 수 시간). 다른 값을 원하면 실행 전에 정한다.
5. **G2 대국 수와 시드:** 측정 시드 8800, cycle 1, index 10–69의 60판, 패스 넷(진단 둘 포함).
6. **G0-c 규모:** 무작위 국면 20만 개, corpus, G0-b 국면.
7. **고칠 기존 파일:** §2.2의 목록(`check_track_b_frozen.py`, `h7_timing.py`, `.gitignore`, `AGENTS.md` §1)을 승인한다. `canonical.py`는 이 단계에서 고치지 않는다.

## 8. 리뷰와 순서

1. 사용자 승인(이 초안 §7). 승인 기록은 이 파일 상태 줄과 T-009 Log에 적는다.
2. Claude가 `agent/claude/T-009-fast6-lazy`에서 구현한다. 순서는 L → C → 게이트 도구이고, 각 단계마다 G0-a 시험과 ruff를 돌린다.
3. Codex 리뷰 과제를 연다. 가장 중요하게 볼 곳:
   - L 루프의 경계 경우(자식 없는 확장 노드, 루트)
   - C 이식의 줄 단위 대응: 흑 장목, 상대가 흑일 때의 금수 처리, 방향과 경계, 대체 경로의 개수 조건
   - 감싸는 함수가 예외 입력을 모두 원본으로 넘기는지
   - `install`의 별칭 처리와 한 부분만 켜진 프로세스의 거부
   - G1 비교에서 허용 필드가 정확히 §4뿐인지
   - G2의 동일성 검사가 속도 판정보다 먼저 오는지, identity 검증 뒤에만 identity 필드를 빼는지, S400 예산 확인
   - 프로세스 격리: `frozen_bindings()`의 고정 목록(`PATCH_SITES`)이 `install`과 같은지, fast5 패스 worker의 검사, G0-b가 fast6을 설치하지 않고 C 후보를 명시적으로 넘기는지
   - G0-a 트리 비교의 허용된 생략 조건과 stats 비교 필드
   - `check_fast6_evidence()`가 같은 runtime hash의 기록 넷을 모두 요구하는지
4. PASS와 사용자 OK, 활성 실행 없음을 확인한 뒤 `feat/v9`에 병합한다.
5. 사용자가 데스크톱에서 G0-b → G0-c → G1 → G2를 돌린다(G0-a는 시험이라 리뷰 전에 이미 돈다). 명령은 구현 뒤 이 문서 §10에 적는다.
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

- 브랜치: `agent/claude/T-009-fast6-lazy`. 커밋: `06eda1c`(L), `76d3729`(C, 설치기, identity), `37e7e71`(게이트 도구, 인증 검사), `839b042`(AGENTS.md, T-009), 코드 리뷰 반영 커밋(§11 2026-12-12).
- 승인된 v5 문구에 맞춘 구현 세부:
  - C의 상수 표(`CENTER`, `N_LOCAL`, `LOCAL`)는 컴파일 시 상수(`static const`)다. 시험용 `tables()`가 그 표를 돌려주고, 시험이 Python 표와 비교한다(§1.2).
  - L은 `puct_v8._expand`를 그대로 불러 그 안의 `child_priors`를 쓴다. 루프만 다르다(§2.1).
  - G0-c 무작위 국면 `i`는 시드 (8707, `i`)로 만든 자기 생성기를 쓴다. 층(돌 수 5–150, 차례, 흑 밀집 여부)은 한 번만 뽑고, 대국을 끝내는 수는 되돌리고 다른 수를 뽑는다. 다른 (limit, radius) 비교 대상은 미리 뽑은 정확히 1/10(2만 개)이다(§5 G0-c).
  - 공식 실행 조건: 깨끗한 트리, 기본 입력과 크기, CUDA와 표준 모델, 실행 전 fast6 소스·tree core 빌드 확인, 실행 중 git·도구·입력·모델 네 파일·runtime identity(로드된 tree core 바이너리의 SHA-256 포함) 불변. 그 밖의 실행은 연습(NOT_OFFICIAL, 종료 코드 1)이다. 재개 파일의 행에는 git 상태와 연습 사유가 든 fingerprint가 있어, 연습 행이 공식 실행에 섞이지 않는다.
  - 실행 중 상태가 바뀌면: 행을 쓰기 전마다 상태를 확인한다. 바뀌었으면 재개 파일 끝에 무효 표시 행을 쓰고 멈춘다(종료 코드 1). 끝에서 바뀐 것이 확인돼도 같은 표시를 쓴다. 무효 표시가 있는 재개 파일은 어떤 fingerprint로도 다시 읽히지 않는다. 입력을 되돌려도 그 파일의 행은 쓰이지 않으므로 새 파일로 처음부터 다시 돈다.
  - 무효 표시는 먼저 `<재개 파일>.void` 파일을 통째로(임시 파일 뒤 이름 바꾸기) 만들고, 그다음 재개 파일에 표시 행을 쓴다. 표시 행을 쓰다 멈춰도 `.void` 파일이 있어 재개가 거부된다.
  - 입력은 한 번만 읽는다(`read_input`). 작업은 그 바이트에서 만들고, fingerprint와 실행 상태의 SHA-256도 같은 바이트에서 낸다. 읽은 뒤 파일이 바뀌면 다음 확인에서 잡힌다.
  - 행마다 그 행을 계산한 worker가 자기 쪽에서 읽은 identity(fast6 runtime hash, 불러온 tree core 바이너리의 SHA-256, worker가 import한 도구의 SHA-256, 불러온 모델 네 파일의 SHA-256)를 싣고, 부모가 fingerprint와 대조한다. 다르면 무효 표시를 쓰고 멈춘다. 모델 파일은 worker가 불러오기 직전과 직후에 SHA-256을 읽어 같아야 한다(동결 factory와 같은 경로 기준 규칙).
  - tree core 바이너리: `rt30.fast6`은 확장 모듈을 불러오기 직전과 직후에 그 파일의 SHA-256을 읽어, 같으면 `LOADED_SHA256`으로 둔다. 기록의 `loaded`는 이 값(프로세스가 실제로 불러온 바이너리)이고, `tb_v3_fast6.check_build`는 이것이 빌드 기록의 모듈 해시와 같은지 본다. 디스크 파일이 실행 중 바뀌는지는 실행 상태(`tree_core_file`)로 따로 본다.
  - 실행 중 확인(행마다, 끝에서)은 매번 디스크를 새로 읽는다. 시작할 때 고정한 입력 해시를 다시 쓰지 않으므로, 실행 중 파일이 교체되면 다음 확인에서 잡힌다.
  - worker identity에는 worker가 시작할 때 디스크에 있던 fast5·fast6 소스와 `tb_v3_fast5.py`·`tb_v3_fast6.py`의 SHA-256, fast5 VCF 바이너리 파일의 SHA-256(`code`)이 들어가고, G1 worker는 자기가 import한 G0 도우미(`scripts/fast6_g0.py`)의 SHA-256(`helper_sha256`)도 싣는다. 부모의 실행 상태도 같은 `code`를 본다.
  - 모델 파일: worker가 불러오기 직전과 직후에 파일 상태(장치, inode, 크기, 수정 시각, 상태 변경 시각 `ctime`)와 SHA-256을 읽어 둘 다 같아야 한다. 불러오는 동안 파일을 쓰거나 바꾸면 멈추고, 바꿨다가 rename이나 link로 원래 파일을 되돌려 놓아도 그 파일의 `ctime`이 바뀌어 멈춘다(`ctime`은 사용자가 정할 수 없다).
    - 경로에 심볼릭 링크가 있으면(파일 자신, 상위 디렉터리, 링크 대상 경로의 링크까지) 각 링크의 inode, `ctime`, 대상도 같은 방식으로 본다. 링크를 바꿨다가 되돌려도 링크의 `ctime`이 바뀌어 멈춘다. 유효한 모델 경로에서 링크는 커널의 경로 해석과 같은 순서로 따라간다. 구성 요소를 왼쪽부터 보고, 링크를 만난 자리에서 펼치며, 그 뒤의 `..`는 글자상의 부모가 아니라 링크가 이끈 디렉터리의 부모다. 경로 오류(없는 구성 요소, 일반 파일 뒤의 `/`)까지 커널과 같게 처리하지는 않지만, 그런 경로는 모델 SHA 읽기가 실패해 실행이 시작되지 않는다.
    - 이 확인은 보수적이다. 내용과 상관없는 메타데이터 변경(백업 도구가 접근 시각을 `utime`으로 되돌리는 것, 하드링크 추가·삭제, 권한·확장 속성 변경)도 `ctime`을 바꾸므로 거부한다. 단순 읽기는 접근 시각만 바꾸므로 통과한다. 공식 실행 중에는 모델 폴더에 백업이나 동기화 도구를 돌리지 않는다.
  - G0-b의 S400 agent: `h7c_budget.make_budget_agent`는 `h7c_arena`의 프로세스 캐시에서 모델을 가져오는데, 비어 있으면 경로로 다시 불러온다. 그래서 worker가 검사한 모델 객체를 먼저 그 캐시에 넣고, 만든 agent가 바로 그 객체(`root_policy`, `leaf_value`)로 도는지 확인한다. G0-b의 두 예산(아레나 TB-V3, S400)은 모두 worker identity가 이름 붙인 모델로 돈다.
  - 재개한 행도 지금 실행의 worker identity와 같아야 쓰인다(`check_resumed`).
  - tree core: `rt30.treecore._tree_core`가 `rt30.fast6`보다 먼저 로드돼 있으면(캐시) 불러온 바이너리를 증명할 수 없으므로 `LOADED_SHA256`이 없고, `check_build`가 거부한다. 따라서 `install`의 빌드 확인(디스크의 빌드가 있고 최신인지)과 별도로, `check_build`가 프로세스가 실제로 불러온 바이너리가 빌드 기록과 같은지 본다. §2.3 "같은 빌드"는 이 둘을 합친 뜻이다.
  - 경계: 이 확인은 사고(실행 중 체크아웃, 빌드, 모델 교체)를 잡기 위한 것이다. 잡지 않는 것은 다음이다.
    - 두 확인 사이에 파일을 바꿨다가 정확히 되돌리고, 그 사이 아무 계산도 그 파일을 읽지 않은 경우(결과에 영향이 없다).
    - Python 코드의 identity는 디스크의 소스 파일 SHA-256이다. 바이트코드 캐시(`.pyc`)와, worker가 소스를 읽은 뒤 import하기 전의 교체는 따로 증명하지 않는다.
    - 링크가 아닌 상위 디렉터리를 통째로 바꿨다가 되돌리는 것(파일 자신의 `ctime`은 그대로다)과, 시스템 시계를 바꿔 `ctime`을 맞추는 것은 범위 밖이다.
    - native 바이너리: fast5 VCF 바이너리는 디스크 파일의 SHA-256(`code`의 `vcf_core_file`)만 본다. tree core는 불러오기 직전과 직후의 파일 SHA-256이 같을 때만 `LOADED_SHA256`을 두지만, 두 읽기 사이에 다른 파일로 바꿔 불러온 뒤 정확히 되돌린 경우까지는 증명하지 않는다. 프로세스가 매핑한 바이너리 자체를 해시하지는 않는다.
    - 실행 상태를 다시 읽다가 실패하면(runtime, 코드, 빌드 파일이 사라짐 등) 그 자체를 변경으로 보고, 오류를 알리기 전에 재개 파일을 무효로 표시한다. G2는 재개 파일이 없다. 네 게이트 모두 끝 확인 뒤 기록용 runtime identity를 다시 읽으며, 여기서 처음 실패하면 새 무효 표시 없이 기록 전에 오류로 멈춘다(PASS 기록은 남지 않는다).
    - G2는 worker별 모델 SHA를 싣지 않는다. 부모가 시작할 때 정규화한(resolve) 모델 경로의 SHA-256을 `tb_v3.MODELS`와 대조하고, 같은 경로의 네 파일을 실행 상태로 실행 전후에 비교한다. 시작 상태의 네 SHA도 `tb_v3.MODELS`와 같아야 한다(대조와 시작 상태 사이에 파일이 바뀌면 시작하지 않는다). 보장은 시작과 끝의 SHA까지다. 실행 중 파일을 바꿨다가 끝 확인 전에 되돌리면(동기화 도구의 자동 롤백 등) worker가 중간 파일을 읽었어도 잡지 못한다. 그래서 공식 실행 중에는 모델 폴더를 바꾸지 않는다. 각 S400 factory의 `check_models`는 객체 유형, 경로, 구조와, value leaf가 보고한 SHA-256을 지금 파일과 대조한다. 정책 객체가 읽은 가중치의 SHA를 따로 확인하거나 worker의 모델 SHA를 부모가 대조하는 경로는 없다.
    - G2 판정: identity와 시간 필드를 뺀 네 패스(fast6, L만, C만 포함)의 60판 기록을 모두 fast5 패스와 대조하고, 그다음 fast6 / fast5의 tree 수 시간 비를 본다.
- 데스크톱 실행 절차(코드 리뷰 PASS, `feat/v9` merge, 사용자 OK 뒤). 메인 체크아웃 `~/renju-h6`, 활성 실행 없음(AGENTS.md 2.2):
  1. 준비:
     - `cd ~/renju-h6 && git switch feat/v9 && git pull --ff-only && source .venv/bin/activate`
     - `(cd src && python -m rt30.native.build --if-stale && python -m rt30.vcfcore.build --if-stale && python -m rt30.treecore.build --if-stale)`
     - `python scripts/check_track_b_frozen.py`: `tb-v3 fast6 runtime` PASS, `tb-v3 fast6 evidence` PENDING, 나머지 PASS.
     - G0-a(단위 시험, CPU, 수 분): `PYTHONPATH=src:. python -m pytest -q tests/test_fast6.py tests/test_fast6_review.py`. 전부 통과해야 G0-b로 간다.
  2. G0-b: `python -u scripts/fast6_g0.py shadow --workers 4 --device cuda --positions-out runs/v9/fast6/g0_tree.jsonl.gz --jsonl runs/v9/fast6/g0_shadow.jsonl --output docs/h7r/v9/V9-FAST6-1/g0_shadow.json`
  3. 기록 커밋: 다음 게이트도 깨끗한 트리가 필요하므로, 기록 JSON을 `feat/v9`에 커밋하고 push한 뒤 다음으로 간다. `runs/` 아래 파일은 git이 무시한다.
  4. G0-c: `python -u scripts/fast6_g0.py candidates --workers 8 --tree-positions runs/v9/fast6/g0_tree.jsonl.gz --shadow-record docs/h7r/v9/V9-FAST6-1/g0_shadow.json --jsonl runs/v9/fast6/g0_candidates.jsonl --output docs/h7r/v9/V9-FAST6-1/g0_candidates.json`, 기록 커밋.
  5. G1: `python -u scripts/fast6_g1.py --runs runs/h7_e4v2/e_8441.json runs/h7_e4v2/e_8442.json --workers 4 --jsonl runs/v9/fast6/g1.jsonl --output docs/h7r/v9/V9-FAST6-1/g1.json`, 기록 커밋.
  6. G2: `python -u scripts/fast6_g2.py --workers 6 --device cuda --raw-out runs/v9/fast6/g2_games.jsonl.gz --output docs/h7r/v9/V9-FAST6-1/g2.json`, 기록 커밋.
  7. `python scripts/check_track_b_frozen.py`: `tb-v3 fast6 evidence` PASS.
  - 단계별 재개(이미 나온 파일은 지우지 않는다):
    - G0-b: 중단되면 같은 `--jsonl`로 다시 실행한다. tree 국면 gzip(`--positions-out`)은 끝에서만 쓰지만, 이미 있으면 도구가 멈추므로 그때는 `--positions-out`만 새 경로(예: `g0_tree_2.jsonl.gz`)로 바꾸고 G0-c에 그 경로를 넘긴다.
    - G0-c, G1: 같은 `--jsonl`로 다시 실행하면 끝난 묶음과 대국은 건너뛴다.
    - G2: 재개 파일이 없다. 중단되면 네 패스를 처음부터 다시 돌고, `--raw-out`을 새 경로로 준다.
    - 재개 파일이 무효(실행 중 상태 변경)라고 나오면 `--jsonl`을 새 경로로 바꿔 처음부터 돈다.
    - `--output` 기록 파일이 이미 있으면 도구가 멈춘다. 실패하거나 NOT_OFFICIAL인 기록은 지우지 말고 git이 무시하는 `runs/v9/fast6/failed/` 아래로 옮겨 남긴 뒤 다시 돈다. `docs/` 안에서 이름만 바꾸면 새 파일이 git에 잡혀 다음 실행의 깨끗한 트리 조건이 깨진다.

## 11. 검토 기록

### 2026-12-13 구현 코드 일곱 번째 재검토 (T-010, Codex, `08480b6`) — PASS with minors

`efef14c`에 대한 재검토. 여섯 번째 재검토의 차단 두 건은 수정 완료, 공식 게이트를 막는 지적은 없다. minor 셋과 nit 하나는 모두 문서 문구로 반영했다(코드는 `efef14c` 그대로).

| # | 지적 | 반영 |
|---|---|---|
| minor | `_link_chain`은 유효한 경로에서만 커널과 같고, 경로 오류 처리는 다름 | §10 문구를 유효한 모델 경로로 한정하고, 오류 경로는 모델 읽기가 실패해 시작되지 않는다고 적었다 |
| minor | G2의 보장은 시작·끝 SHA까지(실행 중 교체 후 원복은 놓침) | §10과 §11 여섯 번째 표 문구를 시작·끝 SHA로 좁히고 운영 조건을 적었다 |
| minor | G0-b·G0-c·G1도 끝 확인 뒤 runtime identity를 다시 읽어, 처음 실패하면 새 무효 표시 없이 멈춤 | §10에 네 게이트 공통으로 적었다(기록 전에 멈추므로 PASS 기록은 남지 않는다) |
| nit | G0-b "세 예산" | "두 예산"으로 고쳤다 |

### 2026-12-13 구현 코드 여섯 번째 재검토 (T-010, Codex, `87e8bcf`) — BLOCK, 반영

`da3accd`에 대한 재검토. 메타데이터 문구, G2 정규 경로와 네 패스 비교 설명, native 로드 범위, `check_unchanged`·`finish_state`의 무효 표시는 반영 완료. Claude가 Codex의 재현 시험 3개가 고치기 전 코드에서 실패하는 것을 확인했고, 아래처럼 고쳐 모두 통과한다.

| # | 남은 지적 | 확인 | 반영 |
|---|---|---|---|
| 1 | 링크를 펼치기 전에 `..`를 글자상으로 없애서, 실제로 거치는 링크의 교체를 놓치고 정상 경로를 거부할 수 있음 | 사실(재현 2건). `os.path.abspath`와 경로 정규화가 `..`를 먼저 접었다 | 커널처럼 구성 요소를 왼쪽부터 따라가며 링크를 만난 자리에서 펼치고, `..`는 실제 디렉터리의 부모로 간다. 상대 경로도 접지 않고 현재 디렉터리에 붙인다 |
| 2 | G2: 정규 모델 SHA 확인 직후 정책 파일을 바꾸면, 시작·끝 상태에 바뀐 SHA가 남고 기록에는 원래 SHA가 붙어 G2_PASS | 사실(재현) | 시작 상태의 모델 네 파일 SHA가 `tb_v3.MODELS`와 같아야 시작한다. 끝 상태는 시작 상태와 비교하므로 시작과 끝의 SHA가 정규 모델에 묶인다(실행 중 교체 후 원복은 §10의 범위 밖) |
| — | G2 끝에서 `_changed_now` 밖의 runtime identity 읽기가 실패하면 무효 사유 없이 멈춤(단독 차단 아님) | 맞음 | G2는 재개 파일이 없고 PASS 기록 없이 멈추므로 코드는 그대로 두고 §10에 적었다 |

### 2026-12-13 구현 코드 다섯 번째 재검토 (T-010, Codex, `9e07a86`) — BLOCK, 반영

`41ef8b5`에 대한 재검토. G0-b S400 정책 재로드는 반영 완료(실제 PyTorch와 동결 체크포인트로 `str`, `Path` 입력 모두 확인). Claude가 Codex의 심볼릭 링크 재현이 실패하는 것을 확인했고, 아래처럼 고쳐 통과한다.

| # | 남은 지적 | 확인 | 반영 |
|---|---|---|---|
| 1 | major: 정책 경로가 심볼릭 링크면 `stat()`이 대상만 봐서, 링크를 바꿨다 되돌리면 놓침 | 사실(재현) | 경로를 따라가며 만나는 모든 링크(파일, 상위 디렉터리, 링크 대상의 링크)의 inode, `ctime`, 대상을 파일 상태에 넣었다. 상위 디렉터리 링크 시험을 더했다 |
| 2 | minor: 메타데이터 변경(접근 시각 복원 등)도 거부된다는 점을 명시 | 맞음(Codex 확인) | §10에 보수적 거부와 공식 실행 중 모델 폴더에 백업·동기화 도구를 돌리지 않는다는 운영 문구를 적었다 |
| 3 | minor: §10의 G2 모델 확인과 결과 비교 범위. G2 실행 상태가 CLI 경로를 써서 로더의 정규 경로와 다를 수 있음 | 사실 | G2의 모델 확인 방식과 네 패스 대조를 §10에 정확히 적었다. G2 실행 상태의 모델 파일은 로더와 같은 정규 경로로 바꿨다 |
| 4 | minor: native 로드 시점의 범위, 상태 파일이 사라지면 `.void` 전에 오류가 남 | 사실(재현) | §10에 native 바이너리의 범위를 적었다. 상태를 읽다 실패하면 변경으로 보고 무효 표시를 쓴 뒤 멈춘다(G0-b, G0-c, G1, G2 끝 확인). 시험을 더했다 |

- `tests/test_h7_timing.py:133`의 ruff E731은 이 단계 전부터 있던 것이고 T-009 범위 밖이라 고치지 않는다.

### 2026-12-13 구현 코드 네 번째 재검토 (T-010, Codex, `4980a83`) — BLOCK, 반영

`1d4b534`에 대한 재검토. #2, #6은 반영 완료(G1 키 200개가 두 E 원본, fast5 기록과 일치. 키 대조를 빼면 Claude가 고친 시험이 실패함을 Codex가 확인). Claude가 Codex의 재현 시험 2개가 실패하는 것을 확인했고, 아래처럼 고쳐 둘 다 통과한다.

| # | 남은 지적 | 확인 | 반영 |
|---|---|---|---|
| 1 | G0-b의 S400은 검사한 모델과 따로 정책을 다시 불러와, 실제로 쓴 정책 SHA와 worker가 보고한 SHA가 다를 수 있음 | 사실(재현). `make_budget_agent`가 `h7c_arena._loaded`로 경로에서 다시 불러온다 | 검사한 모델 객체를 그 캐시에 먼저 넣고, agent가 그 객체로 도는지 확인한다(§10). `h7c_*` 파일은 고치지 않는다 |
| 1 | 불러오는 동안 파일을 바꿨다가 원래 inode를 되돌리면 놓침 | 사실(재현) | 파일 상태에 `ctime`을 넣었다. rename이나 link로 되돌리면 `ctime`이 바뀐다. Claude의 link 기반 시험도 더했다 |
| 1 | §10 보장 범위에 이 차이가 남음 | 맞음 | §10에 위 둘과, 범위 밖(상위 디렉터리 교체, 시계 조작, G2의 모델 확인 방식)을 적었다 |

### 2026-12-13 구현 코드 세 번째 재검토 (T-010, Codex, `3c2fc7a`) — BLOCK, 반영

`199fb14`에 대한 재검토. #3, #5, #11은 반영 완료, #10은 문서 반영 완료. 실제 E 실행 두 파일의 SHA와 집계가 `G1_RUNS`와 일치함을 Codex가 확인했다. Claude가 Codex의 추가 재현 시험 6개가 실패하는 것을 확인했고, 아래처럼 고쳐 모두 통과한다. 사용자가 이 재검토 뒤 v6 정정을 승인했다(상태 줄).

| # | 남은 지적 | 확인 | 반영 |
|---|---|---|---|
| 1 | 실행 중 확인이 처음 고정한 입력 해시를 다시 써서 실행 중 파일 교체를 놓침. G1 worker가 불러온 G0 코드와 모델 로더가 실제로 읽은 바이트를 증명하지 못함. §10의 보장 범위가 구현보다 넓음 | 사실(재현) | 실행 중 확인은 매번 디스크를 새로 읽는다. worker identity에 코드 SHA(`code`)와 G1의 G0 도우미 SHA를 넣었다. 모델은 불러오기 전후의 파일 상태와 SHA-256이 같아야 한다. 재개 행도 worker identity를 대조한다. §10에 잡는 것과 잡지 않는 것(바이트코드 캐시, 파일 상태 위조)을 구현대로 다시 적었다 |
| 2 | 인증 검사가 없는 대국 키를 통과시킴 | 사실(재현) | 실제 키 형식(`docs/h7/tb_v3_fast5_g1.json`의 200개 키로 확인)을 `G1_KEY`로 두고, 실행별 행의 키 집합이 그 실행의 대국 키 전체와 정확히 같아야 한다 |
| 6 | 이미 로드된 tree core를 캐시에서 가져오면 교체된 디스크 파일의 SHA가 붙고 `check_build`도 통과 | 사실(재현) | 캐시에서 가져온 모듈은 `LOADED_SHA256`이 없고, `check_build`가 거부한다 |
| 10 | v6 문서 의견: §2.3 "같은 빌드"의 두 확인 구분, §3 문장 위치 | 의견 | 승인된 v6 본문은 그대로 두고, 두 확인의 구분을 §10에 적었다 |

- Codex 재현 시험 `test_g1_evidence_rejects_an_unknown_game_key`는 시험 기록의 키를 `g{i}` 형식으로 가정했다. 시험 기록이 실제 키 형식을 쓰게 되면서 그 파싱이 깨져, Claude가 그 시험만 실제 키에서 한 대국을 없는 대국으로 바꾸도록 고쳤다(검사하는 결함은 같다). T-010 Log에 적었다.

### 2026-12-13 구현 코드 두 번째 재검토 (T-010, Codex, `bd38e4e`) — BLOCK, 반영

`cc6eda1`에 대한 재검토. #7, #8, #11은 반영 완료, #10은 문서 정정(승인 대기). Claude가 Codex의 추가 재현 시험 6개가 실패하는 것을 확인했고, 아래처럼 고쳐 `tests/test_fast6_review.py`가 모두 통과한다.

| # | 남은 지적 | 확인 | 반영 |
|---|---|---|---|
| 1 | blocker: 입력의 파싱과 해시가 따로라, 읽는 동안만 바뀐 수순이 원본 fingerprint로 저장됨. 행 직전 확인과 append 사이, 무효 표시를 쓰다 멈춘 경우가 구별되지 않음 | 사실(재현) | 입력을 한 번 읽어 그 바이트로 작업과 SHA-256을 함께 만든다(G0-b 시점 파일, G0-c tree gzip·corpus·G0-b 기록, G1 아레나·E 실행). 행마다 worker가 읽은 identity(runtime hash, 불러온 바이너리, 도구, 모델)를 부모가 대조한다. 무효 표시는 `.void` 파일을 먼저 통째로 만든다. 확인이 잡는 범위와 경계를 §10에 적었다 |
| 2 | major: G1 fingerprint의 모델·장치를 대조하지 않음, 실행별 대국 배분(1 / 199)을 통과시킴, `_tree_core.txt` 모듈명을 통과시킴 | 사실(재현) | G1 fingerprint의 `models`, `device`가 본문과 같아야 한다. E 실행별 대국 수와 수(8441: 100판 1,708수, 8442: 100판 1,493수)를 상수로 두고, 도구가 입력에서 센 `run_counts`와 행 배분이 둘 다 그 값이어야 한다. 모듈명은 `.so` 또는 `.pyd` 확장 모듈이어야 한다 |
| 3 | major: L 진단 패스의 tree 시간이 0이면 도구는 PASS, 인증 검사는 거부 | 사실(재현) | 네 패스 모두 tree 시간과 전체 시간이 양수여야 G2를 판정한다(인증 검사와 같은 규칙) |
| 5 | major: 로드된 클래스에서 `select_move`를 지우면 남은 셋만으로 차단됨으로 판정. 모듈이 `sys.modules`에서 빠지면 남은 차단을 못 봄 | 사실(재현) | 로드된 V9-D1은 진입점 넷이 모두 있어야 하고, 하나라도 없으면 설치를 거부한다. 차단 확인도 넷 모두를 요구한다. `frozen_bindings`는 되돌릴 대상(`_V9_D1_SAVED`)이 남아 있으면 거짓이다. §3의 범위 밖(보관해 둔 바인딩된 메서드, finder는 캐시 미스에만 작동, frozen factory의 모델 로드 순서)을 정정했다(v6, 승인 대기) |
| 6 | minor: `loaded`가 지금 디스크에 있는 파일을 해시해, 이미 불러온 바이너리와 다를 수 있음 | 사실(재현) | 불러오기 직전과 직후에 해시해 `LOADED_SHA256`으로 두고 기록에 쓴다. `check_build`와 G2 worker identity가 이 값을 대조한다. 디스크 파일은 실행 상태에서 따로 본다 |
| 10 | 문서: §2.1 `child_priors` 문장, 전역 가변 상태 문구, §2.3·§2.1의 "모든 별칭" | 의견 반영 | 한 문장으로 합치고 실제 호출 경로를 적었다. 가변 상태 문구는 후보 생성 쪽으로 한정하고 `forbidden.c` 초기화를 적었다. 설치 설명에 고정 목록과 `src/` 범위를 적었다 |
| 11 | 운영 문구: 실패 기록을 `docs/` 안에서 이름만 바꾸면 깨끗한 트리 조건이 깨짐 | 맞음 | 실패 기록은 `runs/v9/fast6/failed/`로 옮겨 남긴다고 고쳤다 |

### 2026-12-12 구현 코드 재검토 (T-010, Codex, `a6e397e`) — BLOCK, 반영

`55af99b`에 대한 재검토. 11건 중 2건(#4, #9) 반영 완료, 9건 부분 반영. Claude가 Codex의 추가 재현 시험 10개를 받아 모두 실패하는 것을 확인했고, 아래처럼 고쳐 `tests/test_fast6_review.py` 27개가 모두 통과한다.

| # | 남은 지적 | 확인 | 반영 |
|---|---|---|---|
| 1 | blocker: 실행 중 입력이 바뀌어 NOT_OFFICIAL이 된 G0-b의 재개 파일을, 입력을 되돌린 뒤 재사용하면 새 작업 0건으로 공식 PASS. G0-b·G1의 전후 확인에 모델 파일이 없고, G2는 체크포인트 JSON이 빠짐 | 사실(재현) | 행을 쓰기 전마다 상태를 확인하고, 바뀌었으면 무효 표시 행을 쓰고 멈춘다. 끝에서 바뀐 것이 보여도 같은 표시를 쓴다. 무효 표시가 있는 파일은 다시 읽히지 않는다(§10). 세 도구 모두 모델 네 파일(policy·value의 `.pt`와 JSON)을 전후 확인에 넣었다 |
| 2 | major: G0-c fingerprint 누락, `rows: []`인 G1, `{_tree_core.so: null}` 모듈 기록이 인증됨. G0-b `per_position`을 집계와 대조하지 않음 | 사실(재현) | 재개 파일을 쓰는 세 기록(G0-b, G0-c, G1)은 fingerprint가 필수이고, 그 runtime·git·빌드·입력이 기록 본문과 같아야 한다. G2에 fingerprint가 있으면 실패. G0-b `per_position`은 시점 파일의 국면 ID 전부와 순서가 같고 합이 집계와 같아야 하며, native + fallback = 후보 호출. G1 `rows`는 아레나 대국 수만큼, 키 중복 없이, E 실행 둘에 걸쳐 있고, 행마다 불일치가 없고, 수와 카운터 합이 요약과 같아야 한다. 모듈은 `_tree_core.` 이름 하나와 64자리 SHA이고, 실행이 로드한 바이너리 SHA(`loaded`)와 같아야 한다 |
| 3 | major: ply 시간이 유한해도 합이 `inf`면 PASS. 0 분자 처리가 인증 검사와 다름. worker identity가 원시 기록에 없음 | 사실(재현) | 패스별 시간 합 넷이 모두 유한해야 한다. 비율이 0 이하이면 G2_FAIL(인증 검사와 같은 규칙). 원시 gzip의 각 대국 행에 `worker_identity`를 붙였다 |
| 5 | major: 로드된 `v9_d1.assemble()`과 설치 전에 만든 agent의 `select_move()`가 차단을 우회. `v9_d1_guarded`의 OR 조건 | 사실(재현) | 로드된 모듈의 진입점 셋(`install_runtime`, `make_v9_d1_agent`, `assemble`)과 `V9D1Agent.select_move`(클래스)를 모두 바꿔 끼운다. `v9_d1_guarded`는 finder와 로드된 모든 진입점이 차단됐을 때만 참이고, `frozen_bindings`는 차단이 하나도 없을 때만 참이다. 격리 조건과 차단 범위를 §3에 적었다(v6 정정, 승인 대기) |
| 6 | minor: 하위 `fast6.install(('lazy',))`가 빌드 최신 여부를 건너뜀. 실행 전후 확인이 빌드 메타데이터만 봐서 `.so` 교체를 못 봄 | 사실(재현) | 부분과 관계없이 설치 전에 빌드를 확인한다(§2.3 v6 정정). runtime identity에 로드된 tree core 파일의 SHA-256(`loaded`)을 넣어, 실행 중 바이너리가 바뀌면 상태 변경으로 잡힌다 |
| 7 | minor: 줄바꿈만 없는 완전한 마지막 행을 쓰기가 잘라 냄. append마다 파일 전체를 읽음 | 사실(재현) | 마지막 바이트만 읽고, 줄바꿈이 없을 때만 꼬리를 본다. 완전한 JSON 행이면 줄바꿈을 붙이고, 잘린 조각이면 잘라 낸다 |
| 8 | major: 추가 비교가 엔진 인자 (20, 2)를 다시 뽑을 수 있음. 패리티 보정으로 5수와 149수에 편향 | 사실(재현, 편향은 계산으로 확인) | (20, 2)가 나오면 다시 뽑는다. 돌 수는 5–150에서 한 번 균등하게 뽑고 패리티 보정은 없앴다(차례도 균등) |
| 10 | minor: §2.1의 C 함수 목록과 `child_priors` 경로, §2.3 검색 범위가 본문과 다름 | 사실 | 본문을 구현대로 고쳤다(v6 정정, 승인 대기). 검색 범위를 프로세스 전체로 넓히지 않은 이유는 §2.3에 적었다 |
| 11 | minor: C 정수 범위를 넘는 radius가 `fallback`으로 분류됨. §10에 G0-a 명령과 단계별 재개 방법이 없음 | 사실 | C `long` 범위를 넘는 인자는 `exceptional`로 센다. §10에 G0-a 명령과 단계별 재개(G2는 재개 없음, gzip이 있으면 새 경로)를 적었다 |

### 2026-12-11 v2 검토 (사용자 전달) — 수정 후 승인 권고

v2(`4cfdb4a`)를 `feat/v9` `932d727`과 대조한 검토다. 지연 확장과 C 이식을 함께 검증하는 것과 §7 ③(가)는 적절하다고 봤다. Claude가 다음과 같이 각 항목을 확인했다.

| # | 등급 | 지적 | 확인 | v3 반영 |
|---|---|---|---|---|
| 1 | blocker | 해시에 든 `tb_v3_fast6.py`의 `CERTIFICATION`을 게이트 뒤 고치면 측정한 runtime hash가 바뀐다 | 사실. `tb_v3_fast5.runtime_hash`가 `runtime_file_sha256()`(그 파일 자체)을 넣는다. fast5는 상수를 `None`으로 둔 채 `canonical.check_fast5_evidence`로 인증한다 | `CERTIFICATION` 상수를 없앴다. 해시 밖의 `tb_v3_fast6_evidence.check_fast6_evidence()`가 같은 runtime hash의 G0-b / G0-c / G1 / G2 기록을 모두 확인한다(§2.1, §5, §6) |
| 2 | blocker | `RUNTIMES`만 고치면 `fast6` 요청이 fast4로 간다. fast6을 켠 프로세스에서는 fast5 검사도 통과한다 | 사실. `canonical.factory()`와 `provenance()`는 `runtime == 'fast5'`만 분기한다. `fast5.installed()`는 VCF 바인딩만 본다 | `canonical.py`는 고치지 않고 등록을 미뤘다. 게이트는 fast6 진입점을 직접 쓴다. runtime마다 새 프로세스를 쓰고, fast5 worker는 `frozen_bindings()`를 확인한다. 해제 시 복원은 G0-a에서 시험한다(§2.2, §2.3) |
| 3 | major | G0-c가 G0-b 출력을 쓰는데 §8은 G0-c를 먼저 돌게 했다 | 사실 | 순서를 G0-a → G0-b → G0-c → G1 → G2로 통일했다(§5, §8) |
| 4 | major | 기존 재생 비교기를 쓰면 허용된 카운터 감소도 실패한다 | 사실. `replay_game`이 `compare`를 고정 호출하고 `compare`는 `tree`를 통째로 비교한다. `nn_calls`만 470 → 150으로 줄인 입력이 `record: ['tree']`로 잡히는 것을 재현했다 | `fast6_g1.py`가 재생 루프와 비교기를 따로 갖는다. 두 카운터는 존재와 기준 이하만 검사하고, 나머지 전부는 같아야 한다(§2.1, §5 G1) |
| 5 | major | G2의 S400 구성, identity 필드, 시간 지표가 정해지지 않았다 | 사실. `play_game` 기본 factory는 `tb_v3_net` 기본 예산이다. 기록에는 identity(`runtime`, `runtime_hash`)가 들어간다. `plies[].seconds`는 `select_move` 전체 시간이고 `v8_tree_seconds`는 기록에 없다. 추가로 `measurement_tasks`는 index 0부터 만든다 | S400 factory 주입과 400 / 800 확인을 넣었다. identity는 패스별로 검증한 뒤에만 비교에서 뺀다. 지표는 `route == 'tree'` ply의 `plies[].seconds` 합으로 고정했고, `v8_tree_seconds`는 보고만 한다. index 10–69 과제는 직접 만든다(§5 G2) |
| 6 | major | 검산식에 빈 후보 예외가 필요하고, 공통 노드 비교에서 `expanded` 차이를 허용해야 한다 | 사실. `puct_v8._expand`는 `expanded = True`를 먼저 세우고, 후보가 비면 policy를 부르지 않고 돌아간다 | 검산식을 '생략된 확장이 실제로 부른 policy 횟수'로 바꿨다. 공통 노드 비교에서 `expanded`는 비루트 방문 1 노드에서만 다를 수 있다(§1.1, §1.3, §5 G0-a) |

유지한 사전 기준: `≤ 0.60`, 시드 8800 index 10–69, 후보 차분 20만 국면.

### 2026-12-11 v3 재검토 (사용자 전달) — G0 판정 규칙 정리 후 승인 권고

v3(`7256782`)를 기준 코드와 다시 대조했다. 인증 파일 분리, canonical 등록 보류, 게이트 순서, G1 전용 비교기, G2의 400 / 800 예산과 시간 지표, 빈 후보 검산식은 반영됐다고 확인했다. §7 ③(가)에 동의했다.

| # | 등급 | 지적 | 확인 | v4 반영 |
|---|---|---|---|---|
| 1 | major | `frozen_bindings()`가 '로드된 모든 모듈'을 보면 정의 모듈의 fast6 함수까지 잡아, 깨끗한 fast5 worker도 실패한다 | 사실. 초안 문구가 그랬다. `rt30.fast6`와 `analysis.puct_value_lazy`는 fast6 함수를 정의해서 갖는다. fast5의 `_bindings`는 자기 모듈만 빼므로 그 방식을 그대로 쓸 수 없다 | 검사 대상을 고정 목록 `PATCH_SITES`로 한정했다(엔진 호출 지점 1곳, 후보 별칭 6곳). 깨끗한 fast5에서 참이고 L이나 C가 남으면 거짓인 시험을 넣었다(§2.1, §2.3, §5 G0-a) |
| 2 | major | G0-b에서 lazy 루프를 직접 불러도 C 후보가 연결되지 않는다 | 사실. 후보 함수를 모듈 전역 이름으로 가져오는데, 그림자 실행은 설치를 생략한다 | 루프 본체 `_search_lazy`가 후보 함수를 인자로 받는다. G0-b는 계수기를 단 C 함수를 넘기고, 호출 수가 L의 실제 확장 수와 같은지 확인한다(§2.1, §2.3, §5 G0-b) |
| 3 | major | G0-a가 허용된 생략 노드의 자식 순서도 요구하고, stats 비교에 경과 시간과 lazy 전용 필드가 섞인다 | 사실. 비교 2는 모든 공통 노드에 자식 순서를 요구했고, 비교 3은 `value_seconds`를 포함했다 | 트리 비교를 허용된 생략 노드에서 멈추게 했다(그 노드의 frozen 자식은 방문 0이어야 한다). stats는 결정 필드만 비교하고, `value_seconds`와 lazy 전용 필드는 뺐다(§5 G0-a) |
| 4 | — | G2 `cycle`을 1로 고정해야 대국 집합이 정해진다 | 사실. `game_seed`와 `opening_seed`가 `cycle`을 입력으로 쓰고, 기존 측정은 `CYCLE = 1`이다 | 시드 8800, cycle 1, index 10–69로 고정했다(§5 G2, §7 ⑤) |

### 2026-12-11 v4 재검토 (사용자 전달) — G0-b 문구 정정 후 §7의 2–7을 ③(가)로 승인 권고

v4(`4d6505e`)에서 앞선 지적 네 가지가 반영됐다고 확인했다. 남은 한 곳은 다음과 같다.

| # | 지적 | 확인 | v5 반영 |
|---|---|---|---|
| 1 | G0-b가 탐색마다 후보 호출 0회를 실패로 센다. 루트의 유일한 수가 즉시 승리하는 국면에서는 기준 코드도 후보를 부르지 않는다 | 사실. Claude가 기준 `puct_value_v1.search_tree_puct_value`로 재현했다. 루트 수 하나(즉시 5목), 50회 시뮬레이션에서 종국 리프 50회, 비루트 후보 호출 0회, value 호출 0회였다. 상태 줄이 `v3`로 남아 있던 것도 사실이다 | 탐색별 판정은 '후보 호출 수 = 비루트 확장 수'만 둔다. 'C가 실제로 후보 목록을 돌려준 호출 1회 이상'은 G0-b 전체에서 본다. 상태 줄을 고쳤다(§5 G0-b) |

### 2026-12-12 구현 코드 리뷰 (T-010, Codex) — BLOCK, 반영

`839b042`에 대한 리뷰. Claude가 Codex의 회귀 시험 `tests/test_fast6_review.py`(17개)를 받아 16개가 실패하는 것을 재현했고, 아래처럼 고쳐 17개가 모두 통과한다.

| # | 지적 | 확인 | 반영 |
|---|---|---|---|
| 1 | blocker: 연습 실행(대용 모델 등)이 깨끗한 트리에서 공식 PASS가 되고, dirty 실행의 재개 행이 clean 실행에서 공식 PASS로 이어진다 | 사실(재현) | 연습 사유(`--allow-dirty`, 대용 모델, CUDA 아님, `--stride`, `--limit`, 다른 입력과 크기)가 하나라도 있으면 NOT_OFFICIAL. git 상태와 연습 사유를 재개 fingerprint에 넣었다. 실행 전후 git·도구·입력·runtime identity가 바뀌면 NOT_OFFICIAL(G0-b, G0-c, G1, G2) |
| 2 | major: 인증 검사가 실제 처리 수, G1의 실행 SHA, G2의 NaN 비율 등을 보지 않는다 | 사실(재현) | 커밋된 기록인지(HEAD와 같은지), 연습 사유 없음, 처리 수(국면, 비교, 대국, 수)와 입력의 대조, G1 실행이 아레나의 E 실행 둘인지, G2 네 패스의 완결·동일·identity, 유한하고 합계와 맞는 비율을 검사한다 |
| 3 | major: G2 identity를 부모가 넣은 값에서 다시 읽는다. 패스 누락, fast5 행의 진단 필드, NaN 시간이 통과한다 | 사실(재현) | 각 대국이 끝날 때 worker가 자기 바인딩에서 읽은 `worker_identity`(정확히 묶인 부분, runtime hash, 400/800 예산)를 기록하고 대조한다. 네 패스 모두 있어야 하고, 다른 패스의 identity 키가 있으면 실패, 시간은 유한하고 음이 아니어야 하며 분모가 0이면 판정하지 않는다 |
| 4 | major: G1 비교기가 null 필드 누락과 NaN 카운터를 놓친다 | 사실(재현) | 키 집합까지 비교하고, 두 카운터는 양쪽에 있는 음이 아닌 정수여야 한다 |
| 5 | major: L만 설치한 뒤 C 별칭 하나를 바꿔도 검사가 통과하고, V9-D1 검사가 fast6 프로세스에서 통과한다 | 사실(재현) | 선택한 부분의 모든 자리는 fast6, 나머지 자리는 동결이어야 한다(`bound_exactly`). V9-D1은 동결 파일을 건드리지 않고 fast6 쪽에서 거부한다(§3, v6 정정은 승인 대기) |
| 6 | major: `build_info.json`의 모듈 해시를 비워도 빌드가 최신으로 보인다 | 사실(재현) | 예상 확장 모듈 하나와 그 해시가 반드시 있어야 하고, 로드된 모듈 경로도 그 파일이어야 한다. G0·G1·G2는 시작 전에 소스와 빌드를 검사한다 |
| 7 | major: 잘린 JSONL 마지막 줄 뒤에 다음 행이 이어 붙는다 | 사실(재현) | 쓰기 전에 잘린 꼬리를 잘라 낸다. 중간 손상과 같은 키의 다른 행은 실패로 처리한다 |
| 8 | major: G0-c가 대국이 일찍 끝나면 층을 다시 뽑고, 추가 비교가 정확히 2만 개가 아니다 | 사실(재현). 층을 고정하고 대국 단위로 다시 만들면 돌 수가 많은 층에서 사실상 멈춘다(130수 흑 밀집 평균 521회 재시도)는 것도 확인했다 | §10의 방식(층 고정, 대국을 끝내는 수만 되돌림, 미리 뽑은 2만 개)으로 바꿨다. 150수 층도 국면당 약 30ms다 |
| 9 | minor: `skipped_expansions` 누락을 통과시키고, G0-a 규모가 계약보다 작다 | 사실 | 진단 필드가 없으면 실패. L은 무작위 국면 200개 이상 × 시뮬레이션 수 5종, C는 무작위 국면 2,000개로 늘렸다 |
| 10 | minor: C 표가 import 때 채워지고, `tables()`가 추가됐고, `child_priors`를 직접 import하지 않는다 | 사실 | 표를 컴파일 시 상수로 바꿨다. `tables()`는 §1.2의 "시험에서 Python 표와 비교"를 위한 것이고, `child_priors`는 `_expand`가 그대로 부른다(§10) |
| 11 | minor: G0-c의 예외 분류가 계약의 다른 예외와 대체 경로를 구분하지 않고, §10 실행 절차가 비어 있다 | 사실 | 종국, 초기, 비정수·범위 밖 인자, 빈 판은 `exceptional`, 지역 후보 부족만 `fallback`으로 센다. §10에 절차를 적었다 |

