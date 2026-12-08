# T-008: Stage-0 tree probe (what lazy expansion, a policy cache and candidate speed-ups would remove)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-008-tree-probe` |
| Status | done: merged into `feat/v9` (2026-12-09, Codex PASS `2d6509a`, user OK); desktop run 2026-12-09, result recorded |
| Created | 2026-12-08 by claude (user request: "둘 다 진행해줘", after the T-007 report) |

## Goal

Measure, on the T-005 measurement games and without changing a move, the four numbers that decide the first exact
runtime step after fast5 (`docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5 item 4; T-007 report
`docs/h7r/v9/research/V9-SPEED-RESEARCH.md`, recommendation "stage 0"):

1. (a) the share of tree-move time in candidate generation (`_search_candidates_v321` called by the PUCT tree);
2. (b) lazy leaf expansion (D8): expansions whose node ends its search with one visit, and the candidate and
   policy time they cost;
3. (c) a policy cache (D6) keyed by (board, side to move, last move): its hit rate per search, move, agent and
   game, before and after lazy expansion, and whether a hit ever returns a different result (conflict);
4. (d) duplicate `Game.legal_moves()` calls and the `legal_moves_to_mask` calls.

## Write scope

- `scripts/selfplay_tree_probe.py` (new)
- `tests/test_selfplay_tree_probe.py` (new)
- this task file; after the desktop run, the result in `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5
- `docs/h7r/v9/research/V9-SPEED-RESEARCH.md`: the D8 exactness sentence only (Codex review minor, 2026-12-09)

## Forbidden

- Every PINNED file, all engine and runtime files (the probe only reads arguments, return values and visit counts).
- `scripts/selfplay_perf_profile.py`, `scripts/selfplay_cprofile.py`, `scripts/selfplay_throughput_s400.py`
  (imported, not edited: T-005's record must stay reproducible).
- Any desktop run while a runner is active (AGENTS.md 2.2); measurement seed 8800 only (as T-005).

## Done criteria

- [x] Three passes (baseline, timed, probe), each a fresh single-worker process playing the games in the same
      order; the three game records must be identical (`selfplay_perf_profile.record_digest`).
- [x] Timed pass: T-005's boundaries plus a `candidates` group (only calls whose direct caller is
      `puct_value_v1.search_tree_puct_value`), outermost boundary only, so the groups still partition the move.
- [x] Probe pass: `sys.monitoring` events on six functions only (`search_tree_puct_value`, `puct_v8._expand`,
      `_search_candidates_v321`, `H4 RootPolicy.__call__`, `Game.legal_moves`, `legal_moves_to_mask`); a node is
      lazily removable when it is an inner node expanded once whose final visit count is 1.
- [x] Soft cross-checks in the report: tree policy calls of the move's last search equal the engine's
      `v8_puct_nn_calls`, one root expansion per search, no tree move without a search.
- [x] Progress to stdout through `run_chunks` (AGENTS.md section 1).
- [x] CPU tests on the real PUCT value tree with fake adapters; ruff clean.
- [x] Codex review PASS (re-review `2d6509a` on `f27cff3`).
- [x] Desktop run; result recorded here and in the plan's section 6.5.

## Context

- T-005 (`docs/agents/tasks/T-005-perf-profile.md`): the timer, the two-pass design and the tree split
  (value 11.4%, policy 28.4%, solver 13.2%, rest 47%).
- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` D6, D8 and section 6.5; T-007 report sections on lazy expansion and the
  candidate generator.

## Log

- 2026-12-08 claude: implemented `scripts/selfplay_tree_probe.py` and its tests.
  - Design: the timer is T-005's `BoundaryTimer` with a `candidates` group and caller restrictions that carry their
    own file (the new boundary's caller is in `puct_value_v1.py`, the old ones in `mcts_v8.py`). The probe is a
    separate pass so its per-call work (a 230-byte position key and a result hash per call) never biases the timed
    split; its own times (inclusive, probe clock) are used only as ratios.
  - Lazy expansion (D8) is judged per search when `search_tree_puct_value` returns: the expansions recorded at
    `_expand` keep their node until then, and a non-root node expanded once with `visits == 1` had its children
    and priors never read. The candidate call that built its child list (the argument of that `_expand`) and the
    policy calls inside it are the removable work.
  - Cache simulation: unbounded, reset at each scope id (search / move / agent / game); calls outside a search have
    no search scope. A hit whose result hash differs from the first call's is a conflict (an inexact cache). The
    same simulation gives the duplicate `legal_moves` calls (key: board, side to move, done, initial position) and
    a candidate-list cache over the tree's candidate calls.
  - `estimates`: shares of tree-move time, combining the timed group shares with the probe's removable and hit time
    ratios (lazy expansion; policy cache per scope; both together). Revised after the review: see below.
  - Hooked calls between moves (the game loop's `legal_moves`) are counted in `outside_moves`, not recorded.

### Verification

```
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_tree_probe.py tests/test_selfplay_perf_profile.py tests/test_selfplay_perf_profile_review.py
30 passed
$ ruff check --select E,F --line-length 120 scripts/selfplay_tree_probe.py tests/test_selfplay_tree_probe.py
All checks passed!
```

### Desktop run (after the Codex PASS, with no active run)

About 40 minutes (T-005's two passes took about 25; this adds a probe pass). After the merge into `feat/v9`, in the
main checkout (`git pull`, clean tree, native core built: `(cd src && python -m rt30.vcfcore.build --if-stale)`):

```bash
mkdir -p runs/agents/claude/t008
python -u scripts/selfplay_tree_probe.py --games 10 --device cuda \
  --policy-checkpoint runs/h3_policy_64x4/best.pt --value-checkpoint runs/h7c/c5/value/best.pt \
  --output runs/agents/claude/t008/probe.json
```

- 2026-12-09 claude: fixed the Codex BLOCK (`407abd7`) in the commit after it.
  - major 1 (estimates are not bounds; search-scope denominator): the probe now subtracts its own callback work from
    every enclosing call (`overhead_ns`: each callback times itself; a call's time is its inclusive time minus the
    callback work done while it was open), so nested `legal_moves` / mask hooks no longer inflate the kept calls.
    The hooks' dispatch cost outside the callback bodies remains, so `estimates_for` now says plainly which values
    are estimates and adds `upper_bounds` (whole timed groups: candidates + policy for lazy expansion, policy for a
    cache), count-weighted variants (`*_by_calls`) as a second estimate, and uses the whole policy population of the
    part as every cache denominator, as the timed group is. The doc states that after lazy expansion an unbounded
    cache keeps its hit count but which call's cost a hit saves may change. `estimates` also gives the all-moves
    part (`'all'`, from the total shares) next to the tree route.
  - major 2 (route filter before the cache simulation): `cache_stats` takes `count` apart from `keep`; every cache
    (policy, policy after lazy, tree candidates, legal duplicates) is simulated over the game's calls in call order
    and only tallied on the route, so a tree search in a move E4-v2 turns into `own_vct2` warms later tree moves.
  - minor (research report wording): the D8 exactness sentence now claims equality for the nodes both variants
    create, the root visit distribution and the move, not for the whole node set.
  - Codex's three regression cases are in the tests (adapted to `estimates` returning `{'tree', 'all'}` and to the
    bound now being `upper_bounds`), plus a tick-clock test of the overhead subtraction.

```
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_tree_probe.py tests/test_selfplay_perf_profile.py tests/test_selfplay_perf_profile_review.py
34 passed
$ ruff check --select E,F --line-length 120 scripts/selfplay_tree_probe.py tests/test_selfplay_tree_probe.py
All checks passed!
```

- 2026-12-09 claude: desktop run done (user, main checkout on `feat/v9` `ff05f6e`, 10 games, seed 8800, Python 3.12.3,
  TB-V3 + fast5, value CUDA, 15 min per pass). Output `runs/agents/claude/t008/probe.json` (44,472 bytes, desktop
  only, not committed); the user pasted a summary. Result in `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5 item 4.
  - Integrity: the three passes' game records were identical (`merge_passes` refuses otherwise); the four soft
    cross-checks are all 0; timed overhead 4.1 %, probe overhead 16 %. Tree route: 145 moves, 730 s of 776 s.
  - (a) Tree-move split: candidates 45.9 %, policy 27.9 %, value 10.8 %, solver/safety 13.4 %, rest 2.1 %.
  - (b) Lazy expansion: 45,817 of 68,576 inner expansions (66.8 %) end with one visit; they hold 65.8 % of the tree
    candidate time and 67.3 % of the policy time. Estimate 49.0 % of tree time (by calls 49.2 %, upper bound 73.8 %).
  - (c) Policy cache, key (board, side to move, last move): 0 conflicts in every scope. Hit rate search = move 2.2 %,
    agent 20.2 %, game 37.2 % (time estimates 0.6 / 5.6 / 10.5 %); after lazy expansion 1.4 / 20.0 / 38.9 %, so lazy
    + agent 50.8 %, lazy + game 52.6 %. The tree candidate cache has the same shape (0 conflicts, game 37.1 %), so a
    joint candidate + prior cache is worth more than a policy-only one (candidate cache after lazy not measured).
  - (d) `legal_moves`: 154 k calls on the tree route, 29.8 % duplicates within a move, 46.7 % within a game;
    `legal_moves_to_mask` 102 k calls, about 2 % of probe time.
  - Recommendation (plan 6.5): lazy expansion first, then a joint candidate + policy cache (agent scope, or game scope
    keyed by model identity and candidate settings); D7 drops; the candidate generator is the next lever. Each is a
    new runtime step with its own identity, contract and same-move gate.

## Review

### 2026-12-09 Codex — BLOCK (`feat/v9..62a750d`)

- **major** `scripts/selfplay_tree_probe.py:645`, `:657–661` — `estimates`의 절감률은 상한으로 쓸 수 없다. 예를 들어
  timed 후보 생성 비중이 50%이고 계측 전 제거·유지 호출 비용이 각각 80·20 ns인데 유지 호출에만 중첩 `legal_moves`
  콜백 비용 100 ns가 붙으면, 현재 D8 추정치는 20%이고 해당 호출을 제거할 때의 실제 후보 생성 절감은 40%다.
  반대로 제거 호출에 오버헤드가 더 붙으면 과대 추정할 수 있다. 조합 추정은 D8이 두 번째 선택까지 확장을
  늦추면서 같은 키의 첫 호출이 바뀌는 경우도 반영하지 않는다. 같은 범위에서 유지 호출이 모두 남으면 무제한
  캐시의 적중 **수**는 그대로지만, 어느 호출 비용이 적중으로 빠지는지는 달라질 수 있다. 문서와 출력에서
  이 값을 계측 기반 추정치로 명시하고, 상한이 필요하면 해당 timed 그룹 전체 비중을 별도로 제시한다.
  또 `cache_stats`가 탐색 밖 호출을 `search`에서 제외하는 것은 맞지만, 절감률 계산의 분모는 timed 그룹과
  같은 전체 policy 시간이어야 한다. 탐색 내 20 ns 중 적중 10 ns, 탐색 밖 80 ns, timed policy 비중 40%인
  입력에서 `policy_cache_search`는 20%이고, 제거 확장이 없는 조합은 4%다. 이 입력에서 둘 다 4%여야 한다.
  현 S400 설정은 탐색 밖 root policy를 끄므로 분모 차이는 이 실행 경로에서 드러나지 않는다.
- **major** `scripts/selfplay_tree_probe.py:364–384` — `tree_route` 통계가 캐시를 시뮬레이션하기 전에 다른 최종
  경로의 호출을 지운다. 실제 S400의 E4-v2는 `tree` 탐색을 마친 뒤 `own_vct2`로 경로를 바꿀 수 있다
  (`src/analysis/tb_v2_value_e4v2.py:100–115`, `src/analysis/vct2_attack.py:37`). 그 수의 탐색에서 정책 키 A를
  계산하고 같은 대국의 이후 `tree` 수에서 A를 조회하면, 게임 캐시는 적중해야 하지만 `tree_route`의 적중은
  0건이어서 해당 절감이 추정치에서 빠진다. `all`의 캐시 이력은 이 호출을 포함한다. 대국 전체의 호출 순서로
  캐시 상태를 갱신하고, 결과를 합산할 때만 최종 경로를 거른다. `cache_after_lazy`에도 같은 순서를 적용한다.
- **minor** `docs/h7r/v9/research/V9-SPEED-RESEARCH.md:141` — D8에서 한 번만 선택된 잎의 자식과 prior는 생성이
  생략되므로 전체 노드의 상태가 비트 단위로 같다는 문구를 공통으로 생성된 노드 및 루트 방문 분포의 일치로
  좁힌다. 시뮬레이션 1회에서 비어 있지 않은 후보를 가진 첫 리프를 방문하는 경우에도 그 차이가 생긴다.

#### 확인한 호출 경로와 검증

- D8 판정은 현재 S400 PUCT 경로에 맞다. 루트는 무조건 확장된다. 합법적인 비종료 비루트 노드는 첫 선택 때
  확장 후 `backup`으로 방문 1회가 되고, 다시 선택되면 자식으로 내려간 뒤 그 노드까지 역전파된다.
  `_local_legal_candidates`는 지역 후보가 부족하면 전체 합법수를 확인하고, `Game.play`는 합법수가 없는 상태를
  종료 처리한다. 따라서 이 경로에서 비종료 노드의 빈 후보로 인한 재확장은 없다. 종료 leaf는 애초에 확장하지
  않는다. (`src/analysis/puct_value_v1.py:109–131`, `src/search/mcts_v3.py:57–85`, `src/renju/game.py:65–71`)
- 후보 호출은 같은 프레임에서 비루트 `_expand`의 인자로 한 번 평가된다. 루트는 사전에 만든 리스트를 받고,
  policy는 `_expand` 안의 `child_priors`에서 동기 호출된다. `pending_candidates`와 `expansion`의 귀속이 이
  루프에서 어긋나는 경로를 찾지 못했다. S400은 `h7c_arena._loaded`의 실제 CPU `RootPolicy` 인스턴스를
  `MCTSV8Agent.root_policy`에 연결한다. `puct_value`의 `policy` prior가 이를 직접 사용하며, fast5는 이 호출을
  바꾸지 않는다. (`scripts/h7c_budget.py:76–100`, `scripts/h7c_arena.py:121–130`,
  `src/analysis/mcts_v8.py:902–912`, `src/analysis/puct_v8.py:84–104`)
- 3.12.3과 3.13.16에서 실제 PUCT 루프와 가짜 모델 어댑터를 쓴 테스트로 `PY_START`의 프레임 인자 읽기가
  동작했다. 별도 게임 루프 확인에서도 두 버전 모두 `outside_moves`에 오프닝 합법수 조회 2회와 착수 검증
  5회가 기록됐고, `summary()`까지 이벤트 스택이 균형을 유지했다. timed 패스는 T-005의 최외곽 경계 하나만
  계측하며 후보 함수를 PUCT의 직접 호출로 제한한다. `rest`는 전체 수 시간에서 각 그룹의 합을 뺀 잔여다.
- `PYTHONPATH=src python -m pytest -q tests/test_selfplay_tree_probe.py tests/test_selfplay_perf_profile.py tests/test_selfplay_perf_profile_review.py`
  — 3.12.3, 3.13.16에서 각각 30개 통과. 작업 폴더 안의 가상 환경에서 RTK 래퍼를 우회해 실행했다.
- `ruff check --select E,F --line-length 120 scripts/selfplay_tree_probe.py tests/test_selfplay_tree_probe.py`
  — 통과. 아래 회귀 검사는 3.12.3에서 세 건 모두 실패를 재현했다. CUDA 대국과 실제 체크포인트 실행은 미검증이다.
- 리뷰 커밋은 이 파일의 Review 절만 변경한다. 남은 작업은 절감 추정 및 캐시 이력 수정 후 재검토다.

#### 실패 재현 pytest 코드

```python
from scripts import selfplay_tree_probe as probe


def policy_call(key, ns, search, move):
    call = probe.Call('policy', key, search, move, 0, context='tree_root' if search is not None else 'other')
    call.ns, call.digest = ns, 1
    return call


def test_search_cache_savings_use_full_timed_policy_population():
    calls = [policy_call('a', 10, 0, 0), policy_call('a', 10, 0, 0), policy_call('b', 80, None, 0)]
    summary = probe._finish_calls(probe._call_summary(calls, [], None, 'tree', {0: 'tree'}))
    result = probe.estimates({'tree': {'shares': {'candidates': 0, 'h4_policy': 0.4}}}, {'tree_route': summary})
    assert result['policy_cache_search'] == result['lazy_plus_policy_cache_search'] == 0.4 * (10 / 100)


def test_game_cache_can_be_warmed_by_a_search_whose_move_is_overridden():
    calls = [policy_call('a', 10, 0, 0), policy_call('a', 10, 1, 1)]
    moves = {0: 'own_vct2', 1: 'tree'}
    summary = probe._call_summary(calls, [], None, 'tree', moves)
    assert summary['policy']['cache']['game']['calls'] == 1
    assert summary['policy']['cache']['game']['hits'] == 1


def test_claimed_upper_bound_covers_savings_with_unequal_probe_overhead():
    routes = {'tree': {'shares': {'candidates': 0.5, 'h4_policy': 0}}}
    candidates = {'lazy_removed': {'share_of_tree_ns': 80 / (80 + 20 + 100)}}
    zeros = dict.fromkeys(probe.SCOPES, {'hit_ns_share': 0, 'hit_ns': 0})
    policy = {'ns': 0, 'lazy_removed': {'share_of_ns': 0}, 'cache': zeros, 'cache_after_lazy': zeros}
    result = probe.estimates(routes, {'tree_route': {'policy': policy, 'candidates': candidates}})
    assert result['lazy_expansion'] >= 0.5 * (80 / (80 + 20))
```

### 2026-12-09 Codex 재리뷰 — PASS (`407abd7..f27cff3`)

- **이전 major 1 해소** (`scripts/selfplay_tree_probe.py:220–311`, `:669–698`). 시작 콜백 누적값을 `left`와
  함께 스택에 저장하고, 종료 콜백은 `now` 기준 시간을 먼저 확정한 후 자신의 비용을 누적한다. 따라서 각 호출의
  자체 시작·종료 콜백은 원래 구간 밖에 있고, 구간 안쪽의 중첩 콜백 시간만 한 번 차감된다. 세 단계 재귀의
  `PY_RETURN`과 `PY_UNWIND`를 각각 고정 간격 시계로 확인했다. 두 경우 모두 상위 policy 700 ns, 재귀 mask
  3회 합계 900 ns였고 스택이 정상적으로 닫혔다. 이벤트 디스패치와 계측 구간 밖 콜백 비용이 남으므로 계측 기반
  비율은 추정치로 해석한다.
- `estimates_for`의 `upper_bounds`만 계측 그룹 전체를 상한으로 제시한다. D8은 후보·policy 그룹, D6는 policy
  그룹이다. 이 범위는 계측된 그룹에 한정된다. 캐시 단독·D8 조합의 시간 추정은 해당 집계의 전체 policy 시간을
  공통 분모로 쓴다. `*_by_calls`는 전체 policy 호출 수 또는 직접 호출된 트리 후보 생성 수를 분모로 쓰는
  동일 비용 가정의 추정치다. 탐색 밖 policy와 트리 밖 후보 호출을 섞은 입력으로 수치를 검산했다.
- **이전 major 2 해소** (`scripts/selfplay_tree_probe.py:346–421`). `keep`은 캐시 상태 갱신 전에 제외를 적용하고
  `count`는 갱신 후 통계만 거른다. 따라서 `own_vct2`로 바뀐 수의 검색은 같은 대국의 이후 `tree` 수에 필요한
  캐시 항목을 남긴다. 제거 대상으로 바꾸면 `cache_after_lazy`에서는 그 항목을 남기지 않는다. 혼합 경로에서
  `all`의 호출·적중·충돌 집계가 전체 호출 순서를 유지하는 것도 확인했다. 시간 필드는 새 오버헤드 차감값을 쓴다.
- **이전 minor 해소** (`docs/h7r/v9/research/V9-SPEED-RESEARCH.md:141`). D8 동치 설명은 공통으로 생성된 노드와
  루트 방문 분포·착수로 범위를 좁혔으며 생략되는 노드도 명시한다.

#### 검증

- `PYTHONPATH=src python -m pytest -q tests/test_selfplay_tree_probe.py tests/test_selfplay_perf_profile.py tests/test_selfplay_perf_profile_review.py`
  — 작업 폴더 안의 가상 환경에서 RTK 래퍼를 우회해 실행했다. Python 3.12.3과 3.13.16에서 각각 34개 통과.
  재귀 반환·예외 종료, 혼합 경로 캐시, 추정식 추가 검증도 두 버전에서 각각 4개 통과했다.
- `ruff check --select E,F --line-length 120 scripts/selfplay_tree_probe.py tests/test_selfplay_tree_probe.py`
  — 통과.
- 재리뷰 커밋은 이 파일의 Review 절만 변경한다. CUDA 대국과 실제 체크포인트 실행은 후속 데스크톱 단계에 남아 있다.
