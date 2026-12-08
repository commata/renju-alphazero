# T-005: Unbiased S400 tree-move cost split (perf_counter boundary timing)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | antigravity (code; the user's decision 2026-12-07, Codex not used for this task) / user |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-005-perf-profile` |
| Status | done (desktop run 2026-12-08: unbiased tree split recorded here and in the plan's section 6.1.2) |
| Created | 2026-12-07 by claude (user request: work to do while the V9-D-CONFIRM-1 runner is busy) |

## Goal

T-001's cProfile run (342 moves, `f043ecc`) split a tree move into value 6.4%, policy 14.5%, solver / safety 13.9%
and rest 65.2%, but cProfile hooks every Python call, so "rest" is an upper bound and the network a lower bound
(profiled tree moves took 9.9 s against about 4.5 s unprofiled). This task adds a measurement tool that times the
same boundaries without per-call hooks, so the choice between batched inference and a native tree
(`docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6) rests on an unbiased split.

## Write scope

- `scripts/selfplay_perf_profile.py` (new)
- `tests/test_selfplay_perf_profile.py` (new)
- this task file

## Forbidden

- Every PINNED file, all engine / runtime files, `scripts/selfplay_cprofile.py` and
  `scripts/selfplay_throughput_s400.py` (imported, not edited).
- Any desktop run while V9-D-CONFIRM-1 (or another runner) is active (AGENTS.md 2.2); measurement seed 8800 only.

## Done criteria

- [x] Same boundaries, groups and caller restrictions as `selfplay_cprofile.py` (imported, not copied).
- [x] Only the boundary functions are hooked (`sys.monitoring` local PY_START / PY_RETURN; PY_UNWIND global,
      filtered); only the outermost boundary is timed, so the groups partition the move.
- [x] Each game is played in a baseline pass (no events) and a timed pass, each a fresh single-worker process playing
      the games in the same order; the two records must be identical (digest of `h7c_throughput.untimed`); the
      report gives the per-route overhead.
- [x] Progress to stdout through `run_chunks` (AGENTS.md section 1); JSON report like the cProfile tool.
- [x] CPU unit tests with fake boundaries; ruff clean.
- [x] Review PASS (Antigravity re-review `8e55e07` on `764b458`).
- [x] Desktop run after V9-D-CONFIRM-1, result recorded here and in the plan's section 6.

## Context

- T-001 (`docs/agents/tasks/T-001-selfplay-profiling.md`, Review 2026-12-07: desktop profile and its reading).
- `scripts/selfplay_cprofile.py` (`BOUNDARIES`, `GROUPS`), `scripts/selfplay_throughput_s400.py`.

## Log

- 2026-12-07 claude: implemented `scripts/selfplay_perf_profile.py` and its tests.
  - Design: `boundary_codes()` finds, after the agent factory has loaded the engine and runtime, every live function
    whose file and name the cProfile tool keys as a boundary (`gc`), keyed by code identity (code objects compare
    by value; a value-keyed dict silently dropped the events of an equal second code object, caught by a test).
    `BoundaryTimer` keeps a stack, times only the outermost selected boundary, counts nested ones apart, applies
    the cProfile tool's direct-caller restriction (`analysis/mcts_v8.py` caller name) from the frame, and never
    raises inside a callback (errors are raised after the move). Generators / coroutines as boundaries are refused.
  - Needs Python 3.12+ (`sys.monitoring`); the desktop venv is 3.12 or later.
  - In this container (no torch) every solver / safety boundary resolves against the real modules, none is a
    generator; the two network adapters resolve only where torch is installed (checked by `_init_worker`, which
    refuses to run without them).
  - Verification (cloud container, Python 3.13):

```text
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_perf_profile.py   # five repeats
11 passed
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
14 passed in 1.77s
$ ruff check --select E,F --line-length 120 scripts/selfplay_perf_profile.py tests/test_selfplay_perf_profile.py
All checks passed!
```

  - For the reviewer, least sure of: (1) whether `sys.monitoring` events on `RootPolicy.__call__` /
    `ValueLeaf.__call__` fire on the desktop exactly as on plain functions (they are ordinary methods; the
    `_init_worker` check and the tree-route check fail closed if not); (2) whether any frozen-source check reads
    instrumented bytecode (CPython returns de-instrumented `co_code`; a failing check stops the run, it cannot pass
    silently); (3) cache warmth of the second play biasing the overhead (the order alternates by game index).
  - Desktop command, only after V9-D-CONFIRM-1 has finished, this branch is merged into `feat/v9` and the
    active-run check is idle. Same models as T-001. Each game is played twice, so expect roughly T-001's 25.6 min
    for 10 games or less (no cProfile):

```bash
cd ~/renju-h6 && git pull && source .venv/bin/activate
pgrep -af 'v9_d_arena|v9_d_confirm|_run\.sh|v9_observe|v9_d0|h7r_|h7c_|run_mcts_v8_benchmark|selfplay_' || echo idle
(cd src && python -m rt30.vcfcore.build --if-stale) && python scripts/check_track_b_frozen.py
mkdir -p runs/agents/claude/t005
python -u scripts/selfplay_perf_profile.py --games 10 --device cuda \
  --policy-checkpoint runs/h3_policy_64x4/best.pt --value-checkpoint runs/h7c/c5/value/best.pt \
  --output runs/agents/claude/t005/perf.json
```

- 2026-12-07 claude: the user chose Antigravity as this task's reviewer instead of Codex. T-005 is a measurement
  tool, not a pinned or contract source, so the Codex-review rule for experiment sources does not apply. The review
  is read-only plus the CPU unit tests of this task (no GPU, no engine runs, AGENTS.md 2.2).

- 2026-12-07 claude: Antigravity review BLOCK (`959f2cd`) fixed; review branch merged here (it also carries the T-002
  status commit `88e00b1`).
  - **blocker (shared cache):** confirmed. Besides the shared `ValueLeaf._cache` the engine has other state that
    carries over between plays (for example the per-agent `_vcf_cache` in `analysis/mcts_v8.py`), so restoring one
    cache would not be enough. The two plays are now two passes: `run_pass` starts a fresh spawned single-worker
    process per mode (baseline first, then timed) that plays the games in task order and records its own play order
    (`worker_order`, checked); `merge_passes` pairs the games by index and order and refuses a game whose record
    digest (`record_digest`, SHA-256 of `h7c_throughput.untimed`) differs. Every cache is then in the same state for
    the same game in both passes. `profile_passes` runs both passes in one process with a fresh factory per pass,
    for tests. `method` names the remaining bias: drift between the passes (always baseline first).
  - **minor 2:** `_selected` checks that frame 2 is the starting boundary; otherwise the caller check fails and is
    recorded (the frame-walk loop is gone).
  - **minor 3:** `start` and `end` are wrapped so no exception reaches the engine; `end` records an exit on another
    thread (`exited on another thread`), which also catches an entry before `reset()`.
  - **minor 4:** `_init_worker` refuses any unresolved boundary, not only the two network adapters.
  - **minor 5:** new tests: fresh cache per pass (Antigravity's scenario, plus `CachedLeaf`), merge refusals,
    digest ignores only time fields, self-recursion timed once, unbalanced / still-open exits, callback failure
    recorded, caller check off its frame. Antigravity's `tests/test_selfplay_perf_profile_review.py` is kept; its
    first test was moved to the pass API (`profile_passes`) with its assertions unchanged in meaning, its second
    passes unchanged.
  - Verification (cloud container, Python 3.13):

```text
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_perf_profile.py tests/test_selfplay_perf_profile_review.py   # five repeats
19 passed
$ PYTHONPATH=src python -m pytest -q tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
14 passed in 2.17s
$ ruff check --select E,F --line-length 120 scripts/selfplay_perf_profile.py tests/test_selfplay_perf_profile*.py
All checks passed!
```

  - The desktop command above is unchanged; the run now takes two passes of 10 games (each pass loads the models
    once).

- 2026-12-07 claude: Antigravity re-review PASS (`8e55e07`, on `764b458`), no new findings. Its nit is applied: the
  review test file's docstring now calls the tests regression tests. Waiting for the end of the V9-D-CONFIRM-1 run
  and the user's OK to merge into `feat/v9` (with `agent/claude/T-003-closeout`).

- 2026-12-08 claude: the user's desktop run (`feat/v9` `3468d34`, 10 games, run seed 8800 cycle 1, H3 policy + H7-c
  c5 value, cuda, one worker, baseline pass then timed pass): tree route 145 moves (the same games as T-001's
  cProfile run, which also had 145), shares value 11.4%, policy 28.4%, solver / safety 13.2%, rest 47.0%; timed
  over baseline overhead +1.85% (tree), +1.76% (all routes), so the split is close to unbiased. Against T-001's
  cProfile split (6.4 / 14.5 / 13.9 / 65.2%) the network share roughly doubles (20.9% -> 39.8%) and the Python rest
  falls from 65.2% to 47.0%, as the cProfile bias predicted. Reading and its consequences for the speed options are
  in `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.1.2.

## Review

### 2026-12-07 · antigravity · BLOCK (reviewed 9ef8932)

#### 판정 요약

`BLOCK` — 데스크톱 실측에서 워커 내 공유 `ValueLeaf._cache`가 같은 대국의 두 번째 플레이에 그대로 이어져 `h6_value_leaf` 시간 비중을 약 절반으로 왜곡하고 `overhead`도 무효화하는 **blocker** 1건이 확인됐다. 이 문제가 수정되기 전에는 데스크톱 실행에 넘기지 않아야 한다.

#### 중점 점검 항목 (a)–(e) 및 Log 불확실성 확인

- **(a) `BoundaryTimer._selected` 프레임 탐색 (`scripts/selfplay_perf_profile.py:98-105`):** CPython 3.12+ `PY_START` 콜백 시점의 스택(`frame(0)=_selected`, `frame(1)=start`, `frame(2)=경계 함수`, `frame(2).f_back=직접 호출자`)에서 `co_filename == str(SRC / 'analysis' / 'mcts_v8.py')`와 `co_name == caller`를 검사하므로, `selfplay_cprofile.py:63-64` (`builtins=False`)의 직접 호출자 필터와 동일하게 동작한다. `BOUNDARIES`의 호출자 제한 경계 6종(`legal_moves`, `find_vcf_with_stats`, `_forced_v5_move`, `_stage4_v7_move`, `_vcf_safety_tiers`, `_penalize_within_tiers`) 모두 `src/analysis/mcts_v8.py`의 `mcts_search_v8`·`prepare_root_moves`에서 직접 호출됨을 확인했다. 단, 스택에서 `code`를 찾지 못한 예외 상황에서 오류 대신 조용히 `False`를 반환하는 작은 fail-closed 허점이 있다(아래 minor #2).
- **(b) 스택 균형·예외·재귀·다른 스레드 (`scripts/selfplay_perf_profile.py:74-155`):** 일반 예외 언와인드(`PY_UNWIND`), 중첩/직접·간접 재귀, 제너레이터·코루틴 거부(`NOT_PLAIN = 0x20 | 0x80 | 0x100 | 0x200`), 미닫힘 스택(`finish`), 비대칭 종료(`unbalanced boundary exit`)는 적절히 처리된다. 단, `monitoring(timer)`가 `play_game` 전체를 감싸는 동안 `reset()` 직후 다른 스레드가 경계를 빠져나오는 경우와 콜백 내부 예외 차단 범위가 완전하지 않다(아래 minor #3).
- **(c) `id(code)` 키 안전성 (`scripts/selfplay_perf_profile.py:43-66, 108-109, 130-131`):** 이상 없음. `codes[id(code)] = (code, ...)`가 `code` 객체에 대한 강한 참조를 유지하므로 `codes` 생존 기간 중 해당 `code`가 GC되어 주소가 재사용될 수 없으며, `start`/`end` 양쪽에서 `info[0] is not code`로 객체 동일성까지 이중 확인한다.
- **(d) baseline / timed 비교 타당성 (`scripts/selfplay_perf_profile.py:247-260, 290-299`):** 기록 비교 자체(`h7c_throughput.compare_runs`, `TIME_FIELDS = {'seconds', 'game_seconds'}`)는 `h7c_selfplay.play_game` 기록에 다른 시간 필드가 없으므로 타당하다. 그러나 **동일 워커의 공유 `ValueLeaf._cache` 미격리**로 인해 두 번째 플레이가 100% 캐시 적중(GPU 추론 0회)으로 실행되는 심각한 편향이 있다(아래 blocker #1).
- **(e) `AGENTS.md` 1절·2.7절 준수:** `ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'))` + `run_chunks` + `Progress('s400-perf', ..., log=log)`로 stdout(`flush=True`) 진행 출력 및 1분 하트비트 요건을 충족한다(`scripts/selfplay_perf_profile.py:314-317`). 커밋된 데이터/원시 기보 없음, 변경 파일 3개 모두 `free`, LF 유지.
- **Claude Log 불확실성 (1)–(3) 확인:** (1) `tests/test_selfplay_perf_profile_review.py`에서 클래스 메서드 `FakeValueLeaf.__call__` / `FakeRootPolicy.__call__`에 대해 Python 3.12.3 `sys.monitoring` 이벤트가 정상 발화함을 확인했다(`boundary_calls == 1`). (2) 동결 소스 검증(`tb_v3.check_identity`, `track_b_guard`, `tb_v3_fast5.check_sources`/`check_bound`)은 디스크 원본 파일 해시와 함수 객체 동일성만 보며 `co_code`를 읽지 않고, PEP 669도 읽기 시 비계측 바이트코드를 반환하므로 충돌하지 않는다. (3) "두 번째 플레이의 캐시 온기"는 하드웨어 캐시 수준이 아니라 Python 딕셔너리 메모이제이션(`ValueLeaf._cache`)이므로 순서 교대로 상쇄되지 않는다(blocker #1).

#### 발견 사항

1. **blocker** `scripts/selfplay_perf_profile.py:247-260`, `scripts/selfplay_perf_profile.py:290-299` — 동일 대국의 두 플레이 사이에 공유 `ValueLeaf._cache`를 격리/복원하지 않아 `h6_value_leaf` 비중이 약 절반으로 축소되고 `overhead`가 왜곡됨.
   - **실패 시나리오:** `_init_worker` → `s400.load_s400` (`scripts/selfplay_throughput_s400.py:61`) → `h7c_budget.make_budget_agent` (`scripts/h7c_budget.py:88`) → `h7c_arena._loaded` (`scripts/h7c_arena.py:121-130`)는 워커당 `ValueLeaf` 인스턴스 하나를 모듈 전역 `_MODELS`에 캐시한다. `ValueLeaf` (`src/hybrid/h6_value_leaf.py:34, 65, 74-88`)는 최대 `CACHE_LIMIT = 200_000`개 국면을 `self._cache`에 메모이제이션하며, T-001 10국 실측의 총 `ValueLeaf.__call__` 호출 수는 50,727회(`<< 200_000`)이므로 10국 내내 캐시 비움이 일어나지 않는다. `profile_game`은 동일한 대국을 `baseline`·`timed` 두 번 연속 실행하면서 `_cache`를 복원하지 않으므로:
     - 짝수 국(`game_index = 0, 2, 4, 6, 8`, 전체의 절반; `--games 1`이면 100%)은 `('baseline', 'timed')` 순서로 돌아 `baseline`이 모든 리프 국면을 `_cache`에 채운 뒤, `timed`에서 **`ValueLeaf.__call__`이 100% 캐시 적중(GPU D4 추론 0회)**으로 끝난다. 반면 `RootPolicy` (`src/hybrid/h4_policy.py:59-64`)와 솔버/트리 코드는 캐시가 없어 매번 전체 비용을 지불한다.
     - 결과적으로 `summarize()`가 합산하는 `by_route['tree']['seconds']['h6_value_leaf']`와 `shares['h6_value_leaf']`가 실제의 약 **절반 수준으로 체계적 과소추정**되고 `h4_policy`·`solver_safety`·`rest` 비중이 부풀려져, 편향 없는 비용 분할이라는 T-005의 목표가 무너진다.
     - `overhead = move_seconds / baseline_move_seconds - 1.0` 역시 짝수 국에서는 `timed << baseline`, 홀수 국에서는 `timed >> baseline`이 되어 10국 표본에서 짝수·홀수 국의 트리 수/고유 리프 수 불균형이 모니터링 오버헤드를 압도한다.
   - **실패 테스트:** `tests/test_selfplay_perf_profile_review.py::test_shared_value_cache_contaminates_second_play` (`assert shared_leaf.misses == 2`에서 `1 == 2`로 실패 확인).
   - **수정 제안:** `profile_game`에서 첫 번째 플레이 시작 전에 공유 `ValueLeaf._cache`의 스냅샷(`saved = dict(leaf._cache)`)을 찍고, 두 번째 플레이 직전에 `leaf._cache.clear(); leaf._cache.update(saved)`로 정확히 복원한다(동결 파일 `h6_value_leaf.py`는 수정하지 않고, `agent.base.leaf_value._cache` 또는 `_init_worker`에서 넘기는 캐시 복원 훅으로 처리). 이렇게 하면 같은 대국의 두 플레이는 완전히 동일한 캐시 상태·eviction 지점·GPU 추론 횟수에서 출발해 공정 비교가 성립하고, 서로 다른 대국(`0..N-1`) 간 캐시 누적은 실제 단일 워커 자가대국(`h7c_selfplay.py`)과 동일하게 유지된다. `method` 설명(`scripts/selfplay_perf_profile.py:329-330`)도 이에 맞춰 갱신한다.

2. **minor** `scripts/selfplay_perf_profile.py:98-105` — `BoundaryTimer._selected`가 스택에서 `code` 프레임을 찾지 못해도 오류를 기록하지 않고 `False`를 반환함.
   - **실패 시나리오:** 현재 CPython 3.12/3.13 직접 콜백에서는 `sys._getframe(2).f_code is code`가 성립하지만, 콜백 래핑이나 프레임 깊이 변동으로 `frame`이 `None`까지 올라가면 호출자 제한 경계가 오류 없이 미선택 처리되어 해당 `solver_safety` 시간이 `rest`로 조용히 흘러간다. 또한 `code`가 재귀 호출로 바깥 스택에 이미 있을 때 `frame(2)`가 어긋나면 `while` 루프가 바깥 프레임의 호출자를 잘못 검사한다.
   - **수정 제안:** `frame is None`이면 예외를 발생시켜 `start`의 `except Exception`이 `self.errors`에 기록하게 하거나(fail-closed), `sys._getframe(2).f_code is code`를 직접 확인하고 불일치 시 오류를 기록한다.

3. **minor** `scripts/selfplay_perf_profile.py:107-140` — `BoundaryTimer.end`가 다른 스레드의 경계 종료를 오류 없이 무시하고, 콜백 본문 일부가 예외 보호 밖에 있음.
   - **실패 시나리오:** `monitoring(timer)`는 `play_game` 전체 동안 켜져 있으므로, 다른 스레드가 이전 수의 `finish()` 이후·다음 수의 `reset()` 이전에 경계에 진입한 뒤 다음 수 도중에 빠져나오면 `reset()`이 `start`의 오류를 지운 상태에서 `end` (`line 131`: `threading.get_ident() != self.thread`)가 오류를 남기지 않고 조용히 반환한다. 또한 `start`의 `self.calls`/`self.clock` 구간(`lines 121-126`)과 `end` 전체(`lines 128-139`)에는 `try ... except Exception`이 없어 예외 시 엔진으로 전파될 수 있다(목표 4: 콜백 예외 탈출 금지).
   - **실패 테스트:** `tests/test_selfplay_perf_profile_review.py::test_cross_thread_boundary_exit_after_reset_raises` (`DID NOT RAISE RuntimeError`로 실패 확인).
   - **수정 제안:** `end`에서 `info` 확인과 스레드 확인을 분리해 `threading.get_ident() != self.thread`일 때 `self.errors.append(f'boundary {info[1]} exited on another thread')`를 남기고 반환하며, `start`와 `end` 본문을 `try ... except Exception`으로 감싸 예외가 엔진으로 탈출하지 않게 한다.

4. **minor** `scripts/selfplay_perf_profile.py:294-298` — `_init_worker`가 `REQUIRED_TREE_GROUPS` 외의 미해석 경계(`solver_safety` 12개)를 fail-closed로 막지 않음.
   - **실패 시나리오:** `s400.load_s400`이 실행된 워커에는 `BOUNDARIES`의 14개 함수가 정의된 모든 모듈(`h6_value_leaf`, `h4_policy`, `e4v2_attack`, `mcts_v8`, `puct_value_v1`, `renju.game`, `rt30.fast5`, `mcts_v5`, `mcts_v7`)이 이미 로드되어 있다. 그럼에도 `_init_worker`는 `h6_value_leaf`·`h4_policy` 누락만 오류로 올리므로, 12개 `solver_safety` 경계 중 하나라도 해석에 실패하면 ~25분 실행을 그대로 진행하고 해당 솔버 시간을 `rest`에 섞어 버린다.
   - **수정 제안:** `_init_worker`에서 `unresolved(codes)`가 비어 있지 않으면 즉시 `RuntimeError`를 발생시킨다.

5. **minor** `tests/test_selfplay_perf_profile.py:168-176` — 핵심 경계·불변식 테스트 공백.
   - **실패 시나리오:** `test_broken_invariants_raise_after_the_move`가 실제 스레드 실행 대신 `timer.errors.append(...)`만 수동 호출하며, 클래스 `__call__` 메서드, 공유 `_cache`를 가진 `ValueLeaf`, 자기 재귀 경계, `unbalanced boundary exit`, `still open after select_move` 경로가 테스트되지 않아 blocker #1과 minor #3이 단위 테스트에서 걸러지지 않았다.
   - **수정 제안:** blocker #1 수정과 함께 `tests/test_selfplay_perf_profile_review.py`의 두 시나리오 및 직접 재귀·비대칭 종료 테스트를 본 테스트 스위트에 통합한다.

#### 실행한 검증 명령과 출력

공유 `.venv`(`Python 3.12.3`)에는 `pytest`와 `ruff`가 설치되어 있지 않아(아래 첫 시도 확인), T-001 리뷰 기록과 동일하게 `~/renju-wt/codex/runs/agents/codex/`의 읽기 전용 복사본(`-p no:cacheprovider`, `--no-cache`)으로 허용된 테스트와 `ruff`를 실행했다. GPU·엔진 대국·`~/renju-h6` 수정은 일절 실행하지 않았다.

```text
$ . /home/tack/renju-h6/.venv/bin/activate && python --version && PYTHONPATH=src python -m pytest -q tests/test_selfplay_perf_profile.py
Python 3.12.3
/home/tack/renju-h6/.venv/bin/python: No module named pytest

$ . /home/tack/renju-h6/.venv/bin/activate && ruff check --select E,F --line-length 120 scripts/selfplay_perf_profile.py tests/test_selfplay_perf_profile.py
/bin/sh: 1: ruff: not found

$ . /home/tack/renju-h6/.venv/bin/activate && PYTHONPATH=src:/home/tack/renju-wt/codex/runs/agents/codex/test-deps python -m pytest -q -p no:cacheprovider tests/test_selfplay_perf_profile.py
...........                                                              [100%]
11 passed in 0.35s

$ . /home/tack/renju-h6/.venv/bin/activate && PYTHONPATH=src:/home/tack/renju-wt/codex/runs/agents/codex/test-deps python -m pytest -q -p no:cacheprovider tests/test_selfplay_cprofile.py
.........                                                                [100%]
9 passed in 0.27s

$ /home/tack/renju-wt/codex/runs/agents/codex/ruff/bin/ruff check --no-cache --select E,F --line-length 120 scripts/selfplay_perf_profile.py tests/test_selfplay_perf_profile.py
All checks passed!

$ . /home/tack/renju-h6/.venv/bin/activate && python scripts/agents_pinned.py --changed origin/feat/v9
free    docs/agents/tasks/T-005-perf-profile.md
free    scripts/selfplay_perf_profile.py
free    tests/test_selfplay_perf_profile.py

$ . /home/tack/renju-h6/.venv/bin/activate && PYTHONPATH=src:/home/tack/renju-wt/codex/runs/agents/codex/test-deps python -m pytest -q -p no:cacheprovider tests/test_selfplay_perf_profile_review.py
FF                                                                       [100%]
FAILED tests/test_selfplay_perf_profile_review.py::test_shared_value_cache_contaminates_second_play - assert 1 == 2
FAILED tests/test_selfplay_perf_profile_review.py::test_cross_thread_boundary_exit_after_reset_raises - Failed: DID NOT RAISE RuntimeError
2 failed in 0.18s

$ /home/tack/renju-wt/codex/runs/agents/codex/ruff/bin/ruff check --no-cache --select E,F --line-length 120 tests/test_selfplay_perf_profile_review.py
All checks passed!
```

### 2026-12-07 · antigravity · PASS (re-review, reviewed 764b458)

#### 판정 요약

`PASS` — 1차 리뷰(`959f2cd`)의 **blocker 1건과 minor 4건이 모두 근본적으로 해결**되었고, 2-패스(`run_pass` / `merge_passes`) 재설계에서도 새로운 결함이 발견되지 않았다. V9-D-CONFIRM-1 종료 후 사용자 승인을 거쳐 `feat/v9` 병합 및 데스크톱 실행으로 진행해도 된다.

#### 기존 발견 사항 수정 및 재설계 검증

- **blocker #1 (공유 캐시 오염) → 해결 확인 (`scripts/selfplay_perf_profile.py:261-308, 337-390`):**
  - `run()`이 `MODES = ('baseline', 'timed')`에 대해 `run_pass()`를 각각 호출하며, 각 패스가 `ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'))`로 완전히 새 워커 프로세스를 띄워 `s400.load_s400(*model_args)`를 동일하게 초기화한다.
  - 두 패스 모두 같은 `tasks`(`game_index` 0..N-1)를 같은 순서로 실행하고, 각 대국의 비시간 필드 SHA-256(`record_digest`, `h7c_throughput.untimed`의 canonical JSON)이 일치해야 통과하므로, 대국 `k` 시작 시점에 `ValueLeaf._cache`(워밍업 1국면 + 대국 `0..k-1` 누적, eviction 시점 포함)·에이전트/솔버 캐시·모듈 전역 상태가 두 패스에서 완전히 동일하다.
  - **단일 워커 실행 순서 보장 및 검출:** CPython `ProcessPoolExecutor(max_workers=1)`는 단일 FIFO 큐에서 순차 실행하므로 정상 시 역전이 발생하지 않으며, 설령 역전이나 워커 재기동이 발생해도 `_play_in_worker`가 기록하는 `worker_order`를 `run_pass`에서 `list(range(len(tasks)))`와 대조하고(`line 362-363`), `merge_passes`에서도 양 패스의 `game_index` 순서·`mode`·`digest`를 재검증(`lines 281-291`)해 fail-closed로 차단한다.
  - `baseline` 패스의 `_init_worker`도 `boundary_codes()`와 `unresolved(codes)`를 먼저 검증하되 `play_task(..., 'baseline')`는 `timer=None`으로 `monitoring()`에 진입하지 않으므로, 베이스라인 측정에 계측 오버헤드를 주지 않으면서 경계 누락은 패스 1 시작 직후 즉시 실패한다.
  - `method`(`lines 385-389`)에 두 패스 간 드리프트(항상 `baseline` 우선)를 정직하게 명시했다.
  - `tests/test_selfplay_perf_profile_review.py`의 첫 번째 테스트가 `profile_passes` API로 이식되었는데, 패스당 `FakeValueLeaf` 1개 공유·`boundary_calls == 1`·총 `misses == 2`·`h6_value_leaf >= 0.004` 검증 의미가 원안 그대로 보존되어 통과한다.
- **minor #2 (`BoundaryTimer._selected`, `scripts/selfplay_perf_profile.py:102-110`) → 해결 확인:** `while` 탐색 루프를 제거하고 `sys._getframe(2).f_code is not code`일 때 즉시 `RuntimeError`를 발생시켜 `start()`가 오류로 기록하도록 fail-closed 처리했다(`test_caller_restricted_boundary_off_its_frame_is_an_error` 통과).
- **minor #3 (`BoundaryTimer.start`/`end`, `scripts/selfplay_perf_profile.py:112-154`) → 해결 확인:** `start`·`end` 본문 전체를 `try ... except Exception`으로 감싸 엔진으로 예외가 탈출하지 않게 했고, `end`가 타 스레드 종료 시 `boundary ... exited on another thread`를 기록한다(`test_callback_failure_is_recorded_not_raised`, 그리고 수정 없이 유지된 `test_cross_thread_boundary_exit_after_reset_raises` 모두 통과).
- **minor #4 (`_init_worker`, `scripts/selfplay_perf_profile.py:341-344`) → 해결 확인:** `unresolved(codes)`가 하나라도 있으면(`solver_safety` 12개 포함) 즉시 `RuntimeError`를 발생시키며, `run()`의 불필요한 `unresolved_sets` 분기도 정리되었다.
- **minor #5 (단위 테스트 보강, `tests/test_selfplay_perf_profile.py:208-341`) → 해결 확인:** `CachedLeaf` 패스별 캐시 격리, `merge_passes` 거부 경로, `record_digest` 시간 필드 제외, 자기 재귀, 비대칭/미닫힘 스택, 콜백 실패 기록, 프레임 불일치 테스트가 모두 추가되어 통과한다.
- **기타 점검:** `run_pass`의 두 패스 모두 `run_chunks` + `Progress(f's400-perf-{mode}', ...)`로 `AGENTS.md` 1절(stdout `flush=True`, 1분 하트비트)을 충족하고, `spawn` 인자/반환값 피클링과 임포트 순서도 정상이다.

#### 발견 사항

- 없음 (참고 `nit`: 병합 정리 시 `tests/test_selfplay_perf_profile_review.py`의 독스트링 문구 `"Failing proof tests..."`를 회귀 테스트 설명으로 다듬거나 본 테스트 파일로 합쳐도 무방하다 — 병합 차단 사유 아님).

#### 실행한 검증 명령과 출력

공유 `.venv`(`Python 3.12.3`)에 `pytest`/`ruff`가 없어 1차 리뷰와 동일하게 `~/renju-wt/codex/runs/agents/codex/`의 읽기 전용 복사본(`-p no:cacheprovider`, `--no-cache`)을 사용했다. GPU·엔진 대국·`~/renju-h6` 수정 없음.

```text
$ . /home/tack/renju-h6/.venv/bin/activate && PYTHONPATH=src:/home/tack/renju-wt/codex/runs/agents/codex/test-deps python -m pytest -q -p no:cacheprovider tests/test_selfplay_perf_profile.py tests/test_selfplay_perf_profile_review.py
...................                                                      [100%]
19 passed in 0.37s

$ . /home/tack/renju-h6/.venv/bin/activate && PYTHONPATH=src:/home/tack/renju-wt/codex/runs/agents/codex/test-deps python -m pytest -q -p no:cacheprovider tests/test_selfplay_cprofile.py
.........                                                                [100%]
9 passed in 0.12s

$ /home/tack/renju-wt/codex/runs/agents/codex/ruff/bin/ruff check --no-cache --select E,F --line-length 120 scripts/selfplay_perf_profile.py tests/test_selfplay_perf_profile*.py
All checks passed!

$ . /home/tack/renju-h6/.venv/bin/activate && python scripts/agents_pinned.py --changed origin/feat/v9
free    docs/agents/tasks/T-002-selfplay-scale-research.md
free    docs/agents/tasks/T-005-perf-profile.md
free    scripts/selfplay_perf_profile.py
free    tests/test_selfplay_perf_profile.py
free    tests/test_selfplay_perf_profile_review.py
```
