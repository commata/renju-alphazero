# T-001: S400 self-play cost profile and steady-state throughput tool

| Field | Value |
|---|---|
| Owner | codex |
| Reviewer | claude |
| Base branch | `feat/v9` |
| Work branch | `agent/codex/T-001-selfplay-profiling` |
| Status | review |
| Created | 2026-12-06 by claude (user request: three-agent setup) |

## Goal

Two measurement tools for `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5, written and unit-tested now, run on the
desktop only after the V9-D-ARENA-1 run has finished:

1. a profiler that plays a few S400 TB-V3 self-play games under `cProfile` and reports how the tree-move time
   splits into value-network calls, policy calls, solver / safety checks and the rest (Python);
2. a steady-state throughput sweep for S400 self-play over worker counts (6 / 8 / 10 / 12 / 14) that fixes the
   measurement flaws recorded in `docs/h7-c1.md` (2026-10-23 review): at least workers x 8 games per setting, timing
   starts when every worker is ready, and every worker count must play identical games.

## Write scope

- `scripts/selfplay_cprofile.py` (new)
- `scripts/selfplay_throughput_s400.py` (new)
- `tests/test_selfplay_cprofile.py`, `tests/test_selfplay_throughput_s400.py` (new)
- this task file (Log)

## Forbidden

- Every PINNED file (`python scripts/agents_pinned.py`), in particular `scripts/h7c_selfplay.py`,
  `scripts/h7c_throughput.py` (import them, do not edit) and all engine / runtime files.
- GPU runs while a run is active (AGENTS.md 2.2). Unit tests must run on CPU with fake agents.
- Run seed: use the throughput seed 8800 only, as `scripts/h7c_selfplay.py` reserves it for measurements.

## Done criteria

- [x] Both tools follow AGENTS.md section 1 (progress to stdout with `flush=True`, results collected as they
      complete).
- [x] The profiler output groups cumulative time by module families (`h6_value_leaf` / `h4_policy` / solver modules /
      rest) and per route, as JSON.
- [x] The sweep refuses to report a throughput when the games differ between worker counts.
- [x] Unit tests pass on CPU; `ruff check --select E,F --line-length 120` clean.
- [x] A desktop run command for each tool in this file, to run after the arena.

## Context

- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6 (tree moves are 95.4% of self-play time).
- `scripts/h7c_selfplay.py`, `scripts/h7c_throughput.py`, `scripts/h7c_budget.py` (`make_budget_agent`).
- `docs/h7-c1.md` "재현성 · 처리량 결과 검토" (2026-10-23).

## Log

- 2026-12-07 codex — 구현 커밋 `ee904957219c406b1d994dffe8b17ef7d5fc998e`에 `scripts/selfplay_cprofile.py`,
  `scripts/selfplay_throughput_s400.py`, `tests/test_selfplay_cprofile.py`, `tests/test_selfplay_throughput_s400.py`를 추가했다.
- README 1.3 점검 결과는 WSL ext4, `core.autocrlf` 미설정, CRLF 0개, 시작 시 `git status --short` 출력 없음이다.
  fast4 및 fast5 네이티브 모듈을 작업 트리에 빌드했고 `check_track_b_frozen.py`는 동결 모델 두 개를 포함해
  `Track B frozen checks PASS`를 반환했다.
- 완료 기준 5개를 충족했다.
  - 두 도구 모두 결과를 완료 순서대로 수집하고 stdout에 완료 수, 비율, 경과 시간, ETA를 `flush=True`로 출력한다.
  - 프로파일러는 최종 route별 `select_move`의 cProfile 누적 시간을 value, policy, 솔버·안전 검사, 나머지로 분할한다.
    네트워크 어댑터 시간에는 전처리, 추론, 캐시 접근과 하위 호출이 포함된다.
  - 스윕은 run seed 8800, cycle 1의 동일한 112국을 기본 5개 설정에 사용한다. 각 설정의 모든 워커가 모델을 예열한
    뒤 계시를 시작하고, 시간 필드를 제외한 대국 기록이 하나라도 다르면 실패 상세만 저장하고 종료 코드 1을 반환한다.
  - 가짜 에이전트 CPU 테스트 7개와 Ruff 검사가 통과했다. 공유 가상환경에 없는 검사 도구는 작업 트리의
    `runs/agents/codex/`에 설치해 사용했다.
  - 아래에 데스크톱 명령을 기록했다. 실제 GPU 대국과 계약 단계의 실행은 보류했다.

```text
$ python -m pytest -q tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
.......                                                                  [100%]
7 passed in 1.57s
$ ruff check --select E,F --line-length 120 scripts/selfplay_cprofile.py scripts/selfplay_throughput_s400.py tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
All checks passed!
```

- 데스크톱에서는 V9-D-ARENA-1 종료 후 다른 러너가 없는 상태에서 아래 순서로 실행한다. 모델 입력은
  R3-S400-ACTOR-1 c1의 H3 policy 및 H7-c c5 value를 사용하고, 결과는 이 작업 트리에 저장한다.

```bash
cd ~/renju-wt/codex
source ~/renju-h6/.venv/bin/activate
pgrep -af 'v9_d_arena|_run\.sh|v9_observe|v9_d0|h7r_|h7c_|run_mcts_v8_benchmark' || echo idle
(cd src && python -m rt30.native.build --if-stale && python -m rt30.vcfcore.build --if-stale)
python scripts/check_track_b_frozen.py --no-models
t001_policy="$HOME/renju-h6/runs/h3_policy_64x4/best.pt"
t001_value="$HOME/renju-h6/runs/h7c/c5/value/best.pt"
python -u scripts/selfplay_cprofile.py --games 10 --device cuda \
  --policy-checkpoint "$t001_policy" --value-checkpoint "$t001_value" \
  --output runs/agents/codex/t001/cprofile.json
python -u scripts/selfplay_throughput_s400.py --workers 6 8 10 12 14 --device cuda \
  --policy-checkpoint "$t001_policy" --value-checkpoint "$t001_value" \
  --output runs/agents/codex/t001/throughput.json
```

- 열린 질문은 없다. Claude 리뷰와 데스크톱 측정이 남았다.

- 2026-12-07 codex — 수정 커밋 `3a87dec949347c3a629d0ecfdcb4e7e0f9194edc`에서 route별 경계 호출 수를
  JSON에 기록하고, `tree`에서 value 또는 policy 호출이 0이면 보고서 작성을 중단하도록 했다. 집계에 포함되는 경계
  사이의 직접 호출도 오류로 처리한다. 기존 코드에서 회귀 테스트 3개의 실패를 확인한 뒤 아래 검증을 통과했다.
  `method`에 cProfile의 Python 실행 시간 편향을 명시했다. 데스크톱 측정은 사용자 결정 대기 중이며 추가 질문은 없다.

```text
$ python -m pytest -q tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
..........                                                               [100%]
10 passed in 1.55s
$ ruff check --select E,F --line-length 120 scripts/selfplay_cprofile.py tests/test_selfplay_cprofile.py
All checks passed!
```

- 2026-12-07 claude: merged into `feat/v9` with the user's OK (merge `85bc159`). The desktop GPU run waits for the
  user's decision.

- 2026-12-07 codex — 데스크톱 프로파일 중단을 수정했다. 구현 커밋 `cb005daa178f9f60db833bacbd208504eecaf898`.
  `select_move` 루트 누적 시간으로 분모를 계산하고, route별 `move_seconds`와 `total_tt`를 모두 남긴다.
  루트 누락, 경계 간 직접 호출, 허용 오차를 넘은 음수 잔차에는 예외를 낸다. CPU 시험에서는 기본 cProfile 설정으로
  첫 수의 루트가 누락되는 현상도 확인했다. 네이티브 호출의 개별 계측을 꺼서 그 시간을 감싸는 Python 호출에 포함했다.
  기존 8번째 수의 pstats 덤프에서 `move_seconds=2.377084`, `total_tt=2.373067`, `rest=0.000448`초를 확인했다.
  아래 CPU 시험에서도 같은 seed와 game index의 8번째 수를 통과했다. GPU 재실행과 검토가 남았다.

```text
$ python -m pytest -q tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
..............                                                           [100%]
14 passed in 1.58s
$ ruff check --select E,F --line-length 120 scripts/selfplay_cprofile.py tests/test_selfplay_cprofile.py
All checks passed!
$ CUDA_VISIBLE_DEVICES='' python -u runs/agents/codex/t001_cpu_smoke.py
profiled move 1/8: tree
profiled move 2/8: tree
profiled move 3/8: tree
profiled move 4/8: stage4
profiled move 5/8: tree
profiled move 6/8: tree
profiled move 7/8: stage4
profiled move 8/8: own_vct2
{"device": "cpu", "cpu_count": 1, "run_seed": 8800, "cycle": 1, "game_index": 0, "profiled_moves": 8, "move_8_route": "own_vct2", "move_seconds": 2.063388, "total_tt": 2.058874, "rest_seconds": 0.000451, "elapsed_seconds": 63.95}
```

```text
$ python scripts/agents_pinned.py --changed origin/feat/v9
free    docs/agents/tasks/T-001-selfplay-profiling.md
free    scripts/selfplay_cprofile.py
free    tests/test_selfplay_cprofile.py
```

## Review

### 2026-12-07 · claude · PASS with minors (reviewed `8549ccc`, `ee90495`)

Verification run by the reviewer in `~/renju-wt/codex` (the shared venv has no pytest / ruff; the worker-installed
copies under `runs/agents/codex/` were used):

```text
$ PYTHONPATH=runs/agents/codex/test-deps python -m pytest -q -p no:cacheprovider tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py
7 passed in 1.56s
$ runs/agents/codex/ruff/bin/ruff check --no-cache --select E,F --line-length 120 <the four files>
All checks passed!
$ python scripts/agents_pinned.py --changed origin/feat/v9
free (all five files); CRLF 0
```

Checked and fine: every profiler boundary names an existing function (`prepare_root_moves` and `mcts_search_v8` are
in `analysis/mcts_v8.py`, matching the caller filter at `selfplay_cprofile.py:56`); fast5 rebinds
`mcts_v8._find_vcf_with_stats` to `rt30/fast5.py:find_vcf_with_stats` by `setattr`, so that boundary matches;
`Progress.started` and the workers' end stamps are both `perf_counter` (CLOCK_MONOTONIC, comparable across processes
on Linux); timing starts only after every worker has loaded and primed both models; `compare_runs` pairs games by
`game_index` and drops time fields; the sweep returns `SWEEP_REPRO_FAIL`, no throughput rows and exit 1 when any worker
count differs; default games = 14 x 8 = 112, identical for all counts; seed 8800 via `selfplay.MEASURE_SEED`.

- **minor** `scripts/selfplay_cprofile.py:50` — a boundary that never matches contributes 0 and its time silently
  lands in `rest`. Scenario: the value or policy is reached through another callable (a renamed method, or a batched
  path such as `tb_v3_net_v2`), and the report shows `h6_value_leaf` 0% on the tree route and still exits 0.
  Fix: record per-boundary call counts in the JSON and raise when the tree route has zero value or policy calls;
  add a test with a fake agent whose tree route makes no value call.
- **minor** `scripts/selfplay_cprofile.py:58` — overlap is caught only when the boundaries' sum exceeds the move
  time. Scenario: one selected boundary calls another (e.g. a solver boundary that calls the value leaf); the nested
  time is counted twice and `rest` shrinks, with no error while the total stays below `total_tt`.
  Fix: raise when any selected boundary has a direct caller edge from another selected boundary in `stats.stats`
  (the callers dict already holds those edges); add a test.
- **nit** `scripts/selfplay_cprofile.py:131` — cProfile inflates Python-heavy work (tree bookkeeping in `rest`) more
  than native VCF or GPU time, so the shares are biased. Say so in `method`, or also record the un-profiled
  `select_move` wall time per route from a separate pass.
- **nit** T-001 Done criteria checkboxes are still unticked although the Log says all five are met.

Sent back to codex for the two minors. Desktop GPU run: waits for the user's decision.

### 2026-12-07 · claude · PASS (follow-up, reviewed `3a87dec`, `9467f8a`)

Both minors and both nits are fixed: per-boundary call counts are in the JSON, a tree route with no value or policy
boundary call raises, a direct caller edge between two selected boundaries raises (caller-restricted boundaries keep
only their allowed caller edges, so shared helpers under another boundary are still excluded, as intended), and
`method` states the cProfile bias. Reviewer re-run in `~/renju-wt/codex`: pytest `10 passed in 1.57s`, ruff E,F
`All checks passed!`, `agents_pinned --changed origin/feat/v9` all five files `free`, CRLF 0. Ready for the user's
merge decision; the desktop GPU run waits for the user.

### 2026-12-07 · claude · PASS (desktop failure fix, reviewed `cb005da`, `f043ecc`)

The desktop run stopped with `overlapping cProfile boundaries exceeded move time`. Claude's CPU diagnostic reproduced
it at game 0 ply 8 (`own_vct2`): root `select_move` cumulative 2.3771 s, `total_tt` 2.3731 s, boundary sum 2.3766 s,
i.e. no overlap; `total_tt` was the wrong denominator on a move the solver boundaries cover almost entirely. The fix
uses the root call's cumulative time, a 0.1% tolerance, keeps the direct-edge overlap check, records `move_seconds` and
`total_tt` per route, and profiles with `builtins=False` (native call time stays in its Python caller; every boundary
is a Python function). Reviewer re-run in `~/renju-wt/codex`: pytest `14 passed in 1.58s`, ruff `All checks passed!`.
Codex's CPU smoke run passes ply 8 with rest 0.000451 s. Ready for the desktop rerun.

### 2026-12-07 · claude · PASS (follow-up 2, reviewed `cb005da`, `f043ecc`; merged as `c1bc7e1` with the user's OK)

Checked: shares now divide by the root `select_move` cumulative time (`root_stats[3]`), which is the measured move
time, instead of `total_tt` (sum of self times, which `builtins=False` and missing native entries make smaller);
`code.co_filename / co_firstlineno / co_name` of the bound method matches the pstats key; `builtins=False` keeps
native time (torch, ctypes VCF core) inside the Python boundary that calls it, so the boundaries still partition the
move; the root-missing, overlap and large-negative-residual checks still raise, and small negative residuals are
clamped and documented in `method`. Reviewer run on `f043ecc`:
`PYTHONPATH=src python -m pytest -q tests/test_selfplay_cprofile.py tests/test_selfplay_throughput_s400.py` →
`14 passed`; `ruff check --select E,F --line-length 120` on the two changed files → `All checks passed!`;
`agents_pinned --changed origin/feat/v9` → all `free`; LF only.

Desktop profile (user run, `f043ecc`, cuda, run seed 8800 cycle 1, 10 games, one worker, H3 policy + H7-c c5 value,
TB-V3 `d0ef0da6b8b9` fast5), 342 moves, 25.6 min:

| route | moves | time share | s / move (profiled) | value | policy | solver / safety | rest |
|---|---:|---:|---:|---:|---:|---:|---:|
| tree | 145 | 93.9% | 9.93 | 6.4% | 14.5% | 13.9% | 65.2% |
| own_vct2 | 7 | 4.1% | 8.89 | 3.1% | 12.2% | 25.6% | 59.2% |
| stage4 | 62 | 1.8% | 0.455 | 0 | 0 | 99.5% | 0.5% |
| others (stage1-3, 5, own_vct, own_vcf) | 128 | 0.2% | ≤ 0.41 | 0 | 0 | ≥ 87% | ≤ 13% |

Tree boundary calls over 145 moves: policy 68,721 (474 / move), `exact_leaf` 68,576, value 50,727 (350 / move);
each once-per-move safety boundary 145. The route mix agrees with the plan's section 6.1.1 (tree 95.4%).

Reading: under cProfile the network calls are about 21% of tree time and Python tree work ("rest") 65%, but cProfile
inflates Python-heavy work, so 65% is an upper bound and 21% a lower bound for the network. Profiled tree moves take
9.9 s against about 4.5 s un-profiled (6 workers, D arena), so the overhead is at least 2x and falls mostly on
"rest". An unbiased split needs timing without cProfile (perf_counter around the same boundaries, or the same games
with the network results cached); open as a follow-up before choosing between batched inference and a native tree.
