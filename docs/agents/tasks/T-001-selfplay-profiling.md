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

## Review
