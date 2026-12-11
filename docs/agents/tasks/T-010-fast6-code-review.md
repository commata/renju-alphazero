# T-010: Codex code review of the fast6 implementation (V9-FAST6-1)

| Field | Value |
|---|---|
| Owner | codex |
| Reviewer | claude (merge) / user |
| Base branch | `agent/claude/T-009-fast6-lazy` (review only; no code change on it) |
| Work branch | `agent/codex/T-010-fast6-code-review` (this file's Review section only) |
| Status | open |
| Created | 2026-12-11 by claude (T-009 done criterion "Codex review PASS") |

## Goal

A review verdict (PASS / PASS with minors / BLOCK) on the fast6 code against the approved contract draft v5, before
the user runs any gate on the desktop.

## What to review

- Commit range: `da93be8..839b042` on `agent/claude/T-009-fast6-lazy` (`06eda1c` L, `76d3729` C + installer +
  identity, `37e7e71` gate tools + evidence, `839b042` AGENTS.md + T-009 log). Base: `feat/v9` at `932d727`.
- Contract: `docs/h7r/v9/V9-FAST6-1-draft.md` v5 at `5a182b5` (approved; status line updated in `da93be8`).
  The code must implement it as written; a deviation needs a new approval, so report each one.
- Runtime hash on this checkout (cuda): `638be475...` (`tb_v3_fast6.runtime_hash('cuda')`).

## Order the user will run (desktop, main checkout, after this review and the merge)

1. `(cd src && python -m rt30.treecore.build --if-stale)`; `scripts/check_track_b_frozen.py` (fast6 runtime PASS,
   evidence PENDING).
2. G0-b: `scripts/fast6_g0.py shadow` (CUDA, canonical models, every timing position, budgets arena and S400; frozen
   loop answers, lazy loop with the counted C generator alongside; writes the tree positions file).
3. G0-c: `scripts/fast6_g0.py candidates` (CPU, 200,000 random positions seed 8707, the two corpus files, G0-b's
   tree positions; three-way list comparison).
4. G1: `scripts/fast6_g1.py` (E4-v2 arena replay, E arm, both seeds, on fast6; own comparator).
5. G2: `scripts/fast6_g2.py` (seed 8800, cycle 1, index 10-69, passes fast5 / fast6 / lazy / candidates, 6
   workers, S400 400 / 800; metric sum of `plies[].seconds` over `route == 'tree'`; pass if fast6 / fast5 <= 0.60).
6. Records committed under `docs/h7r/v9/V9-FAST6-1/`; `check_fast6_evidence()` must pass.

## Where I am least sure (please look first)

1. `src/rt30/treecore/tree_core.c` against `search/mcts_v321.py:_search_candidates_v321` and the fast5-bound pattern
   function (`rt30.fast_extensions`): scores, both sort keys, the legality test (`legal_for`), the fallback
   conditions (None -> frozen Python). Integer-only; ties broken by (row, col).
2. `src/analysis/puct_value_lazy.py` against `puct_value_v1.search_tree_puct_value` and `puct_v8._expand`: the
   childless re-expansion, the stats, and that value calls happen in the same order.
3. `src/rt30/fast6.py` `PATCH_SITES` / `install` / `uninstall` / `frozen_bindings`: a site missed, or a fast5
   process that could carry a fast6 binding.
4. The G0-b counter rule in `scripts/fast6_g0.py shadow_search` (calls == deferred + childless re-expansions;
   at least one native list over the run) and the G0-a comparison rules (`compare_trees`, `compare_stats`).
5. `scripts/fast6_g2.py`: S400 budget check in every pass, a fresh process per pass, identity fields checked per
   pass then left out of the content comparison, and the metric.
6. `src/analysis/tb_v3_fast6_evidence.py`: does every record field it reads exist in what the tools write
   (`runtime_identity()` is splatted into every record), and can a record from another runtime hash or a dirty tree
   pass.

## Write scope

- This file's Review section. Findings with a failing test may go on the work branch as a new test file
  `tests/test_fast6_review.py` (not merged unless claude adopts it).

## Forbidden

- Any change to the T-009 files (every `FAST6_SOURCES` file and `tb_v3_fast6.py` are in the runtime hash).
- Running any gate stage or writing a record under `docs/h7r/v9/V9-FAST6-1/`.
- GPU use on the desktop while a run is active (AGENTS.md 2.2).

## Done criteria

- [ ] Review section filled with a verdict and findings (severity, `file:line`, failure scenario, suggested fix or
      failing test), and the commands run with their results.

## Context

- `docs/agents/tasks/T-009-fast6-lazy.md` (Log: what was verified in the cloud container, and what was not).
- Tests: `PYTHONPATH=src:. python -m pytest -q tests/test_fast6.py` (41 tests; needs the tree core built).

## Log

- 2026-12-11 claude: opened.
- 2026-12-12 claude: merged `76556e0` into `agent/claude/T-009-fast6-lazy`, reproduced the findings and fixed
  them (T-009 Log, draft section 11 2026-12-12). `tests/test_fast6_review.py` passes 17 / 17. The V9-D1 finding
  (5) is handled on the fast6 side; the corrected draft section 3 (v6) waits for the user. Ready for a re-review.

## Review

### 2026-12-12 · Codex · BLOCK

리뷰 완료. `839b042`의 `da93be8..839b042`를 `feat/v9` `932d727`과 승인된 v5 `5a182b5`에 대조했다.
CUDA runtime hash는 `638be47598f6`으로 확인했다. 이 Review와 `tests/test_fast6_review.py`를 같은 리뷰
커밋에 넣었다. 데스크톱 공식 게이트 시작 조건은 아래 지적 수정과 재검토다.

#### 지적

1. **blocker · `scripts/fast6_g0.py:208`, `:444`, `:480`, `:651`, `scripts/fast6_g1.py:213`, `:246`, `scripts/fast6_g2.py:380`**
   §5의 공식 실행 판정에 실행 모드와 재개 행의 출처가 빠져 있다. 깨끗한 worktree에서 지정된
   `--stand-in --device cpu --allow-dirty --limit 2 --stride 700` 명령이 `G0B_PASS`와 종료 코드 0을
   반환했다. 기존 `test_shadow_run_end_to_end`도 그 결과로 실패했다. 실제 모델을 사용한다고 가정한
   단위 재현에서는 dirty G0-b의 JSONL을 같은 HEAD의 clean 실행에 넘기면 새 작업 0건으로 공식 PASS를
   얻었다. G0-c와 G1의 fingerprint에도 commit, dirty, practice 상태가 빠져 같은 재개 경로가 있다.
   `--allow-dirty` 및 샘플·대용 입력은 판정에 반영하고, 재개 행마다 출처를 고정해 공식 실행과 연습
   실행을 분리하라. 입력·도구·빌드·Git 상태가 실행 중 변하는 경우에도 공식 결과를 차단하라.

2. **major · `src/analysis/tb_v3_fast6_evidence.py:85`, `:93`–`:131`**
   §2.1·§5·§6의 증거 검사에서 기록의 파일 존재와 선언된 일부 집계만 검증한다. G0-c 실제 무작위
   비교 수를 1로 바꾸거나, G1 `runs`를 아레나에 없는 SHA만 담은 파일로 바꾸거나, G2 `tree_ratio`를
   `NaN`으로 바꿔도 전체 인증이 통과했다. G1의 `move_mismatches`와 `decision_mismatches`가 없어도
   값이 거짓으로 평가되며, G2의 fast5·L·C 패스, 60판 동일성 집계, G0-c의 corpus·tree 실제 비교 수와
   사전 고정된 C 표본 정보도 검사하지 않는다. G0-b도 실제 처리 국면 수를 확인하지 않고, 입력 파일
   자체가 없을 때 `positions_sha256=None`과 `_sha(...) is None`이 일치한다. 네 JSON이 HEAD에
   있는지도 확인하지 않아 작업 디렉터리에만 있는 기록을 인증한다. 필요한 항목의 값과 타입, 원본
   SHA와 실제 처리 수, 모든 패스 및 동일성, 유한한 비율과 커밋된 기록을 검증하라.

3. **major · `scripts/fast6_g2.py:172`, `:279`–`:320`, `scripts/h7c_selfplay.py:175`**
   §5 G2의 identity는 완료된 worker의 런타임에서 얻지 않고 부모가 task에 넣은 값을
   `play_game`이 그대로 복사한다. 각 factory에는 바인딩과 400/800 확인이 있으나 결과 identity 비교
   자체는 측정 패스의 독립 검증이 아니다. 또한 C 진단 패스 전체를 빠뜨리거나 fast5의 한 행에
   `diagnostic_parts=['candidates']`를 넣거나 fast6의 tree ply 시간을 `NaN`으로 바꿔도 `analyze`가
   `G2_PASS`를 반환한다. 기준 tree 시간이 0이면 판정 대신 0으로 나눈다. worker에서 확인한 패스
   identity를 기록하고, 네 패스와 패스별 identity 필드의 유무, 유한한 시간과 양의 분모를 검증한 뒤
   내용 비교와 속도 판정을 하라. 실제 풀은 `spawn`으로 패스마다 생성하며, 속도 지표는 계약대로
   `route == 'tree'`인 `plies[].seconds`를 합산한다.

4. **major · `scripts/fast6_g1.py:49`–`:63`, `:120`**
   §4의 허용 항목 이외에는 키의 존재도 일치해야 한다. 기준의 `tree.optional=null`을 결과에서 빼면
   양쪽 `.get()`이 `None`이어서 통과한다. 비정상 카운터 `nn_calls=NaN`도 비교기 자체에서는
   상한 위반을 검출하지 않으며 집계의 `int()`에서 예외가 난다. 정확한 키 집합을 비교하고, 두 카운터가
   모두 존재하는 구간에서 음이 아닌 정수인지 검사해 유효하지 않은 값을 기록 불일치로 집계하라.

5. **major · `src/analysis/tb_v3_fast6.py:86`–`:99`, `src/rt30/fast6.py:81`, `src/analysis/v9_d1_runtime.py:64`–`:81`**
   L만 설치한 뒤 C 별칭 여섯 곳 중 한 곳에 C를 끼우면 `check_bound(('lazy',))`가 통과한다.
   `installed_parts()`는 모든 별칭이 바뀐 부분만 표시하기 때문이다. G2 진단은 선택한 부분의 모든
   호출 지점과 선택하지 않은 부분의 동결 호출 지점을 각각 확인해야 한다. 별도로 §3의 V9-D1 격리
   설명도 실제 호출 경로와 다르다. 둘 다 설치한 프로세스에서 V9-D1의 `check_runtime('cuda')`가
   통과해 fast5 기반 runtime hash를 반환한다. V9-D1도 같은 `MCTSV8Agent`를 사용해 패치가 적용될
   수 있다. 재현은 runtime 검사까지 수행했다. 실제 대국은 돌리지 않았다. 동결 파일을 수정하려면
   별도 승인 범위를 정하고, 그 전에는 진입점에서 검증된 프로세스 격리를 강제하라.

6. **major · `src/rt30/treecore/build.py:46`–`:57`, `scripts/fast6_g0.py:428`, `:632`**
   `build_info.json`에서 `modules`를 비우면 확장 모듈 해시 검사를 건너뛰고 `stale()`이 정상으로
   답한다. 이식된 `forbidden.c`와 C 파일 SHA가 맞아도 실제 로드할 바이너리가 기록과 일치한다고
   보장할 수 없다. 또 G0-b/G0-c는 native import 가능 여부만 먼저 확인한다. 외부 동결 검사
   사전 실행을 빠뜨리면 stale 바이너리로도 차분을 진행한다. 예상 확장 파일명과 해시를 필수로,
   G0의 소스와 빌드 검사를 실행 전 조건으로 두고 그 결과를 증거에 연결하라.

7. **major · `scripts/fast6_g0.py:176`–`:197`**
   JSONL 마지막 줄을 `{\"id\":`에서 끊고 같은 작업을 재실행하면 새 JSON이 그 줄에 이어 붙는다.
   그다음 재개가 두 조각 모두를 건너뛰어 방금 끝난 작업을 다시 잃는다. 중간의 손상 행도 조용히
   건너뛴다. append 전에 잘린 마지막 행을 정리하거나 일관된 방식으로 줄 경계를 복구하고, 중간
   손상과 충돌하는 중복 키는 명확히 실패 처리하라.

8. **major · `scripts/fast6_g0.py:500`–`:535`**
   §5 G0-c의 돌 수·차례 균등 표본은 실패한 게임마다 목표 돌 수와 패리티를 다시 뽑는 방식에서
   유지되지 않는다. 8수 목표 대국이 4수에 끝나도록 만든 재현에서 재추첨된 6수 국면을 얻었다.
   10% 추가 비교도 정확한 표본 수 대신 베르누이 추출을 한다. 20만 개의 항목으로 실행한 대용
   국면 시험에서 2만 개와 달랐다. 목표 층과 2만 개 추가 비교 대상을 먼저 고정하고, 실패한
   대국은 같은 층에서 다시 생성하라. 실제 크기별 편향의 크기는 측정하지 않았다.

9. **minor · `scripts/fast6_g0.py:108`–`:120`, `tests/test_fast6.py:97`–`:110`, `:345`–`:377`**
   §5 G0-a의 `skipped_expansions` 진단이 빠지면 비교기가 기댓값을 기본값으로 써서 통과한다.
   또한 L의 무작위 예산 격자는 24개 시도이며, C의 무작위 차분도 수백 국면으로 계약의 L 수백·C
   수천 국면보다 작다. 진단 필드를 명시적으로 요구하고 각 예산의 실제 국면 수를 고정하라.

10. **minor · `src/rt30/fast6.py:87`–`:105`, `:126`, `src/rt30/treecore/tree_core.c:34`–`:52`, `:397`–`:414`, `src/analysis/puct_value_lazy.py:29`**
    §1.2·§2.1·§2.3의 문구와 다른 구현이 있다. 설치의 동결 별칭 검색은 `src/`만 보므로 다른
    경로에 로드된 모듈의 동결 별칭은 탐지하지 않는다. 알려진 엔진 별칭 여섯 곳은 모두 포함된다.
    `rt30.fast6.install(('lazy',))` 단독 호출은 트리 빌드를 검사하지 않는다. 상위 런타임 설치기는
    설치 후 검사한다. C 표는 import 때 채우는 전역 배열이며 계약은 컴파일 시 상수를 지정한다.
    C 공개 함수에 시험용 `tables()`가 추가됐다. L의 `child_priors`는 동결 `_expand`를 통해
    호출하며 직접 import하지 않는다. 요구된 동작과 인터페이스를 맞추거나 이 차이들을 승인 범위에
    명시하라. 이 항목에서 실제 엔진 출력 차이는 재현하지 않았다.

11. **minor · `scripts/fast6_g0.py:558`–`:567`, `docs/h7r/v9/V9-FAST6-1-draft.md:350`**
    G0-c의 `exceptional` 집계는 종국과 초기만 세어 `radius<0`, `limit<1`, 돌 없는 비초기 판 등
    계약의 다른 예외를 부족한 지역 후보와 구분하지 않는다. 공식 corpus 두 개의 수순 5,107개는
    모두 재생됐다. 정규 게이트의 체크포인트·이전 기록·clean 확인과 CLI 인자를 한곳에서 확인할
    §10의 데스크톱 실행 절차는 아직 자리표시자다. 예외 분류를 일치시키고 운영 절차를 채우라.

#### 두 탐색 구현에서 확인한 동작

- C의 1차 키 `(-지역 점수, 중앙 맨해튼 거리, row, col)`와 2차 키 `(-우선 점수, *1차 키)`를
  Python과 대조했다. 흑 합법 검사는 동결 `forbidden.c`를 사용하며, 백 우선 점수에서 상대 흑의
  금수도 확인한다. fast5의 두 칸 확장 규칙은 앵커 연속 구간에 이어 붙일 수 있는 양끝 빈칸만
  남긴다. C의 ±4 스캔은 같은 거리 제한, 앵커 포함 및 흑 5/백 5 이상 조건으로 같은 집합을
  센다. 지역 합법 수가 `2*limit` 미만이면 Python이 보충한다. 종국, 초기, 빈 판, 비정수·범위 밖
  인자, 다른 모양의 판도 원본 경로다. 비교한 국면에서 후보·정렬 키의 차이는 발견하지 못했다.
- L은 루트 선확장 뒤, 첫 방문에 평가하고 재선택 직전에 확장한다. 자식 없는 지연 확장을 같은
  방문에서 중복 호출하지 않으며 이후 방문에는 재확장한다. 인자 검사, 백업, undo 및 루트 동점
  정렬이 동결 루프와 대응한다. 400회 재현에서 자식 없는 재확장을 거치면서 value 입력의 전체
  순서와 루트 결과가 일치했다. G0-b의 호출 수 검산은 `deferred_expansions +
  childless_reexpansions`로 하고, 실제 C 후보 호출 하한은 실행 전체에 적용한다.

#### 실행 및 결과

- AGENTS.md §2.2 `pgrep` 시작 전 `idle`. `source ~/renju-h6/.venv/bin/activate` 후 `(cd src &&
  python -m rt30.native.build --if-stale && python -m rt30.vcfcore.build --if-stale && python -m
  rt30.treecore.build --if-stale)` 성공. 세 빌드 모두 최신이었다.
- 공유 venv에 `pytest`와 `ruff`가 없었다. `uv pip install --python ~/renju-h6/.venv/bin/python
  --target runs/agents/codex/t010/tools pytest ruff`로 worktree의 무시 경로에만 설치했다.
- `PYTHONPATH=src:.:runs/agents/codex/t010/tools python -m pytest -q tests/test_fast6.py`는
  `40 passed, 1 failed`. 깨끗한 트리에서 `G0ToolTest.test_shadow_run_end_to_end`가 종료 코드 0을
  받아 실패했다.
- `PYTHONPATH=src:.:runs/agents/codex/t010/tools python -m pytest -q tests/test_fast5.py
  tests/test_h7_timing.py`는 `17 passed`.
- `python scripts/check_track_b_frozen.py`는 worktree 기본 체크포인트 경로 두 곳이 없어 종료 코드
  1이었다. `--policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint
  /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`를 붙여 재실행했고 전체 PASS였다. Torch가 있는
  환경에서 `code` 56, `tb-v3 code` 63, `v9-d1 code` 73 파일이 모두 PASS였다. `tb-v3 fast6 runtime`
  PASS, `tb-v3 fast6 evidence` PENDING, 다른 검사도 PASS였다.
- `PYTHONPATH=runs/agents/codex/t010/tools python -m ruff check --select E,F --line-length 120
  scripts/fast6_g*.py src/analysis/puct_value_lazy.py src/analysis/tb_v3_fast6*.py src/rt30/fast6.py
  src/rt30/treecore/*.py tests/test_fast6.py tests/test_fast6_review.py`는 PASS.
- `PYTHONPATH=runs/agents/codex/t010/tools python scripts/fast6_g0.py shadow --stand-in --device cpu
  --allow-dirty --limit 2 --stride 700 --positions-out runs/agents/codex/t010/tree.jsonl.gz --output
  runs/agents/codex/t010/shadow.json` 완료. 탐색 2, lazy native 42, fallback 0, 불일치 0, 고유 확장
  국면 400. 연습인데 `G0B_PASS` 및 종료 코드 0을 반환했다.
- `PYTHONPATH=src:.:runs/agents/codex/t010/tools python -m pytest -q tests/test_fast6_review.py --tb=no`
  는 `1 passed, 16 failed`였다. value 순서 비교는 통과했고 회귀 사례 16개는 검토 대상에서 실패했다.
  게이트 관련 실행은 단위 시험의 모의 기록과 worktree의 연습 출력만 사용했다.

판정 **BLOCK** · 검토 대상 `839b042`.
