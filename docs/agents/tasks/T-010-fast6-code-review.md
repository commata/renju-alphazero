# T-010: Codex code review of the fast6 implementation (V9-FAST6-1)

| Field | Value |
|---|---|
| Owner | codex |
| Reviewer | claude (merge) / user |
| Base branch | `agent/claude/T-009-fast6-lazy` (review only; no code change on it) |
| Work branch | `agent/codex/T-010-fast6-code-review` (this file's Review section only) |
| Status | closed (2026-12-13): PASS with minors (`08480b6`), merged as `bbb43ae` |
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
- 2026-12-13 claude: fixed the third re-review (`3c2fc7a`), see T-009 Log and draft section 11. Changed one line
  group in `tests/test_fast6_review.py::test_g1_evidence_rejects_an_unknown_game_key`: the fixture now carries the
  real game keys, so the test moves one real key to a game that does not exist instead of parsing `g{i}` keys.
- 2026-12-13 claude: fixed the fourth re-review (`4980a83`), see T-009 Log and draft section 11.
- 2026-12-13 claude: fixed the fifth re-review (`9e07a86`), see T-009 Log and draft section 11.
- 2026-12-13 claude: fixed the sixth re-review (`87e8bcf`), see T-009 Log and draft section 11.
- 2026-12-13 claude: seventh re-review PASS with minors; minors fixed in the draft wording only (no code change).
- 2026-12-13 claude: closed. Merged as `bbb43ae`; the four desktop gates passed on that code (draft section 6.1).
- 2026-12-12 claude: merged `76556e0` into `agent/claude/T-009-fast6-lazy`, reproduced the findings and fixed
  them (T-009 Log, draft section 11 2026-12-12). `tests/test_fast6_review.py` passes 17 / 17. The V9-D1 finding
  (5) is handled on the fast6 side; the corrected draft section 3 (v6) waits for the user. Ready for a re-review.
- 2026-12-12 claude: merged `a6e397e`, reproduced the 10 new failures and fixed them (T-009 Log, draft section 11
  "재검토"). `tests/test_fast6_review.py` passes 27 / 27. Draft v6 now also corrects sections 2.1 and 2.3 (Codex
  findings 10 and 6) and rewrites the V9-D1 scope in section 3; these wait for the user. Ready for a re-review.
- 2026-12-13 claude: merged `bd38e4e`, reproduced the 6 new failures and fixed them (T-009 Log, draft section 11
  "두 번째 재검토"). Ready for a re-review.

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

### 2026-12-12 · Codex · 재검토 BLOCK

`76556e0..55af99b`의 코드 `7bce8cc`와 문서 `55af99b`를 승인된 v5 `5a182b5`, §11의 반영 표 및 T-009 Log에 대조했다. CUDA runtime hash는 `0ac3198a76e4`다. 기존 지적 11건 중 2건은 반영 완료, 9건은 아래 사유로 부분 반영이다. 공식 게이트 시작은 #1의 재개 차단과 #2·#3·#5·#8의 수정 사항을 재검토할 때까지 보류한다.

| # | 판정 | 확인한 수정과 남은 재현 |
|---|---|---|
| 1 | **부분 반영 · blocker** | G0-b·G0-c·G1은 초기 Git 상태와 연습 사유를 재개 fingerprint에 넣고, G2는 재개 입력 없이 네 패스를 새로 시작한다. 네 도구 모두 전후 상태 변화에 `NOT_OFFICIAL`을 낸다. 그러나 G0-b·G0-c·G1은 판정 전에 초기 fingerprint로 행을 저장한다(`scripts/fast6_g0.py:525`, `:549`, `:784`, `:806`, `scripts/fast6_g1.py:258`, `:281`). G0-b 모의 실행 중 입력 변경 → `NOT_OFFICIAL` → 입력 원복 → 같은 저널로 재개 시 작업 0건으로 공식 PASS를 재현했다. 상태가 바뀐 시도의 행은 공식 재개에서 무효화하고, 작업을 저장할 때 실제 읽은 입력과 fingerprint를 연결하라. 모델을 쓰는 G0-b/G1은 전후 스냅샷에 모델 파일이 없고 G2는 두 체크포인트의 JSON 메타데이터를 빠뜨린다(`fast6_g0.py:516`, `fast6_g1.py:248`, `fast6_g2.py:426`). 세 도구에서 네 모델 파일을 같은 경계로 검사하라. |
| 2 | **부분 반영 · major** | 네 writer와 checker의 정상 필드명은 일치한다. G0-b/G0-c/G1은 `fingerprint.tool_sha256`, G2는 최상위 `tool_sha256`을 쓰고, `counts`, `tb_v3_fast6`, `passes`·`identities`도 맞는다. HEAD 기록, corpus 및 E 실행 SHA, 정규 집계와 G2 유한 비율 검사는 추가됐다. 하지만 checker가 G0-c fingerprint 전체 누락, `rows: []`인 G1의 3,201수 PASS, `{_tree_core.so: null}`인 모듈 기록도 각각 인증했다(`src/analysis/tb_v3_fast6_evidence.py:100`, `:111`, `:132`, `:183`). G0-b `per_position` 역시 집계와 대조하지 않는다. 저널을 쓰는 세 단계의 fingerprint를 필수로 하고 최상위/입력과 대조하라. G0-b/G1은 이미 기록에 든 상세 행으로 집계와 ID를 검산하고, 모듈명과 SHA 형식을 확인하라. |
| 3 | **부분 반영 · major** | G2는 패스별 spawn, 대국 종료 시 실제 바인딩과 예산을 읽는 worker identity, 네 패스 완결·동일성, ply 시간 검사, 0 분모 처리를 갖췄다. 다만 각 ply가 유한해도 합계가 `inf`이면 `fast6 / inf == 0`으로 `G2_PASS`가 난다. 모의 fast5 tree ply에 각각 `1e308`을 넣어 재현했다(`scripts/fast6_g2.py:299`, `:361`, `:373`). checker는 이 증거를 거부하므로 writer와 판정이 갈린다. 합계에도 유한성 검사를 적용하고 0 분자 처리도 두 도구에서 맞추라. 대국별 worker identity는 `extra`에서 비교한 뒤 원시 gzip에 남지 않는다(`:237`, `:380`). 적어도 raw 기록에 붙여 사후 검산 경로를 남겨라. |
| 4 | **반영 완료** | G1은 누락과 `null`을 구분하고, 두 tree 카운터를 음이 아닌 정수로 요구한다(`scripts/fast6_g1.py:51`, `:79`). 누락 또는 `NaN`은 기록 불일치로 모이므로 집계에서 변환 예외가 나지 않는다. 실제 E 실행 두 파일의 SHA가 아레나와 일치했고, 200판 3,201수에서 두 카운터가 모두 정수였다. |
| 5 | **부분 반영 · major** | `bound_exactly`는 L 단독 설치에서 C 별칭 일부가 변한 상태를 거부한다. V9-D1을 먼저 import한 일반 경로에서는 두 factory와 `check_runtime()`이 설치 중 차단된다. 새 import도 차단되며 일반적인 해제 뒤 원래 `install_runtime` 객체와 `frozen_bindings()`가 복구된다. 그러나 로드된 `v9_d1.assemble()`과 설치 전에 만든 agent의 `select_move()`는 `install_runtime`을 지나지 않는다(`src/analysis/v9_d1.py:270`, `:365`). 대용 모델로 두 경로 모두 fast6 설치 중 실행되는 것을 재현했다. `src/rt30/fast6.py:103`의 OR 조건도 이미 로드된 모듈에서 속성 차단이 사라지면 finder만 보고 정상으로 처리한다. finder는 캐시된 모듈에 호출되지 않는다. 동결 파일을 유지하려면 실제로 강제할 수 있는 새 프로세스 진입 경계를 정하고, 로드된 모듈에는 실제 속성 차단을 확인하라. |
| 6 | **부분 반영 · minor** | `build.stale()`은 이 인터프리터의 확장 파일 한 개와 실제 SHA를 요구하고, 상위 검사와 네 게이트가 시작 전에 소스·빌드를 검사한다. 로드 경로도 확인한다. 하지만 하위 공개 `fast6.install(('lazy',))`는 `build.stale()`을 건너뛴다(`src/rt30/fast6.py:184`). stale을 주입해 설치 성공을 재현했다. 게이트의 전후 identity(`scripts/fast6_g0.py:156`, `:260`)도 빌드 메타데이터만 읽으므로 누군가 실행 중 `.so`만 교체해도 같은 기록을 돌려준다. 하위 설치도 빌드 전제를 확인하고, 게이트의 전후 확인에 실제 바이너리 확인을 포함하라. |
| 7 | **부분 반영 · minor** | 잘린 JSON, 중간 손상, 충돌하는 중복 키의 기존 사례는 처리한다. 완전한 JSON 객체 뒤 줄바꿈만 없는 경우 읽기는 그 행을 세지만 쓰기는 같은 행을 잘라낸다(`scripts/fast6_g0.py:198`, `:219`). 중간에 정지한 파일의 완료 행 하나가 다음 재개에서 사라지는 것을 재현했다. 유효한 마지막 행은 줄바꿈을 보충하거나 처음부터 미완료로 통일하라. 현재 매 append마다 `read_bytes()`로 전체 저널을 읽으므로 G0-b의 큰 국면 배열에서 누적 읽기가 제곱으로 증가한다. 파일을 열 때 꼬리를 한 번만 정리하라. |
| 8 | **부분 반영 · major** | 층을 대국 생성 전에 한 번 정하고, `_play_unfinished`는 종국수를 undo한 뒤 재시도하며, 막혀도 같은 층에서 다시 시작한다. 별도 고정 시드의 `sample`은 정확히 20,000개 index를 고른다. 그러나 `scripts/fast6_g0.py:633`의 인자 범위에 기본 `(20, 2)`가 그대로 들어 있어, 선정 국면이 기본 비교를 반복하는 경우를 재현했다. §5의 다른 인자로 비교하는 10%를 보장하려면 기본 쌍을 추출 집합에서 제외하라. `:574`의 패리티 보정은 양 차례가 각각 146/292로 균등하지만, 5수는 1/292, 149수는 3/292, 나머지는 각 2/292다. 5–150 중 균등하게 돌 수를 하나 뽑으면 차례도 균등하며 양 끝의 편향이 사라진다. |
| 9 | **반영 완료** | `skipped_expansions`를 명시적으로 요구한다(`scripts/fast6_g0.py:116`). L은 최소 200개 국면에 예산 다섯 개를 적용하고 C는 2,000개 국면을 확인한다(`tests/test_fast6.py:97`, `:345`). 기존 회귀 시험과 확대된 시험이 모두 통과했다. |
| 10 | **부분 반영 · minor** | C의 새 `CENTER`·`N_LOCAL`·`LOCAL` 표는 컴파일 시 상수다. 동결 `forbidden.c`의 `build_lines()` 초기화는 그대로다(`src/rt30/treecore/tree_core.c:643`). §2.1은 공개 C 함수 두 개와 `child_priors` 직접 import를 적었는데, `tables()`는 세 번째 공개 함수이고 L은 `_expand`를 통한 간접 호출이다(`tree_core.c:632`, `src/analysis/puct_value_lazy.py:29`). §10 설명은 차이를 확인하기에 충분하나 승인된 본문과 일치하지 않는다. §2.3의 별칭 검색도 여전히 `src/` 밖 모듈을 건너뛰고 하위 L 설치는 #6과 같다. 정해진 공식 경로의 동결 별칭은 커버한다. 승인 본문에 시험 인터페이스와 실제 검색 범위를 맞추거나 코드로 원문 범위를 충족하라. |
| 11 | **부분 반영 · minor** | G0-c는 종국·초기·음수 radius·부적절한 limit·빈 판을 지역 후보 부족과 구분한다(`scripts/fast6_g0.py:638`). C 정수 범위를 넘는 양의 radius처럼 native가 인자 때문에 거절하는 경우는 여전히 `fallback`이다. 공식 표본의 인자 범위에서는 발생하지 않는다. §10에 실행 순서와 명령이 생겼고 E 실행 파일 경로도 실제 입력과 맞는다. 다만 마지막의 공통 재개 안내는 JSONL을 쓰지 않는 G2에도 적용되는 것처럼 읽히고, G0-b가 tree gzip을 쓴 뒤 중단되면 같은 명령은 기존 파일 때문에 실행되지 않는다(`fast6_g0.py:487`, `scripts/fast6_g2.py:395`). G0-a 사전 시험 명령과 단계별 재개 방법을 적고, 이미 나온 gzip·기록은 보존한 뒤 어떤 출력 경로를 새로 지정하는지 명시하라. |

#### v6 §3 문서 검토 의견

동결 `v9_d1_runtime.check_runtime()`이 자체적으로 fast6 바인딩을 검사하지 않았다는 정정은 맞다. 다만 frozen factory는 로드된 V9-D1에서 `check_runtime()`을 호출하기 전에 모델을 로드·검사한다(`src/analysis/v9_d1_runtime.py:109`). §3의 설명은 새 import 및 기존 모듈을 통한 factory/runtime 검사에서의 차단으로 범위를 명시하고, 직접 조립 및 기존 인스턴스를 배제하는 별도 프로세스 조건을 명시해야 한다. 현재 문장 그대로의 차단 보장은 #5가 해결될 때까지 확인할 수 없다. 이 항목은 문서 검토 의견이며 v6의 사용자 승인은 대기 중이다.

#### 검증

- 데스크톱 활성 러너 확인 결과 `idle`. 공유 venv에서 native, VCF core와 tree core에 `python -m rt30.<모듈>.build --if-stale`를 실행했고 모두 최신이었다.
- `PYTHONPATH=src:.:runs/agents/codex/t010/tools python -m pytest -q tests/test_fast6.py tests/test_fast6_review.py`는 추가 재현 시험을 넣기 전 **63 passed**였다. 추가 시험을 넣고 `--tb=short`로 같은 두 파일을 재실행한 결과는 **63 passed, 10 failed**였다. 실패 10건은 #1·#2·#3·#5·#6·#7·#8의 잔여 문제를 보여주는 재현이다.
- `PYTHONPATH=src:.:runs/agents/codex/t010/tools python -m pytest -q tests/test_fast5.py tests/test_h7_timing.py`는 **17 passed**였다.
- `python scripts/check_track_b_frozen.py --policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`는 **PASS**였다. fast6 runtime은 PASS, fast6 evidence는 공식 기록이 없어 PENDING이었다.
- `PYTHONPATH=runs/agents/codex/t010/tools python -m ruff check --select E,F --line-length 120 scripts/fast6_g*.py src/analysis/puct_value_lazy.py src/analysis/tb_v3_fast6*.py src/rt30/fast6.py src/rt30/treecore/*.py tests/test_fast6.py tests/test_fast6_review.py`와 `git diff --check`는 모두 통과했다.
- 실제 E 실행 파일은 SHA와 기록 필드만 읽었다. 추가 재현은 임시 파일, 가짜 기록, 대용 모델을 사용했다. 공식 게이트, GPU, 단계 기록 생성은 없었다.

판정 **BLOCK** · 검토 대상 `55af99b` · 산출물은 이 Review 항목과 `tests/test_fast6_review.py`의 실패 재현이다.

### 2026-12-13 · Codex · 두 번째 재검토 BLOCK

`a6e397e..cc6eda1`의 코드 `20a3318`과 문서 `cc6eda1`을 승인된 v5 `5a182b5`, draft §11의 재검토 표, T-009 Log와 대조했다. CUDA runtime hash는 `fbeedb7ac792`다. 아래 판정은 이전 재검토에서 부분 반영으로 남긴 9건에 대한 것이다.

| # | 판정 | 확인한 수정과 남은 문제 |
|---|---|---|
| 1 | **부분 반영 · blocker** | G0-b, G0-c, G1의 순차·pool 경로 모두 `keep`에서 `check_unchanged`를 호출하고 정상 종료 경로는 `finish_state`를 거친다. 온전한 무효 표시가 있으면 `read_jsonl`은 해당 파일의 재개를 거부한다. G0-b·G1·G2의 상태에 모델 네 파일도 들어갔다. 그러나 G0-b는 국면을 파싱한 뒤 해시와 최초 상태를 따로 읽는다(`scripts/fast6_g0.py:556`, `:571`, `:577`). 모의 시험에서 같은 ID의 수순을 읽는 동안만 바꾸고 원복하니 바뀐 수순으로 종료 코드 0과 원본 fingerprint 저널이 생성됐다. 두 번째 호출은 원본 수순을 처리하지 않고 다시 0을 냈다. G0-c도 gzip SHA와 파싱, corpus 파싱과 SHA가 별도이며(`fast6_g0.py:820`, `:831`, `:837`), G1도 E 파일의 SHA와 파싱이 별도다(`scripts/fast6_g1.py:217`, `:228`, `:250`). 행 직전 확인과 append 역시 별도이며(`fast6_g0.py:587`, `:593`, `:858`, `:864`, `fast6_g1.py:260`, `:264`), 해당 구간의 변경이 계속 남으면 다음 확인이 잡지만 변경 후 원복하거나 중단되면 이 확인만으로는 잡을 수 없다. 무효 표시를 쓰다 중단된 경우에도 마지막 미완성 JSON과 구별할 수 없다(`fast6_g0.py:205`, `:311`). 검증한 바이트로 작업을 만들고 실제 worker 입력을 그 fingerprint에 연결하라. 행 확정 전후의 변경·중단을 구별하도록 저널과 무효 표시의 저장 경계도 함께 검증하라. |
| 2 | **부분 반영 · major** | G0-b의 `per_position`은 writer가 입력 순서대로 내보내는 ID·탐색 수·후보 호출 수·불일치 수와 맞고, 합계와 native/fallback 검산도 맞는다(`scripts/fast6_g0.py:617`, `src/analysis/tb_v3_fast6_evidence.py:159`). G0-c의 corpus·gzip·shadow SHA와 G1의 네 카운터 및 두 E 파일 SHA도 writer와 맞는다. 그러나 G1 본문의 canonical 모델과 CUDA를 검사하면서 fingerprint의 `models`·`device`에는 대조하지 않는다(`scripts/fast6_g1.py:245`, `tb_v3_fast6_evidence.py:223`). 지문 모델만 `stand-in`으로 바꿔도 인증했다. 실제 E 입력은 seed 8441에 100판·1,708수, 8442에 100판·1,493수였다. 그런데 `rows`의 키 중복과 SHA 집합만 보면 두 실행에 1판·199판을 배정한 기록도 통과한다(`tb_v3_fast6_evidence.py:234`). `loaded`와 모듈 SHA 대조는 writer와 일치하지만 모듈명은 접두사만 보므로 `_tree_core.txt`도 인증한다(`:133`). G1의 중복 fingerprint 필드를 본문과 맞추고 E 입력 SHA별 예상 게임 키 및 수를 검증하라. 모듈명 형식에는 실제 네이티브 확장자도 요구하라. |
| 3 | **부분 반영 · major** | 4개 패스의 유한 합계 검사와 fast6/fast5의 양수 비율 검사가 들어갔다(`scripts/fast6_g2.py:361`, `:379`). 모의 대국 240개를 gzip으로 저장해 모든 행의 `worker_identity`가 대응하는 패스와 일치하는 것도 확인했다. 다만 L 진단의 tree 시간만 전부 0으로 만든 모의 기록에서 writer가 `G2_PASS`를 냈다. checker는 L과 C를 포함한 네 패스 각각에 양수 tree 시간을 요구한다(`src/analysis/tb_v3_fast6_evidence.py:270`). 0 진단 패스의 판정을 두 도구에서 맞추라. |
| 5 | **부분 반영 · major** | 정상 import 경로의 네 바인딩과 finder를 모두 설치하고, 기존 V9-D1 agent의 일반 착수도 내장 `V9D1Agent.select_move`에서 멈춘다(`src/analysis/tb_v2_value_e4v2.py:100`). 설치·해제와 기존 재현 시험은 통과했다. 다만 `_v9_d1_sites`가 없는 속성을 생략하므로 로드된 클래스에서 `select_move` 속성을 삭제해도 finder와 나머지 세 항목만으로 `v9_d1_guarded()`가 참이다(`src/rt30/fast6.py:107`, `:120`). 부분 초기화 중인 모듈도 같은 방식으로 검사를 빠져나갈 수 있다. `_v9_d1_free`도 현재 모듈 슬롯만 보므로 finder가 빠지고 모듈이 `sys.modules`에서 분리되면 저장해 둔 원래 대상의 남은 guard를 볼 수 없다(`:127`, `:144`, `:148`). 로드된 모듈 경로에서는 네 진입점을 모두 요구하고, 해제 상태는 `_V9_D1_SAVED`의 대상도 확인하라. §3의 전체 운용 경계는 아래 문서 의견을 참고한다. |
| 6 | **부분 반영 · minor** | 하위 `install`은 L 단독과 C 단독 모두 `build.stale()`을 검사한다(`src/rt30/fast6.py:215`). 도중 디스크 바이너리만 교체하면 `runtime_identity` 값이 바뀐다. 그러나 `loaded`가 해시하는 것은 `__file__` 경로의 현재 파일이다(`scripts/fast6_g0.py:158`, `:167`). 임시 확장을 로드하고 같은 경로를 원자 교체하자 해시는 바뀌었고 이미 로드한 함수 객체는 그대로 실행됐다. 교체가 최초 상태를 찍기 전에 일어나고 빌드 메타데이터가 새 파일과 같다면 초기 검사도 경로만 비교한다(`src/analysis/tb_v3_fast6.py:71`, `:87`). 로드 시 확인한 바이너리 식별자를 worker에서 기록하고, 이후에는 디스크 파일의 교체 여부를 별도로 검사하라. |
| 7 | **반영 완료** | 줄바꿈 없는 정상 행은 독자와 writer 모두 보존하며, 잘린 마지막 조각만 수선한다. 정상 append는 끝의 한 바이트만 읽는다(`scripts/fast6_g0.py:222`). 중간 손상과 충돌하는 중복 키 차단도 유지된다. |
| 8 | **반영 완료** | 5–150 중 돌 수를 한 번 균등 추출하고 생성 실패 시 같은 층을 다시 시도한다. 정확히 20,000개 무작위 index에서 기본 인자 `(20, 2)`를 제외한 다른 쌍을 비교한다(`scripts/fast6_g0.py:632`, `:695`, `:704`). 기존 재현과 새 단위 시험이 통과했다. |
| 10 | **문서 정정 반영 · 사용자 승인 대기** | C 후보 생성기 상수 표와 시험용 `tables()`, 동결 `_expand`를 통한 `child_priors`, `src/` 내 별칭 검색, L 단독 빌드 검사에 대한 v6 정정의 취지는 구현과 맞는다. 승인 문안에 남은 표현은 아래에 적었다. |
| 11 | **반영 완료 · 운영 문구 minor** | `C_LONG_MAX`를 넘는 radius는 `exceptional`로 분류한다(`scripts/fast6_g0.py:67`, `:714`). §10에 CPU G0-a 명령, 재개 가능한 3단계와 G2의 새 실행, 이미 나온 gzip의 경로 변경이 들어갔다. 기존 출력의 이름만 바꿔 같은 `docs/` 디렉터리에 두면 새 파일이 Git에 잡혀 clean 조건을 충족하지 못한다(`docs/h7r/v9/V9-FAST6-1-draft.md:388`). 미커밋 실패 기록의 보존 위치를 무시 경로인 `runs/` 아래로 명시하면 그대로 재실행할 수 있다. |

#### v6 문서 검토 의견

- §2.1 `child_priors` 직접 import 문장과 괄호 정정을 한 문장으로 합쳐 실제 호출 경로를 명시하는 편이 명확하다(`src/analysis/puct_value_lazy.py:29`, `src/analysis/puct_v8.py:97`). `tables()` 세 번째 공개 함수 설명은 맞다. 전역 가변 상태 문구는 새 후보 생성 표에 한정하면 정확하다. 포함된 동결 `forbidden.c`에 가변 배열이 있고 모듈 초기화 시 `build_lines()`를 한 번 호출한다(`src/rt30/native/forbidden.c:23`, `src/rt30/treecore/tree_core.c:643`).
- §2.3 별칭 검색 범위와 L 단독 설치 빌드 확인은 구현과 맞는다(`src/rt30/fast6.py:162`, `:215`). 설치 설명의 “모든 별칭”도 고정 목록과 `src/` 검색 범위를 명시하면 두 절이 일치한다.
- §3 별도 프로세스를 보장 조건으로 둔 방향은 구현과 맞는다. finder의 효과는 캐시 미스인 `analysis.v9_d1` import에 한정된다. 이미 로드된 모듈은 다시 가져올 수 있고, 차단 대상은 그 모듈에서 현재 이름으로 조회한 진입점이다. 설치 전 저장한 **바인딩된 메서드**도 예외 범위에 포함해야 한다. 대용 모델로 저장한 `existing.base.select_move`가 설치 뒤에도 착수 `(7, 7)`을 반환했다. 저장된 함수도 본문에서 다시 차단된 이름을 조회하면 그 자리에서 멈출 수 있다. frozen factory의 모델 로드·검사는 이미 `v9_d1`이 로드된 경우에 `check_runtime`보다 먼저 실행된다(`src/analysis/v9_d1_runtime.py:109`, `:115`, `:119`). 대용 모델로 로더 호출 뒤 guard 예외가 난 순서를 확인했다. 캐시 미스라면 첫 import에서 멈춘다. “fast6이 설치된 프로세스에서도 통과”는 차단 장치가 없을 때 동결 검사 자체가 fast6을 감지하지 못한다는 뜻으로 한정하면 현재 경로와 맞는다. §3의 검사·복구 보장 문구는 #5의 누락 진입점 문제를 반영해야 한다. §2.1·§2.3·§3에 대한 문서 검토 의견이며 v6 정정의 사용자 승인은 대기 중이다.

#### 검증

- 활성 러너 `pgrep` 결과 `idle`. 공유 venv에서 `(cd src && python -m rt30.native.build --if-stale && python -m rt30.vcfcore.build --if-stale && python -m rt30.treecore.build --if-stale)`를 실행했고 세 빌드 모두 최신이었다.
- 추가 재현 전 `PYTHONPATH=src:.:runs/agents/codex/t010/tools python -m pytest -q tests/test_fast6.py tests/test_fast6_review.py tests/test_fast5.py tests/test_h7_timing.py`는 **98 passed**였다.
- `python scripts/check_track_b_frozen.py --policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`는 **PASS**였다. fast6 runtime은 PASS, 공식 기록이 필요한 fast6 evidence는 PENDING이었다.
- `PYTHONPATH=runs/agents/codex/t010/tools python -m ruff check --select E,F --line-length 120 scripts/fast6_g*.py src/analysis/puct_value_lazy.py src/analysis/tb_v3_fast6*.py src/rt30/fast6.py src/rt30/treecore/*.py tests/test_fast6.py tests/test_fast6_review.py`와 `git diff --check`는 통과했다.
- 기존 E 실행 두 파일은 읽기만 했다. 실제 게임 키, 수, 실행 SHA로 writer 형식의 모의 G1 집계를 만들어 `_check_g1`에서 200판·3,201수의 정상 형식을 확인했다. G2 gzip, 바이너리 교체 및 저널 재현은 임시 파일을 사용했다. 공식 게이트와 GPU 실행은 없었다.
- 재현 6건을 추가하고 위 네 pytest 파일을 `--tb=short`로 다시 실행한 결과는 **98 passed, 6 failed**였다. 실패는 입력 파싱과 지문 불일치 1건, 증거 대조 3건, G2 진단 시간 1건, V9-D1 누락 진입점 1건이다.

판정 **BLOCK** · 검토 대상 `cc6eda1` · 이 Review와 `tests/test_fast6_review.py`의 회귀 시험을 검토 브랜치에 기록한다.

### 2026-12-13 · Codex · 세 번째 재검토 BLOCK

`bd38e4e..199fb14`의 코드 `c1372ec`과 문서 `199fb14`를 두 번째 재검토, draft §11의 반영 표와 T-009 Log에 대조했다. CUDA runtime hash는 `104ee6844f2a`다.

| # | 판정 | 확인 결과 |
|---|---|---|
| 1 | **부분 반영 · blocker** | G0-b의 국면 JSON, G0-c의 tree gzip·corpus·G0-b 기록, G1의 아레나·E 실행은 파싱과 입력 SHA가 같은 바이트를 사용한다. 새 행은 부모가 worker identity를 대조한다. `.void`의 rename이 끝난 뒤 저널 표시 행을 쓰다 중단돼도 재개가 거부된다. 다만 실행 중 디스크 변경 확인, worker가 실제로 읽은 코드와 모델, 재개 행에는 아래 누락이 남는다. |
| 2 | **부분 반영 · major** | G1 fingerprint의 모델·장치 대조, 실행 SHA별 대국·착수 합계, 확장 모듈의 `.so`·`.pyd` 확인은 반영됐다(`src/analysis/tb_v3_fast6_evidence.py:140`, `:232`, `:256`). 실제 두 E 실행은 `G1_RUNS`와 일치한다. 다만 `:247`에서 키의 개수와 중복만 확인하므로 0번 흑 대국을 존재하지 않는 50번 흑 대국으로 바꿔도 검사에 통과했다. seed별 0–49번과 흑·백으로 구성된 키 집합을 실행 SHA별로 대조하라. |
| 3 | **반영 완료** | 네 패스의 유한 합계와 양수 tree·전체 시간 확인이 들어갔다(`scripts/fast6_g2.py:363`). 기존 L 진단 0초 재현은 이제 `G2_FAIL`이다. 인증 검사도 네 패스 모두 양수 tree 시간을 요구한다(`src/analysis/tb_v3_fast6_evidence.py:284`). |
| 5 | **반영 완료** | 로드된 V9-D1은 네 진입점을 모두 요구한다. 하나가 없으면 설치를 거부하고, 이미 설치한 뒤 빠져도 `v9_d1_guarded()`는 거짓이다. 모듈이 `sys.modules`에서 빠져도 복구 대상이 남아 있는 동안 `frozen_bindings()`는 거짓이다(`src/rt30/fast6.py:135`, `:149`, `:156`, `:165`). |
| 6 | **부분 반영 · minor** | 최초 import 전후 SHA가 일치하면 값을 저장하고, 이후 경로와 빌드 기록 SHA를 대조한다. 이때 디스크 파일 SHA는 실행 상태에서 따로 본다. 다만 `src/rt30/fast6.py:48`–`:60`에서 이미 로드된 확장도 캐시에서 받아오므로 두 해시가 모두 새 파일을 가리킬 수 있다. 임시 디렉터리에 실제 ELF를 복사해 먼저 로드하고 같은 경로를 원자 교체한 다음 fast6을 import했다. 기존 모듈 객체에 새 파일 SHA가 붙었고, 모의 빌드 기록을 새 SHA로 맞추면 `src/analysis/tb_v3_fast6.py:86`의 대조도 통과했다. 최초 로드 시 검증한 SHA가 없는 캐시 모듈은 거부하고 새 프로세스에서 시작하도록 하라. |
| 10 | **문서 정정 반영 · 사용자 승인 대기** | §2.1의 `child_priors` 실제 경로, 세 공개 C 함수와 동결 `forbidden.c`의 초기화, §2.1·§2.3의 별칭 여섯 곳과 `src/` 검색 범위가 구현과 맞는다. §2.3의 L 단독 설치도 디스크 빌드 유무와 최신 상태를 확인한다. |
| 11 | **반영 완료** | 실패·NOT_OFFICIAL 기록을 Git이 무시하는 `runs/v9/fast6/failed/`로 옮기도록 고쳤다(draft §10). `git check-ignore runs/v9/fast6/failed/example.json`으로 확인했다. |

#### #1 잔여 재현과 §10 경계

- **blocker · `scripts/fast6_g0.py:304`, `:347`, `:355`.** 최초 상태뿐 아니라 행 직전과 종료 상태에도 같은 `known`을 넘겨 해당 경로를 다시 해시하지 않는다. snapshot을 읽은 뒤 임시 파일을 바꾼 채로 두어도 `check_unchanged`가 반환하고 `finish_state`는 빈 목록을 반환했다. 예를 들어 Git이 무시하는 G1의 `runs/h7_e4v2/e_8441.json`이나 G0-c의 tree gzip이 실행 중 교체돼도 Git 상태는 같고 해당 검사는 무효 표시를 쓰지 않는다. 계산의 snapshot과 디스크의 현재 상태를 구분하고, `known`은 최초 상태에만 써서 후속 검사가 실제 파일을 읽도록 하라.
- **major · `scripts/fast6_g1.py:145`, `:262` 및 `scripts/fast6_g0.py:361`.** G1 worker는 G0의 모델 로더를 실제로 호출하지만 G0의 SHA를 자기 도구 SHA로 덮는다. G0 SHA만 달리한 worker의 identity가 같음을 재현했다. `known` 재사용과 결합하면 G0 코드가 바뀐 사이에 spawn한 worker도 부모의 비교를 통과할 수 있다. worker가 import한 G0와 G1 식별자를 둘 다 fingerprint와 대조하라. 또 G0-c의 worker는 `src/rt30/fast6.py`를 불러 후보를 계산한 뒤 선언된 runtime hash를 읽는다(`fast6_g0.py:781`, `:813`, `src/analysis/tb_v3_fast6.py:56`). runtime hash에서 사용한 소스 매니페스트와 현재 경로의 파일 SHA는 해당 worker가 실행한 Python 코드의 SHA를 증명하지 않는다. G0-c에는 worker의 fast6 소스 검증도 없다. 실제 코드까지 묶으려면 worker가 같은 검증된 소스에서 import하게 하라. G0-b·G1의 fast5 VCF 바이너리도 현재 worker identity에는 없으므로 동일한 런타임의 빌드 불변 여부를 별도로 확인해야 한다.
- **major · `scripts/fast6_g0.py:376`, `src/hybrid/h4_policy.py:45`, `:52`, `src/hybrid/h6_value_leaf.py:52`, `:62`.** 모델 해시와 로더가 모두 경로를 다시 연다. 임시 정책 파일을 로더가 읽는 동안만 교체하고 되돌리니 로더는 바뀐 바이트를 돌려줬고 worker identity에는 원본 SHA가 들어갔다. 실제 정책 로더도 가중치 로드와 경로 검증이 분리되어 있다. 검증한 바이트를 직접 로드하거나 worker 전용 snapshot에서 모델과 메타데이터를 함께 로드해 그 SHA를 보고하라.
- **minor · `scripts/fast6_g0.py:213`, `:639`, `:920`, `scripts/fast6_g1.py:266`.** 재개 행은 저장된 fingerprint가 같으면 `worker`가 누락되거나 달라도 완료로 취급된다. 재개할 때 저널에서 읽은 각 행의 worker identity도 대조하라. `.void`는 rename 완료 뒤의 표시에 대한 보장이다. 확인과 append는 별도이며, 두 작업 사이 변경이 지속되면 다음 디스크 검사에서 잡히도록 첫 항목을 고쳐야 한다.
- 두 확인 사이에 바뀌었다가 돌아온 파일을 계산에서 전혀 읽지 않았다면 이를 제외하는 경계는 타당하다. 현재 결과는 모델 로드와 캐시된 바이너리처럼 실제로 다른 바이트를 읽거나 사용하는 경우도 통과하며, E 실행 파일처럼 원복되지 않은 교체도 놓친다. draft §10의 “다음 확인에서 잡힌다”와 “모두 … 묶여 있다”는 구현 보장보다 넓다.

#### G1 원본 대조

`~/renju-h6/runs/h7_e4v2/e_8441.json`과 `e_8442.json`의 원본 바이트를 읽어 SHA-256, seed, E arm, 중복 없는 대국 키, `v8_moves` 길이의 합을 대조했다. 8441은 `aa836676…`·100판·1,708수, 8442는 `9c1b3db7…`·100판·1,493수로, 각각 아레나의 입력 SHA와 `G1_RUNS`에 일치한다. 합계 200판·3,201수도 아레나와 같다.

#### v6 문서 검토 의견

- §2.1·§2.3의 정정 문구는 검토한 동결 호출 경로와 일치한다. §2.3의 “같은 빌드”는 낮은 수준 `rt30.fast6.install`의 디스크 최신 검사와 상위 `check_build`의 로드된 SHA 대조를 구분해 쓰면 정확하다. #6의 캐시 예외는 별도로 남아 있다.
- §3의 별도 프로세스 조건, finder의 캐시 미스 범위, 네 진입점, 미리 보관한 바인딩된 메서드, 이미 로드된 V9-D1의 frozen factory 호출 순서는 구현과 일치한다. 동결 검사에 fast6 감지가 없다는 설명은 차단 장치가 없는 조건을 그 문장 안에 두면 명확하다. §2.1·§2.3·§3의 판정은 문서 검토 의견이며 v6 정정은 사용자 승인 대기다.

#### 검증

- 데스크톱 활성 러너 확인 결과 `idle`. 공유 venv와 `PYTHONPATH=src:.:runs/agents/codex/t010/tools`에서 `python -m pytest -q tests/test_fast6.py tests/test_fast6_review.py tests/test_fast5.py tests/test_h7_timing.py`를 실행했다. 재현 추가 전 **106 passed**였다.
- `python scripts/check_track_b_frozen.py --policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`는 **PASS**였다. fast6 runtime은 PASS, 게이트 기록이 필요한 fast6 evidence는 PENDING이었다.
- `python -m ruff check --select E,F --line-length 120 scripts/fast6_g*.py src/analysis/puct_value_lazy.py src/analysis/tb_v3_fast6*.py src/rt30/fast6.py src/rt30/treecore/*.py tests/test_fast6.py tests/test_fast6_review.py`와 `git diff --check`는 통과했다.
- `python -m pytest -q tests/test_fast6_review.py -k 'disk_change_after_input_snapshot or covers_the_imported_g0_helper or identity_names_the_bytes or unknown_game_key or cached_tree_core' --tb=short`에서 새 재현 여섯 건이 모두 실패했다. 입력 변경 두 경로, G1 helper, 모델 로드, G1 대국 키, 캐시된 tree core를 재현했다. 임시 파일과 대용 로더를 사용했고 E 원본은 읽기만 했다. 공식 게이트와 GPU는 실행하지 않았다.
- 위 네 pytest 파일을 재현 추가 뒤 `--tb=short`로 함께 다시 실행한 결과는 **106 passed, 6 failed**였다. 실패는 위에서 확인한 새 재현 여섯 건이다.

판정 **BLOCK** · 검토 대상 `199fb14` · 산출물은 이 Review 항목과 `tests/test_fast6_review.py`의 재현 시험이다.

### 2026-12-13 · Codex · 네 번째 재검토 BLOCK

`3c2fc7a..1d4b534`의 코드 `b2a759d`와 문서 `1d4b534`를 세 번째 재검토, draft §10·§11, T-009 Log에
대조했다. CUDA runtime hash는 `b1baf662e015`다. §2.1·§2.3·§3의 v6 정정은 사용자 승인 상태다.

| # | 판정 | 확인 결과 |
|---|---|---|
| 1 | **부분 반영 · blocker** | G0-b·G0-c·G1의 행 저장 전과 종료 검사는 초기 `known`을 재사용하지 않는다(`scripts/fast6_g0.py:341`–`:361`). 초기 snapshot 이후 지속된 교체는 `.void`를 남긴다. 세 진입점은 저장된 worker identity도 대조한다(`:400`, `:687`, `:970`, `scripts/fast6_g1.py:267`). G1은 worker의 G0 도우미 SHA를 부모의 fingerprint와 대조한다(`:145`, `:258`, `:265`, `:276`). `code`는 고정 목록의 소스와 VCF **디스크 파일**을 점검하고, 모델 stat은 같은 inode에 덮어썼다 되돌리는 기존 재현을 잡는다. 다만 실제 S400 모델에는 별도 로드 경로가 있고, stat 검사도 원래 inode를 복구하는 교체를 놓친다. 아래에 재현을 기록했다. |
| 2 | **반영 완료** | `G1_KEY`의 `[puct_c=1.5]`, seed, 0–49번, 흑·백을 포함한 키 집합을 실행 SHA별로 정확히 대조한다(`src/analysis/tb_v3_fast6_evidence.py:41`–`:51`, `:254`–`:270`). 두 E 원본과 `docs/h7/tb_v3_fast5_g1.json`의 E 행에서 각각 100개 키의 빈도까지 일치했다. 8441은 1,708수, 8442는 1,493수다. 수정한 `test_g1_evidence_rejects_an_unknown_game_key`는 유효한 `0/black` 키 하나를 `50/black`으로 바꿔 같은 결함을 검사한다. 검증기에서 키 집합 대조 한 줄만 메모리에서 제거하자 이 시험은 `DID NOT RAISE`로 실패했다. |
| 6 | **반영 완료** | `sys.modules`에서 발견한 확장은 모듈 객체와 `None`을 반환한다(`src/rt30/fast6.py:43`–`:66`). 정상 빌드 기록은 실제 모듈 파일 SHA를 필수로 요구하므로, 캐시 모듈의 `LOADED_SHA256=None`은 상위 `check_build`가 거부한다(`src/rt30/treecore/build.py:51`–`:57`, `src/analysis/tb_v3_fast6.py:86`–`:91`). 캐시 후 디스크 파일 교체에 대한 기존 재현이 통과했다. |

#### #1 잔여 지적

- **blocker · `scripts/fast6_g0.py:546`–`:563`, `:585`–`:586`, `:600`–`:607`, `:614`,
  `scripts/h7c_budget.py:76`–`:98`, `scripts/h7c_arena.py:121`–`:130`.** G0-b worker는 정책·가치 모델을
  검사해 `_WORKER`에 보관하지만, 공식 S400은 그 객체를 쓰지 않고 `make_budget_agent`가 `h7c_arena`의
  별도 캐시에 다시 로드한다. 첫 S400 로드가 다른 정책 체크포인트 바이트를 읽고 경로가 원래 내용으로
  돌아오면 후속 경로 해시와 부모의 디스크 해시는 그대로다. `RootPolicy`에는 실제 로드한 정책의 SHA가
  없어서, 동일 구성의 다른 정책 가중치는 행에 보고된 정책 SHA와 연결되지 않는다. 대용 로더로 S400
  agent에 결합된 정책 바이트의 SHA가 초기 worker의 SHA와 다름을 확인했다. 이후 S400은 교체 때 읽은
  정책을 캐시에서 재사용할 수 있다. S400도 검사한 worker 정책과 가치 객체로 생성하고 400/800 및 동결
  조건을 확인하라. 재현은 `test_shadow_s400_uses_the_policy_named_by_the_worker_identity`에 있다.
- **major · `scripts/fast6_g0.py:408`–`:433`, draft §10 `:381`, `:385`–`:387`.** 원래 체크포인트를
  별도 이름으로 옮기고 준비된 파일을 같은 경로에 놓은 뒤, 로드가 끝나면 원래 inode를 경로에 되돌릴 수
  있다. 검사 전후의 장치·inode·크기·mtime과 SHA가 같아도 로더는 중간 파일을 읽는다. 수정 시각을
  위조하지 않은 임시 파일 재현에서 worker가 읽은 바이트와 보고한 SHA가 달랐다. 검증한 바이트를
  직접 로드하거나 모델 네 파일의 worker 전용 snapshot을 검증·로드하라. 재현은
  `test_worker_model_identity_rejects_loading_a_temporarily_replaced_inode`에 있다.
- **minor · `scripts/fast6_g0.py:367`–`:391`, `src/rt30/fast5.py:24`–`:27`, draft §10
  `:378`, `:380`, `:384`–`:387`.** 경계 목록은 Python 소스와 `.pyc`를 다루지만 native 로드에도
  시점 차이가 있다. 임시 VCF ELF를 로드하고 디스크 경로를 교체하니 `code_identity`는 새 파일 SHA를
  기록했고 이미 로드된 VCF 객체는 유지됐다. tree core의 로드 전후 SHA도 두 읽기 사이의 교체·복원을
  증명하지 않는다. §10에서 디스크 코드·VCF SHA의 채취 시점과 실제 실행 객체의 보장 범위를 명시하고,
  VCF의 로드 시점 증명이 필요하면 실제 로드와 식별을 같은 검증된 파일에 묶으라.
- **minor · `scripts/fast6_g0.py:303`, `:349`, `:358`, `src/analysis/tb_v3_fast6.py:45`, draft §10
  `:374`, `:379`.** 실행 중 `tb_v3_fast6.py`가 잠시 없으면 `runtime_identity`의 SHA 읽기에서
  `FileNotFoundError`가 나서 `.void`를 쓰기 전에 종료된다. 런타임 파일 경로를 임시 파일로 바꾼 뒤
  삭제해 재현했다. 관측한 파일 읽기 실패도 변경 사유로 저장한 뒤 중단하도록 처리하라.

#### 검증

- 활성 러너 확인 결과 `idle`. 공유 venv와 `PYTHONPATH=src:.:runs/agents/codex/t010/tools`를 사용했다.
- 추가 재현을 넣기 전 `python -m pytest -q tests/test_fast6.py tests/test_fast6_review.py tests/test_fast5.py tests/test_h7_timing.py`는 **112 passed**였다.
- 추가 후 `python -m pytest -q tests/test_fast6_review.py -k 'temporarily_replaced_inode or s400_uses_the_policy' --tb=short`는 **2 failed**였다. 두 시험 모두 실제로 읽은 정책 SHA와 보고한 SHA가 달라 실패했다.
- `python scripts/check_track_b_frozen.py --policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`는 **PASS**였다. fast6 runtime은 PASS, fast6 evidence는 공식 기록이 없어 PENDING이었다.
- `python -m ruff check --select E,F --line-length 120 scripts/fast6_g*.py src/analysis/puct_value_lazy.py src/analysis/tb_v3_fast6*.py src/rt30/fast6.py src/rt30/treecore/*.py tests/test_fast6.py tests/test_fast6_review.py`와 `git diff --check`는 통과했다.
- 공식 게이트와 GPU는 실행하지 않았다. E 원본은 읽기만 했으며 모델·바이너리 교체는 임시 파일과 대용
  로더로 확인했다.

판정 **BLOCK** · 검토 대상 `1d4b534` · 이 Review와 `tests/test_fast6_review.py`의 신규 재현 두 건을
검토 브랜치에 기록한다. #1의 S400 로드 및 모델 identity 보완 뒤 재검토가 필요하다.

### 2026-12-13 · Codex · 다섯 번째 재검토 BLOCK

`4980a83..41ef8b5`의 코드 `3a92e58`과 문서 `41ef8b5`를 네 번째 재검토 및 draft §10·§11에 대조했다.
검토 대상의 CUDA runtime hash는 `b1baf662e015`다.

| 항목 | 판정 | 확인 결과 |
|---|---|---|
| #1 · G0-b S400 정책 재로드 | **반영 완료** | 캐시 삽입과 조회는 같은 모듈에서 같은 경로·장치 값을 사용한다. agent에 결합된 두 객체의 동일성과 400/800 예산도 확인한다. |
| #1 · 모델 교체 후 복원 | **부분 반영 · major** | WSL ext4에서 일반 파일의 rename·link 교체 후 복원은 `ctime`으로 잡힌다. 해당 재현 두 건과 제자리 덮어쓰기 재현이 통과했다. 마지막 경로 요소가 심볼릭 링크이면 아래 재현이 남는다. |
| §10 · 보장 범위 | **부분 반영** | 상위 디렉터리의 통째 교체·복원과 시스템 시계 변경을 범위 밖으로 적었다. 일반 파일의 변경 감지와 S400 객체 재사용 설명은 확인했다. 링크 경로의 예외, G2의 모델 확인과 결과 비교 범위, 네 번째 재검토의 native 로드 및 상태 읽기 예외는 아래와 같이 남는다. |

CLI 문자열 경로와 원본 장치 문자열을 `_init_shadow`가 그대로 보관한다(`scripts/fast6_g0.py:590`,
`:716`, `:1037`–`:1039`). `make_s400_agent`와 `make_budget_agent`는 같은 top-level
`h7c_arena` 모듈을 사용한다. 두 경로와 장치를 변환 없이 넘기므로 `str`과 `Path` 모두 각
호출에서 동일한 키를 쓴다. `cuda`와 `cuda:0`도 각각 입력 그대로 value 캐시의 키가 된다
(`scripts/fast6_g0.py:561`–`:573`, `scripts/h7c_budget.py:76`–`:100`,
`scripts/h7c_arena.py:121`–`:130`). `E4v2AttackAgent.select_move`는 검사한 base의
`select_move`에 위임하고 그 base가 두 모델 객체를 사용한다(`src/analysis/tb_v2_value_e4v2.py:100`–`:103`,
`src/analysis/mcts_v8_agent.py:33`–`:49`).

#### 잔여 지적

- **major · `scripts/fast6_g0.py:408`–`:435`, draft §10 `:381`, `:385`–`:389`.** 정책
  체크포인트 경로가 심볼릭 링크일 때 `Path.stat()`은 대상 inode의 상태를 읽는다. 링크를 별도
  이름으로 옮기고 아키텍처가 같고 가중치가 다른 체크포인트를 로드한 뒤 링크를 복원하면,
  원본 대상의 inode·mtime·ctime과 경로의 전후 SHA가 그대로다. `canonical_models`도 내용의 SHA로
  판정하므로 이 링크 경로를 허용한다. 임시 파일 회귀 시험은 실제로 읽은 바이트와 보고한 SHA가
  달라 실패했다(`tests/test_fast6_review.py:522`–`:535`). 실제 PyTorch로도 작업용 복사본의
  정책 텐서 하나를 바꾼 체크포인트를 같은 방식으로 로드했다. S400 agent가 그 텐서를 갖고
  worker identity는 `tb_v3.MODELS`와 같은 것을 확인했다. 모델 파일 네 경로에서 링크 자체의
  `lstat()`과 대상의 `stat()`을 함께 비교하거나, worker가 검증한 snapshot에서 모델을 로드하라.
- **minor · draft §10 `:381`.** 일반 읽기는 `atime`만 바꿀 수 있다. WSL ext4에서 읽기 후
  `atime`이 갱신돼도 모델 stat 토큰이 그대로였고, 별도 worker의 단순 읽기도 같은 경우다.
  반면 백업이 읽은 뒤 원본의 접근 시각을 `utime`으로 복원하면, 바이트·inode·mtime이 그대로여도
  `ctime`이 바뀌어 로드가 거부된다. 임시 파일에서 확인했다. 하드링크를 생성하거나 제거하는 백업,
  권한·확장 속성 변경도 파일 내용과 독립된 상태 변경이다. §10에 메타데이터 변경도 보수적으로
  거부한다는 점을 명시하라.
- **minor · draft §10 `:382`, `:389`, `scripts/fast6_g0.py:73`,
  `scripts/fast6_g2.py:196`–`:205`, `:314`–`:388`, `:429`–`:448`,
  `src/analysis/tb_v3_net.py:63`–`:87`.** G0-b에는 아레나와 S400 두 예산이 있다. G2는 부모가
  정규 경로의 초기 SHA를 `tb_v3.MODELS`와 대조하고 실행 전후의 모델 파일 SHA를 비교한다.
  worker identity에 모델 SHA는 없다. 각 S400 factory의 `tb_v3_net.check_models`는 객체 유형·경로·
  아키텍처와 value leaf가 보고한 SHA를 현재 체크포인트와 대조한다. 정책 객체가 읽은 가중치 SHA를
  따로 확인하거나 이 함수가 반환한 모델 SHA를 부모가 대조하는 경로는 없다. identity 및 시간 필드를
  제외한 네 패스의 60판 기록을 fast5에 대조한 뒤 fast6/fast5의 tree
  시간비를 평가한다고 써라. 모델 파일의 실행 상태는 CLI 원래 경로를 쓰고 실제 로더는 `resolve()`한
  경로를 쓴다. 체크포인트 심볼릭 링크가 다른 디렉터리를 가리키면 두 경로에서 유도한 JSON이
  다를 수 있으므로 모델 파일 목록에도 로더와 같은 정규 경로를 쓰는 것이 맞다.
- **minor · draft §10 `:374`, `:378`–`:380`, `:384`–`:388`.** 네 번째 재검토의 두 지적도
  여전히 적용된다. fast5 VCF는 디스크 파일만 SHA로 확인하고, tree core의 import 전후 SHA는
  두 읽기 사이에 교체된 파일을 로드하고 원복된 경우까지 증명하지 않는다(`src/rt30/fast5.py:24`,
  `src/rt30/fast6.py:60`–`:66`). native 로드 시점의 범위를 문서에 써라. 상태를 다시 읽을 때
  `tb_v3_fast6.py` 경로가 없어지면 `FileNotFoundError`가 `.void` 기록 전에 전파되는 경로도
  그대로다(`scripts/fast6_g0.py:303`, `:349`, `:358`). 읽기 실패를 무효화 사유로 기록하라.

#### 검증

- 데스크톱 활성 러너 확인은 `idle`이었다. 공유 venv와 `PYTHONPATH=src:.:runs/agents/codex/t010/tools`를
  사용했다. 공식 게이트와 GPU는 실행하지 않았다.
- 재현 추가 전 `python -m pytest -q tests/test_fast6.py tests/test_fast6_review.py tests/test_fast5.py tests/test_h7_timing.py`는
  **115 passed**였다. 재현 추가 뒤 `python -m pytest -q tests/test_fast6_review.py -k 'temporarily_replaced or s400_uses_the_policy' --tb=short`는
  **2 passed, 1 failed**였다. 신규 심볼릭 링크 재현 한 건이 실패했다.
- `python -m pytest -q tests/test_fast6_review.py::test_shadow_s400_uses_the_policy_named_by_the_worker_identity`는
  실제 `torch 2.14.0+cu130` import로 **1 passed**였다. 이 회귀 시험은 모델 로더를 대체한다.
  별도 CPU 검증에서는 절대 경로의 실제 동결 체크포인트를 로드해 `str`과 `Path` 입력 모두 S400
  agent의 두 모델 객체와 400/800 예산을 확인했다. `cpu:0` 탐색은 PyTorch의 체크포인트
  `map_location`에서 거부되어 실제 로드 검증은 `cpu`로 완료했다.
- `python scripts/check_track_b_frozen.py --policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`는
  **PASS**였다. fast6 runtime은 PASS, fast6 evidence는 공식 기록이 없어 PENDING이었다.
- `python -m ruff check --select E,F --line-length 120 scripts/fast6_g*.py src/analysis/puct_value_lazy.py src/analysis/tb_v3_fast6*.py src/rt30/fast6.py src/rt30/treecore/*.py tests/test_fast6.py tests/test_fast6_review.py`는
  통과했다. 지정 pytest 파일 전부를 린트 범위에 넣으면 기존 `tests/test_h7_timing.py:133`에서
  E731 한 건이 나온다. 이 파일은 검토 범위의 두 커밋에서 변경되지 않았다. `git diff --check`는
  통과했다.

판정 **BLOCK** · 검토 대상 `41ef8b5` · 이 Review와 `tests/test_fast6_review.py`의 신규 재현을 검토
브랜치에 기록한다. 심볼릭 링크가 허용되는 모델 경로의 검증과 §10의 설명을 보완한 뒤 재검토가 필요하다.

### 2026-12-13 · Codex · 여섯 번째 재검토 BLOCK

`9e07a86..da3accd`의 코드 `83ad8fc`와 문서 `da3accd`를 다섯 번째 재검토의 잔여 네 항목 및 draft
§10·§11에 대조했다. CUDA runtime hash는 `b1baf662e015`다.

| 항목 | 판정 | 확인 결과 |
|---|---|---|
| #1 모델 경로의 링크 교체 | **부분 반영 · major** | 직접 링크와 상위 디렉터리 링크의 교체·복원 회귀가 통과했다. 중첩 상대 링크에서 단순 읽기 전후 상태가 같았다. 링크를 따라간 뒤 `..`를 처리해야 하는 경로에는 아래 두 재현이 남는다. |
| #2 메타데이터 문구 | **반영 완료** | §10 `:383`은 `ctime`을 바꾸는 메타데이터 조작도 거부하고 단순 읽기는 허용한다고 설명한다. 백업·동기화 작업을 피하는 운영 문구도 이 구현과 맞는다. |
| #3 G2 모델·비교 범위 및 경로 | **요청한 경로·비교 설명 반영 · 별도 major** | `scripts/fast6_g2.py:429`–`:444`에서 모델 식별, 네 상태 파일과 worker 인자에 같은 정규화 체크포인트 경로를 쓴다. fast5와 fast6 계열 S400 factory 모두 `check_models`를 호출하며 worker identity에는 모델 SHA가 없다. §10 `:393`–`:394`의 네 패스, 패스별 60판, 시간·identity를 뺀 비교와 tree 시간비는 구현과 일치한다. 시작 시 두 차례 읽은 SHA가 연결되지 않는 별도 결함이 있다. |
| #4 native 로드와 상태 읽기 | **부분 반영 · minor** | §10 `:391`은 fast5 VCF의 디스크 해시 및 tree core import 전후 해시의 범위를 정확히 적었다. `check_unchanged`와 `finish_state`는 상태 읽기 실패 시 `.void`와 무효 행을 기록하며 재개가 거부됐다. G2는 재개 파일이 없으며 `_changed_now`가 실패를 받으면 종료 코드 1과 `NOT_OFFICIAL`을 기록한다. G2 종료 처리의 별도 runtime 읽기 예외는 아래에 남는다. |

#### 잔여 지적

- **major · `scripts/fast6_g0.py:419`–`:435`, `:445`–`:469`, draft §10 `:382`.** `os.path.abspath`가
  링크를 확장하기 전에 `..`를 없앤다. `policy.pt -> jump/../nested.pt`, `jump -> real/child`이면
  커널은 `real/nested.pt`를 여는데 `_link_chain`은 바로 아래의 `nested.pt`를 검사한다. 실제로 거치는
  `real/nested.pt` 링크를 다른 파일로 교체했다가 복원하자 로더는 교체 바이트를 읽었고, worker는
  원래 파일의 SHA를 보고했다. 같은 구조에서 검사기가 잘못 따라간 경로에 자기 참조 링크가 있으면,
  모델 파일이 안정적이고 일반 읽기가 성공해도 `too many symbolic links`로 거부된다. 경로 요소를
  차례대로 처리하고 링크 대상을 확장한 뒤 `..`를 평가하라. `test_worker_model_links_follow_dotdot_after_symlink`의
  `stable`, `replaced` 두 사례가 실패했다.
- **major · `scripts/fast6_g2.py:429`–`:448`, `src/analysis/tb_v3_net.py:75`–`:87`.** `model_identity`가
  정규 모델 SHA를 확인한 직후부터 `before = run_state(inputs)` 직전까지 정책 체크포인트가 바뀌면,
  이후 원복하지 않아도 교체된 SHA가 시작과 종료 상태에 똑같이 남는다. 부모는 이미 확인한 원래 SHA를
  네 패스에 붙인다. CPU에서 실제 정책 가중치 하나를 바꾼 복사본이 `check_models`를 통과했다.
  `test_g2_binds_initial_state_to_the_canonical_model_hashes`에서 같은 시점에 임시 모델을 교체하고
  대국만 대체하자 실제 `analyze`와 공식 판정 경로가 `G2_PASS`, 종료 코드 0을 반환했다. 정규 모델
  확인과 첫 상태 채취에 같은 네 SHA를 쓰거나, 첫 상태의 네 SHA를 정규 모델에 직접 대조하라.
- **minor · `scripts/fast6_g2.py:445`–`:451`, `scripts/fast6_g0.py:769`–`:771`, `:1050`–`:1052`,
  `scripts/fast6_g1.py:305`–`:307`, draft §10 `:392`.** G2는 `_changed_now` 앞에서 `runtime_identity()`를
  읽고 기록 조립 때 다시 읽는다. 모의 패스 종료 직전부터 runtime 파일을 읽을 수 없게 하면 첫 읽기가
  예외를 내고 `NOT_OFFICIAL` 사유를 기록하지 못한다. `_changed_now` 내부에서만 실패시키면 사유가
  기록됐다. G0-b·G0-c·G1도 `finish_state` 뒤 기록 조립 시 runtime을 다시 읽으므로, 그 후속 읽기에서
  처음 실패하면 새 무효 표시를 남기지 않는다. 최종 기록에는 시작 시 확보한 identity를 사용하고
  변경 검사는 끝에서 보호된 읽기로 수행하라. 현재 경로는 PASS 기록 없이 중단되므로 이 건만으로
  공식 실행을 보류할 필요는 없다.

#### §10 경계와 공식 게이트 의견

- §10의 `.pyc`, native 매핑 바이트, 일반 상위 디렉터리 전체의 교체·복원, 시스템 시계 변경의 범위
  제한은 런타임을 고정한 데스크톱에서 우발적인 변경을 잡는 게이트에 받아들일 수 있다. 일시 교체가
  G2의 끝점 비교에서 빠질 수 있는 한계도 모델을 고정하는 운영 조건과 함께 받아들일 수 있다. 다만
  위 G2 재현은 원복이나 시계 조작 없이 시작 시점에 지속된 모델 교체로 발생하므로 공식 게이트를 막는다.
- §10 `:378`, `:386`의 로드된 바이너리 표현에는 `:391`의 import 시점 한계를 같이 적용해야 한다.
  `:384`의 G0-b 예산은 `BUDGETS = ('arena', 's400')`에 맞춰 ‘두 예산’으로 고치는 것이 정확하다.
  두 문구는 별도 게이트 차단 사유가 아니다. 링크 누락과 안정된 경로의 오거부는 §10이 명시한 지원
  경계 안의 결함이며 G0-b·G1의 모델 확인을 막는다.

#### 검증

- 데스크톱 활성 러너 확인 결과 `idle`. 공유 venv와 `PYTHONPATH=src:.:runs/agents/codex/t010/tools`를
  사용했다. 공식 게이트와 GPU는 실행하지 않았다.
- 재현 추가 전 `python -m pytest -q tests/test_fast6.py tests/test_fast6_review.py tests/test_fast5.py tests/test_h7_timing.py`는
  **118 passed**였다. 추가 뒤 `python -m pytest -q tests/test_fast6_review.py -k 'dotdot_after_symlink or binds_initial_state' --tb=short`는
  **3 failed**였다. 새 재현 세 사례의 실패를 각각 확인했다.
- 임시 파일과 대용 패스로 `check_unchanged`와 `finish_state`의 무효 표시 및 재개 거부를 확인했다.
  G2의 최종 상태 확인만 실패한 경우와 그 앞의 runtime 읽기도 실패한 경우를 각각 다시 확인했다.
  모델 가중치 검증에는 작업용 정책 파일과 공유 동결 가치 모델의 CPU 로드를 사용했다.
- `python scripts/check_track_b_frozen.py --policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`는
  **PASS**였다. fast6 runtime은 PASS, fast6 evidence는 공식 기록이 없어 PENDING이었다.
- `python -m ruff check --select E,F --line-length 120 scripts/fast6_g*.py src/analysis/puct_value_lazy.py src/analysis/tb_v3_fast6*.py src/rt30/fast6.py src/rt30/treecore/*.py tests/test_fast6.py tests/test_fast6_review.py tests/test_fast5.py`와
  `git diff --check`는 통과했다. 린트 범위에 `tests/test_h7_timing.py`를 포함했을 때는 기존 `:133`의
  E731 한 건이 나왔다.

판정 **BLOCK** · 검토 대상 `da3accd` · 이 Review와 `tests/test_fast6_review.py`의 재현 세 사례를 검토
브랜치에 기록한다. 공식 게이트 전에 링크 순회와 G2의 정규 모델 SHA 연결을 보완하고 재검토해야 한다.

### 2026-12-13 · Codex · 일곱 번째 재검토 PASS with minors

`87e8bcf..efef14c`의 코드 `c7ecc5f`와 문서 `efef14c`를 여섯 번째 재검토에서 공식 게이트 전에
수정하도록 한 두 건 및 draft §10·§11에 대조했다. CUDA runtime hash는 `b1baf662e015`다.

| 항목 | 판정 | 확인 결과 |
|---|---|---|
| #1 · 링크를 따라간 뒤의 `..` | **반영 완료** | `scripts/fast6_g0.py:419`–`:453`은 구성 요소를 왼쪽부터 처리한다. 상대 대상은 링크가 있던 디렉터리에서, 절대 대상은 루트에서 해석한다. 링크 뒤의 `..`는 확장된 실제 경로의 부모로 가며, 루트의 `..`는 루트에 머문다. 중첩 상대·절대 링크, `//../../`, 디렉터리 뒤의 `/`와 Linux에서 40개 링크 성공·41개 및 순환 링크 거부를 확인했다. 지난번 안정 경로와 링크 교체·복원 회귀가 모두 통과했다. |
| #2 · G2 시작 상태와 정규 모델 SHA | **반영 완료** | `scripts/fast6_g0.py:314`–`:317`의 `model_files`와 `src/analysis/tb_v3_net.py:46`–`:52`의 `model_identity`는 정책 체크포인트 → 정책 JSON(`with_suffix('.json')`) → 가치 체크포인트 → 가치 JSON(`with_name('best.json')`) 순서다. `scripts/fast6_g2.py:429`–`:449`는 같은 정규 경로를 사용해 시작 상태의 네 SHA를 이 순서로 대조한 뒤에야 패스에 진입한다. 실제 동결 파일은 첫 패스 직전까지 통과했고, 시작 상태에서 네 SHA를 하나씩 다르게 주입하면 각각 종료 코드 2로 worker 생성 전에 거부됐다. 지난번 정책 교체 회귀도 통과했다. |

#### 잔여 지적 및 게이트 영향

- **minor · `scripts/fast6_g0.py:425`–`:443`, `:449`, `:463`–`:485`, draft §10 `:382`.**
  `_link_chain`의 정상 경로에서 링크 순서는 커널과 같다. 경로 오류까지 같은 방식으로 처리하지는
  않는다. 빠진 구성 요소 뒤에도 순회하므로 `absent/../cycle`에서 커널은 `ENOENT`로 끝나지만 도우미는
  순환 링크 한도 오류를 냈다. 일반 파일을 디렉터리처럼 쓰는 `file/../link`에서도 커널의 `ENOTDIR`
  뒤에도 링크를 따라간다. 끝의 `/`는 `Path.parts`에서 사라진다. CLI의 원래 문자열과 달리
  모델 파일 목록·해시·실제 모델 로더는 모두 `Path`로 같은 입력을 사용한다. 링크 대상 문자열 자체가
  일반 파일 뒤의 `/`로 끝나면 도우미는 링크 목록을 반환해도 실제 모델 SHA 읽기는 `ENOTDIR`로 실패한다.
  오타나 링크 대상 삭제로 발생할 수 있다. 실제 모델 읽기가 실패하므로 **게이트 차단 사유 아님**.
  문구를 유효한 모델 경로의 링크 순서로 한정하거나, 경로 오류까지 일치시키려면 첫 조회 실패에서
  멈추고 디렉터리가 필요한 자리와 끝의 `/`를 보존하라.
- **minor · `scripts/fast6_g2.py:438`–`:452`, draft §10 `:393` 및 §11 `:423`.** 시작 상태는 정규 모델에
  고정된다. 다만 종료 상태도 정규 모델과 같다는 사실이 모든 worker가 정규 가중치를 읽었다는 뜻은
  아니다. 시작 후 정책 파일을 교체하면 종료까지 남는 변경은 감지되지만, worker가 중간 파일을 읽은
  뒤 종료 검사 전에 원복되면 SHA 끝점 비교에서 빠진다. 임시 파일로 두 경우의 상태 비교를 확인했다.
  동기화나 배포 도구의 자동 롤백이 겹치면 고의 조작 없이도 가능하며, worker 로드와 겹치는 교체·원복이
  모두 필요하다. §10의 모델 폴더 변경을 피하는 운영 조건에서는 **게이트 차단 사유 아님**.
  §11의 “처음부터 끝까지”는 시작·종료 SHA의 보장으로 한정하라.
- **minor · `scripts/fast6_g2.py:450`–`:456`, `scripts/fast6_g0.py:786`–`:788`, `:1067`–`:1069`,
  `scripts/fast6_g1.py:305`–`:307`, draft §10 `:392`.** G2 기록용 runtime 읽기 실패가 PASS 기록 없이
  중단된다는 문구는 반영됐다. G0-b·G0-c·G1도 `finish_state` 뒤에 `runtime_identity()`를 다시 읽으므로,
  그 읽기에서 처음 실패하면 새 무효 표식을 남기지 않는다. 실행 중 체크아웃이나 파일 삭제로 발생할
  수 있다. 해당 시도는 기록 작성 전에 중단되므로 **게이트 차단 사유 아님**. 최종 기록에는 시작 시
  확보한 identity를 사용하고 변경 확인은 보호된 끝점 검사로 처리하면 이 후속 읽기가 사라진다.
- **nit · draft §10 `:384`, `scripts/fast6_g0.py:74`.** G0-b 예산은 아레나와 S400 두 개다.
  ‘세 예산’을 ‘두 예산’으로 고치면 된다. 단순 문구 오류로 **게이트 차단 사유 아님**.

#### 검증

- 활성 러너 확인 결과 `idle`. 공유 venv와 `PYTHONPATH=src:.:runs/agents/codex/t010/tools`를 사용했다.
- `python -m pytest -q tests/test_fast6.py tests/test_fast6_review.py tests/test_fast5.py tests/test_h7_timing.py`는
  **121 passed (137.53초)**였다.
- `python scripts/check_track_b_frozen.py --policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`는
  **PASS**였다. fast6 runtime은 PASS, fast6 evidence는 PENDING이었다.
- `runs/agents/codex/t010/tools/bin/ruff check --select E,F --line-length 120 scripts/fast6_g*.py src/analysis/puct_value_lazy.py src/analysis/tb_v3_fast6*.py src/rt30/fast6.py src/rt30/treecore/*.py tests/test_fast6.py tests/test_fast6_review.py tests/test_fast5.py`는
  통과했다. 여기에 `tests/test_h7_timing.py`를 포함하면 검토 범위에서 바뀌지 않은 `:133`의 E731 한
  건으로 종료 코드 1이었다. `git diff --check`는 통과했다.
- 경로 차이는 임시 파일에서 Linux의 `os.stat`과 대조했다. G2 시작 검사는 첫 패스 함수를
  대체해 확인했다. 공식 게이트와 GPU 실행, 공식 기록 생성은 없었다.

판정 **PASS with minors** · 검토 대상 `efef14c` · 공식 게이트 전 차단으로 남은 지적은 없다.
이 검토 커밋의 변경 파일은 T-010 Review뿐이다.
