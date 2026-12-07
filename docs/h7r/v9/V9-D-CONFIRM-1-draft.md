# V9-D-CONFIRM-1: V9-D1의 새 표본 독립 확인 계약 (승인, 구현 완료)

- 작성일: 2026-12-07. 상태: **승인 (2026-12-07, 사용자), 구현 완료, 실행 전 Codex 구현 리뷰 대기.** 사용자가 초안 작성을 결정했고(T-003), 개정 2를 승인했다.
- 승인 기록(2026-12-07): 사용자가 §12 항목 1–7을 모두 권장안대로 승인했다("V9-D-CONFIRM-1 권장안대로 승인할게 구현해줘"). 승인 대상은 Codex `PASS with minors`(`4317a21`)를 받은 개정 2(`3f69bb1`, 구현 확인 항목 기록 `102c80e`)다. 항목 7에 따라 AGENTS.md 2.2의 점검 패턴에 `v9_d_confirm`과 T-001 측정 도구 두 개(`selfplay_cprofile`, `selfplay_throughput`)를 더했다. 구현과 계약 JSON은 §13에 적는다.
- 개정 1 (2026-12-07): Codex 초안 리뷰 `BLOCK`(T-003 Review, `37bf7b2`, 검토 대상 `f75355b`)을 반영했다.
  - major 1: G0 생략안을 버리고 G0를 현재 환경에서 다시 한다. 엔진 식별 검사는 상대 factory·예산, seed 파생 파일, `CUBLAS_WORKSPACE_CONFIG`까지 넓혔다(§1, §3).
  - major 2: 확인 계약 전용 bootstrap 설정을 받는 judge·suite 요약을 둔다(§9).
  - major 3: worker 수를 prepare에서 한 번 정하고 모든 단계와 재개에 강제한다(§4).
  - major 4: E1 재개 journal을 실험 SHA와 입력에 묶는다(§5).
  - minor 4건: seed 충돌 검사 범위(§2), 선행 suite 집합의 완전성(§2, §9), 빈 suite의 무판정(§7), E1 미증명 처리 문구(§5).
- 개정 2 (2026-12-07): Codex 재검토 `BLOCK`(`1b7e8ac`, 검토 대상 `a4186b3`)을 반영했다. 개정 1의 여덟 건 가운데 여섯은 해소로 확인됐다.
  - major: 모든 GPU 단계와 재개의 시작에서 실행 환경을 다시 수집해 prepare와 대조한다(§1-8, §4).
  - major: 예산 검사를 `budget(8)` 값이 아니라 arena·E1이 실제로 쓰는 factory 경로의 조립 결과로 한다(§1-3).
  - major: e1-eval journal에 arm·seed·환경·worker를 묶고, verify가 원본으로 gate를 다시 계산한다(§5).
  - minor: `h7c_targets.py`의 실제 경로와 equiv 실행 커밋 `80143db`(§1-4), §9.2 표의 누락 함수, G0 verify의 게임 키·ply 대조(§3).
- 근거: `V9-D-ARENA-1` §14.2 판정 `STRONGER`.
  - judge 기록 `7812ffc`, 실험 SHA `0cf01c86…`.
  - P +3.46%p, 단측 하한 +2.65%p, 반칙 0, E1 PASS, `ratio_exact` 1.033.
  - Codex 독립 재계산은 `PASS with minors`였다(T-003 Review, `afeb702`).
- 이 계약이 필요한 이유: `V9-D-ARENA-1` §7·§11과 `V9-ENTRY-2` §2.3은 `STRONGER`를 승격이 아니라 "새 표본의 독립 확인 계약"으로 넘긴다. 이 계약이 그 확인이다.
- 범위:
  - 엔진, 모델, 예산, 판정 규칙은 `V9-D-ARENA-1`과 같다. **표본만 새로 만든다**: suite 두 묶음, 대국 seed, E1 표본.
  - 결과도 승격이 아니다. `CONFIRMED`이면 V9-D1을 새 엔진 버전으로 동결하는 **별도 단계**로 넘어간다(§11).
  - TB-V3, fast5, `analysis.canonical`, 웹, self-play는 바꾸지 않는다.

---

## 0. 질문

`V9-D-ARENA-1`이 쓴 적 없는 새 opening과 새 E1 국면에서도 다음이 성립하는가: 같은 모델(canonical H3 + H6 v3)과 같은 S400 예산에서 **V9-D1이 TB-V3보다 강하고**, 전술 비퇴보(E1)와 수당 시간(평균·p95 ≤ 1.5)을 지킨다.

## 1. 엔진과 식별 검사 (prepare)

| 항목 | 값 |
|---|---|
| 후보 | V9-D1, `analysis.v9_d1.make_v9_d1_agent(8, …, require_canonical_models=True)`, engine hash `e0d5cb2ce39f4192d244cd5dcafba3eccb851f9e4233e8dad0687b0a88559a68` |
| 상대 | TB-V3 S400, `v9_d_arena.make_opponent` → `h7c_budget.make_budget_agent(8, …)`, engine hash `d0ef0da6b8b9…` |
| 모델 | H3 `efee483284df` / meta `5648b7fb…`, H6 v3 `a0fcccc401a8` / meta `51fd3fa4…` (`tb_v3.MODELS`, 네 파일) |
| runtime | fast5, CUDA runtime hash `7c727150922d…` (`V9-D-ARENA-1` 아레나 기록의 값) |

prepare는 아래를 모두 확인하고, 하나라도 다르면 `IDENTITY_FAIL`로 멈춘다(대국과 G0를 열지 않는다).

1. **이전 계약과 증거:** `V9-D-ARENA-1/arena-contract.json`, `equiv.json`, `judge.json`의 SHA-256이 계약에 고정한 값과 같다.
2. **엔진:** V9-D1 `engine_hash()`와 TB-V3 engine hash가 위 값과 같다. `V9-D-ARENA-1` 계약의 sources 31개의 SHA-256이 그 계약에 고정된 값과 같다.
3. **대국 경로 (실제 조립 결과로 검사):**
   - 예산의 출처:
     - 트리 예산 400 / 800은 `h7c_budget.BASE`(50 / 100)에 factor 8을 곱한 값이다(`h7c_budget.py:64–71`).
     - 솔버 한도와 엔진 옵션은 동결 `tb_v2_value.TB_V2_VALUE`·`ENGINE_OPTIONS`에서 온다. `make_budget_agent`가 `MCTSV8Agent`를 조립할 때 주입한다(`h7c_budget.py:96–98`).
     - `budget(8)`은 400 / 800 두 값만 돌려주고, 이전 계약의 상대 항목도 hash·factor·factory만 기록했다. 그래서 그 값끼리 비교해서는 실제 계산량을 확인할 수 없다.
   - 검사 방법:
     - arena(`_chunk`)와 E1(`_e1_task`)이 실제로 쓰는 **같은 factory 경로**로 양쪽 agent를 만든다.
     - 첫 수 전에 조립된 base agent의 `simulations` = 400, `tactical_simulations` = 800, 솔버 설정 = `TB_V2_VALUE`, 엔진 옵션 = `ENGINE_OPTIONS`인지 확인한다. 다르면 그 판을 두지 않고 멈춘다.
     - 대국 행에는 고정 상수가 아니라 **조립된 agent에서 읽은 예산**을 기록한다. 판 기록 검사가 그 값을 대조한다(이전 `v9_d_arena.py:572`, `615`는 상수 factor 8을 썼다).
   - prepare는 같은 검사를 한 번 해서 결과를 기록한다. arena·E1 worker는 판마다 다시 한다.
   - 이 검사가 상대 factor 7 같은 경로 변경을 막는다. G0는 V9-D1 쪽만 다시 계산하므로 상대 경로를 확인하지 않는다(§3).
4. **seed 파생·샘플링 파일:**
   - 대상: `scripts/run_mcts_v8_benchmark.py`, `scripts/h7c_selfplay.py`, `src/hybrid/h7c_targets.py`(`h7r_budget2.py:431`이 import). 이 세 파일은 이전 계약의 31개 목록 밖이다.
   - 이 확인 계약의 sources에 고정하고, `V9-D-ARENA-1` 단계가 실제로 돈 커밋(기록의 `git.commit`: equiv `80143db`, arena-a `33cd85d`, arena-b `5031f04`, e1-build `bcf63ac`)의 같은 파일과 SHA-256이 같은지 대조한다.
   - Codex 리뷰가 `79a1e7c` 기준으로 세 파일이 그 커밋들과 같음을 확인했다.
5. **모델:** 네 파일 SHA가 `tb_v3.MODELS`와 같다.
6. **runtime:** fast5가 결속돼 있고(`tb_v3_fast5`), CUDA runtime hash가 위 값과 같다.
7. **수치 설정:** `CUBLAS_WORKSPACE_CONFIG`가 설정돼 있으면 거부한다(`h7r_budget.py:219`와 같은 규칙).
8. **실행 환경 기록과 고정:** GPU 이름, 드라이버, Python, PyTorch, CUDA, cuDNN 버전과 네이티브 바이너리(fast4·fast5)의 SHA-256, `build_info.json`을 모아 digest를 만들어 prepare에 기록한다.
   - 이전 실행에는 이 값이 다 남아 있지 않으므로, **이전 실행과의 대조 기준으로는 쓰지 않는다.** 이전 실행과의 동등성은 §3의 G0가 직접 증명한다.
   - 대신 **prepare 이후의 모든 단계가 이 digest에 묶인다.**
     - equiv, e1-build, arena-a, arena-b, e1-eval은 시작할 때와 재개할 때마다 현재 프로세스에서 환경을 **다시 수집**해 prepare의 digest와 대조한다.
     - `CUBLAS_WORKSPACE_CONFIG` 검사도 다시 한다. 다르면 계산 전에 멈춘다.
     - journal에 적힌 digest를 복사해 쓰지 않고, 늘 현재 값을 잰다.
   - 환경이 바뀌었으면(예: PyTorch 업데이트) 그 단계는 진행할 수 없다. 새 prepare와 G0부터 다시 해야 하며, 이는 새 실험 SHA와 재승인을 뜻한다.

## 2. 새 표본

| 항목 | 고정 값 |
|---|---|
| suite | `O1-v9c-a`(seed `202612091`), `O1-v9c-b`(seed `202612092`), 각 600 opening. O1 규칙, 생성 순서 a → b |
| 겹침 | 아래 "선행 집합" 전체와 두 suite 상호 간 `class_id` 겹침 0 |
| 쌍 | opening마다 색을 바꿔 2판, 총 1,200쌍(2,400판) |
| 대국 seed | `O1-v9c-a` 9132, `O1-v9c-b` 9133 (`hybrid.h7r_seeds.ARENA_SEEDS` 블록 안) |
| E1 원천 seed | `202612101`–`202612110` (10묶음 × 100판, canonical S50 + `root_vct2_check=False`) |
| E1 control seed | `20261274` |
| bootstrap seed | `20261273` |

- **선행 집합 (승인 입력, 완전한 목록):**
  - `v9_d_arena.SOURCE_SUITES`의 모든 suite에 **`O1-v9-a`, `O1-v9-b`를 더한다.** 이전 도구의 `SOURCE_SUITES`에는 이 둘이 없다(`v9_d_arena.py:68`).
  - 계약 폴더 `docs/h7r/contracts`, `docs/h7r/contracts-v2`와 `docs/h7r/v9/V9-D-ARENA-1/`의 opening도 포함한다.
  - 구현 때 이 목록을 계약 JSON에 SHA-256과 함께 적는다.
  - suites 단계의 검증은 재생성 일치뿐 아니라, 기록된 제외 목록이 계약의 선행 집합과 **정확히 같은지**도 확인한다(누락된 목록으로 재생성해도 일치해 버리는 경우를 막는다).
- **seed 등록:** 새 registry `src/hybrid/h7r_suite_seeds_v9c.py`에 등록한다(승인 직후, suite·대국을 만들기 전). 고정 registry는 고치지 않는다.
- **충돌 검사 `conflicts(root)`의 범위:**
  - 고정 registry 다섯 개(`h7r_seeds`, `h7r_suite_seeds_dev2`, `h7r_suite_seeds_s400`, `h7r_v9_stage1_seeds`, `h7r_suite_seeds_v9`), v1 예약, 학습·측정·S1 seed 범위, 내부 중복.
  - **커밋된 JSON 기록의 seed 키 전체.** 스칼라 값뿐 아니라 배열(예: `e1.sources.seeds`)과 seed map(예: `TB-V3-BUDGET-1/budget-contract.json`의 timing map 9112–9114)도 읽는다.
  - 이전 registry의 정규식(`h7r_suite_seeds_v9.py:45`)만 복제하면 배열과 map을 놓친다.
- **미사용 확인:**
  - 2026-12-07 `79a1e7c` 기준, 위 16개 seed는 위 범위 모두에서 충돌 0이다(Codex 리뷰 확인).
  - v2 arena 블록에서 쓰였거나 예약된 값은 9101–9131이다(9112–9114는 timing map 예약).
  - `202612110`은 정수 seed로만 쓰이고, 날짜로 해석하는 경로는 없다.

## 3. 단계 0: 등가 검사 G0 (현재 환경, 아레나 전)

`V9-D-ARENA-1` §3과 같은 검사를 지금의 checkout·바이너리·GPU 환경에서 다시 한다.

- 표본: V9-OBSERVE-1 S400-A 300판 + S400-B 218판(518판), 강제 replay.
- 검사: G0-a base 불변, G0-b `V9-D0-1` D 결정 동일, G0-c 나머지 경로 동일, 대국마다 모델 SHA. 규칙과 비교 필드는 `V9-D-ARENA-1` §3·§13.2 그대로다.
- 하나라도 어긋나면 **`G0_FAIL`**로 멈춘다.
- **완결성:**
  - G0 manifest는 SHA로 고정된 이전 계약의 입력(OBSERVE samples·replay, `V9-D0-1` normal 행)에서 만든다.
  - verify는 행 수만 세지 않고 다음을 대조한다: 정확한 게임 키 집합(중복 없음), 게임마다 비교 대상 ply 목록, 합계 518판 / 7,288수.
  - 이전 `judge_equiv`와 verify는 행 수로만 완결을 정한다(`v9_d_arena.py:527`, `1344–1350`). 그래서 같은 키 두 개와 빈 ply 목록이 `G0_PASS`가 될 수 있다.
- **목적과 범위:**
  - G0가 증명하는 것: 이전 실행 이후 바뀌었을 수 있는 PyTorch, CUDA, 드라이버, 네이티브 빌드가, 보관된 518판 / 7,288수에서 **V9-D1 쪽의 수를** 바꾸지 않았다.
  - G0는 기록된 수를 강제로 두며 진 쪽 agent만 부른다(`v9_d_arena.py:427–449`). 그래서 상대 TB-V3 S400의 새 대국 수열은 G0의 범위 밖이다. 상대 경로는 §1-3의 조립 검사가 맡고, G0 뒤의 환경 변화는 §1-8의 단계별 재수집이 막는다.

## 4. 아레나

`V9-D-ARENA-1` §4와 같다. 다른 것은 suite와 seed뿐이다.

- 장치는 데스크톱 GPU(`cuda`)다.
- 통계:
  - P = score − 0.5, opening 쌍 단위로 계산한다.
  - suite 50:50 층화 percentile bootstrap 20,000회(**seed `20261273`**), 단측 α 0.025.
  - class 단위 민감도를 함께 보고한다.
- **worker 수 (고정 방식):**
  - 값은 운영 값이다. 기본 6이고, T-001 처리량 스윕(`SWEEP_PASS`)이 prepare 전에 나오면 그 선택값(6–8)을 쓴다.
  - **prepare에서 한 번 정해 기록하고, equiv, e1-build, arena-a, arena-b, e1-eval, 그리고 모든 재개에 강제한다.** 다른 값으로 실행하면 그 단계가 거부한다.
  - worker 수와 §1-8 환경 digest(재개 때 다시 잰 현재 값)를 대국 journal의 identity(signature)에 넣는다. 그래서 다른 부하나 환경에서 둔 행은 재개 때 섞이지 않는다.
  - 이전 도구는 signature에 worker 수가 없고 이번 실행의 값만 기록한다(`v9_d_arena.py:714–724`, `1178`, `1195`).
  - 시간비(§6)는 이 고정 부하에서 얻은 측정값으로 해석한다.
- 재개:
  - suite마다 JSONL journal에 이어서 기록하고, identity가 같은 행만 받는다.
  - 마지막 줄이 잘려 있으면 그 줄을 버리고 그 판을 다시 둔다. 잘린 줄은 로그에 남긴다.

## 5. E1 전술 비퇴보

`V9-D-ARENA-1` §5와 같은 방법·기준에 새 표본을 쓴다.

- **새 표본** `docs/h7r/v9/V9-D-CONFIRM-1/e1_v9d1c_manifest.json`:
  - 원천 seed는 `202612101`–`202612110`, control seed는 `20261274`다.
  - 묶음당 100판, 최대 10묶음이다.
  - `E1-P ≥ 5`가 처음 되는 묶음에서 멈춘다. 10묶음에서도 `E1-P < 5`면 `INVALID_INSUFFICIENT_E1P`이고, 판정 없이 `END`다.
  - D4 중복 제외 대상은 `V9-D-ARENA-1`의 네 개(`e1`·`e1s`·`e1h`·`e1_budget2`)에 **`V9-D-ARENA-1/e1_v9d1_manifest.json`을 더한 다섯 개**다(추가로 빠지는 국면 47개: E1-P 7, E1-C 40).
  - 표본은 아레나 결과를 보기 전에 동결한다. 원천 대국은 V9-D1을 쓰지 않는다.
- **재개 journal (원천 대국, screen, pool):**
  - 각 행에 실험 SHA, 원천 seed, 제외 manifest 다섯 개의 SHA, 입력 manifest SHA, worker 수와 환경 digest를 적는다.
  - **이 identity가 지금과 다른 행은 거부한다.** 이전 도구는 원천 대국을 game index로만, screen·pool을 position key로만 재사용한다(`v9_d_arena.py:1069–1099`). 그래서 실험 SHA가 바뀐 뒤에도 옛 screen/pool 판정이 섞일 수 있다.
  - 마지막 줄이 잘렸으면 그 줄을 버리고 다시 계산한다.
  - E1 truth의 360초 벽시계 제한(`h7r_budget2.py:330–345`)이 부하에 민감하므로, worker 수는 §4의 고정 값을 쓴다.
- **평가:** 국면마다 3 seed로, V9-D1 S400과 TB-V3 S400을 `h7r_budget2.evaluate_position_b2`로 평가한다.
- **e1-eval journal과 verify:**
  - 이전 도구는 두 arm의 partial이 같은 실험 SHA·manifest SHA·position key를 공유하고, 로더가 arm을 보지 않는다(`v9_d_arena.py:1258–1273`, `v9_d0.py:1135–1139`). 그래서 상대 partial을 후보 파일로 잘못 복사하면 후보 결과가 상대 결과로 집계돼 비교가 동률 PASS가 될 수 있다.
  - 각 행에 arm, 엔진 ID와 engine hash, 국면별 seed, 실험 SHA, manifest SHA, worker 수, 환경 digest를 적는다. 로더는 그 arm·조건과 다른 행을 거부한다.
  - verify는 기록의 집계끼리 비교하지 않는다(이전 `v9_d_arena.py:1360–1363`). **manifest와 두 arm의 원본 행에서 지표와 gate를 다시 계산해** 기록과 대조한다.
- **기준 (모두 만족):**
  - `unsound_witness == 0`
  - `rescue_rate`(V9-D1) ≥ `rescue_rate`(TB-V3)
  - `veto_recall`(V9-D1) ≥ `veto_recall`(TB-V3)
  - `false_veto`(V9-D1) ≤ `false_veto`(TB-V3)
  - 비교는 정확한 분수로 한다. 양쪽 분모가 모두 0이면 퇴보 없음이고, 한쪽만 0이면 비교 불가로 실패다.
- **미증명(UNKNOWN·TIMEOUT) 처리:** `V9-D-ARENA-1`과 같은 분류(`scripts/e1_evaluate.py`)를 쓰며, 별도 게이트를 두지 않는다.
  - E1-P에서 최종 수가 증명되지 않으면 rescue 점수를 받지 않는다(분모에는 남는다, `e1_evaluate.py:155–165`).
  - `veto_recall`의 분모는 veto 전 수가 `PROVEN_LOSS`인 실행이다.
  - E1-C에서 최종 수가 TIMEOUT이어도 veto가 없으면 `NO_VETO`로 분류된다(`e1_evaluate.py:63`).
  - 미증명 수와 비율은 엔진별로 서술한다(§8).

## 6. 수당 시간

`V9-D-ARENA-1` §6과 같다.

- 기준: `ratio_exact`의 평균 ≤ 1.5, p95 ≤ 1.5.
- 출력 키는 `tested_v9_d1` / `opponent_tb_v3_s400`이다.
- 경로별(tree, stage4, stage5, 그 밖) 평균·p95를 기록한다.
- 측정은 §4의 고정 worker 수에서 한다.
- 넘으면 기력 판정과 별도로 `COST_EXCEEDED`로 기록한다.

## 7. 판정 (사전 고정, 위에서부터)

1. **`IDENTITY_FAIL`:** §1 검사 실패. G0와 대국을 열지 않는다.
2. **`G0_FAIL`:** §3 등가 검사 실패. 아레나를 열지 않는다.
3. **`INVALID_INSUFFICIENT_E1P`:** E1 표본이 부족하다. 판정 없이 `END`다.
4. **`INVALID_NO_PAIRS`:** 어느 한 suite에서 점수를 매길 수 있는 쌍이 0이다(예: 모든 쌍에서 상대 반칙). 판정 없이 `END`다.
   - 반칙 수와 상대 반칙 쌍 수는 기록한다.
   - 이전 helper는 이 경우 0으로 나눈다(`h7r_eval.py:318`, `h7r_p1.py:563`). 새 judge는 bootstrap 전에 각 suite의 쌍 수를 확인한다.
5. 아레나와 E1을 마친 뒤 네 항목을 본다.
   - **강도:** P의 단측 하한 > 0.
   - **반칙:** V9-D1 반칙 0, 상대 반칙 쌍 0.
   - **E1:** §5 기준 모두 통과.
   - **시간:** §6. 통과 여부를 따로 기록한다.
6. 결과:
   - 강도·반칙·E1 통과 → **`CONFIRMED`.** V9-D1을 새 엔진 버전으로 동결하는 별도 단계로 간다(§11). 시간을 넘었다면 `CONFIRMED (COST_EXCEEDED)`로 적고, 동결 단계로 갈지 사용자가 정한다.
   - 강도는 통과했지만 E1이나 반칙이 실패 → **`END_TACTICAL`.**
   - P 상한 < 0 → **`WEAKER`.**
   - 그 밖 → **`NOT_CONFIRMED`.**
   - `END_TACTICAL`, `WEAKER`, `NOT_CONFIRMED`이면 V9-D1을 동결하지 않는다.

## 8. 서술 (판정과 무관)

- `V9-D-ARENA-1` §8의 모든 항목: 경로별 D 처리, 재생, 검사당 노드·초, 승·무·패, 판 길이, suite별 P, 경로별 시간.
- E1 미증명 수와 비율(엔진별, E1-P / E1-C별).
- **두 계약 합산값(서술 전용):** `V9-D-ARENA-1`과 이 계약의 2,400쌍을 합친 P와 구간이다.
  - 판정에는 쓰지 않는다. 결과를 본 표본과 섞으면 독립 확인이 아니게 된다.
- E1 두 표본(`e1_v9d1`, `e1_v9d1c`)의 rescue·recall 비교.
- §1-8 실행 환경 기록과, G0에서 잰 시간(서술).

## 9. 단계·산출물과 구현 (승인 뒤, 새 파일만)

### 9.1 단계 (`docs/h7r/v9/V9-D-CONFIRM-1/`)

| 단계 | 내용 | 기록 |
|---|---|---|
| prepare | frozen 검사, §1 식별 검사 1–8, seed 충돌 0, 선행 집합 SHA, worker 수 고정 | `prepare.json` |
| unit | `tests/test_v9_d1.py`(바뀌지 않은 엔진 테스트를 fast5로 다시 실행), `tests/test_v9_d_confirm.py` | `unit.json` |
| equiv | §3 G0 (GPU, 518판 강제 replay) | `equiv.json` |
| suites | `O1-v9c-a`, `O1-v9c-b` 생성·검증(선행 집합 완전성 포함)·커밋 | `suites.json` |
| e1-build | §5 표본 구축·동결 | `e1-build.json` |
| arena-a / arena-b | suite마다 600쌍 | `arena-a.json`, `arena-b.json` |
| e1-eval | §5 평가 (V9-D1, TB-V3) | `e1-eval.json` |
| judge | §7 판정, §6 시간, §8 서술 | `judge.json` |

- 각 단계는 앞 단계 기록(커밋된 것)을 확인한 뒤에만 돈다.
- `IDENTITY_FAIL`, `G0_FAIL`, `INVALID_INSUFFICIENT_E1P`, `INVALID_NO_PAIRS`이면 실행 스크립트가 그 자리에서 멈춘다.
- 진행 출력과 원본 위치는 `V9-D-ARENA-1` §9와 같다.
  - `hybrid.progress`로 약 1분마다 진행률을 낸다. pool 결과는 `run_chunks`로 완료 순서대로 받는다.
  - 원본은 `runs/h7r/V9-D-CONFIRM-1/`에 둔다. 커밋하는 것은 집계와 로그뿐이다.

### 9.2 구현

- **설정 객체:** 확인 계약의 값(계약 ID·형식, seed registry, bootstrap `stats`, suite 이름, 선행 집합, E1 제외 다섯 개, 출력·journal 경로, worker 수)을 하나의 설정으로 모은다. 모든 단계 함수가 이것을 인자로 받는다.
- **`scripts/v9_d_confirm.py` (신규):** 계약 작성(`write-contract`), 9단계, `verify`.
  - `scripts/v9_d_arena.py`(끝난 계약의 고정 source)는 import만 한다.
  - 이전 함수는 아래 세 부류로 나눈다. 구현 때 함수마다 확인해 목록을 계약에 적는다.
  - **(가) 그대로 쓴다. 묶인 상수가 두 계약에서 같은 값이다(불변 상수로 명시):**

    | 이전 코드 (`v9_d_arena.py`) | 읽는 상수 |
    |---|---|
    | `e1_gate`, D 서술 `d_descriptive`(673) | 경로 분류(`CHECKED_ROUTES` 등) |
    | `times_summary`(637, 658–665), `check_times`(614–627) | 경로 분류, 시간 한도 1.5, 엔진 라벨 |

  - **(나) 새 파일에서 설정을 받는 형태로 다시 쓴다. 상수가 이전 계약에 묶여 있다:**

    | 이전 코드 (`v9_d_arena.py`) | 묶인 상수 |
    |---|---|
    | `judge_body`(813–818), `games_summary`(703–711) | `STATS`, 이전 bootstrap seed `20261271` |
    | `arena_identity`(714–724), arena 단계(1152, 1170–1216) | `CONTRACT_ID`, `ARENA`, `RUNS` |
    | E1 구축(1066–1099), `_load_excluded_d4`(746), e1-eval(1255–1275) | E1 seed, 이전 제외 네 개, arm 없는 partial |
    | suite 선행 집합(68, 960, 1034), `build_suites`(977), `suite_checks`(1000) | `SOURCE_SUITES`(O1-v9-a/b 없음), `SUITE_ORDER`(확인 suite 이름을 넣으면 `KeyError('v9-a')`) |
    | `stamp`, `record_format`, `committed_record`, `_begin`, `check_stamp`(280–309, 1318) | 이전 계약 ID·형식·단계 순서 |
    | `_load_g0_manifest`(906), `build_g0_manifest`(483), `judge_equiv`(523) | 이전 prepare 경로, 이전 계약의 `inputs.observe/d0` 구조, 행 수만 보는 완결성 |
    | 계약 경로(134, 1259, 1321) | `CONTRACT` |

  - **(다) 다시 쓰고 조립 검사를 넣는다:** `play_game`(554–572), `check_game`(615), `_chunk`(595), `_e1_task`(766). factory 기본값과 상수 factor 8을 읽으므로, §1-3대로 조립된 agent의 예산을 확인하고 그 값을 기록한다.
- `scripts/v9_d_confirm_run.sh` (신규): `v9_d_arena_run.sh`와 같은 방식이다. `bash scripts/v9_d_confirm_run.sh [마지막 단계]`로 실행한다.
- `src/hybrid/h7r_suite_seeds_v9c.py` (신규): §2의 seed 등록과 넓힌 `conflicts(root)`.
- **`tests/test_v9_d_confirm.py` (신규), 리뷰가 요구한 fixture를 포함한다:**
  - 식별:
    - arena·E1의 정상 호출 경로에 factor 7을 주입하면 첫 수 전에 거부된다.
    - 예산 변경, `CUBLAS_WORKSPACE_CONFIG` 설정, seed 파생 파일 SHA 변경 → 각각 `IDENTITY_FAIL`.
  - 환경: 코드와 worker는 같고 환경 digest만 다른 상태로 equiv·arena·e1-build·e1-eval을 시작하거나 재개하면 계산 전에 거부된다.
  - e1-eval: 다른 arm의 행, 다른 환경 digest의 행을 로더가 거부한다. 원본 행을 바꾸면 verify가 다시 계산한 gate와 기록이 어긋나 실패한다.
  - G0 verify: 같은 게임 키 두 개, 빈 ply 목록, 합계가 518 / 7,288이 아닌 입력 → `G0_FAIL`.
  - bootstrap: 두 seed(20261271 / 20261273)에서 하한이 갈리는 합성 입력에서, 확인 계약 judge가 새 seed의 값과 확인 계약의 verdict·next step 문자열을 낸다. `V9-D-ARENA-1` 기록으로 이전 judge 값을 재현하는 회귀 검사도 함께 둔다.
  - worker: 다른 worker 수로 arena 재개·E1 재개를 시도하면 거부한다.
  - E1 journal: 이전 E1 기록을 둔 채 실험 SHA를 바꾼 fixture에서 옛 행을 거부한다. 같은 SHA의 중단·재개, 잘린 마지막 줄 처리도 검사한다.
  - seed: 9112, 그리고 배열 속에 든 제안 seed가 거부된다.
  - suite: 선행 집합에서 O1-v9-a를 뺀 기록은 suites 검증이 거부한다. 선행 suite의 D4 복제가 들어오면 거부한다. 아레나 record/journal 경로가 확인 계약 쪽인지 확인한다.
  - 빈 suite: 점수화 가능한 쌍이 0인 suite → `INVALID_NO_PAIRS`(예외가 아님).
  - 판정 순서, `CONFIRMED` / `NOT_CONFIRMED` 이름.
  - 임시 git 저장소에서 prepare → unit → equiv(작은 표본) → suites → verify.
- **구현 때 확인할 것 (Codex 개정 2 리뷰 `PASS with minors`, `4317a21`):**
  1. 조립 검사는 양쪽 공통 예산(400 / 800, 솔버 설정)과 따로, 후보 base의 `root_vct2_check=False`, 상대의 `True`, 후보의 D 검사 설정(K, 예산, 교체 규칙)을 각각 비교한다.
  2. 재사용 표 (가)에 고정 factor와 E1 지표 방향(`E1_HIGHER_IS_BETTER` / `LOWER`)을 불변 상수로 적는다. 새 `check_game`은 행에 기록된 실제 예산 필드를 대조한다. E1 control seed `20261274`는 상수가 아니라 인자로 넘긴다.
  3. 환경이 바뀌었을 때 새 실험 SHA를 만드는 계약 필드를 정하고, 환경 digest에 들어갈 실행 플래그(예: `CUBLAS_WORKSPACE_CONFIG`, torch 결정론 설정, 스레드 수)를 목록으로 적는다.
  4. e1-eval verify는 원본으로 다시 계산하기 전에, 두 arm의 국면 집합이 manifest와 정확히 같고 행마다 실제 run seed 세 개가 모두 있는지 확인한다.
- **고정:** 계약 JSON의 sources에 위 새 파일, `v9_d_arena.py`, 엔진·동결 의존 파일, §1-4의 세 파일을 SHA-256으로 고정하고 `h7r_p1.Guard`로 실행 중 변경을 막는다. 승인 뒤 바뀌면 재승인이다.
- **실행 전 리뷰:** 구현은 Codex 리뷰 PASS 뒤에만 데스크톱으로 넘긴다(`docs/agents/roles/claude.md`).

## 10. 비용과 검정력

| 단계 | 예상 | 근거 |
|---|---|---|
| prepare · unit · suites | 약 10–20분 | `V9-D-ARENA-1` 실측 범위 |
| equiv (G0) | 약 1시간 | `V9-D-ARENA-1` 실측 3,116초(6 worker) |
| e1-build | 약 2–4시간 | `V9-D-ARENA-1` 3묶음 약 3.6시간(10 worker). 묶음 수는 E1-P에 따라 달라진다 |
| arena 1,200쌍 | 약 9.5–10.5시간 | `V9-D-ARENA-1` arena-a 17,219초 + arena-b 17,900초(10 worker). 6 worker도 처리량이 약 1.0배였다(§14.2 운영 기록) |
| e1-eval | 약 0.5–1시간 | 표본 국면 × 3 seed × 2 엔진 |
| 합계 | 약 14–17시간 | suite 단위로 나눠 돌릴 수 있다 |

- **검정력(계획용 근사, 강도 항목만):**
  - `V9-D-ARENA-1`의 suite별 쌍 SD로 구한 표준오차는 약 0.424%p이고, 하한 > 0이 되는 점추정 임계점은 약 0.832%p다(Codex 계산).
  - 참 효과별 강도 통과 확률:

    | 참 효과 | +3.46%p | +2.0%p | +1.5%p | +1.0%p |
    |---|---|---|---|---|
    | 통과 확률 | 약 1.000 | 약 0.997 | 약 0.942 | 약 0.654 |

  - 첫 아레나의 추정치에는 승자의 저주(winner's curse)로 부풀려진 몫이 있을 수 있다. 그래도 참 효과가 +1.5%p 이상이면 이 표본 크기로 충분하다.
  - 표본을 늘리는 안은 두지 않는다(§12-4).
- **E1 표본 도달 가능성:**
  - `V9-D-ARENA-1`은 300판(3묶음)에서 E1-P 7이었다.
  - 단순 포아송 근사로 1,000판 안에 E1-P ≥ 5일 확률을 구하면 다음과 같다(Codex 계산).
    - 같은 비율이면 거의 1이다.
    - 100판당 기대가 1개로 낮아지면 약 0.97이다.
    - 0.5개로 낮아지면 약 0.56이다.
  - 국면 군집과 D4 추가 제외 47국면을 고려한 예측은 근거가 부족하다. 부족하면 `INVALID_INSUFFICIENT_E1P`로 끝난다.

## 11. 해석 규칙 (사전 고정)

- `CONFIRMED`는 승격이 아니다. 다음 단계는 **V9-D1 엔진 버전 동결 단계**이고, 별도 작업과 사용자 승인으로 한다. 그 단계에서 할 일:
  - V9-D1 code manifest를 만든다(예: `tests/v9_d1_frozen.sha256`).
  - `check_track_b_frozen.py`에 V9-D1 항목을 더한다.
  - AGENTS.md §1에 동결 규칙을 더한다.
- canonical 승격(웹·self-play에 쓰기)은 그 뒤의 또 다른 단계다.
- `NOT_CONFIRMED`나 `WEAKER`이면 V9-D1을 동결하지 않는다. 두 계약의 합산으로 다시 판정하지 않는다. 다음 후보는 사용자가 정한다(`V9-D-ARENA-1` §11).
- 결과를 본 suite로 표본을 늘리거나 규칙을 다시 해석하지 않는다(`V9-ENTRY-2` §2.3).
- S50은 이 계약에서 재지 않는다.

## 12. 승인 때 정할 것

1. **G0와 환경 고정:** G0를 현재 환경에서 다시 한다(약 1시간, §3). 그리고 prepare의 환경 digest를 모든 단계와 재개에서 다시 재서 대조한다(§1-8).
   - 실행 도중 PyTorch나 드라이버를 바꾸면 그 단계는 멈추고, 새 prepare·G0와 재승인이 필요하다.
   - 개정 전 초안의 "G0 생략"안은 이전 환경 기록이 부족해 철회했다(Codex major 1).
2. **새 표본과 seed:**
   - suite `202612091`·`202612092`(`O1-v9c-a` / `-b`), 대국 9132·9133
   - E1 원천 `202612101`–`202612110`, control `20261274`, bootstrap `20261273`
   - 선행 집합에 `O1-v9-a/b`와 `V9-D-ARENA-1` 폴더를 넣는다(§2).
3. **E1:** 같은 기준과 멈춤 규칙(`E1-P ≥ 5`)을 쓴다. D4 제외 대상에 `e1_v9d1_manifest.json`을 더한다. 미증명 처리는 §5 문구대로다.
4. **판정 규칙:**
   - `V9-D-ARENA-1` §7과 같은 네 항목을 쓰고, 이름은 `CONFIRMED` / `NOT_CONFIRMED`로 바꾼다.
   - 무판정 종료로 `IDENTITY_FAIL`, `G0_FAIL`, `INVALID_NO_PAIRS`를 둔다.
   - 확인 표본은 1,200쌍(같은 크기)이다. 표본을 늘리거나 순차 검정을 두지 않는다.
5. **worker 수:** 운영 값(기본 6, T-001 스윕 선택값이 있으면 그 값)을 prepare에서 한 번 정하고, 모든 단계와 재개에 강제한다(§4).
6. **`CONFIRMED` 뒤 처리:** §11대로 동결 단계는 별도 작업으로 연다. 자동으로 진행하지 않는다.
7. **AGENTS.md 2.2 점검 패턴:**
   - 지금 패턴(`v9_d_arena|_run\.sh|…`)은 러너 스크립트(`v9_d_confirm_run.sh`)는 잡지만, `v9_d_confirm.py`를 따로 실행하면 잡지 못한다.
   - 권장: 패턴에 `v9_d_confirm`을 더한다. AGENTS.md 변경이라 사용자 OK가 필요하다.
   - 같은 이유로 T-001 측정 도구(`selfplay_cprofile`, `selfplay_throughput_s400`)도 더할지 함께 정한다.

## 13. 구현 기록 (승인 뒤, 2026-12-07)

### 13.1 파일

| 파일 | 내용 |
|---|---|
| `scripts/v9_d_confirm.py` | 계약 작성(`write-contract`), 9단계, `verify`. `v9_d_arena.py`는 import만 한다 |
| `scripts/v9_d_confirm_run.sh` | 데스크톱 실행. `v9_d_arena_run.sh`와 같은 방식이고, prepare 뒤 `IDENTITY_FAIL`에서도 멈춘다 |
| `src/hybrid/h7r_suite_seeds_v9c.py` | §2의 seed 등록. `conflicts(root)`는 고정 registry 다섯 개와, 커밋된 JSON의 seed 키 아래 정수 전부(스칼라·배열·map)를 본다 |
| `tests/test_v9_d_confirm.py` | 계약 형식, 조립 검사(factor 7 거부, 정상 factory 경로 주입 포함), bootstrap seed, bound journal, G0 완결성, E1 원본 재계산, 판정, 임시 git 저장소 단계 |
| `docs/h7r/v9/V9-D-CONFIRM-1/confirm-contract.json` | 계약(모든 단계 승인). 실험 SHA는 §13.3 |

### 13.2 구현에서 정한 세부 (초안의 뜻을 바꾸지 않는 범위)

- **조립 검사(§1-3):** `assembly_of`가 agent 객체에서 V8 설정 전부(`V8_DEFAULTS`의 키와 `root_vcf_table`), E4 설정, V9-D1 층(K, 예산, 자식 수, 솔버 클래스)을 읽어 digest로 만든다. 기대값은 `TB_V2_VALUE` + `h7c_budget.budget(8)` + `ENGINE_OPTIONS`이고, 후보 쪽만 `root_vct2_check=False`다. 계약 `identity.assembly`에 양쪽 기대값을 적고, 대국 행마다 실제 조립값을 기록한다.
- **선행 집합(§2):** `V9-D-ARENA-1/` 폴더는 원천 폴더로 넣지 않았다. 그 폴더의 opening은 `O1-v9-a`, `O1-v9-b`가 전부이고 둘은 이미 제외 suite다. 폴더의 단계 기록(예: `e1-eval.json`의 `arms` map)을 `h7r_dev_suites.source`가 평가 계약의 arm 표본으로 잘못 읽기 때문이다. 원천 목록은 `SOURCE_SUITES` + `O1-v9-a/b` + `docs/h7r/contracts`, `docs/h7r/contracts-v2`이며 계약에 적었다.
- **seed 등록의 자기 충돌 방지:** 이 계약의 suite 두 파일(`docs/h7r/suites/O1-v9c-a/b.json`)도 자기 출력으로 보고 충돌 검사에서 뺀다. `V9-D-ARENA-1`의 registry는 자기 폴더만 빼서, suites 단계 뒤로는 `tests/test_v9_d_arena.py`의 seed 검사가 자기 suite(202612061/2)와 충돌해 실패한다. 이 파일은 끝난 계약의 고정 파일이라 고치지 않았다(T-004 Log).
- **환경(§1-8):** 각 프로세스가 모델을 불러오기 전에 한 번 환경을 모은다(`environment`). 부모 프로세스는 단계 시작·재개 때, worker는 첫 작업 때 잰다. 모든 결과 행에 worker의 환경 digest가 붙고, 부모가 prepare 값과 다르면 쓰기 전에 거부한다.
- **G0 manifest:** `da.build_g0_manifest`에 이 계약의 `inputs.g0`(이전 계약의 SHA 고정 입력 그대로)를 넣어 만들고, 합계가 이전 prepare의 518 / 7,288 / 4,904와 같은지 확인한다.
- **이전 판정 재현:** `judge_body`에 이전 계약의 `STATS`를 넣으면 `V9-D-ARENA-1` judge의 P를 정확히 재현한다(데스크톱 데이터가 있을 때만 도는 테스트, 2026-12-07 이 checkout에서 통과).

### 13.3 계약

- 실험 SHA와 sources 수는 `write-contract` 출력과 T-004 Log에 적는다. 구현 리뷰에서 고칠 점이 나오면 계약을 다시 만들고 재승인을 기록한다.

### 13.4 구현 리뷰 반영 (Codex `BLOCK`, `6137136`, 검토 대상 `96eb942`)

major 7건과 minor 2건을 모두 받아들여 고쳤다. Codex가 둔 실패 테스트 10개(`tests/test_v9_d_confirm_review.py`, Codex 브랜치)가 고친 코드에서 모두 통과한다.

| 지적 | 고친 내용 |
|---|---|
| M1 제외 파일의 SHA가 계약에 없음 | 계약 `suites.exclude.sources`에 커밋된 제외 파일 28개의 경로와 SHA-256을 고정했다. suites·verify는 폴더를 다시 훑지 않고 이 목록만 쓰고, prepare 식별 항목 1b가 이 목록을 확인한다 |
| M2 환경에 실제 스레드 수 없음, worker가 계산 뒤 검사 | 환경 수집 전에 intra-op 스레드를 1로 맞추고(모델 로더와 같음) 실제 intra/inter-op 수를 기록한다. 모든 worker 작업은 계산 전에 자기 digest를 prepare 값과 대조한다. 계약에 `environment.epoch`(바꾸면 새 실험 SHA)를 두었다 |
| M3 줄바꿈 없는 완전한 마지막 행 | 재개 전에 줄바꿈을 복구한다(bound journal과 아레나 journal 모두) |
| M4 screen·pool이 상위 입력에 묶이지 않음 | 행마다 입력 국면의 digest를 기록하고, 재개 때 지금 입력과 다르면 거부한다 |
| M5 manifest·suite 발행 뒤, 기록 전 중단 | 커밋되지 않은 기존 출력이 다시 만든 결과와 같으면 그대로 두고 기록을 발행한다. 다르면 거부한다 |
| M6 e1-eval verify가 binding을 믿고 결과를 재계산하지 않음 | binding 전체를 계약과 단계 기록에서 다시 만들고, 행의 class와 run마다 outcome·unsound를 truth에서 다시 계산해 대조한다 |
| M7 로컬 커밋 뒤 push 실패 | 러너가 시작할 때 origin보다 앞선 커밋이 있으면 먼저 push한다. 실패하면 멈춘다 |
| minor 소스 변경과 IDENTITY_FAIL | 계약 sources에 고정된 파일이 바뀌면 `load_contract`가 기록 없이 멈춘다(더 엄격한 정지). 그 밖의 식별 실패는 `IDENTITY_FAIL` 기록이다. 테스트에 seed 파생 파일 변경 시 항목 4 실패를 추가했다 |
| minor 재사용 목록 | 계약 `reuse`에 그대로 쓰는 함수(공통 상수), 이 계약 입력을 넣는 함수, 다시 쓴 함수를 적었다 |

- 계약은 다시 만들었고 실험 SHA가 바뀌었다(T-004 Log). **승인 표시는 `false`로 두었다.** 사용자의 재승인 뒤에 `approved`만 `true`로 바꾼다(`approved`는 실험 SHA에 들어가지 않는다). 그 전에는 어느 단계도 돌지 않는다.

### 13.5 재리뷰 반영 (Codex `BLOCK`, `d66e720`·`e87acf8`, 검토 대상 `93343f1`)

M6·M7을 고치면서 생긴 major 3건을 받아들여 고쳤다. Codex의 재현 테스트 3개(`tests/test_v9_d_confirm_rereview.py`, Codex 브랜치)와 이전 10개가 고친 코드에서 모두 통과한다. 같은 경우를 이 브랜치의 `tests/test_v9_d_confirm.py`(`E1TruthOrderTest`, `RunnerRetryTest`)에도 두었고, 고치기 전 코드에서는 실패한다.

| 지적 | 고친 내용 |
|---|---|
| R1 뒤 seed의 truth가 앞 seed 판정에 쓰임 | verify가 평가기(`h7r_budget2.evaluate_position_b2`)와 같은 순서로 다시 계산한다: manifest truth에서 시작해, seed마다 그 run의 `pre`·`played` truth를 판정 직전에 더한다. metric은 평가기와 같이 최종 truth 합집합을 쓴다 |
| R2 `truths_added`가 manifest truth를 덮어씀 | `truths_added`와 manifest truth의 키가 겹치면 거부한다. `truths_added`는 run들이 처음 필요로 한 키와 정확히 같아야 하고(`computed_in_eval` 표시 포함), `pre`는 첫 검사 수(검사가 없으면 둔 수)여야 한다 |
| R3 재시도 push가 무관한 로컬 커밋까지 게시 | push 전에 origin 이후의 커밋을 하나씩 검사한다: merge가 아니고, 단계 기록 파일(단계 기록, 그 단계의 suite·E1 manifest, stage-logs)을 새로 추가하기만 해야 한다. 하나라도 아니면 push하지 않고 멈춘다. 이 기록들은 러너가 커밋 전에 이미 `verify`했다 |

- 계약은 다시 만들었고 실험 SHA가 바뀌었다(T-004 Log). 승인 표시는 계속 `false`다.

### 13.6 4차 리뷰 반영 (Codex `BLOCK`, `4fbd334`, 검토 대상 `9848347`)

E1 두 건은 해결로 확인됐다. 남은 major 1건(R3의 허용 경로가 넓음)을 받아들여 고쳤다.

| 지적 | 고친 내용 |
|---|---|
| R3' 재시도 push가 stage-logs 아래 임의 로그, 다른 단계의 로그, 단계 기록 없이 커밋한 suite·E1 manifest도 게시 | 로컬 커밋마다 새로 추가된 단계 기록 `<stage>.json`이 정확히 하나 있어야 한다. 함께 허용하는 파일은 그 단계의 출력(suites의 suite 두 개, READY인 e1-build의 E1 manifest)과, `stage-logs/` 바로 아래 `<stage>-XXXXXXXX.log`와 그 `.manifest.json` 쌍뿐이다. 모두 새 파일이어야 하고, 변경 목록을 읽지 못하면 멈춘다. 끝으로 그 단계의 `verify`(실험 SHA, 그 커밋의 계약 파일과 승인)가 통과해야 push한다 |

- 회귀 테스트 `RunnerRetryTest`를 정상 2건(prepare, suites와 READY e1-build), verify 실패 1건, 거부 10건으로 넓혔다. 거부 10건 중 8건이 `9848347`의 러너에서 실패한다. Codex의 재현 4건도 고친 러너에서 통과한다.
- 동작 변경: 재시도 push는 이제 각 기록을 `verify`한다. Codex의 이전 테스트 `test_runner_retries_publication_of_a_stage_that_was_committed_locally`(Codex 브랜치)는 도구 호출을 모두 실패시키는 대역을 써서 이 verify에서 멈춘다. 대역에서 `scripts/v9_d_confirm.py`를 허용하면 통과한다(이 브랜치의 `test_local_record_commits_are_pushed`가 같은 경우).
- 계약은 다시 만들었고 실험 SHA가 바뀌었다(T-004 Log). 승인 표시는 계속 `false`다.

### 13.7 5차 리뷰 반영 (Codex `BLOCK`, `4115a3c`, 검토 대상 `64964a9`)

4차 재현 4건과 정상 9단계 커밋 형식은 통과로 확인됐다. 새 major 2건을 받아들여 고쳤다.

| 지적 | 고친 내용 |
|---|---|
| R4 검사 뒤 브랜치에 생긴 커밋까지 push | 검사 전에 로컬 tip SHA를 고정하고, 그 SHA까지의 커밋만 검사하고, 그 SHA만 `origin`의 `feat/v9`로 push한다. 그 사이 브랜치가 움직였으면 멈춘다. 정상 단계 흐름의 push도 방금 만든 기록 커밋의 SHA를 밝혀 push한다 |
| R5 READY e1-build가 미추적 manifest로 검증·push를 통과 | 재시도 검사에서 그 단계의 출력(suites의 suite 두 개, READY인 e1-build의 E1 manifest)이 같은 커밋에 새 파일로 들어 있어야 한다. `verify --stage e1-build`는 기록의 `manifest_path`가 계약 경로와 같아야 통과한다 |

- `RunnerRetryTest`에 tip 고정과 필수 출력 테스트 2개를 더했다. 둘 다 `64964a9`에서 실패한다. Codex의 5차 재현 3건과 기존 테스트도 고친 코드에서 통과한다(torch가 필요한 1건은 데스크톱에서).
- 계약은 다시 만들었고 실험 SHA가 바뀌었다(T-004 Log). 승인 표시는 계속 `false`다.

### 13.8 6차 리뷰 반영 (Codex `BLOCK`, `3a66314`, 검토 대상 `33a8f7e`): 기록 게시 경로 재설계

3–6차 리뷰가 모두 같은 영역(러너가 기록 커밋을 게시하는 경로와 e1-build·suites 검증)에서 나왔으므로, 지적 3건만 막지 않고 그 경로를 다음 원칙으로 다시 짰다.

1. **커밋 검사는 하나, 커밋 자체에서 읽는다.** `check_record_commit`이 정상 경로와 재시도 경로 모두에서 쓰인다. merge가 아니고, 새 일반 파일(mode `100644`, 링크 불가)만 추가하고, 단계 기록 하나와 그 단계의 필수 출력(suites의 suite 두 개, READY e1-build의 manifest)과 `stage-logs/` 바로 아래 그 단계의 로그 쌍만 담아야 한다.
2. **검증한 것만 게시한다.**
   - 재시도: tip을 고정하고, 모든 커밋을 검사하고, HEAD와 작업 트리가 정확히 그 tip일 때 verify하고, verify 뒤에도 그대로인지 다시 확인한 다음 그 SHA만 push한다. 도중에 amend나 새 커밋이 생기면 아무것도 push하지 않고 멈춘다.
   - 정상 경로: 커밋 전 부모 SHA와 검증된 인덱스 트리를 잡고, 만든 커밋의 부모·트리가 그대로인지 확인한 뒤 그 SHA만 push한다. hook이나 다른 프로세스가 커밋하면 push 전에 멈춘다.
3. **verify는 도구가 쓰는 결과만 받는다.**
   - e1-build: 상태는 `READY`와 `INVALID_INSUFFICIENT_E1P` 둘뿐이다. READY는 계약 경로의 일반 파일 manifest, SHA, manifest의 묶음 수·E1-P/E1-C 수·요약이 기록과 같아야 한다. INVALID는 verdict 일치, 10개 묶음 전부, E1-P 5 미만, manifest 필드가 비어 있고 출력 경로에 파일이 없어야 한다. 두 경우 모두 prepare의 worker 수·환경과 같아야 한다.
   - suites: 기록의 각 suite 경로가 그 suite의 정규 출력 경로여야 한다.
   - prepare: verdict는 없음 또는 `IDENTITY_FAIL`만 허용한다. unit: 통과한 실행(실행 수 > 0, 실패·오류 0)이어야 한다.

- 테스트: `E1BuildRecordTest`(두 정상 끝과 거부 13건), `RunnerRetryTest`(링크 manifest, 검증 중 커밋)를 더했다. Codex의 6차 재현 6건과 이전 리뷰 테스트도 모두 통과한다(torch가 필요한 2건은 데스크톱에서).
- 계약은 다시 만들었고 실험 SHA가 바뀌었다(T-004 Log). 승인 표시는 계속 `false`다.

### 13.9 7차 리뷰 반영 (Codex `BLOCK`, `e5bfe37`, 검토 대상 `5d15cb2`)

major 2건은 같은 체크아웃에서 실행 중에 다른 git 커밋이 생길 때의 문제다. 사용자 결정(2026-12-07)에 따라 이 2건과 한 줄짜리 minor 1건만 고쳤다.

| 지적 | 고친 내용 |
|---|---|
| R6 정상 경로가 검증 뒤 생긴 커밋을 부모로 삼아 함께 게시 | 러너가 마지막으로 확인한 SHA(`EXPECTED_HEAD`: 시작 때의 tip, 이후 각 단계의 기록 커밋)를 기억한다. 단계는 HEAD가 그 SHA일 때만 시작하고, 기록 커밋의 부모도 그 SHA여야 push한다 |
| R7 재시도 push 도중 생긴 커밋 위에 다음 단계가 쌓임 | 재시도 push 직후 HEAD와 체크아웃이 고정한 tip 그대로인지 확인하고, 아니면 다음 단계를 돌리지 않고 멈춘다 |
| minor `e1_p_found=-1` | `batches_used`·`e1_p_found`는 음이 아닌 정수(bool 제외)여야 한다 |

- 고치지 않은 minor: 검증 직후 몇 초 사이에 prepare JSON을 손으로 바꾸면 그 내용이 게시될 수 있다. 실행 중에 메인 체크아웃의 파일을 손으로 바꿔야만 생기는 경우라 받아들인다(사용자 결정). 실행 중에는 메인 체크아웃에서 파일 편집과 git 작업을 하지 않는다(AGENTS.md 2.1, 2.2).
- Codex의 7차 재현 2건과 새 `RunnerRetryTest` 1건은 `5d15cb2`의 러너에서 실패하고 지금 통과한다. 이전 리뷰 테스트도 모두 통과한다(torch가 필요한 2건은 데스크톱에서).
- 계약은 다시 만들었고 실험 SHA가 바뀌었다(T-004 Log). 승인 표시는 계속 `false`다.
