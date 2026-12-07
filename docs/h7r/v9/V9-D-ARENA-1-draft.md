# V9-D-ARENA-1: 후보 D 꾸러미의 단계 2 S400 아레나 계약 (승인, 구현 완료)

- 작성일: 2026-12-06. 상태: **승인 (2026-12-06, 사용자), 구현 완료.** §12의 여섯 항목을 모두 권장안대로 승인했다. 구현과 계약 JSON은 §13에 적는다.
- 승인 기록(2026-12-06): 사용자가 §12 항목 1–6을 승인했다("승인할게 구현해줘"). 외부 검토(G0-a 필드 한정, 양쪽 S400 시간 집계, diag 범위, canonical 모델 강제)를 반영한 개정본(`720ecf9`)이 승인 대상이다.
- **재승인 (2026-12-06, `feat/v9`)**: 구현 커밋 `69abd8b`의 실험 SHA는 `c92888671382…`였다. 구현 검토에서 러너(`v9_d_arena_run.sh`)가 기록을 커밋하기 **전에** `verify --stage arena-a / arena-b`를 부르는데, 그 검사가 커밋된 아레나 기록만 읽어서 600쌍 대국이 끝난 직후 반드시 멈추는 버그가 나왔다(테스트는 suites까지만, 늘 커밋 뒤에 verify를 불러 놓쳤다). `load_arena_games`에 `require_committed`를 두어 아레나 단계 자신의 `verify`는 디스크의 기록을 읽고(실험 SHA는 그대로 확인), judge는 계속 커밋된 기록만 읽게 고쳤다. 단계 테스트는 러너 순서(단계 → verify → 커밋 → verify)로 바꾸고 arena-a까지 늘렸다. `scripts/v9_d_arena.py`와 `tests/test_v9_d_arena.py`가 바뀌어 실험 SHA가 **`0cf01c8621453497cc686a194cc47d6e09ab4ed6aca5aa51c178f6be22269288`**로 바뀌었다. V9-D1 engine hash, 판정 규칙, seed, 예산은 바뀌지 않는다. 사용자 지시("피드백은 반영해서 수정해줘")로 아홉 단계 승인을 **이 실험 SHA에 대해 다시 확인**한다. 이전 SHA로 만든 단계 기록은 없다.
- 개정(2026-12-06, 외부 검토 반영): G0-a 비교 필드를 replay에 실제로 기록된 것으로 한정(`v8_v7_move` 제외), 시간 집계를 양쪽 S400 전용으로 구현(`h7r_budget.times_of`·`check_game`은 상대 S50 고정), `diag.v8_vct2_*`는 tree veto만 채우고 stage 처리는 `d1_info`에만 기록, 아레나·E1에서 canonical 모델 강제.
- 근거: `V9-D0-1` §10 (`D0_PASS`, 실험 SHA `10a5cf835558…`, 기록 커밋 `cddf2e6`–`ea0ebca`). 단계 2 규칙은 `V9-ENTRY-2` §2.3(평가 원칙)·§2.4(동결 제약)를 따른다.
- 범위: 새 엔진 버전 **V9-D1**(TB-V3 + D 꾸러미)을 새 파일과 versioned factory로만 만든다. TB-V3, fast5, `analysis.canonical`, 웹은 바꾸지 않는다. 이 계약의 결과는 승격이 아니다. `STRONGER`도 독립 확인 계약으로 넘길 뿐이다.

---

## 0. 질문

같은 모델(canonical H3 + H6 v3)과 같은 S400 예산에서, **V9-D1이 TB-V3보다 강한가.** 아울러 전술 비퇴보(E1)와 수당 시간(평균·p95 ≤ 1.5)을 지키는가.

## 1. 근거 (`V9-D0-1` §10, 요약)

- V9-OBSERVE-1의 결정적 실수 179국면에서 같은 50k 예산으로 비교했다. 일반 검사(B0 꾸러미)는 53국면을 살렸고 D 꾸러미는 95국면을 살렸다(+42, S400-A +19). 2M 일반 검사의 97에 거의 닿는다.
- 건전성 위반 0, 탐지 누락 0, 퇴보 0이었다. tree 4,676행 모두 기록된 TB-V3 veto를 재현했다.
- m 이전 수에서 D가 처음 검사한 수를 veto한 90건은 모두 truth로 확인했다. NOT_FOUND 0, 즉 오경보가 없었다.
- 오프라인 시간비는 S400 평균 1.098, p95 1.139였다. 다만 t_base는 GPU replay 기록이고 추가 시간은 CPU 측정이라, 같은 실행에서 잰 값이 아니다.
- 남는 몫: D가 못 잡은 59국면 가운데 50국면은 조용한 수 반박이다. 이 계약의 범위 밖이다.

## 2. 후보 엔진 V9-D1 (사전 고정)

### 2.1 정의

| 자리 | TB-V3 S400 | **V9-D1 S400** |
|---|---|---|
| 트리·모델·기존 솔버 한도 | `h7c_budget.make_budget_agent(factor=8)`: `TB_V2_VALUE` + S400(400 / 800), H3 `efee483284df` + H6 v3 `a0fcccc401a8` | 같음 |
| stage4/5 경로 최종 수 | V8-A(깊이 1)의 수 | V8-A의 수에 **깊이 2 검사 + E3-S 교체 규칙** (`V9-D0-1` §2.4, §4) |
| tree 경로 root VCT2 veto | `mcts_v8._vct2_veto` (`SelectiveSolver`) | 같은 규칙, 솔버만 `RelevanceSelectiveSolver` |
| 검사 솔버·예산 | — | `analysis.v9_relevance.RelevanceSelectiveSolver`, K = 4, 검사마다 새 솔버, node_limit 20k / call_limit 20k / node_budget 50k |
| E4-v2 공격 | base 수 뒤에 `decide` | 같음(D 처리 뒤에 `decide`) |

- 교체 규칙, K, 예산, 방어 순서(`e3_arms.stage_defense_order`, `TB_V2_VALUE`의 candidate_limit 20 / radius 2)는 `V9-D0-1`이 측정한 그대로다. 결과를 본 뒤 바꾸지 않는다.
- **새 솔버 계산의 상한 (`V9-ENTRY-2` §2.3 ③):**
  - 한 수의 stage 검사는 (1 + 방어 순서 길이)회를 넘지 않는다. 방어 순서는 강제 방어 + 넓힌 루트 후보 20개다.
  - 검사 한 번은 50k 노드를 넘지 않는다.
  - tree veto는 TB-V3와 같이 최대 4회 × 50k다.
  - 재생으로 증명한 수는 VCF 노드 0으로 센다. 노드 하나의 의미가 바뀌므로, 비용 판정은 시간비로만 하고 노드·호출 수는 서술한다(§2.3 ④).

### 2.2 구현 (새 파일만, 동결 파일 무수정)

- `src/analysis/v9_d1.py` (신규):
  - `V9D1Agent(base)`: `MCTSV8Agent`와 `E4v2AttackAgent` 사이에 끼우는 래퍼다. 조립 순서는 `E4v2AttackAgent(V9D1Agent(MCTSV8Agent(...)))`.
  - **tree:** base를 `root_vct2_check=False`로 만들고, 래퍼가 base의 최종 수(V8-C 뒤)에 `_vct2_veto`와 같은 규칙으로 D veto를 한다.
    - 자식 순서는 `diag.v8_root_visits`로 만든 `_root_order`다(`V9-D0-1`에서 동일성 검증).
    - V8-C UNSAFE는 `diag.v8_root_checked`에서 읽는다.
    - 결과는 `diag.v8_vct2_checked`, `v8_vct2_check_nodes`, `v8_vct2_switched`, `v8_vct2_nodes`, `v8_vct2_seconds`, `v8_changed`에 `_vct2_veto`와 같은 형식으로 쓴다. 그래서 E1 평가(`h7r_budget2.evaluate_position_b2`)와 기록 도구가 그대로 읽는다.
    - `_vct2_veto`는 난수를 쓰지 않으므로, 트리 탐색과 난수 흐름은 TB-V3와 같다.
  - **stage4/5:** base 수 뒤에 E3-S 규칙으로 D 검사와 교체를 한다. `e3_arms.StageVCT2Agent`와 같은 자리이고, 솔버와 예산만 다르다. 방어 순서의 `ValueError`는 교체 없이 기록한다(`V9-D0-1`과 같음).
  - 수마다 `d1_info`를 기록한다: 경로, base 직후 스냅샷(아래), 검사 목록(수·상태·노드·호출·초), 재생 시도·성공, 교체 여부와 tier.
  - **진단 필드의 범위:**
    - `diag.v8_vct2_*`(checked, check_nodes, switched, nodes, seconds)는 **tree veto만** 채운다. TB-V3에서도 이 필드는 tree veto의 기록이고 stage 수에서는 비어 있다. 그래서 E1 평가(`evaluate_position_b2`의 `pre`·`checked`·`switched`)와 기록 도구의 의미가 TB-V3와 같다.
    - stage4/5의 D 검사·교체는 `d1_info`에만 기록한다. 교체했으면 `diag.v8_changed = True`로 둔다(`e3_arms.StageVCT2Agent`와 같음).
    - 래퍼는 D 처리 전에 base 직후의 진단(경로, `v8_root_visits`, `v8_vct_checked`, `v8_root_checked`, 최종 수)을 `d1_info['base']`로 복사해 둔다. G0-a는 이 스냅샷과 비교하므로 래퍼가 쓴 필드와 섞이지 않는다.
  - `make_v9_d1_agent(factor, policy_path, value_path, seed, device, *, require_canonical_models)`: `make_budget_agent`와 같은 검사(`tb_v3.check_identity`, `tb_v3_net.check_models`, runtime sources, fast5 bound)를 거친 뒤 위 조립을 한다. versioned factory이므로 의미가 바뀌지 않는다.
    - **모델:** G0는 기록된 대국의 모델로 다시 둔다. S400-A는 H3 + c5 / V1–V3, S400-B는 canonical이다. 그래서 `tb_v3_net.check_models`를 통과한 호환 모델을 받고, 각 대국 기록의 모델 SHA와 대조한다.
    - 아레나와 E1 평가는 `require_canonical_models=True`로 부른다. 이때 네 파일 SHA가 `tb_v3.MODELS`(H3 `efee483284df` / meta `5648b7fb…`, H6 v3 `a0fcccc401a8` / meta `51fd3fa4…`)와 같지 않으면 거부한다. 상대 TB-V3 S400도 같은 검사를 거친다.
- **엔진 식별:**
  - `ENGINE_ID = 'V9-D1'`, `CANONICAL = False`.
  - `ENGINE_HASH`는 SHA-256(TB-V3 engine hash, `v9_relevance.py`·`v9_d1.py`의 SHA-256, D 설정 {K, 예산, 교체 규칙 이름})다.
  - 아레나와 E1 기록이 이 값을 싣는다. runtime은 fast5 그대로다(runtime hash 변화 없음).
- 도구:
  - `scripts/v9_d_arena.py` (신규): 계약, 단계, 기록. 대국 루프, 기록 검사, pair table은 `hybrid.h7r_eval`을 쓰고, 통계는 `h7r_p1.stratified_bounds`를 쓴다. `h7r_budget`에서는 `percentile`(nearest-rank)만 쓴다. `check_game`은 상대 `factor == 1`(S50)을 강제하고 `times_of`는 출력 키가 `opponent_s50`으로 고정돼 있어 양쪽 S400에 맞지 않는다. 그래서 수당 시간 기록 검사(양쪽 `factor == 8`, 쪽마다 엔진 ID)와 시간 집계(`tested_v9_d1`, `opponent_tb_v3_s400`)는 `v9_d_arena.py`에 따로 둔다.
  - `scripts/v9_d_arena_run.sh` (신규): `v9_d0_run.sh`와 같은 방식이다.
  - 테스트: `tests/test_v9_d1.py`, `tests/test_v9_d_arena.py`.
- 고정: 계약 JSON의 sources에 위 파일과 동결 의존 파일을 SHA-256으로 고정하고 `h7r_p1.Guard`로 실행 중 변경을 막는다. 승인 뒤 바뀌면 재승인이다.

## 3. 단계 0: 등가 검사 (G0, 아레나 전)

래퍼가 TB-V3 탐색을 건드리지 않는지, 그리고 `V9-D0-1`이 잰 D와 같은 수를 두는지를 대국 전에 확인한다.

- **표본:** V9-OBSERVE-1의 S400-A 300판과 S400-B 218판(518판)이다. OBSERVE replay와 같은 방식으로 기록된 수를 강제로 두며 진 쪽의 모든 차례를 다시 계산한다(`v9_observe.replay_game_record`의 루프, 같은 seed 유도). D가 다른 수를 골라도 판은 기록대로 진행한다. D 처리는 난수를 쓰지 않으므로 base의 난수 흐름은 TB-V3와 같다.
- **검사 (차례마다):**
  - **G0-a base 불변:** base 직후 스냅샷(`d1_info['base']`)의 `v8_route`, `v8_root_visits`, `v8_vct_checked`, `v8_root_checked`가 replay 기록(`v9_observe._extract_diag`가 남긴 필드)과 같아야 한다. tree 차례에서는 D veto 전의 수가 기록된 `v8_vct2_checked[0][0]`과 같아야 한다. `v8_v7_move`는 replay에 기록되지 않았으므로 비교하지 않는다. stage의 v7 수는 `v8_vct_checked[0][0]`의 일치로 함께 확인된다.
  - 모델: 대국마다 OBSERVE `samples.json`의 모델 경로로 만들고, 그 네 파일 SHA를 기록한다.
  - **G0-b D 결정:** stage4/5·tree 차례의 최종 수와 검사 목록(수·상태, 순서대로)이 `V9-D0-1` normal 행(`runs/h7r/V9-D0-1/normal.jsonl`, SHA는 `normal.json`이 고정)의 D 꾸러미와 같아야 한다.
  - **G0-c 나머지 경로:** own_vcf, own_vct, stage1–3과 E4 공격 차례의 최종 수가 기록된 수와 같아야 한다.
- 하나라도 어긋나면 `G0_FAIL`로 멈춘다. 고치려면 새 실험 SHA와 재승인이 필요하다.
- 같은 실행에서 차례마다 시간(GPU)도 기록한다. 기록된 TB-V3 시간과의 비는 서술용이다. 시간 판정은 아레나에서 한다.

## 4. 아레나

| 항목 | 고정 값 |
|---|---|
| 대국 | V9-D1 S400 대 TB-V3 S400, 같은 모델 쌍(H3 `efee483284df` / meta `5648b7fb…`, H6 v3 `a0fcccc401a8` / meta `51fd3fa4…`) |
| suite | 새 suite 2개 × 600 opening: `O1-v9-a`(seed `202612061`), `O1-v9-b`(seed `202612062`). O1 규칙, 생성 순서 a → b 고정. 기존 모든 suite와 커밋된 계약의 opening 동치류, 그리고 두 suite 상호 간 `class_id` 겹침 0 |
| 쌍 | opening마다 색을 바꿔 2판, 총 1,200쌍(2,400판) |
| 대국 seed | `O1-v9-a` 9130, `O1-v9-b` 9131 (`hybrid.h7r_seeds.ARENA_SEEDS`, 미사용을 prepare에서 다시 확인) |
| 장치 | 데스크톱 GPU(`cuda`), 6 worker. 두 엔진이 같은 판에서 번갈아 두므로 같은 부하를 받는다 |
| 통계 | P = score − 0.5, opening 쌍 단위, suite 50:50 층화 percentile bootstrap 20,000회(seed `20261271`), 단측 α 0.025. class 단위 민감도를 함께 보고 |
| 재개 | suite마다 JSONL journal에 이어서 기록한다. 같은 설정의 행만 받는다(실험 SHA·suite SHA·seed를 행에 적는다) |

- seed 등록: 새 registry `src/hybrid/h7r_suite_seeds_v9.py`에 suite seed `202612061`·`202612062`, E1 원천 seed `202612071`–`202612080`, control seed `20261272`, bootstrap seed `20261271`을 등록한다. `conflicts()`로 v1/v2/dev2/s400/학습 seed와 겹침 0을 확인한다.
- suite 생성: `scripts/h7r_s400_suites.py`와 같은 O1 생성·검증 규칙을 쓴다. 고정 registry를 바꾸지 않도록 새 도구에서 부른다.

## 5. E1 전술 비퇴보 (`V9-ENTRY-2` §2.3, `TB-V3-BUDGET-2` §3.2·§5 4항 구조)

- **새 표본** `docs/h7r/v9/V9-D-ARENA-1/e1_v9d1_manifest.json`:
  - BUDGET-2 §3.2와 같은 방법이다. canonical S50 + `root_vct2_check=False`, 묶음당 100판, 최대 10묶음, seed `202612071`–`202612080`.
  - screen, 선택 규칙, D4 중복 제외 대상은 `e1`·`e1s`·`e1h`·`e1_budget2`이다. control seed는 `20261272`이고, fast5 B2 truth로 병렬 pool을 돌린다.
  - `E1-P ≥ 5`가 처음 되는 묶음에서 멈춘다. 10묶음에서도 `E1-P < 5`면 `INVALID_INSUFFICIENT_E1P`이고, 판정 없이 `END`다.
  - 표본은 아레나 결과를 보기 전에 동결한다. 원천 대국은 V9-D1을 쓰지 않으므로 엿보기가 없다.
- **평가:** 국면마다 3 seed다. V9-D1 S400과 TB-V3 S400을 `h7r_budget2.evaluate_position_b2`로 평가한다(같은 truth 함수와 예산, 양쪽 UNKNOWN·TIMEOUT은 실패).
- **기준 (모두 만족):**
  - `unsound_witness == 0`
  - `rescue_rate`(V9-D1) ≥ `rescue_rate`(TB-V3)
  - `veto_recall`(V9-D1) ≥ `veto_recall`(TB-V3)
  - `false_veto`(V9-D1) ≤ `false_veto`(TB-V3)
  - 비교는 정확한 분수로 한다. 양쪽 분모가 모두 0이면 퇴보 없음이고, 한쪽만 0이면 비교 불가로 실패다.

## 6. 수당 시간

- 아레나 1,200쌍에서 V9-D1의 수당 시간 / TB-V3 S400의 수당 시간을 `v9_d_arena.py`의 시간 집계로 구한다. 식은 `h7r_budget.times_of`와 같다: 평균끼리, p95끼리(`h7r_budget.percentile`, nearest-rank), 반올림 전 값(`ratio_exact`)에 기준을 적용한다. 출력 키는 `tested_v9_d1` / `opponent_tb_v3_s400`이다.
- **기준: 평균 ≤ 1.5, p95 ≤ 1.5.**
- 전체 수와 함께 경로별(tree, stage4, stage5, 그 밖) 평균·p95를 기록한다.
- 넘으면 기력 판정과 별도로 `COST_EXCEEDED`로 기록한다. 채택은 사용자가 정한다(`V9-ENTRY-2` §2.3).

## 7. 판정 (사전 고정, 위에서부터)

1. **`G0_FAIL`:** 등가 검사 실패. 아레나를 열지 않는다.
2. **`INVALID_INSUFFICIENT_E1P`:** E1 표본 부족. 판정 없음, `END`.
3. 아레나와 E1을 마친 뒤 네 항목을 본다.
   - **강도:** P의 단측 하한 > 0.
   - **반칙:** V9-D1 반칙 0, 상대 반칙 쌍 0.
   - **E1:** §5 기준 모두 통과.
   - **시간:** §6 (통과 여부를 따로 기록).
4. 결과:
   - 강도·반칙·E1 통과 → **`STRONGER`.** 새 표본의 독립 확인 계약으로 간다. 통과하면 V9-D1을 새 엔진 버전으로 동결한다(승격은 별도 단계). 시간을 넘었다면 `STRONGER (COST_EXCEEDED)`로 적고, 독립 확인으로 갈지 사용자가 정한다.
   - 강도는 통과했지만 E1이나 반칙이 실패 → **`END_TACTICAL`.** 실패 항목을 기록하고 끝낸다.
   - P 상한 < 0 → **`WEAKER`**, 그 밖 → **`NOT_ESTABLISHED`.** 둘 다 `END`다.

## 8. 서술 (판정과 무관)

- 경로별 착수 수와 D 처리:
  - stage 검사 수, veto 수, 교체 tier(forced / widened), 교체 수의 상태(SAFE / UNKNOWN)
  - tree veto 수와 교체 순위
  - E4 공격에 덮인 D 처리 수
- 재생 시도·성공, 검사당 노드·호출·초(V9-D1과 TB-V3의 tree veto 비교).
- 승·무·패와 반칙, 판 길이, suite별 P. class 단위 민감도.
- 경로별 수당 시간 분포. G0에서 잰 GPU 시간과 `V9-D0-1` 오프라인 추정의 비교.

## 9. 단계와 산출물 (`docs/h7r/v9/V9-D-ARENA-1/`)

| 단계 | 내용 | 기록 |
|---|---|---|
| prepare | frozen 검사, fast5 결속, 모델 SHA, seed 충돌 0, `V9-D0-1` 기록·`normal.jsonl` SHA 대조, V9-OBSERVE-1 원본 SHA 대조 | `prepare.json` |
| unit | `tests/test_v9_d1.py`. (1) 래퍼의 tree veto가 같은 입력에서 `_vct2_veto`와 같은 결과(솔버를 `SelectiveSolver`로 둔 경우), (2) `root_vct2_check=False` + 래퍼의 diag 형식이 `_vct2_veto`와 같음, (3) stage 처리가 `V9-D0-1`의 `evaluate_stage_package`와 같은 결과, (4) E4 조립 순서, (5) 엔진 식별값, (6) stage 처리가 `diag.v8_vct2_*`를 건드리지 않음, (7) `require_canonical_models=True`가 다른 모델을 거부함, (8) 양쪽 S400 시간 기록 검사와 집계 | `unit.json` |
| equiv | §3 G0 (GPU, 518판 강제 replay) | `equiv.json` |
| suites | `O1-v9-a`, `O1-v9-b` 생성·검증·커밋 | `suites.json` |
| e1-build | §5 표본 구축·동결 | `e1-build.json` |
| arena-a / arena-b | suite마다 600쌍 | `arena-a.json`, `arena-b.json` |
| e1-eval | §5 평가 (V9-D1, TB-V3) | `e1-eval.json` |
| judge | §7 판정, §6 시간, §8 서술 | `judge.json` |

- 각 단계는 앞 단계 기록(커밋된 것)을 확인한 뒤에만 돈다. `G0_FAIL`이나 `INVALID_INSUFFICIENT_E1P`이면 실행 스크립트가 그 자리에서 멈춘다.
- 진행 출력은 `hybrid.progress`로 약 1분마다 done / total, 퍼센트, 경과, ETA를 낸다. process pool은 `run_chunks`로 완료 순서대로 받는다. 원본(JSONL, 대국 기록)은 `runs/h7r/V9-D-ARENA-1/`에 두고, 커밋하는 것은 집계와 로그뿐이다.

## 10. 비용 추정

| 단계 | 예상 | 근거 |
|---|---|---|
| equiv | 약 1–2시간 (GPU, 6 worker) | 518판 × 진 쪽 약 17수, S400 수당 약 1.5–2.3초 + D 처리 |
| e1-build | 약 1–2시간 | `TB-V3-BUDGET-2` e1-build 실측 범위 |
| arena 1,200쌍 | 약 9.5–11.5시간 | `R3-S400-ACTOR-1` S400 대 S400 실측 300쌍당 127–158분 → 8.5–10.5시간, D 처리로 약 10% 추가(`V9-D0-1` S400 시간비 1.098) |
| e1-eval | 약 0.5시간 | 표본 국면 × 3 seed × 2 엔진(`TB-V3-BUDGET-2`는 45국면, B0 실측 3.8분 + B2 추가 탐색) |
| 합계 | 약 12–16시간 | arena는 suite 단위로 나눠 돌릴 수 있다 |

## 11. 해석 규칙 (사전 고정)

- 이 계약은 D 꾸러미 전체(stage 깊이 2 검사 신설 + relevance zone)를 TB-V3와 비교한다. 두 몫을 가르지 않는다. 분해는 `V9-D0-1` §10.4의 오프라인 기록으로 남긴다.
- `STRONGER`는 승격이 아니다. 독립 확인 계약 전에는 V9-D1을 동결하지 않고, canonical·웹·self-play도 바꾸지 않는다.
- 결과를 본 suite로 표본을 늘리거나 규칙을 다시 해석하지 않는다(`V9-ENTRY-2` §2.3).
- `WEAKER` / `NOT_ESTABLISHED`이면 D 꾸러미를 닫는다. 이때 다음 후보를 무엇으로 할지는 사용자가 정한다.
  - `V9-ENTRY-2` §2.2의 다음 순위는 T-route:stage4다.
  - 다만 D 꾸러미는 같은 국면에서 B0 꾸러미(stage4 검사 포함)가 살린 수를 모두 살렸다(퇴보 0). 그래서 D가 실패하면 T-route:stage4의 사전 기대도 낮다. 이 점을 함께 기록한다.
- S50은 이 계약에서 재지 않는다. `V9-D0-1`의 S50 오프라인 시간비(평균 1.341)는 서술로만 남긴다.

## 12. 승인 때 정할 것

1. **비교 구성:** V9-D1 대 TB-V3 두 쪽만 둘지. B0 꾸러미를 세 번째로 넣지 않는다(권장). 대국 비용이 두 배가 되고, 분해는 오프라인 기록이 있다.
2. **구현 방식:** `root_vct2_check=False` base + 래퍼 veto(§2.2)로 갈지. 동결 `_vct2_veto`는 솔버를 바꿀 수 없어서, 바꾸지 않고 D를 넣는 방법은 이것뿐이다. G0가 TB-V3 탐색 불변과 D0 동일성을 확인한다.
3. **G0 범위:** S400-A·S400-B 518판 강제 replay(기록된 대국의 모델), 그리고 세 검사(base 불변, D0 결정 동일, 나머지 경로 동일). base 불변은 replay에 기록된 필드만 비교한다(`v8_v7_move` 제외).
4. **S50 서술 아레나 생략:** 약 2.3시간이 더 든다. 생략을 권장한다.
5. **seed:** suite `202612061`·`202612062`, 대국 9130·9131, E1 원천 `202612071`–`202612080`, control `20261272`, bootstrap `20261271`.
6. **실패 시 처리:** §11에 따라 사용자가 다음 후보를 정한다(자동으로 T-route:stage4 계약을 열지 않는다).

## 13. 구현 기록 (승인 뒤, 2026-12-06)

### 13.1 파일

| 파일 | 내용 |
|---|---|
| `src/analysis/v9_d1.py` | `V9D1Agent`, `tree_d_veto`, `stage_d_check`, `make_v9_d1_agent`, `assemble`, `engine_hash()` / `identity()`, `compact_info` |
| `src/hybrid/h7r_suite_seeds_v9.py` | §4·§12-5의 seed 등록. `conflicts(root)`는 기존 registry 전부(v1, v2 arena·suite·학습, dev2, s400, v9 stage 1)와 커밋된 기록의 seed를 함께 본다. 대국 seed 9130·9131은 v2 arena 블록 안에 있어야 한다 |
| `scripts/v9_d_arena.py` | 계약 작성(`write-contract`), 9단계, `verify` |
| `scripts/v9_d_arena_run.sh` | 데스크톱 실행. `bash scripts/v9_d_arena_run.sh [마지막 단계]`로 중간에 멈출 수 있다(예: `equiv`까지 먼저) |
| `tests/test_v9_d1.py` | §9 unit 1–8 (unit 단계가 이 모듈을 fast5로 돌린다) |
| `tests/test_v9_d_arena.py` | 계약 형식, G0 비교, 대국 기록·시간 검사, 판정 순서, E1 기준, 임시 git 저장소에서 prepare → unit → equiv → suites → verify |
| `docs/h7r/v9/V9-D-ARENA-1/arena-contract.json` | 계약 (모든 단계 승인). 실험 SHA는 §13.3 |

### 13.2 구현에서 정한 세부 (초안의 뜻을 바꾸지 않는 범위)

- **tree veto:** 래퍼는 `diag.v8_root_visits`로 자식 목록을 다시 만들어 동결 `mcts_v8._root_order`를 그대로 부른다. 결과는 `_vct2_veto`와 같은 필드·형식으로 쓰고, `diag.v8_changed`는 최종 수 ≠ `v8_v7_move`로 다시 쓴다.
  - unit 1·2가 이를 확인한다. 솔버를 `SelectiveSolver`로 두면 래퍼가 동결 `_vct2_veto`와 같은 결과를 낸다. 전체 에이전트(`root_vct2_check=False` base + 래퍼)도 동결 엔진과 같은 수와 같은 진단(veto 기록, `v8_changed`, `v8_root_visits`, `v8_root_checked`)을 낸다.
  - `diag.v6_selected_reasons`는 base 수의 이유로 남는다. 이유 목록이 탐색 안의 지역 값이라 다시 계산할 수 없다. 진단 전용 값이고 수 선택에 쓰이지 않는다.
- **stage4/5:** 방어 순서의 머리는 V8-A가 기록한 `diag.v8_v7_move`다(`e3_arms.StageVCT2Agent`와 같음).
  - `V9-D0-1`은 replay에 이 값이 없어 `v8_vct_checked[0][0]`을 썼다. V8-A는 `_stage4_order`(V7 수가 맨 앞)를 순서대로 검사하므로 두 값은 같다.
  - 이 동일성은 G0-b가 실제 대국에서 확인한다.
- **상대 TB-V3 S400:** `v9_d_arena.make_opponent`가 네 모델 SHA를 `tb_v3.MODELS`와 대조한 뒤 `h7c_budget.make_budget_agent(8, …)`를 부른다. V9-D1은 `make_v9_d1_agent(…, require_canonical_models=True)`로 만든다.
- **G0 비교:**
  - 경로는 E4 처리 뒤의 값끼리 비교한다. replay 기록과 V9-D1 모두 E4가 공격하면 `own_vct2`다.
  - E4가 공격한 차례는 기록된 경로가 stage4/5·tree가 아니어서 D0 행이 없다. 그래서 G0-c(최종 수 = 기록된 수)로 본다.
  - base가 tree였다면 E4 차례에서도 veto 전 수를 `v8_vct2_checked[0][0]`과 비교한다.
  - 대국마다 V9-D1의 모델 SHA가 기록된 대국의 모델 SHA와 같은지도 본다(`models` 항목).
- **아레나 opening:** suite 600개 전체를 생성 순서대로 쓰고, opening마다 색을 바꾼 2판을 둔다. 대국 seed는 `h7r_eval.build_tasks`의 규칙이다.
- **판 기록:**
  - 수마다 쪽, factor(양쪽 8), 엔진 ID, 경로, 초를 남긴다.
  - V9-D1 수에는 D 기록(`d1`)을 붙인다: 종류, 검사 목록, 교체, tier, 재생 시도·성공, E4에 덮였는지.
  - TB-V3의 tree 수에는 veto 기록(`vct2`)을 붙인다.
  - §8 서술은 이 기록에서 계산한다.
- **E1:**
  - 표본 구축은 `h7r_budget2`의 원천 대국, screen, pool, 선택 함수를 그대로 쓴다. seed는 `202612071`–`202612080`, control seed는 `20261272`다. D4 제외 대상은 `e1`·`e1s`·`e1h`에 `e1_budget2_manifest.json`을 더한 네 개다. manifest의 `split`은 `v9-d-arena-fresh-e1`이다.
  - 평가는 `h7r_budget2.evaluate_position_b2`를 쓴다. 기준은 `v9_d_arena.e1_gate`(키 `v9_d1` / `tb_v3`)로 판정하며, 규칙은 `h7r_budget.tactical_gate`와 같다.
- **판정:** `judge`는 두 suite의 대국 JSONL을 다시 읽어 계산하고, `verify --stage judge`가 같은 값을 다시 만든다.
  - `G0_FAIL`은 `equiv.json`의 `verdict`에, `INVALID_INSUFFICIENT_E1P`는 `e1-build.json`의 `verdict`에 남는다. 실행 스크립트는 그 자리에서 멈춘다.

### 13.3 계약

- `docs/h7r/v9/V9-D-ARENA-1/arena-contract.json`. 실험 SHA는 `0cf01c8621453497cc686a194cc47d6e09ab4ed6aca5aa51c178f6be22269288`(재승인, 머리말; 처음 구현의 `c92888671382…`를 대체)이고, V9-D1 engine hash는 `e0d5cb2ce39f4192d244cd5dcafba3eccb851f9e4233e8dad0687b0a88559a68`다.
- sources에 31개 파일(위의 새 파일, 실행 스크립트·테스트, 동결 의존 파일)을 SHA-256으로 고정했다. 승인 뒤 하나라도 바뀌면 계약을 다시 만들고 재승인을 기록한다.
- 데스크톱 실행 순서:
  1. `git pull`
  2. `bash scripts/v9_d_arena_run.sh equiv`: prepare, unit, G0(약 1–2시간). 결과를 먼저 확인한다.
  3. `bash scripts/v9_d_arena_run.sh`: 나머지(약 11–14시간). suite 단위로 나누려면 `arena-a` 등 마지막 단계를 지정한다.

## 14. 실행 기록

### 14.1 prepare · unit · equiv (2026-12-06, 데스크톱, 실험 SHA `0cf01c86…`)

| 단계 | 기록 커밋 | 결과 |
|---|---|---|
| prepare | `c03d99e` | G0 manifest `bf6ee1f1bc34…`: 518판(S400-A 300, S400-B 218), 진 쪽 7,288수, 검사 대상 4,904수 |
| unit | `80143db` | exit 0 |
| equiv | `7106cc5` | **`G0_PASS`**: 518판 / 7,288수 모두 완료, G0-a·G0-b·G0-c·models 불일치 0. wall 3,116초(6 worker) |

- 경로: tree 2,287, stage4 2,383, stage5 234, stage2 2,384. 검사 대상(tree + stage4 + stage5) 4,904는 prepare의 수와 같다. 진 쪽 수라 자기 승리 경로와 E4 경로는 없다(`e4_over_d` 0).
- D가 수를 바꾼 곳: 209수(검사 대상의 4.3%). G0-b가 모든 검사 대상 수에서 `V9-D0-1` normal 행과 같음을 확인했으므로, 이 수는 D0가 잰 D 결정 그대로다.
- **시간 서술값(판정 아님) 해석:** `times_descriptive`의 평균 비 1.626은 아레나의 시간 게이트(`ratio_exact` ≤ 1.5)와 다른 값이다.
  - 분모는 V9-OBSERVE-1 replay의 기록 시간이다. 그 replay는 프로세스 하나로 차례로 두었고(`scripts/v9_observe.py` `replay`, pool 없음), equiv는 6 worker 병렬이라 CPU 경합으로 수당 시간이 늘어난다.
  - 그래서 이 비에는 D의 추가 계산(오프라인 추정 1.098)과 실행 부하 차이가 섞여 있다. D 비용만의 값이 아니다.
  - 판정에 쓰는 비는 아레나에서 두 엔진이 같은 판에서 번갈아 두어 같은 부하를 받는 `ratio_exact`다(§6).
- **운영 메모 (worker 수):** 계약 JSON은 `workers: 6`이다. 사용자 결정(2026-12-06)으로 suites 이후 단계는 `V9_D_ARENA_WORKERS=10`으로 실행한다. 실험 SHA와 판정 규칙은 그대로이고(worker 수는 실험 SHA·재개 키·대국 식별자에 들어가지 않는다), 각 단계 기록의 `workers` 필드에 실제 값이 남는다. worker 수가 대국 내용을 바꾸지 않음은 `docs/h7c/h7c1_repro.json`(`REPRO_PASS`)과 `h7c1_throughput.json`(6–14 `SWEEP_PASS`)이 보였다. 경합으로 수당 시간은 늘지만 `ratio_exact`는 같은 부하에서 잰다. E1 truth의 수당 timeout 360초는 B2 실측(54–66초)보다 충분히 크다.

### 14.2 판정: `STRONGER` (2026-12-07, judge 기록 `7812ffc`)

| 단계 | 기록 커밋 | worker | wall | 결과 |
|---|---|---:|---:|---|
| suites | `bcf63ac` | | | O1-v9-a / O1-v9-b 각 600 opening |
| e1-build | `33cd85d` | 10 | 약 3.6시간 | `READY`: 3묶음(E1-P 3 → 4 → 7), E1-P 7국면, E1-C 40국면, D4 중복 2 제외 |
| arena-a | `5031f04` | 10 | 17,218.9초 | 600쌍, 613승 54무 533패 |
| arena-b | `fa495a1` | 10 | 17,900.4초 | 600쌍, 616승 54무 530패 |
| e1-eval | `41e1a3f` | 10 | | 47국면 × 3 seed, gate `PASS` |
| judge | `7812ffc` | | | **`STRONGER`**, next step: 새 표본의 독립 확인 계약 |

**판정 네 항목 (§7)**

| 항목 | 값 | 통과 |
|---|---|---|
| 강도 | P = **+3.46%p**, 단측 하한 **+2.65%p**, 상한 +4.31%p (opening 단위, suite 50:50 층화 부트스트랩 20,000회). class 단위 민감도도 같은 값(모든 opening이 서로 다른 class) | 예 |
| 반칙 | V9-D1 0, 상대 반칙 쌍 0 | 예 |
| E1 | unsound witness 0; rescue rate V9-D1 12/21(0.571) ≥ TB-V3 6/21(0.286); veto recall 12/15(0.80) ≥ 9/15(0.60); false veto 0 ≤ 0 | 예 |
| 시간 | `ratio_exact` 평균 1.033, p95 1.018 (상한 1.5) | 예 |

- suite별: O1-v9-a +3.33%p(하한 +2.13%p), O1-v9-b +3.58%p(하한 +2.50%p). 두 묶음이 각자도 하한 > 0이다.
- 전체 2,400판: 1,229승 108무 1,063패. 판 길이 평균 44.6 / 45.1수.
- 색별 점수: a 흑 0.541 / 백 0.526, b 흑 0.523 / 백 0.549.

**서술 (§8, 판정과 무관)**

- 경로별 수당 시간(V9-D1 / TB-V3): tree 7.49 / 7.36초, stage4 0.74 / 0.38초, stage5 1.29 / 0.66초, 그 밖 0.32 / 0.26초. D의 추가 비용은 stage 경로에서 두 배쯤이지만 시간 대부분이 tree라 전체 비는 1.03이다.
- stage 경로 D 처리: 9,926수, 검사 12,196회, 교체 516수(forced 265, widened 251; 교체 수의 상태 SAFE 231, UNKNOWN 285), E4 공격에 덮인 처리 47, 방어 순서 오류 0. 검사당 노드 11,065, 0.30초.
- tree 경로 D veto: 22,406수, 교체 183수(2순위 129, 3순위 35, 4순위 19; SAFE 118, UNKNOWN 65), E4에 덮인 처리 600. 같은 대국에서 TB-V3의 tree veto 교체는 95수. 검사당 노드 8,708(TB-V3 veto 12,108).
- E1-P 결과(V9-D1): RESCUED 9, TREE_AVOIDED 3, K4_MISS 6, DETECT_MISS 3. E1-C 120회 모두 NO_VETO. `inconsistent_runs`(veto 전 착수가 E1 구축 때의 착수와 달랐던 실행 수)는 두 엔진 모두 141회 중 39회(13국면)로 같다. seed별 결과 분류가 엇갈린 국면은 0이다(서술; 정의는 `scripts/h7r_budget2.py`의 `consistent`, 수는 Codex 재계산, T-003 Review).
- G0에서 잰 시간 비 1.626은 실행 부하가 다른 replay 기록과의 비교였고(§14.1), 같은 부하에서 잰 아레나의 비는 1.033이다. `V9-D0-1`의 오프라인 추정(평균 1.098)보다 낮다.

**검증**

- 러너는 단계마다 `verify`를 통과해야 커밋한다. 아홉 기록이 모두 커밋됐으므로 데스크톱에서 모두 통과했다. `verify`가 확인하는 범위는 단계마다 다르다. prepare·unit은 기록의 SHA와 승인 정보, e1-build는 manifest SHA, e1-eval은 JSONL SHA와 기록의 arm 지표로 다시 계산한 gate를 확인한다(E1 원본 JSONL에서 지표를 다시 만들지는 않는다). E1 원본 집계는 아래 Codex 독립 재계산의 결과로 인용한다.
- 이 checkout에서 다시 확인한 것(2026-12-07): 아홉 기록의 실험 SHA `0cf01c86…`, clean commit, 그 커밋의 계약 파일 SHA와 단계 승인(`check_stamp`) 모두 통과. e1-eval의 gate를 `e1_gate`로 다시 계산해 `PASS`. P가 두 suite 개선치의 평균(0.03458)과 같음. `verdict_of(STRONGER, 반칙 통과, E1 통과, 시간 통과) = STRONGER`.
- Codex 독립 재계산(2026-12-07, T-003 Review, `PASS with minors`): 아홉 단계 `verify` 모두 종료 0, `check_track_b_frozen.py` PASS. 게임 JSONL에서 계약의 부트스트랩(seed 20261271, 20,000회, 단측 α 0.025, suite 50:50)으로 P +3.4583%p, 단측 하한 +2.646%p, a +3.333 / b +3.583%p, 1,229승 108무 1,063패, 반칙 0, E1 PASS(rescue 12/21 대 6/21, recall 12/15 대 9/15, 양쪽 false veto·unsound witness 0), `ratio_exact` 평균 1.0329 / p95 1.0175, 판정 `STRONGER`를 재현했다. 지적된 문구 두 건(`inconsistent_runs`의 단위, `verify`의 범위)은 위에서 고쳤다.

**운영 기록**

- worker: equiv 6, 이후 단계 10(§14.1 운영 메모). 10 worker는 거의 빨라지지 않았다. TB-V3 S400 tree 수당 시간이 6 worker 자가대국(`R3-S400-ACTOR-1` c1) 4.45초에서 7.36초로 1.65배 늘어 처리량은 약 1.0배였다(12600K의 P코어 6개를 넘는 worker는 경합만 늘린다). 이후 GPU 단계는 6–8 worker를 기본으로 하고, 정확한 값은 T-001의 처리량 스윕으로 정한다.

**다음 단계 (§7, §11)**

- `STRONGER`는 승격이 아니다. 독립 확인 계약 전에는 V9-D1을 동결하지 않고 canonical·웹·self-play를 바꾸지 않는다.
- 다음은 **새 표본의 독립 확인 계약**(가칭 `V9-D-CONFIRM-1`)이다. 같은 V9-D1(engine hash `e0d5cb2ce39f…`)과 같은 판정 규칙에, 새 suite 두 묶음(새 seed, 기존 모든 suite와 겹침 0)과 새 E1 표본을 쓴다. 초안 작성은 사용자 결정 뒤에 한다.
