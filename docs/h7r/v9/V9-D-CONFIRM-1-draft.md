# V9-D-CONFIRM-1: V9-D1의 새 표본 독립 확인 계약 (초안)

- 작성일: 2026-12-07. 상태: **초안, 승인 전.** 사용자가 초안 작성을 결정했다(2026-12-07, T-003). 승인 항목은 §12에 있다. 승인 전에는 도구, seed registry, 계약 JSON을 만들지 않는다.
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

## 1. 엔진 (바꾸지 않음)

| 항목 | 값 |
|---|---|
| 후보 | V9-D1, `analysis.v9_d1.make_v9_d1_agent(8, …, require_canonical_models=True)`, engine hash `e0d5cb2ce39f4192d244cd5dcafba3eccb851f9e4233e8dad0687b0a88559a68` |
| 상대 | TB-V3 S400, `v9_d_arena.make_opponent` → `h7c_budget.make_budget_agent(8, …)`, engine hash `d0ef0da6b8b9…` |
| 모델 | H3 `efee483284df` / meta `5648b7fb…`, H6 v3 `a0fcccc401a8` / meta `51fd3fa4…` (`tb_v3.MODELS`) |
| runtime | fast5 (canonical runtime, 바뀌지 않음) |

- prepare 단계에서 두 가지를 확인하고, 다르면 시작하지 않는다.
  - V9-D1의 `engine_hash()`가 위 값과 같다.
  - `V9-D-ARENA-1` 계약 JSON의 sources 31개 중 엔진 쪽 파일(`v9_d1.py`, `v9_relevance.py`와 동결 의존 파일)의 SHA-256이 그 계약에 고정된 값과 같다.
- **G0 등가 검사는 다시 하지 않는다**(권장, §12-1). 엔진 코드가 SHA-256 단위로 `V9-D-ARENA-1` 때와 같고, G0(`G0_PASS`, 518판 / 7,288수 불일치 0)는 그 코드에서 이미 통과했다.

## 2. 새 표본

| 항목 | 고정 값 |
|---|---|
| suite | `O1-v9c-a`(seed `202612091`), `O1-v9c-b`(seed `202612092`), 각 600 opening. O1 규칙, 생성 순서 a → b |
| 겹침 | 기존 모든 suite(**`O1-v9-a`, `O1-v9-b` 포함**)와 커밋된 계약의 opening 동치류, 그리고 두 suite 상호 간 `class_id` 겹침 0 |
| 쌍 | opening마다 색을 바꿔 2판, 총 1,200쌍(2,400판) |
| 대국 seed | `O1-v9c-a` 9132, `O1-v9c-b` 9133 (`hybrid.h7r_seeds.ARENA_SEEDS` 블록 안. 커밋된 기록의 seed 키에서 미사용 확인: 2026-12-07 현재 사용 중인 값은 9101–9111, 9115–9131) |
| E1 원천 seed | `202612101`–`202612110` (10묶음 × 100판, canonical S50 + `root_vct2_check=False`) |
| E1 control seed | `20261274` |
| bootstrap seed | `20261273` |

- seed는 새 registry `src/hybrid/h7r_suite_seeds_v9c.py`에 등록한다(승인 직후, suite·대국을 만들기 전).
  - 고정 registry(`h7r_seeds`, `h7r_suite_seeds_dev2`, `h7r_suite_seeds_s400`, `h7r_v9_stage1_seeds`, `h7r_suite_seeds_v9`)는 고치지 않는다.
  - `conflicts(root)`는 그 다섯 registry 모두, 그리고 커밋된 JSON 기록의 seed 키와 겹침 0을 확인한다.
- 위 seed 값은 2026-12-07에 저장소 전체(`docs/`, `src/`, `scripts/`, `tests/`)를 검색해 미사용을 확인했다. 등록할 때 `conflicts`로 다시 확인한다.

## 3. 아레나

`V9-D-ARENA-1` §4와 같다. 다른 것은 suite와 seed뿐이다.

- 장치는 데스크톱 GPU(`cuda`)다.
- 통계:
  - P = score − 0.5, opening 쌍 단위로 계산한다.
  - suite 50:50 층화 percentile bootstrap 20,000회(seed `20261273`), 단측 α 0.025.
  - class 단위 민감도를 함께 보고한다.
- 재개: suite마다 JSONL journal에 이어서 기록한다. 같은 설정의 행만 받는다(실험 SHA·suite SHA·seed를 행에 적는다).
- **worker 수는 운영 값이다**(§12-5).
  - worker 수는 대국 결과를 바꾸지 않는다(`REPRO_PASS`, h7-c1). 두 엔진이 같은 판에서 번갈아 두므로 시간비도 같은 부하에서 잰다.
  - 기본은 6이다. T-001 처리량 스윕(`SWEEP_PASS`)이 실행 전에 나오면 그 선택값(6–8)을 쓴다. 쓴 값은 prepare 기록에 남긴다.

## 4. E1 전술 비퇴보

`V9-D-ARENA-1` §5와 같은 방법·기준에 새 표본을 쓴다.

- **새 표본** `docs/h7r/v9/V9-D-CONFIRM-1/e1_v9d1c_manifest.json`:
  - 원천 seed는 `202612101`–`202612110`, control seed는 `20261274`다.
  - 묶음당 100판, 최대 10묶음이다.
  - `E1-P ≥ 5`가 처음 되는 묶음에서 멈춘다. 10묶음에서도 `E1-P < 5`면 `INVALID_INSUFFICIENT_E1P`이고, 판정 없이 `END`다.
  - D4 중복 제외 대상은 `V9-D-ARENA-1`의 네 개(`e1`·`e1s`·`e1h`·`e1_budget2`)에 **`V9-D-ARENA-1/e1_v9d1_manifest.json`을 더한 다섯 개**다.
  - 표본은 아레나 결과를 보기 전에 동결한다. 원천 대국은 V9-D1을 쓰지 않는다.
- **평가:** 국면마다 3 seed로, V9-D1 S400과 TB-V3 S400을 `h7r_budget2.evaluate_position_b2`로 평가한다. 양쪽 모두 UNKNOWN·TIMEOUT은 실패로 센다.
- **기준 (모두 만족):**
  - `unsound_witness == 0`
  - `rescue_rate`(V9-D1) ≥ `rescue_rate`(TB-V3)
  - `veto_recall`(V9-D1) ≥ `veto_recall`(TB-V3)
  - `false_veto`(V9-D1) ≤ `false_veto`(TB-V3)
  - 비교는 정확한 분수로 한다. 양쪽 분모가 모두 0이면 퇴보 없음이고, 한쪽만 0이면 비교 불가로 실패다.

## 5. 수당 시간

`V9-D-ARENA-1` §6과 같다.

- 기준: `ratio_exact`의 평균 ≤ 1.5, p95 ≤ 1.5.
- 출력 키는 `tested_v9_d1` / `opponent_tb_v3_s400`이다.
- 경로별(tree, stage4, stage5, 그 밖) 평균·p95를 기록한다.
- 넘으면 기력 판정과 별도로 `COST_EXCEEDED`로 기록한다.

## 6. 판정 (사전 고정, 위에서부터)

1. **`IDENTITY_FAIL`:** §1의 engine hash 또는 엔진 쪽 파일 SHA가 다르다. 대국을 열지 않는다.
2. **`INVALID_INSUFFICIENT_E1P`:** E1 표본이 부족하다. 판정 없이 `END`다.
3. 아레나와 E1을 마친 뒤 네 항목을 본다.
   - **강도:** P의 단측 하한 > 0.
   - **반칙:** V9-D1 반칙 0, 상대 반칙 쌍 0.
   - **E1:** §4 기준 모두 통과.
   - **시간:** §5. 통과 여부를 따로 기록한다.
4. 결과:
   - 강도·반칙·E1 통과 → **`CONFIRMED`.** V9-D1을 새 엔진 버전으로 동결하는 별도 단계로 간다(§11). 시간을 넘었다면 `CONFIRMED (COST_EXCEEDED)`로 적고, 동결 단계로 갈지 사용자가 정한다.
   - 강도는 통과했지만 E1이나 반칙이 실패 → **`END_TACTICAL`.**
   - P 상한 < 0 → **`WEAKER`.**
   - 그 밖 → **`NOT_CONFIRMED`.**
   - `END_TACTICAL`, `WEAKER`, `NOT_CONFIRMED`이면 V9-D1을 동결하지 않는다.

## 7. 서술 (판정과 무관)

- `V9-D-ARENA-1` §8의 모든 항목: 경로별 D 처리, 재생, 검사당 노드·초, 승·무·패, 판 길이, suite별 P, 경로별 시간.
- **두 계약 합산값(서술 전용):** `V9-D-ARENA-1`과 이 계약의 2,400쌍을 합친 P와 구간이다.
  - 판정에는 쓰지 않는다. 결과를 본 표본과 섞으면 독립 확인이 아니게 된다.
- E1 두 표본(`e1_v9d1`, `e1_v9d1c`)의 rescue·recall 비교.

## 8. 단계와 산출물 (`docs/h7r/v9/V9-D-CONFIRM-1/`)

| 단계 | 내용 | 기록 |
|---|---|---|
| prepare | frozen 검사, fast5 결속, 모델 SHA, §1 엔진 식별(engine hash, `V9-D-ARENA-1` 계약의 엔진 쪽 SHA 대조), seed 충돌 0, worker 수 기록 | `prepare.json` |
| unit | `tests/test_v9_d1.py`(바뀌지 않은 엔진 단위 테스트를 fast5로 다시 실행), `tests/test_v9_d_confirm.py` | `unit.json` |
| suites | `O1-v9c-a`, `O1-v9c-b` 생성·검증·커밋 | `suites.json` |
| e1-build | §4 표본 구축·동결 | `e1-build.json` |
| arena-a / arena-b | suite마다 600쌍 | `arena-a.json`, `arena-b.json` |
| e1-eval | §4 평가 (V9-D1, TB-V3) | `e1-eval.json` |
| judge | §6 판정, §5 시간, §7 서술 | `judge.json` |

- 각 단계는 앞 단계 기록(커밋된 것)을 확인한 뒤에만 돈다.
- `IDENTITY_FAIL`이나 `INVALID_INSUFFICIENT_E1P`이면 실행 스크립트가 그 자리에서 멈춘다.
- 진행 출력과 원본 위치는 `V9-D-ARENA-1` §9와 같다.
  - `hybrid.progress`로 약 1분마다 진행률을 낸다. pool 결과는 `run_chunks`로 완료 순서대로 받는다.
  - 원본은 `runs/h7r/V9-D-CONFIRM-1/`에 둔다. 커밋하는 것은 집계와 로그뿐이다.

## 9. 구현 (승인 뒤, 새 파일만)

- **`scripts/v9_d_confirm.py` (신규):** 계약 작성(`write-contract`), 8단계, `verify`.
  - `scripts/v9_d_arena.py`는 끝난 계약의 고정 source이므로 **import만 한다.** 대국 루프, 기록 검사, 시간 집계, `e1_gate`, `judge_body`처럼 인자를 받는 함수는 그대로 쓴다.
  - 모듈 상수에 묶인 함수(seed registry, E1 seed, 제외 목록, 출력 폴더)는 새 파일에서 인자를 받는 형태로 다시 쓴다.
  - 다시 쓴 함수마다 **`V9-D-ARENA-1`의 커밋된 기록을 입력으로 넣어 그 계약의 judge 값을 재현하는 테스트**를 둔다. 같은 판정 코드라는 확인이다.
- `scripts/v9_d_confirm_run.sh` (신규): `v9_d_arena_run.sh`와 같은 방식이다. `bash scripts/v9_d_confirm_run.sh [마지막 단계]`로 실행한다.
- `src/hybrid/h7r_suite_seeds_v9c.py` (신규): §2의 seed 등록과 `conflicts(root)`.
- `tests/test_v9_d_confirm.py` (신규):
  - 계약 형식, 엔진 식별 검사(engine hash가 다르면 `IDENTITY_FAIL`)
  - suite 겹침(`O1-v9-a/b` 포함), E1 제외 목록 다섯 개
  - 판정 순서와 `CONFIRMED` / `NOT_CONFIRMED` 이름
  - `V9-D-ARENA-1` 재현 테스트
  - 임시 git 저장소에서 prepare → unit → suites → verify
- **고정:** 계약 JSON의 sources에 위 파일, `v9_d_arena.py`, 엔진·동결 의존 파일을 SHA-256으로 고정하고 `h7r_p1.Guard`로 실행 중 변경을 막는다. 승인 뒤 바뀌면 재승인이다.
- **실행 전 리뷰:** 구현은 Codex 리뷰 PASS 뒤에만 데스크톱으로 넘긴다(`docs/agents/roles/claude.md`). 리뷰 작업 파일에 커밋 범위, 실험 SHA, 러너 순서를 적는다.

## 10. 비용과 검정력

| 단계 | 예상 | 근거 |
|---|---|---|
| prepare · unit · suites | 약 10–20분 | `V9-D-ARENA-1` 실측 범위 |
| e1-build | 약 2–4시간 | `V9-D-ARENA-1` 3묶음 약 3.6시간(10 worker). 묶음 수는 E1-P에 따라 달라진다 |
| arena 1,200쌍 | 약 9.5–10.5시간 | `V9-D-ARENA-1` arena-a 17,219초 + arena-b 17,900초(10 worker). 6 worker도 처리량이 약 1.0배였다(§14.2 운영 기록) |
| e1-eval | 약 0.5–1시간 | 표본 국면 × 3 seed × 2 엔진 |
| 합계 | 약 13–16시간 | suite 단위로 나눠 돌릴 수 있다 |

- **검정력(계획용 근사):** `V9-D-ARENA-1`의 단측 구간 반폭은 약 0.81%p(P 3.46 − 하한 2.65)다. 같은 표본 크기라면 점추정이 약 0.81%p를 넘어야 하한 > 0이 된다.
  - 표준오차를 약 0.41%p로 두면, 참 효과별 `CONFIRMED`(강도 항목) 확률은 다음과 같다.
    - 참 효과 +3.46%p: 거의 1
    - +2.0%p: 약 0.998
    - +1.5%p: 약 0.95
    - +1.0%p: 약 0.68
  - 첫 아레나의 추정치에는 승자의 저주(winner's curse)로 부풀려진 몫이 있을 수 있다. 그래도 참 효과가 +1.5%p 이상이면 이 표본 크기로 충분하다.
  - 표본을 늘리는 안은 두지 않는다(§12-4).

## 11. 해석 규칙 (사전 고정)

- `CONFIRMED`는 승격이 아니다. 다음 단계는 **V9-D1 엔진 버전 동결 단계**이고, 별도 작업과 사용자 승인으로 한다. 그 단계에서 할 일:
  - V9-D1 code manifest를 만든다(`tests/v9_d1_frozen.sha256` 같은 새 파일).
  - `check_track_b_frozen.py`에 V9-D1 항목을 더한다(manifest 변경은 AGENTS.md §1의 engine-version step 규칙에 따른다).
  - AGENTS.md §1에 V9-D1 동결 규칙을 더한다.
- canonical 승격(웹·self-play에 쓰기)은 그 뒤의 또 다른 단계다.
- `NOT_CONFIRMED`나 `WEAKER`이면 V9-D1을 동결하지 않는다. 두 계약의 합산으로 다시 판정하지 않는다. 다음 후보는 사용자가 정한다(`V9-D-ARENA-1` §11).
- 결과를 본 suite로 표본을 늘리거나 규칙을 다시 해석하지 않는다(`V9-ENTRY-2` §2.3).
- S50은 이 계약에서 재지 않는다.

## 12. 승인 때 정할 것

1. **G0 생략:**
   - 권장: G0를 생략하고 엔진 식별(engine hash + 엔진 쪽 파일 SHA)로 대신한다.
   - 대안: equiv(518판 강제 replay)를 다시 한다. 약 1–2시간이 더 든다.
2. **새 표본과 seed:**
   - suite `202612091`·`202612092`(`O1-v9c-a` / `-b`), 대국 9132·9133
   - E1 원천 `202612101`–`202612110`, control `20261274`, bootstrap `20261273`
3. **E1:** 같은 기준과 멈춤 규칙(`E1-P ≥ 5`)을 쓰고, D4 제외 대상에 `e1_v9d1_manifest.json`을 더한다.
4. **판정 규칙:**
   - `V9-D-ARENA-1` §7과 같은 네 항목을 쓰고, 이름은 `CONFIRMED` / `NOT_CONFIRMED`로 바꾼다.
   - 확인 표본은 1,200쌍(같은 크기)이다. 표본을 늘리거나 순차 검정을 두지 않는다.
5. **worker 수:** 운영 값으로 둔다. 기본 6, T-001 스윕 결과가 있으면 그 선택값을 쓴다. 판정 의미는 바뀌지 않는다.
6. **`CONFIRMED` 뒤 처리:** §11대로 동결 단계는 별도 작업으로 연다. 자동으로 진행하지 않는다.
7. **AGENTS.md 2.2 점검 패턴:**
   - 지금 패턴(`v9_d_arena|_run\.sh|…`)은 러너 스크립트(`v9_d_confirm_run.sh`)는 잡지만, `v9_d_confirm.py`를 따로 실행하면 잡지 못한다.
   - 권장: 패턴에 `v9_d_confirm`을 더한다. AGENTS.md 변경이라 사용자 OK가 필요하다.
   - 같은 이유로 T-001 측정 도구(`selfplay_cprofile`, `selfplay_throughput_s400`)도 더할지 함께 정한다.
