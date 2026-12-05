# R3-S400-WINDOW-1: S400 자가대국 3,000판 value window 학습 계약 초안 (미승인)

- 작성일: 2026-12-05. 상태: **초안 (미승인)**. 계획상 위치: `docs/h7r/v9/V9-ENTRY-2.md` §4의 P1.
- 근거: `RL-SURVEY-1` §5 2순위(Rolling Data Window), `R3-S400-ACTOR-1` §7 결과(`END_BUDGET`, value 개선 폭 감소).
- 범위: R3 개발 실험. 새 자가대국은 없다(`R3-S400-ACTOR-1` c1–c3의 라벨을 그대로 쓴다). champion·canonical·웹은 바꾸지 않는다. `STRONGER`도 독립 확인 후보일 뿐이다.

---

## 0. 질문과 단일 변수

- **질문**: `c5` value에서 출발해 S400 자가대국 3,000판(c1–c3)을 한 번에 학습하면, 1,000판만 쓴 V1보다 나은 value가 나오고 양쪽 S400 아레나에서 champion(H3 + c5)을 넘는가?
- **바꾸는 것 하나: 학습 자료의 양** (1,000판 → 3,000판). epoch 수(3)를 고정하므로 step 수는 자료에 비례해 약 3배가 된다. "자료를 더 많이 본다"까지 자료 양 변수로 본다(사전 결정).
- **고정 (ACTOR c1과 같음)**: parent `c5`(`4e28a62a4a31`), `configs/h7c/c1_value.json`(`d151bc739235`), 학습 seed `20261025`, cycle : replay = 50:50 per epoch(H6 v3 replay anchor `b80f617f203b`), 평가 10회, checkpoint 선택 규칙(guard 1.05, objective 최소), policy H3 동결.
- **비교 기준 V1**: ACTOR c1 후보(`5fbfbf38238d`, c5에서 c1 1,000판으로 학습). 같은 검증셋에서 다시 평가해 비교한다.

## 1. 자료

| 항목 | 값 |
|---|---|
| 학습 행 | c1·c2·c3 `value_rows.jsonl.gz`의 train split 합 (각 cycle 기록의 SHA로 확인) |
| cycle 검증셋 | c1·c2·c3 val split 합 (**pooled val**, 대국 단위 split이라 V1 학습 자료와 겹치지 않음) |
| replay 검증셋 | H6 v3 replay val (ACTOR와 같음, 약 10.6만 국면) |
| 중복 처리 | cycle 간 같은 국면이 train과 val에 함께 들어가면 val 쪽을 mask한다(기존 `cross_split_duplicate` 규칙을 3 cycle 합에 적용, 건수 기록) |

- c2·c3 자가대국은 V1·V2 actor가 둔 것이다. 출처 actor별 행 수를 기록한다.

## 2. 아레나 진입 gate (사전 고정, 아레나 전에 기계 판정)

아래를 모두 만족해야 12시간 아레나를 연다. 하나라도 실패하면 `NO_ARENA`로 끝낸다.

1. 학습 결과가 `CANDIDATE`다(적격 평가가 1개 이상).
2. **pooled val WMSE**: W ≤ 0.99 × V1 (같은 pooled val에서 잰 V1 대비 1% 이상 개선).
3. **replay val WMSE**: W ≤ 0.995 × c5 (parent 대비 0.5% 이상 개선. ACTOR 세 사이클은 −0.45%, +0.08%, −0.02%였다).

- 함께 기록(판정에 쓰지 않음): train loss와 val loss의 차이(과적합 신호), 부호 정확도, 포화 비율.

## 3. 아레나 (gate 통과 시)

| 항목 | 값 |
|---|---|
| 대국 | W(H3 + W value) 대 champion(H3 + c5), **양쪽 S400** (주) |
| 서술용 | 같은 쌍을 양쪽 S50으로 (판정에 쓰지 않음) |
| suite | 새 `O1-dev-g`(600개), `O1-dev-h`(600개), 총 **1,200쌍**. P2b용 `O1-dev-i`·`O1-dev-j`와 함께 고정 순서 g → h → i → j로 한 번에 생성하고, 기존 모든 suite·계약과 class 겹침 0을 검증한다 |
| 통계 | 두 suite 50:50, opening 쌍 단위 층화 bootstrap(20,000회), 단측 α 0.025, class 단위 민감도 |
| seed | suite 생성·대국·bootstrap seed는 계약 고정 때 registry `conflicts()` 검사로 배정한다 |

| 판정 | 조건 | 다음 |
|---|---|---|
| `STRONGER` | P 단측 하한 > 0 | 독립 확인 계약(새 suite, 전술·시간 gate) 후보 |
| `REGRESSION` | P 단측 상한 < −2%p | 종료 |
| `NOT_ESTABLISHED` | 그 밖 | 종료. value 자료 양은 이 구조에서 지렛대가 아니라고 기록 |
| `STOP_ILLEGAL` | 반칙 발생 | 무결성 중단 |

- 검정력: ACTOR 실측 pair SD 0.17–0.21 기준 1,200쌍의 단측 구간 반폭은 약 1.0–1.1%p다.

## 4. 단계와 비용

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| prepare | 입력 기록 SHA, 모델 SHA, 설정 SHA, frozen 검사 | 수 분 |
| cache | 3 cycle 합 cache 생성 | 약 20분 (CPU) |
| train | 3 epoch, 평가 10회 | 약 15분 (GPU, ACTOR 사이클당 약 5분의 3배) |
| gate | §2 기계 판정 (V1 재평가 포함) | 수 분 |
| suites | g·h·i·j 생성과 검증 | 수 분 |
| arena | S400 1,200쌍 + S50 1,200쌍 | 약 10.5시간 + 2.3시간 |

- 1시간 넘는 단계는 `src/hybrid/progress.py`로 진행률을 stdout에 출력한다. 도구는 `scripts/h7r_s400_actor.py`의 cache·train·arena 경로를 재사용하는 새 스크립트로 만들고, 동결 파일은 건드리지 않는다.
