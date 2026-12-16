# VALUE-HEAD-CONFIRM-1 초안 v2: h8x128 확인 아레나

- 상태: 초안 v2, Codex 설계 재검토 PASS, §9 결정 승인(§9.1). 계약 실행 승인은 아직 없음.
- 근거: `docs/h7r/v9/VALUE-HEAD-1-result.md` (h8x128 +3.33%p, h16x128 +2.77%p, 둘 다 `STRONGER`, 다음 기본 head h8x128)
- 선례: `V9-D-ARENA-1` → `V9-D-CONFIRM-1` (개발 판정을 새 suite에서 재현한 뒤 다음 단계로 감)

## 0. 한 줄 요약

VALUE-HEAD-1에서 학습한 **h8x128 파일 그대로**(다시 학습하지 않음)를 새 suite와 새 시드에서 H3 + C5와 1,200쌍 둔다.
단측 하한이 0보다 크면 `CONFIRMED`다. 주 판정이 `CONFIRMED`일 때만 보조 아레나(h8x128 대 LS10000, 같은 자료의 1×64 head)를
해석해서 head 크기의 효과를 따로 본다.

## 1. 질문과 해석

- **주 질문:** VALUE-HEAD-1의 h8x128(`ae31c4b3…`)은 처음 보는 오프닝에서도 TB-V3 S400에서 H3 + C5보다 강한가?
- **보조 질문:** 고정된 두 체크포인트 h8x128(`ae31c4b3…`)과 LS10000(`849ec47c…`, 같은 LEARN-SCALE-1 cond 10000 자료와
  학습 설정, 1×64 head) 사이에 S400 기력 차이가 있는가? 이 비교에는 head 크기와 넓힐 때의 초기화(C5에서 출발해 넓힌
  가중치, 새 가중치의 seed)의 효과가 함께 들어 있다. head 크기만의 효과로 읽지 않는다.
- **해석 규칙(미리 고정):**
  - 주 `CONFIRMED` → h8x128을 다음 자가대국 계약의 value로 쓴다(§10). 승격(canonical 교체)은 아니다.
  - 주 `NOT_CONFIRMED`(`WEAKER` 표시 포함) → h8x128을 자가대국에 쓰지 않는다. VALUE-HEAD-1과 합산해서 다시 판정하지
    않는다. 다음 후보는 사용자가 정한다. `WEAKER`는 서술용 표시다(§6).
  - 보조는 주 판정이 `CONFIRMED`일 때만 검정한다(고정 순서 검정, §6). 보조 `HEAD_STRONGER`는 "같은 자료로 학습한 두
    고정 체크포인트 중 h8x128이 LS10000보다 강하다"는 근거다.
  - 보조 아레나의 사고(`STOP_ILLEGAL`, `STOP_RUNTIME`, LS10000의 R1 실패)는 주 판정에 영향을 주지 않는다. 주 아레나가
    유효하면 주 판정은 그대로 유지되고, 보조 판정만 `NOT_AVAILABLE`이 된다(§6.1).

## 2. 고정하는 것

| 항목 | 값 |
|---|---|
| 엔진, 예산 | TB-V3, S400 / 전술 800, CUDA |
| 런타임 | fast6 (계약 안 R1·R3 재인증), 양쪽 같은 런타임 |
| 시험 모델 | h8x128: `runs/h7r/VALUE-HEAD-1/train/h8x128/best.pt` (`ae31c4b3…`, meta `fc669f81…`), VALUE-HEAD-1 train 기록과 SHA 대조 |
| 주 상대 | H3 + C5 (`4e28a62a…`) |
| 보조 상대 | H3 + LS10000 (`849ec47c…`, meta `a49fbb8e…`), LEARN-SCALE-1 train 기록과 SHA 대조 |
| factory | `analysis.tb_v3_head_net` (1×64와 8×128 모두 허용, trunk·policy head 비트 대조) |
| 학습 | 없음 |

## 3. suite와 시드

- 새 suite 둘: `O1-vhc-a`(seed 202612161), `O1-vhc-b`(seed 202612162, `O1-vhc-a`와 겹치지 않게), 각 600 오프닝.
  이전 suite 전부(VALUE-HEAD-1의 `O1-vh-a/b`, LEARN-SCALE-1의 `O1-ls-a/b` 포함)와 계약 표본을 제외한다.
- 아레나 시드: 주 vhc-a 9145 / vhc-b 9146, 보조 vhc-a 9147 / vhc-b 9148 (VALUE-HEAD-1 블록 9141–9144 바로 다음).
- bootstrap seed 20261611 (20,000회, 쌍 단위, suite 50:50 층화 percentile).
- R1 대국: 측정 시드 8800, cycle 1, 게임 10–69 (V9-FAST6-1 G2 대국 집합; LEARN-SCALE-1, VALUE-HEAD-1과 같음).
- 새 시드 레지스트리 `src/hybrid/value_head_confirm_seeds.py`가 모든 이전 레지스트리와 커밋된 JSON의 시드와 충돌하지 않음을 검사한다.

## 4. fast6 재인증

- **R1 (recert 단계):** C5, h8x128, LS10000 각각 G2 60판을 fast5와 fast6(worker 8)으로 두고 모든 대국이 같아야 한다.
  C5는 worker 6 fast6 패스도 둔다(worker 수 확인).
  - C5나 h8x128의 R1이 실패하면 `STOP_RUNTIME`: 두 아레나 모두 두지 않는다.
  - LS10000의 R1만 실패하면 주 아레나는 그대로 두고, 보조 아레나는 두지 않는다(보조 `NOT_AVAILABLE`).
- **R3 (아레나마다):** suite마다 처음 10쌍을 fast5로 다시 두고 fast6 대국과 같아야 한다. 다르면 그 아레나는 `STOP_RUNTIME`.
- 모든 대국 기록에 양쪽이 실제로 로드한 모델 SHA 4개를 남긴다(VALUE-HEAD-1과 같음).

## 5. 단계와 예상 시간

| 단계 | 내용 | 예상 |
|---|---|---|
| prepare | 계약, 소스, 시드, 입력 모델 SHA(VALUE-HEAD-1·LEARN-SCALE-1 기록 대조), fast6 인증 근거, 빈 runs 폴더 | 1분 |
| suites | `O1-vhc-a`, `O1-vhc-b` | 1분 |
| recert | R1: C5, h8x128, LS10000 | 약 2시간 |
| arena-main | h8x128 대 C5, 1,200쌍 + R3 | 약 4시간 |
| arena-aux | h8x128 대 LS10000, 1,200쌍 + R3 | 약 4시간 |
| judge | §6 | – |

합계 약 10시간. 보조 아레나는 주 판정과 무관하게 실행하되(대국 순서를 판정에 따라 바꾸지 않음) 해석만 §6.1의 고정 순서를 따른다.

## 6. 판정

- **통계:** P = 시험 모델 점수 − 0.5 (쌍 점수 평균, suite 50:50). 쌍 단위 층화 percentile bootstrap 20,000회
  (seed 20261611). 검정은 모두 **명목** 단측 α 0.025다(percentile bootstrap은 근사다).
  p = (1 + #{P* ≤ 0}) / (1 + B)는 서술용으로 함께 적는다.
- **주 (arena-main):**
  - 반칙 0, R3 PASS가 먼저다. 어긋나면 `STOP_ILLEGAL` / `STOP_RUNTIME`, 판정 없음.
  - 단측 하한(2.5 백분위수) > 0 → **`CONFIRMED`** (확증 판정)
  - 그 밖 → **`NOT_CONFIRMED`**. 이 가운데 단측 상한(97.5 백분위수) < −0.02이면 서술용으로 `WEAKER` 표시를 붙인다.
- **보조 (arena-aux), 주가 `CONFIRMED`일 때만:**
  - 하한 > 0 → **`HEAD_STRONGER`** (확증 판정)
  - 그 밖 → `HEAD_NOT_ESTABLISHED`. 상한 < −0.02이면 서술용으로 `HEAD_WEAKER` 표시를 붙인다.
  - 주가 `CONFIRMED`가 아니면 → `NOT_TESTED` (수치는 서술용으로만 적음)
- **오류율:** 확증 판정은 `CONFIRMED`와 `HEAD_STRONGER` 두 우월성 주장뿐이다. 주를 기각해야 보조를 검정하는 고정
  순서라서, 각 검정이 명목 수준을 지키면 두 주장의 가족단위 1종 오류는 0.025로 제어된다. 두 아레나가 같은 suite의
  오프닝을 쓰고 보조 대국을 주 판정 전에 두어도 이 결론은 같다. `WEAKER`와 `HEAD_WEAKER`는 이 보장 밖이라 확증
  결론으로 쓰지 않는다.
- **검출력(계획용):** VALUE-HEAD-1의 쌍 SD 약 0.26으로 구하면 P의 표준오차는 약 0.75%p, 하한 > 0이 되는 점추정
  임계는 약 +1.47%p다. 정규근사 검출력은 실제 효과 +3%p에서 약 98%, +2%p에서 약 76%다. 새 suite와 LS10000
  상대의 분산은 아직 재지 않았다.

### 6.1 판정 상황별 처리 (미리 고정)

| 상황 | 주 판정 | 보조 판정 |
|---|---|---|
| C5 또는 h8x128 R1 실패 | `STOP_RUNTIME` (아레나 없음) | `NOT_AVAILABLE` |
| LS10000 R1만 실패 | 주 아레나 규칙대로 | `NOT_AVAILABLE` (보조 아레나 없음) |
| 주 아레나 `STOP_ILLEGAL` / `STOP_RUNTIME` | 그 STOP (판정 없음) | `NOT_AVAILABLE` |
| 보조 아레나 `STOP_ILLEGAL` / `STOP_RUNTIME` | 주 아레나 규칙대로 (유지) | `NOT_AVAILABLE` |
| 주 `CONFIRMED` | `CONFIRMED` | 보조 규칙대로 |
| 주 `NOT_CONFIRMED` | `NOT_CONFIRMED` (`WEAKER` 표시 가능) | `NOT_TESTED` |

- 보조 아레나 대국은 주 판정과 관계없이 둔다(순서를 판정에 따라 바꾸지 않는다). 해석만 위 표를 따른다.

## 7. 도구 (T-017 예정)

- `scripts/value_head_confirm.py`: prepare, suites, recert, arena-main, arena-aux, judge, verify, write-contract.
- **이 계약에 고정하는 것 (새 도구 안에서 정의, 계약 JSON에 기록):** suite 라벨(`vhc-a`, `vhc-b`)과 seed, suite 제외
  목록과 각 파일의 SHA-256, bootstrap 설정(표본 수, seed, 방법, 라벨 순서), 아레나 seed, R1 대국 집합, 판정 규칙.
  - bootstrap은 이 계약의 라벨로 새로 구현한다. 알고리즘은 `h7r_p1.stratified_bounds`와 같고(같은 재표집과 난수 순서),
    회귀 시험으로 그 함수와 하한·상한이 같음을 확인한다. `value_head.bootstrap()`은 VALUE-HEAD-1 라벨에 묶여 있어 쓰지 않는다.
  - suite 제외 목록은 VALUE-HEAD-1 계약의 목록을 가져오지 않는다. write-contract 시점의 이전 suite 전부
    (`docs/h7r/suites/`의 커밋된 O1 suite, `O1-vh-a/b`, `O1-ls-a/b` 포함)와 계약 표본 파일을 새로 모아 SHA와 함께
    고정하고, 계약을 읽을 때 목록 전체(누락·추가·SHA)를 대조한다.
  - 새 suite 두 개는 이전 suite 전부, 그리고 서로와 대칭(회전·반전) 및 수순전치 동치 클래스가 겹치지 않아야 한다.
    suite 단계와 verify가 이를 검사한다.
- **기존 도구에서 재사용하는 것 (계약에 종속되지 않은 부분만):** `analysis.tb_v3_head_net`(factory), `learn_scale`의
  worker pool과 런타임 초기화·대국 비교(`run_pool`, `compare_passes`, `check_game_list` 등), `value_head`의 대국 chunk와
  로드 모델 기록·검사(`_selfplay_chunk`, `_arena_chunk`, `check_loaded`). 이 파일들은 끝난 계약의 소스라 고치지 않고
  import만 한다.
- `src/hybrid/value_head_confirm_seeds.py`: 이전 레지스트리 전부(`value_head_seeds`, `learn_scale_seeds` 명시 포함)와
  커밋된 JSON의 seed 충돌을 검사한다.
- `scripts/value_head_confirm_run.sh`, `tests/test_value_head_confirm.py`.
- AGENTS.md §1: `tb_v3_head_net`을 쓸 수 있는 도구에 `value_head_confirm`을 더한다(한 줄 수정, 사용자 OK 필요).

## 8. 이 계약이 하지 않는 것

- 다시 학습하지 않는다. h16x128은 다루지 않는다(VALUE-HEAD-1 사전 규칙상 기본 head는 h8x128).
- 승격이 아니다. 웹, 벤치마크, `analysis.canonical`은 그대로다.
- fast6g를 쓰지 않는다. 큰 head용 fast6g factory는 다음 자가대국 계약을 위해 따로 만든다(§10).

## 9. 결정이 필요한 항목

1. **보조 아레나(h8x128 대 LS10000) 포함 여부** — 권고: 포함. 4시간이 더 들지만, 같은 오프닝에서 두 고정 체크포인트(h8x128, LS10000)를 직접 비교하는 유일한 방법이다.
2. **보조의 해석 방식** — 권고: 고정 순서 검정(주 `CONFIRMED`일 때만 검정, 보정 없이 명목 α 0.025). 확증 판정은
   `CONFIRMED`, `HEAD_STRONGER`뿐이고 약세 표시는 서술용이다. 보조 사고는 주 판정에 영향을 주지 않는다(§6.1).
3. **규모** — 권고: 각 1,200쌍(suite당 600). VALUE-HEAD-1과 같다.
4. **런타임** — 권고: fast6. fast6g는 큰 head factory와 재인증이 필요해 이 계약에는 넣지 않는다.
5. **시험 모델** — 권고: VALUE-HEAD-1의 h8x128 파일 그대로(재학습 없음). 확인하는 대상이 그 모델이기 때문이다.
6. **시드 블록** — 권고: 아레나 9145–9148, suite 202612161/202612162, bootstrap 20261611 (구현 시 충돌 검사).
7. **AGENTS.md §1 한 줄 수정** — 권고: 승인.

### 9.1 승인 기록

- 2026-12-17 02:30 KST, 사용자(결정 카드 "권고대로 승인, 병합 후 구현"): §9의 7건을 모두 권고대로 승인했다. 보조 아레나
  포함, 고정 순서 검정, 각 1,200쌍, fast6, VALUE-HEAD-1 h8x128 파일 그대로, 제안 시드, AGENTS.md §1 한 줄 수정이다.
  계약 실행 승인(단계별)은 도구 구현, Codex 코드 리뷰, write-contract 뒤에 따로 받는다.

## 10. CONFIRMED 뒤의 다음 단계 (참고, 별도 계약)

- h8x128을 자가대국 value로 쓰는 다음 학습 주기 계약(LEARN-SCALE-2 성격)을 fast6g로 설계한다.
  - 그 전에 큰 head용 fast6g factory를 만들고(이 계약 실행 중 GPU 없이 구현, Codex 리뷰), 계약 첫 단계에서 h8x128의 fast5 대 fast6g 재인증을 한다.
- VALUE-TARGET-1(z + Q 타깃)은 h8x128 head를 기본으로 다시 판단한다.

## 11. 검토 기록

- 2026-12-16 Codex 설계 리뷰 (`36eb050..137e827`, 사용자가 전달): 수정 후 재검토 권고. 순서 검정, 1,200쌍, 시드 블록은
  타당(충돌 0). 반영:
  - Major 1: 명목 α 표기, 확증 판정을 두 우월성 주장으로 한정하고 `WEAKER`·`HEAD_WEAKER`는 서술용으로 바꿈(§6).
    주 `WEAKER`도 미채택(§1). 보조 사고와 LS10000 R1 실패 시 주 판정 유지를 표로 고정(§4, §6.1).
  - Major 2: bootstrap, suite 라벨, 제외 목록과 SHA를 새 도구에 고정하고 재사용 범위를 계약 비종속 부분으로 한정(§7).
    보조 해석을 고정된 두 체크포인트의 차이로 좁힘(§1).
  - 구현 메모: `value_head_seeds`를 명시적으로 검사하고, 새 suite의 대칭·수순전치 동치 클래스가 이전 suite 및 서로와
    겹치지 않는지 확인(§7).
- 2026-12-16 Codex 재검토 (`137e827..d54b6cb`): PASS. M1, M2 해소. §9 ①의 표현을 "같은 오프닝에서 두 고정 체크포인트를
  직접 비교"로 바꿈. 구현 메모: 계약을 다시 읽을 때 이 계약이 만든 `O1-vhc-a/b`가 과거 suite 제외 목록에 끼어들지
  않음을 시험으로 확인.
