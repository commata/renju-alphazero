# VALUE-HEAD-CONFIRM-1 초안 v1: h8x128 확인 아레나

- 상태: 초안 v1, Codex 설계 리뷰 전. 승인 없음.
- 근거: `docs/h7r/v9/VALUE-HEAD-1-result.md` (h8x128 +3.33%p, h16x128 +2.77%p, 둘 다 `STRONGER`, 다음 기본 head h8x128)
- 선례: `V9-D-ARENA-1` → `V9-D-CONFIRM-1` (개발 판정을 새 suite에서 재현한 뒤 다음 단계로 감)

## 0. 한 줄 요약

VALUE-HEAD-1에서 학습한 **h8x128 파일 그대로**(다시 학습하지 않음)를 새 suite와 새 시드에서 H3 + C5와 1,200쌍 둔다.
단측 하한이 0보다 크면 `CONFIRMED`다. 주 판정이 `CONFIRMED`일 때만 보조 아레나(h8x128 대 LS10000, 같은 자료의 1×64 head)를
해석해서 head 크기의 효과를 따로 본다.

## 1. 질문과 해석

- **주 질문:** VALUE-HEAD-1의 h8x128(`ae31c4b3…`)은 처음 보는 오프닝에서도 TB-V3 S400에서 H3 + C5보다 강한가?
- **보조 질문:** 같은 LEARN-SCALE-1 cond 10000 자료와 같은 학습 설정으로 학습한 1×64 후보 LS10000(`849ec47c…`)보다
  h8x128이 강한가? 두 모델의 차이는 value head 크기(와 넓힐 때의 초기값)뿐이다.
- **해석 규칙(미리 고정):**
  - 주 `CONFIRMED` → h8x128을 다음 자가대국 계약의 value로 쓴다(§10). 승격(canonical 교체)은 아니다.
  - 주 `NOT_CONFIRMED` → h8x128을 자가대국에 쓰지 않는다. VALUE-HEAD-1과 합산해서 다시 판정하지 않는다. 다음 후보는 사용자가 정한다.
  - 보조는 주 판정이 `CONFIRMED`일 때만 검정한다(gatekeeping, §6). 보조 `STRONGER`는 "head 확대가 같은 자료에서 기력 차이를 만들었다"는 근거다.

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
  C5는 worker 6 fast6 패스도 둔다(worker 수 확인). 하나라도 다르면 `STOP_RUNTIME`.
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

합계 약 10시간. 보조 아레나는 주 판정과 무관하게 실행하되(대국 순서를 판정에 따라 바꾸지 않음) 해석만 gatekeeping으로 한다.

## 6. 판정

- **통계:** P = 시험 모델 점수 − 0.5 (쌍 점수 평균, suite 50:50). bootstrap 20,000회, 단측 α 0.025.
  p = (1 + #{P* ≤ 0}) / (1 + B)는 서술용으로 함께 적는다.
- **주 (arena-main):**
  - 반칙 0, R3 PASS가 먼저다. 어긋나면 `STOP_ILLEGAL` / `STOP_RUNTIME`, 판정 없음.
  - 단측 하한(2.5 백분위수) > 0 → **`CONFIRMED`**
  - 단측 상한(97.5 백분위수) < −0.02 → `WEAKER`
  - 그 밖 → **`NOT_CONFIRMED`**
- **보조 (arena-aux), 주가 `CONFIRMED`일 때만:**
  - 하한 > 0 → `HEAD_STRONGER` (h8x128이 같은 자료의 1×64보다 강함)
  - 상한 < −0.02 → `HEAD_WEAKER`
  - 그 밖 → `HEAD_NOT_ESTABLISHED`
  - 주가 `CONFIRMED`가 아니면 → `NOT_TESTED` (수치는 서술용으로만 적음)
- gatekeeping 순서라 전체 1종 오류는 α 0.025로 유지된다(주를 기각해야 보조를 검정).
- **검출력(참고):** VALUE-HEAD-1의 쌍 SD 약 0.26으로 구한 P의 표준오차는 약 0.76%p, 하한 > 0이 되는 점추정
  임계는 약 1.5%p다. 실제 효과가 +3%p면 검출력 약 98%, +2%p면 약 75%다.

## 7. 도구 (T-017 예정)

- `scripts/value_head_confirm.py`: prepare, suites, recert, arena-main, arena-aux, judge, verify, write-contract.
  VALUE-HEAD-1 도구(`scripts/value_head.py`, 종료한 계약의 소스)는 import만 하고 고치지 않는다
  (bootstrap, R1·R3, 대국 chunk, 로드 모델 기록, suite builder 재사용).
- `src/hybrid/value_head_confirm_seeds.py`, `scripts/value_head_confirm_run.sh`, `tests/test_value_head_confirm.py`.
- AGENTS.md §1: `tb_v3_head_net`을 쓸 수 있는 도구에 `value_head_confirm`을 더한다(한 줄 수정, 사용자 OK 필요).

## 8. 이 계약이 하지 않는 것

- 다시 학습하지 않는다. h16x128은 다루지 않는다(VALUE-HEAD-1 사전 규칙상 기본 head는 h8x128).
- 승격이 아니다. 웹, 벤치마크, `analysis.canonical`은 그대로다.
- fast6g를 쓰지 않는다. 큰 head용 fast6g factory는 다음 자가대국 계약을 위해 따로 만든다(§10).

## 9. 결정이 필요한 항목

1. **보조 아레나(h8x128 대 LS10000) 포함 여부** — 권고: 포함. 4시간이 더 들지만 head 효과를 같은 조건에서 분리하는 유일한 방법이다.
2. **보조의 해석 방식** — 권고: gatekeeping(주 `CONFIRMED`일 때만 검정, 보정 없이 α 0.025).
3. **규모** — 권고: 각 1,200쌍(suite당 600). VALUE-HEAD-1과 같다.
4. **런타임** — 권고: fast6. fast6g는 큰 head factory와 재인증이 필요해 이 계약에는 넣지 않는다.
5. **시험 모델** — 권고: VALUE-HEAD-1의 h8x128 파일 그대로(재학습 없음). 확인하는 대상이 그 모델이기 때문이다.
6. **시드 블록** — 권고: 아레나 9145–9148, suite 202612161/202612162, bootstrap 20261611 (구현 시 충돌 검사).
7. **AGENTS.md §1 한 줄 수정** — 권고: 승인.

## 10. CONFIRMED 뒤의 다음 단계 (참고, 별도 계약)

- h8x128을 자가대국 value로 쓰는 다음 학습 주기 계약(LEARN-SCALE-2 성격)을 fast6g로 설계한다.
  - 그 전에 큰 head용 fast6g factory를 만들고(이 계약 실행 중 GPU 없이 구현, Codex 리뷰), 계약 첫 단계에서 h8x128의 fast5 대 fast6g 재인증을 한다.
- VALUE-TARGET-1(z + Q 타깃)은 h8x128 head를 기본으로 다시 판단한다.

## 11. 검토 기록

- (비어 있음)
