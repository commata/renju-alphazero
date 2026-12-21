# BIGNET-B1-1 계약 초안: N3 trunk 위의 value head 학습 (오프라인)

- 상태: **초안 v2, §9 승인됨 (2026-12-22 00:15 KST, 사용자 결정 카드 "권고대로 승인, 병합 후 구현").** 계약 JSON은
  도구가 Codex 리뷰를 통과한 뒤에 쓴다(실행 승인은 별도). 계약 JSON은 도구가 Codex 리뷰를 통과한 뒤에 쓴다.
- 계획: `docs/h7r/v9/V9-BIGNET-PLAN.md` §3 B1 (승인 §7.1 ③: policy 학습 뒤 trunk 동결, value head만 학습)
- 앞 단계: BIGNET-B0-1 `GO` (`docs/h7r/v9/BIGNET-B0-1-result.md`, judge `00075ab`). 진출 후보 N3(128×10)
- 기준 브랜치: `feat/v9`. 과제 파일: T-020 (도구), 리뷰어: Codex

## 0. 한 줄 요약

B0의 N3 trunk와 policy head를 그대로 얼리고, 그 위에 8×128 value head를 처음부터 학습한다. 학습은 H3 계열이 밟은
두 단계를 같은 설정으로 따른다: ① H6 라벨(H6-2a′ 레시피), ② LEARN-SCALE-1 cond 10000 자가대국 z + replay anchor
(c1 레시피). 같은 두 단계를 H3 trunk 위의 8×128 head에도 돌려 대조군으로 삼는다. 판정은 오프라인 val 지표로만 하며,
통과하면 B2(런타임 측정)로 간다. 어떤 모델도 엔진 경로에 들어가지 않는다.

## 1. 질문

- **주 질문:** 같은 value head(8×128), 같은 자료, 같은 레시피에서 N3 trunk가 H3 trunk보다 나은 value를 주는가?
- 이 단계는 B3 아레나로 가는 관문일 뿐이다. 오프라인 value 지표가 아레나 강도를 예측한다는 근거는 아직 없다
  (LEARN-SCALE-1: cycle val은 좋아졌지만 아레나는 같았다). 그래서 문턱은 "대조군보다 나쁘지 않다"는 수준으로 둔다.

## 2. 무엇이 같고 무엇이 다른가

| 항목 | 대조군 A (H3 trunk) | 후보 B (N3 trunk) |
|---|---|---|
| trunk, policy head | H3 `efee4832…` (64×4), 동결 | B0 N3 `dc3aea8b…` (128×10), 동결 |
| value head | 8×128, 새로 초기화 | 같음 |
| ① H6 단계 | H6 v3 캐시(`value_cache_v3`), H6-2a′ 설정(`configs/hybrid/h6_value_head.yaml`) | 같음 |
| ② 자가대국 단계 | LS cond 10000 캐시 + replay anchor 50:50, `c1_value.json`, replay guard 1.05 (자기 ① 결과 대비) | 같음 |
| 시드 | ① 20261012 (H6 레시피), ② 20261025 (c1 레시피) | 같음 |

- replay anchor는 H7-c 계열과 같이 H6 v3 value 캐시다(`h7c_train` docstring). 다만 검증 국면은 같지 않다(리뷰 M1).

  | 검증 자료 | 국면 수 | 쓰는 곳 |
  |---|---:|---|
  | H6 v3 val 전체 | 106,274 | ① best 선택 (H6-2a′와 같음) |
  | replay val (학습 자료와 겹치는 215행 제외, `LEARN-SCALE-1/split.json`의 keep 목록) | 106,059 | ② guard, ② 판정, 단계 사이 비교 |
  | cycle val (cond 10000) | 8,491 | ② 판정 |

  단계 사이의 변화(① best → ② best)는 같은 106,059행에서 잰다. 두 팔의 검증 텐서 SHA는 같아야 하고, `union_masks`가
  더 지운 행은 0이어야 한다.
- 시드는 레시피를 그대로 쓰기 위해 기존 값과 일부러 같다. 다만 모델을 만들 때 trunk가 먼저 난수를 쓰므로, 같은 시드로도
  두 팔의 value head 초기값이 달라진다(리뷰 M2에서 재현). 그래서 value head는 §3.1의 규칙으로 따로 초기화한다.
- 두 팔의 value head 매개변수 수는 첫 1×1 합성곱의 입력 채널 때문에 조금 다르다(H3 231,185, N3 231,697).
  나머지 층은 모양이 같다.
- 대조군을 새로 학습하는 이유: 기존 H3 계열 value(H6 v3 1×64, C5, LS10000, h8x128)는 head 모양이나 계보가 달라서
  trunk만의 효과를 가르지 못한다. 이 넷은 참고값으로 같은 표에 적는다(서술용).

## 3. 학습

### 3.1 공통

- 학습 도구는 새로 쓴다(`scripts/bignet_b1.py`). 쓰는 기존 함수는 고치지 않는다(모두 PINNED):
  - ①: `hybrid.h6_value_train`의 `freeze`, `frozen_state`, `state_sha256`, `value_forward`, `weighted_mse`,
    `augment_planes`, `lr_factor`, `evaluate`, `load_value_cache`. `h6_value_train.Trainer`는 H3 메타데이터와
    64×4 구조를 요구하므로 쓰지 않고, 같은 순서(셔플, D4, 손실, schedule, 평가)로 도는 루프를 도구 안에 둔다.
  - ②: `hybrid.h7c_train.train_value`를 그대로 부른다(VALUE-HEAD-1과 같음). 입력 검사도 VALUE-HEAD-1과 같다
    (cond 10000 캐시 manifest, replay 라벨과 분할 SHA, keep 목록, config SHA, val 행 삭제 0건).
- **동결 확인:** 두 단계 모두 학습 전후 trunk와 policy head의 state SHA(`frozen_state_sha256`)가 같아야 한다. 후보 B는
  그 값이 B0 N3 best.pt에서 계산한 값과 같아야 한다. 저장한 모델의 policy logits는 B0 N3와 비트 단위로 같다.
- **모델 만들기:** `ModelConfig(channels=C, blocks=B, value_channels=8, value_hidden=128)`(키워드 인자, 리뷰 m1)로
  만들고, trunk와 policy head는 B0 / H3 체크포인트에서 strict하게 읽는다(value head 키만 빼고 나머지 키는 모두 있어야
  한다).
- **value head 초기화 (리뷰 M2):** 모델의 기본 초기화 규칙을 그대로 따르되, 난수는 전용 생성기에서 뽑는다.
  - 모양이 같은 층(BatchNorm, 두 Linear의 weight와 bias)은 `torch.Generator().manual_seed(20261012)` 하나에서 정해진
    순서로 뽑는다. 두 팔에서 비트 단위로 같다.
  - 첫 1×1 합성곱(`[8, C, 1, 1]`)은 별도 생성기 `manual_seed(20261013)`에서 같은 규칙(Kaiming normal, fan_out)으로
    뽑는다. fan_out이 8로 같아서 분포는 같고, 모양만 다르다.
  - 학습 전에 공통 층 매개변수의 SHA가 두 팔에서 같은지 검사하고 기록한다.
  - 해석은 "같은 head 초기값과 학습 조건에서 두 동결 trunk의 비교"로 한정한다.
- **CPU 스레드:** 학습, 평가, verify 모두 `torch.set_num_threads(4)`로 고정한다. B0에서 스레드 수에 따라 float 끝자리가
  달라 verify가 실패한 것을 막는다(B0 결과 §1.1).
- **재개:** snapshot은 CPU로 읽는다(B0와 같은 이유: CPU RNG 상태). ①은 길지 않지만(§6) 재개 경로는 둔다. ②는
  `train_value`에 재개가 없어서, 중단되면 그 팔의 ②를 처음부터 다시 돈다.
- **GPU 비결정성:** 다시 학습해도 비트까지 같을 필요는 없다. verify는 run 폴더의 평가 기록과 모델 SHA에서 판정을 다시
  계산한다(학습을 다시 하지 않는다).

### 3.2 ① H6 단계

- 설정은 `configs/hybrid/h6_value_head.yaml` 그대로다(batch 1,024, 3 epoch = 7,860 step, lr 1e-3, warmup 500,
  `min_lr_ratio` 0.05, D4, eval_every 2,000). 캐시와 보고서만 v3다(`value_cache_v3`, `docs/h6/h6_1_report_v3.json`,
  H6-2a′와 같음). test 분할은 읽지 않는다.
- best는 val weighted MSE가 가장 낮은 평가 step이다(H6-2a′와 같은 규칙).
- 결과 기록: val weighted MSE, sign 정확도, kind별(proof ±, outcome ±) 지표(`evaluate`). 참고값은 H6 v3(`a0fcccc4…`).
- **서술용 H6 cross-eval (리뷰 M3):** new_loss / old_loss 구분에는 H6 v2 캐시도 필요하다. `scripts/h6_cross_eval.py`의
  `load_set`과 `subsets`를 쓰되 **val만** 넘긴다(기존 도구의 기본값은 val과 testA). prepare가 v2와 v3 val 캐시
  (`verify_hash=True`)와 양쪽 `val_games.json`의 SHA를 확인한다. v2 val 캐시가 없으면 cross-eval만 `SKIPPED`로 적고 나머지는
  그대로 진행한다(판정에 쓰지 않으므로). 도구는 test 분할 파일을 열지 않으며, 열려고 하면 실패하는 회귀 시험을 둔다.

### 3.3 ② 자가대국 단계

- parent는 같은 팔의 ① best다. `c1_value.json` 그대로(3 epoch, lr 2e-4, 평가 10회, replay guard 1.05). guard는
  `train_value`대로 106,059행 replay val에서 parent를 다시 평가해 정한다.
- `NO_CANDIDATE`(guard를 통과한 평가가 없음)이면 그 팔은 `NO_CANDIDATE`로 기록한다.
- 결과 기록: VALUE-DIAG-1 `model_metrics`(cycle val, replay val의 raw와 보정, 포화율), 참고값은 C5(`4e28a62a…`),
  LS10000(`849ec47c…`), h8x128(`ae31c4b3…`)을 같은 자료에서 잰 값.

## 4. 판정 (미리 고정)

주 지표는 ②의 결과 모델에서 잰 **raw cycle val weighted MSE**(엔진 대국 분포, 8,491행)와 **raw replay val weighted
MSE**(H6 라벨 분포, 106,059행) 두 개다. VALUE-DIAG-1 `model_metrics`의 `raw` 값이며, `calibrated` 값은 서술용이다
(리뷰 m2). 비교는 후보 B 대 대조군 A의 비율 r = MSE_B / MSE_A로 한다(낮을수록 좋음). r은 반올림 전 값으로 계산하고,
NaN, 무한대, 분모 0은 `STOP_RUNTIME`이다.

| 상황 | 판정 | 다음 |
|---|---|---|
| A 또는 B가 학습 실패(`STOP_RUNTIME`, 동결 확인 실패, val 행 삭제) | `STOP_RUNTIME` | 원인 확인 뒤 재실행 여부 사용자 결정 |
| B가 `NO_CANDIDATE` | `FAIL` | B1 실패. 공동 학습(B4 방식)을 따로 검토 |
| A만 `NO_CANDIDATE` | B를 ①결과의 A와 비교하지 않고 `PASS_NO_CONTROL`로 기록, 사용자 결정 | |
| 두 지표 모두 r ≤ 1.00 | `PASS` | B2 계약 초안 |
| 한 지표는 r ≤ 1.00, 다른 지표는 1.00 < r ≤ 1.05 | `MIXED` | 사용자 결정 (B2로 갈지) |
| 그 밖(어느 한 지표라도 r > 1.05, 또는 두 지표 모두 r > 1.00) | `FAIL` | B1 실패 |

- 1.05는 기존 replay guard와 같은 폭이다. 통계 검정은 하지 않는다. **이 문턱은 B2·B3에 비용을 들일지 정하는 운영
  기준이며, 통계적 우월성의 근거가 아니다(리뷰 m3).**
  - cycle val은 8,491행이지만 같은 대국의 국면이 여럿 들어 있어 독립 표본 수는 그보다 훨씬 적다.
  - 두 팔 모두 한 번씩만 학습하므로 학습 seed 흔들림도 재지 못한다.
  - 그래서 r = 0.9999와 1.0001은 사실상 같은 결과다. 결과 문서는 r 값을 그대로 적고, 1.00 근처(±0.01)의 PASS나 FAIL은
    "차이 없음에 가까움"으로 서술한다. 판정 자체는 위 표대로 정한다.
- ①의 val 지표, H6 cross-eval, 참고 모델 값은 서술용이다. 판정에 쓰지 않는다.

## 5. 전술 문턱의 seed 민감도 (B0에서 넘어온 문제)

B0에서 seed만 바꾼 N0b(64×4)의 vcf 적중이 22로 H3(28)보다 6개 적었다. 그런데 N2는 vcf 27로 1개 차이로 STOP이 됐다.
계약 규칙대로 B0 판정은 바뀌지 않는다. 다음 중 하나를 고른다(§9 ④).

- (가) **B0 판정 그대로, B1은 N3만 (권고).** N3는 val, test, probe 모두 가장 좋다. N2를 살려도 B3 아레나 비용이 두 배가
  된다. 다음 계약부터 policy 전술 조건은 적중 수 대신 정답 질량(`correct_mass`)에 여유 폭을 둔 문턱으로 쓴다.
  - N2 체크포인트(`runs/h7r/BIGNET-B0-1/n2/e10/best.pt`)는 지우지 않고 보존한다. N2는 N3보다 val top-1이 0.476%p 낮지만
    trunk 연산량은 약 60%다. B2에서 N3가 예상보다 느리면, 같은 시간 대국에서 N2가 나을 수 있으므로 그때 별도 계약으로
    다시 검토한다(Codex 의견).
- (나) N2도 B1에 탐색용으로 넣는다(판정 없이 서술만). ② 학습 약 30분이 늘어난다.

## 6. 단계와 예상 시간 (RTX 5070)

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| prepare | 입력 신원: B0 N3와 H3 체크포인트·메타 SHA, H6 v3 train / val 캐시(`verify_hash=True`)와 보고서, H6 v2 val 캐시와 양쪽 `val_games.json`(cross-eval용, 없으면 SKIPPED), LS cond 10000 입력과 replay keep 목록(VALUE-HEAD-1 검사), 참고 모델 SHA, 동결 state SHA, value head 초기화 SHA | 수 분 |
| h6-a, h6-b | ① 두 팔 | A 약 6분(H6-2a′ 실측), B 약 20–30분(동결 trunk 순전파만 하므로 B0 학습 처리량의 약 3배로 추정) |
| sp-a, sp-b | ② 두 팔 | A 약 15분(VALUE-HEAD-1 실측 13분), B 약 40–60분 |
| judge | 참고 모델 지표, 판정 | 수 분 |

합계 약 1.5–2시간(추정). 첫 실행에서 h6-b의 처리량을 재고, 2배 넘게 차이 나면 결과 문서에 적는다.

## 7. 도구와 파일

- 새로 쓰는 파일(T-020 쓰기 범위): `scripts/bignet_b1.py`, `scripts/bignet_b1_run.sh`, `tests/test_bignet_b1.py`,
  `docs/agents/tasks/T-020-bignet-b1.md`, 계약 `docs/h7r/v9/BIGNET-B1-1/bignet-b1-contract.json`(write-contract).
- 기록: `docs/h7r/v9/BIGNET-B1-1/<stage>.json`과 `stage-logs/`(사용자가 러너로 커밋). 모델은 `runs/h7r/BIGNET-B1-1/`
  에만 둔다(RenjuNet 파생, 커밋하지 않음).
- 엔진 factory는 만들지 않는다. B2에서 큰 망용 versioned factory를 따로 만든다(계획 §4).

## 8. 하지 않는 것

- policy, trunk, 입력, 탐색은 바꾸지 않는다. 아레나와 런타임 측정은 하지 않는다.
- H6 test 분할(part A 포함)과 fresh probe는 열지 않는다(H6 최종 gate의 자료).
- 자가대국을 새로 하지 않는다. ②의 자료는 H3 + C5 엔진이 만든 것이라 N3에는 off-policy다. 이 한계는 B4에서 다룬다.

## 9. 결정이 필요한 항목

1. **두 단계 레시피(H6 → cond 10000)와 H3 8×128 대조군을 새로 학습하기** — 권고: 예. trunk 효과만 가르는 가장 싼 방법이다.
2. **판정: ② 모델의 raw cycle val과 raw replay val weighted MSE, 대조군 대비 r ≤ 1.00 PASS / 하나만 1.05 이내 MIXED /
   그 밖 FAIL, 운영 기준으로만 해석** — 권고: 이대로.
3. **시드를 레시피 값(20261012, 20261025)으로 두 팔에 같게, value head는 전용 생성기로 공통 층을 비트 단위로 같게
   초기화** — 권고: 예.
4. **전술 문턱 문제(§5)** — 권고: (가) B0 판정 그대로, B1은 N3만, 다음 계약부터 정답 질량 기준.
5. **B1은 오프라인만, PASS면 B2 계약 초안** — 권고: 예.

### 9.1 승인 (2026-12-22 00:15 KST, 사용자 결정 카드 "권고대로 승인, 병합 후 구현")

① 두 단계 레시피와 H3 8×128 대조군 재학습, ② raw cycle / replay val weighted MSE 비율로 PASS / MIXED / FAIL(운영 기준),
③ 레시피 시드와 전용 생성기 초기화, ④ (가) B0 판정 그대로 N3만, N2 체크포인트 보존, ⑤ 오프라인만, PASS면 B2 초안.
다음은 T-020 도구 구현이다.

## 10. 검토 기록

- v1 `6af2196`: 초안.
- v1 Codex 설계 리뷰 (2026-12-21): BLOCK, Major 3 / Minor 3.
  - M1 ①과 ②의 val이 다름(106,274 대 106,059) → §2 표, 단계 사이 비교는 106,059행.
  - M2 같은 시드로도 head 초기값이 다름 → §3.1 전용 생성기 초기화와 사전 검사.
  - M3 cross-eval에 v2 캐시가 필요하고 기존 도구는 testA도 읽음 → val만, prepare에 v2 신원, SKIPPED 규칙, test 접근 시험.
  - m1 ModelConfig 키워드 인자, m2 raw 지표와 NaN 처리, m3 운영 기준 명시.
  - §9 권고: ① 찬성, ② ③ 조건부 찬성(반영), ④ (가) 찬성, ⑤ 찬성. N2 보존 의견 → §5.
- v2 `7c26de0` Codex 재검토 (2026-12-21): **PASS.** 검증 행 수(106,274 / 215 / 106,059 / 8,491)와 초기화 방식(공통 층
  SHA 두 팔 같음, `9e838bb1…`)을 CPU에서 재현. §9 다섯 항목 모두 권고안에 찬성. 구현 참고: BatchNorm은 기본값(weight 1,
  bias 0)이므로 전용 생성기는 두 Linear 층에만 쓰면 된다.
