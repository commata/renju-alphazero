# BIGNET-B0-1: 큰 trunk의 RenjuNet policy 지도학습 오프라인 판정 (계약 초안 v1)

- 상태: **초안 v1 (미승인).** 계획: `docs/h7r/v9/V9-BIGNET-PLAN.md` v2 (§7 결정 5개 승인 2026-12-17, PR 37 `91d0e40`).
  이 초안은 계획의 B0-s와 B0이다. 계획과 이 초안이 다르면 이 초안(승인 뒤 계약)이 우선한다.
- 과제 파일(구현 때): `docs/agents/tasks/T-019-bignet-b0.md`. 도구는 Codex 코드 리뷰 뒤 `write-contract`로 계약 JSON을
  고정하고, 단계마다 사용자 실행 승인을 받는다.
- 범위: GPU 지도학습과 오프라인 평가만 한다. 자가대국, 아레나, 런타임, factory는 하지 않는다(§8).

---

## 0. 한 줄 요약

H3와 같은 RenjuNet 자료, 분할, 학습 설정으로 trunk만 키운 policy 망 셋(96×6, 128×6, 128×10)을 학습한다. RenjuNet val
top-1이 H3보다 몇 %p 오르는지로 GO / MARGINAL / STOP을 판정하고, 진출 후보에만 test를 한 번 평가한다.

## 1. 질문과 해석

- **질문:** 같은 자료와 같은 지도학습 레시피에서 trunk를 키우면 RenjuNet 착수 예측(top-1)이 뚜렷이 좋아지는가?
- **해석 규칙(미리 고정):**
  - GO 후보가 있으면 B1(그 trunk에 value head 학습)로 간다. B1은 별도 계약이다.
  - MARGINAL만 있으면 사용자가 정한다(§6.3의 보조 지표를 함께 본다).
  - 모두 STOP이면 "지금 RenjuNet 자료와 고정 지도학습 레시피에서는 trunk를 키워도 policy 정확도가 충분히 오르지 않았다"로
    기록하고 이 레시피의 확대 실험을 보류한다. 용량 가설 자체의 기각이 아니다(계획 §3.2).
  - 어떤 결과도 모델 채택이 아니다. 오프라인 지표만으로는 아무것도 엔진에 넣지 않는다.

## 2. 고정하는 것

| 항목 | 값 | 근거 |
|---|---|---|
| 자료 | H3 cache (H2 출력 `228f14b2…`), train / val / test cache SHA는 `docs/mcts-v8-results/h3_best.json`의 값 | H3와 같은 자료 |
| 학습기 | `src/hybrid/h3_train.py`의 `Trainer`를 **수정 없이** import (PINNED 파일) | H3와 같은 코드 |
| 학습 설정 | `configs/hybrid/h3_policy_64x4.yaml`에서 `channels`, `blocks`, `out_dir`만 바꾼다: batch 1,024, 10 epoch(31,030 step), lr 0.002, wd 1e-4, warmup 1,000, min lr 0.02, D4 증강, fp32, eval 3,000 step마다, seed 20261003 | H3와 같은 레시피와 같은 표본 순서 |
| 선택 | `Trainer`의 val 선택 그대로(top-1, 동률은 낮은 CE) | H3와 같음 |
| value head | 학습하지 않는다(`value_trained: false`) | B1의 일 |
| 기준값 | H3 val top-1 52.411323%, test top-1 52.044146%, 마지막 4,030 step +0.0613%p, must_block 40/40, immediate_win 38/40, vcf 28/40 (`h3_best.json`, `h3_gate.json`, `h3_metrics.jsonl`) | Codex 재검토 |

### 2.1 후보

| 이름 | 채널 × 블록 | 연산량 (64×4 대비, 추정) | 예상 학습 시간 (H3 48분 × 연산량) |
|---|---|---:|---:|
| N0b | 64 × 4, **seed만 다름** | 1× | 약 0.8시간 |
| N1 | 96 × 6 | 약 3.4× | 약 2.7시간 |
| N2 | 128 × 6 | 6× | 약 4.8시간 |
| N3 | 128 × 10 | 10× | 약 8시간 |

- **N0b(seed 기준선)를 새로 넣는다.** H3는 seed 하나로만 학습됐다. 같은 레시피를 다른 seed로 한 번 더 돌려 seed에 따른
  val top-1 흔들림을 잰다(약 48분). GO / MARGINAL 경계(+1%p, +2%p)가 seed 잡음보다 충분히 큰지 확인하는 용도이고, 판정
  구간은 바꾸지 않는다(서술용). seed는 계약 고정 때 registry 충돌 검사로 배정한다.

## 3. 단계

| 단계 | 하는 일 | 걸리는 시간 (추정) |
|---|---|---|
| prepare | 계약, 소스 SHA, cache manifest와 SHA가 H3와 같은지, H3 기준값을 기록에서 다시 읽기, CUDA와 GPU 이름 | 1분 이내 |
| smoke (B0-s) | 후보 셋 각각 300 step: 구간 samples/s, 최대 VRAM(`torch.cuda.max_memory_allocated`), batch 1,024 가능 여부. 결과로 §3.2의 메모리 대비를 정하고 시간 추정을 갱신 | 30분 이내 |
| train-n0b, train-n1, train-n2, train-n3 | 10 epoch 학습. `Trainer` snapshot으로 재개 가능 | 합 약 16.3시간 |
| select | 후보마다 val 지표와 전술 probe(§4), 수렴 판정(§3.1), 개선 구간(§6.1) | 10분 이내 |
| extend (조건부) | §3.1에 따라 미수렴 후보만 | 후보에 따라 다름 |
| test | 진출 후보만 test 한 번 | 10분 이내 |
| judge | 최종 판정(§6) | – |

### 3.1 수렴과 연장

- 수렴 지표: 마지막 4,030 step(eval step 27,000 → 31,030)의 val top-1 변화량. H3는 +0.0613%p였다. train loss와 val CE의
  같은 구간 변화도 기록한다.
- **미수렴:** 이 변화량이 **+0.30%p 이상**인 후보.
- **연장 방법:** `h3_train`은 전체 epoch로 cosine 학습률 스케줄을 잡고, epoch가 바뀐 재개를 거부한다(PINNED 파일이라 고치지
  않는다). 그래서 연장은 이어서 학습하지 않고, **같은 seed와 같은 설정에 epoch만 15로 바꾼 새 학습을 처음부터** 돈다.
  10 epoch 결과는 그대로 보존하고 판정에 쓰며, 15 epoch 결과는 "같은 학습량 비교와 다른 학습량"으로 따로 보고한다.
- 연장 결과가 그 후보의 판정 구간을 올리면(예: MARGINAL → GO) 그 후보는 "연장 GO"로 표시한다. 진출 여부는 §6.2의 규칙을
  연장 결과에도 같게 적용하고, 사용자가 정한다(사전 등록한 자동 승격은 하지 않는다).
- 연장 비용: 후보의 10 epoch 시간 × 1.5.

### 3.2 메모리 대비

- smoke에서 batch 1,024가 VRAM에 들어가면 그대로 간다.
- 들어가지 않으면 그 후보만 batch 512, lr 0.001(선형 축소)로 학습하고, 이것을 레시피 편차로 기록한다. `h3_train`에는
  gradient accumulation이 없고 PINNED라 더하지 않는다. BatchNorm 통계도 batch 크기를 따라 달라진다.
- bf16(`amp_bf16`)은 쓰지 않는다(H3가 fp32).

## 4. 평가

- **후보 선택 전(select):** val 지표(`Trainer`가 고른 `best.pt`의 top-1, top-3, top-5, CE, ply 구간별)와 전술 probe
  (`tests/fixtures/stage7_probes_v1.json`의 policy 항목 must_block, immediate_win, vcf, avoid; raw policy, mask, 탐색 없음. value 항목 forced_loss는 value를 학습하지 않으므로 보지 않는다).
  test는 보지 않는다.
- **진출 확정 뒤(test):** 진출 후보와 기준인 H3의 기록값(52.044146%)만 비교한다.
- 기존 `scripts/eval_h3_gate.py`는 test와 probe를 함께 돌리므로 쓰지 않는다. 새 도구가 `h3_train.evaluate`와
  `training.probes.evaluate_probes`를 따로 부른다.
- 모든 비교는 반올림 전 값으로 한다.

## 5. 산출물

- 모델과 로그: `runs/h7r/BIGNET-B0-1/<후보>/` (RenjuNet 파생, 커밋하지 않는다).
- 기록: `docs/h7r/v9/BIGNET-B0-1/<단계>.json`. 지표, SHA, 설정, 시간 같은 집계값만 담는다.

## 6. 판정

### 6.1 후보별 개선 구간

Δ = 후보 val top-1 − 52.411323%(H3).

| 구간 | 조건 |
|---|---|
| GO | Δ ≥ 2.0%p |
| MARGINAL | 1.0%p ≤ Δ < 2.0%p |
| STOP | Δ < 1.0%p |

- **전술 조건:** must_block 40/40, immediate_win ≥ 38/40, vcf ≥ 28/40. 하나라도 못 미치면 그 후보는 Δ와 상관없이 STOP이다.
- 운영 기준이고 통계로 검증된 문턱이 아니다(계획 §3.2).

### 6.2 진출

- GO 후보 중 가장 작은 망(연산량 기준)을 진출시킨다.
- 가장 Δ가 큰 GO 후보가 가장 작은 GO 후보보다 val top-1이 1.0%p 이상 높으면 둘 다 진출시킨다(최대 둘). 두 후보가 나중에
  아레나에 가면 그 계약에서 Holm을 미리 넣는다.
- **test 확인:** 진출 후보의 test top-1 − 52.044146%가 1.0%p 미만이면 그 후보를 MARGINAL로 낮춘다. 낮아진 후보 대신 탈락한
  후보를 다시 고르지 않는다.
- N0b는 판정 대상이 아니다(seed 기준선).

### 6.3 MARGINAL일 때 함께 볼 지표 (서술용)

val CE 변화, ply 구간별 top-1, 전술 probe 정답 확률 질량, 학습 곡선(수렴 여부), N0b와 H3의 차이(seed 잡음).

### 6.4 판정 표

| 결과 | judge 판정 | 다음 |
|---|---|---|
| 진출 후보 1–2개 (test 확인 통과) | `GO` | B1 계약 초안 |
| GO 없음, MARGINAL 있음 (test로 낮아진 경우 포함) | `MARGINAL` | 사용자 결정 |
| 모두 STOP | `STOP` | 이 레시피의 확대 실험 보류, 결과 문서 |
| cache SHA 불일치, 학습 오류, NaN | `STOP_RUNTIME` | 원인 기록, 판정 없음 |

## 7. 도구 (T-019 예정)

- `scripts/bignet_b0.py`: prepare, smoke, train-&lt;후보&gt;, select, extend, test, judge, verify, write-contract. 학습은
  `h3_train.Trainer`를 import해서 부르고 config 객체만 만든다.
- `scripts/bignet_b0_run.sh`: 데스크톱 러너(기존 러너와 같은 기록 커밋 방식).
- `tests/test_bignet_b0.py`: GPU 없이 도는 부분(계약, 구간 경계, 진출 규칙, test 강등, 연장 판정, 기록 재검산).
- 새 seed registry는 N0b seed 하나뿐이라 `bignet_b0.py` 안에 두고 기존 registry와 충돌 검사를 한다.
- RenjuNet cache가 없는 클라우드에서는 학습과 평가를 돌릴 수 없다. 도구 시험은 작은 가짜 cache로 한다.

## 8. 이 계약이 하지 않는 것

- value head 학습(B1), 런타임 측정(B2), 아레나(B3).
- 새 factory, AGENTS.md 변경. 학습한 모델은 엔진 경로 어디에도 들어가지 않는다.
- `h3_train.py`, `eval_h3_gate.py` 수정.

## 9. 결정이 필요한 항목

1. **N0b(seed 기준선) 추가** — 권고: 예. 48분으로 경계값의 의미를 확인한다.
2. **미수렴 문턱 +0.30%p, 연장은 처음부터 15 epoch** — 권고: 예. H3의 마지막 구간(+0.06%p)보다 5배 큰 값이다.
3. **메모리 부족 시 batch 512, lr 0.001** — 권고: 예. smoke에서 필요 없으면 쓰지 않는다.
4. **전술 조건 must_block 40/40, immediate_win ≥ 38, vcf ≥ 28 (H3 이상)** — 권고: 예.
5. **진출 규칙(가장 작은 GO, 1%p 이상 차이면 둘)과 test 강등** — 권고: 예(계획 §3.2와 같음).

## 10. 검토 기록

(Codex 설계 리뷰 뒤 기록)
