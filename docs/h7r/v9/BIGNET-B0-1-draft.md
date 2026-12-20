# BIGNET-B0-1: 큰 trunk의 RenjuNet policy 지도학습 오프라인 판정 (계약 초안 v3)

- 상태: **초안 v3, §9 결정 5개 승인 (사용자 결정 카드 2026-12-21 02:40 KST, 모두 권고대로).** 계약 JSON과 단계 실행은 별도 승인. 계획: `docs/h7r/v9/V9-BIGNET-PLAN.md` v2 (§7 결정 5개 승인 2026-12-17, PR 37 `91d0e40`).
  이 초안은 계획의 B0-s와 B0이다. 계획과 이 초안이 다르면 이 초안(승인 뒤 계약)이 우선한다.
- v1 `d2676e4`, v2 `c8103f5`에 대한 Codex 설계 리뷰를 반영했다(§10).
- 과제 파일(구현 때): `docs/agents/tasks/T-019-bignet-b0.md`. 도구는 Codex 코드 리뷰 뒤 `write-contract`로 계약 JSON을
  고정하고, 단계마다 사용자 실행 승인을 받는다.
- 범위: GPU 지도학습과 오프라인 평가만 한다. 자가대국, 아레나, 런타임, factory는 하지 않는다(§8).

---

## 0. 한 줄 요약

H3와 같은 RenjuNet 자료, 분할, 학습 설정으로 trunk만 키운 policy 망 셋(96×6, 128×6, 128×10)을 학습한다. 10 epoch 학습의
RenjuNet val top-1이 H3보다 몇 %p 오르는지로 GO / MARGINAL / STOP을 판정하고, 진출 후보에만 test를 한 번 평가한다.

## 1. 질문과 해석

- **질문:** 같은 자료와 같은 지도학습 레시피에서 trunk를 키우면 RenjuNet 착수 예측(top-1)이 뚜렷이 좋아지는가?
- **해석 규칙(미리 고정):**
  - 주 판정(§6.4)은 10 epoch 결과로만 정한다. 15 epoch 연장 결과(§3.1)는 따로 기록하는 보조 판정이다.
  - 주 판정 GO면 B1(그 trunk에 value head 학습)로 간다. B1은 별도 계약이다.
  - MARGINAL만 있거나, 연장 결과만 GO면 사용자가 정한다(§6.3의 보조 지표를 함께 본다).
  - 모두 STOP이면 "지금 RenjuNet 자료와 고정 지도학습 레시피에서는 trunk를 키워도 policy 정확도가 충분히 오르지 않았다"로
    기록하고 이 레시피의 확대 실험을 보류한다. 용량 가설 자체의 기각이 아니다(계획 §3.2).
  - 어떤 결과도 모델 채택이 아니다. 오프라인 지표만으로는 아무것도 엔진에 넣지 않는다.

## 2. 고정하는 것

| 항목 | 값 | 근거 |
|---|---|---|
| 자료 | H3 cache (H2 출력 `228f14b2…`), train / val / test cache SHA는 `docs/mcts-v8-results/h3_best.json`의 값. 실제 텐서 SHA를 `load_cache(..., verify_hash=True)`로 검사한다(§3.4) | H3와 같은 자료 |
| 학습기 | `src/hybrid/h3_train.py`(PINNED, 수정하지 않는다)의 `Trainer`를 import한다. 새 도구의 하위 클래스는 재개(§3.3)와 평가 체크포인트 보존만 바꾸고, 학습 루프(`train`), 표본 순서, 증강, 스케줄, val 선택(`_validate`의 비교 규칙)은 그대로 쓴다 | H3와 같은 코드 경로 |
| 학습 설정 (batch 1,024) | `configs/hybrid/h3_policy_64x4.yaml`에서 `channels`, `blocks`, `out_dir`만 바꾼다: `batch_size` 1,024, `epochs` 10(31,030 step), `learning_rate` 0.002, `weight_decay` 1e-4, `warmup_steps` 1,000, `min_lr_ratio` 0.02(최저 학습률 0.00004), `augment_d4` true, fp32(`amp_bf16` false), `eval_every` 3,000, `checkpoint_every` 1,000, `log_every` 100, `seed` 20261003 | H3와 같은 레시피와 같은 표본 순서 |
| 결정성 설정 | 본 학습은 H3처럼 결정성 플래그를 켜지 않는다. 결정성 모드는 smoke의 재개 시험(§3.3)에서만 쓴다 | H3와 같은 조건 |
| 선택 | `Trainer`의 val 선택 그대로(top-1, 동률은 낮은 CE) | H3와 같음 |
| value head | 학습하지 않는다(`value_trained: false`) | B1의 일 |
| 기준값 | H3 val top-1 52.411323%, test top-1 52.044146%, step 27,000 → 31,030 변화 +0.0613%p, must_block 40/40, immediate_win 38/40, vcf 28/40 (`h3_best.json`, `h3_gate.json`, `h3_metrics.jsonl`) | Codex 재검토 |

### 2.1 후보

| 이름 | 채널 × 블록 | 연산량 (64×4 대비, 추정) | 10 epoch 예상 시간 (H3 48분 × 연산량) |
|---|---|---:|---:|
| N0b | 64 × 4, **seed만 다름** | 1× | 약 0.8시간 |
| N1 | 96 × 6 | 약 3.4× | 약 2.7시간 |
| N2 | 128 × 6 | 6× | 약 4.8시간 |
| N3 | 128 × 10 | 10× | 약 8시간 |

- **N0b(seed 기준선)를 넣는다.** H3는 seed 하나로만 학습됐다. 같은 레시피를 다른 seed로 한 번 더 돌린다(약 48분). seed는
  계약 고정 때 registry 충돌 검사로 배정한다.
- **N0b는 서술용 참고값이다.** H3와 N0b 두 관측으로는 seed 흔들림의 분포나 상한을 추정할 수 없고, 두 학습의 환경 차이
  (드라이버, GPU 비결정성)도 섞인다. 그래서 N0b − H3 차이는 기록만 하고, GO / MARGINAL 경계의 통계적 타당성을 보이는 근거로
  쓰지 않는다. 판정 구간도 바꾸지 않는다.

## 3. 단계

| 단계 | 하는 일 | 걸리는 시간 (추정) |
|---|---|---|
| prepare | 계약과 소스 SHA, cache manifest가 H3와 같은지, train / val / test 텐서 SHA(`verify_hash=True`), H3 기준값을 기록에서 다시 읽기, CUDA와 GPU 이름 | 수 분 |
| smoke (B0-s) | 후보 넷 각각 300 step(본 학습과 같은 스케줄): 구간 samples/s, 최대 VRAM(`torch.cuda.max_memory_allocated`), batch 1,024 가능 여부(§3.2). CUDA 중단·재개 시험(§3.3). 결과로 시간 추정을 갱신 | 약 45분 |
| train-n0b, train-n1, train-n2, train-n3 | 10 epoch 학습. 출력은 `<후보>/e10/`. §3.3의 재개 경로로만 재개 | 합 약 16.3시간 |
| select | 후보마다 val 지표와 전술 probe(§4), 수렴 판정(§3.1), 주 판정 구간(§6.1), 자동 진출 후보(§6.2) | 10분 이내 |
| extend-&lt;후보&gt; (조건부) | §3.1의 미수렴 후보만 15 epoch 새 학습. 출력은 `<후보>/e15/` | 후보에 따라 다름(§3.5) |
| choose (조건부) | 연장 결과로 진출 후보를 더하거나 바꿀지 사용자가 정한다(§6.2). 연장 결과가 구간을 올린 후보가 있을 때만 필요 | – |
| test | 진출 후보(최대 둘)만 test 한 번 | 10분 이내 |
| judge | 주 판정과 연장 보조 판정(§6) | – |

### 3.1 수렴과 연장

- **수렴 창:** 본 학습과 같은 epoch 비율의 두 eval 사이 val top-1 변화량. batch 1,024는 step 27,000 → 31,030, batch 512는
  step 54,000 → 62,070(§3.2). H3는 +0.0613%p였다. train loss와 val CE의 같은 구간 변화도 기록한다.
- **미수렴:** 이 변화량이 **+0.30%p 이상**인 후보.
- **연장 방법:** `h3_train`은 전체 epoch로 cosine 학습률 스케줄을 잡고, epoch가 바뀐 재개를 거부한다(PINNED라 고치지
  않는다). 그래서 연장은 이어서 학습하지 않고, **같은 seed, 같은 설정(그 후보가 batch 512였다면 512 설정)에 `epochs`만 15로
  바꾼 새 학습을 처음부터** 돈다. 10 epoch 출력(`e10/`)은 그대로 두고, 연장 출력은 `e15/`에 따로 둔다.
- **연장 보조 판정:** 15 epoch의 val top-1에 §6.1의 같은 구간과 전술 조건을 적용해 `EXT_GO`, `EXT_MARGINAL`, `EXT_STOP`으로
  기록한다. 주 판정 구간을 바꾸지 않는다. 15 epoch 학습에는 수렴 판정을 다시 하지 않는다(마지막 두 eval 변화량만 서술).
- **구간 상승:** 연장 보조 판정이 그 후보의 10 epoch 구간보다 높을 때만(STOP → EXT_MARGINAL, STOP → EXT_GO,
  MARGINAL → EXT_GO) "구간 상승"으로 표시한다. 구간 상승만으로 진출하지 않는다(§6.2의 choose).

### 3.2 메모리 대비

- smoke에서 batch 1,024가 VRAM에 들어가면 그대로 간다.
- 들어가지 않으면 그 후보만 아래 batch 512 설정으로 학습한다. epoch 비율을 맞춰 학습률, warmup, eval, 체크포인트 간격,
  수렴 창을 함께 바꾼다. `h3_train`에는 gradient accumulation이 없고 PINNED라 더하지 않는다.

  | 설정 | batch 1,024 | batch 512 |
  |---|---:|---:|
  | epoch당 step (`3,178,091 // batch`) | 3,103 | 6,207 |
  | 10 epoch / 15 epoch | 31,030 / 46,545 | 62,070 / 93,105 |
  | `learning_rate` | 0.002 | 0.001 |
  | 최저 학습률 (`min_lr_ratio` 0.02) | 0.00004 | 0.00002 |
  | `warmup_steps` | 1,000 | 2,000 |
  | `eval_every` | 3,000 | 6,000 |
  | `checkpoint_every` / `log_every` | 1,000 / 100 | 2,000 / 200 |
  | 수렴 창 | 27,000 → 31,030 | 54,000 → 62,070 |

- eval 간격을 두 배로 해서 batch 512 후보도 batch 1,024와 같은 수(11번)의 체크포인트에서 최적 모델을 고른다.
- batch 512 후보는 기록에 `recipe_deviation: batch_512`로 표시한다. 판정 구간은 같게 계산하지만, 이 후보가 진출 후보가
  되면 test 전에 사용자가 choose로 확인해야 한다(같은 레시피 비교가 아니므로).
- batch 512도 들어가지 않으면 그 후보는 `NOT_MEASURED(OOM)`이다. 판정에서 빠지고, 나머지 후보로 판정을 계속한다. judge
  기록과 결과 문서는 측정하지 못한 후보를 따로 밝히고, "모두 STOP"의 결론은 측정한 후보에만 적용한다.
- bf16(`amp_bf16`)은 쓰지 않는다(H3가 fp32).

### 3.3 재개 (CUDA)

- **문제:** `Trainer.resume`은 snapshot을 `map_location=self.device`로 읽는다. CUDA 학습에서는 CPU 난수 상태(`augment_rng`,
  `torch_rng`)도 CUDA로 옮겨져 `set_state` / `set_rng_state`가 "RNG state must be a torch.ByteTensor"로 실패할 가능성이
  높다(Codex가 클라우드에서 재현, 실제 CUDA에서는 미확인). `h3_train.py`는 PINNED라 고치지 않는다.
- **새 재개 경로:** 도구의 하위 클래스가 `resume`을 대신한다. snapshot을 `map_location='cpu'`로 읽고, `Trainer.resume`과 같은
  검사(형식, cache SHA, 학습에 중요한 설정 11개)를 한 뒤, 모델과 optimizer 상태는 `load_state_dict`로 장치에 올리고, 난수
  상태는 CPU 텐서 그대로 복원한다. 재개할 때도 train / val 텐서 SHA를 다시 검사한다(§3.4).
- **평가 체크포인트 보존:** 하위 클래스의 `_validate`는 원래 `_validate`를 부른 뒤 그 step의 모델을 `evals/step-<n>.pt`로
  저장한다. 선택 규칙은 바뀌지 않는다. 평가 수는 설정에서 계산해(`ceil(total_steps / eval_every)`) 기록과 대조한다: batch
  1,024 / 10 epoch 31,030 step 11개, batch 512 / 10 epoch 62,070 step 11개, batch 1,024 / 15 epoch 46,545 step 16개,
  batch 512 / 15 epoch 93,105 step 16개.
- **snapshot보다 앞선 기록 정리:** 중단이 snapshot 사이에 나면 `train.jsonl`, `metrics.jsonl`에 snapshot step보다 뒤의 줄이
  남는다. 재개 때 그 줄을 지우고(지운 줄은 `discarded-<시각>.jsonl`로 옮김), snapshot step보다 뒤의 `evals/` 파일도 같은
  곳으로 옮긴다. `best.json`의 step이 snapshot의 `best.step`과 다르면 `best.pt`와 `best.json`을 `evals/step-<best.step>.pt`와
  snapshot의 `best`로 되돌린다. 재개 기록에 snapshot step, 지운 줄 수, 되돌림 여부를 남긴다.
- **smoke 재개 시험 (필수):** N0b와 N3 설정 각각에서, 결정성 모드(`torch.use_deterministic_algorithms(True)`,
  `cudnn.benchmark` false, `CUBLAS_WORKSPACE_CONFIG=:4096:8`)로 본 학습과 같은 10 epoch 스케줄의 처음 300 step을 돈다.
  - **시험 전용 간격:** `log_every` 50, `eval_every` 150, `checkpoint_every` 150(셋 다 재개 검사의 중요 설정이 아니다).
    `train()`의 loss 집계(`loss_sum`, `loss_n`)는 지역 변수라 snapshot에 없으므로, 재시작 step 150이 집계 구간의 끝이
    되도록 맞춘다.
  - **시험 종료 경계:** `max_steps`는 쓰지 않는다(`Trainer`가 스케줄 길이까지 줄인다). 도구는 `Trainer`를 만든 뒤(스케줄이
    10 epoch 길이로 고정된 뒤) `total_steps`만 150 또는 300으로 낮춘다. smoke의 300 step 속도 측정도 같은 방식이다.
  - A: 한 프로세스에서 150 step(그 step에서 평가와 snapshot) 뒤 같은 프로세스에서 300 step까지.
  - A′: A를 한 번 더(결정성 확인).
  - B: 150 step에서 프로세스를 끝내고, 새 프로세스에서 새 재개 경로로 300 step까지.
  - 300 step에서 비교: 모델 가중치와 BN 통계, optimizer 상태, step마다 학습률, `train.jsonl`의 loss, `augment_rng`와
    `torch_rng` 상태, 고정 입력 256개에 대한 policy 출력. 표본 순서는 step만의 함수(`_order`)라 같은 step이면 같다.
  - **통과:** A = A′이고 B = A(모두 비트 단위). 허용 오차는 두지 않는다.
  - **실패하면**(A ≠ A′인 경우 포함) 본 학습에서 재개를 쓰지 않는다. 중단된 학습은 출력을 `aborted-<시각>/`로 옮기고
    처음부터 다시 돈다.

### 3.4 입력 신원

- prepare: manifest가 H3 기록과 같은지, 그리고 train / val / test 세 텐서를 `load_cache(..., verify_hash=True)`로 읽어 실제
  SHA가 manifest와 같은지 본다.
- 각 train과 extend의 시작과 재개: train / val을 `verify_hash=True`로 다시 검사한다. `Trainer`의 기본 읽기는 SHA를 검사하지
  않으므로 도구가 먼저 검사한다.
- test: test 텐서를 `verify_hash=True`로 읽는다.
- 하나라도 다르면 `STOP_RUNTIME`이다.

### 3.5 예상 GPU 시간

| 모델 | 10 epoch | 조건부 15 epoch 새 학습 |
|---|---:|---:|
| N0b | 0.8시간 | – (판정 대상 아님) |
| N1 | 2.7시간 | 4.05시간 |
| N2 | 4.8시간 | 7.2시간 |
| N3 | 8시간 | 12시간 |
| 합계 | 16.3시간 | 23.25시간 |

| 시나리오 | GPU 시간 |
|---|---:|
| 10 epoch 학습 + smoke | 약 17시간 |
| N3만 연장 | 약 29시간 |
| N2와 N3 연장 | 약 36시간 |
| 세 후보 모두 연장 | 약 40시간 |

- 평가와 부대 시간은 별도다. batch 512 후보는 더 느릴 수 있다. smoke의 측정값으로 이 표를 갱신해 smoke 기록에 남긴다.

## 4. 평가

- **후보 선택 전(select):** val 지표(`Trainer`가 고른 `best.pt`의 top-1, top-3, top-5, CE, ply 구간별)와 전술 probe
  (`tests/fixtures/stage7_probes_v1.json`의 policy 항목 must_block, immediate_win, vcf, avoid; raw policy, mask, 탐색 없음.
  value 항목 forced_loss는 value를 학습하지 않으므로 보지 않는다). test는 보지 않는다.
- **진출 확정 뒤(test):** 진출 후보와 기준인 H3의 기록값(52.044146%)만 비교한다.
- 기존 `scripts/eval_h3_gate.py`는 test와 probe를 함께 돌리므로 쓰지 않는다. 새 도구가 `h3_train.evaluate`와
  `training.probes.evaluate_probes`를 따로 부른다.
- select는 `best.pt`가 `evals/step-<best.step>.pt`와 같은지 확인한다.
- 모든 비교는 반올림 전 값으로 한다.

## 5. 산출물

- 모델과 로그: `runs/h7r/BIGNET-B0-1/<후보>/e10/`, `runs/h7r/BIGNET-B0-1/<후보>/e15/` (RenjuNet 파생, 커밋하지 않는다).
- 기록: `docs/h7r/v9/BIGNET-B0-1/<단계>.json`. 지표, SHA, 설정, 시간, 재개 이력 같은 집계값만 담는다.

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
- 10 epoch 결과에 적용한 것이 주 구간이고, 15 epoch 결과에 적용한 것이 연장 보조 구간(`EXT_*`)이다.

### 6.2 진출

- **자동 진출(10 epoch만):** 10 epoch GO 후보 중 가장 작은 망(연산량 기준)을 진출시킨다. 가장 Δ가 큰 GO 후보가 가장 작은 GO
  후보보다 val top-1이 1.0%p 이상 높으면 둘 다 진출시킨다. 두 후보가 나중에 아레나에 가면 그 계약에서 Holm을 미리 넣는다.
- **choose(사용자 결정, test 전):** 다음 중 하나라도 있으면 test는 choose 기록 없이 돌지 않는다.
  - 연장 결과가 구간 상승한 후보가 있다.
  - 자동 진출 후보에 batch 512 후보(`recipe_deviation`)가 있다.

  choose는 사용자가 `bignet_b0.py choose`로 실행해 기록한다. 연장 후보는 `<후보>-e15`로 구별한다. test 진출은 **최대
  둘**이고, 주 판정을 지키기 위해 다음 규칙을 따른다.
  - 10 epoch 자동 진출 후보가 있으면 **한 자리는 반드시 10 epoch 후보**다. 연장 후보는 남은 자리에 더하거나 두 번째 자동
    진출 후보와 바꿀 수만 있다.
  - batch 512 후보는 사용자가 진출을 확인하거나 뺄 수 있다. 빼면 그 자리는 다음 10 epoch GO 후보(연산량이 작은 순)에 간다.
  - 사용자가 10 epoch GO 후보를 모두 빼면(512 후보 제외로 남은 GO 후보가 없는 경우 포함) choose 기록에
    `NO_PRIMARY_SELECTION`을 남기고, 주 판정은 §6.4의 그 행을 따른다.
- **test 확인:** 진출 후보의 test top-1 − 52.044146%가 1.0%p 미만이면 그 후보를 한 구간 낮춘다(GO → MARGINAL,
  EXT_GO → EXT_MARGINAL). 낮아진 후보 대신 탈락한 후보를 다시 고르지 않는다.
- N0b는 판정 대상이 아니다(seed 기준선, 서술용).

### 6.3 MARGINAL일 때 함께 볼 지표 (서술용)

val CE 변화, ply 구간별 top-1, 전술 probe 정답 확률 질량, 학습 곡선(수렴 여부), 연장 결과, N0b와 H3의 차이(서술용 참고값,
§2.1).

### 6.4 판정 표

주 판정(10 epoch 결과와 그 test 확인만 사용):

| 결과 | judge 주 판정 | 다음 |
|---|---|---|
| 10 epoch 진출 후보 1–2개가 test 확인 통과 | `GO` | B1 계약 초안 |
| test를 통과한 10 epoch 진출 GO 후보가 없고, MARGINAL이 있음 (test로 낮아진 경우 포함. 진출하지 못한 후보의 10 epoch GO 기록은 주 판정에 쓰지 않는다) | `MARGINAL` | 사용자 결정 |
| 10 epoch GO 후보가 있었으나 choose에서 모두 빠짐 | `NO_PRIMARY_SELECTION` | 사용자 결정(연장 보조 판정을 함께 봄) |
| 측정한 10 epoch 후보 모두 STOP | `STOP` | 연장 결과를 보고 사용자 결정, 없으면 이 레시피의 확대 실험 보류와 결과 문서 |
| N1, N2, N3 모두 NOT_MEASURED(OOM) | `NOT_MEASURED` | STOP 결론을 내리지 않는다. 원인 기록 |
| prepare 신원 불일치, 재개 불가 상태의 학습 오류, NaN 등으로 판정할 후보가 없음 | `STOP_RUNTIME` | 원인 기록, 판정 없음 |

연장 보조 판정(choose로 진출한 연장 후보가 있을 때만): 그 후보의 `EXT_GO` / `EXT_MARGINAL` / `EXT_STOP`(test 확인 뒤)을 주
판정과 따로 기록한다. 주 판정이 GO가 아니고 연장 보조 판정만 `EXT_GO`면 B1로 갈지는 사용자가 정한다.

## 7. 도구 (T-019 예정)

- `scripts/bignet_b0.py`: prepare, smoke, train-&lt;후보&gt;, select, extend-&lt;후보&gt;, choose, test, judge, verify,
  write-contract. 학습은 `h3_train.Trainer`의 하위 클래스(§3.3의 재개와 평가 체크포인트만 바꿈)로 하고 config 객체만 만든다.
- `scripts/bignet_b0_run.sh`: 데스크톱 러너(기존 러너와 같은 기록 커밋 방식). select 뒤 연장이 필요하면 extend를 돌고,
  choose가 필요하면 test 전에 멈춘다.
- `tests/test_bignet_b0.py`: GPU 없이 도는 부분(계약, 구간 경계, batch 512 설정 표, 진출 규칙, choose 필요 조건, test 강등,
  연장 보조 판정, 재개 때 기록 정리와 best 되돌림, CPU에서의 재개 A/B 비교, 기록 재검산).
- 새 seed registry는 N0b seed 하나뿐이라 `bignet_b0.py` 안에 두고 기존 registry와 충돌 검사를 한다.
- RenjuNet cache가 없는 클라우드에서는 학습과 평가를 돌릴 수 없다. 도구 시험은 작은 가짜 cache로 한다.

## 8. 이 계약이 하지 않는 것

- value head 학습(B1), 런타임 측정(B2), 아레나(B3).
- 새 factory, AGENTS.md 변경. 학습한 모델은 엔진 경로 어디에도 들어가지 않는다.
- `h3_train.py`, `h3_cache.py`, `eval_h3_gate.py` 수정.

## 9. 결정이 필요한 항목

1. **N0b(seed 기준선) 추가, 서술용** — 권고: 예. 48분이다. 경계값의 통계적 근거로는 쓰지 않는다.
2. **미수렴 문턱 +0.30%p, 연장은 처음부터 15 epoch, 연장은 보조 판정(EXT_*)으로만** — 권고: 예. H3의 마지막 구간
   (+0.06%p)보다 5배 큰 값이다.
3. **메모리 부족 시 batch 512 설정 표(§3.2), 512도 안 되면 NOT_MEASURED, 512 후보 진출은 choose로 확인** — 권고: 예.
   smoke에서 필요 없으면 쓰지 않는다.
4. **전술 조건 must_block 40/40, immediate_win ≥ 38, vcf ≥ 28 (H3 이상)** — 권고: 예.
5. **진출 규칙(가장 작은 GO, 1%p 이상 차이면 둘), 연장 후보는 choose로만(10 epoch 후보 한 자리 보장), test 진출 최대 둘, test 강등** — 권고: 예.

## 10. 검토 기록

- v1 `d2676e4` Codex 설계 리뷰 (2026-12-20): **BLOCK**, Major 3, Minor 3. v2에서 반영:
  - M1 batch 512 경로의 수렴 창: §3.1, §3.2에 batch별 설정 표(lr 0.001, warmup 2,000, eval 6,000, 수렴 창 54,000 →
    62,070), 512도 OOM이면 NOT_MEASURED, 512 후보 진출은 choose로 확인.
  - M2 CUDA 재개: §3.3에 CPU로 읽는 새 재개 경로(PINNED 파일은 그대로), 앞선 기록 정리와 best 되돌림, smoke의 결정성 모드
    A / A′ / B 시험(실패하면 재개 금지).
  - M3 연장 판정: 주 판정은 10 epoch만, 연장은 `EXT_*` 보조 판정, 구간 상승만 표시, 진출 추가나 교체는 test 전 choose,
    진출 최대 둘, `e10/`과 `e15/` 분리(§3.1, §6.2, §6.4).
  - m1 N0b는 서술용 참고값(§2.1). m2 `verify_hash=True` 검사 시점(§3.4). m3 `min_lr_ratio` 0.02 표기(§2, §3.2).
  - 시간 표를 Codex 계산으로 바꿈(§3.5).
- v2 `c8103f5` Codex 재검토 (2026-12-20): **BLOCK**, Major 2, Minor 2(앞선 6건은 PASS). v3에서 반영:
  - M1 재개 시험의 loss 집계 구간: §3.3에 시험 전용 간격(`log_every` 50, `eval_every` 150, `checkpoint_every` 150)과
    `max_steps` 대신 스케줄 고정 뒤 `total_steps`만 낮추는 종료 경계.
  - M2 choose 뒤 주 판정 누락: §6.2에 10 epoch 후보 한 자리 보장, 512 후보를 빼면 다음 GO 후보로, 모두 빼면
    `NO_PRIMARY_SELECTION`. §6.4에 그 행과 모든 확대 후보 OOM일 때 `NOT_MEASURED` 행.
  - m1 허용 오차 삭제: A ≠ A′이면 재개 금지(§3.3). m2 평가 체크포인트 수를 설정에서 계산(11 / 16개, §3.3).
- v3 `0c7106a` Codex 최종 재검토 (2026-12-20): **PASS**, Minor 1. §6.4 MARGINAL 행을 "test를 통과한 10 epoch 진출 GO 후보가
  없음"으로 고침(N1, N2 모두 GO, N1만 진출해 test 강등이면 `MARGINAL`). 구현 때 이 사례를 회귀 시험에 넣는다.
- 2026-12-21 02:40 KST 사용자 결정 카드: §9 결정 5개 모두 권고대로 승인, PR 38 병합 뒤 T-019 구현.
