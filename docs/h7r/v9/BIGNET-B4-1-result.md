# BIGNET-B4-1 결과: 큰 망 자가대국 1세대 (후보 V, PV)

- 계약: `docs/h7r/v9/BIGNET-B4-1/bignet-b4-contract.json`, 실험 SHA `85e0504c699e…`
- 초안: `docs/h7r/v9/BIGNET-B4-1-draft.md` (v2.1, §9 결정 9개 승인), 도구 T-023 (Antigravity 리뷰 PASS `c133ddd`)
- 실행: 데스크톱 main checkout(RTX 5070, 8 worker, WSL 20 GB), `bash scripts/bignet_b4_run.sh`, 2026-12-27 새벽(prepare 기록 02:49) –
  12-28 01:30 KST (약 23시간)
- 기록 커밋: prepare `3d33e79`, g0 `27709d6`, g7 `31991bb`, suites `c4760dc`, selfplay `18cc9c0`, labels `f91871c`,
  split `efe4732`, train-v `6853445`, train-pv `7dfc827`, r1 `dabf8b4`, arena-v `cd5da4a`, arena-pv `1ccb51a`, judge `3743e94`

## 0. 판정

**`GEN_NOT_STRONGER`.** 두 후보 모두 champion B보다 강하지 않다. 초안 §7에 따라 루프를 멈춘다(B4-2 없음).

| 후보 | 바꾼 것 | 개선 (점수 − 0.5) | 95% 구간 (2.5 / 97.5 백분위) | p | 분류 |
|---|---|---:|---|---:|---|
| V | value만 (B1 b에서 warm start) | −0.10%p | [−1.17, +0.94]%p | 0.586 | `NOT_ESTABLISHED` |
| PV | policy (+ V의 value) | **−1.83%p** | [−3.17, −0.48]%p | 0.996 | `WEAKER` |

- 구간의 양 끝은 bootstrap 2.5 / 97.5 백분위수다(양측 95%, 곧 각각 단측 97.5% 한계). 계약의 단측 α는 0.025이다.
  B3 결과 문서의 "단측 95% 하한"도 같은 2.5 백분위수다(그 문서는 고정 파일이라 여기에만 적는다).
  `WEAKER`는 초안이 미리 정한 서술용 표시이며 Holm을 거친 약화 확증이 아니다.
- Holm (0.0125 / 0.025, 가족 2): 어느 후보도 통과하지 못했다. 둘 다 `WEAKER`인 경우가 아니므로 `GEN_WEAKER` 표시는 없다.
- 두 아레나 모두 fast7g(각 후보의 r1 `R1_PASS`), suite마다 600쌍(1,200쌍 = 2,400판), 반칙 0, R3 fast5 재생 suite마다 20판 모두 같음.

## 1. 실행과 검증

- 13개 기록 모두 `bignet_b4.py verify --stage <s> --records-only`로 다시 확인했다(클라우드, `3743e94`): 모두 기록된 판정과 같다.
- 메모리: 모든 대국 단계의 MemTotal 약 19.5 GiB(20,481,904 KiB, 문턱 18 GiB 통과). 진행 줄의 worker RSS는 약 1.3 GB로 일정했고,
  MemAvailable 약 11 GB, swap 0이었다. B3에서 본 메모리 고갈은 나타나지 않았다.
- arena-v의 b4-a는 1,142판에서 한 번 멈춘 뒤 이어서 두었다(커밋된 로그는 재개 실행분: `1200 games (1142 done)`). 멈춘 까닭은
  사용자가 실행 중에 PC를 끈 것이다(사용자 확인, 2026-12-28). 멈춘 실행은 기록을 남기지 않는다(초안 §8.1). 재개는 서명으로 이어 붙였고 verify가 전체 2,400판을 확인한다.

## 2. 게이트와 실행판

| 단계 | 결과 |
|---|---|
| g0 | `G0_PASS`: 새 factory(fast6, 판 사이 캐시 비우기)가 B2 R1 원본 20판과 모든 수가 같다 |
| g7 | `G7_PASS`: champion B fast7g 60판이 B2 R1 fast6 원본과 모든 수가 같다 → 실행판 R = fast7g (키 `663f63d4…`) |
| r1 V | `R1_PASS` (fast5 3,025초 / fast7g 882초, 60판씩) |
| r1 PV | `R1_PASS` (fast5 3,335초 / fast7g 1,118초) |

- 속도(서술): g7 판당 중앙값 45.3초(B2 fast6 원본 65.8초, 다른 날 측정). 자가대국 착수 평균 1.73초(B2 measure fast6 3.41초).
  자가대국 3,300판 8.1시간(약 404판/시간), 아레나 1,200판 약 2.6시간. 큰 망에서도 fast7g는 fast6의 약 1.5–2배였다
  (실행 전 추정 1.2–1.3배는 틀렸다).

## 3. 자가대국과 자료

| 항목 | 학습 run 8841 | 검증 run 8842 |
|---|---:|---:|
| 판 | 3,000 | 300 |
| 결과 (흑 / 백 / 무) | 1,827 / 1,053 / 120 | 174 / 109 / 17 |
| 평균 길이 | 43.9수 | 45.4수 |

- labels: 3,256판 사용(probe 44판 제외). value 행 127,066, policy 행 83,665.
- split: value train 113,687 / val 6,876. policy 검증 행 중 B4 학습 국면과 같은 3,531행, RenjuNet 학습 국면과 같은 170행을
  마스크했다(검증 국면의 절반 가까이가 학습 run에도 나온다: 초반 국면 반복). replay val 유지 106,198행(76행 제외).
  학습기의 union 마스킹 탈락 0행.

## 4. 학습 (오프라인 지표, 서술)

**V (value, B1 stage 2 recipe, 669 step):**

| | parent (B1 b) | best (step 602) |
|---|---:|---:|
| objective | 0.3242 | 0.3225 |
| cycle val wmse | 0.1867 | 0.1833 (−1.8%) |
| replay val wmse | 0.4617 | 0.4616 (같음) |
| cycle val sign acc | 81.4% | 81.9% |

**PV (policy, POLICY-LOOP recipe + RenjuNet replay μ 0.5, teacher / guard N3, 294 step):**

| | parent (N3) | best (step 294) |
|---|---:|---:|
| cycle val CE | 1.906 | 1.699 |
| cycle val top-1 (target 최빈 수) | 54.9% | 57.6% |
| guard top-1 (RenjuNet val) | 55.09% | 54.67% (−0.41%p, 한도 2%p) |
| RenjuNet val KL (N3 대비) | 0 | 0.03–0.04 |

## 5. 아레나 상세 (fast7g 양쪽, 상대 champion B S400)

| 아레나 | suite | 점수 | 개선 | 수가 갈린 쌍 | 점수가 갈린 쌍 (+ / −) |
|---|---|---:|---:|---:|---|
| V | b4-a | 0.4992 | −0.08%p | 218 / 600 | 103 (50 / 53) |
| V | b4-b | 0.4988 | −0.12%p | 249 / 600 | 106 |
| PV | b4-a | 0.4854 | −1.46%p | 432 / 600 | 166 (72 / 94) |
| PV | b4-b | 0.4779 | −2.21%p | 431 / 600 | 168 |

## 6. 해석과 다음 단계 (서술, 판정에 영향 없음)

- **value:** champion B 자신의 3,000판으로 value를 더 학습해도 오프라인 오차가 거의 줄지 않았고(cycle −1.8%, replay 같음),
  아레나 차이도 0에 가깝다. 수가 갈린 쌍은 40%이지만 점수는 50 / 53으로 상쇄된다. LEARN-SCALE-1(작은 망, 1,000–10,000판에서
  아레나 이득 없음)과 같은 모습이다. 이 판수와 이 target(대국 결과 z)으로는 value가 움직이지 않는다.
- **policy:** S400 방문 분포를 더 잘 맞추게 되었지만(CE 1.906 → 1.699, top-1 +2.7%p, guard는 −0.41%p만) 실제로는 약해졌다.
  64×4의 R3-POLICY-LOOP-1(세 사이클 모두 `WEAKER`)과 같은 결과가 128×10에서도 나왔다. 망 크기가 원인이 아니라,
  S400 방문 분포를 target으로 policy를 학습하는 방식 자체가 이 엔진을 약하게 만든다고 보는 편이 맞다(탐색 안의 전술 단계가 둔
  수와 policy가 할 일이 겹치거나, S400 방문 분포가 policy prior보다 나쁜 target일 가능성).
- **현재 가장 강한 조합은 champion B(N3 + B1 b)이다.** B3에서 H3 + C5보다 같은 시간에도 강했다(+5.00%p).
- 다음 후보(사용자 결정):
  1. champion B를 학습·자가대국의 기준 모델로 삼는 승격 단계(웹·벤치마크·canonical은 별도 결정).
  2. value target 바꾸기(VALUE-TARGET-1: z와 루트 Q 혼합): 판수를 늘리는 것보다 먼저 볼 만하다.
  3. policy 쪽은 target을 바꾸지 않는 한 같은 실험을 반복하지 않는다(예: 더 큰 탐색의 방문 분포, 전술 단계 수 제외).
  4. 속도: fast7g가 예상보다 빨라(큰 망 약 2배) GPU policy 런타임의 시급성은 낮아졌다. 다만 정확한 시간 구성은 재 보지 않았다.
