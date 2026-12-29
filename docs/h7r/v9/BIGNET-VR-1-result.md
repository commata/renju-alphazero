# BIGNET-VR-1 결과: VW value 레시피 아레나 (N3 + VW 대 champion B)

- 계약: `docs/h7r/v9/BIGNET-VR-1/bignet-vr-contract.json`, 실험 SHA `28814cc9f824…`
- 초안: `docs/h7r/v9/BIGNET-VR-1-draft.md` (v2, §9 결정 7개 승인), 도구 T-025 (Antigravity 코드 리뷰 PASS, PR 58)
- 실행: 데스크톱 main checkout(RTX 5070, 8 worker, WSL 20 GB), `bash scripts/bignet_vr_run.sh`, 2026-12-29 KST.
  prepare 기록 03:20, g0 03:31, r1 15:04, suites 15:05, arena-dev 16:12, judge-dev 16:12, arena-confirm 22:29, judge
  22:30 (g0와 r1 사이에 약 10시간 간격이 있다. 대국 시간 합계는 약 8시간)
- 기록 커밋: prepare `7877af4`, g0 `f50c86d`, r1 `e805798`, suites `b95ccc3`, arena-dev `2bb206f`, judge-dev `ff18b70`,
  arena-confirm `fa7109c`, judge `cb808d4`

## 0. 판정 (초안 §6 규칙 그대로)

**`NOT_ESTABLISHED`**: VW가 champion B보다 강하다는 것이 확인되지 않았다. champion B(N3 + B1 b)를 그대로 둔다.

| 단계 | 결과 | P = VW 점수 − 0.5 (쌍 단위 bootstrap, 2.5–97.5 백분위수) | p |
|---|---|---|---|
| 개발 아레나 `O1-vr-d` 200쌍 | **`DEV_PASS`** (점추정 > 0) | +0.88%p [−1.75, +3.50] | 0.270 |
| 확증 아레나 `O1-vr-a` + `O1-vr-b` 1,200쌍 (50:50 층화) | **`NOT_ESTABLISHED`** | +0.08%p [−0.98, +1.17] | 0.445 |

- 확증 판정 규칙: p ≤ 0.025면 `STRONGER`, 아니고 상한 < 0이면 `WEAKER`, 그 밖은 `NOT_ESTABLISHED`. p 0.445, 상한 +1.17%p > 0이므로
  `NOT_ESTABLISHED`이다.
- 개발 아레나 결과는 규칙대로 확증 판정에 넣지 않았다.
- 확증 구간의 상한 +1.17%p로 보아, VW에 이득이 있더라도 약 1%p 남짓을 넘을 가능성은 낮다.

## 1. 실행과 검증

- 8개 기록 모두 클라우드 checkout에서 `python scripts/bignet_vr.py verify --stage <stage> --records-only`로 다시 검증했다(전부 통과:
  PASS, G0_PASS, R1_PASS, PASS, PLAYED, DEV_PASS, PLAYED, NOT_ESTABLISHED).
- prepare: 모델 신원, B4 g7과 DIAG train · judge 기록 검증, 오늘 fast7g 런타임 해시가 B4 g7과 같음, 다시 계산한 champion 키가 g7
  인증 키에 있음, 스모크 1판(G2 게임 70, 29수, 1.92초/수) 통과.
- g0: champion B fast7g 20판(G2 10–29)이 B4 g7의 fast7g 원본과 신원 키를 뺀 뒤 모두 같았다(11.5분).
- r1: VW fast5 대 fast7g 60판(G2 10–69)이 모두 같았다(`R1_PASS`, VW fast7g 키 `4c182826…`). 시간은 fast5 53.6분, fast7g 16.5분
  (약 3.2배).
- suites: `O1-vr-d` 200, `O1-vr-a` 600, `O1-vr-b` 600 오프닝, 기존 suite · 계약 표본 · 서로 간 D4 대칭류 겹침 없음.
- 아레나는 모두 fast7g로 돌았다. R3(suite마다 앞 10쌍 = 20판을 fast5로 다시 둔 것)는 세 suite 모두 20/20 같음.
- 반칙 0, 상대 반칙 쌍 0. 메모리: worker RSS 약 1.2–1.35 GB, swap 0, 멈춤 없음.
- 대국 시간: arena-dev 400판 63.0분, arena-confirm vr-a 1,200판 206.4분, vr-b 1,200판 180.3분(+ R3 각 9–13분).

## 2. suite별 수치

| suite | 쌍 | 점수 | P | 95% 구간 | 쌍 sd | 수가 갈린 쌍 | 점수가 갈린 쌍 (+ / −) | 흑 / 백 점수 |
|---|---|---|---|---|---|---|---|---|
| vr-d (개발) | 200 | 0.5088 | +0.88%p | [−1.75, +3.50] | 0.189 | 93 | 40 (22 / 18) | 0.528 / 0.490 |
| vr-a (확증) | 600 | 0.4996 | −0.04%p | [−1.67, +1.58] | 0.201 | 283 | 132 (64 / 68) | 0.510 / 0.489 |
| vr-b (확증) | 600 | 0.5021 | +0.21%p | [−1.25, +1.67] | 0.182 | 285 | 104 (52 / 52) | 0.529 / 0.475 |

- 수가 갈린 쌍은 약 47%인데 점수가 갈린 쌍은 17–22%이고, 그 안에서도 +와 −가 거의 같다. VW는 champion B와 다른 수를 꽤 자주 두지만
  결과를 한쪽으로 움직이지 못했다.
- 쌍 sd는 초안의 예상(B4 arena-v 0.189)과 같은 범위였다.

## 3. 해석

- **DIAG 지표와 아레나의 불일치:** BIGNET-DIAG-1에서 VW는 Rapfi 위치 평가에 더 가까웠지만(MSE 0.1327 대 B1 b 0.1368) proof 행 오차가
  커졌고 형제 국면 순위(Kendall τ)는 약간 나빠졌다(0.391 대 0.398). 아레나 결과는 초안 §8이 적은 위험 쪽이다: 절대값이 조금 더 맞아도
  탐색이 쓰는 순위가 나아지지 않으면 기력은 오르지 않는다.
- **동결 N3 trunk 위 value head 조정:** LEARN-SCALE-1(−0.90%p), VALUE-HEAD-CONFIRM-1(+0.77%p, 확인 안 됨), BIGNET-B4-1 V(−0.10%p),
  이번 VW(+0.08%p)까지, 같은 trunk 위에서 head나 손실 가중치만 바꾼 시도는 모두 ±1%p 안에 머물렀다. 반면 망(trunk) 자체를 키운
  BIGNET-B3-1은 같은 수에서 +7.04%p, 같은 시간에서 +5.00%p였다.
- 따라서 같은 trunk 위에서 value 레시피를 더 다듬는 쪽은 기대 이득이 작다. 다음 기력 향상은 망(trunk) 쪽 변경에서 찾는 것이 기록과
  맞다.

## 4. 다음 단계 (제안, 결정은 사용자)

- champion은 B(N3 + B1 b) 그대로, canonical은 바뀌지 않는다(§9 결정 6은 `STRONGER`일 때만 적용).
- 후보 방향:
  1. **더 큰 지도학습 망:** B0의 단조 상승(64×4 → 128×10, RenjuNet val top-1 52.4% → 55.1%)을 이어 160×12 또는 192×12로 policy를
     학습하고, value head를 붙여 같은 수 · 같은 시간 아레나로 비교한다(B0 → B1 → B2 → B3 경로 재사용).
  2. **value trunk 해제:** policy와 분리된 value 망에서 trunk 상위 블록을 H6 v3 + LS + B4 자료로 함께 학습한다. 동결 trunk의 상한을
     직접 시험한다.
- 같은 레시피의 자가대국 반복(B4-2)과 S400 방문 분포 policy 미세조정은 B4와 DIAG 결과대로 하지 않는다.
