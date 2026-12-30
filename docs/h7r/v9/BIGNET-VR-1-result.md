# BIGNET-VR-1 결과: VW value 레시피 아레나 (N3 + VW 대 champion B)

- 계약: `docs/h7r/v9/BIGNET-VR-1/bignet-vr-contract.json`, 실험 SHA `28814cc9f824…`
- 초안: `docs/h7r/v9/BIGNET-VR-1-draft.md` (v2, §9 결정 7개 승인), 도구 T-025 (Antigravity 코드 리뷰 PASS, PR 58)
- 실행: 데스크톱 main checkout(RTX 5070, 8 worker, WSL 20 GB), `bash scripts/bignet_vr_run.sh`, 2026-12-29 KST.
  prepare 기록 03:20, g0 03:31, r1 15:04, suites 15:05, arena-dev 16:12, judge-dev 16:12, arena-confirm 22:29, judge
  22:30 (커밋 시각 기준 g0와 r1 사이에 약 11.5시간 간격이 있다). 로그 경과시간 합계: 아레나와 R3 약 8.0시간, g0 · r1 · 스모크까지
  더하면 약 9.4시간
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
- 확증 자료는 +2%p 수준의 개선을 뒷받침하지 않는다. +1%p 안팎의 작은 개선이나 손실은 배제할 수 없다(초안 §6 검출력: 실제
  +1%p면 확증 통과 약 44%).

## 1. 실행과 검증

- 8개 기록 모두 클라우드 checkout에서 `python scripts/bignet_vr.py verify --stage <stage> --records-only`로 다시 검증했다(전부 통과:
  PASS, G0_PASS, R1_PASS, PASS, PLAYED, DEV_PASS, PLAYED, NOT_ESTABLISHED).
- prepare: 모델 신원, B4 g7과 DIAG train · judge 기록 검증, 오늘 fast7g 런타임 해시가 B4 g7과 같음, 다시 계산한 champion 키가 g7
  인증 키에 있음, 스모크 1판(G2 게임 70, 29수, 1.92초/수) 통과.
- g0: champion B fast7g 20판(G2 10–29)이 B4 g7의 fast7g 원본과, 양쪽 행을 각자의 신원으로 확인하고 신원 · worker · 시간 필드를
  뺀 뒤 모두 같았다(11.5분).
- r1: VW fast5 대 fast7g 60판(G2 10–69)이 모두 같았다(`R1_PASS`, VW fast7g 키 `4c182826…`). 시간은 fast5 53.6분, fast7g 16.5분
  (약 3.2배).
- suites: `O1-vr-d` 200, `O1-vr-a` 600, `O1-vr-b` 600 오프닝, 기존 suite · 계약 표본 · 서로 간 D4 대칭류 겹침 없음.
- 아레나는 모두 fast7g로 돌았다. R3(suite마다 앞 10쌍 = 20판을 fast5로 다시 둔 것)는 세 suite 모두 20/20 같음.
- 반칙 0, 상대 반칙 쌍 0. 메모리: 로그에 찍힌 worker RSS 1,214–1,372 MiB, 관측된 swap 모두 0. 커밋된 로그에 중단 · 재개 흔적은
  없다.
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

- **DIAG 지표와 아레나의 불일치:** BIGNET-DIAG-1에서 VW는 Rapfi 위치 평가에 더 가까웠지만(MSE 0.1327 대 B1 b 0.1368) proof 행 오차
  (0.0478 대 0.0330)가 커졌고 형제 국면 순위(Kendall τ 0.391 대 0.398)는 약간 나빠졌다. 절대값 오차 개선만으로는 이번 아레나에서
  기력 상승이 확인되지 않았다. 순위와 proof 정확도가 함께 나아지지 않은 점은 가능한 원인으로 남는다(어느 쪽인지는 분리되지 않았고,
  τ 차이의 유의성도 확인하지 않았다).
- **동결 trunk 위 value 학습 실험:** H3(64×4) trunk에서 LEARN-SCALE-1(자료량, −0.90%p), VALUE-HEAD-CONFIRM-1(head 확대, +0.77%p),
  N3(128×10) trunk에서 BIGNET-B4-1 V(추가 학습, −0.10%p), 이번 VW(손실 가중치, +0.08%p). 네 실험의 점추정은 모두 ±1%p 안이었고
  우월성이 확증된 것은 없다. V와 VW는 같은 B4 자가대국 자료를 써서 서로 독립된 자료 실험은 아니다.
- 반면 policy와 value의 trunk · head · 레시피를 함께 키운 BIGNET-B3-1은 같은 수에서 +7.04%p, 같은 시간에서 +5.00%p였다(각 구성
  요소의 몫은 분리되지 않았다). 또 신경망을 그대로 두고 탐색 규칙만 바꾼 V9-D1은 H3 + H6 v3에서 +4.27%p(단측 하한 +3.40%p, 시간비
  1.039)로 확증됐다(V9-D-CONFIRM-1).
- 따라서 동결 trunk 위에서 value 레시피를 더 다듬는 쪽은 추가 투자 효율이 낮다. 다음 실험은 탐색 구조나 망의 표현력을 바꾸는 쪽에
  우선순위를 둔다.

## 4. 다음 단계 (제안, 결정은 사용자)

- champion은 B(N3 + B1 b) 그대로, canonical은 바뀌지 않는다(§9 결정 6은 `STRONGER`일 때만 적용).
- 후보 방향(외부 리뷰 두 건의 제안 포함):
  0. **V9-D1 탐색 규칙 + champion B:** 학습 없이 champion B에 D 패키지를 얹는다. 동결 V9-D1은 canonical 모델과 fast5에 묶여 있으므로
     (AGENTS.md §1, `v9_d1_runtime`) 새 factory와 인증(D1 규칙 그대로의 fast5 기준 대 fast7g 동치)이 필요하다. 아레나 전에 B4 · VR
     기보의 champion B 패배 국면에서 구제율, 잘못된 veto, 시간비를 먼저 잰다. N3가 이미 그 전술 실수를 줄였다면 이득이 작을 수 있다.
  1. **더 큰 지도학습 망:** B0의 단조 상승(64×4 → 128×10, RenjuNet val top-1 52.4% → 55.1%)을 이어 160×12 또는 192×12로 policy를
     학습하고, value head를 붙여 같은 수 · 같은 시간 아레나로 비교한다(B0 → B1 → B2 → B3 경로 재사용).
  2. **value trunk 해제:** policy와 분리된 value 망에서 trunk 상위 블록을 H6 v3 + LS + B4 자료로 함께 학습한다. 동결 trunk의 상한을
     직접 시험한다.
- 같은 레시피의 자가대국 반복(B4-2)과 S400 방문 분포 policy 미세조정은 B4와 DIAG 결과대로 하지 않는다.

## 리뷰

- 2026-12-30, Antigravity (`fe6bca5`): **PASS**, minor 3 / nit 2 (시간 합계 범위, H3와 N3 trunk 구분, B3 이득 귀속, 순위 문장 완화,
  RSS 단위). 8단계 검증 로직 통과.
- 2026-12-30, Codex (`fe6bca5`): **BLOCK**, major 1 (네 실험을 모두 N3 trunk로 묶은 오류) / minor 3 / nit 2. records-only 8/8 통과.
- 두 리뷰의 지적을 모두 반영했다(시간 범위, trunk 구분, B3와 V9-D1 귀속, 신뢰구간 해석, 순위 문장, g0 비교 필드, RSS 단위). 두
  리뷰가 모두 1순위로 꼽은 V9-D1 + champion B를 §4 후보에 더했다.
