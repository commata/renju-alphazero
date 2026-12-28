# BIGNET-VR-1 초안: value recipe 후보 VW의 아레나 (개발 → 확증)

- 상태: **초안 v2, §9 결정 7개 승인 (2026-12-28 23:51 KST).** v1 설계 리뷰(Antigravity, BLOCK 3M / 3m) 반영, v2 재리뷰 PASS(§12). 설계 리뷰(Antigravity 또는 Codex, 사용자가 고름)와 §9 결정이 필요하다.
- 근거: `docs/h7r/v9/BIGNET-DIAG-1-result.md` (V1에서 VW만 `CLOSER`, `VALUE_PROMISING`), 그 계약 §7 "VALUE-RECIPE" 줄.
- 이름: 계약 `BIGNET-VR-1`(VALUE-RECIPE), 도구 T-025, factory `analysis.tb_v3_bignet_vr`(bignet_* factory 규칙).

## 0. 한 줄 요약

champion B(N3 + B1 b)와 후보 **VW**(N3 + BIGNET-DIAG-1에서 proof 가중치 0.3으로 다시 학습한 value head)를 S400으로 맞붙인다.
먼저 새 suite 200쌍의 **개발 아레나**로 거르고, 통과하면 다른 새 suite 1,200쌍의 **확증 아레나**로 판정한다. 새 자가대국과 새 학습은 없다.

## 1. 질문과 범위

- 질문: VW가 champion B보다 강한가?
- 범위: VW 하나(§9 결정 1). 이미 학습된 checkpoint를 그대로 쓴다. policy는 바꾸지 않는다(N3 그대로).
- 범위 밖: policy 후보(BIGNET-DIAG-1 P3가 `METRIC_UNPROVEN`이라 오프라인으로 고를 근거가 없음), 새 자가대국, canonical 변경.
  `STRONGER`여도 canonical(TB-V3 + H3 / H6 v3)과 웹, 벤치마크는 바뀌지 않는다.

## 2. 근거

| 항목 | 값 (BIGNET-DIAG-1 judge `646da27`) |
|---|---|
| VW 변경 | proof 행 가중치 1.0 → 0.3, outcome 행 가중치 0.1 → 0.214(가중치 합 유지), 나머지는 B4 V와 같은 recipe |
| Rapfi 위치 평가와의 MSE (E 5,781국면) | B1 b 0.1368, V 0.1367, **VW 0.1327** (차 +0.0041 [+0.0031, +0.0052]) |
| 대국 결과 z와의 outcome wMSE | B1 b 0.4310, **VW 0.4136** |
| 불리한 신호 | proof 행 MSE 0.033 → 0.048, 형제 국면 순위 Kendall τ 0.398 → 0.391 |
| 지표의 한계 | 값 지표가 아레나 강도를 맞힌 양성 사례가 아직 없다(V는 지표 `UNCLEAR`, 아레나 −0.10%p로 서로 맞았을 뿐) |

VALUE-HEAD-1은 첫 아레나에서 +3.3%p / +2.8%p였다가 새 suite 확증(VALUE-HEAD-CONFIRM-1)에서 +0.8%p로 줄었다. 그래서 개발과 확증의
suite를 나누고, 확증 suite는 이 계약에서 처음 쓴다.

## 3. 고정할 것

| 항목 | 값 |
|---|---|
| champion B | policy N3 `runs/h7r/BIGNET-B0-1/n3/e10/best.pt` (`dc3aea8b…`), value B1 b `runs/h7r/BIGNET-B1-1/b/sp/best.pt` (`d2d784cb…`) |
| VW | policy N3, value `runs/h7r/BIGNET-DIAG-1/train/vw/best.pt` (`778251e4…`, 메타 `62ee114c…`, DIAG train 기록의 값) |
| 엔진 · 예산 | 고정 TB-V3, S400(factor 8), 양쪽 같음 |
| 런타임 R | fast7g (champion B는 BIGNET-B4-1 g7 키, VW는 이 계약의 r1 키). `R1_FAIL`이면 아레나 양쪽 fast5 |
| 입력 기록 | BIGNET-DIAG-1 `train.json`(VW SHA)과 `judge.json`(VW `VALUE_PROMISING`), BIGNET-B4-1 `g7.json`(champion B fast7g 키, 런타임 해시 `f09a8fdf…`, 원본 `runs/h7r/BIGNET-B4-1/g7/g7.jsonl.gz`의 SHA) |
| 판 사이 캐시 비우기, 메모리 점검(MemTotal 18 GiB), 30분 멈춤 감시 | BIGNET-B4-1 §8.1과 같다(exit 2 / exit 3, 기록 없음) |

## 4. factory: `analysis.tb_v3_bignet_vr`

- `tb_v3_bignet_b4`는 고치지 않는다(B4 계약이 SHA를 고정). 새 모듈이 B4 factory의 `_build`, `check_models`, 런타임 검사, 인증 키를
  import해 쓰고, 역할과 GATE만 새로 둔다.
- 역할: `champion`(B4의 champion 규칙 그대로), `vw`(B4의 `v` 규칙 그대로: value의 trunk 부모 N3, warm start 부모 B1 b, 동결 trunk ·
  policy head, value trunk = N3 trunk 비트 같음, policy = N3). B4 factory는 `ROLES = ('champion', 'v', 'pv')`만 받으므로, 새 factory가
  `_build` / `check_models`를 부를 때 `'vw'`를 `'v'`로 바꿔 넘기고, `agent.bignet['role']`에는 `'vw'`를 기록한다. 새 factory의 GATE와
  인증 검사는 B4의 `make_agent`를 쓰지 않고 새 모듈이 직접 한다(B4 `GATE`에는 이 계약의 단계가 없다).
- 인증 키는 `(모델, 런타임, 런타임 해시)`로 정해지므로 B4 g7에서 나온 champion B의 fast7g 키를 그대로 쓸 수 있다. 단 저장된 키 문자열을
  믿지 않는다: prepare가 오늘 checkout의 `tb_v3_fast7g.runtime_hash('cuda')`가 B4 g7 기록의 런타임 해시(`f09a8fdf…`)와 같은지, 오늘 다시
  계산한 `cert_key(champion B, 'fast7g', 오늘 해시)`가 g7의 `certified_keys`(`663f63d4…`)에 있는지 확인한다. 다르면 `STOP_RUNTIME`.
  새 factory가 같은 수를 두는지는 g0로 직접 확인한다.
- AGENTS.md §1에 한 줄 추가: "BIGNET-VR-1 arenas run champion B and VW only through `analysis.tb_v3_bignet_vr` …; only `bignet_vr`
  tools may use it; never canonical."

| 단계 | 역할 | 런타임 | 인증 조건 |
|---|---|---|---|
| prepare 스모크 | champion B | fast7g | B4 g7 키 (공식 표본 아님) |
| g0 | champion B | fast7g | B4 g7 키 + B4 g7 원본 20판과 모든 수 같음 |
| r1 | VW | fast5와 fast7g | 검사 중 (인증 대상) |
| arena-dev, arena-confirm | champion B, VW | R ∈ {fast7g, fast5} (fast6 금지) | R = fast7g: champion B는 B4 g7 키, VW는 r1 키. R = fast5 (`R1_FAIL`): 키 불필요 |
| R3 | champion B, VW | fast5 | fast5 |

## 5. 단계

1. **prepare:** 입력 SHA 대조(모델 넷, 입력 기록, B4 g7 원본 journal), 앞선 기록의 records-only 검증(`bignet_b4.py verify --stage g7`
   → `G7_PASS`, `bignet_diag.py verify --stage train`과 `--stage judge` → `DONE`, VW `VALUE_PROMISING`), fast7g 런타임 해시와 champion B
   키 재계산(§4), fast6 / fast7g 기록과 고정 CUDA 환경 확인, 메모리 점검, 스모크 1판(champion B fast7g, G2 시드 8800의 게임 70: 공식
   표본 밖, B4와 같음; 검사용으로 불러온 모델과 CUDA 캐시를 비운 뒤 실행).
2. **g0:** 새 factory의 champion B(fast7g, 캐시 비우기 켬)로 B4 g7의 앞 20판(G2 게임 10–29, 같은 시드)을 두어 B4 g7 원본
   (`runs/h7r/BIGNET-B4-1/g7/g7.jsonl.gz`)과 모든 수가 같아야 한다. 다르면 `STOP_RUNTIME`.
3. **r1:** VW를 fast5와 fast7g로 G2 60판(게임 10–69) 두어 비교한다(B4 r1과 같은 방식). `R1_PASS` → R = fast7g, `R1_FAIL` → 아레나 양쪽
   fast5(R3는 `SKIPPED (fast5 arena)`), 신원 오류 · 누락 · 반칙 → `STOP_RUNTIME` / `STOP_ILLEGAL`.
4. **suites:** 새 O1 suite 셋. 개발 `O1-vr-d` 200개, 확증 `O1-vr-a`, `O1-vr-b` 각 600개. 생성 규칙은 B4와 같은 O1 규칙(`SUITE_RULE`)이고
   개수만 200 / 600 / 600이다. 시드는 T-025가 `bignet_vr_seeds`에 두고, 지금까지의 모든 suite · 아레나 · run 시드와 겹치지 않음을
   `conflicts()`로 확인한다. **D4 대칭 제외:** 새 오프닝은 B4의 제외 목록(`bignet_b4.FIXED_SUITES`와 `O1-b4-a`, `O1-b4-b`, 그리고 B4가
   제외한 모든 계약 표본)과 D4 대칭류를 하나도 공유하지 않고, 새 suite 셋끼리도 공유하지 않는다. 세 파일
   `docs/h7r/suites/O1-vr-{d,a,b}.json`은 suites 기록과 함께 커밋한다.
5. **arena-dev:** VW 대 champion B, `O1-vr-d` 200쌍(400판, 쌍마다 색 바꿈), R3는 suite의 앞 10쌍(쌍 0–9, fast5; R = fast5면
   `SKIPPED (fast5 arena)`).
6. **judge-dev:** `DEV_PASS` / `DEV_FAIL` (§6).
7. **arena-confirm:** `DEV_PASS`이면 `O1-vr-a`, `O1-vr-b` 각 600쌍 = 1,200쌍, suite마다 앞 10쌍 R3. `DEV_FAIL`이면 대국 없이
   `verdict: SKIPPED`(사유 `DEV_FAIL`)를 기록한다.
8. **judge:** 최종 판정(§6). `DEV_FAIL`이면 `NOT_STRONGER_DEV`를 기록한다.

- **멈춤 규칙:** prepare에서 arena-confirm까지 어느 단계든 `STOP_RUNTIME` / `STOP_ILLEGAL`이면 그 단계 기록만 남기고 러너가 멈춘다(뒤
  단계와 판정은 돌지 않는다). 메모리 부족(exit 2)과 멈춤(exit 3)은 기록 없이 끝나고, 다시 돌리면 이어 간다. 판정 기록이 남는 경우는
  `judge`가 `NOT_STRONGER_DEV`, `STRONGER`, `WEAKER`, `NOT_ESTABLISHED` 중 하나를 쓸 때뿐이다. 앞선 기록의 체인(`verify_prior`)은
  `SKIPPED`인 arena-confirm 기록까지 이어진다.

## 6. 판정

- **통계:** P = VW 점수 − 0.5 (쌍 점수 평균). 쌍 단위 percentile bootstrap 20,000회(확증은 suite 층화, 50:50). p = (1 + #{P* ≤ 0}) / (1 + B).
- **먼저 확인 (fail-closed):** 반칙, R3 불일치, 신원 오류는 `STOP_ILLEGAL` / `STOP_RUNTIME`이고 판정하지 않는다.
- **개발 게이트 (§9 결정 2):** 점추정 P > 0이면 `DEV_PASS`, 아니면 `DEV_FAIL`. 이 단계는 거르기만 하고 강하다는 주장을 하지 않는다.
  - 쌍 sd: B4 arena-v(value만 바꾼 아레나) 실측 0.189, arena-pv 0.238, B3 기준 보수적 상한 0.27. 200쌍의 SE는 0.19에서 약 1.34%p,
    0.27에서 약 1.9%p이다. 실제 효과가 0이면 약 50%, +2%p면 약 85–93%, +3%p면 약 94–99%가 통과한다.
- **확증 (§9 결정 4):** 후보가 하나이므로 Holm 없이 명목 단측 α 0.025(이 저장소의 아레나 관례).

| 상황 | 판정 |
|---|---|
| `DEV_FAIL` | `NOT_STRONGER_DEV` |
| p ≤ 0.025 | **`STRONGER`** |
| 그 밖, 상한(97.5 백분위수) < 0 | `WEAKER` |
| 그 밖 | `NOT_ESTABLISHED` |

- 개발 아레나 결과는 확증 판정에 넣지 않는다(suite가 다르고, 확증 표본만으로 판정).
- **검출력(확증):** 쌍 sd 0.19(SE 약 0.55%p)에서 실제 +2%p면 약 95%, +1%p면 약 44%; 보수적 0.27(SE 약 0.78%p)에서 +3%p면 약 97%,
  +2%p면 약 73%. 두 단계를 합친 통과율은 +2%p에서 약 62–88%, +3%p에서 약 91–99%.
- **`STRONGER`이면:** N3 + VW를 큰 망 champion으로 다음 계약에서 쓴다(§9 결정 6). canonical은 바뀌지 않는다.

## 7. 단계와 예상 시간 (데스크톱, 8 worker, fast7g)

| 단계 | 근거 | 예상 시간 |
|---|---|---|
| prepare | B4와 같음 | 약 10분 |
| g0 | 20판, B4 g7 60판 18분 | 약 6–10분 |
| r1 | B4 r1(V): fast5 50분 + fast7g 15분 | 약 65–75분 |
| suites | | 수 분 |
| arena-dev + R3 | B4 arena-v 1,200판 158분 → 400판 약 53분, R3 약 10분 | 약 1시간 |
| arena-confirm + R3 | 2,400판 약 5.3시간, R3 2 × 약 10분 | 약 5.5–6시간 |
| judge | | 수 분 |

- `DEV_FAIL`이면 약 2.5시간, 끝까지 가면 약 8–8.5시간. `R1_FAIL`이면 아레나가 fast5로 바뀌어 약 4–5배 길어진다(개발 약 4–5시간,
  확증 약 25–30시간).
- 단계마다 기록을 커밋한다. 중간에 멈추면 같은 커밋에서 이어 간다(B4 러너와 같음).

## 8. 위험과 한계

- **선택 편향:** VW는 BIGNET-DIAG-1의 다섯 value 후보 중 Rapfi 지표로 골랐다. 확증 suite가 새것이고 아레나 표본이 지표와 독립이므로 확증
  판정은 이 선택에 영향을 받지 않는다.
- **지표와 아레나의 불일치:** proof 행 오차가 커졌고 형제 국면 순위가 약간 나빠졌다. 탐색은 순위를 쓰므로 아레나에서 이득이 없을 수 있다.
  개발 아레나가 이 경우를 싸게 거른다.
- **개발 게이트의 거짓 음성:** 실제 +2%p 후보도 약 15%는 개발에서 떨어진다. 비용(확증 5.5–6시간)을 줄이는 대가로 받아들인다(§9 결정 2).
- **장시간 실행:** B4는 WSL 20 GB에서 메모리 문제 없이 끝났다(worker RSS 약 1.3 GB, swap 0). 같은 감시를 둔다.

## 9. 결정이 필요한 항목

| # | 항목 | 권고 | 다른 선택 |
|---|---|---|---|
| 1 | 후보 | VW 하나 | VW + VL(둘째로 나은 UNCLEAR 후보, Holm 2개) — 근거 약함, 아레나 두 배 |
| 2 | 개발 게이트 | 200쌍, 점추정 > 0이면 통과 | 점추정 ≥ +1%p(더 엄격, +2%p 통과율 약 70%) / 개발 없이 바로 확증 |
| 3 | 개발 · 확증 suite | 새 suite 셋(개발 200, 확증 600 + 600), 서로 겹치지 않음 | 확증을 B4 suite로(이미 쓴 suite라 권하지 않음) |
| 4 | 확증 유의수준 | 1,200쌍, 명목 단측 α 0.025 | α 0.05(후보 하나라 덜 엄격) |
| 5 | 런타임 | fast7g, VW는 계약 안 r1, `R1_FAIL`이면 양쪽 fast5(그때 개발 약 4–5시간, 확증 약 25–30시간) | 처음부터 fast5(약 4–5배 길다) |
| 6 | `STRONGER`일 때 | N3 + VW를 큰 망 champion으로 다음 계약에 쓴다(canonical 아님) | 확증만 기록하고 champion은 따로 정한다 |
| 7 | factory | 새 `tb_v3_bignet_vr`(B4 factory import) + AGENTS.md §1 한 줄 | B4 factory의 역할 표를 고침(B4 기록 재검증이 깨져 불가) |

### 9.1 승인 기록

- 2026-12-28 23:51 KST, 사용자: 결정 카드에서 "권고대로 승인, 병합 후 구현"을 골랐다. §9의 결정 1–7 모두 권고안으로 확정.
  계약 단계(prepare, run)의 승인은 아니다. 그것은 도구 리뷰와 `write-contract` 뒤 따로 받는다.

## 10. 도구와 파일 (T-025, 예정)

- 새 파일: `src/analysis/tb_v3_bignet_vr.py`, `src/hybrid/bignet_vr_seeds.py`, `scripts/bignet_vr.py`(prepare, g0, r1, suites, arena-dev,
  judge-dev, arena-confirm, judge, verify, write-contract), `scripts/bignet_vr_run.sh`, 시험 둘, 작업 파일 `docs/agents/tasks/T-025-bignet-vr.md`.
- import만 하는 고정 소스: `tb_v3_bignet_b4.py`, `tb_v3_bignet.py`, `scripts/bignet_b4.py`(풀 · 아레나 · 메모리 · 멈춤 감시), `learn_scale.py`,
  `progress.py`, `h7r_d4.py` 등. 고치지 않는다.
- 러너: B4 러너처럼 단계 → verify → 로그 복사 → 커밋 → 푸시. 흐름은 §5의 멈춤 규칙과 같다(`DEV_FAIL`이면 arena-confirm `SKIPPED`,
  judge `NOT_STRONGER_DEV`까지 기록하고 끝난다).

## 11. 리뷰와 순서

설계 리뷰(Antigravity 또는 Codex) → §9 결정 → 초안 병합 → T-025 도구 → 코드 리뷰 → `write-contract`(승인 false) → 병합과 단계 승인 →
사용자가 러너 실행 → 기록 검증과 결과 문서.

## 12. 검토 기록

- 2026-12-28, Antigravity, v1 `fa027bc`: **BLOCK** (Major 3, Minor 3). 질문 두 가지(B4 g7 키 재사용 + g0, 개발 게이트 P > 0)는 조건부
  동의. v2에서 반영:
  - M1: `'vw'` → `'v'` 역할 매핑과 새 모듈의 GATE, prepare의 앞선 기록 records-only 검증, 오늘 fast7g 런타임 해시와 champion B 키 재계산,
    GATE 표의 R ∈ {fast7g, fast5}(fast6 금지, fast5는 키 불필요).
  - M2: `DEV_FAIL` → arena-confirm `SKIPPED` → judge `NOT_STRONGER_DEV`; `STOP_*`는 그 단계에서 러너가 멈춘다(§5 멈춤 규칙, §6, §10 통일).
  - M3: suites의 D4 대칭 제외(B4 제외 목록 + `O1-b4-a/b` + 새 suite끼리), O1 규칙과 개수 200 / 600 / 600, suite 파일 커밋.
  - m1: 쌍 sd를 B4 arena-v 실측 0.189 / arena-pv 0.238 / 보수적 0.27로 고치고 검출력 범위를 다시 적음.
  - m2: 입력에서 B2 `r1.json`을 빼고 g0의 대조 원본을 B4 `g7.jsonl.gz`로 명시.
  - m3: 스모크(G2 게임 70, 모델 · CUDA 캐시 해제 뒤), R3는 suite 앞 10쌍, `R1_FAIL` 때 fast5 시간을 §7과 §9 결정 5에 적음.
- 2026-12-28, Antigravity, v2 `dd8f816`: **PASS** (추가 결함 없음).
