# BIGNET-D1-1 초안: V9-D1 탐색 규칙을 champion B에 얹기 (여유 진단 → 개발 → 확증)

- 상태: **초안 v1 (미승인).** 설계 리뷰(Antigravity 또는 Codex, 사용자가 고름)와 §9 결정이 필요하다.
- 근거: `docs/h7r/v9/BIGNET-VR-1-result.md` §3–§4(외부 리뷰 두 건이 모두 1순위로 꼽음), `docs/h7r/v9/V9-D-CONFIRM-1-result.md`
  (V9-D1 `CONFIRMED`), `docs/h7r/v9/BIGNET-B3-1-result.md`(champion B `BIGNET_STRONGER`). 사용자 선택: 카드 2026-12-30 03:34 KST.
- 이름: 계약 `BIGNET-D1-1`, 도구 T-026, factory `analysis.tb_v3_bignet_d1`(bignet_* factory 규칙).

## 0. 한 줄 요약

신경망은 그대로 두고, H3에서 +4.27%p가 확증된 **V9-D1 탐색 규칙**(선택적 depth-2 패배 검사와 대체 방어수)을 champion B(N3 + B1 b)에
얹은 **D1B**를 만든다. 먼저 B4 자가대국 기보로 D1 규칙이 끼어들 자리가 있는지 싸게 재고(여유 진단), 있으면 새 suite 200쌍의 개발
아레나, 통과하면 다른 새 suite 1,200쌍의 확증 아레나로 champion B와 맞붙인다. 새 학습과 새 자가대국은 없다.

## 1. 질문과 범위

- 질문: 같은 모델(N3 + B1 b)과 같은 S400에서, V9-D1 규칙을 얹은 D1B가 champion B보다 강하고 수당 시간이 한도 안인가?
- 범위: V9-D1의 규칙을 바꾸지 않고 그대로 쓴다(`analysis.v9_d1.assemble`, `D_CONFIG`, `RelevanceSelectiveSolver`, 예산 20k / 20k / 50k).
  바뀌는 것은 모델(H3 + H6 v3 → N3 + B1 b)과 런타임(fast5 → fast7g, r1로 인증)뿐이다.
- 범위 밖: D 규칙의 조정(예산, 자식 수, 새 검사), 같은 시간 아레나(시간 한도가 지켜지면 같은 수 비교로 충분하다고 본다, §9 결정 5),
  canonical 변경. `STRONGER`여도 canonical(TB-V3 + H3 / H6 v3)과 웹, 벤치마크는 바뀌지 않는다.

## 2. 근거

| 항목 | 값 |
|---|---|
| V9-D1 확증 (H3 + H6 v3, S400, 1,200쌍) | P **+4.27%p**, 단측 하한 +3.40%p, 시간비 평균 1.039 / p95 1.016, E1 구제 18/18(TB-V3 15/18), 잘못된 veto 0 |
| 점수가 갈린 쌍 | V9-D1 136 유리 / 17 불리 (VW는 116 / 120) |
| champion B | B3에서 H3 + C5보다 같은 수 +7.04%p, 같은 시간 +5.00%p |
| 아직 모르는 것 | N3가 H3보다 전술 실수를 덜 한다면 D1이 구할 자리가 줄어든다. 큰 망 위에서는 한 번도 재지 않았다 |
| 동결 trunk value 조정 | H3 둘, N3 둘, 모두 점추정 ±1%p 안 (VR 결과 §3) |

V9-D1의 이득은 "수를 많이 바꾸는 것"이 아니라 "패배가 증명된 수를 골라내는 것"에서 왔다(쌍 결과가 한쪽으로 쏠림). 그래서 큰 망
위에서도 그런 수가 남아 있는지를 아레나 전에 먼저 잰다(§5 headroom).

## 3. 고정할 것

| 항목 | 값 |
|---|---|
| champion B | policy N3 `runs/h7r/BIGNET-B0-1/n3/e10/best.pt` (`dc3aea8b…`), value B1 b `runs/h7r/BIGNET-B1-1/b/sp/best.pt` (`d2d784cb…`), 고정 TB-V3 |
| D1B | 같은 두 모델, 엔진 `E4v2AttackAgent(V9D1Agent(MCTSV8Agent(TB_V2_VALUE, S400, root_vct2_check=False)))` = `v9_d1.assemble` |
| D 규칙의 신원 | `v9_d1.engine_hash()` = `v9_d1_frozen.ENGINE_HASH` (`e0d5cb2c…`), `v9_d1_frozen.check_identity()` 통과(코드 manifest 포함) |
| 예산 | S400(factor 8), 양쪽 같음 |
| 런타임 R | fast7g (champion B는 BIGNET-B4-1 g7 키, D1B는 이 계약의 r1 키). `R1_FAIL`이면 아레나 양쪽 fast5 |
| 입력 기록 | BIGNET-B4-1 `g7.json`(champion B fast7g 키 `663f63d4…`, 런타임 해시 `f09a8fdf…`, 원본 g7 journal SHA), `selfplay.json`(검증 run 300판 journal SHA `66c7a8d6…`), V9-D-CONFIRM-1 `judge.json`(`CONFIRMED`) |
| 판 사이 캐시 비우기, 메모리 점검(MemTotal 18 GiB), 30분 멈춤 감시 | BIGNET-B4-1 §8.1과 같다(exit 2 / exit 3, 기록 없음) |

## 4. factory: `analysis.tb_v3_bignet_d1`

- 고치지 않는 파일: `v9_d1.py`, `v9_relevance.py`, `v9_d1_frozen.py`, `v9_d1_runtime.py`(V9-D1 동결), `tb_v3_bignet_b4.py`(B4 계약),
  `tb_v3_fast7*.py`(fast7 런타임). 새 모듈은 이들을 import만 한다.
- 역할 둘:
  - `champion`: B4 factory의 champion 규칙과 조립 그대로(`tb_v3_bignet_b4._build`).
  - `d1`: 모델 적재와 검사는 B4 champion과 같고(`loaded`, `check_models('champion', …)`, `check_expected`, fast7g이면
    `tb_v3_fast7g.check_leaf`), 조립만 `v9_d1.assemble(policy, leaf, seed, 8)`로 한다. 조립 전에 `v9_d1_frozen.check_identity()`와
    `v9_d1.check_config()`를 부른다. 예산 검사는 실제로 조립된 agent에서 읽는다(V9-D-CONFIRM-1 리뷰 major: 상수가 아니라 조립 결과).
- 런타임 설치는 B4 factory의 것(`install('fast5' | 'fast7g')`)을 쓴다. fast5 worker는 fast7 binding이 없어야 한다(B4와 같은 검사).
  `v9_d1.install_runtime()`과 `v9_d1.make_v9_d1_agent()`는 부르지 않는다(canonical 모델 전용이고 fast5 설치를 덮어쓸 수 있다).
- **인증 키에 엔진을 넣는다.** B4의 키는 `(모델, 런타임, 런타임 해시)`라서 champion B와 D1B가 같은 키를 갖게 된다. D1B의 키는
  `sha256(B4 키 재료 + v9_d1 engine_hash + 'd1')`로 따로 만들고, champion B 키와 같으면 거부한다. champion B는 B4 g7 키를 그대로 쓰되,
  prepare가 오늘 checkout의 fast7g 런타임 해시와 다시 계산한 키를 g7 기록과 대조한다(BIGNET-VR-1과 같음).
- 행 기록: 각 수의 `d1_info` 요약(`v9_d1.compact_info`: 경로, 검사 종류, 검사 수 · 상태, 교체 여부, 최종 tier)을 D1B 쪽 수마다 남긴다.
- AGENTS.md §1에 한 줄 추가: "BIGNET-D1-1 runs V9-D1's rules (`v9_d1.assemble`, unchanged) with champion B's models only through
  `analysis.tb_v3_bignet_d1` (S400, fast5 or fast7g after the contract's r1); the frozen V9-D1 engine is still built only by
  `make_v9_d1_frozen_agent`; only `bignet_d1` tools may use it; never canonical."

| 단계 | 역할 | 런타임 | 인증 조건 |
|---|---|---|---|
| prepare 스모크 | champion B, D1B | fast7g, fast5 | champion B는 B4 g7 키. D1B fast5 1판(공식 표본 아님) |
| headroom | (검사만, 대국 없음) | fast5 solver | V9-D1의 인증 런타임 그대로 |
| g0 | champion B | fast7g | B4 g7 키 + B4 g7 원본 20판과 모든 수 같음 |
| r1 | D1B | fast5와 fast7g | 검사 중 (인증 대상) |
| arena-dev, arena-confirm | champion B, D1B | R ∈ {fast7g, fast5} (fast6 금지) | R = fast7g: champion B는 g7 키, D1B는 r1 키. R = fast5: 키 불필요 |
| R3 | champion B, D1B | fast5 | fast5 |

## 5. 단계

1. **prepare:** 입력 SHA 대조(모델 넷, 입력 기록, B4 g7 원본과 검증 run journal), `bignet_b4.py verify --stage g7`과 `--stage selfplay`
   records-only(`G7_PASS`, 통과), V9-D-CONFIRM-1 judge가 `CONFIRMED`이고 그 계약이 측정한 엔진 해시가 `v9_d1_frozen.ENGINE_HASH`,
   `v9_d1_frozen.check_identity()`, 오늘 fast7g 런타임 해시와 champion B 키 재계산, fast6 / fast7g 기록과 고정 CUDA 환경 확인, 메모리
   점검, 스모크(champion B fast7g 1판, D1B fast5 1판: G2 시드 8800의 게임 70, 공식 표본 밖; 검사용 모델과 CUDA 캐시를 비운 뒤).
2. **headroom (여유 진단, 대국 없음):** B4 검증 run 300판(champion B 자가대국, 각 수의 경로가 기록됨)에서 경로가 `tree`, `stage4`,
   `stage5`이고 샘플링 구간(오프닝 뒤 처음 4수, `h7c_targets.SAMPLE_PLIES`) 밖인 수(약 8,800수: tree 6,438, stage4 2,109, stage5 274에서 샘플링 수를 뺀 것)마다, 그 수를 둔
   직후가 아니라 **두기 전 국면에서** V9-D1의 검사(`v9_d1.run_check`, 같은 solver와 예산)를 돌려 그 수가 패배로 증명되는지 본다.
   - 이것은 "D1이 끼어들 자리"의 횟수다. 대체 수가 실제로 살아나는지(구제)는 재지 않는다(그건 대국 안에서만 정해진다).
   - 기록: 증명된 패배 수의 수(경로별), 그런 수가 하나 이상 나온 대국 수 H, 그 대국에서 그 수를 둔 쪽이 진 대국 수, 검사 시간 분포.
   - 판정: H ≥ 5(300판 중)이면 `HEADROOM`, 아니면 `NO_HEADROOM`(§9 결정 2). `NO_HEADROOM`이면 r1 이후를 돌지 않고 judge가
     `NO_HEADROOM`을 기록한다.
   - fast5 프로세스, 8 worker, 판 단위 재개 journal(실험 SHA와 입력 SHA에 묶음).
3. **g0:** 새 factory의 champion B(fast7g)로 B4 g7의 앞 20판(G2 게임 10–29)을 두어 B4 g7 원본과 모든 수가 같아야 한다(VR g0와 같음).
4. **r1:** D1B를 fast5와 fast7g로 G2 60판(게임 10–69) 두어 비교한다. 수 · 결과 · `d1_info`(시간 필드 제외)가 모두 같아야
   `R1_PASS` → R = fast7g. 어긋나면 `R1_FAIL` → 아레나 양쪽 fast5(R3는 `SKIPPED (fast5 arena)`). 신원 오류 · 누락 · 반칙은
   `STOP_RUNTIME` / `STOP_ILLEGAL`.
   - fast7의 C solver 부분은 TB-V3 경로에서 인증됐다. `RelevanceSelectiveSolver`가 같은 binding을 거쳐 같은 결과를 내는지는 이 r1이
     처음 확인한다.
5. **suites:** 새 O1 suite 셋. 개발 `O1-d1-d` 200개, 확증 `O1-d1-a`, `O1-d1-b` 각 600개. O1 규칙(`SUITE_RULE`), D4 대칭 제외는
   BIGNET-VR-1의 목록에 VR suite 셋(`O1-vr-d/a/b`)과 VR 계약 폴더를 더한 것, 새 suite끼리도 제외. 세 파일은 suites 기록과 함께 커밋한다.
6. **arena-dev:** `O1-d1-d` 200쌍(400판), D1B 대 champion B, 앞 10쌍 R3.
7. **judge-dev:** `DEV_PASS` / `DEV_FAIL` (§6).
8. **arena-confirm:** `DEV_PASS`면 `O1-d1-a`, `O1-d1-b` 각 600쌍, suite마다 앞 10쌍 R3. `DEV_FAIL`이면 대국 없이 `SKIPPED`.
9. **judge:** 최종 판정(§6).

- **멈춤 규칙:** BIGNET-VR-1과 같다. 어느 단계든 `STOP_RUNTIME` / `STOP_ILLEGAL`이면 그 단계 기록만 남기고 러너가 멈춘다. exit 2 / 3은
  기록 없이 끝나고 다시 돌리면 이어 간다. `NO_HEADROOM`과 `DEV_FAIL`은 뒤 단계를 `SKIPPED`로 기록하고 judge로 간다.

## 6. 판정

- **통계:** P = D1B 점수 − 0.5(쌍 점수 평균), 쌍 단위 percentile bootstrap 20,000회(확증은 suite 층화 50:50),
  p = (1 + #{P* ≤ 0}) / (1 + B). BIGNET-VR-1과 같다.
- **먼저 확인 (fail-closed):** 반칙, R3 불일치, 신원 오류는 `STOP_*`이고 판정하지 않는다.
- **개발 게이트:** 점추정 P > 0이면 `DEV_PASS`(§9 결정 3).
- **수당 시간:** 아레나의 모든 D1B 수와 champion B 수에서 평균과 p95를 구해 비율(D1B / champion B)을 낸다. 한도: 평균 ≤ 1.5, p95 ≤ 1.5
  (V9-D-CONFIRM-1과 같음, §9 결정 5). 경로별 평균 · p95도 기록한다.

| 상황 | 판정 |
|---|---|
| `NO_HEADROOM` | `NO_HEADROOM` (아레나 없음) |
| `DEV_FAIL` | `NOT_STRONGER_DEV` |
| p ≤ 0.025, 시간 한도 안 | **`STRONGER`** |
| p ≤ 0.025, 시간 한도 넘음 | `STRONGER_COST_EXCEEDED` (다음 행동은 사용자가 정함) |
| 그 밖, 상한(97.5 백분위수) < 0 | `WEAKER` |
| 그 밖 | `NOT_ESTABLISHED` |

- 개발 아레나 결과는 확증 판정에 넣지 않는다.
- **검출력(확증):** 쌍 sd 0.19–0.27(SE 0.55–0.78%p)에서 실제 +2%p면 약 73–95%, +3%p면 약 97% 이상. V9-D1의 H3 효과(+4.27%p)의 절반만
  남아도 검출된다.
- **서술(판정에 쓰지 않음):** D1B의 경로별 개입 수(tree veto 교체, stage 교체), 교체가 있었던 판의 결과, headroom 수치와 아레나 결과의 관계.
- **`STRONGER`이면:** D1B(N3 + B1 b + V9-D1 규칙)를 큰 망 champion으로 다음 계약에서 쓴다. 동결 엔진 버전으로 만드는 것은 별도 단계다.
  canonical은 바뀌지 않는다.

## 7. 예상 시간 (데스크톱, 8 worker, fast7g)

| 단계 | 시간 | 근거 |
|---|---|---|
| prepare | 약 10분 | VR prepare + D1B fast5 스모크 |
| headroom | 약 10–30분 | 약 8,800회 검사, E1의 vct2 검사 p95 0.87초 기준 8 worker |
| g0 | 약 12분 | VR g0 11.5분 |
| r1 | 약 75–85분 | VR r1 fast5 53.6분 + fast7g 16.5분, D1 검사 비용 약 +4–10% |
| arena-dev + R3 | 약 70–80분 | VR 63분 + R3 9분 |
| arena-confirm + R3 | 약 6.5–7시간 | VR 387분 + R3 23분 |
| 합계 | 약 10–10.5시간 (`NO_HEADROOM`이면 약 30–50분, `DEV_FAIL`이면 약 3–3.5시간) |
| `R1_FAIL`(fast5 아레나) | 개발 약 3.5시간, 확증 약 21시간 |

## 8. 위험과 한계

- **여유가 작을 수 있다:** N3는 H3보다 전술 실수를 덜 할 가능성이 크다. headroom이 이것을 싸게 거른다. 단 headroom은 "끼어들 자리"만
  세고, 대체 수가 이기는지는 아레나만 안다.
- **fast7g에서의 동치:** fast7의 C solver는 TB-V3 경로에서 인증됐고 V9-D1의 `RelevanceSelectiveSolver` 경로에서는 처음이다. r1이
  이것을 확인하고, 실패하면 fast5로 간다(느리지만 정확).
- **시간:** H3에서는 D1이 1.04배였다. 큰 망에서는 트리 시간이 더 길어 D1 검사의 상대 비용은 작을 것으로 보지만, fast7g에서 트리가
  빨라진 만큼 비율이 커질 수 있다. 한도(1.5)를 넘으면 `STRONGER_COST_EXCEEDED`로 따로 적는다.
- **E1 전술 비퇴보를 다시 재지 않는다:** V9-D1의 solver는 동결되어 있고 두 계약에서 `unsound_witness` 0, 잘못된 veto 0이었다. 모델이
  바뀌어도 패배 증명의 건전성은 solver의 성질이라서 다시 재지 않는다(§9 결정 4). 대신 headroom과 아레나 개입 기록을 서술한다.
- **장시간 실행:** VR과 같은 감시를 둔다(VR은 메모리 · 멈춤 문제 없이 끝났다).

## 9. 결정이 필요한 항목

1. **비교 조건:** D1B 대 champion B, 같은 모델 · 같은 S400. (권고: 이대로)
2. **headroom 게이트:** B4 검증 run 300판에서 D1 검사가 패배를 증명한 수가 나온 대국이 5판 이상이면 진행. (권고: 5판. 대안: 게이트 없이
   서술만, 또는 10판)
3. **개발 게이트:** 200쌍, 점추정 P > 0. (권고: 이대로, BIGNET-VR-1과 같음)
4. **E1 재측정:** 하지 않는다. (권고: 하지 않음. 대안: 새 E1 표본으로 재측정, 약 +3–5시간)
5. **시간 한도와 같은 시간 아레나:** 평균 · p95 ≤ 1.5를 `STRONGER`의 조건으로 두고, 같은 시간 아레나는 하지 않는다. (권고: 이대로)
6. **확증:** 1,200쌍(새 suite 둘), 단측 α 0.025. (권고: 이대로)
7. **`STRONGER`이면:** D1B를 큰 망 champion으로 다음 계약에서 쓴다. canonical은 그대로. (권고: 이대로)
8. **새 factory `analysis.tb_v3_bignet_d1`과 AGENTS.md §1 한 줄, 도구 T-026.** (권고: 승인)

## 10. 도구 (T-026, 승인 뒤)

- `src/analysis/tb_v3_bignet_d1.py`(§4), `src/hybrid/bignet_d1_seeds.py`(suite 셋, 아레나 시드 셋, bootstrap 시드, G2 8800 게임 10–70;
  모든 기존 등록부와 `conflicts()` 0), `scripts/bignet_d1.py`(단계, verify, write-contract; BIGNET-VR-1 도구 구조를 따르고 headroom
  단계를 더함), `scripts/bignet_d1_run.sh`, 시험 둘, AGENTS.md §1 한 줄.
- 고정 파일 수정 없음. BIGNET-VR-1과 B4 도구는 import만 한다.

## 11. 리뷰

(아직 없음)
