# BIGNET-D1-1 초안: V9-D1 탐색 규칙을 champion B에 얹기 (여유 진단 → 개발 → 확증)

- 상태: **초안 v2.1, §9 결정 8개 권고대로 승인 (사용자 카드 2026-12-30 15:03 KST).** v1 설계 리뷰(Antigravity, BLOCK 2B / 3M / 3m / 1n)와
  v2 재리뷰(BLOCK 1M / 3m) 반영, v2.1 재확인 PASS(§11). 다음: 도구 T-026, 코드 리뷰, 계약 JSON.
- 근거: `docs/h7r/v9/BIGNET-VR-1-result.md` §3–§4(외부 리뷰 두 건이 모두 1순위로 꼽음), `docs/h7r/v9/V9-D-CONFIRM-1-result.md`
  (V9-D1 `CONFIRMED`), `docs/h7r/v9/BIGNET-B3-1-result.md`(champion B `BIGNET_STRONGER`). 사용자 선택: 카드 2026-12-30 03:34 KST.
- 이름: 계약 `BIGNET-D1-1`, 도구 T-026, factory `analysis.tb_v3_bignet_d1`(bignet_* factory 규칙).

## 0. 한 줄 요약

신경망은 그대로 두고, H3에서 +4.27%p가 확증된 **V9-D1 탐색 규칙**(선택적 depth-2 패배 검사와 대체 방어수)을 champion B(N3 + B1 b)에
얹은 **D1B**를 만든다. 모든 대국은 **fast5**(V9-D1이 인증된 런타임)에서 둔다. 먼저 B4 자가대국의 국면에서 D1B가 실제로 수를 바꾸는지
재고(여유 진단), 바꾸는 자리가 있으면 새 suite 200쌍의 개발 아레나, 통과하면 다른 새 suite 1,200쌍의 확증 아레나로 champion B와
맞붙인다. 새 학습과 새 자가대국은 없다.

## 1. 질문과 범위

- 질문: 같은 모델(N3 + B1 b)과 같은 S400에서, V9-D1 규칙을 얹은 D1B가 champion B보다 강하고, 수당 시간이 거의 늘지 않는가?
- 범위: V9-D1의 규칙을 바꾸지 않고 그대로 쓴다(`analysis.v9_d1.assemble`, `D_CONFIG`, `RelevanceSelectiveSolver`, 예산 20k / 20k / 50k).
  바뀌는 것은 모델(H3 + H6 v3 → N3 + B1 b)뿐이다. 런타임은 V9-D1과 같은 fast5다.
- 범위 밖: D 규칙의 조정, fast6 / fast7 / fast7g 위의 V9-D1(아래), 같은 시간 아레나(시간 한도 안이면 필요 없다고 본다, §9 결정 5),
  canonical 변경. `STRONGER`여도 canonical(TB-V3 + H3 / H6 v3)과 웹, 벤치마크는 바뀌지 않는다.
- **왜 fast7g가 아닌가 (v1 리뷰 blocker 2건, 코드에서 확인):** fast7g는 fast6 위에 서는데, 동결된 `rt30/fast6.py`는 설치되는 순간
  V9-D1을 막는다(`_guard_v9_d1`: `analysis.v9_d1` import를 거부하고, 이미 올라온 `assemble`, `make_v9_d1_agent`, `install_runtime`,
  `V9D1Agent.select_move`를 거부 함수로 바꾼다; `tb_v3_fast6.check_bound`가 이를 매번 요구). 또 동결된 `rt30/fast7.py`의
  `stray_aliases` / `spread_aliases`는 `analysis.v9_relevance`가 `threats`에서 import한 `_board_key`, `ordered_moves`를 거부한다.
  두 파일 모두 런타임 hash에 묶여 고칠 수 없다(AGENTS.md §1: "CPU, SER5 and V9-D1 use need their own steps"). fast7g 위의 V9-D1은
  별도 런타임 단계가 필요하고, 그것은 D1B가 이 계약에서 이긴 뒤에 할 일로 둔다(§9 결정 2).

## 2. 근거

| 항목 | 값 |
|---|---|
| V9-D1 확증 (H3 + H6 v3, S400, fast5, 1,200쌍) | P **+4.27%p**, 단측 하한 +3.40%p, 시간비 평균 1.039 / p95 1.016, E1 구제 18/18(TB-V3 15/18), 잘못된 veto 0 |
| 점수가 갈린 쌍 | V9-D1 136 유리 / 17 불리 (VW는 116 / 120) |
| V9-D1의 실제 교체 (확증 아레나 D1 쪽, tree + stage4 / 5 30,267수) | tree: 처음 수가 패배 증명 347수 중 교체 173수, stage4 / 5: 패배 증명 2,832수 중 교체 523수. 교체 합계 696수(2.30%). TB-V3 자신의 tree veto 교체는 75수(20,579수 중)라 D1이 새로 더한 교체는 약 621수(2.05%) |
| champion B | B3에서 H3 + C5보다 같은 수 +7.04%p, 같은 시간 +5.00%p |
| 아직 모르는 것 | N3가 H3보다 전술 실수를 덜 한다면 D1이 수를 바꿀 자리가 줄어든다. 큰 망 위에서는 한 번도 재지 않았다 |

V9-D1의 이득은 "수를 많이 바꾸는 것"이 아니라 "패배가 증명된 수를 살아 있는 수로 바꾸는 것"에서 왔다(쌍 결과가 한쪽으로 쏠림).
패배가 증명돼도 모든 방어가 패배인 국면(stage 쪽의 약 81%)에서는 아무것도 바꾸지 못한다. 그래서 여유 진단은 패배 증명 수가 아니라
**실제 교체 수**를 센다(§5).

## 3. 고정할 것

| 항목 | 값 |
|---|---|
| champion B | policy N3 `runs/h7r/BIGNET-B0-1/n3/e10/best.pt` (`dc3aea8b…`), value B1 b `runs/h7r/BIGNET-B1-1/b/sp/best.pt` (`d2d784cb…`), 고정 TB-V3 |
| D1B | 같은 두 모델, 엔진 `E4v2AttackAgent(V9D1Agent(MCTSV8Agent(TB_V2_VALUE, S400, root_vct2_check=False)))` = `v9_d1.assemble` |
| D 규칙의 신원 | `v9_d1.engine_hash()` = `v9_d1_frozen.ENGINE_HASH` (`e0d5cb2c…`), `v9_d1_frozen.check_identity()` 통과(코드 manifest 포함) |
| 예산 | S400(factor 8), 양쪽 같음 |
| 런타임 | **fast5만** (양쪽, 모든 단계). fast6 / fast7 binding이 있는 worker는 거부 |
| 입력 기록 | BIGNET-B4-1 `selfplay.json`(검증 run 300판 journal SHA `66c7a8d6…`), V9-D-CONFIRM-1 `judge.json`(`CONFIRMED`)과 그 계약의 엔진 해시 |
| 판 사이 캐시 비우기, 메모리 점검(MemTotal 18 GiB), 30분 멈춤 감시 | BIGNET-B4-1 §8.1과 같다(exit 2 / exit 3, 기록 없음) |

## 4. factory: `analysis.tb_v3_bignet_d1`

- 고치지 않는 파일: `v9_d1.py`, `v9_relevance.py`, `v9_d1_frozen.py`, `v9_d1_runtime.py`(V9-D1 동결), `tb_v3_bignet_b4.py`(B4 계약),
  `rt30/*`과 `tb_v3_fast*.py`(런타임). 새 모듈은 이들을 import만 한다.
- 런타임: fast5만 받는다. 설치는 B4 factory의 `install('fast5')`(fast4 → fast5, 그리고 fast6 / fast7 binding이 없음을 확인; 내용은
  `v9_d1.install_runtime`과 같다). 에이전트를 만들 때마다 B4 factory의 `check_runtime('fast5')`를 부른다(TB-V3 신원과 설정,
  `track_b_guard.check_runtime_sources`, fast4 / fast5 원천과 binding, fast6 / fast7의 frozen binding과 미설치).
- 역할 둘:
  - `champion`: B4 factory의 champion 규칙과 조립 그대로(`tb_v3_bignet_b4._build`, fast5).
  - `d1`: 모델 적재와 검사는 B4 champion과 같고(`check_models('champion', …)`, `check_expected`), 조립 전에 `v9_d1_frozen.check_identity()`,
    `v9_d1.check_config()`를 부른 뒤 `v9_d1.assemble(policy, leaf, seed, 8)`로 만든다. `v9_d1.make_v9_d1_agent`는 부르지 않는다
    (canonical 모델만 받는다).
- **조립 검사(두 겹 풀기):** `d1`이면 `type(agent).__name__ == 'E4v2AttackAgent'`, `agent.base`가 `V9D1Agent`, `agent.base.base`가
  `MCTSV8Agent`이고 `root_vct2_check is False`, `(simulations, tactical_simulations) == (400, 800)`, `agent.base.check_budget ==
  v9_d1.CHECK_BUDGET`. `champion`이면 B4와 같은 한 겹 검사. 예산은 상수가 아니라 조립된 agent에서 읽는다(`bn.agent_budget`은 한 겹만
  풀므로 쓰지 않는다).
- **신원:** 각 쪽의 `side_info`에 모델 SHA, `engine_id`, `engine_hash`(champion은 `tb_v3.ENGINE_HASH`(`tb_v3.check_identity()` 통과), d1은 `v9_d1.engine_hash()`),
  런타임 `fast5`와 `tb_v3_fast5.runtime_hash(device)`, 예산을 넣는다. 두 쪽의 `engine_hash`가 같으면 거부한다. fast5라 인증 키는 없다.
- AGENTS.md §1에 한 줄 추가: "BIGNET-D1-1 runs V9-D1's rules (`v9_d1.assemble`, unchanged) with champion B's models only through
  `analysis.tb_v3_bignet_d1` (S400, fast5 only: fast6 refuses V9-D1 and fast7 refuses `v9_relevance`'s aliases); the frozen V9-D1
  engine is still built only by `make_v9_d1_frozen_agent`; only `bignet_d1` tools may use it; never canonical."

## 5. 단계

1. **prepare:** 입력 SHA 대조(모델 넷, 입력 기록, B4 검증 run journal), `bignet_b4.py verify --stage selfplay --records-only`(통과),
   V9-D-CONFIRM-1 judge가 `CONFIRMED`이고 그 계약의 엔진 해시가 `v9_d1_frozen.ENGINE_HASH`, `v9_d1_frozen.check_identity()`, fast5
   런타임 확인(binding, 원천, CUDA 가용성, `tb_v3_fast5.runtime_hash('cuda') == v9_d1_frozen.CERTIFIED['fast5_runtime_hash_cuda']`;
   fast6g / fast7g의 고정 CUDA 환경(`PINNED_ENVIRONMENT`)은 이 계약과 무관해 검사하지 않음), 메모리 점검, 스모크 2판(champion B 대 D1B 한 판씩 흑백을 바꿔, G2 시드 8800의 게임 70:
   공식 표본 밖; 검사용 모델과 CUDA 캐시를 비운 뒤, 새 spawn worker에서).
2. **headroom (여유 진단):** B4 검증 run 300판에서, 샘플링 구간(오프닝 뒤 처음 4수, `h7c_targets.SAMPLE_PLIES`) 밖이고 기록된 경로가
   `tree`, `stage4`, `stage5`인 국면마다(경로 합계 8,821수에서 샘플링 1,138수 안의 것을 뺀 약 7,600–7,700국면), 그 수를 두기 전 국면에서
   **실제 D1B 에이전트로 한 수를 탐색한다**(fast5, S400, 국면마다 새 에이전트, 시드는 `seeds`가 국면 번호로 정함).
   - 이렇게 하면 D1의 실제 경로(트리 veto의 루트 순위와 TB-V3 루트 검사, stage의 V7 수와 V8-A 검사)를 그대로 쓴다. 자가대국 기록에는
     `v8_v7_move`, `v8_root_checked`, `v8_vct_checked`가 없어서 오프라인 근사는 하지 않는다(v1 리뷰 major).
   - **세는 것 (D1이 새로 더하는 교체만, v2 재리뷰 major):** D1B는 TB-V3의 tree veto를 끄고(`root_vct2_check=False`) 같은 예산의
     자기 veto로 바꾸므로, `switched == True`에는 TB-V3도 했을 교체가 섞여 있다. 또 E4v2 공격수가 D1의 결과를 덮어쓴 수(`e4 == True`)는
     D1의 교체가 버려진 것이다. 그래서:
     - 유효 교체: `switched and not e4`.
     - stage4 / stage5의 유효 교체는 TB-V3에 없는 검사라 모두 새 교체(`S_stage`).
     - tree의 유효 교체는 그 국면에서 D1B 바탕 탐색이 고른 수(`d1_info['base']['move']`, TB-V3가 veto 전에 고르는 수와 같다)를 TB-V3의
       solver로 한 번 더 검사한다: `v9_d1.run_check(game, chosen, v9_d1.CHECK_BUDGET, solver_cls=selective_vct.SelectiveSolver,
       replay_k=None)`(TB-V3 `_vct2_veto`와 같은 solver와 예산 20k / 20k / 50k). `UNSAFE`가 아닐 때만 새 교체(`S_tree_new`). `UNSAFE`이면
       TB-V3도 그 수를 버렸을 것이므로 새 교체로 세지 않는다(보수적).
     - 패배 증명만 되고 바뀌지 않은 국면(모든 방어가 패배)은 따로 센다.
   - 기록: 국면 수, 다시 탐색한 경로별 수(기록된 경로와 다를 수 있다), 처음 수 패배 증명 수, `S_all`(모든 `switched`), E4가 덮은 수,
     `S_stage`, `S_tree_new`, TB-V3도 버렸을 tree 교체 수, 새 교체가 있었던 대국 수, `order_error` 수, 수당 시간(D1 검사 시간 따로).
   - 판정: **`S_new = S_stage + S_tree_new ≥ 15`이면 `HEADROOM`**, 아니면 `NO_HEADROOM`(§9 결정 3). 근거: H3에서 V9-D1이 tree + stage4 / 5
     수에 새로 더한 교체는 약 2.05%였다(§2). 같은 비율이면 약 7,650국면에서 약 157수다. 15는 그 약 10%로, 이보다 적으면 아레나에서
     효과를 잴 수 없다고 본다. `S_all`과 E4가 덮은 수는 서술로만 남긴다.
   - fast5 worker 8개, 국면 단위 재개 journal(실험 SHA와 입력 SHA에 묶음). 이것은 대국이 아니므로 아레나 표본에 들어가지 않는다.
3. **suites:** 새 O1 suite 셋. 개발 `O1-d1-d` 200개, 확증 `O1-d1-a`, `O1-d1-b` 각 600개. O1 규칙(`SUITE_RULE`), D4 대칭 제외는
   BIGNET-VR-1의 목록에 VR suite 셋(`O1-vr-d/a/b`)과 VR 계약 폴더를 더한 것, 새 suite끼리도 제외. 시드는 T-026이 `bignet_d1_seeds`에 두고
   `conflicts()`로 확인한다. 세 파일은 suites 기록과 함께 커밋한다.
4. **arena-dev:** `O1-d1-d` 200쌍(400판), D1B 대 champion B, fast5.
5. **judge-dev:** `DEV_PASS` / `DEV_FAIL` (§6).
6. **arena-confirm:** `DEV_PASS`면 `O1-d1-a`, `O1-d1-b` 각 600쌍, fast5. `DEV_FAIL`이면 대국 없이 `SKIPPED`.
7. **judge:** 최종 판정(§6).

- **대국 루프 (v1 리뷰 major):** `h7c_arena.play_game`은 상대 쪽 수당 시간과 `d1_info`를 남기지 않는다. 그래서 `bignet_d1`이 자기 루프를
  둔다(`v9_d_confirm.play_game`처럼): 양쪽 모든 수에 `ply`, `side`, `engine`, `route`, `seconds`를 남기고, D1B 쪽 수에는
  `v9_d1.compact_info`를 남긴다. 판 사이에 두 leaf의 캐시를 비운다(B4와 같음).
- **비교할 때 시간 빼기:** `compact_info`의 `checks`는 리스트이고 다섯째 칸(인덱스 4)이 초다. 기록을 다시 계산하거나 비교할 때(verify,
  스모크 재현)는 dict 키 `seconds`, `game_seconds`와 함께 `checks[*][4]`, `replay_seconds`를 뺀다.
- **R3와 g0 / r1이 없는 이유:** 모든 대국이 fast5(정확한 기준 런타임)라 다른 런타임과 대조할 것이 없다.
- **멈춤 규칙:** 어느 단계든 `STOP_RUNTIME` / `STOP_ILLEGAL`이면 그 단계 기록만 남기고 러너가 멈춘다. exit 2 / 3은 기록 없이 끝나고
  다시 돌리면 이어 간다. `NO_HEADROOM`이면 suites부터 arena-confirm까지 모두 `SKIPPED`로 기록하고 judge가 `NO_HEADROOM`을 기록한다.
  `DEV_FAIL`이면 arena-confirm이 `SKIPPED`, judge가 `NOT_STRONGER_DEV`.

## 6. 판정

- **통계:** P = D1B 점수 − 0.5(쌍 점수 평균), 쌍 단위 percentile bootstrap 20,000회(확증은 suite 층화 50:50),
  p = (1 + #{P* ≤ 0}) / (1 + B). BIGNET-VR-1과 같다.
- **먼저 확인 (fail-closed):** 반칙, 신원 오류는 `STOP_*`이고 판정하지 않는다.
- **개발 게이트:** 점추정 P > 0이면 `DEV_PASS`(§9 결정 4).
- **수당 시간 (v1 리뷰 major):** 표본은 **arena-confirm의 모든 수**(D1B 쪽 수 대 champion B 쪽 수). 평균과 p95(V9-D-CONFIRM-1과 같은
  정확 백분위 식 `ratio_exact`)의 비율 D1B / champion B. 한도: **평균 ≤ 1.15, p95 ≤ 1.25**(§9 결정 5). 경로별 평균 · p95도 기록한다.
  H3에서는 1.039 / 1.016이었고, fast5에서 큰 망의 트리 시간이 길어 D1 검사의 상대 비용은 그보다 작을 것으로 본다.

| 상황 | 판정 |
|---|---|
| `NO_HEADROOM` | `NO_HEADROOM` (아레나 없음) |
| `DEV_FAIL` | `NOT_STRONGER_DEV` |
| p ≤ 0.025, 시간 한도 안 | **`STRONGER`** |
| p ≤ 0.025, 시간 한도 넘음 | `STRONGER_COST_EXCEEDED` (같은 시간 확인을 따로 한 뒤 채택 여부를 정한다) |
| 그 밖, 상한(97.5 백분위수) < 0 | `WEAKER` |
| 그 밖 | `NOT_ESTABLISHED` |

- 개발 아레나 결과는 확증 판정에 넣지 않는다.
- **검출력(확증):** 쌍 sd 0.19–0.27(SE 0.55–0.78%p)에서 실제 +2%p면 약 73–95%, +3%p면 약 97% 이상. V9-D1의 H3 효과(+4.27%p)의 절반만
  남아도 검출된다.
- **서술(판정에 쓰지 않음):** D1B의 경로별 교체 수와 교체가 있었던 판의 결과, 교체 수의 최종 상태(`SAFE` / `UNKNOWN`) 비율,
  `order_error` 수(0이어야 정상), headroom의 S와 아레나 교체 비율의 관계.
- **`STRONGER`이면:** D1B(N3 + B1 b + V9-D1 규칙)를 큰 망 champion으로 다음 계약에서 쓴다. 동결 엔진 버전(그때 E1 재측정)과 fast7g 위
  V9-D1 런타임 단계는 별도 단계다. canonical은 바뀌지 않는다.

## 7. 예상 시간 (데스크톱, 8 worker, fast5)

fast5는 fast7g보다 약 3.2배 느리다(VR r1: 53.6분 대 16.5분, 같은 60판).

| 단계 | 시간 | 근거 |
|---|---|---|
| prepare | 약 10–15분 | 스모크 2판 fast5 |
| headroom | 약 2.5–3.5시간 | tree 약 5,300국면 × 약 16초(B2의 큰 망 fast5 tree 수 평균 16.00초) + stage4 / 5 약 2,350국면 × 약 0.6초, D1 검사 포함, / 8 worker. tree 새 교체 확인은 수십 회라 1분 안 |
| suites | 약 1분 | VR와 같음 |
| arena-dev | 약 3.5시간 | VR 63분 × 3.2, D1 약 +4% |
| arena-confirm | 약 21–22시간 | VR 387분 × 3.2, D1 약 +4% |
| 합계 | 약 28–29시간 (`NO_HEADROOM`이면 약 3–4시간, `DEV_FAIL`이면 약 6.5–7시간) |

## 8. 위험과 한계

- **여유가 작을 수 있다:** N3는 H3보다 전술 실수를 덜 할 가능성이 크다. headroom이 이것을 약 3시간에 거른다. headroom은 "바꾸는 자리"만
  세고, 바꾼 수가 이기는지는 아레나만 안다.
- **headroom 국면의 대표성:** champion B 자가대국 국면이라 D1B 대 champion B 대국의 국면과 분포가 조금 다르다. 다시 탐색하므로 기록된
  수와 다른 수가 나올 수 있고, 그 경우에도 D1B 자신의 수에 대한 교체를 센다.
- **시간:** fast5 전용이라 확증이 약 21시간이다. B4(약 23시간), VR(문제없음)과 같은 감시를 둔다.
- **E1 전술 재측정을 하지 않는다:** 패배 증명의 건전성(`unsound_witness`, 잘못된 veto)은 동결 solver의 성질이라 모델이 바뀌어도 같다
  (두 계약에서 0). 구제율과 veto recall은 모델의 루트 순위와 예산에 따라 달라지므로, 그 효과는 이 계약에서는 아레나가 직접 재고,
  `order_error`와 교체 수의 `SAFE` / `UNKNOWN` 비율을 서술로 남긴다. E1은 나중에 엔진을 동결하는 단계에서 다시 잰다(§9 결정 6).

## 9. 결정이 필요한 항목

1. **비교 조건:** D1B 대 champion B, 같은 모델 · 같은 S400. (권고: 이대로)
2. **런타임:** 모든 대국을 fast5에서 둔다(약 28–29시간). fast7g 위의 V9-D1은 별도 런타임 단계(새 런타임 모듈과 G0 / G1 / G2 게이트, 데스크톱
   약 3–5시간 + 구현)가 필요하므로, D1B가 이 계약에서 이긴 뒤에 연다. (권고: fast5. 대안: 런타임 단계를 먼저 하고 이 계약을 fast7g로,
   전체가 며칠 늦어지고 D1B가 지면 헛일이 된다)
3. **headroom 게이트:** D1이 새로 더한 교체 `S_new ≥ 15`(H3 비율이면 약 157). (권고: 15. 대안: 게이트 없이 서술만, 또는 30)
4. **개발 게이트:** 200쌍, 점추정 P > 0. (권고: 이대로, BIGNET-VR-1과 같음)
5. **시간 한도:** 평균 ≤ 1.15, p95 ≤ 1.25를 `STRONGER`의 조건으로, 같은 시간 아레나는 하지 않는다. 넘으면 `STRONGER_COST_EXCEEDED`.
   (권고: 이대로)
6. **E1 재측정:** 하지 않는다(엔진 동결 단계에서). (권고: 하지 않음. 대안: 새 E1 표본으로 재측정, 약 +3–5시간)
7. **확증:** 1,200쌍(새 suite 둘), 단측 α 0.025. **`STRONGER`이면** D1B를 큰 망 champion으로 다음 계약에서 쓰고 canonical은 그대로.
   (권고: 이대로)
8. **새 factory `analysis.tb_v3_bignet_d1`과 AGENTS.md §1 한 줄, 도구 T-026.** (권고: 승인)

## 10. 도구 (T-026, 승인 뒤)

- `src/analysis/tb_v3_bignet_d1.py`(§4), `src/hybrid/bignet_d1_seeds.py`(headroom 국면 시드, suite 셋, 아레나 시드 셋, bootstrap 시드,
  스모크 G2 8800 게임 70; 모든 기존 등록부와 `conflicts()` 0), `scripts/bignet_d1.py`(prepare, headroom, suites, arena-dev, judge-dev,
  arena-confirm, judge, verify, write-contract; 자기 대국 루프, BIGNET-VR-1 도구의 기록 · 재개 · 멈춤 구조를 따름),
  `scripts/bignet_d1_run.sh`, 시험 둘, AGENTS.md §1 한 줄.
- 고정 파일 수정 없음. BIGNET-VR-1, B4, V9-D1 도구는 import만 한다.

## 11. 리뷰

- 2026-12-30, Antigravity, v1 설계 리뷰 BLOCK (blocker 2, major 3, minor 3, nit 1). v2 반영:
  - blocker 1, 2 (fast6의 V9-D1 차단, fast7의 `v9_relevance` alias 거부): 코드에서 확인(`rt30/fast6.py` `_guard_v9_d1`, `rt30/fast7.py`
    `stray_aliases` / `spread_aliases`, `v9_relevance.py:25`). 모든 대국을 fast5로(§1, §3, §4, §7), g0 / r1 / R3 삭제, §9 결정 2.
  - major 3 (headroom이 바꿀 수 없는 강제 패배까지 셈): 오프라인 근사 대신 국면마다 실제 D1B로 탐색해 `switched`만 세는 방식으로(§5 2).
  - major 4 (`d1_info` 비교, 상대 시간, 신원, 두 겹 예산 검사): 자기 대국 루프, `checks[*][4]` 빼기, 쪽별 엔진 신원, 두 겹 조립 검사(§4, §5).
  - major 5 (시간 한도 1.5가 너무 넓음): 평균 ≤ 1.15, p95 ≤ 1.25, 표본은 arena-confirm, 정확 백분위 식(§6).
  - minor 6 (`NO_HEADROOM` 뒤 단계): suites부터 `SKIPPED`로 통일(§5). minor 7 (E1 생략 근거): §8 문구 수정. minor 8 (국면 수): 약
    7,600–7,700으로. nit 9 (스모크 프로세스): 둘 다 fast5, 새 spawn worker(§5 1).
- 2026-12-30, Antigravity, v2 재리뷰 BLOCK (major 1, minor 3). v1 지적 9건은 반영 확인. v2.1 반영:
  - major 1 (headroom의 `switched`에 TB-V3도 했을 tree veto와 E4가 덮은 수가 섞임): 유효 교체 `switched and not e4`, tree는 TB-V3의
    `SelectiveSolver`(같은 예산)로 바탕 수를 다시 검사해 `UNSAFE`가 아닐 때만 새 교체, 게이트 `S_new = S_stage + S_tree_new ≥ 15`(§5 2).
    TB-V3 `_vct2_veto`가 D1과 같은 예산(20k / 20k / 50k, `tb_v2_value.TB_V2_VALUE`)임을 확인.
  - minor 2 (headroom 시간과 H3 기준 분모): tree 수 평균 16.00초(B2 fast5) 기준 약 2.5–3.5시간, 기준은 tree + stage 30,267수 중 새 교체
    2.05%(약 157수의 10%)로 정정(§2, §5, §7).
  - minor 3 (fast5 계약의 "고정 CUDA 환경"): `v9_d1_frozen.CERTIFIED`의 fast5 런타임 해시 대조로 명시(§5 1).
  - minor 4 (런타임 검사 목록 누락): B4 factory의 `check_runtime('fast5')`로 통일(§4).
- 2026-12-30, Antigravity, v2.1 재확인 PASS (지적 없음, `a7ad387..ca38a91`).
