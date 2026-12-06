# V9-D0-1: 후보 D(relevance zone) 오프라인 선별 계약 (승인, 실행 완료: `D0_PASS`)

- **결과 (2026-12-06): `D0_PASS`.** G-V·G-S·G-R·G-E·G-C 모두 통과(§10). 다음은 D 꾸러미의 단계 2 S400 아레나 계약 초안이다.
- 작성일: 2026-12-06. 상태: **승인 (2026-12-06, §9 4개 항목 전체 승인: 오프라인 선별 절차 추가, G-E +10/+5/퇴보 0 · G-C S400 1.3/1.5 · K=4, stage5 포함, P1 및 V9-TACTICS-1 T2–T6 보류·P2b 종료).**
- **재승인 (2026-12-06, `feat/v9`)**: 승인 커밋 `1499f16`의 실험 SHA는 `0a08c94538d8…`였다. 구현 검토를 반영해 `scripts/v9_d0.py`와 `tests/test_v9_d0.py`가 바뀌어(이 초안도 함께 고침) 실험 SHA가 **`10a5cf835558e48f1c7c8f418db916d4e3320f259735e0cf13c2f85fac0c6f10`**로 바뀌었다. 반영 내용: (1) tree 경로의 B0-50k가 기록된 TB-V3 veto를 그대로 재현하는지 보는 하네스 유효성 검사 G-V와 판정 `D0_INVALID`(§4, §5), (2) stage 방어 순서 계산의 `ValueError`를 기록하고 교체 없이 진행(§4), (3) 재개 행에 실험·manifest SHA를 적고 다른 실험의 행은 거부, 끊긴 마지막 줄은 버림(§6), (4) N에서 G-S가 검사하는 범위를 구현대로 명시(§5). 문턱, K, 예산, 교체 규칙은 바뀌지 않는다. 사용자 지시로 다섯 단계(prepare·unit·mistakes·normal·report) 승인을 **이 실험 SHA에 대해 다시 확인**한다. 이전 SHA로 만든 단계 기록은 없다.
- 개정(2026-12-06, 외부 검토 반영):
  - G-C를 아레나와 같은 식(S400, 평균끼리·p95끼리)으로 바꿨다. 수마다의 비율은 기록 시간이 짧은 stage 수에서 저절로 커진다.
  - G-E의 "lost 증가 ≤ 2"를 "B0 구조 국면의 퇴보 0"으로 바꿨다.
  - 재생 검증을 동결 VCF 솔버의 경로 검증으로 고정했다(반격 4, 금수 막기, 만국 무승부).
  - 보관 목록을 `decision()`의 지역 목록으로 했고, `_vcf_cache`도 채운다.
  - `legal_moves()` 전수 생성 대신 점 단위 검사를 쓰고, 전역 검사는 r′마다 한 번만 한다.
- 근거: `V9-OBSERVE-1` §8. 단계 2 판정은 `OPEN_STAGE2`, C6 → 후보 D였고, 사후 교차 분석과 stage 경로 진단(§8.4)이 붙어 있다. 범주와 후보의 대응은 `V9-ENTRY-2` §2.2, 후보 목록은 `V9-TACTICS-1` §5.1을 따른다.
- 범위: **아레나 없이 CPU로만 측정한다.** 동결 엔진·runtime·모델은 바꾸지 않는다. 새 솔버 파일 하나와 측정 도구만 만들고, 이미 있는 관측 자료(`runs/h7r/V9-OBSERVE-1/`)의 국면을 쓴다. 새 대국은 없다.
- **승인이 필요한 절차 추가:** `V9-ENTRY-2` §2.2는 후보를 아레나로 판정한다고 정했다. 이 계약은 그 앞에 오프라인 선별을 하나 둔다. 선별에서 떨어지면(`D0_REJECT`) 아레나 없이 D를 닫고 다음 후보로 넘어간다. §2.2의 숫자(문턱, 대응표, 순서)는 바꾸지 않는다. 이 추가는 사용자 승인으로만 유효하다.

---

## 0. 질문

같은 노드 예산(TB-V3의 VCT2 예산 50k)에서, relevance zone을 쓰는 깊이 2 솔버(D)가 일반 selective 솔버(B0)보다 결정적 실수를 더 많이 구하는가? 그러면서 증명이 틀리지 않고, 정상 수에서 시간 비 상한 안에 드는가?

## 1. 근거 (`V9-OBSERVE-1` §8, 요약)

- S400-A 결정적 실수 86건 중 81건은 깊이 2에서만 이기는 VCT(WIN_VCT2_ONLY)에 졌다.
  - stage4/5 경로 53건: 깊이 2 검사가 아예 없다.
  - tree 경로 23건: root VCT2 veto가 50k 안에 m을 판정하지 못하고(UNKNOWN) 통과시켰다.
- stage 경로에 일반 selective 깊이 2 검사를 붙이면, S400-A stage 실수 58건 중 다음만큼을 안전한 수로 바꾼다. 50k에서 24건, 500k에서 36건, 2M에서 38건. S50-A 73건에서는 같은 순서로 29, 43, 46건이다.
- **D가 stage 쪽에서 50k로 더 건질 수 있는 상한**은 이 차이다(S400-A +14, S50-A +17). tree 경로 C4-vct2(S400-A 23, S50-A 14)는 현재 50k veto가 하나도 바꾸지 못한 몫이라, 전부 D의 추가 몫 후보다.
- 깊이 2 검사의 비용은 거의 전부 **방어 측 AND 노드**에서 나온다. 공격 측의 위협 수 하나마다, 방어 측의 모든 합법 수(약 200개, `threats.ordered_moves`)에 대해 공격 측 VCF를 한 번씩 찾는다(`ThreatSolver.decision` → `after_move` → `vcf`). 증명에 쓴 VCF 호출 수 중앙값은 1,444.5다.

## 2. 후보 D의 정의 (코드 수준, 사전 고정)

논문 이름(Allis의 dependency-based search, Hex의 relevance zone)은 착안점일 뿐이다(`V9-TACTICS-1`에서는 [요약] 등급). 판정은 아래 명세로만 한다.

### 2.1 메커니즘: 형제 방어 수의 증명 재사용

- **새 파일** `src/analysis/v9_relevance.py`에 `RelevanceSelectiveSolver(SelectiveSolver)`를 둔다. 바뀌는 곳은 `decision` 하나다.
- **보관 목록은 `decision()` 호출마다 새로 만드는 지역 목록이다.** 솔버 전역에 두지 않으므로 다른 분기의 낡은 line을 재생하지 않는다.
- 방어 측 AND 노드(`decision`)에서 방어 수를 `ordered_moves` 순서대로 본다. 앞선 형제 수 r의 결과가 공격 측 VCF 승리(witness `('vcf', line)`)였으면, 그 line을 최근 것부터 **최대 K = 4개** 보관한다. witness가 `five`, `block`, `threat`인 결과는 보관하지 않는다.
- 다음 형제 수 r′마다, 보관한 line을 r′ 뒤 국면에서 최근 것부터 **재생 검증**한다(§2.2).
  - 하나라도 통과하면 r′의 결과를 `(UNSAFE, ('vcf', line))`로 정하고 VCF 탐색을 부르지 않는다.
  - 그 결과를 기존 캐시 두 곳에 같은 형식으로 넣는다: `_after_cache`(키 `(board, to_play, vct_depth, chain)`)와 `_vcf_cache`(키 `(board, 공격 측)`, 값 `(VCF_WIN, line)`).
  - `_vcf_cache`에도 넣는 이유: 같은 국면이 다른 `vct_depth`에서 다시 나와도 VCF를 다시 찾지 않게 하려는 것이다. 재생 검증은 "이 국면에 그 VCF가 있다"는 증명이라 캐시 값으로 맞다.
  - 통과하지 못하면 기존과 똑같이 `after_move`를 부른다.
- 이 장치의 뜻: 증명 line이 r′ 때문에 깨지지 않는다는 것, 곧 r′가 그 증명의 relevance zone 밖이라는 것을 확인한다. 기하학적 영역으로 어림하지 않고, 동결 VCF 솔버의 규칙 함수로 그 경로를 그대로 다시 밟아서 확인한다. 렌주에서는 멀리 놓인 돌도 금수(33·44·장목)나 5의 성립을 바꿀 수 있어, 기하 영역으로는 건전성을 보장하기 어렵다.

### 2.2 재생 검증: 동결 VCF 솔버의 한 경로를 그대로 밟는다

검증기는 동결 VCF 솔버 `search.mcts_v7._find_vcf_recursive`에서 **후보 루프를 line의 수로 고정한 것**이다. 같은 helper(`search.mcts_v5._winning_moves`, `_wins_for_player`, `_is_legal_for_player`, `search.mcts_v7._legal_completions`, `_reverse_four_after_block`)를 같은 순서로 부른다. 그래서 D의 증명 공간은 B0의 VCF 클래스와 정확히 같다. 예를 들어 방어 측의 막는 수가 반격 4를 만드는 경로는 동결 솔버처럼 인정하지 않는다(`threats.py` 모듈 설명). 이 일치가 §5 G-S (b)의 전제다.

r′ 뒤 공격 측 A 차례에서, **r′마다 한 번만** 다음 전제를 확인한다. `not game.done`이고, `_winning_moves(game, A)`와 `_winning_moves(game, D)`가 모두 비어야 한다. 이 두 검사는 기존 `after_move`가 VCF 전에 하는 첫 검사와 같다. 전제가 깨지면 재생하지 않고 `after_move`로 넘긴다.

그다음 보관한 line(공격 수 a₁…aₖ)마다 차례로 다음을 한다.

1. aᵢ가 없으면(line 끝) 실패.
2. `_is_legal_for_player(game, A, aᵢ)`가 거짓이면 실패. 흑의 금수는 점 하나만 검사한다.
3. `_wins_for_player(game, A, aᵢ)`이면 **성공**. aᵢ가 5를 완성한다(흑은 정확히 5).
4. aᵢ를 둔다. completions = `_legal_completions(game, A, aᵢ)`. 비면 실패(4가 아님).
5. completions가 둘 이상이면 **성공**. 한 수로 두 5를 막을 수 없다.
6. block = completions[0]. `_is_legal_for_player(game, D, block)`가 거짓이면 **성공**. 흑의 금수점이라 막을 수 없다.
7. `_wins_for_player(game, D, block)`이면 실패. 막는 수가 D의 5다.
8. block을 둔다. `_reverse_four_after_block(game, D, block)`이면 실패(반격 4). 아니면 i+1로 간다.

- 시험으로 둔 돌은 모두 되돌린다. 보드에 직접 두고 빼며, 동결 솔버의 `placed`와 같은 방식이다. 성공은 `game.done and game.winner == A` 같은 상태로 판정하지 않는다. 위 단계의 helper 결과로만 판정하므로, 만국 무승부가 성공으로 섞이지 않는다.
- **전역 검사를 한 번만 해도 되는 이유:**
  - 동결 솔버는 각 단계에서 `_winning_moves(game, D)`를 판 전체에서 검사한다. 재생에서는 전제(r′ 뒤 D의 5 자리 없음)와 8단계(막는 수가 반격 4를 만들지 않음)가 함께 있으면, 그 검사는 늘 빈 결과다. A의 돌은 D의 5 자리를 만들 수 없기 때문이다.
  - 같은 이유로 A의 즉시 5도 aᵢ를 지나는 자리(4단계)만 보면 된다.
  - 이 동치는 단위 시험에서 판 전체를 검사하는 참조 검증기와 대조해 확인한다(§6 unit).
- **비용:** VCF 노드도 VCF 호출도 쓰지 않는다. `game.legal_moves()` 전수 생성은 쓰지 않는다. 재생 시도 수, 성공 수, 재생한 수의 수, 재생에 쓴 초를 따로 센다.

### 2.3 바꾸지 않는 것

- 공격 측 후보(`threat_moves`)는 그대로 둔다. 공격 측을 줄이는 dependency 가지치기는 넣지 않는다. 탐지율을 낮출 수 있어서다. 방어 측은 여전히 모든 합법 수를 결과로 갖는다. 재생으로 정했든 탐색으로 정했든 마찬가지다.
- 깊이 0·1 솔버, 예산 계수 방식(fast5 VCF 노드, VCF 호출), 캐시 형식, `decision`의 `stop_at_safe` 동작도 그대로다.
- 상태의 뜻도 같다. UNSAFE는 증명, SAFE는 "이 공간(공격 측 위협 수) 안에서 승리를 찾지 못함", UNKNOWN은 예산 컷.
- 예상 성질: D는 같은 예산에서 B0가 UNSAFE로 증명하는 것을 모두 증명한다. 재생은 VCF 호출을 대신할 뿐이고, B0가 VCF 노드 한도 때문에 UNKNOWN으로 남긴 방어 수를 재생으로 UNSAFE로 정할 수는 있다. 이 성질은 §5 G-R로 확인한다.

### 2.4 D를 엔진에 넣는 방식 (단계 2 아레나가 시험할 꾸러미, 여기서는 오프라인으로만 흉내)

| 자리 | TB-V3 | B0 꾸러미 (대조) | **D 꾸러미** |
|---|---|---|---|
| stage4/5 경로 최종 수 | 깊이 1(V8-A)만 | + 깊이 2 검사, E3-S 교체 규칙(`e3_arms.stage_vct2_veto`의 규칙, `SelectiveSolver`) | + 같은 검사와 교체 규칙, 솔버만 `RelevanceSelectiveSolver` |
| tree 경로 root VCT2 veto | `SelectiveSolver` | 그대로 | 솔버만 `RelevanceSelectiveSolver` |
| 예산 | vct2 50k (node_limit 20k, call_limit 20k, node_budget 50k) | stage 검사도 같은 50k | 둘 다 같은 50k |

- C6의 93%가 stage 경로라서, D는 stage 검사를 붙여야 효과가 있다(§8.5). B0 꾸러미는 "stage 깊이 2 검사 신설"의 효과이고, D와 B0의 차이가 "relevance zone"의 효과다. 이 계약은 두 효과를 같은 국면에서 나눠 잰다.
- 교체 규칙은 E3-S 그대로다. 증명되지 않은 첫 수를 두므로 UNKNOWN 수도 고를 수 있다. 변수를 둘로 늘리지 않으려고 고치지 않는다. D가 UNKNOWN을 줄여 이 오선택이 얼마나 주는지는 서술로 기록하고, 남는 몫은 이후 B1 후보로 넘긴다.
- stage5도 D 꾸러미에 넣는다(C6 57건 중 10건이 stage5). 다만 `D0_REJECT`로 다음 후보 T-route:stage4로 넘어가면 stage5는 범위에서 빠진다.

## 3. 자료 (모두 `runs/h7r/V9-OBSERVE-1/`, prepare가 SHA-256 고정)

- `samples.json`, `replay.jsonl`, `observe-S400.jsonl`, `observe-S50.jsonl` (V9-OBSERVE-1의 prepare·replay·observe 기록에 적힌 SHA와 대조한다).
- **M (실수 국면):** S400-A·S50-A의 결정적 실수 중 stage4/5·tree 경로 전부. stage 131건(S400-A 58, S50-A 73), tree 48건(S400-A 28, S50-A 20), 합계 179건.
  - 안전한 대안 집합 A와 미확정 집합 A_unknown은 observe 기록의 `safe_alternatives`, `unknown_alternatives`를 쓴다.
- **N (정상 국면):** 1,085판의 진 쪽 모든 차례 가운데 replay에서 재현된(`matched`) 수. 검사는 경로가 stage4·stage5·tree인 수에만 돌리고, 그 밖의 경로(own_vcf, own_vct, stage1–3)는 추가 시간 0으로 G-C 분모에 넣는다. 실제로 둔 수와 기록된 시간(`seconds`)을 쓴다. G-C 판정은 S400 묶음(S400-A·S400-B)만, S50 묶음은 서술용이다. 수는 prepare에서 세어 기록한다. 참고로 S400-A의 기록 시간은 stage4 중앙값 0.15초, stage5 0.25초, tree 4.39초다.
  - N 가운데 m보다 앞선 수(손실 꼬리 밖)는 "아직 지지 않은 국면의 수"라 오경보 점검에 쓴다(§5 G-S, G-C).

## 4. 측정 (국면마다, 결정적, 시간 제한 없음)

- **stage 국면:** 실제 수 x에 대해 B0-50k와 D-50k로 깊이 2 검사를 한다. UNSAFE면 같은 솔버·예산으로 E3-S 교체 규칙을 돈다. 방어 순서는 `e3_arms.stage_defense_order`, v7 수는 V8-A가 처음 검사한 수, V8-A UNSAFE 수와 즉시 지는 수는 건너뛴다.
- **tree 국면:** root VCT2 veto를 B0-50k와 D-50k로 다시 계산한다. 자식 순서는 replay diagnostics의 `v8_root_visits`로 만든 `mcts_v8._root_order`, 최대 4자식이다. V8-C UNSAFE 수와 즉시 지는 수는 건너뛴다. `mcts_v8._vct2_veto`와 같은 규칙이다.
  - **재현 검사:** TB-V3는 같은 솔버·예산으로 이 veto를 이미 돌렸다. 그래서 B0-50k의 검사 목록(수와 상태, 순서대로)은 diagnostics의 `v8_vct2_checked`와 같아야 하고, 최종 수는 실제로 둔 수(M에서는 m)와 같아야 한다. 국면마다 `b0_tree_reproduction`으로 기록한다(§5 G-V).
- **stage 방어 순서 오류:** `e3_arms.stage_defense_order`가 `ValueError`를 내면 교체 없이 실제 수를 유지하고 `order_error`로 기록한다. 판정에는 쓰지 않고 건수를 서술로 보고한다.
- **기록:** 상태, 노드, VCF 호출, 재생 시도·성공, 초(CPU), 교체 수와 그 상태.
- **M의 교체 결과:** 고른 수가 A에 있으면 `rescued`, A_unknown에 있으면 `unresolved`, 그 밖이면 `lost`. m을 증명하지 못하면 `not_detected`, 증명했지만 교체 후보가 없으면 `kept_m`.
- **참조 R:** M에서는 B0-2M(node_limit 100k, call_limit 100k, node_budget 2M)을 함께 돌린다. D의 UNSAFE마다 truth(`h7_e4_truth.solve`, DEFAULT 예산)를 돌린다. 이미 V9-OBSERVE-1이 판정한 국면은 그 결과를 쓴다.

## 5. 판정 (사전 고정, 위에서부터)

| # | 항목 | 기준 |
|---|---|---|
| **G-V** | 하네스 유효성 | M과 N의 tree 국면 전부에서 B0-50k가 기록된 veto를 재현한다(§4 재현 검사). 불일치 **0건**. 재현 기록이 없는 tree 행이 있으면 report가 멈춘다 |
| **G-S** | 건전성 | D가 UNSAFE라고 한 수 가운데 (a) truth가 끝까지 돌아 NOT_FOUND이거나 (b) R(B0-2M)이 끝까지 돌아 SAFE인 것이 **0건**. D의 재생 증명은 B0의 VCF 클래스와 같은 공간(§2.2)에 있으므로, (b)가 나오면 구현 오류다. **검사 범위:** M에서는 D가 UNSAFE라고 한 수 전부. N에서는 D만 UNSAFE라고 한 수(B0-50k도 UNSAFE면 그 판정은 동결 B0의 것이라 D의 건전성과 무관하다)와, m보다 앞선 수에서 D가 처음 검사한 수를 veto한 경우(오경보 점검). N의 truth 실행 수는 normal 기록과 report에 적는다 |
| **G-R** | 탐지 보존 | B0-50k가 UNSAFE로 증명했는데 D-50k가 못 한 검사가 **0건**. M의 m과 교체 후보, N의 검사 모두에 적용 |
| **G-E** | 효과 | M에서 D 꾸러미의 `rescued` − B0 꾸러미의 `rescued`가 S400-A·S50-A 합계 **+10 이상**이고 S400-A만으로 **+5 이상**. 그리고 B0가 `rescued`한 국면을 D가 잃는 퇴보가 **0건**. 퇴보는 G-S·G-R이 지켜지면 원리상 생기지 않으므로 일관성 검사다: D는 B0가 UNSAFE로 본 수를 모두 UNSAFE로 보고, B0가 고른 안전한 수는 증명할 수 없다 |
| **G-C** | 비용 | **S400 전체(S400-A·S400-B 묶음의 재현된 진 쪽 수 전부, 검사가 없는 경로 포함)**에서 `mean(t_new) / mean(t_base) ≤ 1.3`, `p95(t_new) / p95(t_base) ≤ 1.5`. 아레나 시간 규칙(`V9-ENTRY-2` §2.3, `h7r_budget.times_of`의 `ratio_exact`: 평균끼리, p95끼리 나눔, p95는 `h7r_budget.percentile`의 nearest-rank)과 같은 식이고, 숫자만 여유를 둔다. t_base는 replay에 기록된 수 시간이다. t_new = t_base + D 꾸러미의 추가 시간. 추가 시간은 stage 국면에서는 검사와 교체 시간 전부, tree 국면에서는 D veto 시간 − B0 veto 시간, 그 밖의 경로에서는 0이다. S50의 같은 비율은 서술용 |

판정:
- **G-V 실패 → `D0_INVALID`.** 측정 하네스가 기록된 실행을 재현하지 못한 것이다. D에 대해 아무것도 말하지 않는다. 즉시 멈추고 보고하며, 고치려면 새 실험 SHA와 재승인이 필요하다.
- **G-V 통과, G-S 실패 → `D0_UNSOUND`.** 즉시 멈추고 보고한다. D의 판정이 아니라 구현 실패다. 고치려면 새 실험 SHA와 재승인이 필요하다.
- **G-V·G-S 통과, G-R이나 G-E 실패 → `D0_REJECT`.** 아레나 없이 D를 닫는다. 다음은 T-route:stage4 계약(B0 꾸러미에서 stage4만, `V9-ENTRY-2` §2.2 2순위)이다.
- **G-V·G-S·G-R·G-E 통과, G-C 실패 → `D0_COST`.** 사용자가 정한다. 예산을 줄인 D 꾸러미로 다시 선별하거나, 그대로 아레나로 가거나, 닫는다.
- **모두 통과 → `D0_PASS`.** D 꾸러미(§2.4)의 단계 2 S400 아레나 계약 초안을 연다(`V9-ENTRY-2` §2.3: 새 suite 1,200쌍, 같은 모델, 시간 비 평균·p95 ≤ 1.5, E1 비퇴보). B0 꾸러미의 같은 지표를 서술용 대조로 함께 적는다.

**서술(판정과 무관):** 다음을 보고한다.
- 묶음·경로별 B0·D·R 표
- 재생 성공률
- 노드·호출 감소 비율
- UNKNOWN 교체 오선택의 변화
- N의 veto 비율과, m보다 앞선 수에서의 veto. 오경보 후보는 truth로 확인한다.
- stage 방어 순서 오류(`order_error`) 건수와 예.
- 조용한 수 한계로 남는 몫(selective 2M SAFE인데 truth가 지는 수). 이것은 D 범위 밖이며, D 판정 뒤 별도 후보(`future_setups` 한정 공격 수 등)로 기록한다.

## 6. 단계와 산출물 (`docs/h7r/v9/V9-D0-1/`)

| 단계 | 내용 | 기록 |
|---|---|---|
| prepare | 원본 SHA 대조, M·N 목록과 수, 소스 SHA(`v9_relevance.py`, 도구, 동결 의존 파일), frozen 검사, fast5 결속 확인 | `prepare.json` |
| unit | §2.2 검증기 시험: (1) 동결 VCF 솔버가 찾은 line은 같은 국면에서 늘 재생 성공, (2) 판 전체를 검사하는 참조 검증기와 결과 일치, (3) 손으로 만든 경계 국면(금수점 막기, 반격 4, 장목, 쌍4, 흑 5 대 장목), (4) 작은 국면에서 B0·D 결과 비교(§2.3 성질). 모두 통과해야 다음 단계로 간다 | `unit.json` |
| mistakes | M의 B0-50k / D-50k / R 측정과 truth 확인 | `mistakes.json` |
| normal | N의 B0-50k / D-50k 측정 | `normal.json` |
| report | §5 기계 판정과 서술 | `report.json` |

- 도구: 새 파일 `src/analysis/v9_relevance.py`(D 솔버, 동결 모듈은 import만)와 `scripts/v9_d0.py`, 테스트 `tests/test_v9_relevance.py`, `tests/test_v9_d0.py`. 계약 JSON의 sources에 SHA-256으로 고정하고, `h7r_p1.Guard`로 실행 중 변경을 막는다. 승인 뒤 바뀌면 재승인이다.
- 진행 출력: `hybrid.progress`(약 1분마다 done / total, 퍼센트, 경과, ETA), process pool은 `run_chunks`. 결과는 `runs/h7r/V9-D0-1/<단계>.partial.jsonl`에 이어서 기록하고 재개할 수 있다. 행마다 실험 SHA와 manifest SHA를 적고, 재개할 때 다른 실험·manifest의 행, manifest 밖의 행, 중간의 깨진 줄이 있으면 멈춘다. 프로세스가 쓰는 도중 죽어 끊긴 마지막 줄 하나만 잘라 낸다. 단계가 끝나면 작업 순서대로 `<단계>.jsonl`을 한 번에 쓰고 그 SHA를 기록에 고정한다. report는 이 파일의 행이 manifest의 작업과 순서까지 같은지 확인한다.
- 실행 스크립트: `bash scripts/v9_d0_run.sh`. 단계마다 log를 남기고, verify, stage-logs 복사, 기록만 커밋·push한다. 이미 기록된 단계는 건너뛴다. mistakes에서 G-V 불일치나 G-S 위반이 나오면 판정이 이미 `D0_INVALID` / `D0_UNSOUND`로 정해지므로 normal 전에 멈춘다.
- 실행: 데스크톱 CPU(fast5 runtime, `h7r_budget2.install_and_verify_fast5`). GPU는 쓰지 않는다. 원본과 국면 단위 결과는 `runs/h7r/V9-D0-1/`에 두고, 커밋하는 것은 집계뿐이다.

## 7. 비용 추정

- M 179국면을 B0-50k, D-50k, B0-2M으로 돌린다. 진단 실행에서 131국면을 2M까지 돌리는 데 0.7분(CPU 8)이었다. D의 UNSAFE에 대한 truth 확인이 더해져도 수십 분 수준이다.
- N은 1,085판의 진 쪽 수 가운데 해당 경로다(수천 국면). 국면당 50k 검사 두 번이면 CPU 8로 1시간 안쪽으로 예상한다. prepare에서 수를 세어 다시 추정한다.

## 8. 해석 규칙 (사전 고정)

- 이 계약은 기력을 판정하지 않는다. 같은 국면에서 m 하나를 바꾸는 능력과 비용만 본다. 기력은 단계 2 아레나가 정한다.
- 결과를 본 뒤 §5의 숫자(+10, +5, 퇴보 0, 1.3, 1.5), K = 4, 예산(50k), 교체 규칙을 바꾸지 않는다.
- M에서 `not_detected`(패착 m 유지)가 `lost`(다른 지는 수로 교체)로 바뀌는 것은 퇴보가 아니다(m도 지는 수). 판정에 쓰지 않고 서술로 기록한다. tree C4-vct2는 안전한 대안이 상위 4자식 밖인 국면이 23건 중 13건이라, D가 m을 잘 증명할수록 이 이동이 늘 수 있다.
- G-C의 t_base(replay, GPU 실행 중 기록)와 추가 시간(D0, CPU 측정)은 같은 실행에서 잰 값이 아니다. D0는 추가 시간을 잰 worker 수를 함께 기록한다. 최종 시간 판정은 두 엔진이 같은 판에서 번갈아 두는 단계 2 아레나가 한다.
- `D0_REJECT`는 "같은 예산에서 relevance zone이 일반 검사보다 의미 있게 낫지 않다"는 뜻이다. "stage 깊이 2 검사가 쓸모없다"는 뜻이 아니다. 그 질문은 T-route:stage4 계약이 다룬다.

## 9. 승인 때 정할 것

1. 오프라인 선별을 D의 판정 경로로 두는 절차 추가(맨 위)를 승인할지.
2. §5의 문턱(G-E +10 / +5 / 퇴보 0, G-C 1.3 / 1.5, S400 평균끼리·p95끼리)과 K = 4.
3. stage5를 D 꾸러미에 넣을지(§2.4).
4. 학습 쪽 보류: P2b는 사전 등록대로 종료한다. P1(`R3-S400-WINDOW-1`)과 `V9-TACTICS-1` T2–T6을 D 판정까지 보류할지. 근거는 Q = 0이고, C4-vct2와 겹치지 않는 순수 C3가 4/86(4.7%)라는 점이다.

## 10. 결과 (2026-12-06, 실험 SHA `10a5cf835558…`)

- 실행: 데스크톱 CPU 8 worker, fast5 runtime, `bash scripts/v9_d0_run.sh`. 커밋 `cddf2e6`(prepare)·`31589af`(unit)·`a92bf76`(mistakes)·`b72aeeb`(normal)·`ea0ebca`(report). 모든 단계 exit 0, 기록 5개 모두 verify 통과, 로그는 `stage-logs/`.
- 규모: M 179국면(S400-A stage4 43·stage5 15·tree 28, S50-A stage4 57·stage5 16·tree 20). N은 재현된 진 쪽 수 15,014수 가운데 검사 경로 10,090수, 나머지 4,924수는 추가 시간 0. S400은 7,288수(검사 4,904수). mistakes 58초, normal 14.4분.

### 10.1 판정: `D0_PASS`

| 항목 | 결과 | 기준 |
|---|---|---|
| G-V | tree 4,676행 모두 재현, 불일치 0 | 0 |
| G-S | 위반 0 (M: D의 UNSAFE 전부, N: truth 1,584회) | 0 |
| G-R | 누락 0 (M·N) | 0 |
| G-E | rescued B0 53 → D 95, **+42** (S400-A 24 → 43, **+19**; S50-A 29 → 52, +23). B0 rescued 퇴보 0 | +10 / +5 / 0 |
| G-C | S400 평균비 **1.098**, p95비 **1.139** (B0 꾸러미: 1.036, 1.000) | 1.3 / 1.5 |

### 10.2 M의 결과 (B0-50k / D-50k / R = B0-2M)

| 묶음:경로 | n | rescued B0 → D (R) | not_detected B0 → D (R) | D의 unresolved / lost / kept_m |
|---|---|---|---|---|
| S400-A stage4 | 43 | 17 → 29 (29) | 24 → 13 (13) | 1 / 0 / 0 |
| S400-A stage5 | 15 | 7 → 9 (9) | 4 → 1 (1) | 5 / 0 / 0 |
| S400-A tree | 28 | 0 → 5 (5) | 27 → 12 (8) | 2 / 3 / 6 |
| S50-A stage4 | 57 | 23 → 33 (34) | 32 → 20 (19) | 4 / 0 / 0 |
| S50-A stage5 | 16 | 6 → 11 (12) | 7 → 3 (2) | 2 / 0 / 0 |
| S50-A tree | 20 | 0 → 8 (8) | 20 → 10 (10) | 1 / 1 / 0 |
| 합계 | 179 | 53 → 95 (97) | 114 → 59 (53) | 15 / 4 / 6 |

- 전이: not_detected → rescued 40, lost → rescued 2, not_detected → unresolved 6, not_detected → kept_m 5, not_detected → lost 4(모두 tree, §8에 따라 퇴보 아님), lost → unresolved 2.
- **D-50k는 B0-2M에 거의 닿는다:** rescued 95 대 97, S400-A는 43 대 43. 50k 예산에서 일반 검사가 놓치던 깊이 2 증명을 형제 재생이 대부분 채운다.
- UNKNOWN 교체 오선택(lost이면서 교체 수가 UNKNOWN): B0 4 → D 0.
- 남는 몫: D의 not_detected 59 가운데 R(2M)도 SAFE로 보는 m이 50건(`quiet_ref_safe`). 조용한 수 반박으로, 위협 수만 보는 selective 탐색의 한계다. D의 범위 밖이며 별도 후보(`future_setups` 한정 공격 수 등)로 남긴다.

### 10.3 효율과 N

| | M | N |
|---|---|---|
| VCF 호출 D / B0 | 0.149 | 0.173 |
| 노드 D / B0 | 0.432 | 0.645 |
| 재생 성공률 | 93.2% | 91.7% |
| 검사 시간 B0 → D (초) | 56 → 143 | 1,576 → 2,900 |
| 그중 재생 시간 | 46 | 759 |

- 호출과 노드는 크게 줄지만 검사 시간 합은 D가 더 길다. D가 더 많은 수를 UNSAFE로 증명해 교체 후보를 더 걷고, Python 재생 검증 자체가 D 시간의 약 4분의 1이다. 그래도 S400 전체 시간비는 1.098로 문턱 안이다.
- N의 첫 수 veto: tree B0 148 → D 233 / 4,628, stage4 1,996 → 2,504 / 4,957, stage5 141 → 187 / 505. stage의 veto 대부분은 이미 지는 국면(m 이후 손실 꼬리)이다.
- m 이전 수에서의 D 첫 veto 90건(tree 53, stage4 35, stage5 2)을 모두 truth로 확인했다: PROVEN_WIN 78, UNKNOWN 12, **NOT_FOUND 0**. 오경보는 없다. PROVEN_WIN은 그 수가 실제로 지는 수였다는 뜻이다(상대가 곧바로 응징하지 않아 손실 꼬리가 m에서 시작한 경우).
- `order_error` 0건.
- S50 시간비(서술): 평균 1.341, p95 1.250 (B0 1.140, 1.012). S50은 기록 시간이 짧아(평균 0.41초) 같은 추가 시간의 비중이 크다.

### 10.4 해석 (§8에 따라)

- 이 결과는 기력 판정이 아니다. 같은 국면에서 m을 바꾸는 능력과 비용만 본 것이다.
- D의 +42는 같은 50k 일반 검사(B0) 위에 얹힌 몫이다. D 꾸러미 전체의 rescued 95 가운데 53은 stage 깊이 2 검사를 붙이는 것만으로 얻는다. 아레나는 D 꾸러미 전체를 TB-V3와 비교하므로 두 몫을 가르지 않는다. 이 분해는 이 기록으로 남긴다.
- G-C의 t_base(replay, GPU 실행 중 기록)와 추가 시간(CPU 8 worker 측정)은 같은 실행에서 잰 값이 아니다. 시간 판정은 단계 2 아레나가 한다(`V9-ENTRY-2` §2.3: 평균·p95 ≤ 1.5).
- 다음: `D0_PASS`에 따라 D 꾸러미(§2.4: stage4/5 깊이 2 검사 + E3-S 교체 규칙, tree VCT2 veto, 모두 `RelevanceSelectiveSolver`, K = 4, 50k)의 단계 2 S400 아레나 계약 초안을 연다: `docs/h7r/v9/V9-D-ARENA-1-draft.md`.

