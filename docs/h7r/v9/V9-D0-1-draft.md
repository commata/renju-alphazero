# V9-D0-1: 후보 D(relevance zone) 오프라인 선별 계약 초안 (승인 전)

- 작성일: 2026-12-06. 상태: **초안, 승인 전.** 계약 JSON과 도구는 승인 뒤에 만든다.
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
- 방어 측 AND 노드(`decision`)에서 방어 수를 `ordered_moves` 순서대로 본다. 앞선 형제 수 r에서 공격 측이 VCF(witness `('vcf', line)`)로 이겼으면, 그 line을 **최근 것부터 최대 K = 4개** 보관한다.
- 다음 형제 수 r′마다, 보관한 line을 r′ 뒤 국면에서 **재생 검증**한다(§2.2). 하나라도 통과하면 r′의 결과를 `(UNSAFE, ('vcf', line))`로 정하고 VCF 탐색을 부르지 않는다. 결과는 기존 캐시(`_after_cache`, 키 `(board, to_play, vct_depth, chain)`)에 같은 형식으로 넣는다.
- 통과하지 못하면 기존과 똑같이 `after_move`를 부른다.
- 이 장치의 뜻: 증명 line이 r′ 때문에 깨지지 않는다는 것, 곧 r′가 그 증명의 relevance zone 밖이라는 것을 기하학적 영역 대신 **규칙 함수로 직접 재생해서** 확인한다. 렌주에서는 멀리 놓인 돌도 금수(33·44·장목) 판정이나 5의 성립을 바꿀 수 있어, 기하 영역은 건전성을 보장하기 어렵다. 재생 검증은 실제 규칙 함수를 그대로 쓰므로, 검증기가 맞으면 증명이 틀릴 수 없다.

### 2.2 재생 검증 (공격 측 A, 방어 측 D; r′를 둔 뒤 A 차례)

전제: r′ 뒤 A와 D 모두 즉시 5가 없을 때만 재생한다. 즉시 5가 있으면 기존 `after_move`의 앞부분이 바로 처리하므로 재생하지 않는다. line의 공격 수 a₁…aₖ에 대해 차례로:

1. aᵢ가 A의 합법 수인지 본다(`game.legal_moves()`: 흑의 금수점 제외). 아니면 실패.
2. aᵢ를 둔다. 5가 완성됐으면(`game.done`) **성공**.
3. D에게 즉시 5가 있으면(`search.mcts_v5._winning_moves(game, D)`) 실패.
4. W = A의 즉시 5 자리(`_winning_moves(game, A)`). W가 비면 실패(4가 아님).
5. D가 막을 수 있는 자리 = W ∩ D의 합법 수. 이것이 비거나(흑의 금수점뿐) W가 둘 이상이면 **성공**. 한 수로 두 5를 막을 수 없다. `_after_move`의 판정과 같다.
6. 막을 자리가 하나면 D가 거기 두고 다음 aᵢ₊₁로 간다. line이 끝났는데 성공하지 못했으면 실패.

재생은 시험 수를 모두 되돌린다(`undo`). VCF 노드도 VCF 호출도 쓰지 않는다. 대신 재생 시도 수, 성공 수, 재생한 수의 수를 따로 센다.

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
- **N (정상 국면):** 1,085판의 진 쪽 모든 차례 가운데, replay에서 재현됐고(`matched`) 경로가 stage4·stage5·tree인 것. 실제로 둔 수와 그 수의 기록된 시간(`seconds`)을 쓴다. 수는 prepare에서 세어 기록한다.
  - N 가운데 m보다 앞선 수(손실 꼬리 밖)는 "아직 지지 않은 국면의 수"라 오경보 점검에 쓴다(§5 G-S, G-C).

## 4. 측정 (국면마다, 결정적, 시간 제한 없음)

- **stage 국면:** 실제 수 x에 대해 B0-50k와 D-50k로 깊이 2 검사를 한다. UNSAFE면 같은 솔버·예산으로 E3-S 교체 규칙을 돈다. 방어 순서는 `e3_arms.stage_defense_order`, v7 수는 V8-A가 처음 검사한 수, V8-A UNSAFE 수와 즉시 지는 수는 건너뛴다.
- **tree 국면:** root VCT2 veto를 B0-50k와 D-50k로 다시 계산한다. 자식 순서는 replay diagnostics의 `v8_root_visits`로 만든 `mcts_v8._root_order`, 최대 4자식이다. V8-C UNSAFE 수와 즉시 지는 수는 건너뛴다. `mcts_v8._vct2_veto`와 같은 규칙이다.
- **기록:** 상태, 노드, VCF 호출, 재생 시도·성공, 초(CPU), 교체 수와 그 상태.
- **M의 교체 결과:** 고른 수가 A에 있으면 `rescued`, A_unknown에 있으면 `unresolved`, 그 밖이면 `lost`. m을 증명하지 못하면 `not_detected`, 증명했지만 교체 후보가 없으면 `kept_m`.
- **참조 R:** M에서는 B0-2M(node_limit 100k, call_limit 100k, node_budget 2M)을 함께 돌린다. D의 UNSAFE마다 truth(`h7_e4_truth.solve`, DEFAULT 예산)를 돌린다. 이미 V9-OBSERVE-1이 판정한 국면은 그 결과를 쓴다.

## 5. 판정 (사전 고정, 위에서부터)

| # | 항목 | 기준 |
|---|---|---|
| **G-S** | 건전성 | D가 UNSAFE라고 한 수 가운데 (a) truth가 끝까지 돌아 NOT_FOUND이거나 (b) R(B0-2M)이 끝까지 돌아 SAFE인 것이 **0건**. M과 N 모두에 적용. D의 재생 증명은 B0와 같은 공간(공격 측 위협 수) 안에 있으므로, (b)가 나오면 구현 오류다 |
| **G-R** | 탐지 보존 | M에서 B0-50k가 UNSAFE로 증명했는데 D-50k가 못 한 국면이 **0건** |
| **G-E** | 효과 | M에서 D 꾸러미의 `rescued` − B0 꾸러미의 `rescued`가 S400-A·S50-A 합계 **+10 이상**이고 S400-A만으로 **+5 이상**. 그리고 `lost` 증가가 합계 **+2 이하** |
| **G-C** | 비용 | N에서 수마다 시간 비 = (기록된 TB-V3 수 시간 + D 꾸러미의 추가 시간) / 기록된 수 시간. 추가 시간은 stage 국면에서는 검사와 교체 시간 전부, tree 국면에서는 D veto 시간 − B0 veto 시간. 평균 **1.3 이하**, p95 **1.5 이하**. 아레나 상한(1.5)보다 여유를 둔다 |

판정:
- **G-S 실패 → `D0_UNSOUND`.** 즉시 멈추고 보고한다. D의 판정이 아니라 구현 실패다. 고치려면 새 실험 SHA와 재승인이 필요하다.
- **G-S 통과, G-R이나 G-E 실패 → `D0_REJECT`.** 아레나 없이 D를 닫는다. 다음은 T-route:stage4 계약(B0 꾸러미에서 stage4만, `V9-ENTRY-2` §2.2 2순위)이다.
- **G-S·G-R·G-E 통과, G-C 실패 → `D0_COST`.** 사용자가 정한다. 예산을 줄인 D 꾸러미로 다시 선별하거나, 그대로 아레나로 가거나, 닫는다.
- **모두 통과 → `D0_PASS`.** D 꾸러미(§2.4)의 단계 2 S400 아레나 계약 초안을 연다(`V9-ENTRY-2` §2.3: 새 suite 1,200쌍, 같은 모델, 시간 비 평균·p95 ≤ 1.5, E1 비퇴보). B0 꾸러미의 같은 지표를 서술용 대조로 함께 적는다.

**서술(판정과 무관):** 다음을 보고한다.
- 묶음·경로별 B0·D·R 표
- 재생 성공률
- 노드·호출 감소 비율
- UNKNOWN 교체 오선택의 변화
- N의 veto 비율과, m보다 앞선 수에서의 veto. 오경보 후보는 truth로 확인한다.
- 조용한 수 한계로 남는 몫(selective 2M SAFE인데 truth가 지는 수). 이것은 D 범위 밖이며, D 판정 뒤 별도 후보(`future_setups` 한정 공격 수 등)로 기록한다.

## 6. 단계와 산출물 (`docs/h7r/v9/V9-D0-1/`)

| 단계 | 내용 | 기록 |
|---|---|---|
| prepare | 원본 SHA 대조, M·N 목록과 수, 소스 SHA(`v9_relevance.py`, 도구, 동결 의존 파일), frozen 검사, fast5 결속 확인 | `prepare.json` |
| unit | §2.2 재생 검증과 §2.3 성질의 단위·성질 시험(금수 막기, 반격 4, 장목, 두 5 동시 위협; 작은 국면에서 B0·D 결과 비교) | `unit.json` |
| mistakes | M의 B0-50k / D-50k / R 측정과 truth 확인 | `mistakes.json` |
| normal | N의 B0-50k / D-50k 측정 | `normal.json` |
| report | §5 기계 판정과 서술 | `report.json` |

- 도구: 새 파일 `src/analysis/v9_relevance.py`(D 솔버, 동결 모듈은 import만)와 `scripts/v9_d0.py`, 테스트 `tests/test_v9_relevance.py`, `tests/test_v9_d0.py`. 계약 JSON의 sources에 SHA-256으로 고정하고, `h7r_p1.Guard`로 실행 중 변경을 막는다. 승인 뒤 바뀌면 재승인이다.
- 진행 출력: `hybrid.progress`(약 1분마다 done / total, 퍼센트, 경과, ETA), process pool은 `run_chunks`. 결과는 JSONL로 이어서 기록하고 재개할 수 있다.
- 실행: 데스크톱 CPU(fast5 runtime, `h7r_budget2.install_and_verify_fast5`). GPU는 쓰지 않는다. 원본과 국면 단위 결과는 `runs/h7r/V9-D0-1/`에 두고, 커밋하는 것은 집계뿐이다.

## 7. 비용 추정

- M 179국면을 B0-50k, D-50k, B0-2M으로 돌린다. 진단 실행에서 131국면을 2M까지 돌리는 데 0.7분(CPU 8)이었다. D의 UNSAFE에 대한 truth 확인이 더해져도 수십 분 수준이다.
- N은 1,085판의 진 쪽 수 가운데 해당 경로다(수천 국면). 국면당 50k 검사 두 번이면 CPU 8로 1시간 안쪽으로 예상한다. prepare에서 수를 세어 다시 추정한다.

## 8. 해석 규칙 (사전 고정)

- 이 계약은 기력을 판정하지 않는다. 같은 국면에서 m 하나를 바꾸는 능력과 비용만 본다. 기력은 단계 2 아레나가 정한다.
- 결과를 본 뒤 §5의 숫자(+10, +5, +2, 1.3, 1.5), K = 4, 예산(50k), 교체 규칙을 바꾸지 않는다.
- `D0_REJECT`는 "같은 예산에서 relevance zone이 일반 검사보다 의미 있게 낫지 않다"는 뜻이다. "stage 깊이 2 검사가 쓸모없다"는 뜻이 아니다. 그 질문은 T-route:stage4 계약이 다룬다.

## 9. 승인 때 정할 것

1. 오프라인 선별을 D의 판정 경로로 두는 절차 추가(맨 위)를 승인할지.
2. §5의 문턱(G-E +10 / +5 / +2, G-C 1.3 / 1.5)과 K = 4.
3. stage5를 D 꾸러미에 넣을지(§2.4).
4. 학습 쪽 보류: P2b는 사전 등록대로 종료한다. P1(`R3-S400-WINDOW-1`)과 `V9-TACTICS-1` T2–T6을 D 판정까지 보류할지. 근거는 Q = 0이고, C4-vct2와 겹치지 않는 순수 C3가 4/86(4.7%)라는 점이다.
