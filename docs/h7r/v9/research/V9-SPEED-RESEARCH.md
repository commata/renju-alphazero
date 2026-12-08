# V9-D1 / TB-V3 속도 개선 및 Rust 이식 타당성 조사 보고서 (`T-007`)

- **작성일:** 2026-12-08
- **작성자:** antigravity (`agent/antigravity/T-007-speed-research`)
- **검토자:** claude / user
- **대상 엔진:** 동결 `V9-D1` (`ENGINE_HASH` 유지) 및 현 정본 `TB-V3 Resolve / fast5`
- **기준 하드웨어:**
  - 데스크톱(자가대국·아레나): Intel Core i5-12600K (6 P-core + 4 E-core, 16 논리 스레드, AVX2/FMA/AVX-VNNI, WSL2 Ubuntu, `gcc/g++ 13.3`, Python 3.12.3, PyTorch 2.14.0+cu130, oneDNN v3.12.0) + 단일 NVIDIA RTX 5070 GPU
  - 웹 PC(배포·대국): Windows SER5 (CPU 전용, `docs/h7/tb_v3_fast5_g2_ser5.json` 기준)
- **수치 표기 규약:** 모든 수치는 출처 성격을 `[저장소 실측]`, `[마이크로벤치 실측]`, `[문헌 수치]`, `[추정]`, `[미확인]` 중 하나로 구분해 표기한다.
- **정확도 등급 규약 (`T-007`):**
  - **A급 (정확):** 착수와 루트 방문 수·기록이 비트 단위 동일. `ENGINE_HASH`를 유지하는 런타임 단계로 투입하며, 기력 아레나 계약 없이 `fast5`식 `same-move` 게이트(G0 차분, G1 재현, G2 속도; V9-D1은 F1 재현 포함)로 검증한다.
  - **B급 (동등하지만 비동일):** 부동소수 합산 순서·배치 크기·양자화·스레드 순서 등으로 착수가 달라질 수 있다. 새 런타임 ID와 기력 무열화 아레나 계약이 필요하다.
  - **C급 (엔진 변경):** 탐색 알고리즘 자체가 바뀐다(트리 재사용, 가상 손실, 전치 합류, 예산 변경 등). 새 엔진 버전과 별도 계약이 필요하다.

---

## 0. 핵심 요약 및 Top 5 순위표

### 0.1 이번 조사의 가장 중요한 발견

1. **47.0% Python 트리 병목의 정체는 `Game.play`가 아니라 `_search_candidates_v321` 하나다 (`[마이크로벤치 실측]`).**
   - `T-005`의 무편향 경계 계측(`docs/h7r/v9/V9-POST-LEARN-PLAN.md` §6.1)에서 `tree` 시간(전체 자가대국의 95.4%)은 **Python 트리(rest) 47.0%**, **Policy(CPU B=1) 28.4%**, **솔버·안전 검사 13.2%**, **Value(GPU D4, 캐시) 11.4%**로 갈렸다(`[저장소 실측]`).
   - 본 조사에서 데스크톱 유휴 상태(GPU 미사용, `fast5` 활성)의 CPU 마이크로벤치마크(§2)를 돌려 `rest`와 `policy` 내부를 쪼개 본 결과, **예상과 달리 `Game.play()+undo()`는 3.4–5.2 μs/회, `exact_leaf`(`winning_points` ×2)는 131.9 μs/회로 미미**했다.
   - 대신 매 잎 확장(수당 약 474회)마다 호출되는 **`_search_candidates_v321(limit=20, radius=2)`가 1회당 7.37–8.01 ms**를 써서, **`RootPolicy` 전체(3.42 ms/회)의 2배 이상**을 소모하고 있었다(`[마이크로벤치 실측]`). 40개 후보 × 양측 × 4방향 × 중첩 8칸 탐색이 순수 Python 루프 약 2만 회를 매 잎마다 돌기 때문이다.
2. **A급(비트 단위 동일, 기력 아레나 불필요)만으로 `tree` 2.5×–3.0×, 전체 자가대국 ~2.3×–2.7× 단축이 가시권이다 (`[추정]`).**
   - **D8(지연 잎 확장, 2차 방문 시점 확장)** 하나가 1회 방문 잎의 `_search_candidates_v321`과 `RootPolicy`를 동시에 건너뛰어 **총 75.4% 구간**을 직격한다.
   - 여기에 **`_search_candidates_v321`의 순수 정수 C 이식(기존 `fast5` 패턴 + `forbidden.c` 재사용)**과 **D6(`RootPolicy` 캐시 + `policy_head` 단독 호출 + `legal_mask` 공유)**를 얹으면, 동결 파일 0줄 수정·`ENGINE_HASH` 100% 보존으로 Python 트리와 정책 병목을 동시에 꺾을 수 있다.
3. **PyTorch CPU 최적화(`channels_last`, `TorchScript`, `threads=2`, `B=8`)는 모두 `1e-5` 수준 오차를 내는 B급이다 (`[마이크로벤치 실측]`).**
   - 반면 `RootPolicy`에서 버려지던 `value_head`를 생략하는 `policy_head(trunk(x))`만 **`max_abs_diff = 0.000e+00`**으로 A급이다.
   - 따라서 **B급 GPU 배치 서버(D4)나 ONNX/OpenVINO는 A급 1–2단계 완료 후에 검토**해야 한다. A급 전에는 `policy+value` 합산이 39.8%(Amdahl 상한 1.66×)에 불과하지만, A급 후에는 남은 시간의 **50% 이상**으로 커져 투자 대비 효율이 역전된다.
4. **Rust(`PyO3` + `maturin`) 이식 결론: "지금은 안 한다 / 나중에(조건부 재검토)" (§5).**
   - 현재 병목은 280줄짜리 순수 정수 함수 하나(`_search_candidates_v321`)와 30줄짜리 지연 확장 래퍼이며, 저장소에는 이미 `gcc 13.3` 기반 0-의존 `fast5` C 파이프라인(WSL + Windows SER5 검증 완료)이 있다. `rustc`/`cargo`는 설치조차 되어 있지 않다. 지금 Rust를 들이면 빌드·Windows 배포·SHA 고정·GIL 콜백 부담만 늘고 C 대비 속도 이득이 없다.

### 0.2 Top 5 방안 요약표

| 순위 | 방안 | 등급 | 대상 비중 (T-005 `tree` 기준) | Amdahl 상한 (`tree`) | 기대 배율 (`tree` / 전체) | 공수 | 리스크 | 건드리는 파일 (동결 파일 미수정) |
|---:|---|---|---:|---:|---|---|---|---|
| **1** | **D8 지연 잎 확장 (Lazy Leaf Expansion)** — 2차 방문 하강 시점에 `_expand` 수행 | **A** | `rest` 일부 + `policy` (최대 ~75.4%) | ~4.07× (둘 다 0 가정) | **1.6×–2.1×** / ~1.5×–2.0× `[추정]` | **소 (1–2일)** | 낮음 (`stats.nn_calls`만 변동, 2차 방문 하강 시점 정확히 맞춰야 A급) | 신규 `rt30/fast6.py` + `analysis/v9_d1_fast6.py` (런타임 재바인딩, 동결 `puct_value_v1.py` 미수정) |
| **2** | **`_search_candidates_v321` (+ `legal_moves_to_mask`) C 이식 (`fast6`)** — 기존 `fast5` 패턴·`forbidden.c` 재사용 | **A** | `rest` 주력 (~35%–43% `[추정]`, `rest` 총 47.0%) | 1.89× (`rest` 전체) | 단독 **1.5×–1.7×**; **#1과 합산 2.3×–2.7×** `[추정]` | **중 (3–5일)** | 낮음 (순수 정수·0 FP, `fast5` G0/G1 검증 패턴 그대로 적용) | 신규 `src/rt30/treecore/{candidates.c, build.py}` + `rt30/fast6.py` + `analysis/v9_d1_fast6.py` |
| **3** | **D6 `RootPolicy` 캐시 + `policy_head` 단독 호출 + 잎 `legal_mask` 공유** | **A** | `policy` 28.4% + `value` 인코딩 중복 | 1.40× (`policy` 전체) | 단독 **1.15×–1.25×**; **#1+#2와 합산 누적 2.5×–3.0×** `[추정]` | **소 (1–2일)** | 낮음–중 (6워커 메모리 상한 관리 필수; top-20/후보만 저장) | 신규 런타임 래퍼(`rt30/fast6.py` 내 정책 캐시·마스크 캐시, 동결 `h4_policy.py`/`h6_value_leaf.py` 미수정) |
| **4** | **D4 통합 GPU 추론 서버 (Policy GPU 이전 + 다중 대국 배치) 또는 CPU ONNX/OpenVINO** *(A급 1–3단계 이후 투입)* | **B** | 현재 `policy+value` 39.8% → **A급 후 남은 시간의 ~52%** `[추정]` | 현재 1.66× → **A급 후 ~2.1×** | A급 위 추가 **1.3×–1.6×** (누적 **3.5×–4.5×**) `[추정]` | **대 (1–2주 + 아레나 계약)** | 중–높음 (`1e-5` 수치 차이로 `same-move` 불가 → 별도 런타임 ID + 1,200쌍 아레나 계약 필요; 결정론 위해 고정 배치 필요) | 신규 추론 서버/클라이언트 + 신규 런타임 ID + 계약/아레나 기록 |
| **5** | **12600K P-core `taskset` 격리 + A급 적용 후 워커 수 재스윕** | **A** | 시스템 CPU 경합·E-core straggler (워커 6→10 스케일 1.0× 병목) | (병렬 처리량 축) | 처리량 **1.05×–1.25×** `[추정]` (사전 측정 필수) | **극소 (0.5일)** | 극히 낮음 (실행 스크립트/운영 커맨드만) | 실행 명령·`scripts/` 러너 옵션 (엔진·런타임 무변경) |

> **참고:** 1–3번은 모두 **A급**이며 하나의 런타임 단계(`fast6`)로 묶어 단일 G0/G1/F1/G2 게이트로 검증할 수 있다. 5번은 운영 A급으로 즉시 병행 가능하다. 4번(B급)은 1–3번 완료 후 재프로파일링 결과 `policy+value`가 남은 시간의 과반일 때만 계약 여부를 결정하는 것이 합리적이다.

---

## 1. 기준선 정리: 저장소 실측 데이터와 Amdahl 상한

모든 속도 개선 논의는 `T-005`와 `R3-S400-ACTOR-1`, `V9-D-CONFIRM-1`의 실측 수치에 고정한다(`[저장소 실측]`).

### 1.1 경로별·트리 내부 비용 분해 (`[저장소 실측]`)

1. **전체 S400 자가대국 경로 분포** (`R3-S400-ACTOR-1` c1, 1,000판, 41,505수, 6워커, `docs/h7r/v9/V9-POST-LEARN-PLAN.md` §6.1):
   - `tree`: 수 비중 **47.9%**, 시간 비중 **95.4%** (수당 평균 4.451초), 워커 가동률 **0.994**.
   - `own_vct2`: 수 비중 1.1%, 시간 비중 2.3% (대부분 tree 직전 경로).
   - `stage4` (1.8%), `stage5` (0.4%), 강제/VCF 즉시 경로 (29.5% 수, ~0.0% 시간).
2. **V9-D1 vs TB-V3 시간 비교** (`docs/h7r/v9/V9-D-CONFIRM-1-result.md`, 6워커, 1,200쌍):
   - 전체 평균 시간 비 **1.0395** (2.717초 vs 2.614초): `tree` 5.72초 vs 5.63초(1.016×), `stage4` 0.553초 vs 0.275초(2.01×), `stage5` 1.007초 vs 0.521초(1.93×).
   - 따라서 V9-D1에서도 전체 시간의 **~91–94%**가 여전히 `tree`다(`[추정]`, `stage4/5` 2배 증가 반영).
3. **`tree` 내부 무편향 경계 계측** (`T-005`, `docs/agents/tasks/T-005-perf-profile.md`, 10판, 145 tree 수, 1워커, CUDA, 오버헤드 +1.85%):

| 구간 | `tree` 비중 (`[저장소 실측]`) | 수당 호출 규모 (`[저장소 실측]`) | 100% 제거 시 Amdahl 상한 (`tree`) | 비고 |
|---|---:|---|---:|---|
| **Python 트리 (`rest`)** | **47.0%** | `_expand` ~474회, `play/undo` 수천 회 | **1.89×** | 본 조사 마이크로벤치로 `_search_candidates_v321`이 주범 확인 |
| **Policy (`RootPolicy`)** | **28.4%** | ~474회/수 (CPU `B=1`, `torch` 1스레드, 캐시 없음) | **1.40×** | `src/hybrid/h4_policy.py` |
| **솔버·안전 검사 (`solver`)** | **13.2%** | V8-C, `_vct2_veto`, E4-v2 등 | **1.15×** | `fast5` C VCF 코어 이미 적용 상태 |
| **Value (`ValueLeaf`)** | **11.4%** | ~350회/수 (CUDA D4 `B=8`, `_cache` 20만 한도) | **1.13×** | `src/hybrid/h6_value_leaf.py`, `h6_gate.py::d4_average` |
| **`rest + policy` 합계** | **75.4%** | — | **4.07×** | **D8 + C 후보 생성 + D6의 공통 타깃** |
| **`policy + value` 합계** | **39.8%** | — | **1.66×** | 신경망 전체(D4의 단독 타깃 상한) |

4. **워커 병렬 스케일 한계** (`V9-POST-LEARN-PLAN.md` §6.2, `V9-D-ARENA-1`):
   - 6워커(tree 4.45초/수) → 10워커(tree 7.36초/수, 1.65× 느려짐 / 워커 1.67×) → **처리량 약 1.0× 정체**.
   - 원인: i5-12600K의 P-core가 6개뿐이며, `rest` 47.0% + `policy` CPU 28.4% + `solver` 13.2% = **CPU 비중 88.6%**로 이미 6워커에서 P-core가 완전 포화된다.

---

## 2. CPU 전용 마이크로벤치마크 결과 (`[마이크로벤치 실측]`)

`T-005`의 47.0%(`rest`)와 28.4%(`policy`) 내부를 정확히 가르기 위해, 데스크톱 유휴 상태(`pgrep` 확인, GPU 미사용, `PYTHONDONTWRITEBYTECODE=1`)에서 `fast5`를 활성화한 채 단일 CPU 스레드(`torch.set_num_threads(1)`) 마이크로벤치마크를 1회 실행했다.

- **스크립트:** `<worktree>/runs/agents/antigravity/t007_microbench.py` (git-ignored)
- **실행 명령:**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 ~/renju-h6/.venv/bin/python \
    /home/tack/renju-wt/antigravity/runs/agents/antigravity/t007_microbench.py
  ```
- **머신/환경:** Intel Core i5-12600K (WSL2 Ubuntu), Python 3.12.3, PyTorch 2.14.0+cu130 (`mkldnn=True`, `threads=1`), `rt30.fast5` 활성, 랜덤 가중치 `PolicyValueNet(ModelConfig(channels=64, blocks=4))` (연산량·커널 경로 동일, 체크포인트/GPU 미사용), 결정적 중반 국면 `ply=20`(흑 차례, 금수 활성) 및 `ply=21`(백 차례).

### 2.1 트리·규칙 프리미티브 소요 시간 (`fast5` 활성, CPU)

| 함수 / 연산 | 실측 시간 (`μs/call`) | 비고 및 수당(S400) 환산 해석 |
|---|---:|---|
| `_search_candidates_v321(limit=20, radius=2)` [흑] | **7,372.3 μs (7.37 ms)** | **최대 단일 병목.** 474회/수 가정 시 ~3.5초/수! |
| `_search_candidates_v321(limit=20, radius=2)` [백] | **8,011.0 μs (8.01 ms)** | 상대(흑) 위협 금수 체크 포함, ~3.8초/수 수준 |
| `encode_game(g, legal_mask=None)` [흑] | **875.3 μs** | `legal_moves` 503 μs + `legal_moves_to_mask` ~299 μs + 텐서 채우기 73 μs |
| `encode_game(g, legal_mask=None)` [백] | **371.5 μs** | `legal_moves` 18 μs + 마스크 변환 ~280 μs + 텐서 73 μs |
| `game.legal_moves()` [흑 / 백] | **503.3 μs / 18.3 μs** | 흑은 빈칸 ~205개마다 Python 루프로 C `forbidden_reason` 호출 (27× 차이) |
| `encode_game(g, legal_mask=precomputed)` [흑] | **73.3 μs** | 마스크를 공유하면 흑 인코딩이 **11.9× 빨라짐** |
| `exact_leaf` (`winning_points` ×2) [흑] | **131.9 μs** | 400회 ≈ 53 ms (~1% 수준, 당장 핵심 병목 아님) |
| `deepcopy(Game)` [ply=20] | **87.2 μs** | 루트에서 1회만 호출 (`puct_value_v1.py:107`) |
| `Game.play() + Game.undo()` [흑 / 백] | **5.2 μs / 3.4 μs** | `has_legal_move()`가 `(0,0)` 빈칸에서 0.6 μs 만에 조기 반환. 2,000회 ≈ 9 ms |
| `fast_play_unchecked` (착수+5목+복원) | **2.5 μs** | `Game.play+undo`와 차이 ~2 μs로 트리 전체 영향 < 0.2% |

### 2.2 `PolicyValueNet(64ch, 4-block)` CPU 추론 비교 및 비트 일치성

| 구성 (CPU, `B=1` 기본, `threads=1`) | 실측 시간 (`μs/call`) | 기준 대비 배율 | 기준(Eager NCHW B=1) 대비 `max_abs_diff` | 판정 등급 |
|---|---:|---:|---:|---|
| `Full RootPolicy` (`mask + encode + net`) [흑] | **3,423.5 μs** | — | 0 (기준) | — |
| PyTorch Eager FP32 NCHW `B=1` (전체 모델) | **2,889.2 μs** | 1.00× | `0.000e+00` | 기준 |
| **`policy_head(trunk(x))` (`value_head` 생략)** | **2,734.3 μs** | **1.06× (-5.4%)** | **`0.000e+00`** | **A급** |
| PyTorch Eager FP32 `channels_last` `B=1` | 2,300.8 μs | 1.26× | **`7.808e-06`** | **B급** |
| `TorchScript optimize_for_inference` `B=1` | 1,932.8 μs | 1.49× | **`1.144e-05`** | **B급** |
| PyTorch Eager FP32 NCHW `B=8` (샘플당) | 1,943.6 μs (`15.55 ms / 8`) | 1.49× | **`9.537e-06`** | **B급** |
| PyTorch Eager FP32 NCHW `B=1`, `threads=2` | 1,785.0 μs | 1.62× | **`6.437e-06`** | **B급** |

### 2.3 마이크로벤치마크가 뒤집은 통념 3가지

1. **`Game.play()+undo()`는 병목이 아니다:** `has_legal_move()`가 첫 빈칸에서 즉시 반환(`0.6 μs`)하고 `fast5`가 `forbidden_reason`을 C로 실행하므로, 2,000회 호출해도 수당 10 ms 미만이다.
2. **진짜 1순위 병목은 `_search_candidates_v321`이다:** `src/search/mcts_v321.py` L69–L318은 40개 후보 × 양측 × 4방향에 대해 `_fast_open_three_in_direction` 내부에서 다시 `range(-4, 5)` × `_fast_winning_extensions_in_direction`(`range(-4, 5)`) 중첩 Python 루프를 돈다. 1회 호출(7.4–8.0 ms)이 전체 64ch 4-block ResNet 추론(2.89 ms)보다 **2.6배 느리다**. (초반 국면에서는 후보가 40개 미만이라 게임 평균은 이보다 작고, 그 결과 `T-005`의 `rest/policy = 47.0/28.4 = 1.65×`와 정확히 부합한다.)
3. **잎 1개에서 `legal_moves()`가 중복 호출된다:** `RootPolicy`(`h4_policy.py:28`)가 `game.legal_moves()`를 호출하고, 직후 같은 잎에서 `ValueLeaf`(`h6_value_leaf.py:80`)가 `encode_game(game)`을 `legal_mask=None`으로 호출해 `game.legal_moves()`와 `legal_moves_to_mask()`를 **통째로 다시 실행**한다(`encoding.py:10` 주석이 재사용을 권장하는데도 미사용). 흑 차례 잎 하나당 **~800 μs**가 그대로 버려진다.

---

## 3. 질문 1: 영역별 속도 개선 방안 분석 및 순위화

### 3.1 탐색 트리·규칙·캐시 최적화

#### 방안 1-1. D8 지연 잎 확장 (Lazy Leaf Expansion) — **[A급, 전체 1위]**
- **원리 및 코드 근거:**
  - 현재 동결 `src/analysis/puct_value_v1.py` L124–L127은 새 잎에 처음 도달하자마자 `_expand(node, state, _search_candidates_v321(...), prior, policy, stats)`를 호출한 뒤 `leaf_evaluation(state, ...)`을 실행한다.
  - 그러나 1회만 방문되고 끝나는 잎 노드의 `children`과 `prior`는 **단 한 번도 읽히지 않는다**. `leaf_evaluation`은 `node.children`이나 `policy`에 전혀 의존하지 않고, `search_tree_puct_value`에는 랜덤 rollout도 없다.
  - 공개 엔진 KataGo(`cpp/search/search.cpp`, [KataGo GitHub](https://github.com/lightvector/KataGo))와 Leela Chess Zero([LC0 GitHub](https://github.com/LeelaChessZero/lc0)) 역시 1회 방문 잎에 자식 배열을 성급히 전개하지 않거나 동적/지연 확장으로 메모리와 CPU 비용을 절감한다.
- **A급 비트 단위 일치를 보장하는 정확한 구현 규칙 (주의점):**
  - 단순하게 "2차 방문 때 확장하고 거기서 평가를 끝내는" 방식은 방문 횟수가 1 어긋나 **A급이 깨진다**.
  - **정확한 등가 변환:**
    1. 루트(`root`)는 기존처럼 시작 시 즉시 확장한다(`stats.root_prior` 동일).
    2. 1차 방문 잎(`node.visits == 0`, `not node.expanded`, `not state.done`)에서는 `_expand`를 **건너뛰고** 바로 `leaf_evaluation(state)` → `backup(node, value, player)`만 수행한다(`node.visits = 1`).
    3. 이후 시뮬레이션의 하강 루프에서 `_select`가 `node.visits >= 1`이면서 `not node.expanded`이고 `not state.done`인 노드를 선택했을 때, **그 자리에서 즉시 `_expand(node, state, ...)`를 실행한 뒤 곧바로 `_select(node, c_puct)`로 자식 노드로 계속 하강**한다.
    4. 이 경우 `leaf_evaluation` 호출 순서·`ValueLeaf._cache` 내용·**두 방식 모두에서 만들어지는 노드**의 `visits`/`value_sum`/`prior`·루트 방문 분포·최종 착수가 비트 단위로 같다. 한 번만 방문된 잎의 자식과 prior는 지연 확장에서 아예 만들어지지 않으므로, 트리 전체의 노드 집합은 같지 않다(Codex T-008 리뷰로 좁힘, 2026-12-09). (단, 진단용 카운터 `stats.nn_calls`만 줄어드는데, `fast5` G1 기준(`tb_v3_fast5.py:9`)과 마찬가지로 저수준 호출 횟수는 게이트 예외로 둔다.)
- **대상 비중 및 기대 배율:**
  - 대상: `rest` 중 `_search_candidates_v321` 비중 + `policy` 28.4% = 최대 **~70–75%** (`tree` Amdahl 상한 ~3.3×–4.1×).
  - S400 트리에서 1회 방문 잎의 비율은 실측 전 `[미확인]`이나, PUCT 유효 분기 계수를 고려하면 통상 전체 확장 노드의 **60%–75%**가 1회 방문 잎이다(`[추정]`). 이 경우 `_search_candidates_v321`과 `RootPolicy` 호출이 각각 60%–75% 감소하여 **`tree` 1.6×–2.1×** (`[추정]`)가 기대된다.
- **저장소 연결 및 게이트:**
  - 동결 `puct_value_v1.py`를 수정하지 않고 `rt30/fast6.py`에서 `puct_value_v1.search_tree_puct_value`와 `mcts_v8.search_tree_puct_value`를 재바인딩(`fast5` 패턴).
  - 필요 게이트: **A급 `same-move` 게이트** (G0 단위 동치 + G1 200판/3,201수 + V9-D1 F1 20판/361수 + G2 데스크톱/SER5 속도).

#### 방안 1-2. `_search_candidates_v321` (+ `legal_moves_to_mask`) 순수 C 이식 (`fast6`) — **[A급, 전체 2위]**
- **원리 및 코드 근거:**
  - `src/search/mcts_v321.py` L31–L318과 `src/search/mcts_v3.py` L23–L85(`_local_legal_candidates`), `mcts.py`(`_move_score`), `mcts_v32.py`(`_local_components`)는 **부동소수점 연산이 단 한 줄도 없는 100% 순수 정수 보드 기하 로직**이다.
  - 기존 `src/rt30/vcfcore/vcf_core.c`는 이미 flat `int8_t board[225]`와 동결 `src/rt30/native/forbidden.c`를 `#include`해 단일 `gcc -O2 -shared -fPIC` 명령으로 1초 내에 30 KB `.so`를 빌드한다(`src/rt30/vcfcore/build.py`).
  - 동일 구조로 `src/rt30/treecore/candidates.c`(약 350–450줄)를 작성하면, `7.4–8.0 ms`가 걸리는 2만 회 중첩 정수 루프가 C에서 **~30–80 μs**로 **100× 이상** 줄어든다(`[추정]`, `fast5`의 C VCF 코어가 root/vct2/e4를 3.6×–4.6× 단축한 선례 `docs/h7/tb_v3_fast5_g2_desktop.json` `[저장소 실측]`).
  - 같은 C 모듈에 `legal_mask_bytes(board, to_play)`(225바이트 bool 버퍼 반환 → `torch.frombuffer` 또는 1회 변환)를 함께 넣으면 흑 차례 `legal_moves + legal_moves_to_mask`의 `802 μs`도 **~20–40 μs**로 떨어진다(`[추정]`).
- **대상 비중 및 기대 배율:**
  - 대상: `rest` 47.0% 중 `_search_candidates_v321`과 합법수/마스크 생성(약 35%–43% `[추정]`). Amdahl 상한 `rest` 전체 기준 **1.89×**.
  - 기대 배율: 단독 **1.5×–1.7×**; **D8과 합산 시 `tree` 2.3×–2.7×** `[추정]` (D8 후 남는 25%–40% 내부 노드의 `_search_candidates_v321` 비용마저 사실상 0으로 제거).
- **저장소 연결 및 게이트:**
  - `src/rt30/treecore/{candidates.c, build.py}` 신규 생성, `rt30/fast6.py`에서 `search.mcts_v321._search_candidates_v321`·`puct_value_v1._search_candidates_v321` 재바인딩.
  - 필요 게이트: **A급 `same-move` 게이트** (G0 수만 국면 Python vs C 후보 리스트 순서·내용 완전 일치 + G1/F1 재현 + G2 데스크톱·SER5 속도).

#### 방안 1-3. D6 `RootPolicy` 캐시 + `policy_head` 단독 호출 + 잎 `legal_mask` 공유 — **[A급, 전체 3위]**
- **원리 및 코드 근거:**
  - **D6 정책 캐시:** `src/model/encoding.py`를 보면 정책망 입력 6평면은 `(board, to_play, history[-1] if history else None)`만으로 완전 결정된다(`legal_mask`는 `(board, to_play)`의 함수). 따라서 이를 키로 하는 캐시는 **100% A급**이다.
    - *메모리 주의:* 225개 float dict를 통째로 20만 개 저장하면 워커당 수백 MB–1 GB가 된다. `_expand`가 읽는 것은 후보 수(최대 20개)에 대한 가중치뿐이거나 `float32[225]`(900B)이므로, `array('f')`/compact `bytes`로 저장하고 상한을 워커당 5만–10만 엔트리(약 45–90 MB)로 두면 6워커에서도 0.5 GB 미만이다.
    - *D8과의 중복 주의:* D8을 먼저 적용하면 1회 방문 잎의 정책 호출이 사라지므로, D6의 추가 이득은 **트리 내부 전치(transposition) + 연속 수(ply `t → t+1`) 간 겹치는 국면**에서 나온다. 실제 히트율은 D8 적용 후 사전 측정이 필요하다(`[미확인]`).
  - **`policy_head` 단독 호출:** `src/model/network.py:54`는 `RootPolicy` 호출 때도 `value_head(trunk)`를 함께 계산해 버린다. `policy_head(trunk(x))`만 호출하면 **`max_abs_diff = 0.000e+00`**(A급)으로 `RootPolicy` 순수 추론 시간이 **5.4% 감소**한다(`[마이크로벤치 실측]`).
  - **잎 단위 `legal_mask` 공유:** `ValueLeaf`가 `encode_game(game, legal_mask=None)`을 다시 부르지 않고, 같은 `(board, to_play)`의 직전 마스크(또는 소형 LRU 1,024엔트리)를 재사용하면 흑 잎당 `~800 μs` 절약(A급).
- **대상 비중 및 기대 배율:**
  - 대상: `policy` 28.4% (+ `value` 인코딩 오버헤드 일부). Amdahl 상한 **1.40×**.
  - 기대 배율: 단독 **1.15×–1.25×**; **#1(D8) + #2(C 후보 생성)와 합산 시 누적 `tree` 2.5×–3.0×** `[추정]`.
- **저장소 연결 및 게이트:** `rt30/fast6.py` 내 `CachedRootPolicy` 래퍼 및 `ValueLeaf` 마스크 공유 래퍼로 결합(동결 파일 미수정). **A급 G0/G1/F1/G2 게이트**.

#### 방안 1-4. 증분 보드·라인 패턴 테이블·Zobrist 해시·아레나 할당 — **[A급, 보조/후속]**
- **문헌 근거:**
  - **Rapfi** (`Jin et al. 2025`, [arXiv:2503.13178](https://arxiv.org/abs/2503.13178)): 15×15 보드를 4방향 로컬 라인 패턴으로 분해해 착수/복원 시 교차하는 4개 라인만 증분 갱신(incremental update)하고, 397,488개 패턴 룩업 테이블로 CPU 탐색 처리량을 수십 배 끌어올렸다(`[문헌 수치]`).
  - **KataGo / LC0**: 64-bit Zobrist 해시(`graphHash` 포함)와 연속 메모리 풀(arena allocation)로 포인터 체이싱 캐시 미스를 줄인다([KataGo GitHub](https://github.com/lightvector/KataGo), [LC0 GitHub](https://github.com/LeelaChessZero/lc0)).
- **이 저장소 적용 판단:**
  - 현재 `Game.play()+undo()`는 `3.4–5.2 μs`로 전체 `tree`의 0.2% 미만이므로(`[마이크로벤치 실측]`), **Python 트리 구조체를 그대로 둔 채 보드만 증분화·비트보드화해도 전체 속도 이득은 < 1%**다.
  - 반면 **방안 1-2(`candidates.c`) 내부**에서는 `vcf_core.c`의 flat `int8_t board[225]`와 방향별 라인 스캔을 자연스럽게 쓰게 되며, **D6/ValueLeaf 캐시 키**에 `vcf_core.c`식 64-bit Zobrist 해시(충돌 검증 포함 또는 `(board_bytes, to_play, last_move)` 해시 캐싱)를 적용하면 Python `tuple(tuple(row) ...)` 키 생성 오버헤드를 줄일 수 있다(A급, 소형 보너스).
  - **아레나 할당(노드 풀):** S400 트리는 수당 400–800개 노드만 생성하므로 메모리 할당 오버헤드가 미미하다(수당 < 1 ms `[추정]`). 수만–수십만 시뮬레이션급 C++/Rust 네이티브 엔진으로 갈 때 의미가 생긴다.

---

### 3.2 신경망 추론 최적화

#### 방안 2-1. D4 통합 GPU 추론 서버 (Policy GPU 이전 + 다중 대국 배치) — **[B급, 전체 4위]**
- **문헌 및 기존 조사 근거 (`docs/h7r/research/SELFPLAY-SCALE-1.md` §4 연계):**
  - KataGo(`cpp/neuralnet/nneval.cpp`, [KataGo GitHub](https://github.com/lightvector/KataGo))와 LC0(`--minibatch-size`, [LC0 GitHub](https://github.com/LeelaChessZero/lc0))는 다수 워커의 평가 요청을 모아 GPU 배치 추론으로 처리한다.
  - 그러나 `SELFPLAY-SCALE-1.md` §4(`S32`–`S34`: [PyTorch Determinism Notes](https://pytorch.org/docs/stable/notes/randomness.html), NVIDIA cuBLAS 문서, Thinking Machines Lab 2025-09)에서 확인했듯, **배치 크기 변경(`B=1→K`, `B=8→8K`)은 cuBLAS/cuDNN의 Split-K·타일 커널 전환과 FP 누적 순서 변화 때문에 비트 단위 일치를 깬다**. `RootPolicy`의 CPU→GPU 장치 이동 자체도 별도의 비트 불일치 원인이다.
  - 본 조사의 마이크로벤치마크(§2.2)는 심지어 **같은 CPU 안에서도 `B=1` 대 `B=8`이 `max_abs_diff = 9.537e-06`**임을 실측으로 재확인했다(`[마이크로벤치 실측]`).
- **핵심 전략적 시사점 (왜 A급 1–3단계 이후인가):**
  - 현 시점(`T-005`)에서 `policy(28.4%) + value(11.4%) = 39.8%`이므로, D4를 지금 당장 구현해도 **Amdahl 상한이 1.66×**에 불과하며, 곧바로 **B급 아레나 계약(1,200쌍)**을 치러야 한다.
  - 반대로 **A급 1–3단계(`fast6`)로 `rest`를 ~4%로, `policy`를 ~7%로 줄인 뒤**에는 남은 시간(~0.35 기준) 중 `policy+value`가 **~52%**(`value` 32% + `policy` 20%)로 뛰어오른다(`[추정]`). 이때 D4로 `policy`를 RTX 5070 GPU로 옮기고 다중 대국 요청을 고정 크기 배치(`B_fixed`, 패딩 포함)로 묶으면:
    1. CPU 12600K에서 `policy` 연산이 빠져나가 워커 확장 여유가 추가로 생기고,
    2. `PolicyValueNet` 64ch 4-block의 GPU `B=16~64` 배치 처리량이 CPU `B=1` 대비 수십 배 높으므로, A급 위에서 **추가 1.3×–1.6× (누적 3.5×–4.5×)** `[추정]`이 가능하다.
  - *재현성(`REPRO_PASS`) 주의:* 동적 타임아웃 배칭은 도착 타이밍에 따라 배치 크기가 흔들려 같은 seed 재현성을 깬다. 자가대국 재현을 유지하려면 **결정적 라운드-로빈 스케줄 + 고정 패딩 배치 `B_fixed`**가 필요하다(`SELFPLAY-SCALE-1.md` §4.4).
- **저장소 연결 및 게이트:** 별도 추론 프로세스(IPC shared memory/pipe) + 새 런타임 ID + **B급 1,200쌍 아레나 비열등 계약** (사용자 승인 필수).

#### 방안 2-2. PyTorch CPU 최적화(`channels_last`, `torch.compile`, `TorchScript`) 및 ONNX Runtime / OpenVINO / TensorRT / FP16·INT8 — **[B급]**
- **실측 및 문헌 정리:**
  - 본 조사 CPU 마이크로벤치마크(§2.2, `PolicyValueNet` 64ch 4-block, `B=1`, `threads=1`):
    - `channels_last`: **1.26×** (`2.89 → 2.30 ms`), `max_abs_diff = 7.81e-6` (**B급**) `[마이크로벤치 실측]`
    - `TorchScript optimize_for_inference` (Conv+BN fusion 포함): **1.49×** (`2.89 → 1.93 ms`), `max_abs_diff = 1.14e-5` (**B급**) `[마이크로벤치 실측]`
    - `threads=2`: **1.62×** (`2.89 → 1.79 ms`), `max_abs_diff = 6.44e-6` (**B급**; 단 6워커 이상에서는 스레드 과구독 역효과 주의) `[마이크로벤치 실측]`
  - `torch.compile` (Inductor) / **ONNX Runtime (ORT)** / **OpenVINO**: 소형 CNN `B=1`에서는 Python 디스패치 + Conv/BN/ReLU 분리 실행 오버헤드가 크며, 그래프 융합(Conv+BN+ReLU fusion)과 C++ 런타임 호출로 Eager PyTorch 대비 보통 **1.5×–2.5×**, INT8 PTQ 적용 시 메모리 대역폭 축소로 **2×–3×** 단축이 문헌에서 보고된다(`[문헌 수치]`, [OpenVINO Docs](https://docs.openvino.ai/), [ONNX Runtime](https://onnxruntime.ai/)). 단, 본 64ch 4-block 모델에서의 ORT/OpenVINO/TensorRT/FP16/INT8 실측치는 `.venv`에 해당 패키지가 없어 `[미확인]`이다.
  - **데스크톱 vs Windows SER5 적용 분기:**
    - 데스크톱(RTX 5070 보유)에서는 B급 아레나 계약을 한 번 열 바에 CPU `channels_last`/ORT에 머무르기보다 **GPU 이전 + 배치(D4)** 또는 **TensorRT/FP16**을 함께 검토하는 편이 이득이 훨씬 크다.
    - 반면 **Windows SER5(CPU 전용 웹 PC)**에서는 D4(GPU)가 불가능하므로, `fast6`(A급) 이후에도 웹 응답 속도를 더 줄이고 싶다면 **ONNX Runtime / OpenVINO CPU (FP32 또는 INT8 PTQ)**가 가장 현실적인 B급 후속 카드다(단, CPU 인증 및 B급 기력 검증 필요).

---

### 3.3 탐색 알고리즘 변경 방안 — **[모두 C급: 신규 엔진 버전 + 별도 계약]**

이 절의 방안들은 탐색 트리의 의미 자체가 바뀌므로 **동결 V9-D1 / TB-V3의 `ENGINE_HASH`를 유지할 수 없다**. 또한 기존 저장소 결정(`V9-POST-LEARN-PLAN.md` §6.3의 D2 playout cap 기각, S400 가치 라벨 품질 요건)과의 충돌 여부를 반드시 짚어야 한다.

| 방안 (C급) | 원리 및 1차 출처 | 기대 배율 (`[추정]`) | 이 저장소·기존 결정과의 충돌 및 리스크 |
|---|---|---|---|
| **3-1. 수 간 트리 재사용 (Tree Reuse)** | 직전 수의 탐색 트리에서 실제 착수된 자식 서브트리를 다음 수의 루트로 승계 (AlphaGo Zero / KataGo / LC0 표준) | **1.15×–1.35×** (상대 응수가 최선~차선일 때 30%–50% 방문 재사용, `tree` 경로만) | ① 자가대국 루트 Dirichlet 잡음/탐색 온도 재적용 규칙 설계 필요. ② V9-D1의 루트 안전 검사(`V8-C`/`_vct2_veto`)가 서브트리 재사용 시 동일한 방문 분포를 주는지 검증 필요. ③ 강제수(`stage4/5`) 경로를 거치면 트리가 끊겨 재사용률 하락. **C급 중 가장 현실적이나 신규 엔진 버전(v10+)과 계약 필요.** |
| **3-2. 가상 손실(Virtual Loss) / WU-UCT** | 단일 대국 내부에서 다수 스레드가 트리를 병렬 탐색해 GPU 배치 생성 (`Chaslot et al. 2008`; `Liu et al. ICLR 2020`, [arXiv:1810.11755](https://arxiv.org/abs/1810.11755)) | 단일 수 응답 **2×–4×** (웹/단일 대국), 자가대국 총처리량은 다중 대국 배치(D4) 대비 이점 제한적 | ① 자가대국은 이미 6+ 대국을 동시에 돌릴 수 있으므로, 굳이 단일 트리 탐색 품질을 깎는 Virtual Loss 없이도 D4로 GPU 배치를 채울 수 있다. ② S400처럼 시뮬레이션이 400회로 짧을 때 Virtual Loss는 탐색 경로 왜곡 비중이 커 기력 하락 위험이 크다. **자가대국용으로는 비권장(웹 단일 수 초저지연이 절실할 때만 v10+ 검토).** |
| **3-3. 전치 합류 (Transposition / DAG)** | 서로 다른 수순으로 같은 국면에 도달한 트리 노드를 하나로 합류 (KataGo `graphHash` 등) | **1.05×–1.20×** (S400 단기 탐색) | ① 역전파(backup)가 트리에서 DAG로 바뀌며 부모 다중 갱신·사이클 처리 등 구현 복잡도 급증. ② 이미 `ValueLeaf._cache`와 D6(`RootPolicy` 캐시)가 A급으로 평가 중복을 제거하므로, S400에서 DAG까지 갈 실익이 작다. |
| **3-4. Gumbel AlphaZero / 시뮬레이션 축소 (D2류)** | Gumbel-Top-k + Sequential Halving으로 소수 시뮬레이션(예: 16–50회)에서도 정책 개선 보장 (`Danihelka et al., ICLR 2022`, [OpenReview:bERaNdoegnO](https://openreview.net/forum?id=bERaNdoegnO)) | 시뮬레이션 400→50 시 **~5×–7×** (이론) | **기존 프로젝트 결정과 정면 충돌:** ① `V9-POST-LEARN-PLAN.md` §6.3에서 이미 D2(playout cap randomization)를 *"S400 정책/가치 라벨 품질 저하 우려"*로 기각했다. ② 본 엔진의 핵심 문제는 정책 개선이 아니라 **깊은 전술적 오판 방지(V9-D1)와 S400 가치 학습 표본 품질**인데, Gumbel AlphaZero는 정책 개선 보장에 특화되어 있으며 400→32 축소 시 전술 수읽기 깊이와 가치 타깃 정확도가 무너질 위험이 크다. ③ 현재 동결된 V9-D1/TB-V3와 완전히 다른 학습·탐색 체계이므로 v9 단계에는 부적합. |

---

### 3.4 운영·병렬화 최적화 — **[A급, 전체 5위]**

#### 방안 4-1. i5-12600K P-core / E-core `taskset` 격리 + A급 후 워커 수 재스윕 — **[A급]**
- **하드웨어·OS 사실 (`[저장소 실측]` + `[문헌 수치]`):**
  - 본 데스크톱 `lscpu`는 16개 논리 CPU(`0–15`)와 `hypervisor` 플래그(WSL2)를 보고한다(`[마이크로벤치 실측]`). i5-12600K는 물리적으로 **6 P-core(HT 포함 12스레드) + 4 E-core(4스레드)** 하이브리드 구조다.
  - WSL2 하이퍼바이저는 게스트 Linux에 P/E 토폴로지 플래그를 감추므로, 프로세스를 6개 넘게 띄우거나 스레드가 E-core로 밀리면 단일 대국 지연이 들쭉날쭉해지고(straggler), `V9-D-ARENA-1`에서 실측된 것처럼 6→10워커에서 처리량이 **1.0×**에 막힌다(`[저장소 실측]`).
  - `taskset -c 0-11` (P-core 12스레드) 대 `taskset -c 0-5` (비-HT 물리 P-core 6개) 대 기본 `0-15`를 5분 내 짧은 벤치로 비교해 최적 친화도를 고정하는 것은 **0.5일 공수의 순수 A급 운영 개선**이다(WSL2 호스트 스케줄러의 매핑 여부는 실제 벤치로 검증 필요 `[미확인]`).
  - **중요:** `fast6`(A급)로 워커당 CPU 부하가 2.5×–3.0× 줄어든 뒤에는 기존 "6워커 포화" 결론이 달라질 수 있으므로, **A급 적용 직후 6 / 8 / 10 / 12 워커 스윕을 반드시 재측정**해야 한다.

#### 방안 4-2. 프로세스 vs 스레드 및 Python 3.13/3.14 Free-Threaded (`PEP 703`) — **[현 시점 비권장]**
- **현황 (`[문헌 수치]`):**
  - PyTorch 공식 생태계는 실험적 `Python 3.13t` 프리-스레드 지원을 중단하고 **`Python 3.14t` (PyTorch 2.10+)**를 정식 프리-스레드 대상으로 옮겼다([PyTorch Dev/Docs](https://pytorch.org/), Python PEP 703).
  - 그러나 현재 이 저장소의 `.venv`는 **Python 3.12.3**이며, 프리-스레드 `3.14t`로 올리면 PyTorch 멀티스레드 `torch.compile` 제약, C 확장(`_forbidden.so`, `_vcf_core.so`)의 스레드 안전성 재검증, 전 모델·런타임 재인증이 필요하다.
  - 더 근본적으로, **멀티프로세스(워커 6–10개)는 이미 워커 가동률 0.994**(`[저장소 실측]`)로 GIL 병목이 없다. 스레드화가 필요한 유일한 이유는 워커 간 **공유 메모리 캐시(D6/ValueLeaf)**인데, 이는 멀티프로세스 + `multiprocessing.shared_memory` 또는 추론 서버(D4)로 Python 3.12에서 훨씬 안전하게 달성할 수 있다. 따라서 `PEP 703` 전환은 **비권장**이다.

---

### 3.5 남은 47%를 더 쪼개기 위한 프로파일링 도구 (`WSL2` 기준)

본 조사의 마이크로벤치마크로 `_search_candidates_v321`이 47%의 핵심 주범임이 드러났지만, **실제 10판 자가대국 전체(초반·중반·종반 분포 포함)**에서 정확한 비율과 D8의 실제 1회 방문 잎 비율을 확정하려면 사전 계측이 필요하다.

| 도구 | WSL2 데스크톱 적합성 | 장단점 및 본 저장소 권고 |
|---|---|---|
| **경계 `time.perf_counter()` 확장 (`scripts/selfplay_perf_profile.py` 방식)** | **최적 (즉시 사용 가능)** | `T-005`에서 오버헤드 **+1.85%**로 무편향 검증 완료(`[저장소 실측]`). 여기에 `_search_candidates_v321`, `encode_game`, `legal_moves`, `exact_leaf`, `visits==1` 잎 비율 5개 카운터만 추가하면 가장 신뢰도 높은 의사결정 수치를 얻는다. **(1순위 권장)** |
| **`py-spy`** (Rust 샘플링 프로파일러) | 설치 필요 + `ptrace` 권한 주의 | 현재 미설치. WSL2에서 `kernel.yama.ptrace_scope=0` 또는 `sudo`가 필요할 수 있으나, 설치 시 C 확장(`--native`)과 Python 플레임그래프를 1–3% 저오버헤드로 함께 볼 수 있다. **(2순위, C 이식 후 잔여 핫스팟 확인용)** |
| **Linux `perf`** | **WSL2에서 비권장** | WSL2 커널은 하드웨어 PMU 카운터 노출이 제한되고 커널 버전에 맞는 `linux-tools` 별도 빌드가 필요해 설치 마찰이 크다(현재 미설치). |
| **Python `cProfile` / `sys.monitoring`** | 즉시 가능 (단, 편향 주의) | `T-005`에서 이미 확인됐듯 `cProfile`은 잦은 소형 Python 함수 호출을 과대계상한다. 함수 호출 수(`ncalls`) 확인용으로만 쓰고 시간 비중 판단에는 쓰지 않는다. |

---

## 4. 기존 `V9-POST-LEARN-PLAN.md` §6의 D1–D8 방안 재평가 표

`V9-POST-LEARN-PLAN.md` §6에 나열된 D1–D8과 본 조사에서 새로 발굴한 방안을 한 표로 정리한다.

| ID | 내용 | 등급 | 본 조사 재평가 및 권고 |
|---|---|---|---|
| **D8** | 지연 잎 확장 (2차 방문 시점 확장) | **A** | **최우선 1위.** `_search_candidates_v321`(7.4–8.0 ms)과 `RootPolicy`(3.4 ms)를 동시에 절감. |
| **신규 (`fast6-C`)** | `_search_candidates_v321` + `legal_moves_to_mask` C 이식 | **A** | **최우선 2위.** `rest` 47%의 진짜 주범을 기존 `fast5` C 파이프라인으로 제거. |
| **D6** | `RootPolicy` 캐시 (+ `policy_head` 단독 + `legal_mask` 공유) | **A** | **3위.** D8과 함께 묶어 단일 `fast6` 런타임 단계로 투입. |
| **D4** | 다중 대국 GPU 추론 서버 (Policy GPU 이전 + 배치) | **B** | **4위 (A급 완료 후 재평가).** 현재는 Amdahl 상한 1.66×이나 A급 후 타깃 비중 >50%로 상승. |
| **D5** | 솔버 추가 C 이식 (V8-C / VCT2 등) | **A** | **후순위.** 현재 `solver` 13.2%(Amdahl 상한 1.15×)로 작으나, A급 `fast6` + D4 이후에는 비중이 ~40%+로 올라가므로 **장기 2차 C 단계**로 재부상. |
| **D1 / D3** | 기존 데이터 재사용 / 조기 중단(R2–R4) | **운영** | 속도 배율이 아니라 **총 생성 판수 절감**. 엔진 변경 없이 즉시 병행(`SELFPLAY-SCALE-1.md` §6.1). |
| **D2** | Playout cap randomization (S400 일부 축소) | **C** | **기각 유지.** S400 라벨 품질 저하 위험 + 신규 엔진 계약 필요. |
| **D7** | `ValueLeaf` GPU D4 생략(1대칭) 또는 반정밀도 | **B** | **낮은 우선순위.** 현재 `value` 11.4%(상한 1.13×)에 불과하고 D4 불변성/정확도 손실 위험이 있어 D4 서버와 합쳐 검토할 항목이지 단독 선행 비권장. |

---

## 5. 질문 2: Rust (`PyO3` + `maturin`) 이식 심층 평가

### 5.1 이식 범위별 손익 분석 (4단계 시나리오)

| 이식 범위 | 감싸는 T-005 비중 | Amdahl 상한 | FFI / GIL 경계 비용 | 등급 | 이 저장소에서의 실익 평가 |
|---|---:|---:|---|---|---|
| **범위 ①: 후보 생성(`_search_candidates_v321`) + 규칙·마스크만** | ~38%–45% | ~1.8× | **극소** (잎 확장당 1회 호출, 수당 ~150–474회; 호출당 수십 μs 작업 대비 FFI ~0.1–0.5 μs 무시 가능) | **A** | **가장 가성비 높은 범위이나, Rust보다 기존 C(`fast5` 패턴)가 압도적으로 유리.** (이미 `forbidden.c`가 C로 존재하고 280줄 정수 루프라 메모리 안전 위험도 거의 없음) |
| **범위 ②: PUCT 트리 루프 전체 (`puct_value_v1.py` + `puct_v8.py`)** | 47.0% | 1.89× | **주의 (콜백 함정!)** — 네이티브 트리 루프 안에서 매 시뮬레이션마다 Python `RootPolicy`와 `ValueLeaf`를 콜백하면 GIL 획득·Python 객체 변환이 수당 ~800회 발생해 FFI 왕복 비용이 생김. (단, 1회 추론이 1–3 ms이므로 왕복 자체는 <1%이나, 코드 복잡도 대비 범위 ① 대비 추가 이득이 **~2–5%p**뿐!) | **A** (FP 규칙 준수 시) | **실익 낮음.** 범위 ① + D8을 빼고 남는 순수 Python `_select`/`backup`/`play+undo` 비용이 수당 수십 ms(<2%)에 불과하므로, 트리 전체를 Rust로 옮겨도 범위 ①(C) 대비 체감 속도 차이가 미미하다. |
| **범위 ③: 솔버(`vcfcore`, `threats.py`, VCT2, E4-v2)까지 포함** | 47.0% + 13.2% = 60.2% | 2.51× | 적음 (솔버 호출 단위 큼) | **A** | `vcf_core.c`와 `forbidden.c`가 **이미 검증·동결된 C 코드**다. 이를 Rust로 재작성하면 기존 G0/G1/G2 인증을 전부 다시 치러야 하며, C에서 `threats.py`/VCT2 상위 래퍼만 추가 이식하는 편이 훨씬 빠르고 안전하다. |
| **범위 ④: 추론까지 Rust 내장 (`ort` / `tch-rs` / `candle`)** | 최대 86.8%–100% | >7× (이론) | **제거됨** (수 단위로 1회 호출) | **B** (또는 **C**) | **대규모 재설계.** `ort`(ONNX Export + CUDA/TRT provider 관리), `tch-rs`(거대한 `libtorch` C++ 링크·버전 고정), `candle`(생태계 성숙도·커널 속도 검증 필요) 모두 **B급 아레나 계약**과 학습(PyTorch)-추론 이중화 부담이 크다. 현재 소형 64ch 4-block CNN의 GPU 추론은 Python IPC 배치 서버(D4)로도 충분히 포화된다. |

### 5.2 FFI / GIL 경계 비용과 설계 함정

- **호출 입도(Granularity) 원칙 (`[문헌 수치]`):** Python→네이티브 FFI 호출은 인자 언패킹, 참조 카운팅, 예외/패닉 변환 비용이 수십–수백 나노초 걸린다([nanobind benchmarks](https://nanobind.readthedocs.io/en/latest/benchmark.html), [PyO3 Guide](https://pyo3.rs/)).
  - 만약 `Game.play`나 `_move_score` 같은 미세 함수를 Rust `#[pyfunction]`으로 노출해 Python `for` 루프에서 수만 번 호출하면 FFI 비용이 계산 시간을 잡아먹는다.
  - 반대로 `_search_candidates_v321`처럼 **호출당 수 ms짜리 루프 전체를 한 번에 넘기면** FFI 비용은 0.01% 미만으로 무시할 수 있다.
  - 참고로 바인딩 자체의 소형 함수 호출 오버헤드 순위는 문헌 기준 **Raw CPython C API ≈ Cython(`cdef`/`cpdef`) ≈ `nanobind` < `PyO3` < `pybind11`**이다(`nanobind`는 `pybind11` 대비 호출 오버헤드 3×–10× 낮고 바이너리 3×–5× 소형, 컴파일 2.7×–4.4× 빠름 `[문헌 수치]`, [nanobind benchmarks](https://nanobind.readthedocs.io/en/latest/benchmark.html)).

### 5.3 비트 단위 일치(A급) 가능성 검증 (부동소수점 정밀 분석)

동결 엔진 `src/analysis/puct_v8.py`와 `src/analysis/puct_value_v1.py`의 트리 의사결정 연산을 전수 확인한 결과는 다음과 같다(`[저장소 실측]`):

1. **`_search_candidates_v321` (범위 ①):** 부동소수점 연산 **0개** (100% 정수). C든 Rust든 비트 일치 보장이 자명하다.
2. **PUCT 선택·역전파 (범위 ②, `puct_v8.py` L59, L71, L75, L93–L94; `puct_value_v1.py` L64, L131):**
   - 사용되는 실수 연산은 **`+`, `-`, `*`, `/`, `sqrt(max(1, parent.visits))`** 다섯 가지뿐이다.
   - 초월함수 `math.log`는 진단 지표 `prior_entropy` 계산에만 쓰이며 **탐색 선택·방문·착수 결정에는 단 한 번도 들어가지 않는다**.
   - **IEEE 754-2008 정밀 반올림 성질 (`[문헌 수치]`):** 사칙연산(`+`, `-`, `*`, `/`)과 제곱근(`sqrt`, x86-64 `SQRTSD`)은 IEEE 754 표준상 **0.5 ULP 정확 반올림(correctly rounded)**이 의무화되어 있다.
   - **비트 단위 일치를 깨뜨리는 함정과 차단법:**
     - **FMA 축약(contraction):** `child.mean_value + c_puct * ...`를 하드웨어 FMA 1회 반올림으로 합치면 Python(`*` 반올림 후 `+` 반올림)과 1 ULP 달라질 수 있다. Rust `f64`는 `mul_add()`를 명시하지 않는 한 기본적으로 FMA 자동 축약을 하지 않으며, C/C++에서는 `-fno-fast-math -ffp-contract=off`를 명시하면 차단된다.
     - **결합 순서(reassociation):** `child_priors`의 `sum(weights)`와 `value_sum += value`를 Python과 **엄격히 같은 좌→우 순서**로 누적하고, 자동 벡터화 재결합(`-ffast-math`)을 금지해야 한다.
     - **동점 타이브레이크:** `(puct_score, prior, (-r, -c))` 및 루트 `(visits, mean_value, prior, (-r, -c))`의 사전식 비교를 동일하게 구현하면 된다.
   - **결론:** Rust `f64`나 C `double` 모두 위 규칙을 지키면 **PUCT 트리 루프의 A급 비트 단위 일치는 수학적으로 달성 가능**하다. (초월함수가 들어갈 경우에만 OS `libc` 차이를 피하기 위해 순수 Rust [`libm`](https://crates.io/crates/libm) 크레이트가 필요하다.)

### 5.4 대안 6종 종합 비교표

| 항목 | **C (CPython C API, 현 `fast5`)** | **Rust (`PyO3` + `maturin`)** | **C++ (`nanobind` / `pybind11`)** | **Cython** | **mypyc** | **Numba** |
|---|---|---|---|---|---|---|
| **현재 환경 설치 여부** | **설치됨 (`gcc 13.3`)** | **미설치** (`rustc`/`cargo` 없음) | **설치됨 (`g++ 13.3`)**, `nanobind` 미설치 | 미설치 | 미설치 | 미설치 (`numpy`도 `.venv`에 없음!) |
| **개발 공수 (범위 ① 기준)** | **낮음 (3–5일)** — `forbidden.c`·`build.py` 그대로 재사용 | 중–높음 (1–2주: 툴체인·`maturin`·`forbidden.c` FFI/재작성·게이트) | 낮음–중 (`nanobind` 도입 필요, `forbidden.c` 직접 링크 가능) | 낮음–중 (Python 문법 유사, `cdef` 타입 부착) | 낮음 (단, 제한된 정적 Python 부분집합) | 높음/부적합 (`numpy` 미설치 + 동적 트리/객체 지원 취약) |
| **실행 성능 (정수 보드 루프)** | **최상** | **최상** (C와 동등) | **최상** (C와 동등) | 상 (C 대비 근접, `nogil`/C 배열 시) | 중 (2×–5× 수준, Python 객체 오버헤드 잔존) | 중–상 (배열 수치만 강함; 트리·dict·tuple 취약) |
| **메모리·스레드 안전성** | 낮음 (수동 관리; 단 400줄 단일 스레드 정수 코드에서는 위험 통제 가능) | **최상** (컴파일 타임 borrow checker·`Send`/`Sync`) | 중 (RAII/스마트 포인터) | 낮음–중 | 상 (Python 의미론 유지) | 중 |
| **WSL + Windows SER5 빌드·배포** | **이미 검증 완료** (`fast4`/`fast5` `.so`/`.pyd` 빌드·G2 SER5 통과) | **높은 마찰** — Windows에 Rust + MSVC + `maturin` 또는 wheel CI 필요 | 중 (MSVC/`g++` + CMake/scikit-build) | 중 (C 컴파일러 + `.pyx`→`.c` 생성) | 중 (C 확장 빌드 + mypy 엄격 타입) | 낮음(JIT)이나 `.venv`에 `numpy`+`llvmlite` 대규모 의존 추가 |
| **SHA 고정·재현 빌드 (`AGENTS.md` §2.5)** | **최상 (단일 `.c` + `build_info.json`, 외부 크레이트 0개)** | **복잡** — `Cargo.lock` + `rust-toolchain.toml` + `--remap-path-prefix` + `SOURCE_DATE_EPOCH` + 수십 개 크레이트 해시 관리 | 중 (`nanobind` 버전 고정 필요) | 중 (Cython 버전 고정 필요) | 중 (mypy 버전 고정 필요) | 낮음 (JIT 캐시·LLVM 버전 의존, SHA 고정 취약) |
| **추천도 (현 v9 단계)** | **★ 1순위 권장 (범위 ①)** | **비권장 (과잉 투자)** | 2순위 (v10+ 대형 네이티브 전환 시 유력) | 3순위 (이미 C 경로 있어 중복) | 비권장 (성능 한계) | **부적합** (`numpy` 부재·트리 비적합) |

### 5.5 Rust 이식 최종 결론 및 결론이 바뀌는 조건

> **최종 결론: "지금은 안 한다 (v9·동결 엔진 단계 비권장) / 나중에 조건부 재검토"**

**지금 안 하는 4가지 구체적 이유:**
1. **병목의 크기와 성격이 Rust를 정당화하지 못한다:** 마이크로벤치마크로 밝혀진 핵심 병목은 D8(Python 30줄) + D6(Python 캐시) + `_search_candidates_v321`(순수 정수 280줄)이다. 이 280줄 정수 루프를 위해 두 번째 시스템 언어와 Cargo 생태계를 들이는 것은 명백한 과잉 공학이다.
2. **기존 `fast5` C 경로가 이미 검증·정착돼 있다:** `src/rt30/native/forbidden.c`가 C로 동결되어 있고, `build.py` + `build_info.json` + SHA-256 검증 + Windows SER5 빌드까지 검증이 끝나 있다(`docs/h7/tb_v3_fast5_g2_ser5.json`). C 경로로 가면 외부 의존성 0개, 바이너리 ~30–50 KB, 빌드 1초로 끝난다.
3. **재현성·SHA 고정·이중 플랫폼 비용:** `AGENTS.md`의 엄격한 SHA 고정 규칙 아래에서 Rust는 `Cargo.lock`, `rust-toolchain.toml`, `--remap-path-prefix`, Windows SER5용 `maturin` wheel/MSVC 툴체인까지 모두 관리해야 한다.
4. **신경망 병목은 Rust로 안 풀린다:** A급 1–3단계 이후 남는 주 병목은 `solver`(이미 C)와 `Value/Policy` 신경망(PyTorch CUDA/CPU)이다. Rust를 써도 PyTorch를 콜백하면 속도가 같고, `ort`/`tch-rs`로 바꾸면 B급 아레나 계약과 학습-추론 이중화 비용이 생긴다.

**이 결론이 "한다(Rust 또는 C++/`nanobind`)"로 뒤집히는 3가지 조건:**
1. **엔진 아키텍처 전환 (v10+, C급):** 단일 스레드 Python PUCT를 버리고, 단일 대국 내부 멀티스레드 탐색(Virtual Loss/WU-UCT) + 트리 재사용 + 전치표/아레나 메모리 풀 + 네이티브 추론 서버(`ort`/TensorRT)까지 통합하는 **수천 줄 규모의 상주 네이티브 엔진**을 새로 짓기로 결정할 때. (수천 줄의 lock-free 멀티스레드 코드에서는 Rust의 메모리·스레드 안전성이 C 대비 실질적 가치를 낸다.)
2. **A급 `fast6` 이후에도 Python 트리 루프가 여전히 >25%를 차지할 때:** `fast6`(D8 + D6 + `candidates.c`) 적용 후 재계측에서 Python 트리 잔여분이 예상과 달리 병목으로 남고, 탐색 시뮬레이션 예산을 S400 → S1600+로 크게 늘릴 계획일 때.
3. **Windows SER5 배포를 단일 네이티브 바이너리(Python/PyTorch 제거, `ort` 내장)로 전환할 때:** 웹 서버 배포 단순화가 주목표가 되면 Rust + `ort` 단일 바이너리(또는 C++ + `onnxruntime`)의 배포 이점이 역전된다.

---

## 6. 최종 추천 단계별 로드맵 및 검증 설계

**원칙:** ① 기력 아레나 계약이 필요 없는 **A급을 먼저** 끝까지 수확한다. ② 각 단계는 진입 전 **5분 내 사전 측정**으로 기대 이득을 확인하고 진행한다. ③ 모든 구현 단계는 동결 파일(`src/analysis/v9_d1*.py`, `puct_value_v1.py`, `tb_v3*.py`, `fast5*`)을 수정하지 않고 새 런타임 계층(`fast6`)으로 얹는다.

```
[사전 계측 (0.5일)] ──▶ [1단계: fast6 A급 통합 (1주)] ──▶ [2단계: 운영 A급 튜닝 (0.5일)]
                              │                                      │
                              ▼ (예상 누적 tree 2.5×–3.0×)           ▼ (재프로파일링 분기점)
                                                             남은 병목이 policy+value >50%?
                                                            ├── 예 ──▶ [3단계: D4 GPU 배치 서버 (B급, 계약)]
                                                            └── 아니오(solver 지배) ──▶ [3단계 대안: D5 솔버 C 추가 (A급)]
                                                                                │
                                                                                ▼ (v10+ 장기 필요 시)
                                                                       [4단계: C급 트리 재사용 / 네이티브 엔진]
```

### 0단계: 사전 계측 (0.5일, A급·무변경, 데스크톱 유휴 시)
- **목적:** `T-005`의 `scripts/selfplay_perf_profile.py` 방식을 확장한 임시 계측(10판, 1워커)으로 본 조사의 두 가지 미확인 수치를 확정한다.
  1. 실제 S400 10판 전체(초·중·종반 포함)에서 **`_search_candidates_v321`의 정확한 `tree` 비중(%)**과 **`visits == 1` 잎 비율(%)** (D8의 정확한 기대 배율 확정).
  2. D8 적용을 시뮬레이션했을 때 남는 2차 방문 노드들에서의 **D6 `RootPolicy` 캐시 히트율(%)** (단일 수 내부 전치 + 연속 수 재사용).
- **통과 기준:** `_search_candidates_v321` + 1회 방문 잎 절감 예상치가 `tree`의 50% 이상이면 1단계 즉시 착수.

### 1단계: `fast6` 정확 런타임 구축 — **[A급, 기대 `tree` 2.5×–3.0× / 전체 ~2.3×–2.7×]**
- **포함 항목 (모두 A급, 하나의 런타임 ID로 통합해 게이트 1회로 처리):**
  1. **D8 지연 잎 확장:** 2차 방문 하강 시점 확장 래퍼 (`puct_value_v1.search_tree_puct_value` 재바인딩).
  2. **`candidates.c` (`src/rt30/treecore/`):** `_search_candidates_v321` + `legal_mask_bytes` 순수 정수 C 이식 (`rt30/native/forbidden.c` 직접 `#include`, `build.py` + `build_info.json` + SHA-256 고정).
  3. **D6 정책 캐시 + `policy_head` 단독 호출 + 잎 `legal_mask` 공유:** 키 `(board, to_play, last_move)`, 워커당 상한(예: 5만–10만 엔트리)으로 RAM 통제.
- **검증 설계 (`fast5` + `V9-D1-FREEZE` 게이트 재사용):**
  - **G0 (차분):** 1,000+ 국면에서 Python 대 C `_search_candidates_v321` 반환 리스트 100% 순서·내용 일치, `legal_mask` 일치, `policy_head`-only `max_abs_diff == 0.0`.
  - **G1 / F1 (재현):** TB-V3 `fast5` G1(200판/3,201수) 및 V9-D1 `F1`(20판/361수)에서 착수·루트 방문 수·결정 상태 **100% 비트 단위 동일** (`stats.nn_calls`·시간만 예외).
  - **G2 (속도):** 데스크톱(6워커) 및 Windows SER5(2라운드, 최대 수 시간 상한 확인)에서 `fast5` 대비 실측 배율 기록.

### 2단계: 12600K 운영 튜닝 및 재프로파일링 — **[A급, 0.5일]**
- **작업:** `fast6` 위에서 ① `taskset -c 0-11` vs `0-5` vs 기본 `0-15` 비교, ② 워커 수 6 / 8 / 10 / 12 처리량 스윕, ③ `T-005` 경계 프로파일링 재실행으로 **새로운 비용 분해표** 확보.
- **의사결정 분기:**
  - `LEARN-SCALE-1`(5,000–10,000판) 소요 시간이 목표치 이내(예: 2.5×–3.0× 단축으로 5,000판이 ~9–11시간, 10,000판이 ~18–22시간 수준 `[추정]`)로 들어오면 **여기서 멈추고 바로 `LEARN-SCALE-1` 본 실험을 진행**한다.

### 3단계 (선택): 재프로파일링 결과에 따른 후속 가속
- **경로 A (`policy + value`가 남은 시간의 >50%이고 추가 가속이 필요할 때) — D4 통합 GPU 추론 서버 (B급):**
  - `RootPolicy`를 GPU로 이전하고 다중 대국 `Value+Policy` 요청을 고정 크기 패딩 배치(`B_fixed`)로 처리.
  - 필수 검증: 별도 런타임 ID + 동일 seed 재현성 검사(`REPRO_PASS`) + **1,200쌍 S400 아레나 비열등 계약** (사용자 승인).
  - Windows SER5 웹 PC 전용으로는 별도 CPU B급 옵션(ONNX Runtime / OpenVINO)을 독립 검토.
- **경로 B (`solver` 비중이 40%+로 가장 커졌을 때) — D5 솔버 추가 C 이식 (A급):**
  - `threats.py` / `vct2_attack.py` / `V8-C` 루프의 상위 제어부를 기존 `vcfcore` C 계층으로 확장. (A급 `same-move` 게이트만 필요.)

### 4단계 (장기, v10+): C급 탐색 개선 및 네이티브 엔진 재검토
- `LEARN-SCALE-1` 이후 모델·엔진 차기 버전(v10+)을 열 때만 **수 간 트리 재사용(C급)**을 1순위로 검토한다.
- Rust(`PyO3`) 또는 C++(`nanobind`) 전면 이식은 §5.5의 3가지 전환 조건이 충족될 때만 재상정한다.

---

## 7. 미확인 항목 목록

본 조사에서 1차 실측을 수행하지 않았거나 외부 출처에 본 모델 기준 수치가 없어 `[미확인]`으로 남긴 항목은 다음 6건이다.

1. **실제 S400 10판 전체에서의 `visits == 1` 잎 비율과 `_search_candidates_v321` 정확한 게임 평균 비중:** 본 조사는 중반 단일 국면(`ply=20, 21`) CPU 마이크로벤치마크만 수행했으며, 전체 수순 분포 가중 평균은 0단계 사전 계측이 필요하다.
2. **D8(지연 확장) 적용 후 남는 2차 방문 노드에서의 D6 `RootPolicy` 캐시 히트율:** D8이 1회 방문 잎을 제거한 뒤 순수 전치·수 간 중복이 몇 %인지는 0단계 사전 계측 대상이다.
3. **WSL2에서 `taskset -c 0-11` / `0-5`가 호스트 Windows 스케줄러의 P-core/E-core 매핑에 미치는 실제 처리량 차이:** 2단계에서 5분 스윕으로 실측해야 한다.
4. **본 64ch 4-block `PolicyValueNet`에서의 ONNX Runtime / OpenVINO / TensorRT / `torch.compile`(Inductor) / INT8 실측 배율 및 최대 수치 오차:** 현재 `.venv`에 `onnxruntime`/`openvino`/`tensorrt`가 미설치 상태이며 GPU 실행 금지 제약으로 미실측이다.
5. **RTX 5070에서 `RootPolicy` GPU 이전 + 고정 배치(`B_fixed`) 적용 시 실제 착수 불일치율 및 처리량 배율:** GPU 실행 금지 제약으로 미실측(3단계 진입 시 G0 오차 측정으로 확인).
6. **Windows SER5(CPU 전용)에서의 `_search_candidates_v321` C 이식(`fast6`) 실측 단축 배율:** SER5 장비 직접 계측 불가(1단계 G2 SER5 게이트에서 확인).

---

## 8. 참고 문헌 및 저장소 근거 링크

### 8.1 저장소 내부 근거 (`[저장소 실측]`)
- `docs/h7r/v9/V9-POST-LEARN-PLAN.md` (§6.1–§6.5 비용 분해, D1–D8, 워커 스케일)
- `docs/agents/tasks/T-005-perf-profile.md` (`perf_counter` 무편향 계측 방법·결과)
- `docs/h7r/v9/V9-D1-FREEZE-draft.md` (V9-D1 동결 구조·F1 재현 20판/361수)
- `docs/h7r/v9/V9-D-CONFIRM-1-result.md` (V9-D1 vs TB-V3 경로별 시간 비)
- `docs/h7r/research/SELFPLAY-SCALE-1.md` (§4 GPU 배치 비결정성·공개 엔진 대응 `S19`, `S20`, `S32`–`S34`)
- `docs/h7/tb_v3_fast5_g0_base.json`, `tb_v3_fast5_g1.json`, `tb_v3_fast5_g2_desktop.json`, `tb_v3_fast5_g2_ser5.json` (`fast5` 게이트 실측)
- 소스 코드: `src/analysis/puct_value_v1.py`, `src/analysis/puct_v8.py`, `src/search/mcts_v321.py`, `src/search/mcts_v3.py`, `src/search/tactics.py`, `src/renju/game.py`, `src/renju/rules.py`, `src/hybrid/h4_policy.py`, `src/hybrid/h6_value_leaf.py`, `src/hybrid/h6_gate.py`, `src/model/encoding.py`, `src/model/network.py`, `src/rt30/fast5.py`, `src/rt30/vcfcore/{vcf_core.c, build.py}`, `src/analysis/tb_v3_fast5.py`

### 8.2 외부 1차 문헌·엔진·공식 문서
1. **KataGo** (`cpp/search/search.cpp`, `cpp/neuralnet/nneval.cpp`, `nnCache` / `graphHash` / 동적 자식 확장): https://github.com/lightvector/KataGo
2. **Leela Chess Zero (LC0)** (MCTS 트리 구조, `--minibatch-size`, 캐시): https://github.com/LeelaChessZero/lc0 , https://lczero.org/
3. **Rapfi (Gomoku/Renju 증분 라인 패턴·코드북 증류):** Z. Jin, H. Duan, Z. Hang, *"Rapfi: Distilling Efficient Neural Network for the Game of Gomoku"* (2025): https://arxiv.org/abs/2503.13178
4. **Gumbel AlphaZero:** I. Danihelka, A. Guez, J. Schrittwieser, D. Silver, *"Policy Improvement by Planning with Gumbel"* (ICLR 2022 Spotlight): https://openreview.net/forum?id=bERaNdoegnO
5. **WU-UCT (병렬 MCTS):** A. Liu et al., *"Watch the Unobserved: A Simple Approach to Parallelizing Monte Carlo Tree Search"* (ICLR 2020 Oral): https://arxiv.org/abs/1810.11755
6. **Parallel MCTS / Virtual Loss 원전:** G. M. J.-B. Chaslot, M. H. M. Winands, H. J. van den Herik, *"Parallel Monte-Carlo Tree Search"*, Computers and Games (2008), LNCS 5131.
7. **nanobind 공식 벤치마크 (`pybind11` / `Cython` / `Boost.Python` 비교):** W. Jakob: https://nanobind.readthedocs.io/en/latest/benchmark.html
8. **PyO3 / maturin 공식 문서 (FFI·GIL·성능 가이드):** https://pyo3.rs/ , https://www.maturin.rs/
9. **Rust IEEE 754 부동소수점·`libm`·재현 빌드:** Rust Reference (float semantics), 순수 Rust `libm` 크레이트 https://crates.io/crates/libm , Reproducible Builds (Cargo/remap-path-prefix) https://reproducible-builds.org/
10. **PyTorch 결정론·배치 비불변성 및 Free-Threaded (`PEP 703` / `3.14t`):** https://pytorch.org/docs/stable/notes/randomness.html , https://pytorch.org/ , https://peps.python.org/pep-0703/
11. **CPU 소형 모델 추론 런타임 (ONNX Runtime / OpenVINO):** https://onnxruntime.ai/ , https://docs.openvino.ai/
