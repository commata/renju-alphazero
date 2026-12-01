# R3-S400-ACTOR-1: S400 Actor 자가대국 VALUE_ONLY 학습 루프 계약 초안 (미승인)

- 작성일: 2026-12-01. 상태: **계약 고정(fixed, 모든 `approved` 플래그 `false`, 도구·테스트·실행 블록 구현 완료)**.
- 고정 계약 JSON: `docs/h7r/r3/R3-S400-ACTOR-1/actor-contract.json` (초안 `actor-contract.draft.json` 보존)
- 근거: `RL-SURVEY-1` §3, §4.2, §5 (1순위 추천: actor 탐색 예산 `S50 → S400`, `VALUE_ONLY`); `H7-c c3–c5` 원기록(`docs/h7c/c5/decision.json`, `selfplay_c5_seed8805.json`, `labels_c5_report.json`, `value_record.json`, `value_best.json`, `configs/h7c/c1_value.json`).
- 범위: **R3 개발 실험.** champion 교체, 독립 확인, 정식 R4 자동 루프 진입은 이 계약 안에서 하지 않는다. 이 recipe가 `END_STRONGER`를 낸 뒤 별도의 독립 확인 계약(새 표본·전술·시간 gate)을 통과해야 R4 진입 근거가 된다(`docs/h7-rl-plan.md` §5).

---

## 0. 질문과 단일 변수 원칙

1. 지금까지의 자가대국은 모두 `S50` actor로만 수행했다. `H7-c`에서는 `VALUE_ONLY` 레시피가 `c3 → c4 → c5`에서 공식 Arena 50쌍 승급 규칙을 통과했으나, 당시 규칙은 `score > 0.50` 및 단측 하한 `≥ −0.05`의 **비열등 기준**이었고(`c5`: `0.515`, `improvement_lower = −0.03`), 우위가 통계적으로 확정된 것은 아니었다. 이후 `c6–c8`은 `NO_PROMOTION_STREAK`로 중단됐다. 한편 `TB-V3-BUDGET-1`에서는 같은 모델에서 `S400`이 `S50`보다 `+7.0%p` 강함이 확인됐다(근거: `RL-SURVEY-1` §3, §5).
2. **검정력 한계 (사전 기록)**: 본 계약의 `END_STRONGER`는 600쌍(`O1-dev-e/f` 각 300쌍)에서 단측 하한 `> 0`을 요구한다. 기존 `O1` 쌍 점수 표준편차(`≈ 0.25–0.26`) 기준 600쌍의 단측 구간 반폭은 **약 `2%p`**이므로, 사이클당 향상 폭이 약 `2%p` 미만이면 세 사이클 모두 `NOT_ESTABLISHED`로 끝나 `END_BUDGET`이 될 가능성이 높다. 기준을 낮추지 않으며, 이 검정력 한계를 해석 전제로 사전 기록한다.
3. **질문**: 연구 champion(`H3 policy efee483284df` + `c5 value 4e28a62a4a31`)에서 출발해 **`c3–c5`의 `VALUE_ONLY` 학습법(라벨·캐시·학습 설정·seed 수·checkpoint 선택 규칙)을 그대로 고정하고 자가대국 actor 탐색 예산만 `S50 → S400`으로 올렸을 때**, 최대 3사이클 안에 양쪽 S400 개발 Arena에서 champion을 넘는 value 후보가 나오는가.
4. **바꾸는 학습 변수는 단 하나다**:
   - **변경**: 자가대국 actor 탐색 예산 `factor = 1 (S50: 50/100)` → `factor = 8 (S400: 400/800)` (`h7c_budget.make_budget_agent(factor=8)`). 별도의 S400 재탐색 단계는 필요 없어 제거한다.
   - **불변 (`c5` 원기록에서 그대로 이식)**: 자가대국 판수·opening·표본 규칙, `h7c_labels` 설정, `h7c_train_value` 하이퍼파라미터·학습 seed 수·replay anchor·checkpoint 선택 규칙, `H3` policy 및 trunk 동결.
   - **이번 계약 범위 밖(후속 변수로 분리)**: Rolling data window(2순위), `q_ratio` 기반 탐색 $Q$ 혼합(3순위 — 후속 계약 시 `raw_visits`에서 root $Q$ 가중 평균식·관점 부호·트리 밖 stage/solver 수 처리를 사전 정의해야 함, 근거: `RL-SURVEY-1` §5), Playout Cap Randomization, policy 학습(`R3-S400-REARENA-1`이 `CONSISTENT_WITH_MISMATCH`일 때만 별도 후속 계약).

---

## 1. `c3–c5 VALUE_ONLY` 레시피 완전 이식 표 (고정 사항)

결과 차이를 actor 예산(`S50 → S400`) 변화로 읽을 수 있도록, 아래 설정을 `c5` 원기록에서 변경 없이 그대로 고정한다.

### 1.1 출발점 및 모델 연결

| 항목 | 값 |
|---|---|
| 출발점 (= 고정 Arena 상대 champion) | `H3 policy` (`runs/h3_policy_64x4/best.pt`, SHA `efee483284df...`, meta `5648b7fb...`) + `c5 value` (`runs/h7c/c5/value/best.pt`, SHA `4e28a62a4a31...`, meta `1fcb49ea...`) |
| 학습 대상 | **value head만 (`VALUE_ONLY`)**. `policy`는 모든 사이클에서 원본 `H3` 고정(`trunk_frozen: true`, `policy_head_frozen: true`) |
| 사이클 $k$의 actor | `H3 policy` + 사이클 $k-1$에서 선택한 value $v_{k-1}$ ($k=1$은 `c5`), **예산 `S400 (factor=8)`** |
| 사이클 $k$의 학습 초기 parent | 사이클 $k-1$에서 선택한 value $v_{k-1}$ ($k=1$은 `c5`) |
| 사이클별 학습 자료 | 각 사이클은 자기 자가대국 1,000판만 학습(이전 사이클 누적 없음) |
| 동결 제약 | `TB-V3`, `fast5`, `canonical`, `tb_v3_net` 코드 변경 없음. 실행 전 `check_track_b_frozen.py` 필수 |

### 1.2 자가대국 설정 (`docs/h7c/c5/selfplay_c5_seed8805.json` 그대로, 예산만 S400)

| 항목 | `c5` 원기록 | `R3-S400-ACTOR-1` |
|---|---|---|
| 대국 수 / worker / 장치 | 1,000판 / `workers = 6` / `cuda` | **동일** (1,000판 / `workers = 6` / `cuda`) |
| opening 규칙 | `random_plies: 2`, `radius: 2` | **동일** |
| 표본 규칙 | `h7c-sampling-v1` (`SAMPLE_PLIES = 4`, `TEMPERATURE = 1.0`) | **동일** |
| target 형식 | `h7c-target-v1` | **동일** |
| **actor 탐색 예산** | `S50` (`factor = 1`: 50 / 100) | **`S400` (`factor = 8`: 400 / 800) ← 유일한 변경 변수** |

### 1.3 `h7c_labels` 설정 (`docs/h7c/c5/labels_c5_report.json` 그대로)

| 항목 | 고정 값 |
|---|---|
| `from_ply` | `5` |
| `outcome_weight` / `proof_weight` | `0.1` / `1.0` (증명이 결과보다 우선) |
| `prove_losses` / `vct1` | `false` / `false` |
| `probe_game_min_ply` | `4` |
| `fast` / `workers` | `"fast4"` / `12` |
| `split` | 대국 단위 `split_for`, `salt = "h7c-v1"`, `val = 0.05` (뒤 split 중복 국면 mask) |
| `probe_files` | `c5` 기록(`docs/h7c/c5/labels_c5_report.json`)의 13개 고정 목록을 코드로 강제 검증(`verified_probe_files`가 `prepare`와 `labels` 양쪽에서 일치 assert) |

### 1.4 Value 학습 및 Checkpoint 선택 규칙 (`configs/h7c/c1_value.json`, `docs/h7c/c5/value_record.json`, `src/hybrid/h7c_train.py` 그대로)

| 항목 | 고정 값 |
|---|---|
| 설정 파일 | `configs/h7c/c1_value.json` (SHA `d151bc73923549e1e68787a98b676483a21dbda6f89258f01c9768609311aaa0`) |
| **학습 seed 수** | **사이클당 1개 (`seed = 20261025`, `c3–c5`와 동일)**. 학습 seed 간 변동은 구간에 들어가지 않는다 |
| 배치 / 에폭 / 최적화 | `batch_size = 1024`, `epochs = 3.0`, `learning_rate = 0.0002`, `weight_decay = 0.0001`, `min_lr_ratio = 0.05`, `augment_d4 = true`, `device = "cuda"` |
| Replay 혼합 | `cycle:replay = 50:50 per epoch`, 고정 H6 v3 캐시(`replay_anchor_labels_sha256 = b80f617f203b7bf1a579ff48a1056fe4d54fa2b1718818d5d83187a7ecda5084`), `union_masking` 적용 |
| **Checkpoint 선택 규칙** | 균등 간격 `evaluations = 10`회 평가. `replay_val.weighted_mse <= 1.05 * parent.replay_val.weighted_mse` (`h6_guard_ratio = 1.05`)를 통과한 `eligible` 평가 중 `objective = 0.5 * cycle_val.weighted_mse + 0.5 * replay_val.weighted_mse`가 가장 낮은 checkpoint 선택(동률 시 최초 step). 적격 평가가 없으면 `NO_CANDIDATE` |

- **학습 경로 gate**: `c5` 학습 기록(`docs/h7c/c5/value_record.json`) 또는 고정된 `h7c_train_value.py` 경로를 그대로 호출하므로, 새 래퍼가 `h7c_train_value.py`의 입력 검사·`c1_value.json` SHA·선택 규칙을 바꾸지 않음을 `prepare` 및 단위 테스트로 검증한다.

---

## 2. 평가 설계, c 계열 비교 불가 명시, S50 서술용 보조 선택지

### 2.1 새 개발 suite (`O1-dev-e`, `O1-dev-f`) — 실행 순서 무관 고정 생성

- `O1-dev-a/b`와 `O1-dev-c/d`는 이미 결과를 본 개발 suite이므로 재사용하지 않는다.
- 실행 순서와 무관하게 `O1-confirm-b2`, `O1-dev-e`, `O1-dev-f` 세 suite가 항상 동일한 내용으로 서로를 제외하도록, 공용 도구 `scripts/h7r_s400_suites.py`와 레지스트리 `src/hybrid/h7r_suite_seeds_s400.py`에서 **고정 순서 `O1-confirm-b2 (202612011)` → `O1-dev-e (202612012)` → `O1-dev-f (202612013)`**로 한 번에 생성·검증한다(`test_h7r_seeds_v2.py` 규칙 준수).
- 제외 대상: 기존 모든 suite(`O0`, `O1`, `O2`, `O1-confirm-main`, `O1-confirm-anchor`, `O1-dev-a..d`)와 커밋된 모든 기존 v1/v2 계약의 동치류, 그리고 세 신규 suite 상호 간 동치류(`class_id` 겹침 0).
- `TB-V3-BUDGET-2`가 먼저 `suites`를 생성·커밋했다면 본 계약의 `suites` 단계는 재계산 검증(`check`)만으로 동일성을 확인한다.

### 2.2 주 Arena (양쪽 S400) 및 c 계열 기록과의 비교 한계

- **주 Arena**: 사이클 $k$ 후보(`H3 + v_k`) 대 고정 champion(`H3 + c5`), **양쪽 모두 `S400 (factor = 8)`**, `O1-dev-e` 300쌍 + `O1-dev-f` 300쌍(총 600쌍).
- **통계**: 두 suite 50:50 고정 가중, opening pair 단위 층화 percentile bootstrap (20,000회, seed `20261251`, 단측 $\alpha = 0.025$), class 단위 민감도 및 사이클 간 변화($P_k - P_{k-1}$, opening ID 짝맞춤, 서술 전용) 보고.
- **직접 비교 불가 명시**: 주 평가 예산이 `S50`에서 `S400`으로 바뀌고 평가 표본도 `O1-dev-e/f` 600쌍으로 달라졌으므로, **이번 주 Arena 점수는 과거 `H7-c c3–c8`의 S50 공식 Arena(50쌍, 기존 opening) 기록과 직접 수치 비교할 수 없다.** 이번 실험이 직접 답하는 것은 "S400으로 학습한 후보가 S400 실전에서 고정 `c5` champion을 넘는가"이다.

### 2.3 S50 서술용 보조 Arena (검토 확정: 옵션 B 채택)

- 매 사이클 주 S400 Arena 외에 동일 후보(`H3 + v_k`) 대 champion(`H3 + c5`)을 `O1-dev-e/f`에서 **S50으로 300쌍×2 추가 대국**한다(`seeds 9124–9129`).
- 용도: `TB-V3-BUDGET-2`가 다시 `END`로 끝나 배포 예산이 S50으로 남을 경우를 대비해, S400 자가대국으로 학습한 value가 S50에서도 도움이 되는지 확인하는 **서술·진단 전용**(진행 규칙 `CONTINUE`/`STOP_REGRESSION`/`END_STRONGER` 판정에는 넣지 않음).
- 추가 비용: 사이클당 약 **+1.0시간** (`R3` PRESERVE/LOOP S50 실측 arm당 29–32분 × 2, 3사이클 합계 약 +3시간).

---

## 3. 사이클 흐름 및 종료 규칙 (R3 구조 그대로)

사이클 $k \in \{1, 2, 3\}$는 다음 6단계로 진행하며, 단계마다 기록을 `verify` 후 커밋한다. 중단된 단계는 `attempt.HEAD` 핀을 유지한 채 같은 커밋에서 이어간다.

1. `selfplay-k`: `H3 + v_{k-1}`로 **S400** 자가대국 1,000판 (`workers = 6`, run seed `8812`/`8813`/`8814`).
2. `labels-k`: `h7c_labels` (`c5` 설정 그대로, `workers = 12`) → `value_rows.jsonl.gz` + `labels_report.json`.
3. `cache-k`: `build_h6_value_cache.py`로 `train.pt`/`val.pt`/`test.pt` 생성.
4. `train-k`: `h7c_train_value` (`c1_value.json`, parent = $v_{k-1}$, replay = H6 v3, `seed = 20261025`) → 후보 $v_k$ (`NO_CANDIDATE` 시 종료).
5. `arena-contract-k`: v2 개발 Arena 계약 `R3-S400-ACTOR-ARENA-k` 기록.
6. `arena-k`: `O1-dev-e/f` 각 300쌍 양쪽 S400 대국(옵션 B 시 S50 서술용 추가) → `judge-k` 및 진행 결정.

| 조건 (사이클 $k$) | 결정 | 다음 |
|---|---|---|
| `train-k`가 `NO_CANDIDATE` | `END_NO_CANDIDATE` | 넘길 모델이 없으므로 종료 |
| 반칙 발생 (시험 측 $> 0$ 또는 상대 반칙 쌍 $> 0$) | `STOP_ILLEGAL` | 무결성 중단 |
| 주 S400 $P_k$ 단측 하한 $> 0$ | `END_STRONGER` | 루프 종료. $v_k$를 별도 독립 확인 후보로 기록(승급 아님) |
| 주 S400 $P_k$ 단측 상한 $< -0.02$ ($\delta = 2\%\text{p}$) | `STOP_REGRESSION` | 그 모델로 다음 자가대국을 만들지 않고 종료 |
| 그 밖, $k < 3$ | `CONTINUE` | 사이클 $k+1$ (actor 및 parent를 $v_k$로 갱신) |
| 그 밖, $k = 3$ | `END_BUDGET` | 3사이클 안에 champion 대비 우위 미확인으로 종료, champion `c5` 유지 |

- 다중 검정 주의: 최대 3회 `STRONGER` 검정(각 명목 단측 2.5%, 합산 거짓 양성 상한 약 7.5%). 따라서 `END_STRONGER`는 독립 확인 후보 선정용이며, **별도 독립 확인 계약(새 표본·전술·시간 gate)을 통과해야만 champion 교체 및 R4 진입 근거**가 된다.

---

## 4. Seed 배정 (미사용 확인 완료)

| 용도 | 사이클 1 | 사이클 2 | 사이클 3 | 레지스트리 / 근거 |
|---|---|---|---|---|
| 자가대국 run seed (`RUN_SEEDS` 8801–8999) | `8812` | `8813` | `8814` | 기존 사용 `8800–8811` (`8812–8814` 미사용 확인) |
| 새 개발 suite 생성 (`O1-dev-e` / `f`) | `202612012` / `202612013` | — | — | 신규 `h7r-suite-seeds-s400` (`O1-confirm-b2`→`O1-dev-e`→`O1-dev-f` 고정 순서) |
| 주 S400 Arena (`ARENA_SEEDS` 9101–9140) `e` / `f` | `9118` / `9119` | `9120` / `9121` | `9122` / `9123` | `9101–9114` 기사용, `9115` BUDGET-2, `9116–9117` REARENA-1 |
| S50 서술용 보조 Arena (`ARENA_SEEDS`) `e` / `f` | `9124` / `9125` | `9126` / `9127` | `9128` / `9129` | 서술 전용(진행 판정 미반영) |
| Value 학습 seed | `20261025` | `20261025` | `20261025` | `configs/h7c/c1_value.json` 고정(`c3–c5` 동일, 사이클당 1 seed) |
| Bootstrap seed | `20261251` (전 사이클 공통) | | | 저장소 미사용 |

---

## 5. 단계 및 비용 산출 (`TB-V3-BUDGET-1` + `c5` 실측 근거)

| 단계 (사이클당) | 예상 시간 | 산출 근거 |
|---|---|---|
| `selfplay-k` (S400, 1,000판, 6 worker) | **약 4.7–5.0시간** (넓게 3.8–5.5h) | ① `c5` S50 실측 `3,770.6초(62.8분, 평균 45.1수)` × `TB-V3-BUDGET-1` 수당 시간비 `4.448배(confirm)`–`4.809배(timing)` = `279–302분(4.66–5.04h)`. ② 교차검증: `confirm` S400 vs S50 `83.1분` → 양쪽 S400 600판 `135.7분` → 1,000판 `226분` × 길이 비(`45.1/35.1 = 1.285`) = `291분(4.85h)` |
| `labels-k` + `cache-k` (CPU 12 worker) | 약 20–30분 | `c5` / `R3` labels 실측(1,000판) |
| `train-k` (value 1 seed, 3 epoch, ~220 step) | 약 3–5분 | `R2-D1` 6회 `27.5분`(회당 4.6분, RTX 5070) |
| `arena-k` 주 S400 (`O1-dev-e/f` 300쌍×2, 6 worker) | **약 4.5시간** (`4.0–5.2h`) | `TB-V3-BUDGET-1 confirm` `83.1분` × 양쪽 S400 배율 `1.633` × 2 suite = `271분(4.52h)` |
| *(별도 S400 재탐색 단계)* | **0시간 (제거)** | actor가 이미 S400이며 `VALUE_ONLY`라 재탐색 불필요(`R3` 실측 3.2–4.7h/사이클 절감) |
| **사이클당 합계 (옵션 A)** | **약 9.5–10.5시간** | 최대 3사이클 **약 29–32시간** |
| **사이클당 합계 (옵션 B, S50 보조 포함)** | **약 10.5–11.5시간** | `R3` S50 Arena 실측 arm당 29–32분 × 2 ≈ +1.0h/사이클 → 최대 3사이클 **약 32–35시간** |

- 승인 단위(제안): `prepare` → `suites` → `loop` (3회; `loop` 승인 하나로 최대 3사이클 진행, `R3-POLICY-LOOP-1`과 동일).

---

## 6. 데스크톱 실행 블록 (승인 뒤에만 실행)

- 실행 브랜치: `feat/h7-c1` (개발 커밋은 `claude/upbeat-bell-8qncr7`에 올리고, 사용자가 `feat/h7-c1`로 fast-forward한 뒤 데스크톱에서 실행). 각 단계는 `docs/h7r/r3/R3-S400-ACTOR-1/actor-contract.json`에서 해당 `approved.<stage>`가 `true`로 커밋된 뒤에만 실행한다.
- 실행 순서는 `TB-V3-BUDGET-2`·`R3-S400-REARENA-1` 완료를 기다리지 않고 `R3-S400-ACTOR-1`을 먼저 시작해도 된다(`suites`는 고정 순서로 동일 결과를 생성한다).

### ac-P. prepare (`approved.prepare = true` 뒤)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  N=prepare; D=docs/h7r/r3/R3-S400-ACTOR-1; R=runs/h7r/R3-S400-ACTOR-1; L="$R/logs"; T=scripts/h7r_s400_actor.py; O="$D/$N.json"
  tracked(){ git cat-file -e "HEAD:$1" 2>/dev/null; }
  if git diff --cached --quiet; then git pull --ff-only origin feat/h7-c1; fi
  if tracked "$O"; then echo "STOP: $N is already recorded"; exit 1; fi
  mkdir -p "$L"
  python scripts/check_track_b_frozen.py
  rc=0
  if [ ! -e "$O" ]; then
    log="$(mktemp "$L/$N-XXXXXXXX.log")"
    set +e; python -u "$T" prepare --log-name "$(basename "$log")" 2>&1 | tee "$log"; codes=("${PIPESTATUS[@]}"); set -e
    rc="${codes[0]}"; [ "${codes[1]}" -eq 0 ] || { echo "STOP: tee failed"; exit 1; }
    echo "__EXIT__ $rc" >> "$log"
  fi
  [ -f "$O" ] || { echo "__FAILED__ $rc"; exit 1; }
  python "$T" verify --stage "$N"
  paths=("$O")
  shopt -s nullglob
  for f in "$L/$N"-*.log; do
    [[ "$(tail -n 1 "$f")" =~ ^__EXIT__\ [0-9]+$ ]] || continue
    n="$(basename "$f" .log)"; tracked "$D/stage-logs/$n.log" && continue
    python scripts/h7r_d4_records.py copy-logs --resume --src-dir "$L" --pattern "$n.log" \
      --dest-dir "$D/stage-logs" --manifest "$D/stage-logs/$n.manifest.json"
    paths+=("$D/stage-logs/$n.log" "$D/stage-logs/$n.manifest.json")
  done
  expect=(); for f in "${paths[@]}"; do expect+=(--expect "$f"); done
  git add -- "${paths[@]}"
  python scripts/h7r_d4_records.py verify-staged "${expect[@]}"
  git commit -m "H7-R S400-ACTOR: $N exit $rc (records only)"
  git push origin feat/h7-c1
  echo "__RECORDED__ $rc"
)
```

### ac-S. suites (`approved.suites = true` 뒤)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  N=suites; D=docs/h7r/r3/R3-S400-ACTOR-1; R=runs/h7r/R3-S400-ACTOR-1; L="$R/logs"; T=scripts/h7r_s400_actor.py; O="$D/$N.json"
  tracked(){ git cat-file -e "HEAD:$1" 2>/dev/null; }
  if git diff --cached --quiet; then git pull --ff-only origin feat/h7-c1; fi
  if tracked "$O"; then echo "STOP: $N is already recorded"; exit 1; fi
  mkdir -p "$L"
  python scripts/check_track_b_frozen.py
  rc=0
  if [ ! -e "$O" ]; then
    log="$(mktemp "$L/$N-XXXXXXXX.log")"
    set +e; python -u "$T" suites --log-name "$(basename "$log")" 2>&1 | tee "$log"; codes=("${PIPESTATUS[@]}"); set -e
    rc="${codes[0]}"; [ "${codes[1]}" -eq 0 ] || { echo "STOP: tee failed"; exit 1; }
    echo "__EXIT__ $rc" >> "$log"
  fi
  [ -f "$O" ] || { echo "__FAILED__ $rc"; exit 1; }
  python "$T" verify --stage "$N"
  paths=("$O")
  for s in docs/h7r/suites/O1-confirm-b2.json docs/h7r/suites/O1-dev-e.json docs/h7r/suites/O1-dev-f.json docs/h7r/suites/O1-s400-suites-record.json; do
    tracked "$s" || paths+=("$s")
  done
  shopt -s nullglob
  for f in "$L/$N"-*.log; do
    [[ "$(tail -n 1 "$f")" =~ ^__EXIT__\ [0-9]+$ ]] || continue
    n="$(basename "$f" .log)"; tracked "$D/stage-logs/$n.log" && continue
    python scripts/h7r_d4_records.py copy-logs --resume --src-dir "$L" --pattern "$n.log" \
      --dest-dir "$D/stage-logs" --manifest "$D/stage-logs/$n.manifest.json"
    paths+=("$D/stage-logs/$n.log" "$D/stage-logs/$n.manifest.json")
  done
  expect=(); for f in "${paths[@]}"; do expect+=(--expect "$f"); done
  git add -- "${paths[@]}"
  python scripts/h7r_d4_records.py verify-staged "${expect[@]}"
  git commit -m "H7-R S400-ACTOR: $N exit $rc (records only)"
  git push origin feat/h7-c1
  echo "__RECORDED__ $rc"
)
```

### ac-L. loop (`approved.loop = true` 뒤, tmux, 최대 3사이클 약 32–35시간)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  D=docs/h7r/r3/R3-S400-ACTOR-1; R=runs/h7r/R3-S400-ACTOR-1; L="$R/logs"; T=scripts/h7r_s400_actor.py; PIN="$R/attempt.HEAD"
  tracked(){ git cat-file -e "HEAD:$1" 2>/dev/null; }
  field(){ python -c 'import json, sys; v = json.loads(sys.argv[1]).get(sys.argv[2]); print("" if v is None else v)' "$1" "$2"; }
  mkdir -p "$L"; exec 9> "$L/loop.lock"; flock -n 9 || { echo "STOP: another loop block is running"; exit 1; }
  while true; do
    if [ -f "$PIN" ]; then
      [ "$(git rev-parse HEAD)" = "$(cat "$PIN")" ] || { echo "STOP: HEAD moved while step pinned at $(cat "$PIN")"; exit 1; }
    elif git diff --cached --quiet; then
      git pull --ff-only origin feat/h7-c1
    fi
    st="$(python "$T" next)"
    action="$(field "$st" action)"
    if [ "$action" = done ]; then
      rm -f "$PIN"
      echo "__DONE__ $(field "$st" decision)"
      break
    fi
    k="$(field "$st" cycle)"; s="$(field "$st" step)"; O="$(field "$st" record)"
    rc=0
    if [ "$action" = run ]; then
      [ -f "$PIN" ] || git rev-parse HEAD > "$PIN"
      python scripts/check_track_b_frozen.py
      log="$(mktemp "$L/c${k}-${s}-XXXXXXXX.log")"
      set +e
      python -u "$T" step --cycle "$k" --name "$s" --device cuda --log-name "$(basename "$log")" 2>&1 | tee "$log"
      codes=("${PIPESTATUS[@]}")
      set -e
      rc="${codes[0]}"; [ "${codes[1]}" -eq 0 ] || { echo "STOP: tee failed"; exit 1; }
      echo "__EXIT__ $rc" >> "$log"
    fi
    [ -f "$O" ] || { echo "__FAILED__ $rc"; echo "STOP: c$k $s ended without record (HEAD kept)"; exit 1; }
    python "$T" verify --cycle "$k" --name "$s"
    paths=()
    while IFS= read -r f; do paths+=("$f"); done < <(python "$T" files --cycle "$k" --name "$s")
    shopt -s nullglob
    for f in "$L"/c"$k"-"$s"-*.log; do
      [[ "$(tail -n 1 "$f")" =~ ^__EXIT__\ [0-9]+$ ]] || continue
      n="$(basename "$f" .log)"; tracked "$D/stage-logs/$n.log" && continue
      python scripts/h7r_d4_records.py copy-logs --resume --src-dir "$L" --pattern "$n.log" \
        --dest-dir "$D/stage-logs" --manifest "$D/stage-logs/$n.manifest.json"
      paths+=("$D/stage-logs/$n.log" "$D/stage-logs/$n.manifest.json")
    done
    expect=(); for f in "${paths[@]}"; do expect+=(--expect "$f"); done
    git add -- "${paths[@]}"
    python scripts/h7r_d4_records.py verify-staged "${expect[@]}"
    git commit -m "H7-R S400-ACTOR: c$k $s exit $rc (records only)"
    rm -f "$PIN"
    git push origin feat/h7-c1
  done
)
```
