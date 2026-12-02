# R3-S400-REARENA-1: R3 c1 후보의 S400 재평가 진단 계약 초안 (미승인)

- 작성일: 2026-12-01. 상태: **계약 고정(fixed, 모든 `approved` 플래그 `false`, 도구·테스트·실행 블록 구현 완료)**.
- 고정 계약 JSON: `docs/h7r/r3/R3-S400-REARENA-1/rearena-contract.json` (초안 `rearena-contract.draft.json` 보존)
- 근거: `RL-SURVEY-1` §2.2, §4.1 (탐색 예산 불일치 및 PUCT policy sharpening 설명 후보); `R3-POLICY-LOOP-1` c1 기록(`docs/h7r/r3/R3-POLICY-LOOP-1/c1/train.json`, `c1/judge.json`).
- 범위: **개발 진단 전용.** champion 교체, 승급, 독립 확인, R4 진입 근거로 쓰지 않는다(`O1-dev-c/d`는 이미 결과를 본 개발 suite).

---

## 0. 질문과 배경

1. `R3-POLICY-LOOP-1` c1에서 S400 재탐색 목표로 학습한 policy 후보 `L1` (`d7ebb40bdb21`) + `c5` value는 **S50 Arena**(`O1-dev-c/d` 각 300쌍)에서 champion(`H3 + c5`) 대비 **`P_S50 = −3.33%p` (`[−5.33, −1.38]%p`, `WEAKER`)**였다.
2. 작업 가설(`RL-SURVEY-1` §4.1): S400 방문 분포에 맞춰 날카로워진(sharpened) policy prior가 얕은 **S50(50/100 sims)** 탐색에서는 후보 탐색 폭을 좁혀 손해를 보았을 수 있으며, 목표와 같은 **S400(400/800 sims)** 예산으로 평가하면 양상이 달라질 수 있다.
3. **질문**: `L1 + c5`와 `champion(H3 + c5)`을 **양쪽 모두 S400**으로 같은 개발 suite(`O1-dev-c/d` 각 300쌍)에서 다시 겨루면, `L1`이 여전히 `WEAKER`인가 아니면 더는 `WEAKER`가 아닌가.

---

## 1. 고정 사항

| 항목 | 값 |
|---|---|
| 시험 후보 (`L1`) | policy: `runs/h7r/R3-POLICY-LOOP-1/c1/model/best.pt` (`d7ebb40bdb2176f9ccd4662e8ddcb93f5dce6183c4eedd5ef3265641dd77caa0`, meta `acf2b244dd13...`) + value: `runs/h7c/c5/value/best.pt` (`4e28a62a4a31...`, meta `1fcb49ea...`) |
| 비교 상대 (`champion`) | policy: `runs/h3_policy_64x4/best.pt` (`efee483284df...`, meta `5648b7fb...`) + value: `runs/h7c/c5/value/best.pt` (`4e28a62a4a31...`, meta `1fcb49ea...`) |
| 탐색 예산 (양쪽 동일) | **`S400` (`factor = 8`: `simulations = 400`, `tactical_simulations = 800`)**, `h7c_budget.make_budget_agent(factor=8)` |
| 평가 suite | `O1-dev-c` (`309178135227...`, 300쌍) + `O1-dev-d` (`bb12745be284...`, 300쌍) — R3 c1 S50 평가와 동일 opening 집합 |
| 실행 장치 / worker | 데스크톱 GPU (`cuda`), `workers = 6` |
| 동결 제약 | `TB-V3`, `fast5`, `canonical`, `tb_v3_net` 코드 변경 없음. 실행 전 `check_track_b_frozen.py` 필수 |
| S50 대조 기준 기록 | `docs/h7r/r3/R3-POLICY-LOOP-1/c1/judge.json` (`O1-dev-c` 0.46083, `O1-dev-d` 0.47250, `P_S50 = −3.33%p`, `[−5.33, −1.38]`, `WEAKER`) |

- **주의 (표본 규모)**: 두 suite 합계 600쌍(1,200판)이다. `R3` c1과 같은 opening 집합(`O1-dev-c/d`)을 써야 S50 결과와 opening ID 단위로 직접 비교할 수 있다.

---

## 2. 통계 및 사전 고정 판독 규칙

- **주 통계**: 두 suite(`O1-dev-c`, `O1-dev-d`) 50:50 고정 가중, **opening ID로 짝지은 쌍 `(s400_pair_score, s50_pair_score, class_id)` 단위** 층화 percentile bootstrap (`scripts/h7r_p1.py` `stratified_bounds`, 20,000회, seed `20261241`, 단측 $\alpha = 0.025$). class 단위 민감도 병행 보고.
  - 두 실행의 대국 seed가 달라 opening 배열 순서가 다르므로, 반드시 `opening_id`(`history_id`)로 짝짓고 두 suite 모두 300개 opening 집합이 정확히 일치함을 검증한다(불일치 시 거부).
  - S50 원기록(`runs/h7r/R3-POLICY-LOOP-1/c1/arena/O1-dev-{c,d}_L1_vs_champion.json`)은 커밋된 `docs/h7r/r3/R3-POLICY-LOOP-1/c1/judge.json`의 `arm_records_sha256`과 대조한다.
- **주 지표**:
  - $P_{\text{S400}} = \text{score}_{\text{S400}} - 0.5$: 단측 하한 $> 0$ → `STRONGER`, 단측 상한 $< 0$ → `WEAKER`, 그 밖 → `NOT_ESTABLISHED`.
  - $\Delta_{\text{budget}} = P_{\text{S400}} - P_{\text{S50}} = \text{score}_{\text{S400}} - \text{score}_{\text{S50}}$: 짝지은 opening 쌍을 층화 재표집해 단측 하한/상한 산출.
- **사전 고정 진단 판정 (검토 반영 확정)**:

| 조건 | 진단 판정 | 후속 분기 |
|---|---|---|
| 반칙 발생 (시험 측 $> 0$ 또는 상대 반칙 쌍 $> 0$) | `INVALID_ILLEGAL` | 무결성 점검 후 중단 |
| $\Delta_{\text{budget}}$ 단측 하한 $> 0$ **이고** $P_{\text{S400}}$이 `WEAKER`가 아님 (즉 $P_{\text{S400}}$ 단측 상한 $\ge 0$) | **`CONSISTENT_WITH_MISMATCH`** | 예산 불일치 가설과 부합. `R3-S400-ACTOR-1`의 후속 변수로 **policy 학습 계약**을 열 수 있음 |
| $P_{\text{S400}}$ 단측 상한 $< 0$ (`WEAKER`) | **`STILL_WEAKER_AT_S400`** | 예산 불일치만으로 설명되지 않음. **policy 학습 보류** |
| 그 밖 (예: $P_{\text{S400}}$은 `NOT_ESTABLISHED`이나 $\Delta_{\text{budget}}$ 단측 하한 $\le 0$) | **`INCONCLUSIVE`** | 격차 축소가 통계적으로 미확정. **policy 학습 보류** |

- **추가 서술 지표**: `move_split`, `score_split`, 수당 평균/p95 시간, 색별 점수.

---

## 3. Seed 배정 (미사용 확인 완료)

| 용도 | Seed | 레지스트리 / 근거 |
|---|---|---|
| `O1-dev-c` (300쌍, S400 vs S400) | `9116` | `hybrid.h7r_seeds.ARENA_SEEDS` (`9101–9140`; 기존 사용 `9101–9114`, `9115`는 `TB-V3-BUDGET-2` 예약) |
| `O1-dev-d` (300쌍, S400 vs S400) | `9117` | `hybrid.h7r_seeds.ARENA_SEEDS` |
| Bootstrap (20,000회) | `20261241` | 저장소 미사용 |

---

## 4. 단계 및 비용 산출 (`TB-V3-BUDGET-1` 실측 근거)

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| `prepare` | `L1`·`H3`·`c5` 체크포인트/메타데이터 SHA, `O1-dev-c/d` SHA, R3 c1 기록 SHA, seed 충돌 검사 | 수 분 |
| `arena` | v2 평가 계약 기록 → `O1-dev-c` 300쌍 + `O1-dev-d` 300쌍 (양쪽 S400, 6 worker, 이어하기 지원) → judge | **약 4.5시간 (4.0–5.2시간)** |

- **산출 근거 (`TB-V3-BUDGET-1 confirm-0qDkyexk.log`, `confirm.json`)**:
  - `TB-V3-BUDGET-1 confirm` (S400 vs S50, 300쌍 = 600판, 6 worker, RTX 5070): 총 21,071수(평균 35.1수/판), 벽시계 **`83.1분`**.
  - 수당 평균 시간 실측: S400 **`2.3083초/수`**, S50 **`0.5190초/수`**.
  - 한쪽 S50을 S400으로 바꿀 때의 시간 배율:
    $$\frac{2.3083 + 2.3083}{2.3083 + 0.5190} = \frac{4.6166}{2.8273} \approx 1.633\text{배}$$
  - 따라서 **S400 vs S400 300쌍(600판)** 예상 벽시계 = $83.1\text{분} \times 1.633 \approx 135.7\text{분} \approx \mathbf{2.26\text{시간}}$ (대국 길이 편차 감안 `2.0–2.6시간`).
  - **두 suite 합계 600쌍(1,200판)** 예상 벽시계 = $135.7\text{분} \times 2 \approx 271\text{분} \approx \mathbf{4.5\text{시간}}$ (`4.0–5.2시간`).

---

## 5. 데스크톱 실행 블록 (승인 뒤에만 실행)

- 실행 브랜치: `feat/h7-c1` (개발 커밋은 `claude/upbeat-bell-8qncr7`에 올리고, 사용자가 `feat/h7-c1`로 fast-forward한 뒤 데스크톱에서 실행). 각 단계는 `docs/h7r/r3/R3-S400-REARENA-1/rearena-contract.json`에서 해당 `approved.<stage>`가 `true`로 커밋된 뒤에만 실행한다.

### ra-P. prepare (`approved.prepare = true` 뒤)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  N=prepare; D=docs/h7r/r3/R3-S400-REARENA-1; R=runs/h7r/R3-S400-REARENA-1; L="$R/logs"; T=scripts/h7r_s400_rearena.py; O="$D/$N.json"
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
  git commit -m "H7-R REARENA-1: $N exit $rc (records only)"
  git push origin feat/h7-c1
  echo "__RECORDED__ $rc"
)
```

### ra-AC. arena-contract (`approved.arena = true` 뒤, 대국 전 계약 커밋)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  AC=docs/h7r/contracts-v2/R3-S400-REARENA-1-ARENA.json; T=scripts/h7r_s400_rearena.py
  tracked(){ git cat-file -e "HEAD:$1" 2>/dev/null; }
  if git diff --cached --quiet; then git pull --ff-only origin feat/h7-c1; fi
  if tracked "$AC"; then echo "STOP: $AC already recorded"; exit 1; fi
  python scripts/check_track_b_frozen.py
  [ -f "$AC" ] || python -u "$T" arena-contract
  git add -- "$AC"
  python scripts/h7r_d4_records.py verify-staged --expect "$AC"
  git commit -m "H7-R REARENA-1: arena-contract (records only)"
  git push origin feat/h7-c1
)
```

### ra-A. arena (`ra-AC` 커밋 뒤, tmux, 약 4.5시간)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  N=arena; D=docs/h7r/r3/R3-S400-REARENA-1; R=runs/h7r/R3-S400-REARENA-1; L="$R/logs"; T=scripts/h7r_s400_rearena.py
  O="$D/judge.json"; PIN="$R/$N.HEAD"
  tracked(){ git cat-file -e "HEAD:$1" 2>/dev/null; }
  mkdir -p "$L"; exec 9> "$L/$N.lock"; flock -n 9 || { echo "STOP: another $N block is running"; exit 1; }
  if tracked "$O"; then rm -f "$PIN"; echo "STOP: $N is already recorded"; exit 1; fi
  if [ -f "$PIN" ]; then
    [ "$(git rev-parse HEAD)" = "$(cat "$PIN")" ] || { echo "STOP: HEAD moved since $N started"; exit 1; }
  elif git diff --cached --quiet; then
    git pull --ff-only origin feat/h7-c1
  fi
  rc=0
  if [ ! -e "$O" ]; then
    [ -f "$PIN" ] || git rev-parse HEAD > "$PIN"
    python scripts/check_track_b_frozen.py
    log="$(mktemp "$L/$N-XXXXXXXX.log")"
    set +e; python -u "$T" arena --device cuda --log-name "$(basename "$log")" 2>&1 | tee "$log"; codes=("${PIPESTATUS[@]}"); set -e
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
  git commit -m "H7-R REARENA-1: $N exit $rc (records only)"
  rm -f "$PIN"
  git push origin feat/h7-c1
  echo "__RECORDED__ $rc"
)
```

---

## 6. 결과 (2026-12-02)

### 6.1 단계 기록

| 단계 | 승인 | 기록 | 결과 |
|---|---|---|---|
| prepare | `36aa26a` | `8a235be` | PASS. 실행 HEAD `05a3f40`(clean). L1·H3·c5 모델 SHA, O1-dev-c/d, R3 c1 S50 arm 원본 SHA, seed 9116/9117 미사용 확인 |
| arena-contract | `36aa26a` | `f44f05c` | `R3-S400-REARENA-1-ARENA` (`3d02a5f52dbd`). 계약에서 다시 만든 본문과 같다 |
| arena | `36aa26a` | `3f6db24` | 실행 HEAD `f44f05c`(clean). 600쌍(1,200판), O1-dev-c 168.1분 + O1-dev-d 149.9분 = 약 5.3시간(예상 4.0–5.2시간) |

- 로그 `arena-maekfw14.log`는 `__EXIT__ 0`이고 SHA가 manifest와 같다.
- S50 기준 arm 두 개(`18847e1cec74`, `2022a6deb94f`)는 R3 c1 judge에 기록된 SHA와 같다.
- 클라우드 대조: prepare·judge의 stamp(승인 시점 계약 SHA, experiment `9d4eb8d7b2af`), arena 계약 재생성 일치, 기록된 구간에 판정 규칙을 적용한 결과. S400 arm 원본(`runs/`)은 커밋되지 않으므로 bootstrap은 클라우드에서 다시 계산하지 않았다(데스크톱 `verify`가 원본으로 다시 계산해 통과).

### 6.2 대국 결과

| suite | 예산 | 점수 | 시험 측 반칙 | 상대 반칙 쌍 | score_split (+ / −) | move_split | 흑 / 백 점수 |
|---|---|---:|---:|---:|---|---:|---|
| O1-dev-c | **S400 (이번)** | 0.4875 | 0 | 0 | 91 (43 / 48) | 215 | 0.497 / 0.478 |
| O1-dev-c | S50 (R3 기록) | 0.4608 | 0 | 0 | 100 (36 / 64) | 215 | 0.477 / 0.445 |
| O1-dev-d | **S400 (이번)** | 0.4983 | 0 | 0 | 87 (44 / 43) | 224 | 0.478 / 0.518 |
| O1-dev-d | S50 (R3 기록) | 0.4725 | 0 | 0 | 83 (33 / 50) | 210 | 0.443 / 0.502 |

- score_split은 쌍 점수가 0.5가 아닌 쌍이다. S50에서는 L1이 진 쌍이 이긴 쌍보다 많았고(36/64, 33/50), S400에서는 거의 같았다(43/48, 44/43). 서술이며 판독이 아니다.

### 6.3 판독

opening_id로 짝지은 600쌍, 두 suite 50:50, opening 쌍 단위 층화 bootstrap(20,000회, seed 20261241), 단측 α 0.025.

| 지표 | 추정 | 단측 하한 | 단측 상한 | 판독 |
|---|---:|---:|---:|---|
| P_S50 (R3 기록) | −3.33%p | −5.33%p | −1.38%p | WEAKER |
| **P_S400** | **−0.71%p** | −2.71%p | +1.29%p | NOT_ESTABLISHED |
| **Δ_budget = P_S400 − P_S50** | **+2.63%p** | **−0.25%p** | +5.46%p | — |

- suite별 Δ 점추정: O1-dev-c +2.67%p, O1-dev-d +2.58%p.
- class 단위 민감도: 같은 구간, 같은 판정.

| 판정 규칙 (사전 고정) | 조건 | 이번 값 | 충족 |
|---|---|---|---|
| CONSISTENT_WITH_MISMATCH | Δ 하한 > 0 그리고 P_S400 상한 ≥ 0 | Δ 하한 −0.25%p | ✗ |
| STILL_WEAKER_AT_S400 | P_S400 상한 < 0 | +1.29%p | ✗ |
| INCONCLUSIVE | 그 밖 | | ✓ |

### 6.4 결론

- **판정: `INCONCLUSIVE`. 규칙대로 policy 학습은 보류하고, R3-S400-ACTOR-1은 VALUE_ONLY를 유지한다.**
- 할 수 있는 말
  - S50에서 L1은 champion보다 약했다(R3 기록).
  - 같은 opening에서 양쪽 S400으로 두면, L1이 약하다는 것이 확인되지 않았다.
  - 두 suite 모두 S50 → S400에서 L1의 상대 점수가 약 +2.6%p 오르는 방향이었다(점추정).
- 이 기록으로 확정할 수 없는 것
  - "R3 policy 퇴보의 원인은 예산 불일치다": Δ 하한이 0을 넘지 못했다.
  - "S400에서 L1은 champion과 같다": P_S400 구간이 −2.71 ~ +1.29%p로 넓다.
  - 결과가 경계에 가깝다는 이유로 규칙을 다시 해석하거나 같은 suite로 표본을 늘려 재판정하지 않는다. 이 질문을 다시 보려면 새 표본과 새 계약이 필요하다.
- 범위: 개발 진단. O1-dev-c/d는 이미 결과를 본 suite이고, 후보는 R3 c1 하나다. champion·canonical·웹은 바뀌지 않는다.
