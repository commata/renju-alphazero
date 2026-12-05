# TB-V3-BUDGET-2: S400 배포 재확인 계약 초안 (미승인)

- 작성일: 2026-12-01. 상태: **계약 고정 (전 단계 `prepare`, `suites`, `e1_build`, `confirm` 승인 완료; `e1-build` 2묶음 `READY` 확인 후 `confirm` 승인)**. **실행 완료: `PASS` (2026-12-04, §9)**.
- 고정 계약 JSON: `docs/h7r/budget/TB-V3-BUDGET-2/budget2-contract.json` (초안 `budget2-contract.draft.json` 보존)
- 근거: `RL-SURVEY-1` §2.3, §3, §4.3; `TB-V3-BUDGET-1` (`ae05ba1`); `TB-V3-BUDGET-DIAG-1` (`863f808`); `TB-V3-BUDGET-DIAG-FAST5-1` (`7258fa6`, `8461bdc`, `3dfa513`).
- 원칙: **`TB-V3-BUDGET-1`의 `END` 판정은 그대로 보존**한다. 이미 결과를 본 확인 대국(`O1-confirm-main` seed 9111)이나 E1 dev 표본(`e1_manifest.json`)을 바뀐 규칙으로 다시 판정하지 않고, **새 확인 표본 + 새 E1 전술 표본 + 사전 고정 UNKNOWN 규칙**으로 처음부터 재판정한다.

---

## 0. 배경과 목적

1. `TB-V3-BUDGET-1`에서 원본 canonical 모델(`H3 policy efee483284df` + `H6 v3 value a0fcccc401a8`)의 `S400`은 `S50` 대비 **+7.0%p** (`[+4.0, +10.0]%p`, `STRONGER`), 반칙 0, 수당 시간 평균 4.45배 / p95 4.22배(5.5배 상한 통과)를 기록했다. 그러나 E1 전술 gate에서 `rescue_rate`가 `12/15` 대 `15/15`로 실패해 `END`로 종료됐다.
2. 후속 진단 `TB-V3-BUDGET-DIAG-1`과 `TB-V3-BUDGET-DIAG-FAST5-1`에서 replay 실패 3건은 모두 동일 국면 `8411-p8-white/11`의 `[8,9]` 착수였고, 기존 B0 판정 예산(1,000만 노드 / 10만 호출)에서 `UNKNOWN`이었으나 `fast5` 네이티브 VCF 경로의 B2 예산(1억 노드 / 100만 호출, 실측 22.6M 노드 / 264,696 호출 / 54.23초)에서 `VCT2_CLEAR`로 판정됐다(근거: `RL-SURVEY-1` §4.3).
3. **질문**: `fast5` B2 진실값 판정 예산과 양쪽 동일 UNKNOWN 처리 규칙을 사전에 고정하고, **새 확인 오프닝 300쌍과 새 E1 전술 표본**에서 `S400` 대 `S50`을 다시 평가할 때 `S400`이 데스크톱 GPU `canonical` 배포 후보 gate를 모두 통과하는가.

---

## 1. 고정 사항 (TB-V3-BUDGET-1과 동일 구조)

| 항목 | 값 |
|---|---|
| 모델 쌍 (양쪽 동일) | 원본 canonical: `runs/h3_policy_64x4/best.pt` (`efee483284df`, meta `5648b7fb...`) + `runs/h6_value_head_v3/best.pt` (`a0fcccc401a8`, meta `51fd3fa4...`) |
| 시험 예산 | `S400` (`factor = 8`: `simulations = 400`, `tactical_simulations = 800`, `h7c_budget.make_budget_agent(factor=8)`) |
| 기준 상대 | `S50` (`factor = 1`: `simulations = 50`, `tactical_simulations = 100`, 동결 TB-V3 Resolve / fast5) |
| 실행 장치 / worker | 데스크톱 GPU (`cuda`), `workers = 6` (E1 truth 판정은 CPU + fast5 네이티브 바인딩) |
| 동결 제약 | `TB-V3` 엔진(63파일), `fast5`, `canonical`, `tb_v3_net` 코드 변경 없음. 실행 전 `check_track_b_frozen.py` 필수 |
| 수당 시간 상한 | 확인 300쌍에서 `ratio_exact` (unrounded) 평균 ≤ `5.5` 및 p95 ≤ `5.5` (`TB-V3-BUDGET-1`과 동일) |
| 통계 설정 | 300쌍, opening pair 단위 percentile bootstrap 20,000회, 단측 $\alpha = 0.025$, class 단위 민감도 병행 보고 |

- `TB-V3-BUDGET-1`의 `timing` 단계에서 이미 데스크톱 GPU 기준 `S400`이 4.81배(p95 4.53배)로 선택됐고 `confirm`에서도 4.45배(p95 4.22배)가 확인됐으므로, 본 계약은 `S400 (factor = 8)` 단일 예산을 시험 대상으로 고정하고 `confirm` 300쌍에서 5.5배 시간 gate를 그대로 적용한다.

---

## 2. 사전 고정 UNKNOWN 처리 규칙 (핵심 변경점)

근거: `TB-V3-BUDGET-DIAG-FAST5-1` (`7258fa6`, `8461bdc`, `3dfa513`), `RL-SURVEY-1` §4.3.

1. **진실값 판정 경로 고정 (`fast5` 필수)**:
   - 모든 E1 전술 평가 및 진실값 판정 프로세스는 시작 시 `fast5`를 설치하고, 판정기의 VCF 바인딩이 `rt30.fast5.find_vcf_with_stats`임을 코드로 검증한다(네이티브 빌드 식별값을 기록에 저장).
   - `fast5`가 바인딩되지 않은 순수 Python 경로로의 폴백은 금지한다(fail-closed).
2. **진실값 판정 예산 고정 (B2 수준)**:
   - `node_limit`: `20,000` (개별 VCF 호출당 노드 한도 — B0·B2 동일)
   - `call_limit`: `1,000,000` (착수당 총 VCF 호출 한도 — B0의 10배)
   - `node_budget`: `100,000,000` (착수당 총 노드 한도 — B0의 10배)
   - 단건 시간 상한(안전장치): `360초` (`DIAG-FAST5-1` B2 실측 `54.23초`의 약 6.6배; 시간 초과 시 `TIMEOUT`으로 구분 기록).
3. **UNKNOWN / TIMEOUT 처리 규칙 (양쪽 대칭)**:
   - B2 예산 + `fast5` 경로에서도 `UNKNOWN` 또는 `TIMEOUT`으로 남은 최종 착수는 **`S50`과 `S400` 양쪽 모두에서 동일하게 실패(`TRUTH_UNRESOLVED`, `rescue_rate` 미통과)**로 집계한다.
   - 한쪽만 예외로 제외하거나 사후에 예산을 B3 이상으로 올리지 않는다.

---

## 3. 새 표본 설계 (재판정 금지)

### 3.1 새 확인 오프닝 suite (`O1-confirm-b2.json`) — 실행 순서 무관 고정 생성

- `O1-confirm-main.json`(560개)은 이미 `TB-V3-BUDGET-1`(seed 9111)이 300개를 사용해 260개만 남는다.
- 실행 순서와 무관하게 `O1-confirm-b2`, `O1-dev-e`, `O1-dev-f` 세 suite가 항상 동일한 내용으로 서로를 제외하도록, 공용 도구 `scripts/h7r_s400_suites.py`와 레지스트리 `src/hybrid/h7r_suite_seeds_s400.py`에서 **고정 순서 `O1-confirm-b2 (202612011)` → `O1-dev-e (202612012)` → `O1-dev-f (202612013)`**로 한 번에 생성·검증한다.
- 제외 대상: 기존 모든 suite(`O0`, `O1`, `O2`, `O1-confirm-main`, `O1-confirm-anchor`, `O1-dev-a`, `O1-dev-b`, `O1-dev-c`, `O1-dev-d`) 및 suite 생성 직전까지의 모든 커밋된 v1/v2 계약의 오프닝 동치류, 그리고 세 신규 suite 상호 간 동치류(`class_id` 겹침 0 검증).
- 어느 계약(`TB-V3-BUDGET-2` 또는 `R3-S400-ACTOR-1`)이 먼저 `suites`를 실행하든 결과 파일은 바이트 단위로 동일하며, 이미 생성·커밋된 경우 뒤쪽 계약은 `check`로 동일성만 검증한다.

### 3.2 새 E1 전술 표본 (`e1_budget2_manifest.json`) — 옵션 E1-B 확정

- `docs/mcts-v8-results/e1/e1_manifest.json`(45국면: `E1-P` 5, `E1-C` 40)은 이미 `TB-V3-BUDGET-1`에서 결과를 본 표본이므로 재사용하지 않는다.
- 기존 `e1h_manifest.json`(40국면)은 `E1-C` 40개·`E1-P` 0개여서 `rescue_rate` 분모가 0이므로 단독 대체할 수 없다.
- **검토 확정 (옵션 E1-B, `root_vct2_check = False` 원천)**: 학습 데이터 및 기존 Arena와 완전히 분리된 **`h7r-suite-seeds-s400` 전용 E1 원천 seed(`202612021–202612030`)**로 **원본 canonical 모델(`H3 + H6 v3`) S50 + `root_vct2_check = False`** 대국을 새로 생성해 원천으로 사용한다.
  - **`root_vct2_check = False` 근거**: 원본 E1 dev 표본(`e1_build_suite.py`)은 VCT2 검사가 꺼진 `h5_policy` / `s3_base` arm의 트리 착수 **3,991개**에서 `PROVEN_LOSS` 6개(`0.15%`), `E1-P` 5개(`0.125%`)를 얻었고, 반면 VCT2 검사가 켜진 `e1h` 표본에서는 손실 국면이 **0개**였다. canonical TB-V3 S50은 root VCT2 검사와 E4 공격을 함께 쓰므로 VCT2를 켠 채로는 깊이 2 손실 국면이 거의 나오지 않는다. 원천 대국과 `pool` 생성 모두 동일하게 `root_vct2_check = False`를 적용하면 트리의 첫 선택이 지는 국면이 형성되며, 이는 E1 gate가 측정하려는 "S400이 S50만큼 진 수를 피하는가"에 정확히 부합한다(원천·screen·pool은 S400 결과를 보지 않으므로 엿보기 없음).
  - **상한 재산정 근거 (10묶음 = 1,000판)**: 원본 VCT2-off 수율(트리 착수당 `PROVEN_LOSS 0.15%`, `E1-P 0.125%`) 기준, canonical S50 대국 1,000판은 약 12,000 트리 착수(원본 3,991개의 약 3배)를 제공하므로 기대 `E1-P ≈ 15`개로 목표(`≥ 5`)를 안정적으로 확보할 수 있다.
- **묶음 단위 추가, 선택 규칙, 병렬 pool, `INVALID_INSUFFICIENT_E1P` 규칙 (사전 고정)**:
  - 묶음 크기 및 상한: **100판/묶음**, **최대 10묶음 (최대 1,000판, seeds `202612021–202612030`)** (`opening_rule: random_plies=2, radius=2`, `sampling: SAMPLE_PLIES=4, T=1.0`, `workers=6`, `device=cuda`).
  - 각 묶음 종료 후 S50(VCT2 off) tree 착수를 `screen`(depth 0–2, `SCREEN_BUDGET`, `fast5` 바인딩 필수)한다.
  - **선택 규칙 (`e1_build_suite.select()`와 동일)**:
    - `PROVEN_LOSS`: `(batch_idx, game_index, color=ply%2, ply)` 순 정렬 뒤 **같은 색의 연속 수(`ply - 2`)만 동일 episode로 제외**하고, 기존 `e1`·`e1s`·`e1h` 및 선행 손실 국면과의 **D4 중복을 제외**한다.
    - `E1-C` control: 누적 `VCT2_CLEAR`에서 seed `20261232`로 추출하되 **한 판당 최대 1개**만 허용하고, 기존 제외·손실·선택된 control과의 D4 중복을 제외해 최대 40개를 뽑는다.
  - **병렬 pool 및 1분 진행 출력**: 선택된 `PROVEN_LOSS` 국면의 `pool`(VCT2 off, 국면당 3 seed + **`fast5` B2 진실값 예산**)은 `ProcessPoolExecutor` + `run_chunks` + `Progress`(1분 단위 진행/heartbeat 출력, `pool-cache.jsonl` 재개 지원)로 병렬 실행하고, 결과는 완료 순서와 무관하게 **후보 key 순서로 결정적으로 취합**한다.
  - **`E1-P >= 5`에 도달한 첫 묶음에서 중단**하고 `docs/h7r/budget/TB-V3-BUDGET-2/e1_budget2_manifest.json`으로 동결한다.
  - 10묶음(1,000판) 상한에 도달했는데도 **`E1-P < 5`**이면 `e1-build.json`에 **`status: "INVALID_INSUFFICIENT_E1P"`, `verdict: "END"`**를 기록하고 종료한다 — **판정 없음(`confirm` 실행 금지), 계약 종료(`END`), `canonical` S50 유지**.

---

## 4. Seed 배정 (미사용 확인 완료)

| 용도 | Seed | 레지스트리 / 근거 |
|---|---|---|
| 새 확인 suite 생성 (`O1-confirm-b2`) | `202612011` | 신규 `h7r-suite-seeds-s400` (`O1-confirm-b2`→`O1-dev-e`→`O1-dev-f` 고정 순서 생성) |
| 확인 대국 300쌍 (`S400 vs S50`) | `9115` | `hybrid.h7r_seeds.ARENA_SEEDS` (`9101–9140`; 기존 사용 `9101–9114`, `9115` 미사용 확인) |
| E1-B 원천 S50 대국 (100판×최대 10묶음, `root_vct2_check=False`) | `202612021–202612030` | 신규 `h7r-suite-seeds-s400` 전용 등록(`conflicts()`로 v1/v2/dev2/학습 seed 충돌 0 검증) |
| Bootstrap (20,000회) | `20261231` | 저장소 미사용 |
| E1 표본 control 추출 seed | `20261232` | 저장소 미사용 (`e1_build_suite.py` 기존 `2611`과 분리) |

---

## 5. Gate 및 판정 규칙 (`TB-V3-BUDGET-1`과 동일 구조)

- `e1-build`가 `INVALID_INSUFFICIENT_E1P`(10묶음 1,000판 상한에서 `E1-P < 5`)로 끝나면 **판정 없음, `END`, `confirm` 금지, `canonical` S50 유지**.
- 그 외에는 네 항목을 모두 통과해야 `PASS`, 하나라도 실패하면 `END`(실패 항목 기록, `canonical` S50 유지):

1. **강도 (`P STRONGER`)**: `P = score - 0.5`의 단측 95% 하한 $> 0$ (class 단위 민감도 병행 보고).
2. **반칙 (`no illegal move`)**: 시험 측 반칙 `0`, 상대 반칙 쌍 `0`.
3. **수당 시간 (`time ratios <= 5.5`)**: 확인 300쌍에서 `ratio_exact` 평균 $\le 5.5$ **및** p95 $\le 5.5$.
4. **E1 전술 gate (새 표본, `fast5` B2 truth, 양쪽 UNKNOWN = 실패)**:
   - `unsound_witness == 0`
   - `rescue_rate >= S50` (정확 분수 비교; 양쪽 모두 분모 0이면 퇴보 없음, 한쪽만 0이면 비교 불가로 FAIL)
   - `veto_recall >= S50` (동일)
   - `false_veto <= S50`

---

## 6. CPU `fast5` 인증 및 승격 범위

- 이 계약의 `PASS`는 **데스크톱 GPU(`cuda`)에서 `S400`을 `canonical` 후보로 지명**할 뿐이며, 자동으로 `canonical`이나 웹(SER5)을 바꾸지 않는다.
- `CLAUDE.md` 규칙에 따라 **CPU에서 `fast5` + `S400`을 사용하려면 별도의 CPU 인증(seeds `8451` / `8452`)**과 대상 CPU(SER5) 수당 시간 실측·승격 계약이 반드시 뒤따라야 한다. `fast4` CPU 인증이나 GPU `PASS`는 CPU 인증을 대체하지 않는다.

---

## 7. 단계 및 비용 산출 (실측 근거)

| 단계 | 내용 | 예상 시간 및 산출 근거 |
|---|---|---|
| `prepare` | 모델·동결 파일·seed 충돌·이전 기록 무결성 검사 | 수 분 |
| `suites` | `O1-confirm-b2.json` 300개 생성 및 overlap 0 검증 | 수 분 |
| `e1-build` | 새 E1-B 전술 표본 구축 (S50 `root_vct2_check=False`, 최대 10묶음 1,000판 + `fast5` B2 병렬 pool) | **약 1–2시간** (최대 1,000판 기준; `E1-P >= 5` 도달 묶음에서 조기 중단, `confirm` 전 동결) |
| `confirm` | `O1-confirm-b2` 300쌍(600판, S400 vs S50, 6 worker) + 새 E1 평가(`fast5` B2) + judge | **약 1.5–1.8시간** |

- **확인 300쌍 산출 근거**: `TB-V3-BUDGET-1` `confirm-0qDkyexk.log` 실측에서 동일 모델·동일 조건(S400 vs S50, 300쌍 = 600판, 6 worker, RTX 5070)이 정확히 **`83.1분` (1.385시간)** 소요됐다(총 21,071수, 평균 35.1수/판; S400 `2.3083초/수`, S50 `0.5190초/수`).
- **E1 전술 평가 산출 근거**: `TB-V3-BUDGET-1` `confirm-0qDkyexk.log` B0 실측 `3.8분`(S400 2.5분 + S50 1.3분). `fast5` B2에서는 B0 한도를 넘는 국면에만 추가 탐색이 돌며, `DIAG-FAST5-1` B2 단건 실측이 `54.23초`였으므로 5–20분 수준으로 추정한다.

---

## 8. 데스크톱 실행 블록 (승인 뒤에만 실행)

- 실행 브랜치: `feat/h7-c1` (개발 커밋은 `claude/upbeat-bell-8qncr7`에 올리고, 사용자가 `feat/h7-c1`로 fast-forward한 뒤 데스크톱에서 실행). 각 단계는 계약 JSON(`docs/h7r/budget/TB-V3-BUDGET-2/budget2-contract.json`)에서 해당 `approved.<stage>`가 `true`로 커밋된 뒤에만 실행한다.
- 중단 시 `runs/h7r/TB-V3-BUDGET-2/<stage>.HEAD` 핀을 유지하며 실패 시 아무것도 커밋하지 않는다(`__FAILED__`). 같은 커밋에서 재실행하면 중단 지점부터 이어간다.

### b2-P. prepare (`approved.prepare = true` 뒤)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  N=prepare; D=docs/h7r/budget/TB-V3-BUDGET-2; R=runs/h7r/TB-V3-BUDGET-2; L="$R/logs"; T=scripts/h7r_budget2.py; O="$D/$N.json"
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
  git commit -m "H7-R BUDGET-2: $N exit $rc (records only)"
  git push origin feat/h7-c1
  echo "__RECORDED__ $rc"
)
```

### b2-S. suites (`approved.suites = true` 뒤)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  N=suites; D=docs/h7r/budget/TB-V3-BUDGET-2; R=runs/h7r/TB-V3-BUDGET-2; L="$R/logs"; T=scripts/h7r_budget2.py; O="$D/$N.json"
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
  git commit -m "H7-R BUDGET-2: $N exit $rc (records only)"
  git push origin feat/h7-c1
  echo "__RECORDED__ $rc"
)
```

### b2-E. e1-build (`approved.e1_build = true` 뒤, tmux)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  N=e1_build; D=docs/h7r/budget/TB-V3-BUDGET-2; R=runs/h7r/TB-V3-BUDGET-2; L="$R/logs"; T=scripts/h7r_budget2.py
  O="$D/e1-build.json"; M="$D/e1_budget2_manifest.json"; PIN="$R/$N.HEAD"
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
    set +e; python -u "$T" e1-build --device cuda --log-name "$(basename "$log")" 2>&1 | tee "$log"; codes=("${PIPESTATUS[@]}"); set -e
    rc="${codes[0]}"; [ "${codes[1]}" -eq 0 ] || { echo "STOP: tee failed"; exit 1; }
    echo "__EXIT__ $rc" >> "$log"
  fi
  [ -f "$O" ] || { echo "__FAILED__ $rc"; exit 1; }
  python "$T" verify --stage "$N"
  paths=("$O"); [ -f "$M" ] && paths+=("$M")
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
  git commit -m "H7-R BUDGET-2: $N exit $rc (records only)"
  rm -f "$PIN"
  git push origin feat/h7-c1
  echo "__RECORDED__ $rc"
)
```

### b2-C. confirm (`approved.confirm = true` 뒤, tmux)

```bash
(
  set -euo pipefail
  cd ~/renju-h6
  source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = feat/h7-c1 ] || { echo "STOP: wrong branch"; exit 1; }
  git diff --quiet || { echo "STOP: unstaged tracked changes"; exit 1; }
  N=confirm; D=docs/h7r/budget/TB-V3-BUDGET-2; R=runs/h7r/TB-V3-BUDGET-2; L="$R/logs"; T=scripts/h7r_budget2.py
  O="$D/$N.json"; PIN="$R/$N.HEAD"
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
    set +e; python -u "$T" confirm --device cuda --log-name "$(basename "$log")" 2>&1 | tee "$log"; codes=("${PIPESTATUS[@]}"); set -e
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
  git commit -m "H7-R BUDGET-2: $N exit $rc (records only)"
  rm -f "$PIN"
  git push origin feat/h7-c1
  echo "__RECORDED__ $rc"
)
```

---

## 9. 결과 (2026-12-04)

### 9.1 단계 기록

| 단계 | 승인 | 기록 | 실행 HEAD | 결과 |
|---|---|---|---|---|
| prepare | `36aa26a` | `2131ca1` | `36aa26a` | PASS |
| suites | `36aa26a` | `e96a7eb` | `2131ca1` | `O1-confirm-b2`, `O1-dev-e`, `O1-dev-f` 생성(seed 202612011–202612013, 각 300개, class 겹침 0) |
| e1_build | `36aa26a` | `05a3f40` | `e96a7eb` | **`READY`**. 2묶음(200판, seed 202612021–202612022, 트리 착수 1,867 + 1,503)에서 `E1-P = 5`, `E1-C = 40`, 그 밖의 손실 국면 1, 제외 0 |
| confirm | `d46ec57` | `c95e9ed` | `d46ec57` | **`PASS`** |

- 모든 기록은 experiment `b25748c0bed4`로 stamp되어 있고 `dirty: false`다. 계약 파일 SHA는 실행 시점의 승인 상태를 따른다: prepare·suites·e1_build는 `d43b0991ede1`(`36aa26a`, `confirm: false`), confirm은 `b4ef35081bdd`(`d46ec57`, `confirm: true`). confirm 로그 `confirm-562WKYhr.log`는 `__EXIT__ 0`이고 SHA가 manifest와 같다. (정정 2026-12-05: 처음 기록에는 네 단계 모두 `b4ef35081bdd`로 잘못 적었다.)
- `fast5` 바인딩: `rt30.fast5.find_vcf_with_stats`(native VCF core `ace8e26e1bdd`).
- 대국 원본(`runs/`)은 커밋되지 않으므로 bootstrap은 클라우드에서 다시 계산하지 않았다(데스크톱 `verify`가 원본으로 다시 계산해 통과).

### 9.2 확인 대국 (`O1-confirm-b2` 300쌍, seed 9115)

| 지표 | 값 |
|---|---|
| 점수 (S400 쪽) | **0.580** |
| P = 점수 − 0.5 | **+8.00%p**, 단측 하한 **+4.92%p**, 단측 상한 +11.08%p → `STRONGER` |
| class 단위 민감도 | 같은 구간, `STRONGER` (300쌍 모두 서로 다른 class) |
| score_split (+ / −) / move_split | 115 (82 / 33) / 259 |
| 흑 / 백 점수 | 0.607 / 0.553 |
| pair SD | 0.275 |
| 반칙 | 시험 측 0, 상대 반칙 쌍 0 |
| 수당 시간 | S400 평균 2.209초 (p95 7.22초, 10,974수), S50 평균 0.495초 (p95 1.71초, 10,926수) |
| 시간 비 (`ratio_exact`) | 평균 4.463, p95 4.232 (상한 5.5) |
| 대국 시간 | 600판 85.2분 + E1 평가 2.8분 |

### 9.3 E1 전술 gate (새 표본 45국면 × 3 seed = 135 run, `fast5` B2 truth)

| 지표 | S400 | S50 | gate |
|---|---|---|---|
| `rescue_rate` | **15/15 (100%)** | 9/15 (60%) | ≥ S50 ✓ |
| `veto_recall` | 12/12 (100%) | 15/15 (100%) | ≥ S50 ✓ |
| `false_veto` | 0 | 0 | ≤ S50 ✓ |
| `unsound_witness` | 0 | 0 | = 0 ✓ |
| `rescue_pool_coverage` (보고) | 15/15 | 15/15 | — |
| `rescue_k4_coverage` (보고) | 15/15 | 12/15 | — |
| `conditional_escape_rate` (보고) | 12/12 | 9/15 | — |
| `unknown_replacement_rate` (보고) | 3/12 | 6/15 | — |
| `inconsistent_runs` (보고) | 42 | 0 | — |

- `veto_recall`의 분모는 트리가 처음 고른 수가 실제로 지는 수였던 run 수다. S400은 12번, S50은 15번이었다.
- `inconsistent_runs`는 표본을 만든 S50(VCT2 off) 대국과 다른 첫 수를 고른 run 수다. 표본은 S50으로 만들었으므로 S400 쪽에서는 구조상 생기는 값이며, gate 항목이 아니다.

### 9.4 판정

| gate (§5) | 결과 |
|---|---|
| P STRONGER (단측 하한 > 0) | +4.92%p ✓ |
| 반칙 없음 | 시험 측 0, 상대 반칙 쌍 0 ✓ |
| 시간 비 ≤ 5.5 (평균·p95) | 4.463 / 4.232 ✓ |
| E1 전술 gate | PASS ✓ |

- **판정: `PASS`.** `TB-V3-BUDGET-1`의 `END`(`rescue_rate` 12/15 대 15/15)는 그대로 보존하며, 이번 판정은 새 확인 표본·새 E1 표본·사전 고정 UNKNOWN 규칙으로 처음부터 내린 것이다.
- 범위(§6): **데스크톱 GPU(`cuda`)에서 S400을 canonical 후보로 지명할 뿐이다.** `canonical`, `LATEST_CERTIFIED`, 웹(SER5)은 바뀌지 않는다. CPU에서 `fast5` + S400을 쓰려면 별도 CPU 인증과 대상 CPU의 수당 시간 실측·승격 계약이 필요하다. S400은 `h7c_budget.make_budget_agent`의 측정 구성(engine of record가 아님)이므로, 승격하려면 먼저 새 엔진 버전 단계(새 versioned factory와 엔진 해시)가 있어야 한다.
- 정정(2026-12-05): §6과 처음 기록은 CPU 인증 seed를 `8451` / `8452`로 적었으나, 이 두 seed는 이미 S50 `fast5` CPU 인증(`docs/h7/tb_v3_fast5_cpu_cert.json`, PASS)에 사용됐다. S400 CPU 인증은 새 seed를 registry 충돌 검사로 배정해야 한다. §6은 승인된 계약 원문이므로 고치지 않는다.
