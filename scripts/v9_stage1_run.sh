#!/usr/bin/env bash
# v9 stage 1 runner for the desktop (feat/v9): R3-S400-POLICY-GATE-1 (P2a) and V9-OBSERVE-1, stage by stage.
#
#   bash scripts/v9_stage1_run.sh all        # P2a (prepare, train, eval, gate), then V9-OBSERVE-1 (5 stages)
#   bash scripts/v9_stage1_run.sh p2a        # P2a only
#   bash scripts/v9_stage1_run.sh observe    # V9-OBSERVE-1 only
#
# Every stage: run the contract tool with a log under runs/, verify the published record, copy the log into the
# contract's stage-logs/ folder, commit the records only and push. A stage whose record is already committed is
# skipped, so rerunning the same command resumes (replay / observe also resume their own JSONL under runs/).
# Stages run one at a time in one checkout: the tools refuse to publish if HEAD changes during a run.
# Optional: V9_OBSERVE_WORKERS (CPU processes for observe-S400 / observe-S50, default 8),
#           V9_E1_WORKERS (P2a eval E1 processes, default 6).
set -euo pipefail

BRANCH=feat/v9
P2A_TOOL=scripts/h7r_s400_policy_gate.py
P2A_DOCS=docs/h7r/r3/R3-S400-POLICY-GATE-1
P2A_RUNS=runs/h7r/R3-S400-POLICY-GATE-1
OBS_TOOL=scripts/v9_observe.py
OBS_DOCS=docs/h7r/v9/V9-OBSERVE-1
OBS_RUNS=runs/h7r/V9-OBSERVE-1

say() { echo "[v9-stage1] $*"; }
stop() { echo "[v9-stage1] STOP: $*"; exit 1; }
tracked() { git cat-file -e "HEAD:$1" 2>/dev/null; }
field() { python -c "import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'r': r}))" "$@"; }

# run_stage TOOL DOCS RUNS STAGE LABEL [VAR=value ...] [-- extra tool args]
run_stage() {
  local tool=$1 docs=$2 runs=$3 stage=$4 label=$5
  shift 5
  local envs=() extra=()
  while [ $# -gt 0 ]; do
    if [ "$1" = -- ]; then shift; extra=("$@"); break; fi
    envs+=("$1"); shift
  done
  local out="$docs/$stage.json" logs="$runs/logs" rc=0 log codes
  if tracked "$out"; then say "$label $stage: already recorded, skipped"; return 0; fi
  git diff --quiet && git diff --cached --quiet || stop "tracked changes in the checkout (commit or restore them first)"
  mkdir -p "$logs"
  if [ ! -e "$out" ]; then
    log="$(mktemp "$logs/$stage-XXXXXXXX.log")"
    say "$label $stage: start ($(date '+%F %T')), log $log"
    set +e
    env ${envs[@]+"${envs[@]}"} python -u "$tool" "$stage" --log-name "$(basename "$log")" ${extra[@]+"${extra[@]}"} 2>&1 \
      | tee "$log"
    codes=("${PIPESTATUS[@]}")
    set -e
    rc="${codes[0]}"
    [ "${codes[1]}" -eq 0 ] || stop "tee failed"
    echo "__EXIT__ $rc" >> "$log"
  fi
  [ -f "$out" ] || stop "$label $stage exited $rc without a record (see the log; rerun resumes from this stage)"
  python "$tool" verify --stage "$stage"
  local paths=("$out") f n
  shopt -s nullglob
  for f in "$logs/$stage"-*.log; do
    [[ "$(tail -n 1 "$f")" =~ ^__EXIT__\ [0-9]+$ ]] || continue
    n="$(basename "$f" .log)"
    tracked "$docs/stage-logs/$n.log" && continue
    python scripts/h7r_d4_records.py copy-logs --resume --src-dir "$logs" --pattern "$n.log" \
      --dest-dir "$docs/stage-logs" --manifest "$docs/stage-logs/$n.manifest.json"
    paths+=("$docs/stage-logs/$n.log" "$docs/stage-logs/$n.manifest.json")
  done
  shopt -u nullglob
  local expect=()
  for f in "${paths[@]}"; do expect+=(--expect "$f"); done
  git add -- "${paths[@]}"
  python scripts/h7r_d4_records.py verify-staged "${expect[@]}"
  git commit -q -m "v9 stage 1: $label $stage exit $rc (records only)"
  git push -q origin "$BRANCH"
  say "$label $stage: recorded and pushed (exit $rc)"
}

run_p2a() {
  local workers=(-- --workers "${V9_E1_WORKERS:-6}")
  run_stage "$P2A_TOOL" "$P2A_DOCS" "$P2A_RUNS" prepare P2A
  # Only train needs the cuBLAS setting of the R2-S400-TRAIN gate (the tool checks it before starting).
  run_stage "$P2A_TOOL" "$P2A_DOCS" "$P2A_RUNS" train P2A CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_stage "$P2A_TOOL" "$P2A_DOCS" "$P2A_RUNS" eval P2A "${workers[@]}"
  run_stage "$P2A_TOOL" "$P2A_DOCS" "$P2A_RUNS" gate P2A
  say "P2A gate: $(field "$P2A_DOCS/gate.json" "r['verdict'], r.get('failed'), r.get('next_step')")"
}

run_observe() {
  local workers=(-- --workers "${V9_OBSERVE_WORKERS:-8}")
  run_stage "$OBS_TOOL" "$OBS_DOCS" "$OBS_RUNS" prepare OBSERVE
  say "OBSERVE samples: $(field "$OBS_DOCS/prepare.json" "r['sample_counts'], {b: p.get('selected_count') for b, p in r['pilot'].items()}")"
  run_stage "$OBS_TOOL" "$OBS_DOCS" "$OBS_RUNS" replay OBSERVE
  local status
  status="$(field "$OBS_DOCS/replay.json" "r['status']")"
  say "OBSERVE replay: $status $(field "$OBS_DOCS/replay.json" "r['primary_bounds']")"
  if [ "$status" = STOP_NOT_REPRODUCED ]; then
    say "replay could not reproduce the games (V9-OBSERVE-1 §2): observation stops here"
    return 0
  fi
  run_stage "$OBS_TOOL" "$OBS_DOCS" "$OBS_RUNS" observe-S400 OBSERVE "${workers[@]}"
  run_stage "$OBS_TOOL" "$OBS_DOCS" "$OBS_RUNS" observe-S50 OBSERVE "${workers[@]}"
  run_stage "$OBS_TOOL" "$OBS_DOCS" "$OBS_RUNS" report OBSERVE
  say "OBSERVE reproduction: $(field "$OBS_DOCS/report.json" "r['reproduction']['status'], r['reproduction']['rate']")"
  say "OBSERVE stage-2 gate: $(field "$OBS_DOCS/report.json" "r['stage2_gate']['verdict'], r['stage2_gate'].get('selected')")"
}

main() {
  local what=${1:-}
  case "$what" in p2a|observe|all) ;; *) stop "usage: bash scripts/v9_stage1_run.sh all|p2a|observe" ;; esac
  cd "$(git rev-parse --show-toplevel)"
  [ -f .venv/bin/activate ] && source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = "$BRANCH" ] || stop "not on $BRANCH (git checkout $BRANCH)"
  git diff --quiet && git diff --cached --quiet || stop "tracked changes in the checkout (commit or restore them first)"
  git pull -q --ff-only origin "$BRANCH"
  (cd src && python -m rt30.vcfcore.build --if-stale)
  python scripts/check_track_b_frozen.py
  case "$what" in
    p2a) run_p2a ;;
    observe) run_observe ;;
    all) run_p2a; run_observe ;;
  esac
  say "done ($what)"
}

main "$@"
