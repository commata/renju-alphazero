#!/usr/bin/env bash
# V9-D0-1 runner for the desktop (feat/v9): the offline screen of candidate D, stage by stage.
#
#   bash scripts/v9_d0_run.sh            # prepare, unit, mistakes, normal, report
#
# Every stage: run scripts/v9_d0.py with a log under runs/, verify the published record, copy the log into
# docs/h7r/v9/V9-D0-1/stage-logs/, commit the records only and push. A stage whose record is already committed is
# skipped, so rerunning the same command resumes (mistakes / normal also resume their own JSONL under runs/).
# Stages run one at a time in one checkout: the tool refuses to publish if HEAD changes during a run.
# After mistakes, a G-V mismatch (B0 does not reproduce the recorded tree veto) or a G-S violation already fixes the
# verdict (D0_INVALID / D0_UNSOUND, V9-D0-1 §5): the runner stops there and normal is not run.
# Optional: V9_D0_WORKERS (CPU processes for mistakes / normal, default 8; recorded, see §8 on G-C).
set -euo pipefail

BRANCH=feat/v9
TOOL=scripts/v9_d0.py
DOCS=docs/h7r/v9/V9-D0-1
RUNS=runs/h7r/V9-D0-1

say() { echo "[v9-d0] $*"; }
stop() { echo "[v9-d0] STOP: $*"; exit 1; }
tracked() { git cat-file -e "HEAD:$1" 2>/dev/null; }
field() { python -c "import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'r': r}))" "$@"; }

# run_stage STAGE [-- extra tool args]
run_stage() {
  local stage=$1
  shift
  local extra=()
  if [ "${1:-}" = -- ]; then shift; extra=("$@"); fi
  local out="$DOCS/$stage.json" logs="$RUNS/logs" rc=0 log codes
  if tracked "$out"; then say "$stage: already recorded, skipped"; return 0; fi
  git diff --quiet && git diff --cached --quiet || stop "tracked changes in the checkout (commit or restore them first)"
  mkdir -p "$logs"
  if [ ! -e "$out" ]; then
    log="$(mktemp "$logs/$stage-XXXXXXXX.log")"
    say "$stage: start ($(date '+%F %T')), log $log"
    set +e
    python -u "$TOOL" "$stage" --log-name "$(basename "$log")" ${extra[@]+"${extra[@]}"} 2>&1 | tee "$log"
    codes=("${PIPESTATUS[@]}")
    set -e
    rc="${codes[0]}"
    [ "${codes[1]}" -eq 0 ] || stop "tee failed"
    echo "__EXIT__ $rc" >> "$log"
  fi
  [ -f "$out" ] || stop "$stage exited $rc without a record (see the log; rerun resumes from this stage)"
  python "$TOOL" verify --stage "$stage"
  local paths=("$out") f n
  shopt -s nullglob
  for f in "$logs/$stage"-*.log; do
    [[ "$(tail -n 1 "$f")" =~ ^__EXIT__\ [0-9]+$ ]] || continue
    n="$(basename "$f" .log)"
    tracked "$DOCS/stage-logs/$n.log" && continue
    python scripts/h7r_d4_records.py copy-logs --resume --src-dir "$logs" --pattern "$n.log" \
      --dest-dir "$DOCS/stage-logs" --manifest "$DOCS/stage-logs/$n.manifest.json"
    paths+=("$DOCS/stage-logs/$n.log" "$DOCS/stage-logs/$n.manifest.json")
  done
  shopt -u nullglob
  local expect=()
  for f in "${paths[@]}"; do expect+=(--expect "$f"); done
  git add -- "${paths[@]}"
  python scripts/h7r_d4_records.py verify-staged "${expect[@]}"
  git commit -q -m "v9 D0: V9-D0-1 $stage exit $rc (records only)"
  git push -q origin "$BRANCH"
  say "$stage: recorded and pushed (exit $rc)"
}

main() {
  [ $# -eq 0 ] || stop "usage: bash scripts/v9_d0_run.sh"
  cd "$(git rev-parse --show-toplevel)"
  [ -f .venv/bin/activate ] && source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  [ "$(git branch --show-current)" = "$BRANCH" ] || stop "not on $BRANCH (git checkout $BRANCH)"
  git diff --quiet && git diff --cached --quiet || stop "tracked changes in the checkout (commit or restore them first)"
  git pull -q --ff-only origin "$BRANCH"
  (cd src && python -m rt30.vcfcore.build --if-stale)
  python scripts/check_track_b_frozen.py
  local workers=(-- --workers "${V9_D0_WORKERS:-8}")

  run_stage prepare
  say "prepare: $(field "$DOCS/prepare.json" "{k: r['summary'][k] for k in ('m_total', 'n_checked', 'n_passthrough', 's400_checked')}")"
  run_stage unit
  say "unit: $(field "$DOCS/unit.json" "r['tests_run'], r['passed']")"
  run_stage mistakes "${workers[@]}"
  say "mistakes: $(field "$DOCS/mistakes.json" "{k: r[k] for k in ('b0_outcomes', 'd_outcomes', 'gr_misses', 'gs_unsound', 'b0_tree_mismatch', 'order_errors')}")"
  local mismatch unsound
  mismatch="$(field "$DOCS/mistakes.json" "r['b0_tree_mismatch']")"
  unsound="$(field "$DOCS/mistakes.json" "r['gs_unsound']")"
  if [ "$mismatch" != 0 ]; then
    say "B0 did not reproduce $mismatch recorded tree veto(s): verdict D0_INVALID (§5 G-V), normal not run"
    return 0
  fi
  if [ "$unsound" != 0 ]; then
    say "D proved $unsound move(s) lost that truth / B0-2M refute: verdict D0_UNSOUND (§5 G-S), normal not run"
    return 0
  fi
  run_stage normal "${workers[@]}"
  say "normal: $(field "$DOCS/normal.json" "{k: r[k] for k in ('checked_moves', 'gr_misses', 'gs_unsound', 'gs_truth_runs', 'b0_tree_mismatch', 'order_errors', 'seconds')}")"
  run_stage report
  say "report: $(field "$DOCS/report.json" "r['verdict'], r['next_step']")"
  say "gates: $(field "$DOCS/report.json" "{k: v['passed'] for k, v in r['gates'].items()}")"
  say "G-E: $(field "$DOCS/report.json" "{k: r['gates']['G_E'][k] for k in ('delta_total', 'delta_s400_a', 'b0_rescued_regressions')}")"
  say "G-C: $(field "$DOCS/report.json" "r['gates']['G_C']['s400']['d']['ratio']")"
  say "done"
}

main "$@"
