#!/usr/bin/env bash
# V9-D-CONFIRM-1 runner for the desktop (feat/v9): independent confirmation of V9-D1, stage by stage.
#
#   bash scripts/v9_d_confirm_run.sh              # every stage: prepare ... judge
#   bash scripts/v9_d_confirm_run.sh arena-a      # stop after the named stage (rerun later to continue)
#
# Every stage: run scripts/v9_d_confirm.py with a log under runs/, verify the published record, copy the log into
# docs/h7r/v9/V9-D-CONFIRM-1/stage-logs/, commit the records only (plus the suites / the E1 manifest of their stage)
# and push. A stage whose record is already committed is skipped, so rerunning the same command resumes; equiv,
# e1-build, arena-a / arena-b and e1-eval also resume their own JSONL under runs/.
# Stages run one at a time in one checkout: the tool refuses to publish if HEAD changes during a run.
# Stops (V9-D-CONFIRM-1 §7): IDENTITY_FAIL after prepare, G0_FAIL after equiv, INVALID_INSUFFICIENT_E1P after
# e1-build (INVALID_NO_PAIRS is a judge verdict).
# Optional: V9_D_CONFIRM_WORKERS (GPU processes, default 6). prepare records it and every later pool stage (and
# every resume) refuses another value, so keep the same value for the whole run.
set -euo pipefail

BRANCH=feat/v9
TOOL=scripts/v9_d_confirm.py
DOCS=docs/h7r/v9/V9-D-CONFIRM-1
RUNS=runs/h7r/V9-D-CONFIRM-1
STAGES=(prepare unit equiv suites e1-build arena-a arena-b e1-eval judge)

say() { echo "[v9-d-confirm] $*"; }
stop() { echo "[v9-d-confirm] STOP: $*"; exit 1; }
tracked() { git cat-file -e "HEAD:$1" 2>/dev/null; }
field() { python -c "import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'r': r}))" "$@"; }

# extra_paths STAGE: files a stage publishes besides its record
extra_paths() {
  case "$1" in
    suites) echo "docs/h7r/suites/O1-v9c-a.json docs/h7r/suites/O1-v9c-b.json" ;;
    e1-build) [ -f "$DOCS/e1_v9d1c_manifest.json" ] && echo "$DOCS/e1_v9d1c_manifest.json" || true ;;
    *) true ;;
  esac
}

# record_path PATH: true when PATH is one of the files a stage of this runner publishes
record_path() {
  local s
  for s in "${STAGES[@]}"; do [ "$1" = "$DOCS/$s.json" ] && return 0; done
  case "$1" in
    "$DOCS"/stage-logs/*.log|"$DOCS"/stage-logs/*.manifest.json) return 0 ;;
    docs/h7r/suites/O1-v9c-a.json|docs/h7r/suites/O1-v9c-b.json|"$DOCS/e1_v9d1c_manifest.json") return 0 ;;
  esac
  return 1
}

# check_local_records: every commit between origin/$BRANCH and HEAD is a plain (non-merge) commit that only adds
# stage record files (the runner verified each record before committing it); anything else is someone's unpublished
# work, so the runner stops instead of pushing it (implementation re-review 93343f1, major 3).
check_local_records() {
  local c st f
  for c in $(git rev-list --reverse "origin/$BRANCH..HEAD"); do
    [ "$(git rev-list --parents -n 1 "$c" | wc -w)" -eq 2 ] \
      || stop "local commit ${c:0:12} is a merge, not a stage record commit (publish or drop it by hand, then rerun)"
    while IFS=$'\t' read -r st f; do
      [ "$st" = A ] && record_path "$f" \
        || stop "local commit ${c:0:12} ($(git log -1 --format=%s "$c")) touches $f ($st), not only new stage records: publish or drop it by hand, then rerun"
    done < <(git diff-tree --no-commit-id --no-renames --name-status -r "$c")
  done
}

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
  for f in $(extra_paths "$stage"); do paths+=("$f"); done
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
  git commit -q -m "v9 D confirm: V9-D-CONFIRM-1 $stage exit $rc (records only)"
  git push -q origin "$BRANCH"
  say "$stage: recorded and pushed (exit $rc)"
}

report() {
  local stage=$1 out="$DOCS/$1.json"
  case "$stage" in
    prepare) say "prepare: $(field "$out" "r['verdict'], r['workers'], r['environment']['digest'][:12], r['g0_manifest'] and (r['g0_manifest']['games'], r['g0_manifest']['loser_plies'])")" ;;
    unit) say "unit: $(field "$out" "r['tests_run'], r['passed']")" ;;
    equiv) say "equiv: $(field "$out" "r['verdict'], r['mismatches'], r['times_descriptive'].get('all')")" ;;
    suites) say "suites: $(field "$out" "{k: v['sha256'][:12] for k, v in r['suites'].items()}")" ;;
    e1-build) say "e1-build: $(field "$out" "r['status'], r['batches_used'], r['e1_p_found'], r['e1_c_count']")" ;;
    arena-a|arena-b) say "$stage: $(field "$out" "r['summary']['score'], r['results'], r['times']['ratio']")" ;;
    e1-eval) say "e1-eval: $(field "$out" "r['gate']['verdict'], r['gate']['compare']")" ;;
    judge) say "judge: $(field "$out" "r['verdict'], r['P'], r['times']['ratio'], r['next_step']")" ;;
  esac
}

main() {
  local last="${1:-judge}"
  [ $# -le 1 ] || stop "usage: bash scripts/v9_d_confirm_run.sh [LAST_STAGE]"
  printf '%s\n' "${STAGES[@]}" | grep -qx -- "$last" || stop "unknown stage $last (one of: ${STAGES[*]})"
  cd "$(git rev-parse --show-toplevel)"
  [ -f .venv/bin/activate ] && source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  [ "$(git branch --show-current)" = "$BRANCH" ] || stop "not on $BRANCH (git checkout $BRANCH)"
  git diff --quiet && git diff --cached --quiet || stop "tracked changes in the checkout (commit or restore them first)"
  git pull -q --ff-only origin "$BRANCH"
  # A record committed here whose push failed (the run stopped after the commit): publish it before going on, so a
  # rerun never skips a stage whose record is only local (implementation review M7).
  if [ -n "$(git rev-list "origin/$BRANCH..HEAD")" ]; then
    check_local_records
    say "local stage record commits not on origin/$BRANCH: pushing them first"
    git push -q origin "$BRANCH" || stop "push of the local records failed (fix the remote, then rerun)"
  fi
  (cd src && python -m rt30.vcfcore.build --if-stale)
  python scripts/check_track_b_frozen.py
  local workers=(-- --workers "${V9_D_CONFIRM_WORKERS:-6}") stage
  for stage in "${STAGES[@]}"; do
    case "$stage" in
      unit|suites|judge) run_stage "$stage" ;;
      *) run_stage "$stage" "${workers[@]}" ;;
    esac
    report "$stage"
    if [ "$stage" = prepare ] && [ "$(field "$DOCS/prepare.json" "r['verdict']")" != None ]; then
      say "identity check failed: verdict IDENTITY_FAIL (§1, §7), G0 and the arena are not opened"
      return 0
    fi
    if [ "$stage" = equiv ] && [ "$(field "$DOCS/equiv.json" "r['verdict']")" != G0_PASS ]; then
      say "G0 failed: verdict G0_FAIL (§3, §7), the arena is not opened"
      return 0
    fi
    if [ "$stage" = e1-build ] && [ "$(field "$DOCS/e1-build.json" "r['status']")" != READY ]; then
      say "E1-P < 5 after every batch: verdict INVALID_INSUFFICIENT_E1P (§5, §7), END without judgement"
      return 0
    fi
    if [ "$stage" = "$last" ] && [ "$stage" != judge ]; then
      say "stopped after $stage as asked (rerun to continue)"
      return 0
    fi
  done
  say "done"
}

main "$@"
