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

# check_local_records: every commit between origin/$BRANCH and HEAD must be one stage's record commit as run_stage
# makes it: a plain (non-merge) commit that only adds files, exactly one of them a stage record $DOCS/<stage>.json,
# the others only that stage's own outputs (the two suites for suites, the E1 manifest for a READY e1-build) and its
# copied logs (<stage>-XXXXXXXX.log with its .manifest.json, directly under stage-logs/), and the record must pass
# verify (experiment SHA, contract file and approval at its commit). Anything else is someone's unpublished work,
# so the runner stops instead of pushing it (implementation re-reviews of 93343f1 and 9848347).
check_local_records() {
  local tip=$1 c changes st f s stage allowed required n
  for c in $(git rev-list --reverse "origin/$BRANCH..$tip"); do
    [ "$(git rev-list --parents -n 1 "$c" | wc -w)" -eq 2 ] \
      || stop "local commit ${c:0:12} is a merge, not a stage record commit (publish or drop it by hand, then rerun)"
    changes="$(git diff-tree --no-commit-id --no-renames --name-status -r "$c")" \
      || stop "cannot list the files of local commit ${c:0:12}"
    stage=
    for s in "${STAGES[@]}"; do
      if grep -qxF -- "A	$DOCS/$s.json" <<<"$changes"; then
        [ -z "$stage" ] || stop "local commit ${c:0:12} adds two stage records ($stage, $s)"
        stage=$s
      fi
    done
    [ -n "$stage" ] || stop "local commit ${c:0:12} ($(git log -1 --format=%s "$c")) adds no stage record: publish or drop it by hand, then rerun"
    # required: the outputs this stage publishes with its record (they must be added in this same commit)
    required=
    case "$stage" in
      suites) required="docs/h7r/suites/O1-v9c-a.json"$'\n'"docs/h7r/suites/O1-v9c-b.json" ;;
      e1-build)
        if [ "$(git show "$c:$DOCS/e1-build.json" | python -c 'import json, sys; print(json.load(sys.stdin).get("status"))')" = READY ]; then
          required="$DOCS/e1_v9d1c_manifest.json"
        fi ;;
    esac
    while IFS= read -r f; do
      [ -z "$f" ] || grep -qxF -- "A	$f" <<<"$changes" \
        || stop "local commit ${c:0:12}: the $stage record without its output $f in the same commit"
    done <<<"$required"
    allowed="$DOCS/$stage.json"$'\n'"$required"
    while IFS=$'\t' read -r st f; do
      [ "$st" = A ] || stop "local commit ${c:0:12} changes $f ($st): a record commit only adds files"
      grep -qxF -- "$f" <<<"$allowed" && continue
      if [[ "$f" =~ ^"$DOCS/stage-logs/$stage"-[A-Za-z0-9]{8}\.(log|manifest\.json)$ ]]; then
        n="${f%.manifest.json}"
        n="${n%.log}"
        grep -qxF -- "A	$n.log" <<<"$changes" && grep -qxF -- "A	$n.manifest.json" <<<"$changes" \
          || stop "local commit ${c:0:12}: $f without its log / manifest pair"
        continue
      fi
      stop "local commit ${c:0:12} adds $f, which is not an output of the $stage stage"
    done <<<"$changes"
    python "$TOOL" verify --stage "$stage" || stop "the $stage record of local commit ${c:0:12} does not verify"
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
  local head
  head="$(git rev-parse HEAD)"
  git push -q origin "$head:refs/heads/$BRANCH"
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
  # The tip is fixed before the check: exactly the commits checked are pushed, and a commit added meanwhile stops
  # the run instead of being published (implementation review of 64964a9).
  local tip
  tip="$(git rev-parse HEAD)"
  if [ -n "$(git rev-list "origin/$BRANCH..$tip")" ]; then
    check_local_records "$tip"
    say "local stage record commits not on origin/$BRANCH: pushing them first (up to ${tip:0:12})"
    git push -q origin "$tip:refs/heads/$BRANCH" || stop "push of the local records failed (fix the remote, then rerun)"
    [ "$(git rev-parse HEAD)" = "$tip" ] || stop "$BRANCH moved while its local records were checked (rerun)"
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
