#!/usr/bin/env bash
# BIGNET-B4-1 runner for the desktop (feat/v9): champion B (N3 + B1 b, S400) plays 3,000 + 300 self-play games on R
# (fast7g after g7 passes, else fast6); V and PV are trained on them and each meets champion B in a 1,200-pair arena
# (docs/h7r/v9/BIGNET-B4-1-draft.md; the BIGNET-B3-1 runner with this contract's stages, stops and exit codes).
#
#   bash scripts/bignet_b4_run.sh                         # every stage: prepare ... judge
#   bash scripts/bignet_b4_run.sh selfplay                # stop after the named stage (rerun later to continue)
#   bash scripts/bignet_b4_run.sh finish                  # after an arena STOP: record the rest (no games)
#
# Order: prepare, g0, g7, suites, selfplay, labels, split, train-v, train-pv, r1, arena-v, arena-pv, judge. Every
# stage: run scripts/bignet_b4.py with a log under runs/, verify the published record, copy the log into
# docs/h7r/v9/BIGNET-B4-1/stage-logs/, commit the record (suites: with its two suite files) and push. A stage whose
# record is already committed is skipped, so rerunning resumes; selfplay and the arenas keep their finished games.
# Stops (draft 6.2, 7, 8.1): a STOP_* or failed verdict of prepare ... r1 ends the experiment (no judge). An arena
# STOP pauses the run so the cause can be looked at first; `finish` then records the rest (arena-pv SKIPPED after an
# arena-v STOP) and the judge (that STOP).
# Exit 2 (STOP_MEMORY: MemTotal below 18 GiB) and exit 3 (STOP_STALL: 30 minutes without a finished game, or the
# worker pool broke; the workers are killed) leave no record: the run stops; fix the cause and run again to resume.
# No OMP_NUM_THREADS export; the native cores (solvercore included) are built and check_track_b_frozen.py runs before
# the first stage.
set -euo pipefail

BRANCH=feat/v9
TOOL=scripts/bignet_b4.py
DOCS=docs/h7r/v9/BIGNET-B4-1
RUNS=runs/h7r/BIGNET-B4-1
STAGES=(prepare g0 g7 suites selfplay labels split train-v train-pv r1 arena-v arena-pv judge)
SUITES="docs/h7r/suites/O1-b4-a.json docs/h7r/suites/O1-b4-b.json"
FINISH=0

say() { echo "[bignet-b4] $*"; }
stop() { echo "[bignet-b4] STOP: $*"; exit 1; }
tracked() { git cat-file -e "HEAD:$1" 2>/dev/null; }
field() { python -c "import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'r': r}))" "$@"; }

# extra_paths STAGE: files a stage publishes besides its record
extra_paths() {
  case "$1" in
    suites) echo "$SUITES" ;;
    *) true ;;
  esac
}

# check_record_commit COMMIT: COMMIT must be one stage's record commit as run_stage makes it, read from the commit
# itself (never the working tree): a plain (non-merge) commit that only adds regular files (mode 100644, so no link
# to a local file), exactly one of them a stage record $DOCS/<stage>.json, together with that stage's own outputs
# and its copied logs
# (<stage>-XXXXXXXX.log with its .manifest.json, directly under stage-logs/), nothing else. Sets RECORD_STAGE.
# (Taken from the VALUE-HEAD-CONFIRM-1 runner; only suites publishes other outputs.)
RECORD_STAGE=
check_record_commit() {
  local c=$1 raw changes meta parts st f s stage allowed required n
  RECORD_STAGE=
  [ "$(git rev-list --parents -n 1 "$c" | wc -w)" -eq 2 ] \
    || stop "commit ${c:0:12} is a merge, not a stage record commit (publish or drop it by hand, then rerun)"
  raw="$(git diff-tree --raw --no-commit-id --no-renames -r "$c")" || stop "cannot list the files of commit ${c:0:12}"
  [ -n "$raw" ] || stop "commit ${c:0:12} changes no file"
  changes=
  while IFS=$'\t' read -r meta f; do
    read -r -a parts <<<"$meta"
    st="${parts[4]:-}"
    [ "$st" = A ] || stop "commit ${c:0:12} changes $f ($st): a record commit only adds files"
    [ "${parts[1]:-}" = 100644 ] || stop "commit ${c:0:12} adds $f with mode ${parts[1]:-?}, not a regular file"
    changes+="$f"$'\n'
  done <<<"$raw"
  stage=
  for s in "${STAGES[@]}"; do
    if grep -qxF -- "$DOCS/$s.json" <<<"$changes"; then
      [ -z "$stage" ] || stop "commit ${c:0:12} adds two stage records ($stage, $s)"
      stage=$s
    fi
  done
  [ -n "$stage" ] || stop "commit ${c:0:12} ($(git log -1 --format=%s "$c")) adds no stage record: publish or drop it by hand, then rerun"
  required=
  case "$stage" in
    suites) required="$(tr ' ' '\n' <<<"$SUITES")" ;;
  esac
  while IFS= read -r f; do
    [ -z "$f" ] || grep -qxF -- "$f" <<<"$changes" \
      || stop "commit ${c:0:12}: the $stage record without its output $f in the same commit"
  done <<<"$required"
  allowed="$DOCS/$stage.json"$'\n'"$required"
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    grep -qxF -- "$f" <<<"$allowed" && continue
    if [[ "$f" =~ ^"$DOCS/stage-logs/$stage"-[A-Za-z0-9]{8}\.(log|manifest\.json)$ ]]; then
      n="${f%.manifest.json}"
      n="${n%.log}"
      grep -qxF -- "$n.log" <<<"$changes" && grep -qxF -- "$n.manifest.json" <<<"$changes" \
        || stop "commit ${c:0:12}: $f without its log / manifest pair"
      continue
    fi
    stop "commit ${c:0:12} adds $f, which is not an output of the $stage stage"
  done <<<"$changes"
  RECORD_STAGE=$stage
}

# at_commit SHA: HEAD is SHA and the index and the tracked files are exactly its tree
at_commit() {
  [ "$(git rev-parse HEAD)" = "$1" ] && git diff --quiet && git diff --cached --quiet
}

# publish_local_records: commits a run left on $BRANCH that never reached origin (the push after their commit
# failed) are pushed before anything else, so a rerun never skips a stage whose record is only local (M7). The tip
# is fixed first; every commit up to it must pass check_record_commit; the records are verified while HEAD and the
# checkout are exactly that tip (checked before and after, so verify read the tip's files); then exactly that SHA is
# pushed. Anything else stops the run with nothing pushed.
EXPECTED_HEAD=
publish_local_records() {
  local tip c stages=() s
  tip="$(git rev-parse HEAD)"
  EXPECTED_HEAD=$tip
  [ -n "$(git rev-list "origin/$BRANCH..$tip")" ] || return 0
  for c in $(git rev-list --reverse "origin/$BRANCH..$tip"); do
    check_record_commit "$c"
    stages+=("$RECORD_STAGE")
  done
  at_commit "$tip" || stop "$BRANCH or the checkout changed while its local records were checked (rerun)"
  for s in "${stages[@]}"; do
    python "$TOOL" verify --stage "$s" || stop "the local $s record does not verify: nothing pushed"
  done
  at_commit "$tip" || stop "$BRANCH or the checkout changed while its local records were verified: nothing pushed"
  say "local stage record commits not on origin/$BRANCH: pushing them first (up to ${tip:0:12})"
  git push -q origin "$tip:refs/heads/$BRANCH" || stop "push of the local records failed (fix the remote, then rerun)"
  at_commit "$tip" || stop "$BRANCH moved while its local records were pushed: later stages not run (rerun)"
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
  [ "$(git rev-parse HEAD)" = "$EXPECTED_HEAD" ] \
    || stop "$BRANCH moved to $(git rev-parse --short HEAD), not the last checked ${EXPECTED_HEAD:0:12}: nothing pushed (rerun)"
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
  if [ ! -f "$out" ]; then
    case "$rc" in
      2) stop "$stage: STOP_MEMORY, no record (raise the WSL memory limit to 20 GB, wsl --shutdown, then rerun)" ;;
      3) stop "$stage: STOP_STALL, no record; the workers were killed and the finished games are kept (look at the log and memory, then rerun to resume)" ;;
      *) stop "$stage exited $rc without a record (see the log; rerun resumes from this stage)" ;;
    esac
  fi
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
  # The commit to push is the verified index on the verified parent, nothing else: a hook or another process that
  # commits meanwhile stops the run before anything is pushed (implementation review of 33a8f7e).
  local parent=$EXPECTED_HEAD tree head
  [ "$(git rev-parse HEAD)" = "$parent" ] \
    || stop "$BRANCH moved during the $stage stage (not the last checked ${parent:0:12}): nothing pushed (rerun)"
  tree="$(git write-tree)"
  git commit -q -m "BIGNET-B4-1 $stage exit $rc (records only)"
  head="$(git rev-parse HEAD)"
  [ "$(git rev-parse "$head^")" = "$parent" ] && [ "$(git rev-parse "$head^{tree}")" = "$tree" ] \
    || stop "HEAD is not the $stage record commit on ${parent:0:12} (a hook or another process committed): nothing pushed"
  check_record_commit "$head"
  [ "$RECORD_STAGE" = "$stage" ] || stop "the $stage commit records $RECORD_STAGE"
  at_commit "$head" || stop "the checkout changed after the $stage commit: nothing pushed"
  git push -q origin "$head:refs/heads/$BRANCH"
  at_commit "$head" || stop "$BRANCH moved while the $stage record was pushed (rerun)"
  EXPECTED_HEAD=$head
  say "$stage: recorded and pushed (exit $rc)"
}

report() {
  local stage=$1 out="$DOCS/$1.json"
  case "$stage" in
    prepare) say "prepare: $(field "$out" "r['verdict'], r.get('reason'), ((r.get('checked') or {}).get('smoke') or {}).get('seconds_per_move')")" ;;
    g0 | g7) say "$stage: $(field "$out" "r['verdict'], r.get('reason')")" ;;
    suites) say "suites: $(field "$out" "r['verdict'], sorted(r['suites'])")" ;;
    selfplay) say "selfplay: $(field "$out" "r['verdict'], r.get('runtime'), {k: v['wall_seconds'] for k, v in r['runs'].items()}")" ;;
    labels | split) say "$stage: $(field "$out" "r['verdict']")" ;;
    train-v | train-pv) say "$stage: $(field "$out" "r['verdict'], r.get('reason'), (r.get('result') or {}).get('best')")" ;;
    r1) say "r1: $(field "$out" "r['verdict'], r.get('reason'), {k: v['verdict'] for k, v in (r.get('candidates') or {}).items()}")" ;;
    arena-v | arena-pv) say "$stage: $(field "$out" "r['verdict'], r.get('reason'), r.get('runtime'), (r.get('block') or {}).get('P')")" ;;
    judge) say "judge: $(field "$out" "r['verdict'], r.get('reason'), r.get('next_actor'), r.get('marks')")" ;;
    *) true ;;
  esac
}

# go_on STAGE VERDICT: whether the run continues after STAGE recorded VERDICT (bignet_b4.PASSED). A verdict of
# prepare ... r1 outside PASSED ends the experiment; an arena STOP_* only pauses it unless FINISH=1.
go_on() {
  case "$1:$2" in
    prepare:PASS | g0:G0_PASS | g7:G7_PASS | g7:G7_FAIL | suites:PASS | selfplay:PLAYED | labels:PASS | split:PASS) return 0 ;;
    train-v:CANDIDATE | train-v:NO_CANDIDATE | train-pv:CANDIDATE | train-pv:NO_CANDIDATE | r1:DONE | r1:SKIPPED) return 0 ;;
    judge:*) return 0 ;;
    arena-v:STOP_* | arena-pv:STOP_*) [ "$FINISH" = 1 ] ;;
    arena-v:* | arena-pv:*) return 0 ;;
    *) return 1 ;;
  esac
}

# run_and_check STAGE: run_stage, report, and stop the run on a verdict that ends the experiment
run_and_check() {
  local stage=$1 verdict
  run_stage "$@"
  report "$stage"
  verdict="$(field "$DOCS/$stage.json" "r.get('verdict') or ''")"
  if ! go_on "$stage" "$verdict"; then
    case "$stage" in
      arena-v | arena-pv) say "$stage recorded '$verdict': stopped (look at the log; 'bash scripts/bignet_b4_run.sh finish' records the rest)" ;;
      *) say "$stage recorded '$verdict': the experiment stops here, later stages not run" ;;
    esac
    exit 0
  fi
}

# finish_ready: the finish mode needs a committed STOP_* record of arena-v or arena-pv; without one it refuses, so
# `finish` never starts a fresh run. In the finish mode every stage gets --finish: the tool refuses to play, so only
# the SKIPPED record and the judge are written.
LATE_STOPS="arena-v arena-pv"
finish_ready() {
  local s v
  for s in $LATE_STOPS; do
    tracked "$DOCS/$s.json" || continue
    v="$(git show "HEAD:$DOCS/$s.json" | python -c "import json,sys; print(json.load(sys.stdin).get('verdict') or '')")"
    case "$v" in STOP_*) say "finish: $s recorded $v, recording the remaining stages"; return 0 ;; esac
  done
  stop "finish needs a committed STOP record of one of: $LATE_STOPS (none found; run without finish)"
}

# run_all LAST: every stage in order, stopping after LAST
run_all() {
  local last=$1 stage
  if [ "$FINISH" = 1 ]; then finish_ready; fi
  for stage in "${STAGES[@]}"; do
    if [ "$FINISH" = 1 ]; then run_and_check "$stage" -- --finish; else run_and_check "$stage"; fi
    if [ "$stage" = "$last" ]; then
      [ "$stage" = judge ] && say "done" || say "stopped after $stage as asked (rerun to continue)"
      return 0
    fi
  done
}

main() {
  local last="${1:-judge}"
  [ $# -le 1 ] || stop "usage: bash scripts/bignet_b4_run.sh [LAST_STAGE | finish]"
  if [ "$last" = finish ]; then FINISH=1; last=judge; fi
  printf '%s\n' "${STAGES[@]}" | grep -qx -- "$last" || stop "unknown stage $last (one of: ${STAGES[*]})"
  cd "$(git rev-parse --show-toplevel)"
  [ -f .venv/bin/activate ] && source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = "$BRANCH" ] || stop "not on $BRANCH (git checkout $BRANCH)"
  git diff --quiet && git diff --cached --quiet || stop "tracked changes in the checkout (commit or restore them first)"
  git pull -q --ff-only origin "$BRANCH"
  publish_local_records
  (cd src && python -m rt30.vcfcore.build --if-stale && python -m rt30.treecore.build --if-stale \
    && python -m rt30.solvercore.build --if-stale)
  python scripts/check_track_b_frozen.py
  run_all "$last"
}

# BIGNET_B4_SOURCE_ONLY=1: define the functions only (tests drive run_all with stand-ins for the stages)
[ "${BIGNET_B4_SOURCE_ONLY:-}" = 1 ] || main "$@"
