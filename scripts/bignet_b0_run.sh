#!/usr/bin/env bash
# BIGNET-B0-1 runner for the desktop (feat/v9): bigger-trunk RenjuNet policy training and its offline verdict, stage by
# stage (docs/h7r/v9/BIGNET-B0-1-draft.md; the VALUE-HEAD-CONFIRM-1 runner with this contract's stages).
#
#   bash scripts/bignet_b0_run.sh                         # every stage: prepare ... judge
#   bash scripts/bignet_b0_run.sh train-n2                # stop after the named stage (rerun later to continue)
#   bash scripts/bignet_b0_run.sh choose [--exclude C ...] [--extension C ...] [--replace-second]
#                                                         # the user's seat choice (draft section 6.2), then test, judge
#
# Order: prepare, smoke, train-n0b, train-n1, train-n2, train-n3, select, extend-<c> for each candidate the select
# record lists, choose when required, test, judge. Every stage: run scripts/bignet_b0.py with a log under runs/,
# verify the published record, copy the log into docs/h7r/v9/BIGNET-B0-1/stage-logs/, commit the record only and
# push. A stage whose record is already committed is skipped, so rerunning the same command resumes; a train or
# extend stage resumes its run folder only when the smoke resume test passed (otherwise it starts that run again).
# Stops: prepare or smoke other than PASS; choose required but not recorded (the runner prints the command).
set -euo pipefail

BRANCH=feat/v9
TOOL=scripts/bignet_b0.py
DOCS=docs/h7r/v9/BIGNET-B0-1
RUNS=runs/h7r/BIGNET-B0-1
STAGES=(prepare smoke train-n0b train-n1 train-n2 train-n3 select extend-n1 extend-n2 extend-n3 choose test judge)
FIRST=(prepare smoke train-n0b train-n1 train-n2 train-n3 select)

say() { echo "[bignet-b0] $*"; }
stop() { echo "[bignet-b0] STOP: $*"; exit 1; }
tracked() { git cat-file -e "HEAD:$1" 2>/dev/null; }
field() { python -c "import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'r': r}))" "$@"; }
needs() { python "$TOOL" needs | python -c "import json,sys; r=json.load(sys.stdin); print(eval(sys.argv[1], {}, {'r': r}))" "$1"; }

# extra_paths STAGE: files a stage publishes besides its record (none in this contract)
extra_paths() { true; }

# check_record_commit COMMIT: COMMIT must be one stage's record commit as run_stage makes it, read from the commit
# itself (never the working tree): a plain (non-merge) commit that only adds regular files (mode 100644, so no link
# to a local file), exactly one of them a stage record $DOCS/<stage>.json, together with that stage's own outputs
# and its copied logs
# (<stage>-XXXXXXXX.log with its .manifest.json, directly under stage-logs/), nothing else. Sets RECORD_STAGE.
# (Taken from the VALUE-HEAD-CONFIRM-1 runner; no stage here publishes other outputs.)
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
  # The commit to push is the verified index on the verified parent, nothing else: a hook or another process that
  # commits meanwhile stops the run before anything is pushed (implementation review of 33a8f7e).
  local parent=$EXPECTED_HEAD tree head
  [ "$(git rev-parse HEAD)" = "$parent" ] \
    || stop "$BRANCH moved during the $stage stage (not the last checked ${parent:0:12}): nothing pushed (rerun)"
  tree="$(git write-tree)"
  git commit -q -m "BIGNET-B0-1 $stage exit $rc (records only)"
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
    prepare) say "prepare: $(field "$out" "r['verdict'], r.get('reason')")" ;;
    smoke) say "smoke: $(field "$out" "r['verdict'], {k: v['batch'] for k, v in r['candidates'].items()}, 'resume', r['resume_test']['verdict'], {k: round(v, 1) for k, v in r['estimate_hours_total'].items()}")" ;;
    train-*|extend-*) say "$stage: $(field "$out" "r['verdict'], r.get('band') or r.get('ext_band'), r.get('delta_pp'), (r.get('best') or {}).get('top1')")" ;;
    select) say "select: $(field "$out" "{k: v.get('band', v['verdict']) for k, v in r['candidates'].items()}, 'auto', r['auto_finalists'], 'extend', r['extend']")" ;;
    choose) say "choose: $(field "$out" "r['finalists'], r['primary']")" ;;
    test) say "test: $(field "$out" "{k: (v['band_after'], round(v['delta_pp'], 3)) for k, v in r['results'].items()}")" ;;
    judge) say "judge: $(field "$out" "r['verdict'], r['tested'], r['next']")" ;;
    *) true ;;
  esac
}

# run_and_check STAGE [-- args]: run_stage, report, and stop the run on a prepare / smoke verdict other than PASS
run_and_check() {
  local stage=$1 verdict
  run_stage "$@"
  report "$stage"
  verdict="$(field "$DOCS/$stage.json" "r.get('verdict') or ''")"
  if { [ "$stage" = prepare ] || [ "$stage" = smoke ]; } && [ "$verdict" != PASS ]; then
    say "$stage recorded '$verdict', not PASS: later stages not run"
    exit 0
  fi
}

# run_all LAST [CHOOSE_ARGS...]: stops after LAST; a LAST that the records make unnecessary (an extension the select
# record does not list, choose when none is required) stops the run before any later stage (Codex review of ed2be14)
run_all() {
  local last=$1 stage x ext need_choose
  shift
  for stage in "${FIRST[@]}"; do
    run_and_check "$stage"
    [ "$stage" != "$last" ] || { say "stopped after $stage as asked (rerun to continue)"; return 0; }
  done
  ext="$(needs "' '.join(r['extend'])")" || stop "the needs helper failed"
  if [[ "$last" == extend-* ]] && ! printf '%s\n' $ext | grep -qx -- "${last#extend-}"; then
    stop "$last is not needed: the select record lists extensions [${ext}]; nothing after select was run"
  fi
  for x in $ext; do
    run_and_check "extend-$x"
    [ "extend-$x" != "$last" ] || { say "stopped after extend-$x as asked (rerun to continue)"; return 0; }
  done
  need_choose="$(needs "r['choose']")" || stop "the needs helper failed"
  if tracked "$DOCS/choose.json"; then
    report choose
    [ $# -eq 0 ] || stop "choose is already recorded: its arguments are not used again"
  elif [ "$need_choose" = True ]; then
    [ "$last" = choose ] || stop "choose is required before test (draft section 6.2). Read the select / extend records, then run: bash scripts/bignet_b0_run.sh choose [--exclude C ...] [--extension C ...] [--replace-second]"
    run_and_check choose -- "$@"
  else
    [ "$need_choose" = False ] || stop "the needs helper gave '$need_choose' for choose"
    [ "$last" != choose ] || stop "choose is not required (no extension rose a band, no finalist trained at batch 512)"
  fi
  for stage in test judge; do
    run_and_check "$stage"
    [ "$stage" != "$last" ] || [ "$stage" = judge ] || { say "stopped after $stage as asked (rerun to continue)"; return 0; }
  done
  say "done"
}

main() {
  local last="${1:-judge}"
  [ $# -ge 1 ] && shift
  if [ "$last" != choose ]; then
    [ $# -eq 0 ] || stop "usage: bash scripts/bignet_b0_run.sh [LAST_STAGE] | choose [ARGS]"
  fi
  printf '%s\n' "${STAGES[@]}" | grep -qx -- "$last" || stop "unknown stage $last (one of: ${STAGES[*]})"
  cd "$(git rev-parse --show-toplevel)"
  [ -f .venv/bin/activate ] && source .venv/bin/activate
  export PYTHONPATH="$PWD/src:$PWD/scripts"
  unset CUBLAS_WORKSPACE_CONFIG
  [ "$(git branch --show-current)" = "$BRANCH" ] || stop "not on $BRANCH (git checkout $BRANCH)"
  git diff --quiet && git diff --cached --quiet || stop "tracked changes in the checkout (commit or restore them first)"
  git pull -q --ff-only origin "$BRANCH"
  publish_local_records
  run_all "$last" "$@"
}

# BIGNET_B0_SOURCE_ONLY=1: define the functions only (tests drive run_all with stand-ins for the stages)
[ "${BIGNET_B0_SOURCE_ONLY:-}" = 1 ] || main "$@"
