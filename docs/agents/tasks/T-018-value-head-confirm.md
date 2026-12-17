# T-018: VALUE-HEAD-CONFIRM-1 tools (h8x128 vs H3 + C5 on new suites, aux vs LS10000)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` |
| Status | done |
| Created | 2026-12-17 by claude (the user approved all seven draft section 9 decisions and the implementation) |

## Goal

The stage tool, seed registry and runner that implement `docs/h7r/v9/VALUE-HEAD-CONFIRM-1-draft.md` (v2, Codex design
re-review PASS, every section 9 decision approved 2026-12-17, section 9.1). After the Codex code review:
`write-contract` (approvals all false); each stage approval is the user's separate decision.

## Write scope

- `src/hybrid/value_head_confirm_seeds.py` (new)
- `scripts/value_head_confirm.py`, `scripts/value_head_confirm_run.sh` (new)
- `tests/test_value_head_confirm.py` (new)
- `AGENTS.md` section 1: the `tb_v3_head_net` line names `scripts/value_head_confirm.py` too (draft section 9 item 7,
  approved)
- later, by `write-contract` only: `docs/h7r/v9/VALUE-HEAD-CONFIRM-1/value-head-confirm-contract.json`
- this task file

## Forbidden

- Everything PINNED: `tb_v3_net.py`, `tb_v3_head_net.py`, `tb_v3_fast6*.py`, `canonical.py`, `h6_value_leaf.py`,
  frozen engines.
- Every VALUE-HEAD-1 and LEARN-SCALE-1 source and record (`value_head.py`, `learn_scale.py`, their seeds, contracts,
  records, suites and the trained checkpoints): imported and read, never edited.
- Stage records, `stage-logs/`, models, caches and rows (runs stay under `runs/h7r/VALUE-HEAD-CONFIRM-1/`).

## What the tools do

- `value_head_confirm_seeds`: suites 202612161 / 202612162 (`O1-vhc-a` / `O1-vhc-b`), arena seeds main 9145 / 9146 and
  aux 9147 / 9148, bootstrap 20261611, R1 game set 8800 / 10-69; `conflicts()` over every registry (the VALUE-HEAD-1
  one included) and committed JSON.
- `value_head_confirm.py` stages:
  - prepare: contract checked in full (every field rebuilt from the checkout except the approval flags; the exclusion
    list by `check_exclusions`), the three models by SHA-256 against the VALUE-HEAD-1 / LEARN-SCALE-1 records, fast6
    evidence, the VALUE-HEAD-1 judge reference.
  - suites: two new suites; no history, position or symmetry class shared with any earlier suite or contract sample,
    nor between the two. The exclusion list is pinned with the commit it was built at (`suites.exclude.commit`) and
    must equal the list rebuilt from git at that commit; it never names `O1-vhc-a/b`.
  - recert: R1 for C5, h8x128 and LS10000 (fast5 vs fast6, 8 workers; C5 also 6 workers). C5 or h8x128 failing:
    STOP_RUNTIME; LS10000 alone failing: `aux_available` false.
  - arena-main (h8x128 vs C5) and arena-aux (h8x128 vs LS10000): 600 pairs per suite, fast6 both sides, R3 on the first
    10 pairs per suite, loaded models recorded per game (reusing `value_head`'s chunk functions). arena-aux records
    NOT_AVAILABLE after a main STOP or an LS10000 R1 failure.
  - judge: own stratified bootstrap (labels `vhc-a` / `vhc-b`, same draws as `h7r_p1.stratified_bounds`); main
    CONFIRMED if the 2.5th percentile > 0, aux tested only after CONFIRMED; WEAKER / HEAD_WEAKER marks descriptive; a
    valid main verdict stands when the aux arena is not available.
  - verify, write-contract.
- `value_head_confirm_run.sh`: the VALUE-HEAD-1 runner with these stages; stops on a STOP_* of prepare / suites /
  recert and a non-PASS prepare / recert; an arena STOP_* or NOT_AVAILABLE goes on to the judge.

## Done criteria

- [x] Seeds, stage tool, runner, tests.
- [x] `ruff check --select E,F --line-length 120` and the tests below pass.
- [x] Codex code review PASS (8fb067e; minor estimates check fixed after).
- [x] `write-contract` (approvals all false; experiment SHA 156ddd30…, exclusions pinned at 0312fa8).
- [x] Merge with the user's OK (PR 35, feat/v9 0b9acf4).

## Context

- `docs/h7r/v9/VALUE-HEAD-CONFIRM-1-draft.md` (sections 3-9, 11), `docs/h7r/v9/VALUE-HEAD-1-result.md`
- `scripts/value_head.py`, `scripts/value_head_run.sh` (the patterns reused)

## Log

- 2026-12-17 claude: implemented. `python -m pytest -q tests/test_value_head_confirm.py`: 31 passed (about 3 min: the
  contract tests re-read every committed suite to tell suites from suite-stage records);
  `tests/test_value_head.py tests/test_learn_scale.py` unchanged and passing (89). ruff E,F clean, `bash -n` and
  `git diff --check` clean. `value_head_confirm_seeds.conflicts('.')`: no conflict. Real-data check in the cloud:
  `build_suites` over this checkout's 23 exclusion sources gives O1-vhc-a / O1-vhc-b with 600 classes each and no
  problem. Found and fixed while doing it: the first exclusion list globbed `O1-*.json`, which took three suite-stage
  records (`O1-dev-record.json`, ...) and missed O0 / O2; now every committed file of the suite folder that passes
  `check_suite`, and VALUE-HEAD-1's suites plus O1-vh-a/b must be among them.
  Least sure, for the review: the git-ancestry rule for a file missing from the exclusion list; reusing
  `value_head._arena_chunk` / `_selfplay_chunk` from a new module (spawn workers import `value_head`); the aux
  NOT_AVAILABLE flow and an arena STOP not blocking the judge; model entries built from records only.

- 2026-12-17 claude: Codex code review of fed257e (BLOCK, Major 3), all addressed:
  M1 `verify_prior` re-checks every earlier stage with `verify_stage` (stamp + full recomputation) before any stage
  starts (`_begin`, so also on resume) and in `verify`; the judge never reads an arena record that does not recompute.
  M2 the exclusion list is pinned with its commit and rebuilt from git there (`exclusion_sources_at`): a file dropped
  from the list is refused even after it is deleted; every listed file must still have its pinned bytes.
  M3 the judge reads aux NOT_AVAILABLE first (main NOT_CONFIRMED + aux STOP or LS10000 failure gives NOT_AVAILABLE);
  `arena_block` returns no statistics when a suite has an illegal move or no scored pair, so the STOP record is
  written and re-checked. `python -m pytest -q tests/test_value_head_confirm.py`: 35 passed; ruff E,F clean.

- 2026-12-17 claude: Codex re-review of 8fb067e PASS with one minor: `verify --stage judge` did not compare the
  `estimates` field. Now recomputed from the arena records with the verdict (`judge_estimates`), tested.

- 2026-12-17 claude: the user approved the merge of PR 35 and all four stages (prepare, suites, recert, arena;
  decision card, 2026-12-17 03:21 KST). All four `approved` flags true; experiment SHA unchanged.

- 2026-12-17 claude: run finished (judge 5f79af0): main h8x128 vs C5 +0.77%p [-0.73, +2.25], p 0.160, NOT_CONFIRMED;
  aux NOT_TESTED (descriptive +0.69%p). R1 / R3 PASS, no illegal move. `check_stamp` for all six records and
  `verify_stage` suites / judge re-run in the cloud: pass. Result: `docs/h7r/v9/VALUE-HEAD-CONFIRM-1-result.md`.

## Review
