# T-015: VALUE-HEAD-1 tools (wider value heads vs H3 + C5 at S400)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` |
| Status | done |
| Created | 2026-12-15 by claude (the user approved all eight draft section 9 decisions and the implementation) |

## Goal

The stage tools, factory, seed registry and runner that implement `docs/h7r/v9/VALUE-HEAD-1-draft.md` (v2, Codex
design PASS, every section 9 decision approved 2026-12-15). After the Codex code review: `write-contract` (approvals all
false); each stage approval is the user's separate decision.

## Write scope

- `src/analysis/tb_v3_head_net.py` (new; `agents_pinned` reports it PINNED by the `tb_v3*.py` pattern, it is a new file
  of this task, approved with draft section 4 / 8)
- `src/hybrid/value_head_seeds.py` (new)
- `scripts/value_head.py`, `scripts/value_head_run.sh` (new)
- `tests/test_value_head.py` (new)
- `AGENTS.md` section 1: one line for the wide-head factory (draft section 8, approved)
- later, by `write-contract` only: `docs/h7r/v9/VALUE-HEAD-1/value-head-contract.json`
- this task file

## Forbidden

- Everything PINNED except the new factory above: `tb_v3_net.py` (its `ARCHITECTURE` lock stays 1 x 64),
  `tb_v3_fast6_net.py`, `tb_v3_fast6*.py`, `canonical.py`, `h6_value_leaf.py`, frozen engines.
- Every LEARN-SCALE-1 source and record (`learn_scale.py`, its seeds, contract and records) and `value_diag.py`:
  imported and read, never edited.
- Stage records, `stage-logs/`, models, caches and rows (runs stay under `runs/h7r/VALUE-HEAD-1/`).

## What the tools do

- `tb_v3_head_net`: TB-V3 S400 on fast5 or fast6 with the value head one of 1x64 / 8x128 / 16x128; the rest of the
  architecture is `tb_v3_net.ARCHITECTURE`; H6-2a metadata on the H3 trunk; trunk and policy-head tensors bit-equal to
  the H3 checkpoint's; runtime checks in the `tb_v3_fast6_net` order. Entry points: `make_recert_agent` (stage `r1`,
  one value SHA-256) and `make_agent` (the R1-passed set).
- `value_head_seeds`: suites 202612151 / 202612152, arena seeds 9141-9144 (new block right after the v2 arena block,
  whose free seeds 9138-9140 are three, not four), bootstrap 20261511, R1 game set 8800 / 10-69; `conflicts()` over
  every registry and committed JSON.
- `value_head.py` stages: prepare (contract, sources, seeds, LEARN-SCALE-1 inputs by SHA-256, fast6 evidence, LS R1 for
  reference only), suites (O1-vh-a / O1-vh-b, LEARN-SCALE-1 suites and contracts excluded), train (C5 widened by
  `value_diag.widen_value_head`, `h7c_train.train_value`, 0 dropped val rows or STOP_SPLIT, resumable), recert (R1 for
  C5 and each candidate; C5 also a 6-worker fast6 pass), arena-h8 / arena-h16 (600 pairs per suite, fast6 both sides,
  R3 on the first 10 pairs per suite), judge (Holm 0.0125 then 0.025, p = 1 for NO_CANDIDATE, ties h8 first), verify,
  write-contract.
- `value_head_run.sh`: the LEARN-SCALE-1 runner with these stages; stops on STOP_* and on a non-PASS prepare / train /
  recert; an END_NO_CANDIDATE arena does not stop the run.

## Done criteria

- [x] Factory, seeds, stage tool, runner, tests.
- [x] `ruff check --select E,F --line-length 120` and the tests below pass.
- [x] Codex code review PASS (c9f230f).
- [x] `write-contract` (approvals all false, ce52f3d).
- [x] Merge with the user's OK (PR 27, feat/v9 0ab53b6).

## Context

- `docs/h7r/v9/VALUE-HEAD-1-draft.md` (sections 3-9, 11), `docs/h7r/v9/VALUE-DIAG-1-result.md`
- `scripts/learn_scale.py`, `scripts/learn_scale_run.sh`, `src/analysis/tb_v3_fast6_net.py` (the patterns reused)

## Log

- 2026-12-15 claude: implemented. `python -m pytest -q tests/test_value_head.py tests/test_learn_scale.py
  tests/test_value_diag.py`: 118 passed. ruff E,F clean. `value_head_seeds.conflicts('.')`: no conflict.
  Fixed while testing: the resume check compared the candidate name with the record's candidate file entry (same key);
  the name is now `name`. Least sure, for the review: the new seed block 9141-9144; `value_head`'s chunk functions using
  `learn_scale._W` / `run_pool` in spawn workers; the H6-2a metadata of widened heads (tested: ValueLeaf loads it and the
  factory's architecture and trunk checks accept it); the trunk tensor compare (exact `torch.equal` on CPU).

- 2026-12-15 claude: Codex code review of 44c6ce7 (BLOCK, Major 2 / Minor 2), all addressed:
  M1 `load_contract` now rebuilds `contract_body` and refuses any difference except the approval flags (source list
  order / duplicates / missing / extra, source SHA, draft SHA, LEARN-SCALE-1 contract and record SHA, bootstrap,
  recertification seeds, rules, ...); the suite exclusion list (fixed at write-contract) is checked by
  `check_exclusions`. M2 every R1 row records `loaded_models`, every arena and R3 row `tested_loaded_models` and
  `opponent_loaded_models` (the four SHA-256 read from each built agent); checked live, on resume, by `verify_recert`
  and `verify_arena` / R3 recompute. m1 trunk compare checks dtype, shape and raw bytes (+0.0 / -0.0, FP32 / FP64,
  integer and 0-d buffers tested). m2 `verify_train` rebuilds each candidate summary from its run record;
  `verify_prepare` re-checks device, inputs, fast6 evidence and the LS R1 reference.
  `python -m pytest -q tests/test_value_head.py tests/test_learn_scale.py tests/test_value_diag.py`: 125 passed; ruff
  E,F clean; `bash -n`, `git diff --check` clean.

- 2026-12-15 claude: `write-contract` at c9f230f -> ce52f3d, experiment SHA bd8a3ea4c421..., approvals all false;
  `load_contract()` loads it after the commit. The re-review minor (an old contract sample can be dropped from the
  exclusion list without a refusal) is left as is: no effect on this experiment (LEARN-SCALE-1 contract pinned by
  `basis`), noted for the next contract tool.
- 2026-12-15 claude: the user approved the merge of PR 27 and all four stages (prepare, suites, train, arena;
  decision card, 2026-12-15 18:11 KST). All four `approved` flags true; experiment SHA unchanged (`bd8a3ea4…`).
- 2026-12-16 claude: run finished (b24d78c). h8x128 +3.33%p (p 0.00005) and h16x128 +2.77%p (p 0.00020) vs H3 + C5,
  both STRONGER under Holm; next default head h8x128. R1 / R3 PASS. arena-h8 resumed once (vh-b at 270 games).
  `verify --stage suites` / `judge` re-run in the cloud: pass. Result: `docs/h7r/v9/VALUE-HEAD-1-result.md`.

## Review

- 2026-12-15 codex (relayed by the user): BLOCK at 44c6ce7, Major 2 (contract not checked in full; arena / R3 rows
  without the loaded models), Minor 2 (trunk compare not bit-exact; verify scope of train / prepare).
- 2026-12-15 codex (relayed by the user): PASS with minor at c9f230f (exclusion list can lose an old contract sample;
  non-blocking). 125 tests pass.
