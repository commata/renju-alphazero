# T-006: V9-D1 engine-version freeze

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (implementation; Antigravity if Codex has no quota) / user (draft approval, F1 run, merge) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-006-v9-d1-freeze` |
| Status | review BLOCK (codex, 3 major) fixed; waiting for the re-review, then the user's F1 run |
| Created | 2026-12-08 by claude (user decision after `V9-D-CONFIRM-1` `CONFIRMED`; Antigravity proposal and review) |

## Goal

V9-D1 exactly as the two contracts measured it becomes a frozen engine version: a versioned factory that only builds
it with the canonical models inside its certified scope (S400, CUDA, fast5), an identity that covers every file of its
import closure (including the lazily imported `e3_arms.py`, which no hash covers today), a runtime hash for later
runtime steps, rules that protect it, and a same-move replay (F1) proving the frozen factory plays the arena's moves.

## Write scope (after the draft is approved)

- `src/analysis/v9_d1_frozen.py`, `src/analysis/v9_d1_runtime.py` (new)
- `tests/v9_d1_frozen.sha256` (new; written only by `check_track_b_frozen.py --write-manifest v9-d1`)
- `scripts/v9_d1_freeze_replay.py`, `tests/test_v9_d1_frozen.py` (new; the replay tests live in this one file)
- `scripts/check_track_b_frozen.py`, `scripts/agents_pinned.py` (V9-D1 items only)
- `AGENTS.md` section 1 (one paragraph, the user's approval of the draft)
- `docs/h7r/v9/V9-D1-FREEZE-draft.md`, this task file
- `docs/h7r/v9/V9-D1-FREEZE/replay.json` is written by the user's F1 run only

## Forbidden

- `src/analysis/v9_d1.py`, `src/analysis/v9_relevance.py` (pinned by finished contracts), every other PINNED file,
  `src/analysis/canonical.py`, `tests/tb_v3_frozen.sha256`, `tests/track_b_frozen.sha256`.
- Any engine behaviour change, new tactic or speed-up; the web line; self-play.
- Running F1 or any GPU job (the user runs F1 in the main checkout).

## Done criteria

- [x] The user approved the draft (decisions ①–⑥ in its section 10).
- [x] Sections 2–5 implemented; CPU tests and ruff pass; the finished contracts' experiment SHAs are unchanged.
- [ ] Codex (or Antigravity) review PASS.
- [ ] F1 `F1_PASS` recorded by the user's run; `check_track_b_frozen.py` all PASS including `v9-d1 replay`.
- [ ] Merged into `feat/v9` with the user's OK and no active run.

## Context

- `docs/h7r/v9/V9-D1-FREEZE-draft.md` (this step), `docs/h7r/v9/V9-D-CONFIRM-1-result.md`,
  `docs/h7r/v9/V9-D-CONFIRM-1-draft.md` section 11.
- The TB-V3 pattern: `src/analysis/tb_v3.py`, `src/analysis/tb_v3_runtime.py`, `scripts/check_track_b_frozen.py`.

## Log

- 2026-12-08 claude: draft written after Antigravity's proposal (new files only, manifest, checker, rules), Claude's
  five additions (e3_arms coverage gap: `v9_d1.py:193` imports it inside a function and no engine hash or manifest
  holds it; canonical-models-only factory; certified scope S400 + CUDA + fast5; a V9-D1 runtime hash for later
  runtime steps; a 20-game same-move replay F1), Antigravity's two additions (also `tb_v3_net`, `tb_v3_fast5`,
  `rt30.fast5` as lazily imported entries plus an AST test for missed lazy imports; out-of-scope calls refused by
  default, `allow_uncertified=True` to opt in) and the user's decisions ①–④. Waiting for the user's approval.
- 2026-12-08 claude: the user forwarded Antigravity's recommendation ("approve and proceed with the decisions as
  listed, freeze first") as their decision: draft approved with ①–⑥ and the AGENTS.md paragraph. The PINNED files
  this step writes (`v9_d1_frozen.py`, `v9_d1_runtime.py`, `tests/v9_d1_frozen.sha256`) are the new files of this
  approved engine-version step; no other PINNED file is touched.
- 2026-12-08 claude: implemented on `agent/claude/T-006-v9-d1-freeze` (draft §11 has the hashes):
  - `src/analysis/v9_d1_frozen.py`: constants, `freeze_hash`, `check_adoption` (both contracts and judges by
    SHA-256, each judge's `contract_file_sha256` and verdict, each contract's tested engine hash),
    `check_identity` (freeze hash, `v9_d1` identity and engine hash, `tb_v3.check_identity`, models,
    `v9_d1.check_config`, adoption, manifest SHA and every manifest file).
  - `src/analysis/v9_d1_runtime.py`: `runtime_hash(device)`, `certification`, `check_runtime`,
    `make_v9_d1_frozen_agent` (identity, models via `v9_d1._loaded` + `tb_v3_net.check_models`, runtime,
    certification, `v9_d1.assemble`).
  - `tests/v9_d1_frozen.sha256` (73 files) by `--write-manifest v9-d1`; `scripts/check_track_b_frozen.py`
    (`ENTRY_V9_D1`, closure with fast5 installed, `v9-d1 code / identity / runtime / replay`);
    `scripts/agents_pinned.py` (two rule patterns); `AGENTS.md` section 1 paragraph.
  - `scripts/v9_d1_freeze_replay.py` (F1) and `tests/test_v9_d1_frozen.py` (37 tests).
  - Verified in the container with CPU torch and the native builds:
    `python -m pytest -q tests/test_v9_d1_frozen.py` 37 passed; `tests/test_v9_d1.py` 11 passed;
    `tests/test_v9_d_confirm.py` 32 passed, 1 skipped; `tests/test_agents_pinned.py` 3 passed;
    `tests/test_v9_d_arena.py tests/test_tb_v3.py` 23 passed, 1 failed (`test_seed_registry_is_sound`: the arena's
    seeds 202612061 / 202612062 are now in its own committed records; it fails the same way on `feat/v9` without
    this change, so it is not from this task); `python scripts/check_track_b_frozen.py --no-models` all PASS,
    `v9-d1 replay` pending; both finished contracts load with their source checks (`V9-D-CONFIRM-1` experiment SHA
    `8b0ad00d…` unchanged); `ruff check --select E,F --line-length 120` clean on the new files (the checker keeps
    its two older long lines).
  - Not verified here: the model checks and F1 (desktop, GPU), and the closure on the desktop's Python.
  - Least sure of: (1) F1 replays V9-D1 alone, without the TB-V3 opponent in the same process, so the H6
    `ValueLeaf` cache starts empty per process instead of warm; the moves stay equal only if CUDA batch-1 inference
    is deterministic for the same input, which F1 is meant to show. (2) The AST lazy-import scan resolves only
    `src/` modules by file path; a dynamic `importlib.import_module(name)` would be missed. (3) Whether the
    desktop's closure equals the container's 73 files.
- 2026-12-08 claude: Codex review BLOCK (3 major, 2 minor) reported by the user. The review commit `e25eee7` with
  its three regression tests is local to Codex's worktree (not pushed), so the minors are not read yet. The three
  majors, each confirmed in the code and fixed:
  - `v9_d1_runtime.py`: `v9_d1._loaded` caches by path and `RootPolicy` keeps no SHA-256, so a candidate policy
    loaded earlier from the same path was reused after the canonical file came back and passed the check. The
    factory now uses its own `load_models`: the four SHA-256 must be canonical before and after a fresh load and on
    every reuse, and its cache only ever holds models loaded from canonical files (`v9_d1._loaded` is not called).
  - `v9_d1_freeze_replay.py`: the confirm judge pins no arena record, so a replaced stage record + JSONL pair was
    accepted. The four input files are now pinned by SHA-256 (`INPUTS`), and each record must be of the adopted
    `V9-D-CONFIRM-1` contract file.
  - `check_track_b_frozen.py`: the replay check trusted the verdict. It now calls the tool's `check_record`, which
    re-checks every condition from the record (20 games with per-game rows equal to the sample keys, no mismatch in
    the count, the list or any game, move totals, certification, pinned inputs, tool SHA-256, runtime, clean tree).
  - Draft §4: how to tell a wiring mistake from CUDA value nondeterminism if F1 fails (Codex's cache-history note);
    the verdict stays F1_FAIL either way.
  - Regenerated: manifest `02e87dc8…`, freeze `ce528667…`, V9-D1 CUDA runtime `39970e76…`.
  - Verified: `python -m pytest -q tests/test_v9_d1_frozen.py` 42 passed (5 new: one or two per major);
    `python scripts/check_track_b_frozen.py --no-models` all PASS, `v9-d1 replay` pending; ruff clean on the new
    files (the checker's two older E501).

## Review

### 2026-12-08 · Codex re-review · BLOCK on `17cad72` (`dcedce1..17cad72`)

The first review and its three regressions are in `e25eee7`, pushed to `origin/agent/codex/T-006-review`. All three
original regression scenarios now pass on `17cad72`. The frozen factory's separate cache rejects noncanonical
files before loading and checks the four hashes again after a fresh load. The replay tool rejects a consistently
replaced stage record and JSONL on disk. The checker rejects the original one-game record with a mismatch.

- **major** `scripts/v9_d1_freeze_replay.py:98` — When the pinned JSONL is atomically replaced after `file_sha256`
  reads it and before `read_text` opens it, F1 parses the replacement under the original SHA. A replacement with
  the same keys and row count but changed seeds passes `load_stage`; F1 then uses those seeds. The stage JSON also
  has separate hash and parse reads. Read each file into a buffer once, hash that buffer, and parse it only after
  the hash passes. Carry the environment digest from the verified stage record into the writer. Regression:
  `tests/test_v9_d1_frozen.py:559`.
- **major** `scripts/v9_d1_freeze_replay.py:230` — A record with the pinned SHA fields, 20 unrelated game keys,
  and one certified move per key returns `F1_PASS`. The keys and move counts agree only within the record; the
  pinned inputs actually prescribe 20 specific games and 361 V9-D1 turns. Bind the expected ordered keys and
  per-game turn counts to the input pins, for example by deriving them from the verified JSONLs and retaining the
  aggregates with the pins. Compare them in `check_record` so the checker also works where the JSONLs are absent.
  Regression: `tests/test_v9_d1_frozen.py:582`.
- **minor** `scripts/check_track_b_frozen.py:153` — Still prints `PASS ... pending` with no replay file. Report
  `PENDING` while keeping exit status 0 for an absent record.
- **minor** `src/analysis/v9_d1_frozen.py:111` — An alternate `--root` with a modified manifest member such as
  `src/analysis/e3_arms.py` still passes that part of `check_identity(root)` if the imported checkout is clean.
  Validate the manifest entries under the supplied root or reject a different root.

Desktop verification with no active runner:

- `python scripts/check_track_b_frozen.py --policy-checkpoint ~/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint ~/renju-h6/runs/h6_value_head_v3/best.pt`
  exited 0 with both models, V9-D1 code, identity and runtime `39970e765986` passing. Replay printed `PASS ... pending`.
- `--print-closure v9-d1` exactly matched the manifest's 73 ordered paths. `load_stage` read both adopted JSONLs
  through a temporary symlink to the shared `runs/` directory, verified all four input SHA-256 values, and selected
  10 games per suite covering 233 and 128 V9-D1 turns. The shared directory was used for reads only.
- `python -m pytest -q tests/test_v9_d1_frozen.py` on `17cad72` gave 42 passed. The three exact tests from
  `e25eee7` ran separately against `17cad72` and gave 3 passed. With this review's two regressions, the full file
  gave 42 passed and 2 failed in the scenarios above. Pytest was supplied from the worktree's ignored tooling venv.
- `ruff check --select E,F --line-length 120` passed on the changed Python files except for the two pre-existing
  E501s in `scripts/check_track_b_frozen.py` at lines 17 and 77. F1 and GPU search were not run.

**BLOCK** `17cad72`. This review branch adds the review and two CPU regression tests.
