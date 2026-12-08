# T-006: V9-D1 engine-version freeze

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (implementation; Antigravity if Codex has no quota) / user (draft approval, F1 run, merge) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-006-v9-d1-freeze` |
| Status | implemented; waiting for the implementation review, then the user's F1 run |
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

## Review

### 2026-12-08 · Codex · BLOCK on `dcedce1` (`8aeb3bd..dcedce1`)

- **major** `src/analysis/v9_d1_runtime.py:89` — Warm `v9_d1._loaded` with a compatible candidate policy at path P,
  then install the canonical policy at P in the same process. The factory retrieves the cached candidate object by
  path, `tb_v3_net.check_models` hashes the current file, and the assembled agent uses candidate weights while its
  `models` reports canonical weights. The value loader carries its own checkpoint digest. The policy loader carries
  only its path. Bind the frozen policy cache to the identity of the bytes actually loaded and either reload or
  reject a stale entry. The pinned arena loader can stay as it is. Regression: `tests/test_v9_d1_frozen.py:465`.
- **major** `scripts/v9_d1_freeze_replay.py:71` — Replace an arena stage record and its JSONL together, for example
  with a 10-game smoke run and its correct SHA-256, and commit the replacement record. The clean-worktree and
  adoption checks still pass, and `load_stage` accepts the new record as its own source of truth. F1 can then
  certify a different sample. Pin the two adopted stage-record digests or their approved Git blobs, and compare the
  byte buffers that will actually be parsed against the expected digests. Regression: `tests/test_v9_d1_frozen.py:508`.
- **major** `scripts/check_track_b_frozen.py:139` — A replay record with the expected engine/runtime hashes,
  `F1_PASS`, `games: 1`, `tested_moves: 1`, `mismatch_count: 1` and an empty mismatch list passes the checker.
  Require the replay format, canonical input bindings, twenty distinct sample keys, the complete game count,
  a positive move count consistent with the route totals, zero mismatches, and the recorded certified runtime.
  Regression: `tests/test_v9_d1_frozen.py:515`.
- **minor** `scripts/check_track_b_frozen.py:133` — Before the user's F1 run, the missing record appears as
  `PASS ... pending` because the generic reporter assigns PASS to the returned message. Emit the specified
  `PENDING` status and retain exit status 0 while the record is absent.
- **minor** `src/analysis/v9_d1_frozen.py:111` — With `--root` pointing at another checkout, `check_identity(root)`
  checks that checkout's manifest bytes, but `check_code` hashes entries under the imported checkout's root.
  For example, changing `src/analysis/e3_arms.py` in the alternate checkout escapes its identity check. Either
  require the code root to equal the imported checkout or check the requested root consistently.

**Identity, assembly and cache.** The default-root identity check closes on engine/configuration, TB-V3, canonical
model constants, both contract/judge pairs and the manifest plus its entries. On the ordinary fresh-process path,
the factory runs identity → loaded models → runtime → certification → assembly after argument validation. The arena
installs runtime earlier. Both use `v9_d1._loaded`, the same fast4/fast5 bindings and `v9_d1.assemble`, and F1 derives
the same per-game `tested` seed. The SHA-verified arena inputs select pairs 0–4 in each suite, both colours, with
233 and 128 tested turns respectively. Move and route comparisons and the one-worker `run_chunks` stdout heartbeat
match the spec. The writer includes the required provenance and publishes atomically without overwriting.

The arena's TB-V3 opponent uses `h7c_arena._MODELS`, a separate cache from V9-D1's `v9_d1._MODELS`. Both arena and
F1 start the tested cache empty per worker and reuse it across games. Six arena workers per suite and one F1 worker
across both suites produce different hit/eviction histories. `ValueLeaf` keys on board, side and last move. Its
nonterminal PUCT calls therefore encode the same legal-mask input for a given key. A hit returns the memoized scalar,
while a miss recomputes it with eval/inference mode and an effective batch of eight D4 transforms. The search uses
simulation/node budgets and cache statistics affect telemetry. If a fresh CUDA evaluation returns a different float,
PUCT backup can change mean values, selection and root visits, and V9-D1 can take a different move or veto path.
The arena recorded both `deterministic_algorithms` and `cudnn_deterministic` as false. Static review cannot establish
bitwise equality. A user-run F1 mismatch should be investigated at its first differing ply, including the environment
digest and warm/cold leaf values on that position.

**Desktop verification.** No active runner was found. Both requested native build commands succeeded in this
worktree (the VCF core was current). `--print-closure v9-d1` matched all 73 manifest paths in order.
`python scripts/check_track_b_frozen.py` with `--policy-checkpoint` and `--value-checkpoint` pointing to the
shared desktop models passed, including V9-D1 code, identity and runtime. The replay was pending. Both original
JSONL digests matched their arena records. `python -m pytest -q tests/test_v9_d1_frozen.py` had 37 passed before
adding regressions, then 37 passed and 3 failed in the scenarios above. Pytest and Ruff were installed under this
worktree's ignored `runs/agents/codex/` because the shared environment lacked them. `ruff check --select E,F
--line-length 120` passed on the new Python files and `scripts/agents_pinned.py`. Including the checker reports its
two pre-existing E501s (lines 17 and 77). No F1 stage, GPU search or stage publication was run.

**BLOCK** `dcedce1`. The review branch adds only this review and the three CPU regression tests.
