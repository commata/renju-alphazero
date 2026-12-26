# T-023: BIGNET-B4-1 tools (one self-play generation of the big network, candidates V and PV)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | antigravity or codex, the user's pick (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (PR to `feat/v9`) |
| Status | done (code review PASS at c133ddd; contract written, approvals false) |
| Created | 2026-12-26 by claude (the user approved the nine draft decisions and "merge, then implement", 16:16 KST) |

## Goal

Implement the approved BIGNET-B4-1 contract draft (`docs/h7r/v9/BIGNET-B4-1-draft.md` v2.1): the new factory, a stage
tool, a seed registry, the desktop runner and tests, so that after a code review (Antigravity or Codex) the contract
JSON can be written and the user can run B4 on the desktop.

## Write scope

- `src/analysis/tb_v3_bignet_b4.py` (shown PINNED by the `tb_v3*.py` pattern; draft 6.1 and section 9 decision 8,
  approved by the user on 2026-12-26 16:16 KST)
- `src/hybrid/bignet_b4_seeds.py`
- `scripts/bignet_b4.py`, `scripts/bignet_b4_run.sh`
- `tests/test_tb_v3_bignet_b4.py`, `tests/test_bignet_b4.py`
- `AGENTS.md` section 1: one line for `tb_v3_bignet_b4` (decision 8, approved)
- `docs/agents/tasks/T-023-bignet-b4.md`
- later, after the code review: `docs/h7r/v9/BIGNET-B4-1/bignet-b4-contract.json` (`write-contract`, approvals false;
  flags only on the user's word)

## Forbidden

- Every frozen engine and runtime file (TB-V3, fast5, fast6, fast6g, fast7, fast7g, `rt30/value_graph.py`),
  `canonical.py`, the checker manifests.
- The tools and factories pinned by finished contracts, used unchanged: `tb_v3_bignet.py`, `tb_v3_bignet_b3.py`,
  `bignet_b2.py`, `bignet_b3.py`, their seed modules, `learn_scale.py`, `h7c_*`, `h7r_p1_train.py`, `h7r_eval.py`,
  `h6_value_leaf.py`, `progress.py`.
- Running any stage or writing stage records (the user runs the runner).

## Done criteria

- [x] Factory `analysis.tb_v3_bignet_b4` per draft 6.1: the role table (champion B, V, PV) with the lineage fields
      (`parent_h3_checkpoint_sha256` = N3 trunk, `parent_value_checkpoint_sha256` = B1 b, PV teacher N3), S400 only,
      runtimes fast5 / fast6 / fast7g; fast7g checks (`tb_v3_fast7g.runtime_hash`, evidence and adoption records,
      sources, bound native parts, `check_leaf`), `rt30.fast7.frozen_bindings()` in fast5 / fast6 processes; the
      `GATE` table; certified stages refuse a fast6 / fast7g agent without its key; value caches cleared per game.
- [x] Seeds (`hybrid.bignet_b4_seeds`): G2 blocks for g0 / g7 / r1 and the smoke game, self-play runs 8841 (3,000) /
      8842 (300) inside `h7c_selfplay.RUN_SEEDS`, suites 202612261 / 202612262, arena seeds 9241-9244, bootstrap
      20262612; no collision with any committed seed.
- [x] Stage tool with the 13 stages, verify (raw and records-only) and write-contract; the contract checked in full
      against the checkout; every stage verifies the earlier records before it runs.
- [x] g0 (champion fast6 vs the B2 R1 fast6 raw, games 10-29) and g7 (champion fast7g vs the same raw, games 10-69):
      identity, then derived seeds, then the full untimed rows; G7_FAIL drops the run to fast6.
- [x] selfplay (resumable, `h7c_selfplay` rows and generator check), labels (`h7c_labels`), split: value and policy
      rows split by run (8841 train, 8842 val), a new replay-val keep list, policy val masked against B4 train and
      the RenjuNet H3 train split (D4 keys), `proof_one_hot` rows kept as the labels tool writes them.
- [x] train-v (B1 stage-2 recipe, warm start from B1 b) and train-pv (`h7r_p1_train.train_policy`, replay 0.5 / 512,
      teacher and guard N3), CANDIDATE / NO_CANDIDATE / STOP_SPLIT / STOP_RUNTIME.
- [x] r1 per candidate (fast5 vs R on G2 games 10-69), arena-v / arena-pv (1,200 pairs each vs champion B, R3 on
      fast5, an R1_FAIL candidate's arena with both sides on fast5 and R3 SKIPPED; arena-pv SKIPPED after an arena-v
      STOP), judge (Holm 0.0125 / 0.025, family of two, any STOP stops the judge).
- [x] Long-run guards (draft 8.1): MemTotal < 18 GiB exits 2 with no record; no finished game for 30 minutes or a
      broken pool kills the workers and exits 3 with no record; progress lines show RSS, MemAvailable and swap.
- [x] Runner: the B3 runner shape with these stages; exit 2 / 3 stop messages; a chain stop ends the run; an arena
      STOP pauses it and `finish` records the rest; the solver core is built.
- [x] Code review PASS (Antigravity, c133ddd), then `write-contract` (approvals false).

## Log

- 2026-12-26 claude: tools written. Verification: `pytest -q tests/test_tb_v3_bignet_b4.py tests/test_bignet_b4.py`
  (counts in the PR); ruff E,F clean; `agents_pinned.py --changed origin/feat/v9` shows only the approved factory.
- Points for the reviewer:
  - A broken process pool is handled like a stall (exit 3, no record) rather than a STOP, because B3's two stalls
    were a BrokenProcessPool and a hang with the same cause (WSL memory); a resume continues from the kept rows.
  - The policy val re-mask uses the train hashes before masking, and the RenjuNet overlap compares packed
    (black, white, ply) keys of all eight D4 images of each val position.
  - The smoke game in prepare uses G2 index 70, outside the g7 / r1 block, and is not counted anywhere.
  - selfplay, labels and split raise without a record on a check failure (a code or data error, not an outcome).
  - The r1 stage verdict is DONE (per-candidate outcomes inside); a STOP of either candidate is a chain stop.
  - train-pv does not use POLICY-LOOP's `deterministic()` context (the draft does not ask for bit-exact retraining).

## Review

- 2026-12-27 antigravity (code review of f6a0018..c259add, pasted by the user): BLOCK, 2 major +
  3 minor + nit. Fixed in the next commit:
  - M1 `run_pool` killed the workers only on a stall -> every exit path (a worker error, a failed check, Ctrl-C)
    terminates / kills the workers before the pool is dropped; test `test_any_error_kills_the_workers`.
  - M2 `candidate_entry` hashed a checkout-relative path -> takes `root`, hashes the absolute path, records the
    relative one; test from another working directory.
  - m1 train-pv records the trainer's `p1` diagnostics (RenjuNet val KL path).
  - m2 prepare frees the B4 factory's loaded models and CUDA memory before the smoke worker (`release_b4_models`).
  - m3 the 18 GiB floor is checked in every record's memory snapshot (`check_memory`); `verify_train` checks the
    trainer inputs against the split record and the trainer settings against the config files
    (`check_train_inputs`); the factory checks the PV value lineage (B1 b itself or warm-started from it).
  - Nit: the unused `POLICY_VAL_FLAG` and the second `CANDIDATES` removed; g7 also records the B2 fast6 raw's median
    game time.
- 2026-12-27 antigravity (re-review of c259add..c133ddd): PASS. Nit: `candidate_entry` imported `h7c_train` (torch)
  only for a file hash -> uses the module's `file_sha256`, so its test runs without torch.
