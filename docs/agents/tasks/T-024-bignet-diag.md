# T-024: BIGNET-DIAG-1 tools (offline diagnosis of the BIGNET-B4-1 training)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | antigravity or codex, the user's pick (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (PR to `feat/v9`) |
| Status | done (code review PASS at 1e93c1f; contract written, approvals false) |
| Created | 2026-12-28 by claude (the user approved the seven draft decisions and "merge, then implement", 04:25 KST) |

## Goal

Implement the approved BIGNET-DIAG-1 contract draft (`docs/h7r/v9/BIGNET-DIAG-1-draft.md` v2.1): a stage tool, a seed
registry, the desktop runner and tests, so that after a code review (Antigravity or Codex) the contract JSON can be
written and the user can run the diagnosis on the desktop (about 5.5-6.5 h, no self-play, no arena).

## Write scope

- `src/hybrid/bignet_diag_seeds.py`
- `scripts/bignet_diag.py`, `scripts/bignet_diag_run.sh`
- `tests/test_bignet_diag.py`
- `docs/agents/tasks/T-024-bignet-diag.md`
- later, after the code review: `docs/h7r/v9/BIGNET-DIAG-1/bignet-diag-contract.json` (`write-contract`, approvals
  false; flags only on the user's word)

No new factory and no AGENTS.md change (draft section 9 decision 1: S1200 runs through the B2 factory
`tb_v3_bignet.make_agent`, inside the `bignet_*` rule).

## Forbidden

- Every frozen engine and runtime file, `canonical.py`, the checker manifests.
- The tools and factories pinned by finished contracts, imported unchanged: `tb_v3_bignet.py`, `tb_v3_bignet_b4.py`,
  `bignet_b2.py`, `bignet_b4.py`, their seed modules, `learn_scale.py`, `h7c_*` (including `h7c_labels.py`, which
  hard-codes `last_n = 0`), `build_h6_labels.py`, `h6_labels.py`, `h6_value_cache.py`, `h6_value_leaf.py`,
  `h7r_p1_train.py`, `h7r_vt_measure.py`, `h7r_d4.py` (script and module), `h7r_evidence.py`, `progress.py`.
- Running any stage or writing stage records (the user runs the runner).

## Done criteria

- [x] Seeds (`hybrid.bignet_diag_seeds`): P12 sample 20262813, bootstrap 20262812 (20,000 samples); no collision with
      any committed seed (`conflicts` checks the earlier registries, B4's included).
- [x] Stage tool with prepare, train, search, rapfi, judge, verify (raw and records-only) and write-contract; the
      contract checked in full against the checkout (sources by SHA-256, basis files, models); every stage verifies
      the earlier records before it runs.
- [x] prepare: the B4 records verified records-only by the B4 tool (judge GEN_NOT_STRONGER), the B4 raw files
      against the SHA-256 their records give, champion B / H3 / PV / V files, the B2 g0 record (G0_PASS), the Rapfi
      identity against R2-S400-VT-MEASURE-1's; sets P (3,167) and E (5,781 outcome rows; with the 1,095 proof rows
      they cover the split record's 213 val games) rebuilt from the raw
      files, each row joined to its journal ply (moves, visits, and the policy target = `visit_distribution`); P12;
      the VQ scale and sign checks; an empty runs folder; the smoke (S1200 on 8 positions, 2 move branches, 2
      position branches, never data).
- [x] train: VW (proof 0.3, sum kept), VG (equal share per game with an outcome row, sum kept), VL (the training games'
      proofs with `build_h6_labels._proofs_chunk`, `prove_losses`, `last_n = 12`; rows from `h6_labels.game_rows`,
      the B4 probe masks carried, val rows unchanged, the new cache's val split must be B4's), VQ (tree outcome rows
      `0.75 z + 0.25 Q_root`, Q in [-1, 1], set in memory), all with the B4 train-v recipe and the B4 selection val;
      `union_masking` must drop 0 rows (STOP_SPLIT). PT: the train-pv recipe on the visits rows (train and val),
      epochs = 294 / ceil(rows / batch), 294 steps checked.
- [x] search: champion B S1200 on fast5 (k 24) per P12 position on a fresh agent, seeds `derive_seed(game_seed,
      colour)`, resumable journal with a run identity, value caches cleared per position, the worker's runtime
      bindings recorded; the first 20 positions again in a fresh pool must match (else STOP_RUNTIME).
- [x] rapfi: prior top-1 moves (`RootPolicy`, CPU, one thread) of H3, N3, PV, PT on P in a choices file; every
      distinct move branch of the eight comparisons and every E position branch, resumable journals, validated by
      the R2 checks (`validate_move`, `validate_position`, INVALID policy h7r-invalid-v1).
- [x] judge: network values on E (`ValueLeaf`, D4), statistics (`h7r_d4.selection_stats` for moves, the d-score for
      values, game-cluster bootstrap over the games with a row in the denominator), readings of draft section 5,
      descriptive metrics (entropy, top-1 probability, candidate mass, S400 CE in the candidates, proven-loss mass,
      KL to S1200 and top-3 mass on P12, top-1 disagreement, RenjuNet val NLL / top-1, value bias by side,
      saturation, outcome / proof MSE, Kendall tau of the child values against the S1200 child Q).
- [x] Long-run guards from the B4 tool: MemTotal < 18 GiB exits 2 with no record; no finished position for 30 minutes
      or a broken pool kills the workers and exits 3 with no record.
- [x] Runner: the B4 runner shape with these stages, `RAPFI_DIR` (default `/mnt/c/engines/rapfi`) passed to prepare
      and rapfi; any verdict other than PASS / DONE ends the run.
- [x] Code review PASS (Antigravity, 1e93c1f), then `write-contract` (approvals false).

## Log

- 2026-12-28 claude: tools written (0f7138e). Verification in the cloud (no GPU, no `runs/`): `python -m pytest -q
  tests/test_bignet_diag.py` 41 passed; `ruff check --select E,F --line-length 120` on the three Python files clean;
  `bash -n scripts/bignet_diag_run.sh` clean; `agents_pinned.py` shows every new file free. The stages themselves
  have not run on real data (they need the desktop's `runs/`, the GPU and Rapfi).
- Points for the reviewer (where I am least sure):
  - P3 / P4 point estimates are read only when the comparison is readable (not TOO_FEW / UNRESOLVED). The draft says
    "point estimate < 0 / > 0"; a TOO_FEW comparison has no reading of its own (section 5), so I treat it as not
    met. The contract's `rules` text says so.
  - The point estimate is `selection_stats`' `resolved_mean_delta` (unresolved branches out). Using the midpoint of
    the two bounds instead would be the other choice.
  - search: an error ends the stage without a record (a rerun resumes from the journal), except an illegal engine
    move, which is recorded STOP_ILLEGAL (a rerun would repeat it).
  - VL: the B4 rows' masks are rebuilt by `game_rows` with the new proofs, then the B4 `probe_position` masks are put
    back. Any other B4 train mask that `game_rows` does not make again would be lost; the trainer's union masking
    (must drop 0) and a leak check against the unmasked val hashes guard the val side.
  - The S1200 and S400 target top-1 use the root children with N > 0; the engine candidate set for the
    descriptive "candidate mass" is the root children listed in the visits (with N = 0 ones included).
  - Prior top-1: `RootPolicy` returns probabilities over `game.legal_moves()` (black's forbidden points excluded by
    the game), ties by (row, col).
  - Judge network values use `ValueLeaf(threads=None)` on CUDA; the files are checked by SHA-256 in prepare, train
    and again at the start of judge (`check_models`).

## Review

- 2026-12-28 antigravity (code review of 6cb8602..0f7138e, pasted by the user): BLOCK, 1 blocker + 3 major + 4 minor
  + 2 nit. Fixed in the next commit:
  - B1 the split record's 213 is the value val game count of the outcome and proof rows together (`split_summary`
    counts all kinds): prepare now checks E 5,781 outcome rows, 1,095 proof rows, and 213 games for the two together;
    E's own game count is recorded (at most 213). The draft's "5,781 rows, 213 games" is loose wording; the contract
    `sets.E` text says it exactly.
  - M1 VL's relabelling and its value cache (the fixed builder uses a fork pool) now run before the train stage
    touches CUDA; the proof pool is a spawn pool. Test: the order files -> relabel -> CUDA.
  - M2 the prepare smoke stops unless every Rapfi branch is resolved or structural (an unresolved one means Rapfi
    does not run there), and checks it ran the planned 8 positions / 2 + 2 branches.
  - M3 verify: prepare (memory floor, Rapfi identity, smoke, sets rebuilt with files); search (run identity against
    the contract, memory floor, every journal row checked against its rebuilt task, reproduced positions, no key
    twice); rapfi (Rapfi identity, branch and outcome counts rebuilt, no key twice, choices file bound); judge (value
    models = the train record's, the values file covers E exactly once).
  - Minor: the choices file records the experiment and the prepare / train / search record SHA-256 and is refused
    otherwise on resume and in verify; `vl-labels` goes through `fresh_out`; value leaves freed (and the CUDA cache
    emptied) after use in judge; smoke branch counts.
  - Nit: `RAPFI_DIR` with spaces stays one argument (`STAGE_ARGS` array); the smoke docstring says it writes no file.
  Tests 48 pass.
- 2026-12-28 antigravity (re-review of 0f7138e..1e93c1f, pasted by the user): PASS, no new findings.
