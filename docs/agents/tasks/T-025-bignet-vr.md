# T-025: BIGNET-VR-1 tools (the VW value recipe arena)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | antigravity or codex, the user's pick (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-hwrls8` (PR to `feat/v9`) |
| Status | contract written (approvals false); waiting for the user's stage approvals |
| Created | 2026-12-28 by claude (the user approved the seven draft decisions and "merge, then implement", 23:51 KST) |

## Goal

Implement the approved BIGNET-VR-1 contract draft (`docs/h7r/v9/BIGNET-VR-1-draft.md` v2): a factory, a seed
registry, a stage tool, the desktop runner and tests, so that after a code review (Antigravity or Codex) the contract
JSON can be written and the user can run the arenas on the desktop (about 2.5 h if the development arena fails,
about 8-8.5 h in full on fast7g).

## Write scope

- `src/analysis/tb_v3_bignet_vr.py` (new factory; the pinned-file checker lists it by its `tb_v3*` pattern, the draft's
  section 9 decision 7 approves it)
- `src/hybrid/bignet_vr_seeds.py`
- `scripts/bignet_vr.py`, `scripts/bignet_vr_run.sh`
- `tests/test_bignet_vr.py`, `tests/test_tb_v3_bignet_vr.py`
- `AGENTS.md` section 1: one line for the new factory (draft section 9 decision 7)
- `docs/agents/tasks/T-025-bignet-vr.md`
- later, after the code review: `docs/h7r/v9/BIGNET-VR-1/bignet-vr-contract.json` (`write-contract`, approvals false;
  flags only on the user's word)

## Forbidden

- Every frozen engine and runtime file, `canonical.py`, the checker manifests.
- The tools and factories pinned by finished contracts, imported unchanged: `tb_v3_bignet.py`, `tb_v3_bignet_b4.py`,
  `bignet_b2.py`, `bignet_b3.py`, `bignet_b4.py`, `bignet_diag.py`, their seed modules, `learn_scale.py`,
  `value_head_confirm.py`, `h7c_*`, `h7r_*`, `progress.py`.
- Running any stage or writing stage records (the user runs the runner).

## Done criteria

- [x] Factory `analysis.tb_v3_bignet_vr`: roles `champion` and `vw` (`vw` passed to the B4 factory's `_build` /
      `check_models` as `v`, recorded as `vw`), its own GATE (prepare / g0 champion fast7g, r1 VW fast5 and fast7g,
      arena both on fast5 or fast7g; fast6 refused), certification in prepare, g0 and arena (fast7g needs its key;
      fast5 none), r1's fast7g agent marked uncertified.
- [x] Seeds (`hybrid.bignet_vr_seeds`): suites O1-vr-d / a / b 202612281-3 (200 / 600 / 600), arenas 9251 (dev),
      9252 / 9253 (confirm), bootstrap 20262814 (20,000), G2 8800 games 10-29 (g0), 10-69 (r1), 70 (smoke); no
      collision with any committed seed (`conflicts` checks the earlier registries, B4's and DIAG's included).
- [x] Stage tool with prepare, g0, r1, suites, arena-dev, judge-dev, arena-confirm, judge, verify (raw and
      records-only) and write-contract; the contract checked in full against the checkout (sources by SHA-256, basis
      files, models, the B4 g7 entry); every stage verifies the earlier records before it runs.
- [x] prepare: seeds; champion B and VW files and role rules; BIGNET-B4-1 g7 (G7_PASS) and BIGNET-DIAG-1 train /
      judge (DONE) verified records-only by their tools, VW VALUE_PROMISING and the train record's checkpoint; today's
      fast7g runtime hash equal to g7's and the recomputed champion key among g7's keys; the g7 raw file; fast6 /
      fast7g records; an empty runs folder; the smoke (champion B fast7g, game 70) after the models are released.
- [x] g0: champion B fast7g vs the B4 g7 raw games 10-29 (each pass against its own identity and worker, then every
      move); any failure STOP_RUNTIME.
- [x] r1: VW fast5 vs fast7g on G2 games 10-69: R1_PASS / R1_FAIL / STOP_RUNTIME / STOP_ILLEGAL.
- [x] suites: three O1 suites, D4 classes disjoint from B4's exclusion list (its suites, O1-b4-a / b, its contract
      folders, plus the B4 and DIAG folders) and from each other; committed with the record.
- [x] arena-dev (200 pairs), judge-dev (DEV_PASS when P > 0), arena-confirm (600 + 600 pairs, or SKIPPED with reason
      DEV_FAIL), judge (NOT_STRONGER_DEV / STRONGER p <= 0.025 / WEAKER upper < 0 / NOT_ESTABLISHED); R3 on pairs
      0-9 of each suite on fast5 (SKIPPED on a fast5 arena); fail-closed on illegal moves, R3 or identity.
- [x] Long-run guards of the B4 tool (its `run_pool`): MemTotal < 18 GiB exits 2, no finished game for 30 minutes or
      a broken pool exits 3, no record either way; value caches cleared after every game.
- [x] Runner: the B4 runner shape with these stages, no finish mode; any STOP of prepare ... arena-confirm ends the
      run; DEV_FAIL goes on to the SKIPPED arena-confirm and the judge.
- [x] Code review PASS (Antigravity or Codex), then `write-contract` (approvals false).

## Open questions for the reviewer

- g0 compares the new rows with the B4 g7 raw rows through `learn_scale.compare_passes`: the B4 rows keep B4's pass
  identity (`bignet_b4_pass`, B4's experiment SHA) and worker (`uncertified: true`), ours ours; the union of identity
  keys is stripped before the move comparison. Is anything else in a row bound to the contract?
- The workers use the B4 tool's worker state (`bignet_b4._W`, `_init_worker`, `worker_info`, `_end_game`) with this
  tool's chunk functions and factory; `run_pool` logs its kill line as `[bignet-b4]`.
- The exclusion list adds the BIGNET-B4-1 and BIGNET-DIAG-1 folders to B4's contract folders (a superset of B4's list).

## Log

- 2026-12-28 claude: tools written. Verification in the cloud (no GPU, no `runs/`): `python -m pytest -q
  tests/test_bignet_vr.py tests/test_tb_v3_bignet_vr.py` 26 + 8 passed; ruff (E, F, 120) clean; `bash -n
  scripts/bignet_vr_run.sh` clean; `conflicts(root)` empty; B4 g7 and DIAG train / judge verify records-only here,
  and this checkout's fast7g runtime hash equals g7's (f09a8fdf...) with the recomputed champion key among g7's keys.
  The stages themselves were not run (they need the GPU and `runs/`).
- 2026-12-29, antigravity: code review of f4d9681..14fb790: PASS (0 blocker / 0 major / 0 minor / 1 nit). The three
  open questions were checked and found sound (g0 comparison strips both passes' identity keys; the shared b4 worker
  state; the wider exclusion list). Nit: free the loaded models when prepare stops early.
- 2026-12-29, claude: nit fixed (1022330); `write-contract` (f7ae9b3), experiment SHA 28814cc9f824..., approvals
  prepare / run false. tests/test_bignet_vr.py 26 passed, ruff clean.
