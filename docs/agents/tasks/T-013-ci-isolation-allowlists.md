# T-013: CI maintenance: full-tests environment and the isolation-test allow lists

| Field | Value |
|---|---|
| Owner | codex |
| Reviewer | claude (code) / user |
| Base branch | `feat/v9` |
| Work branch | `agent/codex/T-013-ci-isolation-allowlists` |
| Status | open (not started) |
| Created | 2026-12-13 by claude (user request in the T-011 / PR 21 final review) |

## Goal

The GitHub Actions `full-tests` job on `feat/v9` fails for reasons unrelated to the change under review (19
failures / errors on `a37c376` and on PR 21, listed in the T-011 log). Make the job report only real failures, and
update the isolation tests' allow lists for the LEARN-SCALE-1 tools the user approved.

## Write scope

- `.github/workflows/ci.yml` (install pytest in `full-tests`; enough git history for tests that `git show` old
  commits, or a skip only where the history is truly unavailable, stated in the test)
- `tests/test_tb_v3_net.py` (`test_never_a_canonical_path`: allow `scripts/learn_scale.py` and
  `src/analysis/tb_v3_fast6_net.py`, AGENTS.md section 1)
- `tests/test_renjunet.py` (`test_no_source_outside_hybrid_imports_it`: allow `src/analysis/tb_v3_fast6_net.py`
  only if its import is the approved one; report it in the Log otherwise)
- other failing tests of the T-011 list only after a Log entry naming the cause; no frozen file

## Forbidden

- Everything PINNED, unless listed here with the user's recorded approval.
- Skipping, disabling or weakening a test to get green (an allow list grows only by a file AGENTS.md permits).
- `scripts/learn_scale.py`, `src/analysis/tb_v3_fast6_net.py` and every source pinned by the LEARN-SCALE-1 contract
  (their SHA-256 are in `learn-scale-contract.json`).

## Done criteria

- [ ] Each of the 19 failures has a stated cause in the Log: fixed here, or a real failure left for its owner.
- [ ] `full-tests` green on the work branch, or red only on the real failures named in the Log.
- [ ] `ruff check --select E,F --line-length 120` on the changed files; output in the Log.

## Context

- `docs/agents/tasks/T-011-learn-scale.md` Log (the 19 test ids, 2026-12-13)
- `AGENTS.md` section 1 (which tools may use `tb_v3_net` / `tb_v3_fast6_net`)

## Log

- 2026-12-13 claude: task created. Codex's final review of PR 21 (`5d5f5df`) found that two already failing
  isolation tests also list the new LEARN-SCALE-1 files: `test_never_a_canonical_path` (`tb_v3_fast6_net.py`,
  `learn_scale.py`) and `test_no_source_outside_hybrid_imports_it` (`tb_v3_fast6_net.py`).

## Review
