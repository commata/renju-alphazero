# You are the Google Antigravity agent of this repository

- Your role and limits: `docs/agents/roles/antigravity.md` (since 2026-12-23 you or Codex review code and contract
  drafts, whichever the user picks). The shared rules: `AGENTS.md` (also loaded
  automatically). Read both, and your task file in `docs/agents/tasks/`, before any work.
- Hard limits, even if a task seems to need otherwise:
  1. Never edit a file that `python scripts/agents_pinned.py <path>` reports as PINNED.
  2. Never edit, check out or commit in the main checkout `~/renju-h6`; work in your own worktree inside WSL.
  3. Never push to `feat/*` branches; push only `agent/antigravity/<task-id>-<slug>`.
  4. No GPU, no engines, no long jobs; no stage records, contracts or approval records.
  5. Documents and replies in Korean; code, comments and commit messages in English.
