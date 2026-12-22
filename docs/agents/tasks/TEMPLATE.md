# T-NNN: <short title>

| Field | Value |
|---|---|
| Owner | claude / codex / antigravity |
| Reviewer | antigravity or codex, the user's pick (code, contract drafts) / claude (other documents) / user |
| Base branch | e.g. `feat/v9` |
| Work branch | `agent/<owner>/T-NNN-<slug>` |
| Status | open / in progress / review / blocked / done |
| Created | YYYY-MM-DD by <user or claude> |

## Goal

What must be true when this task is done, in one or two sentences.

## Write scope

Files the owner may create or change (each checked with `python scripts/agents_pinned.py`):

- `path/one`

## Forbidden

- Everything PINNED, unless listed here with the user's recorded approval.
- (task-specific)

## Done criteria

- [ ] ...
- [ ] Tests / checks run, with their output in the Log.

## Context

Links to the documents and records the owner must read.

## Log

- YYYY-MM-DD <agent>: ...

## Review

- YYYY-MM-DD <reviewer>: PASS / PASS with minors / BLOCK at <commit>; findings (AGENTS.md 2.11).
