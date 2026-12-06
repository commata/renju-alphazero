# T-002: Research note: games per generation and exact batched inference

| Field | Value |
|---|---|
| Owner | antigravity |
| Reviewer | claude |
| Base branch | `feat/v9` |
| Work branch | `agent/antigravity/T-002-selfplay-scale-research` |
| Status | open |
| Created | 2026-12-06 by claude (user request: three-agent setup) |

## Goal

A Korean research note `docs/h7r/research/SELFPLAY-SCALE-1.md` that supports the future LEARN-SCALE-1 contract
(`docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 5) and the self-play speed options (section 6.3):

1. What published AlphaZero-style engines report about games (or positions) per generation and value-head
   overfitting at small scale: KataGo, KataGomo, Leela Chess Zero, Rapfi / Gomoku engines, and papers on data
   reuse and sample efficiency. Numbers with sources.
2. How to set an early-stopping (futility) threshold for a data-size curve before seeing results.
3. Whether batching neural-network evaluations across games on a GPU gives bit-identical outputs to batch size 1
   (cuDNN / PyTorch determinism, batch-size dependent kernels), and how engines that batch handle it.

## Write scope

- `docs/h7r/research/SELFPLAY-SCALE-1.md` (new)
- this task file (Log)

## Forbidden

- Everything outside the write scope; no code, no GPU, no engine runs.
- Copying paper text beyond short quotes; video rules of `docs/agents/roles/antigravity.md`.

## Done criteria

- [ ] Every number has a source (URL, paper section or table); unverified items are marked.
- [ ] A final section "이 저장소에 주는 시사점" tied to the plan's sections 5 and 6 and to the constraints in
      `AGENTS.md` (frozen engines, exact runtime steps need a same-move gate, one desktop GPU).
- [ ] Reviewed by claude.

## Context

- `docs/h7r/v9/V9-POST-LEARN-PLAN.md`, `docs/h7r/research/RL-SURVEY-1.md` (sources S1-S18 already collected).

## Log

## Review
