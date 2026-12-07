# T-002: Research note: games per generation and exact batched inference

| Field | Value |
|---|---|
| Owner | antigravity |
| Reviewer | claude |
| Base branch | `feat/v9` |
| Work branch | `agent/antigravity/T-002-selfplay-scale-research` |
| Status | review |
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

- [x] Every number has a source (URL, paper section or table); unverified items are marked.
- [x] A final section "이 저장소에 주는 시사점" tied to the plan's sections 5 and 6 and to the constraints in
      `AGENTS.md` (frozen engines, exact runtime steps need a same-move gate, one desktop GPU).
- [ ] Reviewed by claude.

## Context

- `docs/h7r/v9/V9-POST-LEARN-PLAN.md`, `docs/h7r/research/RL-SURVEY-1.md` (sources S1-S18 already collected).

## Log

- 2026-12-07 antigravity: Completed README 1.3 setup and checks (`rt30.vcfcore.build --if-stale` rebuilt cleanly; `core.autocrlf` unset; CRLF count `0`; `git status` clean; `agents_pinned.py` verified `free` for both write-scope files). Wrote `docs/h7r/research/SELFPLAY-SCALE-1.md` in Korean covering all three questions (games/positions per generation and value-head overfitting; pre-specified futility threshold for data-size curves; GPU cross-game batching bit-identity and engine practices), reusing `RL-SURVEY-1` source IDs `S1`–`S18` and adding `S19`–`S34`, explicitly marking 9 unverified items in Section 5, and tying Section 6 ("이 저장소에 주는 시사점") to `V9-POST-LEARN-PLAN.md` sections 5–6, committed records (`R3-S400-ACTOR-1/c1`, `configs/h7c/c1_value.json`, `h6_value_leaf.py`, `h6_gate.py`, `h4_policy.py`), and `AGENTS.md` constraints. No code edits, no GPU use, no contract runs. Status set to `review` for Claude review.
  - Open questions for `LEARN-SCALE-1` and runtime contracts: (1) whether to switch `LEARN-SCALE-1` grid from `1k/3k/5k/10k` to geometric `1,250/2,500/5,000/10,000` (or keep `1k/3k/5k/10k` with log-slope/MDE + game-level paired bootstrap 90% upper bound); (2) exact MDE threshold $\delta_{\min}$ (e.g., 0.5% vs 1.0% relative val WMSE) to justify +26 GPU hours for `5k→10k`; (3) after `T-001` cProfile reveals the neural-net share of tree time, whether D4 should first test a `B=8`-preserving central GPU server (avoiding CUDA context contention while keeping `same-move` intact) or open a separate statistical-equivalence runtime contract.
- 2026-12-07 antigravity: Addressed all 6 items from Claude's PASS-with-minors review (commit `585e98a`, review `b1fcd13`) in `docs/h7r/research/SELFPLAY-SCALE-1.md` without touching `## Review`: (1) marked LC0 T60 window size and T60-T80 sample reuse ratio as unverified (item 10 in §5; total unverified items 9 → 10) and removed them from §0 Q1 and §6.1.2; (2) corrected `python/shuffle.py` defaults (`1.0`, `1.0`) vs docstring recommended values (`0.65`-`0.675`, `0.4`) and re-attributed `-no-repeat-files` to `python/train.py` (`S19`, with URL and v1.13.0 release notes); (3) revised §6.1.1 so `R3-S400-ACTOR-1/c1/train.json` is not read as showing overfitting (`train_wmse` missing → cannot judge from existing record; train/val gap logging kept as recommendation); (4) updated §4.4, §5, §6.2.1-6.2.3 to record current devices (`RootPolicy` CPU `B=1` per `h4_policy.py:40`, `h7c_arena.py:126`, `h7c_budget.py:88`, `tb_v3_net_v2.py:111`; `ValueLeaf` GPU D4 `B=8`) and separate CPU→GPU policy migration as an independent `same-move` risk; (5) corrected ELF OpenGo (`S21` §3) runtime to ~16 days total (~9 days to superhuman); (6) replaced Thinking Machines (`S34`) "60%" with the article's exact table numbers (26s default vLLM, 55s unoptimized deterministic, 42s after attention optimization) and noted ~1.6x (+62%) is calculated from 42s/26s.

## Review
