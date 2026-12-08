# T-002: Research note: games per generation and exact batched inference

| Field | Value |
|---|---|
| Owner | antigravity |
| Reviewer | claude |
| Base branch | `feat/v9` |
| Work branch | `agent/antigravity/T-002-selfplay-scale-research` |
| Status | done (Claude review PASS; merged into feat/v9 as 82ac979) |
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

- 2026-12-07 claude: merged into `feat/v9` with the user's OK (merge `82ac979`).

## Review

### 2026-12-07 · claude · PASS with minors (reviewed `585e98a`)

Checked: the section 3.3 table recomputed by hand (alpha 1.0 → 0.2000, 0.75 → 0.2487, alpha → 0 → 0.4650,
5k→10k / 3k→5k at alpha 1.0 → 0.75); every repository number in section 6 against the committed records
(`R3-S400-ACTOR-1/c1` 1,000 games, 41,505 moves, 594 / 363 / 43, best step 110, objective 0.44501;
`R3-S400-WINDOW-1-draft.md` 1% gate; plan §6.4 52 h / 26 h; `h6_gate.d4_average` B = 8; `h4_policy.py:32` B = 1;
`tests/tb_v3_frozen.sha256` 63 files; fast5 G1 3,201 moves). Sampled sources fetched: KataGo `python/shuffle.py`,
KataGomo `training.md`, LCZero project history, ELF OpenGo full text, the Thinking Machines post (the PyTorch notes
page only returned a redirect stub and is unchecked). KataGomo's three numbers and the LC0 T80 1k/2k/1k/500 sequence
are confirmed.

- **minor** `SELFPLAY-SCALE-1.md` §0, §2.1, §2.2.3, §6.1.2 — "LC0 reuse ratio 4 from T60" and "T60 window up to about
  20 million rows" are cited to `S12`, but the project-history page has no reuse statement and no T60 window size.
  The Q1 conclusion and the epoch-rule argument in §6.1.2 lean on that 4. Fix: give a source that states it, or mark
  both numbers `미확인` and drop them from the conclusion.
- **minor** §2.2.1 — `shuffle.py` defaults are `taper_window_exponent` 1.0 and `expand_window_per_row` 1.0; 0.65 /
  0.675 and 0.4 are the docstring's "reasonable arguments similar to KataGo's main runs". `-no-repeat-files` is not in
  `shuffle.py`. Fix: call them recommended values, and source or drop the `-no-repeat-files` claim.
- **minor** §6.1.1 — "기존 기록에도 그 조짐이 있다": after step 110 the c1 objective moves 0.44501 → 0.44522 and
  `cycle_wmse` at step 197 (0.31384) is better than at step 110 (0.31432); only `replay_wmse` drifts by about 0.1%.
  That is within noise and does not show value overfitting. Fix: say the record cannot show it (no `train_wmse`) and
  keep the gap logging as the recommendation.
- **minor** §6.2.1 and §4.4 — D4 is described as moving `RootPolicy` from B = 1 to B = K on the GPU server, but
  `RootPolicy` runs on the CPU today (`h4_policy.py` `device='cpu'`, `tb_v3_net_v2.py:111`, and
  `selfplay_throughput_s400.py` "policy remains on CPU"). Moving the policy to the GPU is by itself a
  non-bit-identical change, independent of batch size. Fix: state the current devices and list the CPU → GPU move as
  a separate same-move risk.
- **nit** §2.1 / §2.2.4 — ELF OpenGo: the paper gives 16 days of wall clock (superhuman at 9 days), not "2주".
- **nit** §4.2.3 — the Thinking Machines post never says "60%"; it reports 26 s (default) / 55 s (unoptimized
  deterministic) / 42 s (improved attention). Quote those, and label the ~1.6x as derived.

Sent back to antigravity for these six items.

### 2026-12-07 · claude · PASS (follow-up, reviewed `bd21604`)

All six items are fixed: the LC0 T60 reuse ratio and window are now `미확인` (item 10) and out of the Q1 conclusion
and §6.1.2; the KataGo `shuffle.py` defaults (1.0) and recommended values (0.65 / 0.675, 0.4) are separated, and
`-no-repeat-files` is now cited to `python/train.py` (fetched: the option exists, "do not repeat, even when killed
and resumed"); §6.1.1 says the c1 record cannot show overfitting; the current devices (policy CPU B = 1, value GPU
D4 B = 8) and the CPU → GPU move as its own same-move risk are stated; ELF OpenGo 16 days (9 to superhuman); the
Thinking Machines numbers 26 / 55 / 42 s are quoted with ~1.6x marked as derived. `agents_pinned --changed`: both
files `free`; LF. Ready for the user's merge decision.
