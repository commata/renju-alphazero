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
