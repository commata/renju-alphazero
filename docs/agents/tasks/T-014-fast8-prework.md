# T-014: fast8 pre-work (thread-safety audit, pre-benchmarks, 8a skeleton)

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (code) / user |
| Base branch | `feat/v9` |
| Work branch | `claude/project-thread-h9rlsj` (session branch; same role as `agent/claude/T-014-fast8-prework`) |
| Status | in progress |
| Created | 2026-12-14 by claude (user request in the fast8 project thread: "진행해") |

## Goal

Everything of the fast8 design (`docs/h7r/v9/V9-FAST8-PLAN.md` v3) that can be built and tested in the cloud
without the desktop: the engine thread-safety audit (plan §10 item 2), the pre-benchmark scripts (plan §7: bench 4,
1, 2) and the 8a skeleton (inference server in reference mode, policy / value proxies, a fast8 S400 factory,
verification-only instrumentation), with CPU unit tests. Nothing here is a runtime step or a contract: no runtime
identity, no certification, no desktop run.

## Write scope

- `src/infer/**` (new package: protocol, server, proxies, factory)
- `scripts/fast8_bench.py` (new)
- `tests/test_fast8_infer.py`, `tests/test_fast8_bench.py` (new)
- `docs/h7r/v9/V9-FAST8-PLAN.md`
- this task file

## Forbidden

- Everything PINNED: frozen engine files, fast4 / fast5 / fast6 sources, `src/analysis/tb_v3*.py`,
  `src/rt30/fast*.py`, `src/hybrid/h4_policy.py`, `src/hybrid/h6_value_leaf.py`, `track_b_guard.py`, contracts.
- Any GPU use, benchmark run or desktop job while LEARN-SCALE-1 runs (AGENTS.md 2.2).
- Merging into `feat/v9` (only after LEARN-SCALE-1, a Codex PASS and the user's OK).

## Done criteria

- [ ] Audit result recorded (plan §3.2 and this Log): shared mutable state across games in one process, Python
      and C, with file:line evidence.
- [ ] `scripts/fast8_bench.py` with `slot` (bench 4), `throughput` (bench 1) and `ipc` (bench 2), real checkpoints
      by path, D4 value and masked softmax included, CPU smoke tests.
- [ ] `src/infer/` reference-mode server and proxies; unit tests show proxy output == direct call output, bit for
      bit, on CPU stand-in models (policy dict, value float, call counters, per-game cache).
- [ ] Fast8 S400 factory that checks 400 / 800 and the models the server reports.
- [ ] `ruff check --select E,F --line-length 120` and the new tests pass; `agents_pinned.py --changed` clean.
- [ ] Codex code review requested with the commit range.

## Context

- `docs/h7r/v9/V9-FAST8-PLAN.md` v3 (Codex PASS with minors at `a054fa1`, v3 `92196ad`).
- `src/analysis/tb_v3_fast6_net.py` (factory pattern), `src/hybrid/h4_policy.py`, `src/hybrid/h6_value_leaf.py`,
  `src/hybrid/h6_gate.py::d4_average`, `src/model/masking.py`.

## Log

- 2026-12-14 claude: task opened. Audit done (see below).
- 2026-12-14 claude: 8a skeleton and pre-benchmarks.
  - `src/infer/protocol.py` (wire format, 0/1 planes as 1350 bytes, `ServerError` / `ServerLost`),
    `src/infer/server.py` (`ReferenceBackend`: the exact `policy_probabilities` / `ValueLeaf` computation from the
    planes, one request at a time; `Server`: one Listener, one connection per game thread, errors as replies),
    `src/infer/proxy.py` (`Channel` with request ids, reply check, timeout -> `ServerLost`; `PolicyProxy`,
    `ValueProxy` with `ValueLeaf`'s per-game cache and counters; `trace` and `Traced` for the 8a comparison),
    `src/infer/factory.py` (server-side `load_reference_backend` with `tb_v3_net.check_models`; client-side
    `make_agent`: `tb_v3_fast6_net._build`'s engine checks, the server identity and allowed value SHA, S400
    `MCTSV8Agent` + E4-v2, `check_budget` 400 / 800).
  - `scripts/fast8_bench.py`: `slot` (bench 4, policy final output after `masked_softmax` on the real row only,
    D4 value 8 rows per request), `throughput` (bench 1, eager / CUDA Graphs, real or random 64x4 / 128x10),
    `ipc` (bench 2, echo backend through the real server and channels).
  - Verification (cloud, CPU, torch 2.14.0 installed in the container):
    `PYTHONPATH=src:. python -m pytest -q tests/test_fast8_infer.py` -> 9 passed (bit-exact policy dicts and value
    floats vs the real `RootPolicy.__call__` / `ValueLeaf.__call__` on random-weight networks, cache counters,
    4 concurrent game threads, failure paths, factory budget and identity checks, and one S400 engine move on
    proxies equal to the move on the in-process callables with an identical call trace);
    `tests/test_fast8_bench.py` -> 4 passed; `ruff check --select E,F --line-length 120` on all new files clean;
    `agents_pinned.py`: all new files free.
  - CPU smoke of bench 4 (random weights, batch 8 / value 2 requests): all three gates held on the CPU, and the
    batched result differed from batch 1 by up to 1.1e-6 (policy) and 1.9e-7 (value): batch size changes the bits
    even on the CPU, as T-002 section 4 expects. The GPU answer is the desktop run.

### Thread-safety audit (plan §10 item 2), 2026-12-14

Scope: the import closure the fast6 S400 agent runs (`analysis`, `rt30`, `search`, `renju`, `hybrid`, `model`),
statically. Method: AST scan for module-level mutable containers mutated inside functions, `global` statements,
class-level mutable attributes, module-level object instances, `functools` caches and calls on the `random` module;
`grep` of the C sources for non-const statics and heap state that outlives a call.

- Python, module-level mutable state mutated at run time: only process-setup or tool caches, none on the per-move
  path: `analysis/tb_v3_fast6_net.py:37,65,67` (`_EVIDENCE`, `_MODELS`: loaded once; fast8 replaces `_MODELS`
  with the server), `analysis/v9_d1.py:321,323`, `analysis/v9_d1_runtime.py:102` (V9-D1 model cache, not used by
  fast6 S400), `rt30/fast6.py:183` (`_V9_D1_SAVED`, install time), `hybrid/h6_fast.py:42` (`global
  _installed_mode`, install time). Runtime installs rebind module attributes once per process before any game
  starts; fast8 must keep that order (install, then start game threads).
- `random`: every `random.choice` on the move path is a local `Random` instance (`analysis/mcts_v8.py:703`,
  `search/mcts_v321.py:487`: `random = random or Random()`), owned by the search call or the agent. The old engines
  in `search/mcts*.py` that do the same are not on the fast6 path.
- Class-level mutable attributes: all are dataclass `field(default_factory=...)` (per instance), e.g.
  `analysis/threats.py:98-99` (`ThreatSolver._vcf_cache`, `_after_cache`), `analysis/mcts_v8.py:218-224`.
  Solvers are built per call (`analysis/selective_vct.py:148`, `_BudgetedSolver` in `mcts_v8`).
- `functools.lru_cache`: only `search/mcts_v3.py:23` (pure geometry of a cell, not on the fast6 path; safe anyway).
- C: `rt30/vcfcore/vcf_core.c:29-33` (`WINDOW`, `N_WINDOWS`, `CELL_WINDOWS`, `ZOBRIST`) and
  `rt30/native/forbidden.c:23-25` (`LINE*`) are tables written once at module init; the VCF transposition table and
  search state are allocated per call (`vcf_core.c:209,230,365`). `vcf_core.c:421` `static Board g` is inside
  `probe()` (a diagnostic, not on the move path). `tree_core.c` statics are `const`. No C function releases the GIL,
  so no two threads are inside native code of one process at once.
- Result: **no cross-game mutable state found on the fast6 S400 move path.** Game threads in one worker process are
  safe by inspection, provided (1) each game has its own agent object and its own policy / value proxy, and (2) the
  runtime install happens before the threads start. This is a static audit; the 8a gate's K = 1 vs K = max run is
  the dynamic check (plan §6.1).
- Side finding for 8b (not 8a): the value checkpoint is a value head on the frozen H3 trunk (`tb_v3_net.py:85-87`
  checks `trunk_frozen`), so policy and value share the trunk weights. A server that evaluates the value's identity
  symmetry row could also produce the policy logits of that position. Recorded as an 8b candidate in the plan.

- 2026-12-14 claude: fixes after the Codex code review (BLOCK at `44539f4`, user-forwarded).
  - M1 NumPy: `protocol.planes_to_bytes` copies the uint8 tensor with `ctypes.string_at` (about 4 us, NumPy-free);
    `bytes_to_planes` already used `torch.frombuffer`. Verified with NumPy uninstalled in the container.
  - M2 identity: `factory.check_identity(identity, expected=, allowed=, device=)` requires all four model SHA-256
    (`tb_v3_net.model_identity` keys) to equal the caller's expected set, the value model allowed, the value device
    and the server mode; `make_agent` takes `expected_models` and `device` (default `cuda`). Tests cover each
    missing / wrong field.
  - M3 slot bench: positive-argument checks (`--positions`, `--trials` >= 1, batches >= 2), per-gate comparison
    counts that must reach the required number (else `BenchError`, no file), `evidence: smoke|desktop`, and
    `--graphs` runs every gate through the captured CUDA Graph path too.
  - M4 ipc bench: thread exceptions reach the main thread, answered requests must equal K x requests, channels
    close in `finally`, server thread / process must stop; any failure raises `BenchError` and writes nothing
    (test injects a `ServerLost` into one thread).
  - m1: the sender checks 0 / 1 itself (2, 0.5, -1 refused). m2: throughput records `forward` and `request`
    levels (policy rows + per-row `masked_softmax`; value requests with D4 expansion and mean). m3: ipc runs the
    echo server as a thread and as a separate (spawned) process.
  - Plan: 8a gate needs real fast6 install + independent agents + concurrent games (6.1); value-to-policy 8b
    candidate conditions (3.5); identity rule (3.8); bench notes (7).
  - Verification: `PYTHONPATH=src:. python -m pytest -q tests/test_fast8_infer.py tests/test_fast8_bench.py` ->
    17 passed with NumPy uninstalled (11 + 6); ruff E,F at 120 clean; `agents_pinned.py --changed` clean.
- 2026-12-14 claude: re-review minors (codex, PASS with minors at `e486279`):
  - m1: throughput splits `compute` (network on a device-resident input) from `forward_transfer` (copy in,
    network, copy out); `Runner.run` makes exactly one device-to-host copy in eager and graph mode (the graph's
    extra `.clone()` is gone).
  - m2: ipc threads connect and send one warm-up request of each kind, then meet at a barrier; timing starts
    after it and set-up is recorded as `init_seconds`. A failure before the barrier aborts it (test covers a
    failure in the warm-up and one in the timed part).
  - Verification: `PYTHONPATH=src:. python -m pytest -q tests/test_fast8_bench.py` -> 6 passed (2 subtests),
    NumPy absent; ruff E,F at 120 clean. `test_fast8_infer.py` untouched (17-test pass at `e486279` stands).

## Review

- 2026-12-14 codex (user-forwarded): BLOCK at `44539f4`, major 4 / minor 3 (NumPy dependency, partial model
  identity, slot bench passing without comparisons, ipc bench hiding failed threads; sender 0/1 check, throughput
  levels, separate-process server). Mask restoration from the legal plane and the static audit confirmed.
- 2026-12-14 codex (user-forwarded): PASS with minors at `e486279` (17 tests, no NumPy). Minors: forward timing
  includes transfers and the graph path copied twice; ipc timing included connection and first-request set-up.
