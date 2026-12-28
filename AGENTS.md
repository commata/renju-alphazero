# AGENTS.md: shared rules for every coding agent in this repository

This file is the single source of truth for Claude Code, OpenAI Codex and Google Antigravity. Claude Code reads it
through `CLAUDE.md`; Codex and Antigravity read `AGENTS.md` directly. Never copy these rules into another file:
change them here (Claude only, with the user's approval, section 2.12).

## 0. Who you are and what to read first

| Agent | Role | Role file |
|---|---|---|
| Claude Code | lead: contracts, experiment tools, integration | `docs/agents/roles/claude.md` |
| OpenAI Codex | reviewer (when the user picks Codex), tests, tooling | `docs/agents/roles/codex.md` |
| Google Antigravity | reviewer (when the user picks Antigravity), research, result analysis, Korean documents | `docs/agents/roles/antigravity.md` |

Reviews of code and contract drafts go to Antigravity or Codex: the user picks the reviewer for each review (the user's
decision, 2026-12-23). Both use the same review checklist and findings format; the task file records who reviewed.

Before any work: read this file, your role file, `docs/agents/README.md` section 4 (the protocol in short) and the
task file you were given (`docs/agents/tasks/T-*.md`). No task file, or you cannot tell which agent you are:
stop and ask the user.

## 1. Project rules

- Docs and replies are in Korean (the user's language); code, comments and commit messages in English.
- Long offline jobs: any script whose expected run time is an hour or more must print progress to stdout
  (`flush=True`, not stderr: Windows PowerShell `2>&1 | Tee-Object` turns stderr into error records):
  done / total, percent, elapsed and an ETA, about once a minute (`src/hybrid/progress.py`).
  With a process pool, collect results as they complete (`run_chunks`) or wait with a timeout and call
  `Progress.heartbeat`, so one slow task never silences the log; never rely on ordered `pool.map` alone.
- RenjuNet-derived data (rows, caches, models trained on it) stays under `data/` or `runs/` and is never committed.
- Do not edit frozen engine files (`src/analysis/tb_engine_v1.py`, `tb_engine_v2.py`, `tb_v2_value.py`, `vcf_tt_v1.py`,
  `mcts_v8.py`, `e3_arms.py`, `s3_vct2_v1.py`, `puct_v8.py`, `puct_value_v1.py`, `threats.py`;
  `src/hybrid/h6_value_leaf.py`) outside an explicit engine-version step.
- The frozen runtime profile `src/analysis/tb_v2_runtime.py` (TB-V2-Value + fast4) also locks `src/rt30/native/*.c`
  and `src/rt30/fast*.py` by SHA-256: change them only as a new runtime step (same-move equivalence gate first).
- The H7-E4 candidate `src/analysis/tb_v2_value_e4.py` locks `src/analysis/e4_attack.py`, `vct2_attack.py` and
  `selective_vct.py` by SHA-256 (`ATTACK_SOURCES`), and `src/analysis/e4_reference.py` is the arena's frozen event
  detector once its DEV check passes: do not edit them until the seed 8441 / 8442 arena has given ADOPT / REJECT.
  For E4-v2 the detector is frozen at its `'4m'` budget (`docs/h7/h7_e4v2_reference_4m.json`).
- `scripts/check_track_b_frozen.py` checks the frozen engines (code manifests, engine hashes, runtime sources and
  binding, policy / value checkpoints, TB-V3 identity and promotion): run it before benchmark, web or self-play work.
  Canonical runs go through `analysis.canonical.make_canonical_agent` (the E4 tools keep `track_b_guard`'s TB-V2 factory).
- The H7-E4-v2 candidate `src/analysis/tb_v2_value_e4v2.py` locks `src/analysis/e4v2_attack.py` (with the E4 attack
  files above) and the code manifest by SHA-256. Its arena verdict is ADOPT: it is frozen for good as part of TB-V3.
- TB-V3 Resolve (`src/analysis/tb_v3.py`, `tb_v3_runtime.py`) puts the SHA-256 of its code manifest
  `tests/tb_v3_frozen.sha256` (every file of its factory's import closure, including `track_b_guard.py`) in its engine
  hash, and `tb_v3.py` in its runtime hash: do not edit any of them, or `tests/track_b_frozen.sha256`, outside a new
  engine-version step (`check_track_b_frozen.py --write-manifest tb-v3` only there). `src/analysis/canonical.py` is the
  one place that says which engine is the canonical; TB-V3 becomes it only after its promotion replay
  (`docs/h7/tb_v3_promotion.json`, PROMOTION_PASS). Versioned factories (`make_tb_v2_agent`, `make_tb_v3_agent`) never
  change meaning.
- Exact runtime speed-ups of TB-V3 keep its engine hash and get their own runtime identity: fast5
  (`src/analysis/tb_v3_fast5.py`, `src/rt30/fast5.py`, `src/rt30/vcfcore/`) locks its sources by SHA-256
  (`FAST5_SOURCES`; the native VCF core includes the frozen `rt30/native/forbidden.c`). It passed G0 / G1 / G2
  (`docs/h7/tb_v3_fast5_*.json`) and is the canonical runtime (`canonical.CANONICAL_RUNTIME = 'fast5'`;
  `canonical.check_fast5_evidence`, run by the checker, re-checks those records against the checkout). Never edit the
  fast5 files or `tb_v3.py`: their SHA-256 is in the runtime hash the evidence was measured on. fast4 stays the
  rollback. CPU use of fast5 needs its own certification (seeds 8451 / 8452); a fast4 one does not carry over.
  Build it with `python -m rt30.vcfcore.build --if-stale` (in `src/`); `rt30/native/build.py` stays untouched.
- fast6 (`V9-FAST6-1`: fast5 plus lazy leaf expansion and a C candidate generator) is an exact speed-up of TB-V3 with
  its own runtime identity (`src/analysis/tb_v3_fast6.py`). Its runtime hash locks `FAST6_SOURCES`
  (`src/analysis/puct_value_lazy.py`, `src/rt30/fast6.py`, `src/rt30/treecore/`, and the frozen `rt30/native/forbidden.c`)
  and `tb_v3_fast6.py` itself: once the gate tools are approved, never edit them outside a new runtime step. Its
  certification is only the committed G0-b / G0-c / G1 / G2 records under `docs/h7r/v9/V9-FAST6-1/`, checked by
  `src/analysis/tb_v3_fast6_evidence.py` (outside the hash; edit it only with the contract). Until all four pass it
  is uncertified. Once certified it is for self-play and training experiments only, and a new training contract names
  `fast6` explicitly: it is not in `canonical.RUNTIMES`, and the web, benchmarks and `analysis.canonical` keep fast5.
  Each runtime runs in its own process; `rt30.fast6.frozen_bindings()` must hold in every fast5 process. Build the
  tree core with `python -m rt30.treecore.build --if-stale` (in `src/`). CPU, SER5 and V9-D1 use need their own steps.
- V9-D1 (TB-V3 plus the D package, measured STRONGER by `V9-D-ARENA-1` and CONFIRMED by `V9-D-CONFIRM-1`) is a
  frozen engine version, not the canonical (`CANONICAL = False`: the web, benchmarks and `analysis.canonical` keep
  TB-V3). Do not edit `src/analysis/v9_d1.py`, `v9_relevance.py`, `v9_d1_frozen.py`, `v9_d1_runtime.py` or
  `tests/v9_d1_frozen.sha256` outside a new engine-version step (`check_track_b_frozen.py --write-manifest v9-d1`
  only there). The frozen engine is built only by `analysis.v9_d1_runtime.make_v9_d1_frozen_agent`, which checks
  identity, the canonical models and the fast5 runtime; it is certified at S400 with a CUDA value and refuses other
  budgets or devices unless called with `allow_uncertified=True` (marked uncertified on the agent). Its same-move
  replay record is `docs/h7r/v9/V9-D1-FREEZE/replay.json` (`docs/h7r/v9/V9-D1-FREEZE-draft.md`).
- H7-c candidate models run only through `analysis.tb_v3_net.make_tb_v3_net_agent` (the frozen TB-V3 engine and fast5
  runtime, models recorded by SHA-256, never canonical). Only `scripts/h7c_*` tools may use it: the web, benchmarks and
  `analysis.canonical` keep the frozen H3 policy / H6 value until a separate promotion step. `LEARN-SCALE-1` tools
  (`scripts/learn_scale.py`) may also use it, through `h7c_budget.make_budget_agent` (the fast5 sides of its
  re-certification).
- fast6 is certified only with the canonical models (`tb_v3.MODELS`, value `a0fcccc4…`). Running fast6 with any other
  value checkpoint needs a same-move re-certification of that model inside the contract (fast5 vs fast6, as
  `LEARN-SCALE-1` R1–R3). Candidate models run on fast6 only through `analysis.tb_v3_fast6_net` (`make_recert_agent`
  for the re-certification stages, `make_agent` for models whose re-certification passed), and only `learn_scale`
  tools may use it; it is never canonical.
- Value checkpoints with a wider value head than `tb_v3_net.ARCHITECTURE` (1 x 64; that lock stays) run only through
  `analysis.tb_v3_head_net` (`VALUE-HEAD-1`: heads 8 x 128 and 16 x 128 on the frozen H3 trunk, fast5 or fast6, R1 / R3
  re-certified in the contract). Only `value_head` tools (`scripts/value_head.py`, and `scripts/value_head_confirm.py`
  for `VALUE-HEAD-CONFIRM-1`) may use it; it is never canonical.
- Big-network pairs (BIGNET-B0-1 N3 128 x 10 policy with its own value head, or H3 with an 8 x 128 head) run only
  through `analysis.tb_v3_bignet` (`BIGNET-B2-1`: the frozen TB-V3 engine at S50-S1200, fast5 or fast6, the value trunk
  bit-equal to its paired policy; fast6 only with its (models, runtime, budget) key from an R1 pass). Only `bignet_*`
  tools may use it; it is never canonical, and the web, benchmarks and `analysis.canonical` are unchanged.
- The BIGNET-B3-1 arena runs the big network (N3 + B1 b) and H3 + C5 only through `analysis.tb_v3_bignet_b3` (the
  B2 factory's checks and key with budgets S400-S1800; an arena side on fast6 only with its key from the B2 /
  LEARN-SCALE-1 R1 records or the contract's own R1). Only `bignet_b3` tools may use it; it is never canonical, and
  the web, benchmarks and `analysis.canonical` are unchanged.
- The BIGNET-B4-1 self-play generation runs champion B (N3 + B1 b) and its candidates V (new value) and PV (new
  policy + V's value) only through `analysis.tb_v3_bignet_b4` (S400 on fast5, fast6 or fast7g; the role table checks
  every model's lineage; fast6 only with the B2 key or the contract's R1, fast7g only after the contract's g7 / R1).
  Only `bignet_b4` tools may use it; it is never canonical, and the web, benchmarks and `analysis.canonical` are
  unchanged.
- The BIGNET-VR-1 arenas run champion B (N3 + B1 b) and VW (N3 + the BIGNET-DIAG-1 VW value) only through
  `analysis.tb_v3_bignet_vr` (S400 on fast5 or fast7g; it imports the B4 factory and checks VW by B4's `v` role rules;
  champion B on fast7g with the BIGNET-B4-1 g7 key, VW on fast7g only after the contract's r1). Only `bignet_vr` tools
  may use it; it is never canonical, and the web, benchmarks and `analysis.canonical` are unchanged.
- fast6g (`V9-LITEV-1`: fast6 plus a CUDA Graph of the frozen value leaf, `rt30.value_graph.GraphValueLeaf`) is an
  exact speed-up of TB-V3 with its own runtime identity (`src/analysis/tb_v3_fast6g.py`). Its runtime hash locks
  `FAST6G_SOURCES` (`src/rt30/value_graph.py`), `tb_v3_fast6g.py` and the fast6 runtime: never edit them outside a new
  runtime step. It is certified (G0 / G1 / G2 under `docs/h7r/v9/V9-LITEV-1/`, checked by
  `src/analysis/tb_v3_fast6g_evidence.py`, outside the hash) and adopted (`adoption.json`, SPEED_PASS 1.438) only on the
  pinned CUDA environment (`value_graph.PINNED_ENVIRONMENT`: GPU, driver, torch, CUDA, cuDNN, TF32 and determinism
  settings); a change of any of them needs a new environment pin and G0 / G1 / G2 again. Never set torch flags in a
  fast6g process. It is for self-play and training experiments only, with the canonical models: production code uses
  `tb_v3_fast6g.make_agent` (S400; it refuses other models), the gate tool `make_gate_agent`; a training contract names
  `fast6g` explicitly. Any other value checkpoint on fast6g needs its own factory and a same-move re-certification
  inside that contract (fast6 vs fast6g, as `tb_v3_fast6_net` and `LEARN-SCALE-1` R1–R3 for fast6). It is not in
  `canonical.RUNTIMES`; the web, benchmarks and `analysis.canonical` keep fast5.
- fast7 / fast7g (`V9-FAST7-1`: fast6 plus six exact C solver parts, `src/rt30/solvercore/`; fast7g adds the fast6g
  `GraphValueLeaf` unchanged) are exact speed-ups of TB-V3 with their own runtime identities
  (`src/analysis/tb_v3_fast7.py`, `tb_v3_fast7g.py`). Their runtime hashes lock `FAST7_SOURCES` (`src/rt30/fast7.py`,
  `src/rt30/solvercore/`, the frozen `rt30/native/forbidden.c`), `FAST7G_SOURCES` and both module files: never edit
  them outside a new runtime step. fast7g is certified and adopted (six gate records and `adoption.json` under
  `docs/h7r/v9/V9-FAST7-1/`, SPEED_PASS 1.770 over fast6g, checked by `src/analysis/tb_v3_fast7_evidence.py`, outside
  the hashes) on fast6g's pinned CUDA environment, with the canonical models only; production code uses
  `tb_v3_fast7g.make_agent` (S400). fast7 alone has only gate entries (its production use needs its own G1 / G2
  contract). Neither is in `canonical.RUNTIMES`; a training contract names `fast7g` explicitly, and any other value
  checkpoint needs its own factory and a same-move re-certification in that contract. Build the solver core with
  `python -m rt30.solvercore.build --if-stale` (in `src/`).
- Branches: `feat/h6-value` is frozen (H6, TB-V3, fast5 and its evidence); H7-c training is on `feat/h7-c1`; v9
  development (stage 1 on: `V9-OBSERVE-1`, `R3-S400-POLICY-GATE-1`, later v9 engine steps, `LEARN-SCALE-1`) is on
  `feat/v9`, branched from the training line at `fdb6d12`. It may take `feat/h7-c1` by merge; never merge the web line
  (`feat/Web_SER5*`) into it or it into the web line. Contract tools keep the experiment SHA honest: a change to a
  pinned source after approval needs a recorded re-approval for the new SHA (see `docs/h7r/v9/V9-OBSERVE-1-draft.md`).

## 2. Multi-agent protocol

### 2.1 Workspaces (WSL)

- `~/renju-h6` (WSL Ubuntu, user `tack`) is the **main checkout**: the user and the experiment runners use it, and
  it holds `runs/` (data, models, experiment outputs) and `.venv`. Agents never edit, check out or commit there.
- Each agent works in its own git worktree (Orca creates one per agent) **on the WSL ext4 file system**
  (e.g. `~/renju-wt/<agent>`), never under `/mnt/c` or through `\\wsl$`, and runs git, Python and its CLI inside
  WSL. Never use a Windows-side git or editor on these files.
- Line endings are LF (`.gitattributes`): the frozen SHA-256 locks hash raw bytes, so one CRLF file breaks them.
  `git config core.autocrlf` must be unset, `false` or `input`.
- Shared read-only: `~/renju-h6/runs` (read by absolute path; never write into it) and `~/renju-h6/.venv`
  (`source ~/renju-h6/.venv/bin/activate`). Your own outputs go to `<your worktree>/runs/agents/<agent>/`
  (git-ignored). Build the native core in your worktree: `(cd src && python -m rt30.vcfcore.build --if-stale)`.

### 2.2 Active runs come first

Before any push to a shared branch, any GPU use, or any CPU job longer than a few minutes (a full test suite, a
benchmark), check on the desktop:

```bash
pgrep -af 'v9_d_arena|v9_d_confirm|_run\.sh|v9_observe|v9_d0|h7r_|h7c_|run_mcts_v8_benchmark|selfplay_cprofile|selfplay_throughput' || echo idle
```

If anything runs: no push to `feat/*` branches (the runner pushes its records and stops when the branch moved),
no GPU, and keep CPU use light (one test file at a time). Wait, or work on files only.

### 2.3 Branches

- Each task names a **base branch**. Work on `agent/<claude|codex|antigravity>/<task-id>-<slug>` created from it,
  and push only that branch.
- Never push to `feat/v9`, `feat/h7-c1`, `feat/h6-value` or `feat/Web_SER5*`. Only Claude merges an agent branch
  into its base, after a review PASS by the reviewer the user picked (Antigravity or Codex) and the
  user's OK, and never while a run is active (2.2).
- Never merge the web line (`feat/Web_SER5*`) with `feat/v9`, either way (section 1).

### 2.4 Tasks

- One file per task: `docs/agents/tasks/T-<NNN>-<slug>.md` (template `TEMPLATE.md`). It names the owner, base
  branch, write scope (the files the owner may change), forbidden files, done criteria and reviewer.
- Change only files inside your task's write scope. If something outside it must change, write it under "Log" and
  stop; the user or Claude opens a new task.
- The owner edits the task body. Others only append to "Log" or "Review" (date, agent, text).
- Tasks are created by the user or Claude. A task changes its owner only with the user's OK.

### 2.5 Pinned and frozen files

- Before editing any file run `python scripts/agents_pinned.py <paths>` (or `--changed <base>` before a commit).
- `PINNED` (frozen manifests, experiment contracts, engine SHA tables, the frozen-file rules of section 1): do not
  edit unless the task file says so with the user's recorded approval (an engine-version step or a contract
  re-approval). This includes contracts of finished experiments: their records must stay re-verifiable.
- Contracts (`*contract*.json`), approval and re-approval records, `src/analysis/canonical.py` and frozen manifests
  are changed by Claude only, with the user's approval.

### 2.6 Experiments

- Only the user approves a contract. No agent runs a contract stage, writes stage records
  (`docs/h7r/**/<stage>.json`) or edits `stage-logs/`. The user runs the runners in the main checkout.
- A source pinned by an approved contract changes only with a new experiment SHA and a recorded re-approval.

### 2.7 Data

RenjuNet-derived data (rows, caches, models trained on it) stays under `data/` or `runs/` and is never committed.
Commit aggregates only (counts, rates, SHA-256 of inputs).

### 2.8 Commits

- English, imperative subject, a body that says why. One logical change per commit.
- Add the trailer `Agent: <claude|codex|antigravity>`. No model identifiers, secrets or personal data.
- Run `python scripts/agents_pinned.py --changed <base>` before committing; a PINNED line outside your task's
  approval means: do not commit.

### 2.9 Language

Documents and replies to the user in Korean; code, comments, commit messages and these agent files in English.

### 2.10 Verification

- Run the tests of what you touched (`python -m pytest -q tests/test_<module>.py`) and
  `ruff check --select E,F --line-length 120 <files>`. Report the command and its result; never claim a pass you
  did not run.
- Tests that need models or the GPU run only on the desktop with no active run (2.2).

### 2.11 Handoff and review

- When you stop, update your task file: status, files and commits, how you verified, open questions.
- Review findings use: severity (`blocker` / `major` / `minor` / `nit`), `file:line`, the failure scenario
  (concrete input or state, wrong result), and a suggested fix or failing test.
- Never revert or rewrite another agent's commit. Disagreements go into the task file with both positions; the user
  decides.

### 2.12 Changing these rules

Only Claude edits `AGENTS.md`, `CLAUDE.md`, `.agents/rules/*` and `docs/agents/roles/*`, and only with the user's
OK. Other agents propose changes in their task file.
