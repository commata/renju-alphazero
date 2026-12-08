# T-006: V9-D1 engine-version freeze

| Field | Value |
|---|---|
| Owner | claude |
| Reviewer | codex (implementation; Antigravity if Codex has no quota) / user (draft approval, F1 run, merge) |
| Base branch | `feat/v9` |
| Work branch | `agent/claude/T-006-v9-d1-freeze` |
| Status | done: merged into `feat/v9` with the user's OK (2026-12-08) |
| Created | 2026-12-08 by claude (user decision after `V9-D-CONFIRM-1` `CONFIRMED`; Antigravity proposal and review) |

## Goal

V9-D1 exactly as the two contracts measured it becomes a frozen engine version: a versioned factory that only builds
it with the canonical models inside its certified scope (S400, CUDA, fast5), an identity that covers every file of its
import closure (including the lazily imported `e3_arms.py`, which no hash covers today), a runtime hash for later
runtime steps, rules that protect it, and a same-move replay (F1) proving the frozen factory plays the arena's moves.

## Write scope (after the draft is approved)

- `src/analysis/v9_d1_frozen.py`, `src/analysis/v9_d1_runtime.py` (new)
- `tests/v9_d1_frozen.sha256` (new; written only by `check_track_b_frozen.py --write-manifest v9-d1`)
- `scripts/v9_d1_freeze_replay.py`, `tests/test_v9_d1_frozen.py` (new; the replay tests live in this one file)
- `scripts/check_track_b_frozen.py`, `scripts/agents_pinned.py` (V9-D1 items only)
- `AGENTS.md` section 1 (one paragraph, the user's approval of the draft)
- `docs/h7r/v9/V9-D1-FREEZE-draft.md`, this task file
- `docs/h7r/v9/V9-D1-FREEZE/replay.json` is written by the user's F1 run only

## Forbidden

- `src/analysis/v9_d1.py`, `src/analysis/v9_relevance.py` (pinned by finished contracts), every other PINNED file,
  `src/analysis/canonical.py`, `tests/tb_v3_frozen.sha256`, `tests/track_b_frozen.sha256`.
- Any engine behaviour change, new tactic or speed-up; the web line; self-play.
- Running F1 or any GPU job (the user runs F1 in the main checkout).

## Done criteria

- [x] The user approved the draft (decisions ①–⑥ in its section 10).
- [x] Sections 2–5 implemented; CPU tests and ruff pass; the finished contracts' experiment SHAs are unchanged.
- [x] Codex (or Antigravity) review PASS (third review, `bbe25dd`, recorded in `24ebf56`).
- [x] F1 `F1_PASS` recorded by the user's run; `check_track_b_frozen.py` all PASS including `v9-d1 replay`.
- [x] Merged into `feat/v9` with the user's OK and no active run.

## Context

- `docs/h7r/v9/V9-D1-FREEZE-draft.md` (this step), `docs/h7r/v9/V9-D-CONFIRM-1-result.md`,
  `docs/h7r/v9/V9-D-CONFIRM-1-draft.md` section 11.
- The TB-V3 pattern: `src/analysis/tb_v3.py`, `src/analysis/tb_v3_runtime.py`, `scripts/check_track_b_frozen.py`.

## Log

- 2026-12-08 claude: draft written after Antigravity's proposal (new files only, manifest, checker, rules), Claude's
  five additions (e3_arms coverage gap: `v9_d1.py:193` imports it inside a function and no engine hash or manifest
  holds it; canonical-models-only factory; certified scope S400 + CUDA + fast5; a V9-D1 runtime hash for later
  runtime steps; a 20-game same-move replay F1), Antigravity's two additions (also `tb_v3_net`, `tb_v3_fast5`,
  `rt30.fast5` as lazily imported entries plus an AST test for missed lazy imports; out-of-scope calls refused by
  default, `allow_uncertified=True` to opt in) and the user's decisions ①–④. Waiting for the user's approval.
- 2026-12-08 claude: the user forwarded Antigravity's recommendation ("approve and proceed with the decisions as
  listed, freeze first") as their decision: draft approved with ①–⑥ and the AGENTS.md paragraph. The PINNED files
  this step writes (`v9_d1_frozen.py`, `v9_d1_runtime.py`, `tests/v9_d1_frozen.sha256`) are the new files of this
  approved engine-version step; no other PINNED file is touched.
- 2026-12-08 claude: implemented on `agent/claude/T-006-v9-d1-freeze` (draft §11 has the hashes):
  - `src/analysis/v9_d1_frozen.py`: constants, `freeze_hash`, `check_adoption` (both contracts and judges by
    SHA-256, each judge's `contract_file_sha256` and verdict, each contract's tested engine hash),
    `check_identity` (freeze hash, `v9_d1` identity and engine hash, `tb_v3.check_identity`, models,
    `v9_d1.check_config`, adoption, manifest SHA and every manifest file).
  - `src/analysis/v9_d1_runtime.py`: `runtime_hash(device)`, `certification`, `check_runtime`,
    `make_v9_d1_frozen_agent` (identity, models via `v9_d1._loaded` + `tb_v3_net.check_models`, runtime,
    certification, `v9_d1.assemble`).
  - `tests/v9_d1_frozen.sha256` (73 files) by `--write-manifest v9-d1`; `scripts/check_track_b_frozen.py`
    (`ENTRY_V9_D1`, closure with fast5 installed, `v9-d1 code / identity / runtime / replay`);
    `scripts/agents_pinned.py` (two rule patterns); `AGENTS.md` section 1 paragraph.
  - `scripts/v9_d1_freeze_replay.py` (F1) and `tests/test_v9_d1_frozen.py` (37 tests).
  - Verified in the container with CPU torch and the native builds:
    `python -m pytest -q tests/test_v9_d1_frozen.py` 37 passed; `tests/test_v9_d1.py` 11 passed;
    `tests/test_v9_d_confirm.py` 32 passed, 1 skipped; `tests/test_agents_pinned.py` 3 passed;
    `tests/test_v9_d_arena.py tests/test_tb_v3.py` 23 passed, 1 failed (`test_seed_registry_is_sound`: the arena's
    seeds 202612061 / 202612062 are now in its own committed records; it fails the same way on `feat/v9` without
    this change, so it is not from this task); `python scripts/check_track_b_frozen.py --no-models` all PASS,
    `v9-d1 replay` pending; both finished contracts load with their source checks (`V9-D-CONFIRM-1` experiment SHA
    `8b0ad00d…` unchanged); `ruff check --select E,F --line-length 120` clean on the new files (the checker keeps
    its two older long lines).
  - Not verified here: the model checks and F1 (desktop, GPU), and the closure on the desktop's Python.
  - Least sure of: (1) F1 replays V9-D1 alone, without the TB-V3 opponent in the same process, so the H6
    `ValueLeaf` cache starts empty per process instead of warm; the moves stay equal only if CUDA batch-1 inference
    is deterministic for the same input, which F1 is meant to show. (2) The AST lazy-import scan resolves only
    `src/` modules by file path; a dynamic `importlib.import_module(name)` would be missed. (3) Whether the
    desktop's closure equals the container's 73 files.
- 2026-12-08 claude: Codex review BLOCK (3 major, 2 minor) reported by the user. The review commit `e25eee7` with
  its three regression tests is local to Codex's worktree (not pushed), so the minors are not read yet. The three
  majors, each confirmed in the code and fixed:
  - `v9_d1_runtime.py`: `v9_d1._loaded` caches by path and `RootPolicy` keeps no SHA-256, so a candidate policy
    loaded earlier from the same path was reused after the canonical file came back and passed the check. The
    factory now uses its own `load_models`: the four SHA-256 must be canonical before and after a fresh load and on
    every reuse, and its cache only ever holds models loaded from canonical files (`v9_d1._loaded` is not called).
  - `v9_d1_freeze_replay.py`: the confirm judge pins no arena record, so a replaced stage record + JSONL pair was
    accepted. The four input files are now pinned by SHA-256 (`INPUTS`), and each record must be of the adopted
    `V9-D-CONFIRM-1` contract file.
  - `check_track_b_frozen.py`: the replay check trusted the verdict. It now calls the tool's `check_record`, which
    re-checks every condition from the record (20 games with per-game rows equal to the sample keys, no mismatch in
    the count, the list or any game, move totals, certification, pinned inputs, tool SHA-256, runtime, clean tree).
  - Draft §4: how to tell a wiring mistake from CUDA value nondeterminism if F1 fails (Codex's cache-history note);
    the verdict stays F1_FAIL either way.
  - Regenerated: manifest `02e87dc8…`, freeze `ce528667…`, V9-D1 CUDA runtime `39970e76…`.
  - Verified: `python -m pytest -q tests/test_v9_d1_frozen.py` 42 passed (5 new: one or two per major);
    `python scripts/check_track_b_frozen.py --no-models` all PASS, `v9-d1 replay` pending; ruff clean on the new
    files (the checker's two older E501).
- 2026-12-08 antigravity: the user assigned the F1 tool and remaining Codex re-review fixes (branch
  `agent/antigravity/T-006-f1-fix` from `17cad72`); task Owner remains `claude`.
- 2026-12-08 antigravity: merged `origin/agent/codex/T-006-rereview` (`cd46335`) and `origin/agent/codex/T-006-review`
  (`e25eee7`) in `e092ecf` (all 5 Codex regression tests and both review entries preserved), then fixed all four
  re-review findings (A–D) without changing any constants in `v9_d1_frozen.py` or touching `tests/v9_d1_frozen.sha256`
  or `v9_d1_runtime.py`:
  - A (`scripts/v9_d1_freeze_replay.py`): `load_stage` reads each stage record JSON and arena JSONL once into bytes,
    verifies SHA-256 against `INPUTS`, parses from the same byte buffer, and carries `env_digest` so `run()` never
    re-reads the stage JSON from disk.
  - B (`scripts/v9_d1_freeze_replay.py`): pinned `SAMPLE` from the SHA-verified shared JSONLs (`arena-a` 10 games /
    233 V9-D1 moves, `arena-b` 10 games / 128 V9-D1 moves; total 20 games / 361 moves); validated exact ordered keys
    and per-game move counts in both `run()` (with test override `args.sample`) and `check_record(..., sample=...)`
    (also verifying total `tested_moves` and `routes` totals).
  - C (`scripts/check_track_b_frozen.py`): `v9-d1 replay` emits status `PENDING` (exit 0) when `replay.json` is
    absent; all other checks' output and verdicts are unchanged.
  - D (`src/analysis/v9_d1_frozen.py`): `check_identity(root)` verifies every manifest entry under `root` rather than
    the imported checkout's `ROOT`. Constants are untouched (`ENGINE_HASH` `e0d5cb2ce39f`, `CODE_MANIFEST_SHA256`
    `02e87dc8c697`, `FREEZE_HASH` `ce528667a651`). Because `v9_d1_runtime` hashes `src/analysis/v9_d1_frozen.py`,
    `identity_sha256()` updated to `483ac5e382da117114b6d1097e970762066851b727fc2fc3f58f673db062e54b` and
    `runtime_hash('cuda')` updated to `c4af2ef858203e02e1a457924284d08f512da9d3b75e9165f1b75d2fd31e06b2`
    (Claude should update draft §11 before/after merge).
  - Verified on desktop (no active runner; `~/renju-h6` read-only; no F1 or GPU run):
    - `python scripts/agents_pinned.py --changed origin/agent/claude/T-006-v9-d1-freeze`: only
      `src/analysis/v9_d1_frozen.py` is `PINNED` (authorized Fix D, constants unchanged); all other 4 files `free`;
      0 CRLF files.
    - `PYTHONPATH=src:/home/tack/renju-wt/codex/runs/agents/codex/test-deps python -m pytest -q -p no:cacheprovider tests/test_v9_d1_frozen.py`:
      `53 passed in 10.33s` (all 5 Codex regression tests + 6 new tests for A–D).
    - `python scripts/check_track_b_frozen.py --policy-checkpoint /home/tack/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint /home/tack/renju-h6/runs/h6_value_head_v3/best.pt`:
      exit 0 (`Track B frozen checks PASS`); `v9-d1 code` (73 files), `v9-d1 identity` (`e0d5cb2ce39f`, freeze
      `ce528667a651`), `v9-d1 runtime` (`c4af2ef85820`, cuda, S400) `PASS`; `v9-d1 replay` `PENDING`.
    - `ruff check --no-cache --select E,F --line-length 120 scripts/v9_d1_freeze_replay.py scripts/check_track_b_frozen.py src/analysis/v9_d1_frozen.py tests/test_v9_d1_frozen.py`:
      0 errors in `v9_d1_freeze_replay.py`, `v9_d1_frozen.py`, `test_v9_d1_frozen.py`; only the 2 pre-existing E501s
      in `scripts/check_track_b_frozen.py` (lines 17 and 77).
    - Read-only check against `/home/tack/renju-h6/runs/h7r/V9-D-CONFIRM-1/arena-{a,b}.jsonl`: both SHA-256 matched
      `INPUTS` and `select_sample` matched `SAMPLE` exactly (233 + 128 = 361 moves).
- 2026-12-08 claude: reviewed antigravity's `b032ab0` and fast-forwarded this branch to it. A (single read of each
  input's bytes), B (`SAMPLE`, 20 keys and per-game V9-D1 moves, 361 in all, also derived by Codex), C (`PENDING`)
  and D (manifest files checked under `root`) do what the re-review asked; no constant, manifest or engine file
  changed. Draft §11 updated with the new V9-D1 CUDA runtime hash `c4af2ef8…` (identity file `483ac5e3…`).
  Verified in the container: `python -m pytest -q tests/test_v9_d1_frozen.py` 53 passed;
  `python scripts/check_track_b_frozen.py --no-models` PASS, `v9-d1 replay` PENDING.
  Left as nits: `check_adoption` and the manifest-SHA check in `check_identity` still hash a file and then read it
  again (committed docs, the same pattern TB-V3 uses); the PENDING line is three columns wider than the others.
- 2026-12-08 claude: the user ran F1 in the main checkout at `aa497c1` and committed the record (`345bc5b`):
  F1_PASS, 20 games, 361 V9-D1 moves, 0 move / route mismatches, 0 D-record differences, CUDA S400, runtime
  `c4af2ef8…`, environment digest equal to both arena records, 800 s. Checked the record fields and re-ran
  `python scripts/check_track_b_frozen.py --no-models` in the container: all PASS, `v9-d1 replay` F1_PASS. Result
  written to draft §12.
- 2026-12-08 claude: merged into `feat/v9` with the user's OK. After the merge:
  `python scripts/check_track_b_frozen.py --no-models` all PASS (`v9-d1 replay` F1_PASS);
  `tests/test_v9_d1_frozen.py` 53 passed, `tests/test_agents_pinned.py` 3 passed, `tests/test_v9_d_confirm.py`
  32 passed, 1 skipped.

## Review

### 2026-12-08 · Codex · BLOCK on `dcedce1` (`8aeb3bd..dcedce1`)

- **major** `src/analysis/v9_d1_runtime.py:89` — Warm `v9_d1._loaded` with a compatible candidate policy at path P,
  then install the canonical policy at P in the same process. The factory retrieves the cached candidate object by
  path, `tb_v3_net.check_models` hashes the current file, and the assembled agent uses candidate weights while its
  `models` reports canonical weights. The value loader carries its own checkpoint digest. The policy loader carries
  only its path. Bind the frozen policy cache to the identity of the bytes actually loaded and either reload or
  reject a stale entry. The pinned arena loader can stay as it is. Regression: `tests/test_v9_d1_frozen.py:465`.
- **major** `scripts/v9_d1_freeze_replay.py:71` — Replace an arena stage record and its JSONL together, for example
  with a 10-game smoke run and its correct SHA-256, and commit the replacement record. The clean-worktree and
  adoption checks still pass, and `load_stage` accepts the new record as its own source of truth. F1 can then
  certify a different sample. Pin the two adopted stage-record digests or their approved Git blobs, and compare the
  byte buffers that will actually be parsed against the expected digests. Regression: `tests/test_v9_d1_frozen.py:508`.
- **major** `scripts/check_track_b_frozen.py:139` — A replay record with the expected engine/runtime hashes,
  `F1_PASS`, `games: 1`, `tested_moves: 1`, `mismatch_count: 1` and an empty mismatch list passes the checker.
  Require the replay format, canonical input bindings, twenty distinct sample keys, the complete game count,
  a positive move count consistent with the route totals, zero mismatches, and the recorded certified runtime.
  Regression: `tests/test_v9_d1_frozen.py:515`.
- **minor** `scripts/check_track_b_frozen.py:133` — Before the user's F1 run, the missing record appears as
  `PASS ... pending` because the generic reporter assigns PASS to the returned message. Emit the specified
  `PENDING` status and retain exit status 0 while the record is absent.
- **minor** `src/analysis/v9_d1_frozen.py:111` — With `--root` pointing at another checkout, `check_identity(root)`
  checks that checkout's manifest bytes, but `check_code` hashes entries under the imported checkout's root.
  For example, changing `src/analysis/e3_arms.py` in the alternate checkout escapes its identity check. Either
  require the code root to equal the imported checkout or check the requested root consistently.

**Identity, assembly and cache.** The default-root identity check closes on engine/configuration, TB-V3, canonical
model constants, both contract/judge pairs and the manifest plus its entries. On the ordinary fresh-process path,
the factory runs identity → loaded models → runtime → certification → assembly after argument validation. The arena
installs runtime earlier. Both use `v9_d1._loaded`, the same fast4/fast5 bindings and `v9_d1.assemble`, and F1 derives
the same per-game `tested` seed. The SHA-verified arena inputs select pairs 0–4 in each suite, both colours, with
233 and 128 tested turns respectively. Move and route comparisons and the one-worker `run_chunks` stdout heartbeat
match the spec. The writer includes the required provenance and publishes atomically without overwriting.

The arena's TB-V3 opponent uses `h7c_arena._MODELS`, a separate cache from V9-D1's `v9_d1._MODELS`. Both arena and
F1 start the tested cache empty per worker and reuse it across games. Six arena workers per suite and one F1 worker
across both suites produce different hit/eviction histories. `ValueLeaf` keys on board, side and last move. Its
nonterminal PUCT calls therefore encode the same legal-mask input for a given key. A hit returns the memoized scalar,
while a miss recomputes it with eval/inference mode and an effective batch of eight D4 transforms. The search uses
simulation/node budgets and cache statistics affect telemetry. If a fresh CUDA evaluation returns a different float,
PUCT backup can change mean values, selection and root visits, and V9-D1 can take a different move or veto path.
The arena recorded both `deterministic_algorithms` and `cudnn_deterministic` as false. Static review cannot establish
bitwise equality. A user-run F1 mismatch should be investigated at its first differing ply, including the environment
digest and warm/cold leaf values on that position.

**Desktop verification.** No active runner was found. Both requested native build commands succeeded in this
worktree (the VCF core was current). `--print-closure v9-d1` matched all 73 manifest paths in order.
`python scripts/check_track_b_frozen.py` with `--policy-checkpoint` and `--value-checkpoint` pointing to the
shared desktop models passed, including V9-D1 code, identity and runtime. The replay was pending. Both original
JSONL digests matched their arena records. `python -m pytest -q tests/test_v9_d1_frozen.py` had 37 passed before
adding regressions, then 37 passed and 3 failed in the scenarios above. Pytest and Ruff were installed under this
worktree's ignored `runs/agents/codex/` because the shared environment lacked them. `ruff check --select E,F
--line-length 120` passed on the new Python files and `scripts/agents_pinned.py`. Including the checker reports its
two pre-existing E501s (lines 17 and 77). No F1 stage, GPU search or stage publication was run.

**BLOCK** `dcedce1`. The review branch adds only this review and the three CPU regression tests.

### 2026-12-08 · Codex re-review · BLOCK on `17cad72` (`dcedce1..17cad72`)

The first review and its three regressions are in `e25eee7`, pushed to `origin/agent/codex/T-006-review`. All three
original regression scenarios now pass on `17cad72`. The frozen factory's separate cache rejects noncanonical
files before loading and checks the four hashes again after a fresh load. The replay tool rejects a consistently
replaced stage record and JSONL on disk. The checker rejects the original one-game record with a mismatch.

- **major** `scripts/v9_d1_freeze_replay.py:98` — When the pinned JSONL is atomically replaced after `file_sha256`
  reads it and before `read_text` opens it, F1 parses the replacement under the original SHA. A replacement with
  the same keys and row count but changed seeds passes `load_stage`; F1 then uses those seeds. The stage JSON also
  has separate hash and parse reads. Read each file into a buffer once, hash that buffer, and parse it only after
  the hash passes. Carry the environment digest from the verified stage record into the writer. Regression:
  `tests/test_v9_d1_frozen.py:559`.
- **major** `scripts/v9_d1_freeze_replay.py:230` — A record with the pinned SHA fields, 20 unrelated game keys,
  and one certified move per key returns `F1_PASS`. The keys and move counts agree only within the record; the
  pinned inputs actually prescribe 20 specific games and 361 V9-D1 turns. Bind the expected ordered keys and
  per-game turn counts to the input pins, for example by deriving them from the verified JSONLs and retaining the
  aggregates with the pins. Compare them in `check_record` so the checker also works where the JSONLs are absent.
  Regression: `tests/test_v9_d1_frozen.py:582`.
- **minor** `scripts/check_track_b_frozen.py:153` — Still prints `PASS ... pending` with no replay file. Report
  `PENDING` while keeping exit status 0 for an absent record.
- **minor** `src/analysis/v9_d1_frozen.py:111` — An alternate `--root` with a modified manifest member such as
  `src/analysis/e3_arms.py` still passes that part of `check_identity(root)` if the imported checkout is clean.
  Validate the manifest entries under the supplied root or reject a different root.

Desktop verification with no active runner:

- `python scripts/check_track_b_frozen.py --policy-checkpoint ~/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint ~/renju-h6/runs/h6_value_head_v3/best.pt`
  exited 0 with both models, V9-D1 code, identity and runtime `39970e765986` passing. Replay printed `PASS ... pending`.
- `--print-closure v9-d1` exactly matched the manifest's 73 ordered paths. `load_stage` read both adopted JSONLs
  through a temporary symlink to the shared `runs/` directory, verified all four input SHA-256 values, and selected
  10 games per suite covering 233 and 128 V9-D1 turns. The shared directory was used for reads only.
- `python -m pytest -q tests/test_v9_d1_frozen.py` on `17cad72` gave 42 passed. The three exact tests from
  `e25eee7` ran separately against `17cad72` and gave 3 passed. With this review's two regressions, the full file
  gave 42 passed and 2 failed in the scenarios above. Pytest was supplied from the worktree's ignored tooling venv.
- `ruff check --select E,F --line-length 120` passed on the changed Python files except for the two pre-existing
  E501s in `scripts/check_track_b_frozen.py` at lines 17 and 77. F1 and GPU search were not run.

**BLOCK** `17cad72`. This review branch adds the review and two CPU regression tests.

### 2026-12-08 · Codex 3차 리뷰 · PASS (`bbe25dd`)

- 재리뷰 major 2건 해결. `load_stage`는 stage JSON과 JSONL을 각각 한 번 읽고, SHA-256이 일치한 바이트를
  파싱한다. 파일 교체 뒤에도 검증된 `env_digest`가 기록에 쓰인다. `check_record`는 20판의 키 순서와
  판별 수, 총 361수, route 합계를 검사한다. 표본 밖 20판이나 총수가 같아도 판별 수가 바뀐 기록은 거부한다.
- 1차 minor 2건 해결. 재생 기록이 없으면 검사기는 `PENDING`을 출력하고 0으로 종료한다. 별도 root에서
  manifest에 등재된 `src/analysis/e3_arms.py`를 바꾸거나 삭제하면 `check_identity(root)`가 실패한다.
- 공유 `~/renju-h6/runs`의 JSONL 두 개와 checkout의 stage JSON 두 개를 읽기 전용으로 검증했다. 네 SHA-256이
  `INPUTS`와 일치했다. `select_sample`과 별개로 pair 0–4의 흑·백 경기에서 tested 차례를 세어
  순서가 있는 (키, 수) 전체를 대조했다. `arena-a` 10판 233수, `arena-b` 10판 128수 모두 `SAMPLE`과 일치했다.
- 검사기 진입점은 `check_v9_d1_replay`에서 JSON 객체와 계산한 CUDA 런타임 해시만 `check_record`에
  전달한다. `pinned` / `sample` 재정의 인자는 명시적으로 호출한 테스트에서 사용되며 검사기는 기본
  `INPUTS` / `SAMPLE`을 쓴다. 임시 합성 기록에 변경한 입력 해시와 `pinned` 값을 함께 넣은 경우,
  표본 키와 표본 재정의 형태를 함께 넣은 경우를 실제 검사기 함수에서 각각 거부했다.
  세 커밋에서 추가된 검사 우회 경로는 발견하지 않았다. 채택 문서와 manifest의 해시 확인과 파싱 사이에
  파일을 다시 여는 기존 동작은 직전 Log에 기록되어 있다.

데스크톱 검증 당시 실험 러너는 유휴 상태였다.

- `python scripts/check_track_b_frozen.py --policy-checkpoint ~/renju-h6/runs/h3_policy_64x4/best.pt --value-checkpoint ~/renju-h6/runs/h6_value_head_v3/best.pt`
  종료 코드 0. 두 체크포인트와 V9-D1 코드 73개, identity, CUDA S400 런타임 `c4af2ef85820`은 `PASS`,
  `v9-d1 replay`는 `PENDING`.
- `python -m pytest -q tests/test_v9_d1_frozen.py` 53개 통과. 이전 두 리뷰의 회귀 테스트 5개를 선별해
  별도로 실행했고 모두 통과했다. 공유 가상환경에서 worktree의 `test-deps`를 `PYTHONPATH`에 추가했다.
- `ruff check --no-cache --select E,F --line-length 120 scripts/check_track_b_frozen.py scripts/v9_d1_freeze_replay.py src/analysis/v9_d1_frozen.py tests/test_v9_d1_frozen.py`
  기존 `scripts/check_track_b_frozen.py` 17, 77행의 `E501` 2건을 보고했다.

**PASS** `bbe25dd`. 리뷰 브랜치의 변경은 이 Review 항목이다. F1은 실행하지 않았으며 재생 기록은 대기 중이다.
