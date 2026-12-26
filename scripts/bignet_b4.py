"""BIGNET-B4-1: does one generation of self-play training make the big network (champion B: N3 policy + B1 b value)
stronger?

Contract draft: ``docs/h7r/v9/BIGNET-B4-1-draft.md`` (v2.1; every section 9 decision approved 2026-12-26). The engine
is TB-V3 unchanged; the models and runtimes come through ``analysis.tb_v3_bignet_b4`` (draft 6.1). The runtime R of
self-play and the arenas is fast7g if g7 certifies it (G7_PASS), else fast6 (G7_FAIL). Every stage publishes a
record; a stage with nothing to do after an earlier verdict records SKIPPED with its reason.

    prepare    contract, sources, seeds, memory, the champion files against the B0 / B1 / B2 records, the BIGNET-B2-1
               and BIGNET-B3-1 records (verified records-only by their tools), the B2 R1 raw file and fast6 key, the
               fast6 / fast7g records, the H6 v3 replay cache and the RenjuNet H3 cache, an empty runs folder, then a
               one-game smoke test of champion B on fast6 (seed 8800, game 70; never data)
    g0         the new factory's champion B on fast6 (value caches cleared between games) against the B2 R1 fast6
               raw games 10-29; any failure STOP_RUNTIME
    g7         champion B on fast7g against the B2 R1 fast6 raw games 10-69: G7_PASS (R = fast7g), G7_FAIL (identity,
               completion and legality fine, a game differs: R = fast6), STOP_RUNTIME / STOP_ILLEGAL
    suites     O1-b4-a then O1-b4-b (600 openings each), no symmetry class shared with an earlier suite, a contract
               sample or each other
    selfplay   validation run 8842 (300 games) then training run 8841 (3,000 games), champion B S400 on R, one clean
               generator commit (resumed by signature; another HEAD is STOP_SOURCE)
    labels     one ``h7c_labels.build`` call over both runs (value and policy rows)
    split      run split of the value and policy rows, the salt split's cross-split masks lifted, the common val masks
               (value: B4 train and the H6 v3 replay train; policy: B4 train and the RenjuNet H3 cache train split),
               a new replay val keep list, the value cache
    train-v    V: B1 b's value head warm-started on the B4 cycle and the H6 v3 replay (``h7c_train.train_value``,
               ``configs/h7c/c1_value.json``); the trainer must drop no val row (else STOP_SPLIT)
    train-pv   PV: N3 fine-tuned on the B4 policy rows with the RenjuNet replay (``h7r_p1_train.train_policy``,
               ``configs/h7c/c1_policy.json``, mu 0.5), parent / teacher / guard N3; its value is V's (or B1 b's)
    r1         each candidate on fast5 and on R, G2 games 10-69: R1_PASS / R1_FAIL / STOP_RUNTIME / STOP_ILLEGAL
    arena-v    V vs champion B, S400, 600 pairs per suite, on R (both sides on fast5 after R1_FAIL), R3 on fast5
    arena-pv   the same for PV
    judge      draft section 7: any arena STOP stops the judge; Holm (0.0125 / 0.025) over the two candidates;
               GEN_STRONGER or GEN_NOT_STRONGER (with GEN_WEAKER when both are WEAKER)

Long-run stability (draft 8.1): value caches cleared after every game; worker RSS, MemAvailable and swap in the
progress lines; a memory pre-flight in every playing stage (MemTotal below 18 GiB: exit 2, no record); a stall watch
(30 minutes without a finished game, or a broken pool: the workers are terminated and killed, exit 3, no record).

    python scripts/bignet_b4.py write-contract      # after the code review; approvals all false
    bash scripts/bignet_b4_run.sh                   # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import sys
import time
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bignet_b2 as b2  # noqa: E402  (imported only: a finished contract's source)
import bignet_b3 as b3  # noqa: E402  (imported only: a finished contract's source)
import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402
import h7r_s400_actor as actor  # noqa: E402
import learn_scale as ls  # noqa: E402
import value_head_confirm as vhc  # noqa: E402
from hybrid import bignet_b4_seeds as seeds  # noqa: E402

FORMAT = 'v9-bignet-b4-contract-v1'
CONTRACT_ID = 'BIGNET-B4-1'
D = 'docs/h7r/v9/BIGNET-B4-1'
CONTRACT = f'{D}/bignet-b4-contract.json'
DRAFT = 'docs/h7r/v9/BIGNET-B4-1-draft.md'
PLAN = 'docs/h7r/v9/V9-BIGNET-PLAN.md'
TASK = 'docs/agents/tasks/T-023-bignet-b4.md'
RUNS = 'runs/h7r/BIGNET-B4-1'

DEVICE = 'cuda'
DEVICES = (DEVICE,)            # tests add 'cpu'
WORKERS = 8
THREADS = 4                    # the parent's torch threads (the engine workers run the policy on 1 thread)
CYCLE = seeds.CYCLE
MODEL_KEYS = b2.MODEL_KEYS
CANDIDATES = ('v', 'pv')
B2_RECORDS = {s: f'{b2.D}/{s}.json' for s in ('r1', 'judge')}
B3_RECORDS = {'judge': f'{b3.D}/judge.json'}
B3_RESULT = 'docs/h7r/v9/BIGNET-B3-1-result.md'
VALUE_CONFIG = 'configs/h7c/c1_value.json'
POLICY_CONFIG = 'configs/h7c/c1_policy.json'
REPLAY_CACHE_DIR = ls.REPLAY_CACHE_DIR
REPLAY_ANCHOR_SHA = ls.REPLAY_ANCHOR_SHA
RENJUNET_CACHE = 'data/external/renjunet/h3_cache'
RENJUNET_REPORT = 'docs/mcts-v8-results/h3_cache_report.json'
POLICY_REPLAY = {'mu': 0.5, 'batch': 512, 'seed_offset': 1000003}
LABELS_SETTINGS = dict(ls.LABELS_SETTINGS)
RESTORED_WEIGHT = {'outcome': LABELS_SETTINGS['outcome_weight']}   # proof_*: proof_weight
VALUE_VAL_FLAG = 'bignet_b4_common_val'
POLICY_TRAIN_FLAG = 'bignet_b4_train_duplicate'
POLICY_RENJUNET_FLAG = 'bignet_b4_renjunet_train'
POLICY_KINDS = {'visits', 'proof_one_hot'}
ARENA_PAIRS = 600
R3_PAIRS = 10
ALPHA = 0.025
HOLM = (0.0125, 0.025)
BOOT = {'samples': seeds.BOOTSTRAP_SAMPLES, 'seed': seeds.BOOTSTRAP_SEED, 'method': 'percentile',
        'unit': 'opening pair', 'labels': [lb for lb, _ in seeds.SUITE_ORDER], 'suite_weights': '50:50'}
SUITE_DIR = ls.SUITE_DIR
SUITE_COUNT = ls.SUITE_COUNT
SUITE_RULE = ls.SUITE_RULE
FIXED_SUITES = b3.FIXED_SUITES + tuple(f'{SUITE_DIR}/O1-{lb}.json' for lb, _ in b3.seeds.SUITE_ORDER)
CONTRACT_DIRS = b3.CONTRACT_DIRS + (b3.D,)
MEM_MIN_KIB = 18 * 1024 * 1024          # 18 GiB (draft 8.1 item 3)
STALL_SECONDS = 30 * 60                 # draft 9 decision 9
KILL_GRACE_SECONDS = 5.0
EXIT_MEMORY = 2
EXIT_STALL = 3

STAGES = ('prepare', 'g0', 'g7', 'suites', 'selfplay', 'labels', 'split', 'train-v', 'train-pv', 'r1', 'arena-v',
          'arena-pv', 'judge')
CHAIN = STAGES[:10]          # a stop here ends the contract (no later stage runs, no judge)
APPROVALS = ('prepare', 'run')
APPROVAL = {'prepare': 'prepare', **{s: 'run' for s in STAGES[1:]}}
PASSED = {'prepare': ('PASS',), 'g0': ('G0_PASS',), 'g7': ('G7_PASS', 'G7_FAIL'), 'suites': ('PASS',),
          'selfplay': ('PLAYED',), 'labels': ('PASS',), 'split': ('PASS',), 'train-v': ('CANDIDATE', 'NO_CANDIDATE'),
          'train-pv': ('CANDIDATE', 'NO_CANDIDATE'), 'r1': ('DONE', 'SKIPPED')}
VERDICTS = {
    'prepare': ('PASS', 'STOP_RUNTIME'),
    'g0': ('G0_PASS', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'g7': ('G7_PASS', 'G7_FAIL', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'suites': ('PASS',),
    'selfplay': ('PLAYED',),
    'labels': ('PASS',),
    'split': ('PASS',),
    'train-v': ('CANDIDATE', 'NO_CANDIDATE', 'STOP_SPLIT', 'STOP_RUNTIME'),
    'train-pv': ('CANDIDATE', 'NO_CANDIDATE', 'STOP_RUNTIME'),
    'r1': ('DONE', 'SKIPPED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'arena-v': ('PLAYED', 'SKIPPED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'arena-pv': ('PLAYED', 'SKIPPED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'judge': ('GEN_STRONGER', 'GEN_NOT_STRONGER', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
}
R1_VERDICTS = ('R1_PASS', 'R1_FAIL', 'STOP_RUNTIME', 'STOP_ILLEGAL')
CANDIDATE_VERDICTS = ('NOT_AVAILABLE', 'STRONGER', 'WEAKER', 'NOT_ESTABLISHED')
SOURCES = (
    'scripts/bignet_b4.py',
    'src/analysis/tb_v3_bignet_b4.py',
    'src/hybrid/bignet_b4_seeds.py',
    'scripts/bignet_b3.py',
    'src/analysis/tb_v3_bignet_b3.py',
    'src/hybrid/bignet_b3_seeds.py',
    'scripts/bignet_b2.py',
    'src/analysis/tb_v3_bignet.py',
    'src/hybrid/bignet_b2_seeds.py',
    'scripts/value_head_confirm.py',
    'src/hybrid/value_head_confirm_seeds.py',
    'scripts/learn_scale.py',
    'scripts/h7c_selfplay.py',
    'scripts/h7c_arena.py',
    'scripts/h7c_labels.py',
    'scripts/h7c_train_value.py',
    'scripts/h7c_train_policy.py',
    'scripts/build_h6_value_cache.py',
    'scripts/h7r_eval.py',
    'scripts/h7r_dev_suites.py',
    'scripts/h7r_p1.py',
    'scripts/h7r_budget.py',
    'scripts/h7r_s400_actor.py',
    'scripts/run_mcts_v8_benchmark.py',
    'src/analysis/canonical.py',
    'src/analysis/tb_v3_net.py',
    'src/analysis/tb_v3_fast6_evidence.py',
    'src/analysis/tb_v3_fast7.py',
    'src/analysis/tb_v3_fast7g.py',
    'src/analysis/tb_v3_fast7_evidence.py',
    'src/rt30/fast7.py',
    'src/rt30/value_graph.py',
    'src/hybrid/h3_cache.py',
    'src/hybrid/h3_train.py',
    'src/hybrid/h4_policy.py',
    'src/hybrid/h6_labels.py',
    'src/hybrid/h6_value_cache.py',
    'src/hybrid/h6_value_leaf.py',
    'src/hybrid/h7c_targets.py',
    'src/hybrid/h7c_train.py',
    'src/hybrid/h7r_p1_train.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_ledger.py',
    'src/hybrid/h7r_openings.py',
    'src/hybrid/progress.py',
    'src/model/network.py',
    'src/model/symmetry.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'models', 'gate', 'data',
        'training', 'suites', 'arena', 'rules', 'seeds', 'stability', 'stages', 'output', 'sources', 'scope'}


# --- small helpers ---------------------------------------------------------------------------------------------------
as_json = b2.as_json
read_json = b2.read_json
read_jsonl_gz = b2.read_jsonl_gz
finite = b2.finite
stop_kind = b2.stop_kind
comparison_reason = b2.comparison_reason
comparison_verdict = b2.comparison_verdict
check_comparison = b3.check_comparison
raw_rows = b3.raw_rows


def log_field(args, stage: str) -> dict:
    name = getattr(args, 'log_name', None)
    if name is None:
        return {}
    require(re.fullmatch(rf'{re.escape(stage)}-[A-Za-z0-9]+\.log', name) is not None, f'--log-name {name!r}')
    return {'log_name': name}


def contract_path(path=None, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def contract_rel(args, root: Path) -> str:
    return contract_path(getattr(args, 'contract', None), root).resolve().relative_to(Path(root).resolve()).as_posix()


def record_path(stage: str) -> str:
    return f'{D}/{stage}.json'


def record_format(stage: str) -> str:
    return f'v9-bignet-b4-{stage}-v1'


def suite_path(label: str) -> str:
    return f'{SUITE_DIR}/O1-{label}.json'


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def committed_record(root: Path, stage: str, eid: str) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: the {stage} record is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {stage} record is of another experiment')
    return rec


def runs_dir(root: Path, *parts: str) -> Path:
    return Path(root).joinpath(RUNS, *parts)


def rel_of(root: Path, path: Path) -> str:
    return Path(path).relative_to(Path(root)).as_posix()


def is_stop(verdict) -> bool:
    return str(verdict or '').startswith('STOP')


def aside(path: Path, prefix: str) -> Path:
    """A free sibling name for a partial run that is moved out of the way (never deleted)."""
    stamp_ = time.strftime('%Y%m%d-%H%M%S')
    dest = path.with_name(f'{prefix}-{stamp_}')
    n = 0
    while dest.exists():
        n += 1
        dest = path.with_name(f'{prefix}-{stamp_}-{n}')
    return dest


def write_json_atomic(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(body, indent=1, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
                          .encode()).hexdigest()


# --- long-run stability (draft 8.1) ----------------------------------------------------------------------------------
class MemoryShort(BaseException):
    """MemTotal below the floor: exit 2 without a record (not an Exception, so no stage records it as a STOP)."""


class WorkerStall(BaseException):
    """No game finished for ``STALL_SECONDS``, or the pool broke: workers killed, exit 3 without a record."""


def meminfo(path: str = '/proc/meminfo') -> dict:
    """MemTotal, MemAvailable, SwapTotal and SwapFree in KiB."""
    want = ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree')
    out = {}
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            name, _, rest = line.partition(':')
            if name in want:
                out[name] = int(rest.split()[0])
    require(set(out) == set(want), f'{path}: no {sorted(set(want) - set(out))}')
    return out


def memory_preflight(floor_kib: int | None = None, path: str = '/proc/meminfo') -> dict:
    """The snapshot a playing stage records; raises ``MemoryShort`` below the floor (draft 8.1 item 3)."""
    snap = meminfo(path)
    floor = MEM_MIN_KIB if floor_kib is None else floor_kib
    if snap['MemTotal'] < floor:
        raise MemoryShort(f"STOP_MEMORY: MemTotal {snap['MemTotal']} KiB < {floor} KiB (raise the WSL memory limit, "
                          'then run the same contract again)')
    return {**snap, 'floor_kib': floor}


def rss_kib(pid: int) -> int | None:
    try:
        with open(f'/proc/{pid}/status', encoding='utf-8') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])
    except (OSError, ValueError):
        return None
    return None


def pool_pids(pool) -> list[int]:
    procs = getattr(pool, '_processes', None) or {}
    return sorted(int(p) for p in procs)


def memory_line(pool) -> str:
    """Worker RSS, MemAvailable and swap in use, for the progress line (draft 8.1 item 2)."""
    try:
        m = meminfo()
    except (OSError, ValueError):
        return 'mem n/a'
    rss = [rss_kib(p) for p in pool_pids(pool)]
    mib = [f'{r // 1024}' for r in rss if r is not None]
    return (f"rss MiB [{','.join(mib)}] avail {m['MemAvailable'] // 1024} MiB "
            f"swap {(m['SwapTotal'] - m['SwapFree']) // 1024} MiB")


def kill_workers(pool, grace: float = KILL_GRACE_SECONDS) -> list[int]:
    """Terminate every worker process of ``pool``, then kill what is left after ``grace`` seconds (a stalled CUDA
    worker must not keep the GPU and memory). Returns the pids it signalled."""
    procs = list((getattr(pool, '_processes', None) or {}).values())
    for p in procs:
        try:
            p.terminate()
        except (OSError, AttributeError):
            pass
    deadline = time.monotonic() + grace
    for p in procs:
        try:
            p.join(max(0.0, deadline - time.monotonic()))
        except (OSError, AttributeError, AssertionError):
            pass
    for p in procs:
        try:
            if p.is_alive():
                p.kill()
                p.join(1.0)
        except (OSError, AttributeError, AssertionError):
            pass
    return [getattr(p, 'pid', None) for p in procs]


def run_pool(runtime: str, workers: int, chunk_fn, tasks: list[dict], label: str, on_result=None, *,
             threads_for_tests: bool = False, log=print, stall_seconds: float | None = None,
             every_seconds: float = 60.0, initializer=None) -> list[dict]:
    """``tasks`` (one game each) in a fresh spawn pool whose workers are all on ``runtime``, collected as they finish;
    a heartbeat line with the memory figures every minute; ``WorkerStall`` (workers killed) after ``stall_seconds``
    without a finished game or when the pool breaks. ``initializer`` is for tests only (a stand-in for
    ``_init_worker``)."""
    from hybrid.progress import Progress

    from analysis import tb_v3_bignet_b4 as b4f

    require(runtime in b4f.RUNTIMES, runtime)
    rows: list[dict] = []
    if not tasks:
        return rows
    stall = STALL_SECONDS if stall_seconds is None else stall_seconds
    if threads_for_tests:
        pool = ThreadPoolExecutor(max_workers=1)
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                                   initializer=initializer or _init_worker, initargs=(runtime,))
    progress = Progress(label, len(tasks), 'games', every_seconds=every_seconds, log=log)
    pending = {pool.submit(chunk_fn, [t]) for t in tasks}
    finished, last = 0, time.monotonic()
    try:
        while pending:
            done, pending = wait(pending, timeout=min(progress.every, stall), return_when=FIRST_COMPLETED)
            for f in done:
                try:
                    part = f.result()
                except BrokenProcessPool as exc:
                    raise WorkerStall(f'{label}: the process pool broke ({exc}); {finished} games kept') from exc
                if on_result is not None:
                    on_result(part)
                rows.extend(part)
                finished += 1
                last = time.monotonic()
                progress.update(1, extra=f'{finished:,}/{len(tasks):,} games, {memory_line(pool)}')
            if not done:
                if time.monotonic() - last >= stall:
                    raise WorkerStall(f'{label}: no game finished for {stall:.0f} s; {finished} games kept')
                progress.heartbeat(f'{finished:,}/{len(tasks):,} games, {len(pending):,} pending, {memory_line(pool)}')
    except BaseException as exc:
        for f in pending:
            f.cancel()
        if not threads_for_tests:   # any exit leaves no worker behind (a CUDA error, a check, Ctrl-C, a stall)
            pids = kill_workers(pool)
            log(f'[bignet-b4] {label}: {type(exc).__name__}; workers {pids} terminated / killed', flush=True)
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return rows


# --- suite exclusions (BIGNET-B3-1's method with this contract's suites and folders) ---------------------------------
def exclusion_sources_at(root: Path, commit: str) -> list[dict]:
    """The exclusion list at ``commit`` (read from git): every opening suite of ``SUITE_DIR`` except this contract's
    own, then every contract sample (``*contract*.json``) of ``CONTRACT_DIRS``, each with the SHA-256 of its bytes
    there. Every suite BIGNET-B3-1 excluded and its own two suites must be among them."""
    import fnmatch

    root = Path(root)
    own = set(seeds.OWN_FILES)

    def files(folder: str) -> list[str]:
        return sorted(r for r in vhc.git_out(root, 'ls-tree', '--name-only', commit, f'{folder}/').split('\n') if r)

    out = []
    for rel in files(SUITE_DIR):
        if rel.endswith('.json') and rel not in own:
            blob = vhc.git_blob(root, commit, rel)
            if vhc.is_opening_suite(blob.decode('utf-8')):
                out.append({'path': rel, 'sha256': hashlib.sha256(blob).hexdigest()})
    missing = sorted(set(FIXED_SUITES) - {r['path'] for r in out})
    require(not missing, f'earlier suites missing from the exclusion list at {commit[:12]}: {missing}')
    for folder in CONTRACT_DIRS:
        rels = [r for r in files(folder) if fnmatch.fnmatch(Path(r).name, '*contract*.json')]
        require(vhc.git_out(root, 'ls-tree', commit, f'{folder}/').strip() != '',
                f'{folder}: an exclusion folder is missing at {commit[:12]}')
        out += [{'path': rel, 'sha256': hashlib.sha256(vhc.git_blob(root, commit, rel)).hexdigest()} for rel in rels]
    return out


def check_exclusions(root: Path, exclude: dict) -> None:
    root = Path(root)
    require(isinstance(exclude, dict) and set(exclude) == {'commit', 'sources'}, 'suite exclusion fields')
    commit, refs = exclude['commit'], exclude['sources']
    require(isinstance(commit, str) and len(commit) == 40 and vhc.is_ancestor(root, commit, 'HEAD'),
            f'suite exclusion commit {commit!r} is not in this checkout history')
    paths = [r.get('path') for r in refs]
    require(len(paths) == len(set(paths)), 'the suite exclusion list names a file twice')
    require(not set(paths) & set(seeds.OWN_FILES), 'the exclusion list names a suite of this contract')
    require(refs == exclusion_sources_at(root, commit), f'the suite exclusion list is not the list rebuilt at '
                                                        f'{commit[:12]}')
    for r in refs:
        f = root / r['path']
        require(f.is_file() and file_sha256(f) == r['sha256'], f"{r['path']}: not the exclusion file the contract "
                                                                f"pinned")


def exclusion_body(root: Path) -> dict:
    root = Path(root)
    commit = vhc.git_out(root, 'rev-parse', 'HEAD').strip()
    dirty = vhc.git_out(root, 'status', '--porcelain', '--untracked-files=no', '--', SUITE_DIR,
                        *CONTRACT_DIRS).strip()
    require(not dirty, f'tracked changes in the exclusion folders: {dirty.splitlines()[:3]}')
    return {'commit': commit, 'sources': exclusion_sources_at(root, commit)}


# --- contract --------------------------------------------------------------------------------------------------------
def champion_pair(root: Path) -> dict:
    """Champion B: BIGNET-B2-1's ``big`` pair (N3 + B1 b), its paths and four SHA-256 read from the records."""
    return b2.model_pairs(root)['big']


def lineage_of(root: Path) -> dict:
    champ = champion_pair(root)
    return {'n3_policy': champ['policy'],
            'n3_policy_checkpoint_sha256': champ['identity']['policy_checkpoint_sha256'],
            'b1b_value_checkpoint_sha256': champ['identity']['value_checkpoint_sha256']}


def renjunet_expected(root: Path) -> dict:
    """The RenjuNet H3 cache expectation from its committed build report (``h7r_p1.check_cache``'s form)."""
    rep = read_json(root, RENJUNET_REPORT)
    require(rep.get('passed') is True, f'{RENJUNET_REPORT}: the cache build did not pass')
    out = {k: rep[k] for k in ('format', 'h2_output_sha256', 'rules_sha256', 'encoder_version', 'action_index_version')}
    for split in ('train', 'val'):
        s = rep['splits'][split]
        out[split] = {'tensor_sha256': s['sha256'], 'states': s['states'], 'games': s['games']}
    return out


def contract_body(root=ROOT, exclude=True) -> dict:
    from analysis import tb_v3_bignet_b4 as b4f

    root = Path(root)
    basis = {**{f'b0_{k}': v for k, v in b2.B0.items()}, **{f'b1_{k}': v for k, v in b2.B1.items()},
             **{f'b2_{k}': v for k, v in B2_RECORDS.items()}, **{f'b3_{k}': v for k, v in B3_RECORDS.items()},
             'b2_contract': b2.CONTRACT, 'b3_contract': b3.CONTRACT, 'b3_result': B3_RESULT,
             'renjunet_report': RENJUNET_REPORT, 'value_config': VALUE_CONFIG, 'policy_config': POLICY_CONFIG,
             'plan': PLAN}
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'V9-BIGNET-PLAN B4, first generation: champion B (BIGNET-B0-1 N3 policy + BIGNET-B1-1 b value) '
                   'plays 3,000 + 300 S400 self-play games; V (value head) and PV (policy fine-tune + V value) are '
                   'trained on them and each meets champion B in a 1,200-pair arena, Holm over the two. Never a '
                   'promotion',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'plan': PLAN, 'task': TASK,
                  'approval': 'user 2026-12-26 16:16 KST: all nine section 9 decisions as recommended (draft 9.1)'},
        'basis': {k: {'path': p, 'sha256': file_sha256(root / p)} for k, p in basis.items()},
        'models': {'champion': champion_pair(root), 'lineage': lineage_of(root), 'b2_r1': b3.b2_r1_entry(root),
                   'candidates': {'v': {'policy': 'champion N3', 'value': f'{RUNS}/train-v/best.pt'},
                                  'pv': {'policy': f'{RUNS}/train-pv/best.pt',
                                         'value': f'{RUNS}/train-v/best.pt (B1 b when V has no candidate)'}}},
        'gate': {'factory': 'analysis.tb_v3_bignet_b4', 'factor': b4f.FACTOR, 'runtimes': list(b4f.RUNTIMES),
                 'roles': list(b4f.ROLES), 'policy_arch': b4f.POLICY_ARCH, 'value_head': b4f.VALUE_HEAD,
                 'stages': {s: {r: list(x) for r, x in rows.items()} for s, rows in b4f.GATE.items()},
                 'cert_stages': list(b4f.CERT_STAGES),
                 'cert_key': 'tb_v3_bignet.cert_key: SHA-256 of {models (4 SHA-256), runtime, runtime_hash, '
                             'factor 8}; champion B fast6: the B2 R1 key; fast7g: the g7 key; a candidate on R: its '
                             'r1 key',
                 'runtime_r': 'g7 G7_PASS: fast7g; G7_FAIL: fast6'},
        'data': {'h6_replay': {'cache': REPLAY_CACHE_DIR, 'anchor_labels_sha256': REPLAY_ANCHOR_SHA},
                 'renjunet_cache': {'path': RENJUNET_CACHE, 'expected': renjunet_expected(root)},
                 'labels': LABELS_SETTINGS, 'probe_files': list(actor.C5_PROBE_FILES),
                 'split': 'training run rows train, validation run rows val; only the salt split\'s '
                          'cross_split_duplicate masks lifted; val rows in the B4 train or the replay train masked '
                          f'once (value: {VALUE_VAL_FLAG}, H6 v3 replay train; policy: {POLICY_TRAIN_FLAG}, '
                          f'{POLICY_RENJUNET_FLAG}, RenjuNet H3 cache train under the eight symmetries); a new H6 v3 '
                          'replay val keep list; policy kinds visits and proof_one_hot'},
        'training': {'value': {'trainer': 'hybrid.h7c_train.train_value', 'config': VALUE_CONFIG,
                               'parent': 'B1 b (warm start; trunk and policy head frozen)',
                               'cycle': 'B4 value cache', 'replay': 'H6 v3 cache, val = the B4 keep list',
                               'union_masking': 'must drop 0 rows, else STOP_SPLIT'},
                     'policy': {'trainer': 'hybrid.h7r_p1_train.train_policy', 'config': POLICY_CONFIG,
                                'parent': 'N3', 'teacher': 'N3', 'guard': 'RenjuNet H3 cache val, N3 baseline',
                                'replay': POLICY_REPLAY, 'replay_data': 'RenjuNet H3 cache train'}},
        'suites': {'order': [list(x) for x in seeds.SUITE_ORDER], 'count': SUITE_COUNT, 'rule': SUITE_RULE,
                   'seed_policy': seeds.POLICY, 'distinct': 'no symmetry class (position under the 8 symmetries, '
                                                            'transposition-free) shared with an excluded file or '
                                                            'between the two suites',
                   'exclude': exclusion_body(root) if exclude else None},
        'arena': {'tested': 'the candidate (S400)', 'opponent': 'champion B (S400)', 'pairs_per_suite': ARENA_PAIRS,
                  'r3_pairs_per_suite': R3_PAIRS, 'device': DEVICE, 'workers': WORKERS,
                  'runtime': 'R on both sides; both on fast5 after the candidate\'s R1_FAIL (R3 then SKIPPED)',
                  'seeds': seeds.ARENA_GAME_SEEDS,
                  'rows': 'every game: both sides\' role, loaded models, budget, runtime, runtime hash, factor and '
                          'certification key read from the built agents, checked against the plan',
                  'stats': {'bootstrap': BOOT, 'p_value': 'p = (1 + #{P* <= 0}) / (1 + B)'}},
        'rules': {
            'order': 'prepare, g0, g7, suites, selfplay, labels, split, train-v, train-pv, r1 (a stop or a failed '
                     'chain verdict ends the contract), arena-v, arena-pv, judge',
            'g0': 'champion B fast6 (caches cleared between games) vs the B2 R1 fast6 raw games 10-29; any failure '
                  'STOP_RUNTIME',
            'g7': 'champion B fast7g vs the B2 R1 fast6 raw games 10-69: all equal G7_PASS (R fast7g); equality '
                  'failure G7_FAIL (R fast6); identity, completion or a crash STOP_RUNTIME; illegal STOP_ILLEGAL',
            'r1': 'each candidate fast5 vs R, G2 games 10-69: R1_PASS / R1_FAIL / STOP_RUNTIME / STOP_ILLEGAL; any '
                  'STOP stops the contract; no candidate: not run',
            'judge': ['any arena STOP_*: the judge records that STOP, no generation verdict',
                      'Holm one-sided: the smaller p against 0.0125, then the larger against 0.025 (family of 2; '
                      'a candidate without an arena has p = 1; equal p: V first)',
                      'per candidate: NOT_AVAILABLE (no arena), STRONGER (Holm pass), WEAKER (upper 97.5th percentile '
                      '< 0, descriptive), else NOT_ESTABLISHED',
                      'GEN_STRONGER when any STRONGER (next actor: the larger estimate, V on a tie); else '
                      'GEN_NOT_STRONGER, marked GEN_WEAKER when both are WEAKER'],
            'alpha_one_sided': ALPHA, 'holm': list(HOLM), 'nominal': True},
        'seeds': {'g2': {'seed': seeds.G2_SEED, 'cycle': CYCLE, 'g0': [seeds.G0_INDICES.start, seeds.G0_INDICES.stop],
                         'g7': [seeds.G7_INDICES.start, seeds.G7_INDICES.stop],
                         'r1': [seeds.R1_INDICES.start, seeds.R1_INDICES.stop], 'smoke': seeds.SMOKE_INDEX},
                  'selfplay': {'train': [seeds.TRAIN_RUN_SEED, seeds.TRAIN_GAMES],
                               'validation': [seeds.VAL_RUN_SEED, seeds.VAL_GAMES]},
                  'suite': {label: s for label, s in seeds.SUITE_ORDER}, 'arena': seeds.ARENA_GAME_SEEDS,
                  'bootstrap_seed': seeds.BOOTSTRAP_SEED, 'bootstrap_samples': seeds.BOOTSTRAP_SAMPLES,
                  'policy': seeds.POLICY},
        'stability': {'cache_clear': 'every value leaf of the worker after every game',
                      'memory_floor_kib': MEM_MIN_KIB, 'stall_seconds': STALL_SECONDS,
                      'exit_codes': {'memory': EXIT_MEMORY, 'stall_or_broken_pool': EXIT_STALL},
                      'logging': 'worker RSS, MemAvailable and swap in use in the progress lines'},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS,
                   'suites': [suite_path(lb) for lb, _ in seeds.SUITE_ORDER]},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in SOURCES],
        'scope': 'development arena only: never canonical, no champion change, no promotion; the web, benchmarks and '
                 'analysis.canonical unchanged; RenjuNet-derived data and models stay under data/ and runs/',
    }


def load_contract(path=None, root=ROOT, stage=None) -> tuple[dict, str, str]:
    """The committed contract checked in full: every field except the approval flags and the exclusion list equals
    ``contract_body``; the exclusion list is checked by ``check_exclusions``."""
    root = Path(root)
    path = contract_path(path, root)
    c = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(c, dict) and set(c) == KEYS, f'{path}: contract keys differ')
    require(c['format'] == FORMAT and c['contract_id'] == CONTRACT_ID and c['status'] == 'fixed',
            f'{path}: not the fixed {CONTRACT_ID} contract')
    a = c['approved']
    require(isinstance(a, dict) and list(a) == list(APPROVALS) and all(type(v) is bool for v in a.values()),
            f'{path}: approved flags')
    for i, s in enumerate(APPROVALS):
        if a[s]:
            require(all(a[x] for x in APPROVALS[:i]), f'{path}: {s} approved before {list(APPROVALS[:i])}')
    want = contract_body(root, exclude=False)
    require([r.get('path') for r in c['sources']] == list(SOURCES), f'{path}: the source list is not {list(SOURCES)}')
    changed = [r['path'] for r, w in zip(c['sources'], want['sources']) if r.get('sha256') != w['sha256']]
    require(not changed, f'checkout differs from pinned sources: {changed}')
    check_exclusions(root, c['suites']['exclude'])

    def body(x):
        x = as_json(x)
        x.pop('approved')
        x['suites'].pop('exclude', None)
        return x
    got, exp = body(c), body(want)
    diff = sorted(k for k in KEYS if got.get(k) != exp.get(k))
    require(not diff, f'{path}: the contract differs from this checkout in {diff}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[APPROVAL[stage]] is True, f'{path}: {APPROVAL[stage]} (stage {stage}) is not approved')
    return c, file_sha256(path), p1.experiment_sha256(c)


def check_previous(root: Path, stage: str, eid: str) -> None:
    """Every stage before this one has a committed record; the chain stages passed."""
    for s in STAGES[:STAGES.index(stage)]:
        rec = committed_record(root, s, eid)
        if s in CHAIN:
            require(rec.get('verdict') in PASSED[s], f'{s} recorded {rec.get("verdict")}: the experiment stopped there')


def begin(args, root: Path, stage: str) -> tuple[dict, str, str]:
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    out = Path(root) / record_path(stage)
    require(not out.exists(), f'{out} exists: never overwritten')
    check_previous(root, stage, eid)
    verify_prior(root, c, eid, stage, contract_rel(args, root), files=True)
    return c, sha, eid


def check_device(args) -> str:
    device = getattr(args, 'device', DEVICE)
    require(device in DEVICES, f'{device}: the stages run on {DEVICE}')
    if device == 'cuda':
        import h7r_budget as hb
        import torch

        require(torch.cuda.is_available(), 'CUDA is not available')
        hb.no_cublas()
    return device


def preflight(args) -> dict:
    """The memory pre-flight of a playing stage (tests pass a floor)."""
    return memory_preflight(getattr(args, 'memory_floor_kib', None))


def guard(root: Path, args, c: dict, extra=()) -> Guard:
    files = [DRAFT, *[r['path'] for r in c['basis'].values()], *extra]
    return Guard(root, contract_path(getattr(args, 'contract', None), root), c, files)


def no_play_in_finish(args, stage: str) -> None:
    """``--finish`` (the runner's finish mode) only records stages that do not play."""
    require(not getattr(args, 'finish', False), f'{stage} would play games: the finish mode only records the stages an '
                                                'earlier STOP leaves without a run')


def skipped(args, root: Path, stage: str, c: dict, sha: str, eid: str, reason: str, log, **extra) -> dict:
    g = guard(root, args, c)
    rec = {'format': record_format(stage), **log_field(args, stage), **stamp(sha, eid, g.check()),
           'verdict': 'SKIPPED', 'reason': reason, **extra}
    p1.publish(root / record_path(stage), rec)
    log(f'[bignet-b4] {stage}: SKIPPED ({reason})', flush=True)
    return rec


def publish(root: Path, stage: str, rec: dict, log) -> dict:
    p1.publish(Path(root) / record_path(stage), rec)
    log(f"[bignet-b4] {stage} {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


# --- runtimes, keys, sides -------------------------------------------------------------------------------------------
def runtime_r(root: Path, eid: str) -> str:
    """R: fast7g after G7_PASS, fast6 after G7_FAIL (draft 6.2)."""
    g7 = committed_record(root, 'g7', eid)
    require(g7['verdict'] in PASSED['g7'], f"g7 recorded {g7['verdict']}")
    return 'fast7g' if g7['verdict'] == 'G7_PASS' else 'fast6'


def champion_key_fast6(c: dict) -> str:
    """The B2 R1 key of champion B on fast6 (the runtime hash its run recorded)."""
    from analysis import tb_v3_bignet as bn

    m = c['models']
    require(m['b2_r1']['verdict'] == 'R1_PASS', 'the B2 R1 did not pass')
    key = bn.cert_key(m['champion']['identity'], 'fast6', m['b2_r1']['identity']['runtime_hash'], 8)
    require(key in m['b2_r1']['certified_keys'], 'the champion key is not the B2 R1 record\'s')
    return key


def champion_keys(root: Path, c: dict, eid: str, *, with_g7: bool = True) -> dict:
    """runtime -> the champion's certified key (fast6 from B2 R1; fast7g from g7 when it passed)."""
    out = {'fast6': champion_key_fast6(c)}
    if with_g7:
        g7 = committed_record(root, 'g7', eid)
        if g7['verdict'] == 'G7_PASS':
            out['fast7g'] = g7['certified_keys'][0]
    return out


def side_of(root: Path, stage: str, role: str, runtime: str, model: dict, lineage: dict, certified=()) -> dict:
    """``model``: {'policy', 'value' (paths relative to the root), 'identity' (four SHA-256)}."""
    return {'stage': stage, 'role': role, 'runtime': runtime, 'policy': str(Path(root) / model['policy']),
            'value': str(Path(root) / model['value']), 'expected': dict(model['identity']),
            'lineage': {**lineage, 'n3_policy': str(Path(root) / lineage['n3_policy'])},
            'certified': sorted(certified)}


def champion_side(root: Path, c: dict, stage: str, runtime: str, certified=()) -> dict:
    return side_of(root, stage, 'champion', runtime, c['models']['champion'], c['models']['lineage'], certified)


def expected_info(side: dict, device: str) -> dict:
    """What ``tb_v3_bignet_b4.side_info`` must read from the agent built for ``side``."""
    from analysis import tb_v3_bignet as bn
    from analysis import tb_v3_bignet_b4 as b4f

    rt = side['runtime']
    rhash = b4f.runtime_hash(rt, device)
    b = b4f.budget()
    return {'role': side['role'], 'models': {x: side['expected'][x] for x in MODEL_KEYS},
            'budget': [b['simulations'], b['tactical_simulations']], 'runtime': rt, 'runtime_hash': rhash,
            'factor': b4f.FACTOR, 'cert_key': b4f.cert_key(side['expected'], rt, rhash),
            'model_hash': bn.model_hash(side['expected'])}


def runtime_worker(runtime: str, device: str) -> dict:
    """The bindings a worker on ``runtime`` must hold."""
    from analysis import tb_v3_bignet_b4 as b4f
    from analysis import tb_v3_fast6, tb_v3_fast7

    return {'runtime': runtime, 'fast5_installed': True,
            'fast6_parts': [] if runtime == 'fast5' else list(tb_v3_fast6.PARTS),
            'fast7_parts': list(tb_v3_fast7.PARTS) if runtime == 'fast7g' else [],
            'runtime_hash': b4f.runtime_hash(runtime, device)}


def expected_worker(side: dict, device: str) -> dict:
    """A self-play game's worker identity (g0, g7, r1, smoke): bindings, budget, models, key, certification mark."""
    info = expected_info(side, device)
    rt = side['runtime']
    return {**runtime_worker(rt, device), 'budget': info['budget'], 'model_hash': info['model_hash'],
            'cert_key': info['cert_key'],
            'uncertified': rt != 'fast5' and info['cert_key'] not in set(side.get('certified', ()))}


def pass_identity(eid: str, name: str, side: dict, device: str, run_seed: int) -> dict:
    import h7c_selfplay as sp

    from analysis import tb_v3_bignet_b4 as b4f

    ident = {**sp.run_identity(CYCLE, run_seed, side['expected'], device), 'experiment_sha256': eid,
             'bignet_b4_pass': name, 'budget_factor': b4f.FACTOR}
    if side['runtime'] != 'fast5':
        ident.update(runtime=side['runtime'], runtime_hash=b4f.runtime_hash(side['runtime'], device))
    return ident


def tasks_of(identity: dict, side: dict, device: str, run_seed: int, indices, **extra) -> list[dict]:
    import h7c_selfplay as sp

    return [{'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(run_seed, CYCLE, i),
             'opening_seed': sp.opening_seed(run_seed, CYCLE, i), 'side': side, 'device': device,
             'expect': expected_info(side, device), **extra} for i in indices]


# --- worker side -----------------------------------------------------------------------------------------------------
_W: dict = {}


def _init_worker(runtime: str) -> None:
    from analysis import tb_v3_bignet_b4 as b4f

    b4f.install(runtime)
    _W['runtime'] = runtime


def worker_identity(device: str) -> dict:
    """What the worker process is on, read from its bindings (not from the task)."""
    from rt30 import fast5, fast6, fast7

    from analysis import tb_v3_bignet_b4 as b4f

    rt = _W.get('runtime')
    return {'runtime': rt, 'fast5_installed': fast5.installed(), 'fast6_parts': list(fast6.installed_parts()),
            'fast7_parts': list(fast7.installed_parts()), 'runtime_hash': b4f.runtime_hash(rt, device)}


def make_side(side: dict, seed: int, device: str, expect: dict | None = None):
    """One agent in a runtime-pure worker; its info read back from the built agent must be ``expect``."""
    from analysis import tb_v3_bignet_b4 as b4f

    require(_W.get('runtime') == side['runtime'], f"a {side.get('runtime')} side in a {_W.get('runtime')} worker")
    agent = b4f.make_agent(side['stage'], side['role'], side['runtime'], side['policy'], side['value'], seed, device,
                           expected=side['expected'], lineage=side['lineage'],
                           certified=frozenset(side.get('certified', ())))
    if expect is not None:
        got = b4f.side_info(agent)
        require(as_json(got) == as_json(expect), f'the built {side["role"]} agent is not the planned one: {got}')
    _W['agent'] = agent
    return agent


def worker_info(device: str) -> dict:
    agent = _W.get('agent')
    info = agent.bignet if agent is not None else {}
    return {**worker_identity(device), 'budget': info.get('budget'), 'model_hash': info.get('model_hash'),
            'cert_key': info.get('cert_key'), 'uncertified': info.get('uncertified')}


def _end_game() -> None:
    from analysis import tb_v3_bignet_b4 as b4f

    b4f.clear_value_caches()
    _W.pop('agent', None)


def _game_chunk(tasks: list[dict]) -> list[dict]:
    """Gate games (g0, g7, r1, smoke): the row with the worker identity read from the worker."""
    import h7c_selfplay as sp

    out = []
    for t in tasks:
        _W.pop('agent', None)
        try:
            row = sp.play_game(t, make_agent=lambda seed, t=t: make_side(t['side'], seed, t['device'], t['expect']))
            out.append({**row, 'worker_identity': worker_info(t['device'])})
        finally:
            _end_game()
    return out


def _selfplay_chunk(tasks: list[dict]) -> list[dict]:
    """Training self-play games: the row exactly as ``h7c_selfplay`` writes it (what ``h7c_labels`` reads); the built
    agent is checked against the plan in the worker."""
    import h7c_selfplay as sp

    out = []
    for t in tasks:
        _W.pop('agent', None)
        try:
            out.append(sp.play_game(t, make_agent=lambda seed, t=t: make_side(t['side'], seed, t['device'],
                                                                               t['expect'])))
        finally:
            _end_game()
    return out


def _arena_chunk(tasks: list[dict]) -> list[dict]:
    """Arena games (``h7c_arena.play_game``): each side built by the factory, its info read from the built agent."""
    import h7c_arena as ar

    from analysis import tb_v3_bignet_b4 as b4f

    out = []
    for t in tasks:
        ctx = t['context']
        _W.pop('agent', None)
        seen: dict = {'tested': [], 'opponent': []}

        def build(role, seed, ctx=ctx, seen=seen):
            agent = make_side(ctx['sides'][role], seed, ctx['device'])
            info = b4f.side_info(agent)
            if info not in seen[role]:
                seen[role].append(info)
            return agent
        try:
            game = ar.play_game(t, make_tested=lambda _, seed: build('tested', seed),
                                make_opponent=lambda seed: build('opponent', seed), max_plies=t.get('max_plies'))
            out.append({**game, 'arm': ctx['arm'], 'opening_id': t['opening_id'], 'sides': seen,
                        'worker_identity': worker_identity(ctx['device'])})
        finally:
            _end_game()
    return out


# --- passes ----------------------------------------------------------------------------------------------------------
def run_pass(runtime: str, tasks: list[dict], label: str, workers: int, log=print, **kw) -> tuple[list[dict], float]:
    started = perf_counter()
    rows = run_pool(runtime, workers, _game_chunk, tasks, label, log=log, **kw)
    return rows, round(perf_counter() - started, 1)


def compare(passes: dict, identities: dict, workers: dict, want: list) -> dict:
    return ls.compare_passes(passes, identities, workers, 'game_index', want)


def seed_problems(passes: dict, run_seed: int) -> list[str]:
    """Every game's derived seeds recomputed from the run seed and its index: two passes that agree on a wrong seed
    are not a certification."""
    import h7c_selfplay as sp

    out = []
    for name, rows in passes.items():
        bad = sorted(str(r.get('game_index')) for r in rows
                     if not isinstance(r.get('game_index'), int)
                     or r.get('game_seed') != sp.game_seed(run_seed, CYCLE, r['game_index'])
                     or r.get('opening_seed') != sp.opening_seed(run_seed, CYCLE, r['game_index']))
        if bad:
            out.append(f'{name}: games {bad[:5]} do not carry the seeds of run seed {run_seed}')
    return out


def reference_rows(root: Path, c: dict, indices) -> list[dict]:
    """The recorded fast6 games ``indices`` of the B2 R1 run, from the raw file whose SHA-256 the contract pins;
    every index exactly once."""
    want = set(indices)
    m = c['models']['b2_r1']
    rows = [r for r in raw_rows(root, m['raw'], m['raw_sha256'], 'BIGNET-B2-1 R1')
            if r.get('bignet_pass') == 'r1-fast6' and r.get('game_index') in want]
    got = sorted(r['game_index'] for r in rows)
    require(got == sorted(want), f'B2 R1 raw: games {min(want)}-{max(want)} are not each there once')
    return rows


def write_raw(path: Path, rows: list[dict]) -> str:
    return ls.jsonl_gz_write(path, sorted(rows, key=lambda r: (r['bignet_b4_pass'], r['game_index'])))


def raw_passes(root: Path, raw: dict) -> dict:
    path = Path(root) / raw['path']
    require(path.is_file() and file_sha256(path) == raw['sha256'], f"{raw['path']}: missing or not the recorded file")
    out: dict = {}
    for r in read_jsonl_gz(path):
        out.setdefault(r['bignet_b4_pass'], []).append(r)
    return out


# --- prepare ---------------------------------------------------------------------------------------------------------
def check_earlier(root: Path, c: dict, device: str) -> dict:
    """BIGNET-B2-1 and BIGNET-B3-1 verified records-only by their own tools (B2 judge CPU_POLICY_OK, B3 judge
    BIGNET_STRONGER), the B2 R1 record the contract's, champion B's fast6 key in it, and today's fast6 runtime hash the
    one that R1 certified."""
    from analysis import tb_v3_bignet as bn

    b2_out = b2.verify(argparse.Namespace(contract=None, stage='judge', records_only=True), root)
    require(b2_out['verdict'] == 'CPU_POLICY_OK', f"BIGNET-B2-1 judge recorded {b2_out['verdict']}")
    b3_out = b3.verify(argparse.Namespace(contract=None, stage='judge', records_only=True), root)
    require(b3_out['verdict'] == 'BIGNET_STRONGER', f"BIGNET-B3-1 judge recorded {b3_out['verdict']}")
    require(as_json(b3.b2_r1_entry(root)) == as_json(c['models']['b2_r1']), 'the B2 R1 record is not the contract\'s')
    key = champion_key_fast6(c)
    rhash = bn.runtime_hash('fast6', device)
    require(c['models']['b2_r1']['identity']['runtime_hash'] == rhash,
            'the fast6 runtime hash of this checkout is not the one the B2 R1 run certified')
    return {'b2_judge': b2_out['verdict'], 'b3_judge': b3_out['verdict'], 'champion_fast6_key': key,
            'fast6_runtime_hash': rhash}


def check_champion_files(root: Path, c: dict, device: str) -> dict:
    from analysis import tb_v3_bignet as bn
    from analysis import tb_v3_bignet_b4 as b4f

    p = c['models']['champion']
    ppath, vpath = str(root / p['policy']), str(root / p['value'])
    got = bn.model_identity(ppath, vpath)
    bad = sorted(k for k in MODEL_KEYS if got[k] != p['identity'][k])
    require(not bad, f'champion B: files differ from the contract in {bad}')
    lineage = side_of(root, 'prepare', 'champion', 'fast6', p, c['models']['lineage'])['lineage']
    policy, leaf = b4f.loaded(ppath, vpath, device, 'fast6', p['identity']['value_checkpoint_sha256'])
    models = b4f.check_models('champion', policy, leaf, ppath, vpath, lineage)
    return {'model_hash': bn.model_hash(p['identity']), 'policy_arch': models['policy_arch'],
            'value_head': models['value_head']}


def check_data(root: Path, c: dict) -> dict:
    """The RenjuNet H3 cache (the PV replay and guard) against its build report, the H6 v3 replay cache its anchor."""
    from hybrid.h6_value_cache import load_value_cache

    d = c['data']
    splits = p1.check_cache(root / d['renjunet_cache']['path'], d['renjunet_cache']['expected'])
    renjunet = {s: int(splits[s]['target'].shape[0]) for s in ('train', 'val')}
    del splits
    replay = {}
    for split in ('train', 'val'):
        data, man = load_value_cache(root / d['h6_replay']['cache'], split, verify_hash=True)
        require(man['labels_sha256'] == d['h6_replay']['anchor_labels_sha256'], 'the H6 replay cache is not the anchor')
        replay[split] = int(data['value'].shape[0])
    return {'renjunet_states': renjunet, 'h6_replay_rows': replay}


def check_seed_plan() -> None:
    import h7c_selfplay as sp

    for idx in (seeds.G0_INDICES, seeds.G7_INDICES, seeds.R1_INDICES, [seeds.SMOKE_INDEX]):
        sp.check_seeds(seeds.G2_SEED, CYCLE, idx, measurement=True)
    for run_seed, games in ((seeds.VAL_RUN_SEED, seeds.VAL_GAMES), (seeds.TRAIN_RUN_SEED, seeds.TRAIN_GAMES)):
        require(run_seed in sp.RUN_SEEDS, f'{run_seed}: not an h7c training run seed')
        sp.check_seeds(run_seed, CYCLE, range(games))


def release_b4_models(device: str) -> None:
    """The champion checks loaded N3 and B1 b in this process: free them (and their CUDA memory) before the smoke
    worker loads its own copies."""
    from analysis import tb_v3_bignet_b4 as b4f

    b4f.clear_value_caches()
    b4f._MODELS.clear()
    b4f._N3.clear()
    if device.startswith('cuda'):
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()


def smoke(root: Path, c: dict, eid: str, device: str, log, args) -> dict:
    """One game of champion B on fast6 (single worker): never a certification, training or arena sample."""
    side = champion_side(root, c, 'prepare', 'fast6', [champion_key_fast6(c)])
    ident = pass_identity(eid, 'smoke', side, device, seeds.G2_SEED)
    idx = seeds.SMOKE_INDEX
    rows, wall = run_pass('fast6', tasks_of(ident, side, device, seeds.G2_SEED, [idx]), 'smoke', 1, log,
                          threads_for_tests=getattr(args, 'threads_for_tests', False))
    require(len(rows) == 1, f'smoke: {len(rows)} games')
    r = rows[0]
    require(r.get('worker_identity') == expected_worker(side, device), 'smoke: not the expected runtime / budget / '
                                                                       'models')
    require(not r.get('truncated') and r.get('plies'), 'smoke: truncated or no engine move')
    require(all(r.get(k) == v for k, v in ident.items()), 'smoke: another pass identity')
    require(not seed_problems({'smoke': rows}, seeds.G2_SEED), 'smoke: not the game seeds')
    secs = [p['seconds'] for p in r['plies']]
    out = {'game_index': idx, 'moves': len(secs), 'seconds_per_move': round(sum(secs) / len(secs), 4),
           'game_seconds': r['game_seconds'], 'wall_seconds': wall}
    log(f"[bignet-b4] smoke: {out['seconds_per_move']:.3f} s / move, game {r['game_seconds']:.0f} s", flush=True)
    return out


def prepare(args, root=ROOT, log=print) -> dict:
    from analysis import tb_v3_bignet_b4 as b4f
    from analysis import tb_v3_fast6_evidence

    root = Path(root)
    c, sha, eid = begin(args, root, 'prepare')
    device = check_device(args)
    memory = preflight(args)
    g = guard(root, args, c)
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), 'device': device, 'memory': memory}
    try:
        bad = {k: v for k, v in seeds.conflicts(root).items() if v}
        require(not bad, f'seed conflicts: {bad}')
        check_seed_plan()
        checked = {'champion': check_champion_files(root, c, device), 'earlier': check_earlier(root, c, device)}
        reference_rows(root, c, seeds.G7_INDICES)
        checked['b2_r1_raw_sha256'] = c['models']['b2_r1']['raw_sha256']
        tb_v3_fast6_evidence.check_fast6_evidence(root)
        b4f.check_fast7g_records()
        checked['evidence'] = {'fast6': 'PASS', 'fast7g': 'PASS'}
        checked['data'] = check_data(root, c)
        rpath = runs_dir(root)
        left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                      if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
        require(not left, f'{RUNS} is not empty: {left[:5]}')
        b2.release_models(device)
        release_b4_models(device)
        checked['smoke'] = smoke(root, c, eid, device, log, args)
        rec.update(verdict='PASS', checked=checked)
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict='STOP_RUNTIME', reason=f'{type(exc).__name__}: {exc}')
    return publish(root, 'prepare', {**rec, **stamp(sha, eid, g.check())}, log)


# --- g0 and g7: champion B against the recorded B2 R1 fast6 games ----------------------------------------------------
G0_REF = 'b2-r1-fast6'


def gate_plan(root: Path, c: dict, eid: str, stage: str, device: str) -> tuple[str, dict, dict, dict]:
    """g0: champion B on fast6 (B2 key); g7: on fast7g (not yet certified). The pass name, side, identity, worker."""
    runtime = 'fast6' if stage == 'g0' else 'fast7g'
    side = champion_side(root, c, stage, runtime, [champion_key_fast6(c)])
    name = f'{stage}-{runtime}'
    return name, side, pass_identity(eid, name, side, device, seeds.G2_SEED), expected_worker(side, device)


def gate_indices(stage: str) -> list:
    return list(seeds.G0_INDICES if stage == 'g0' else seeds.G7_INDICES)


def gate_verdict(stage: str, comparison: dict, seeds_bad: list) -> str:
    v = comparison_verdict([comparison])
    if stage == 'g0':
        return 'G0_PASS' if v == 'PASS' and not seeds_bad else 'STOP_RUNTIME'
    if seeds_bad or v == 'STOP_RUNTIME':
        return 'STOP_RUNTIME'
    return 'G7_PASS' if v == 'PASS' else 'G7_FAIL'


def gate_results(root: Path, c: dict, stage: str, name: str, rows: list[dict], ident: dict, worker: dict) -> dict:
    want = gate_indices(stage)
    ref = reference_rows(root, c, want)
    m = c['models']['b2_r1']
    comparison = compare({G0_REF: ref, name: rows}, {G0_REF: m['identity'], name: ident},
                         {G0_REF: m['worker'], name: worker}, want)
    seeds_bad = seed_problems({name: rows, G0_REF: ref}, seeds.G2_SEED)
    verdict = gate_verdict(stage, comparison, seeds_bad)
    out = {'verdict': verdict, 'comparison': comparison, 'seed_problems': seeds_bad, 'identity': ident,
           'worker': worker}
    if stage == 'g7':
        out['certified_keys'] = [worker['cert_key']] if verdict == 'G7_PASS' else []
        secs = sorted(r.get('game_seconds') for r in rows if isinstance(r.get('game_seconds'), (int, float)))
        base = sorted(r.get('game_seconds') for r in ref if isinstance(r.get('game_seconds'), (int, float)))
        out['descriptive'] = {'games': len(secs), 'game_seconds_median': secs[len(secs) // 2] if secs else None,
                              'b2_fast6_game_seconds_median': base[len(base) // 2] if base else None}
    reason = '; '.join(x for x in (comparison_reason([comparison]), *seeds_bad) if x)
    return {**out, 'reason': reason} if reason else out


def gate_stage(args, root=ROOT, log=print, *, stage: str) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, stage)
    no_play_in_finish(args, stage)
    device = check_device(args)
    memory = preflight(args)
    g = guard(root, args, c)
    rec = {'format': record_format(stage), **log_field(args, stage), 'device': device, 'memory': memory}
    try:
        name, side, ident, worker = gate_plan(root, c, eid, stage, device)
        rows, wall = run_pass(side['runtime'], tasks_of(ident, side, device, seeds.G2_SEED, gate_indices(stage)),
                              name, WORKERS, log, threads_for_tests=getattr(args, 'threads_for_tests', False))
        raw = runs_dir(root, stage, f'{stage}.jsonl.gz')
        raw_sha = write_raw(raw, rows)
        rec.update(gate_results(root, c, stage, name, rows, ident, worker), wall_seconds=wall,
                   raw={'path': raw.relative_to(root).as_posix(), 'sha256': raw_sha})
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}')
        if stage == 'g7':
            rec['certified_keys'] = []
    return publish(root, stage, {**rec, **stamp(sha, eid, g.check())}, log)


# --- suites ----------------------------------------------------------------------------------------------------------
def build_suites(srcs: list[dict]) -> dict:
    import h7r_dev_suites as ds

    from hybrid import h7r_openings as op

    base = ds.excluded_classes(srcs)
    out, extra = {}, set()
    for label, seed in seeds.SUITE_ORDER:
        require(seed in seeds.SUITE_SEEDS, f'{seed}: not a {seeds.POLICY} suite seed')
        body = op.build_suite(SUITE_RULE, SUITE_COUNT, seed, exclude_classes=base | extra, distinct_classes=True)
        body['seed_policy'] = seeds.POLICY
        out[label] = body
        extra |= {o['class_id'] for o in body['openings']}
    return out


def suite_problems(srcs: list[dict], suites: dict) -> list[str]:
    from hybrid import h7r_openings as op

    bad = []
    for label, body in suites.items():
        if body['count'] != SUITE_COUNT or len({o['class_id'] for o in body['openings']}) != SUITE_COUNT:
            bad.append(f'O1-{label}: not {SUITE_COUNT} distinct symmetry classes')
        by_source = op.overlap(body['openings'], {s['path']: s['moves'] for s in srcs if s['moves']})
        bad += [f'O1-{label} shares {k} with {p}' for p, v in by_source.items() for k, n in v.items() if n]
    (la, _), (lb, _) = seeds.SUITE_ORDER
    if {o['class_id'] for o in suites[la]['openings']} & {o['class_id'] for o in suites[lb]['openings']}:
        bad.append(f'O1-{la} and O1-{lb} share a class')
    return bad


def suites_stage(args, root=ROOT, log=print) -> dict:
    from hybrid.h7r_ledger import publish_json

    root = Path(root)
    c, sha, eid = begin(args, root, 'suites')
    g = guard(root, args, c, [r['path'] for r in c['suites']['exclude']['sources']])
    srcs = ls.suite_sources(root, c)
    suites = build_suites(srcs)
    bad = suite_problems(srcs, suites)
    require(not bad, f'suite check failed: {bad}')
    meta = {}
    for label, body in suites.items():
        path = root / suite_path(label)
        require(not path.exists(), f'{path} exists: never overwritten')
        publish_json(path, body)
        meta[label] = {'path': suite_path(label), 'sha256': file_sha256(path), 'count': body['count']}
    rec = {'format': record_format('suites'), **log_field(args, 'suites'), **stamp(sha, eid, g.check()),
           'verdict': 'PASS', 'sources': [{'path': s['path'], 'sha256': s['sha256']} for s in srcs], 'suites': meta}
    return publish(root, 'suites', rec, log)


def check_suites_record(root: Path, rec: dict, c: dict) -> None:
    require(rec.get('verdict') == 'PASS', 'suites: verdict')
    srcs = ls.suite_sources(root, c)
    require(rec['sources'] == [{'path': s['path'], 'sha256': s['sha256']} for s in srcs],
            'suites: the exclusion sources are not the contract list')
    want = build_suites(srcs)
    require(set(rec['suites']) == set(want), 'suites: other labels')
    for label, meta in rec['suites'].items():
        path = root / suite_path(label)
        require(meta['path'] == suite_path(label) and path.is_file() and file_sha256(path) == meta['sha256'],
                f'suites: {label} file')
        body = json.loads(path.read_text(encoding='utf-8'))
        require(as_json(body) == as_json(want[label]), f'suites: {label} does not rebuild')
    require(not suite_problems(srcs, want), 'suites: the suite check fails')


# --- selfplay --------------------------------------------------------------------------------------------------------
SELFPLAY_RUNS = (('validation', seeds.VAL_RUN_SEED, seeds.VAL_GAMES),
                 ('train', seeds.TRAIN_RUN_SEED, seeds.TRAIN_GAMES))


def selfplay_identity(run_seed: int, side: dict, device: str, git: dict) -> dict:
    """``h7c_selfplay.run_identity`` with runtime R, the generator commit and the actor budget (what ``h7c_labels``
    and ``h7c_train.rows_source`` read)."""
    import h7c_selfplay as sp

    from analysis import tb_v3_bignet_b4 as b4f

    rt = side['runtime']
    return {**sp.run_identity(CYCLE, run_seed, side['expected'], device), 'generator_git': git,
            'actor_budget_factor': b4f.FACTOR, 'actor_budget_name': f'S{50 * b4f.FACTOR}', 'runtime': rt,
            'runtime_hash': b4f.runtime_hash(rt, device)}


def selfplay_stage(args, root=ROOT, log=print) -> dict:
    """Champion B on R, the validation run then the training run, resumable (a clean generator commit throughout).
    An error ends the stage without a record (the runner stops; a rerun resumes)."""
    import h7c_selfplay as sp

    root = Path(root)
    c, sha, eid = begin(args, root, 'selfplay')
    no_play_in_finish(args, 'selfplay')
    device = check_device(args)
    memory = preflight(args)
    runtime = runtime_r(root, eid)
    keys = champion_keys(root, c, eid)
    g = guard(root, args, c, [record_path(s) for s in ('prepare', 'g0', 'g7')])
    git = g.start['git']
    generator = ls.check_generator(runs_dir(root, 'selfplay', 'generator.json'), git)
    side = champion_side(root, c, 'selfplay', runtime, [keys[runtime]])
    expect = expected_info(side, device)
    runs = {}
    for name, run_seed, games in SELFPLAY_RUNS:
        sp.check_seeds(run_seed, CYCLE, range(games))
        identity = selfplay_identity(run_seed, side, device, git)
        jsonl = runs_dir(root, 'selfplay', f'{name}.jsonl')
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        finished = sp.load_finished(jsonl, identity, log=log)
        ls.terminate_last_line(jsonl)
        todo = [{'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(run_seed, CYCLE, i),
                 'opening_seed': sp.opening_seed(run_seed, CYCLE, i), 'side': side, 'device': device,
                 'expect': expect} for i in range(games) if i not in finished]
        log(f'[bignet-b4] selfplay {name}: {games} games ({len(finished)} done), seed {run_seed}, {runtime}',
            flush=True)
        started = perf_counter()
        with jsonl.open('a', encoding='utf-8') as fh:
            def keep(rows, fh=fh, finished=finished):
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['game_index']] = row
                fh.flush()
            run_pool(runtime, WORKERS, _selfplay_chunk, todo, f'b4-sp-{name}', on_result=keep,
                     threads_for_tests=getattr(args, 'threads_for_tests', False), log=log)
        rows = [finished[i] for i in range(games)]
        require(not any(r['truncated'] for r in rows), f'{name}: a truncated game')
        runs[name] = {'run_seed': run_seed, 'games': games, 'jsonl': jsonl.relative_to(root).as_posix(),
                      'jsonl_sha256': file_sha256(jsonl), 'wall_seconds': round(perf_counter() - started, 1),
                      'summary': sp.summarize(rows)}
    rec = {'format': record_format('selfplay'), **log_field(args, 'selfplay'), **stamp(sha, eid, g.check()),
           'device': device, 'memory': memory, 'generator_git': git, 'generator_file': generator,
           'runtime': runtime, 'certified_key': keys[runtime], 'models': side['expected'], 'side_info': expect,
           'verdict': 'PLAYED', 'runs': runs}
    return publish(root, 'selfplay', rec, log)


# --- labels ----------------------------------------------------------------------------------------------------------
def labels_stage(args, root=ROOT, log=print) -> dict:
    """Both runs in one ``h7c_labels.build`` call (value and policy rows, salt split), as LEARN-SCALE-1's labels."""
    import h7c_labels as lab

    root = Path(root)
    c, sha, eid = begin(args, root, 'labels')
    prev = committed_record(root, 'selfplay', eid)
    g = guard(root, args, c, [record_path('selfplay')])
    paths = []
    for name, _, _ in SELFPLAY_RUNS:
        r = prev['runs'][name]
        require(file_sha256(root / r['jsonl']) == r['jsonl_sha256'], f"{r['jsonl']} changed")
        paths.append(root / r['jsonl'])
    out = runs_dir(root, 'labels')
    v_out, p_out, r_out = out / 'value_rows.jsonl.gz', out / 'policy_rows.jsonl.gz', out / 'labels_report.json'
    require(not v_out.exists() and not p_out.exists(), f'{v_out} or {p_out} exists')
    out.mkdir(parents=True, exist_ok=True)
    probe_files = actor.verified_probe_files(root)
    s = LABELS_SETTINGS
    rows, policy, summary = lab.build(
        lab.read_games(paths), probes=lab.probe_positions(probe_files, root), from_ply=s['from_ply'],
        outcome_weight=s['outcome_weight'], proof_weight=s['proof_weight'], prove_losses=s['prove_losses'],
        vct1=s['vct1'], probe_game_min_ply=s['probe_game_min_ply'], workers=s['workers'], fast=s['fast'])
    settings = {k: s[k] for k in ('from_ply', 'outcome_weight', 'proof_weight', 'prove_losses', 'vct1',
                                  'probe_game_min_ply', 'fast')}
    payload = {'format': lab.FORMAT, 'value_row_format': rows[0].to_dict()['format'] if rows else None,
               'policy_row_format': lab.POLICY_FORMAT, 'git_commit': g.start['git']['commit'],
               'git_dirty': g.start['git']['dirty'], 'games': [p.relative_to(root).as_posix() for p in paths],
               'settings': settings, 'split': {'salt': lab.SPLIT_SALT, 'fractions': dict(lab.SPLIT_FRACTIONS)},
               'probe_files': list(actor.C5_PROBE_FILES), 'summary': summary}
    lab.write_atomic({v_out: [lab.value_row_dict(r) for r in rows], p_out: policy},
                     (r_out, json.dumps(payload, indent=1) + '\n'))
    rec = {'format': record_format('labels'), **log_field(args, 'labels'), **stamp(sha, eid, g.check()),
           'verdict': 'PASS', 'value_rows': rel_of(root, v_out), 'value_rows_sha256': file_sha256(v_out),
           'policy_rows': rel_of(root, p_out), 'policy_rows_sha256': file_sha256(p_out),
           'report_sha256': file_sha256(r_out), 'settings': settings, 'summary': summary}
    return publish(root, 'labels', rec, log)


# --- split -----------------------------------------------------------------------------------------------------------
def run_split_of(game_id: str) -> str:
    seed = ls.run_seed_of(game_id)
    split = {seeds.TRAIN_RUN_SEED: 'train', seeds.VAL_RUN_SEED: 'val'}.get(seed)
    require(split is not None, f'{game_id}: not a BIGNET-B4-1 run')
    return split


def resplit_value(rows: list[dict]) -> dict:
    """Train run rows -> train, validation run rows -> val; rows masked only by the salt split's cross-split rule get
    their mask and weight back (LEARN-SCALE-1 4.1)."""
    out, restored, kept_masked = [], {'proof': 0, 'outcome': 0}, 0
    for row in rows:
        row = {**row, 'split': run_split_of(row['game_id']), 'flags': list(row.get('flags') or [])}
        if 'cross_split_duplicate' in row['flags']:
            if row['flags'] == ['cross_split_duplicate']:
                kind = row['label_kind']
                if kind.startswith('proof_'):
                    weight = LABELS_SETTINGS['proof_weight']
                    restored['proof'] += 1
                elif kind == 'outcome':
                    weight = ls.RESTORED_WEIGHT['outcome']
                    restored['outcome'] += 1
                else:
                    raise ValueError(f"STOP_SPLIT: {row['game_id']} ply {row['ply']}: a cross-split row of kind "
                                     f'{kind!r}')
                require(row['value_target'] is not None, f"STOP_SPLIT: {row['game_id']}: no value target")
                row.update(value_mask=False, weight=weight, flags=[])
            else:
                kept_masked += 1
        out.append(row)
    return {'rows': out, 'restored': restored, 'cross_split_with_other_flags': kept_masked}


def resplit_policy(rows: list[dict]) -> dict:
    """The same run split for the policy rows; a row masked only by the salt split's cross-split rule is unmasked
    (``mask`` and its flag; policy rows carry no weight)."""
    out, restored, kept_masked = [], 0, 0
    for row in rows:
        row = {**row, 'split': run_split_of(row['game_id']), 'flags': list(row.get('flags') or [])}
        if 'cross_split_duplicate' in row['flags']:
            if row['flags'] == ['cross_split_duplicate']:
                row.update(mask=False, flags=[])
                restored += 1
            else:
                kept_masked += 1
        out.append(row)
    return {'rows': out, 'restored': restored, 'cross_split_with_other_flags': kept_masked}


def mask_value_val(rows: list[dict], excluded: set) -> int:
    n = 0
    for r in rows:
        if r['split'] == 'val' and not r['value_mask'] and r['canonical_hash'] in excluded:
            r.update(value_mask=True, weight=0.0, flags=[*r['flags'], VALUE_VAL_FLAG])
            n += 1
    return n


def d4_keys(moves: list) -> list[bytes]:
    """The eight symmetric images of a position as H3 cache keys: black stones, white stones (29 bytes each, the
    cache's packing) and the ply (2 bytes)."""
    from hybrid.h3_cache import pack
    from model.symmetry import transform_action

    acts = [r * 15 + c for r, c in moves]
    ply = len(acts).to_bytes(2, 'little')
    out = []
    for s in range(8):
        t = [transform_action(a, s) for a in acts]
        out.append(pack(t[0::2]) + pack(t[1::2]) + ply)
    return out


def renjunet_train_keys(data: dict) -> set:
    """Every position of the RenjuNet H3 cache train split as a key of ``d4_keys``' form."""
    import ctypes

    import torch

    black = data['black'].to(torch.uint8)
    white = data['white'].to(torch.uint8)
    ply = data['ply'].to(torch.int32)
    ply = torch.stack([ply & 0xFF, (ply >> 8) & 0xFF], dim=1).to(torch.uint8)   # 2 bytes, little-endian
    rows = torch.cat([black, white, ply], dim=1).contiguous().cpu()
    buf = ctypes.string_at(rows.data_ptr(), rows.numel())                     # no numpy (CI has none)
    w = rows.shape[1]
    return {buf[i * w:(i + 1) * w] for i in range(black.shape[0])}


def mask_policy_val(rows: list[dict], train_hashes: set, renjunet: set) -> dict:
    """Mask (once) every unmasked val row whose position is in the B4 train run (unmasked train rows) or, under any of
    the eight symmetries, in the RenjuNet train split."""
    counts = {'b4_train': 0, 'renjunet_train': 0}
    for r in rows:
        if r['split'] != 'val' or r['mask']:
            continue
        if r['canonical_hash'] in train_hashes:
            r.update(mask=True, flags=[*r['flags'], POLICY_TRAIN_FLAG])
            counts['b4_train'] += 1
        elif any(k in renjunet for k in d4_keys(r['moves'])):
            r.update(mask=True, flags=[*r['flags'], POLICY_RENJUNET_FLAG])
            counts['renjunet_train'] += 1
    return counts


def policy_counts(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        if not r['mask']:
            k = f"{r['split']}:{r['kind']}"
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def split_stage(args, root=ROOT, log=print) -> dict:
    """The run split of the value and policy rows, the common val masks, the new replay val keep list and the value
    cache (draft 4). A failed check raises (STOP_SPLIT in the message): no record, the runner stops."""
    from hybrid.h6_value_cache import build_value_cache, load_value_cache
    from hybrid.h7c_train import state_hashes

    root = Path(root)
    c, sha, eid = begin(args, root, 'split')
    prev = committed_record(root, 'labels', eid)
    g = guard(root, args, c, [record_path('labels')])
    vpath, ppath = root / prev['value_rows'], root / prev['policy_rows']
    require(file_sha256(vpath) == prev['value_rows_sha256'] and file_sha256(ppath) == prev['policy_rows_sha256'],
            'the label rows changed')
    out = runs_dir(root, 'split')
    require(not (out / 'value_cache' / 'manifest.json').exists(), f'{out}: a finished split is there: never redone')
    out.mkdir(parents=True, exist_ok=True)
    rs = resplit_value(read_jsonl_gz(vpath))
    rows = rs['rows']
    cross = prev['summary']['value']['cross_split_masked']
    require(sum(rs['restored'].values()) + rs['cross_split_with_other_flags'] == sum(cross.values()),
            f"STOP_SPLIT: lifted {rs['restored']} (+{rs['cross_split_with_other_flags']} kept) != the label report "
            f'{cross}')
    replay, man = {}, None
    for split in ('train', 'val'):
        replay[split], man = load_value_cache(root / REPLAY_CACHE_DIR, split, verify_hash=True)
        require(man['labels_sha256'] == REPLAY_ANCHOR_SHA, 'replay cache: not the anchor')
    replay_splits = {s: man['splits'][s]['sha256'] for s in ('train', 'val')}
    log('[bignet-b4] split: hashing the H6 replay train positions', flush=True)
    excluded = ls.train_hashes(rows) | set(state_hashes(replay['train']))
    masked_value_val = mask_value_val(rows, excluded)
    replay_keep = [h not in excluded for h in state_hashes(replay['val'])]
    ls.check_rows(rows)
    keep_path = out / 'replay_val_keep.json'
    keep_path.write_text(json.dumps(replay_keep, separators=(',', ':')) + '\n', encoding='utf-8')
    key = lambda r: (ls.game_index_of(r['game_id']), r['ply'])  # noqa: E731
    ordered = sorted((r for r in rows if r['split'] == 'train'), key=key) + \
        sorted((r for r in rows if r['split'] == 'val'), key=key)
    v_rows = out / 'value_rows.jsonl.gz'
    v_sha = ls.jsonl_gz_write(v_rows, ordered)

    ps = resplit_policy(read_jsonl_gz(ppath))
    prow = ps['rows']
    want_cross = prev['summary']['policy']['masked']['cross_split_duplicate']
    require(ps['restored'] + ps['cross_split_with_other_flags'] == want_cross,
            f"STOP_SPLIT: policy rows lifted {ps['restored']} (+{ps['cross_split_with_other_flags']} kept) != the "
            f'label report {want_cross}')
    log('[bignet-b4] split: keying the RenjuNet train positions', flush=True)
    rn = p1.check_cache(root / RENJUNET_CACHE, c['data']['renjunet_cache']['expected'])
    renjunet = renjunet_train_keys(rn['train'])
    del rn
    policy_masked = mask_policy_val(prow, {r['canonical_hash'] for r in prow if r['split'] == 'train'
                                           and not r['mask']}, renjunet)
    del renjunet
    kinds = {r['kind'] for r in prow if not r['mask']}
    require(kinds <= POLICY_KINDS, f'STOP_SPLIT: unmasked policy rows of kinds {sorted(kinds - POLICY_KINDS)}')
    p_rows = out / 'policy_rows.jsonl.gz'
    p_sha = ls.jsonl_gz_write(p_rows, sorted((r for r in prow if r['split'] == 'train'), key=key)
                              + sorted((r for r in prow if r['split'] == 'val'), key=key))
    log('[bignet-b4] split: building the value cache', flush=True)
    cache = out / 'value_cache'
    manifest = build_value_cache(v_rows, cache, workers=LABELS_SETTINGS['workers'],
                                 git_commit=g.start['git']['commit'])
    train = [r for r in ordered if r['split'] == 'train']
    val = [r for r in ordered if r['split'] == 'val']
    rec = {'format': record_format('split'), **log_field(args, 'split'), **stamp(sha, eid, g.check()),
           'verdict': 'PASS',
           'value': {'restored': rs['restored'], 'cross_split_with_other_flags': rs['cross_split_with_other_flags'],
                     'val_rows_masked': masked_value_val,
                     'train_rows_labelled': sum(1 for r in train if not r['value_mask']),
                     'val_rows_labelled': sum(1 for r in val if not r['value_mask']),
                     'val_rows_sha256': digest([[r['game_id'], r['ply'], r['value_mask'], r['weight']] for r in val]),
                     'rows': rel_of(root, v_rows), 'rows_sha256': v_sha},
           'replay': {'cache_splits': replay_splits, 'val_rows': len(replay_keep),
                      'val_rows_dropped': replay_keep.count(False),
                      'keep': {'path': rel_of(root, keep_path), 'sha256': file_sha256(keep_path)}},
           'policy': {'restored': ps['restored'], 'cross_split_with_other_flags': ps['cross_split_with_other_flags'],
                      'val_masked': policy_masked, 'unmasked': policy_counts(prow),
                      'rows': rel_of(root, p_rows), 'rows_sha256': p_sha},
           'cache': {'dir': rel_of(root, cache), 'manifest_sha256': file_sha256(cache / 'manifest.json'),
                     'splits': {s: manifest['splits'][s] for s in ('train', 'val')},
                     'labels_sha256': manifest['labels_sha256']}}
    return publish(root, 'split', rec, log)


# --- train-v and train-pv --------------------------------------------------------------------------------------------
def train_dir(root: Path, stage: str) -> Path:
    return runs_dir(root, stage)


def fresh_out(out: Path, log) -> None:
    """An output folder an interrupted run left behind is moved aside (never reused, never deleted)."""
    if out.exists() and any(out.iterdir()):
        dest = aside(out, f'{out.name}.partial')
        out.rename(dest)
        log(f'[bignet-b4] {out}: a partial run moved to {dest.name}', flush=True)
    out.mkdir(parents=True, exist_ok=True)


def candidate_entry(root: Path, out: Path) -> dict:
    """The candidate files: the path relative to the checkout, the hashes read from the absolute path."""
    from hybrid import h7c_train as tr

    out = Path(out) if Path(out).is_absolute() else Path(root) / out
    return {'checkpoint': f'{rel_of(root, out)}/best.pt', 'checkpoint_sha256': tr.file_sha256(out / 'best.pt'),
            'metadata_sha256': tr.file_sha256(out / 'best.json')}


def stop_of(exc: Exception) -> str:
    return 'STOP_SPLIT' if 'STOP_SPLIT' in str(exc) else 'STOP_RUNTIME'


def train_v_stage(args, root=ROOT, log=print) -> dict:
    """V: the B1 b value head warm-started on the B4 value cache plus the H6 v3 replay (B1 stage 2 / LEARN-SCALE-1
    recipe, ``c1_value.json``), trunk and policy head frozen (draft 5.1)."""
    import h7c_train_value as tv

    from hybrid import h7c_train as tr
    from model.checkpoint import load_checkpoint, save_checkpoint
    from model.config import ACTION_INDEX_VERSION, ENCODER_VERSION, ModelConfig

    root = Path(root)
    c, sha, eid = begin(args, root, 'train-v')
    device = check_device(args)
    split = committed_record(root, 'split', eid)
    g = guard(root, args, c, [record_path(s) for s in ('selfplay', 'labels', 'split')])
    champ = c['models']['champion']
    parent_path = root / champ['value']
    parent_meta = json.loads(parent_path.with_name('best.json').read_text(encoding='utf-8'))
    require(parent_meta.get('stage') == tr.VALUE_LOADER_STAGE and parent_meta.get('value_trained') is True
            and parent_meta.get('trunk_frozen') is True and parent_meta.get('policy_head_frozen') is True,
            f'{parent_path}: not an H6-2a value head on a frozen trunk')
    parent_shas = {'value_checkpoint_sha256': tr.file_sha256(parent_path),
                   'value_metadata_sha256': tr.file_sha256(parent_path.with_name('best.json'))}
    require(parent_shas == {k: champ['identity'][k] for k in parent_shas}, 'the parent value is not B1 b')
    anchor = tv.replay_anchor(parent_path, parent_meta)
    require(anchor == REPLAY_ANCHOR_SHA, "the parent's replay anchor is not the contract's")
    cache, rows = root / split['cache']['dir'], root / split['value']['rows']
    require(file_sha256(cache / 'manifest.json') == split['cache']['manifest_sha256']
            and file_sha256(rows) == split['value']['rows_sha256'], 'the split outputs changed')
    tv.check_cycle_cache(cache, CYCLE, None, rows=rows)
    cycle, cman = tv.load_cache_splits(cache)
    source = tr.value_rows_source(rows, CYCLE, cman['labels_sha256'])
    require(source['models'] == champ['identity'], 'the rows were not played by champion B')
    replay, rman = tv.load_cache_splits(root / REPLAY_CACHE_DIR)
    require(rman['labels_sha256'] == anchor and {s: rman['splits'][s]['sha256'] for s in ('train', 'val')}
            == split['replay']['cache_splits'], 'the replay cache is not the one the split stage read')
    kp = root / split['replay']['keep']['path']
    require(file_sha256(kp) == split['replay']['keep']['sha256'], 'the replay val keep list changed')
    replay['val'] = ls.apply_keep(replay['val'], json.loads(kp.read_text(encoding='utf-8')))
    digests = {'cycle_val': ls.val_digest(cycle['val']), 'replay_val': ls.val_digest(replay['val'])}
    cfg = tr.ValueConfig.from_dict({**read_json(root, VALUE_CONFIG), 'device': device})
    out = train_dir(root, 'train-v')
    fresh_out(out, log)
    rec = {'format': record_format('train-v'), **log_field(args, 'train-v'), 'device': device,
           'config': tr.config_dict(cfg), 'inputs': {**parent_shas, 'cycle_labels_sha256': cman['labels_sha256'],
                                                    'replay_labels_sha256': rman['labels_sha256'],
                                                    'source': source, 'val_digests': digests,
                                                    'replay_val_keep_sha256': split['replay']['keep']['sha256']}}
    try:
        parent = load_checkpoint(parent_path, ModelConfig(**parent_meta['model_config']), device=device)
        result = tr.train_value(cfg, parent, cycle, replay, log=log)
        dropped = result['record']['union_masking']
        require(all(v == 0 for v in dropped.values()), f'STOP_SPLIT: the trainer dropped val rows {dropped}')
        rec.update(result=result['record'], verdict=result['record']['verdict'])
        if result['state'] is not None:
            parent.load_state_dict(result['state'])
            save_checkpoint(out / 'best.pt.tmp', parent)
            git = g.start['git']
            meta = {'stage': tr.VALUE_LOADER_STAGE, 'h7c_stage': tr.VALUE_STAGE, 'track': 'B', 'cycle': CYCLE,
                    'policy_trained': True, 'value_trained': True, 'trunk_frozen': True, 'policy_head_frozen': True,
                    'parent_h3_checkpoint_sha256': parent_meta['parent_h3_checkpoint_sha256'],
                    'parent_h3_metadata_sha256': parent_meta.get('parent_h3_metadata_sha256'),
                    'parent_value_checkpoint_sha256': parent_shas['value_checkpoint_sha256'],
                    'frozen_state_sha256': result['record']['frozen_state_sha256'],
                    'model_config': parent_meta['model_config'], 'encoder_version': ENCODER_VERSION,
                    'action_index_version': ACTION_INDEX_VERSION,
                    'training_sources': {'cycle_labels_sha256': cman['labels_sha256'],
                                         'replay_anchor_labels_sha256': anchor},
                    'source_models': source['models'], 'source_selfplay_git_commit': source['selfplay_git_commit'],
                    'source_runtime_hash': source['runtime_hash'], 'mix': 'cycle:replay = 50:50 per epoch',
                    'config': tr.config_dict(cfg), 'bignet_b4': {'experiment_sha256': eid, 'candidate': 'v'},
                    'best': result['record']['best'], 'git': git}
            (out / 'best.json.tmp').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
            (out / 'best.pt.tmp').replace(out / 'best.pt')
            (out / 'best.json.tmp').replace(out / 'best.json')
            rec['candidate'] = candidate_entry(root, out)
            require(rec['candidate']['checkpoint'] == c['models']['candidates']['v']['value'],
                    'the V checkpoint is not at the contract path')
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_of(exc), reason=f'{type(exc).__name__}: {exc}')
        rec.pop('candidate', None)
    return publish(root, 'train-v', {**rec, **stamp(sha, eid, g.check())}, log)


def pv_value(root: Path, c: dict, eid: str) -> dict:
    """The PV value: V's candidate, or B1 b when V has none (draft 5.2): its path and two SHA-256."""
    tv_rec = committed_record(root, 'train-v', eid)
    if tv_rec['verdict'] == 'CANDIDATE':
        cand = tv_rec['candidate']
        return {'source': 'v', 'value': cand['checkpoint'], 'value_checkpoint_sha256': cand['checkpoint_sha256'],
                'value_metadata_sha256': cand['metadata_sha256']}
    ident = c['models']['champion']['identity']
    return {'source': 'b1b', 'value': c['models']['champion']['value'],
            'value_checkpoint_sha256': ident['value_checkpoint_sha256'],
            'value_metadata_sha256': ident['value_metadata_sha256']}


def train_pv_stage(args, root=ROOT, log=print) -> dict:
    """PV policy: N3 fine-tuned on the B4 policy rows with ``h7r_p1_train.train_policy`` (``c1_policy.json``, teacher
    and guard baseline N3, RenjuNet replay mu 0.5); the guard is the RenjuNet val split (draft 5.2)."""
    import torch

    from h7c_train_policy import load_policy_net
    from hybrid import h7c_train as tr
    from hybrid import h7r_p1_train as pt
    from hybrid.h3_train import H3Config, evaluate
    from model.checkpoint import save_checkpoint

    root = Path(root)
    c, sha, eid = begin(args, root, 'train-pv')
    device = check_device(args)
    split = committed_record(root, 'split', eid)
    g = guard(root, args, c, [record_path(s) for s in ('selfplay', 'labels', 'split', 'train-v')])
    champ = c['models']['champion']
    n3_path = root / champ['policy']
    n3_shas = {'policy_checkpoint_sha256': tr.file_sha256(n3_path),
               'policy_metadata_sha256': tr.file_sha256(n3_path.with_suffix('.json'))}
    require(n3_shas == {k: champ['identity'][k] for k in n3_shas}, f'{n3_path}: not N3')
    rows_path = root / split['policy']['rows']
    require(file_sha256(rows_path) == split['policy']['rows_sha256'], 'the split policy rows changed')
    source = tr.policy_rows_source(rows_path, CYCLE)
    require(source['models'] == champ['identity'] and source['retarget'] is None,
            'the policy rows were not played by champion B (or carry a retarget)')
    cache = p1.check_cache(root / RENJUNET_CACHE, c['data']['renjunet_cache']['expected'])
    cfg = tr.PolicyConfig.from_dict({**read_json(root, POLICY_CONFIG), 'device': device})
    replay = pt.Replay(mu=POLICY_REPLAY['mu'], batch=POLICY_REPLAY['batch'], seed_offset=POLICY_REPLAY['seed_offset'])
    require(POLICY_REPLAY['seed_offset'] == pt.REPLAY_SEED_OFFSET, 'the replay seed offset is not the trainer\'s')
    rows = tr.load_policy_rows(rows_path)
    value = pv_value(root, c, eid)
    out = train_dir(root, 'train-pv')
    fresh_out(out, log)
    rec = {'format': record_format('train-pv'), **log_field(args, 'train-pv'), 'device': device,
           'config': tr.config_dict(cfg), 'replay': dict(POLICY_REPLAY), 'pv_value': value,
           'inputs': {**n3_shas, 'policy_rows_sha256': split['policy']['rows_sha256'], 'source': source,
                      'rows': {s: len(rows.get(s, [])) for s in ('train', 'val')},
                      'renjunet': {s: c['data']['renjunet_cache']['expected'][s]['tensor_sha256']
                                   for s in ('train', 'val')}}}
    try:
        parent, parent_meta = load_policy_net(n3_path, device)
        teacher, _ = load_policy_net(n3_path, device)
        train, val = tr.policy_tensors(rows['train']), tr.policy_tensors(rows.get('val', []))
        h3_cfg = H3Config(seed=cfg.seed)
        ge = lambda m, d: evaluate(m, d, h3_cfg, torch.device(device))  # noqa: E731
        result = pt.train_policy(cfg, parent, teacher, train, val, cache['val'], ge, replay=replay,
                                 replay_data=cache['train'], diag=cache['val'], log=log)
        rec.update(result=result['record'], verdict=result['record']['verdict'], p1=result['p1'])
        if result['state'] is not None:
            parent.load_state_dict(result['state'])
            save_checkpoint(out / 'best.pt.tmp', parent)
            meta = {'stage': tr.POLICY_STAGE, 'track': 'B', 'cycle': CYCLE, 'policy_trained': True,
                    'value_trained': False, 'config': {'channels': parent_meta['config']['channels'],
                                                       'blocks': parent_meta['config']['blocks'],
                                                       **tr.config_dict(cfg)},
                    'parent_checkpoint_sha256': n3_shas['policy_checkpoint_sha256'],
                    'teacher_checkpoint_sha256': n3_shas['policy_checkpoint_sha256'],
                    'policy_rows_sha256': split['policy']['rows_sha256'], 'source_models': source['models'],
                    'source_selfplay_git_commit': source['selfplay_git_commit'],
                    'source_runtime_hash': source['runtime_hash'], 'source_retarget': None,
                    'replay': dict(POLICY_REPLAY), 'best': result['record']['best'],
                    'teacher_guard_top1': result['record']['teacher_guard']['top1'],
                    'bignet_b4': {'experiment_sha256': eid, 'candidate': 'pv'}, 'git': g.start['git']}
            (out / 'best.json.tmp').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
            (out / 'best.pt.tmp').replace(out / 'best.pt')
            (out / 'best.json.tmp').replace(out / 'best.json')
            rec['candidate'] = {**candidate_entry(root, out), 'value': value}
            require(rec['candidate']['checkpoint'] == c['models']['candidates']['pv']['policy'],
                    'the PV checkpoint is not at the contract path')
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict='STOP_RUNTIME', reason=f'{type(exc).__name__}: {exc}')
        rec.pop('candidate', None)
    return publish(root, 'train-pv', {**rec, **stamp(sha, eid, g.check())}, log)


# --- candidates and their sides --------------------------------------------------------------------------------------


def candidates(root: Path, c: dict, eid: str) -> dict:
    """name -> {'policy', 'value' (paths), 'identity' (four SHA-256)} of every candidate its train record produced,
    in the order V, PV; the files are taken only by the SHA-256 their records give (draft 6.1)."""
    champ = c['models']['champion']
    out = {}
    tv_rec = committed_record(root, 'train-v', eid)
    if tv_rec['verdict'] == 'CANDIDATE':
        cand = tv_rec['candidate']
        out['v'] = {'policy': champ['policy'], 'value': cand['checkpoint'],
                    'identity': {'policy_checkpoint_sha256': champ['identity']['policy_checkpoint_sha256'],
                                 'policy_metadata_sha256': champ['identity']['policy_metadata_sha256'],
                                 'value_checkpoint_sha256': cand['checkpoint_sha256'],
                                 'value_metadata_sha256': cand['metadata_sha256']}}
    tp_rec = committed_record(root, 'train-pv', eid)
    if tp_rec['verdict'] == 'CANDIDATE':
        cand, value = tp_rec['candidate'], tp_rec['candidate']['value']
        require(as_json(value) == as_json(pv_value(root, c, eid)), 'the PV value is not V\'s candidate / B1 b')
        out['pv'] = {'policy': cand['checkpoint'], 'value': value['value'],
                     'identity': {'policy_checkpoint_sha256': cand['checkpoint_sha256'],
                                  'policy_metadata_sha256': cand['metadata_sha256'],
                                  'value_checkpoint_sha256': value['value_checkpoint_sha256'],
                                  'value_metadata_sha256': value['value_metadata_sha256']}}
    return out


def candidate_side(root: Path, c: dict, stage: str, name: str, model: dict, runtime: str, certified=()) -> dict:
    return side_of(root, stage, name, runtime, model, c['models']['lineage'], certified)


# --- r1 --------------------------------------------------------------------------------------------------------------
def r1_plan(root: Path, c: dict, eid: str, device: str) -> dict:
    """candidate -> {pass name: (runtime, side)}, the fast5 pass first, with identities and worker identities."""
    rt = runtime_r(root, eid)
    out = {}
    for name, model in candidates(root, c, eid).items():
        plan = {f'r1-{name}-{x}': (x, candidate_side(root, c, 'r1', name, model, x)) for x in ('fast5', rt)}
        out[name] = {'passes': list(plan), 'plan': plan,
                     'identities': {n: pass_identity(eid, n, side, device, seeds.G2_SEED)
                                    for n, (_, side) in plan.items()},
                     'workers': {n: expected_worker(side, device) for n, (_, side) in plan.items()}}
    return out


def r1_outcome(name: str, entry: dict, passes: dict) -> dict:
    names = entry['passes']
    require(sorted(passes) == sorted(names), f'r1 {name}: the passes are {sorted(passes)}, not {names}')
    comparison = compare({n: passes[n] for n in names}, entry['identities'], entry['workers'],
                         list(seeds.R1_INDICES))
    seeds_bad = seed_problems(passes, seeds.G2_SEED)
    v = comparison_verdict([comparison])
    verdict = 'STOP_RUNTIME' if seeds_bad else {'PASS': 'R1_PASS', 'FAIL': 'R1_FAIL'}.get(v, v)
    out = {'verdict': verdict, 'comparison': comparison, 'seed_problems': seeds_bad,
           'identities': entry['identities'], 'workers': entry['workers'],
           'certified_keys': [entry['workers'][names[1]]['cert_key']] if verdict == 'R1_PASS' else []}
    reason = '; '.join(x for x in (comparison_reason([comparison]), *seeds_bad) if x)
    return {**out, 'reason': reason} if reason else out


def r1_stage_verdict(results: dict) -> str:
    for name in CANDIDATES:
        v = (results.get(name) or {}).get('verdict')
        if v is not None and is_stop(v):
            return v
    return 'DONE'


def r1_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'r1')
    plans_probe = candidates(root, c, eid)
    if not plans_probe:
        return skipped(args, root, 'r1', c, sha, eid, 'no candidate (train-v and train-pv recorded NO_CANDIDATE)', log)
    no_play_in_finish(args, 'r1')
    device = check_device(args)
    memory = preflight(args)
    g = guard(root, args, c, [record_path(s) for s in ('g7', 'train-v', 'train-pv')])
    rec = {'format': record_format('r1'), **log_field(args, 'r1'), 'device': device, 'memory': memory,
           'runtime': runtime_r(root, eid), 'candidates': {}}
    plans = r1_plan(root, c, eid, device)
    threads = getattr(args, 'threads_for_tests', False)
    for name, entry in plans.items():
        try:
            passes, walls = {}, {}
            for pname, (rt, side) in entry['plan'].items():
                passes[pname], walls[pname] = run_pass(
                    rt, tasks_of(entry['identities'][pname], side, device, seeds.G2_SEED, seeds.R1_INDICES), pname,
                    WORKERS, log, threads_for_tests=threads)
            raw = runs_dir(root, 'r1', f'r1-{name}.jsonl.gz')
            raw_sha = write_raw(raw, [r for rows in passes.values() for r in rows])
            rec['candidates'][name] = {**r1_outcome(name, entry, passes), 'wall_seconds': walls,
                                       'raw': {'path': rel_of(root, raw), 'sha256': raw_sha}}
        except Exception as exc:  # noqa: BLE001 - recorded as the candidate's outcome
            rec['candidates'][name] = {'verdict': stop_kind(exc), 'reason': f'{type(exc).__name__}: {exc}',
                                       'certified_keys': []}
        log(f"[bignet-b4] r1 {name}: {rec['candidates'][name]['verdict']}", flush=True)
        if is_stop(rec['candidates'][name]['verdict']):
            break
    rec['verdict'] = r1_stage_verdict(rec['candidates'])
    if is_stop(rec['verdict']):
        rec['reason'] = '; '.join(f"{n}: {r.get('reason')}" for n, r in rec['candidates'].items()
                                  if is_stop(r['verdict']))
    return publish(root, 'r1', {**rec, **stamp(sha, eid, g.check())}, log)


# --- arenas ----------------------------------------------------------------------------------------------------------
def arena_plan(root: Path, c: dict, eid: str, cand: str) -> dict | str:
    """The arena's runtime, sides' certified keys and R3 rule from the earlier records, or why it is SKIPPED."""
    model = candidates(root, c, eid).get(cand)
    if model is None:
        return f"train-{cand} recorded {committed_record(root, f'train-{cand}', eid)['verdict']}"
    if cand == 'pv':   # after an arena-v STOP the judge records that STOP whatever PV does: no games
        v = committed_record(root, 'arena-v', eid)['verdict']
        if is_stop(v):
            return f'arena-v recorded {v}'
    r1 = committed_record(root, 'r1', eid)
    out = r1['candidates'][cand]
    require(out['verdict'] in ('R1_PASS', 'R1_FAIL'), f"r1 {cand}: {out['verdict']}")
    if out['verdict'] == 'R1_PASS':
        rt = r1['runtime']
        keys = champion_keys(root, c, eid)
        return {'model': model, 'runtime': rt, 'r3': True,
                'certified': {'tested': sorted(out['certified_keys']), 'opponent': [keys[rt]]}}
    return {'model': model, 'runtime': 'fast5', 'r3': False, 'certified': {'tested': [], 'opponent': []}}


def arena_sides(root: Path, c: dict, cand: str, plan: dict, runtime: str) -> dict:
    return {'tested': candidate_side(root, c, 'arena', cand, plan['model'], runtime, plan['certified']['tested']),
            'opponent': champion_side(root, c, 'arena', runtime, plan['certified']['opponent'])}


def expected_sides(sides: dict, device: str) -> dict:
    return {role: [expected_info(side, device)] for role, side in sides.items()}


def check_arena_rows(rows: list[dict], sides: dict, runtime: str, device: str, what: str) -> None:
    """Every game names exactly the expected loaded models, budget, runtime, factor and key per side, and ended in a
    worker on ``runtime``."""
    want, worker = expected_sides(sides, device), runtime_worker(runtime, device)
    bad = [r.get('key') for r in rows if as_json(r.get('sides')) != as_json(want)]
    require(not bad, f'{what}: games whose sides are not the expected models / budgets / runtime: {bad[:3]}')
    bad = [r.get('key') for r in rows if r.get('worker_identity') != worker]
    require(not bad, f'{what}: games ended in a worker not on {runtime}: {bad[:3]}')


def r3_compare(games: list[dict], fast5_games: list[dict], keys: list[str], sides: dict, sides5: dict, runtime: str,
               device: str) -> dict:
    """R3 of one suite: identity first (each pass's sides and worker), then every game equal without time fields."""
    by = {g['key']: g for g in games}
    passes = {'fast5': fast5_games, runtime: [by[k] for k in keys if k in by]}
    idents = {'fast5': {'sides': expected_sides(sides5, device)}, runtime: {'sides': expected_sides(sides, device)}}
    workers = {'fast5': runtime_worker('fast5', device), runtime: runtime_worker(runtime, device)}
    return ls.compare_passes(passes, as_json(idents), workers, 'key', keys)


R3_SKIPPED = {'verdict': 'SKIPPED', 'reason': 'fast5 arena'}


def arena_block(tables: dict) -> dict:
    from hybrid import h7r_eval as ev

    labels = list(BOOT['labels'])
    illegal = any(tables[n]['tested_illegal'] > 0 or not tables[n]['valid'] or not tables[n]['pairs']
                  for n in labels)
    if illegal:
        return {'P': None, 'per_suite': None, 'illegal': True}
    stats = {'alpha_one_sided': ALPHA, 'bootstrap': {k: BOOT[k] for k in ('samples', 'seed', 'method', 'unit')}}
    return {'P': vhc.bootstrap(tables, BOOT), 'per_suite': {n: ev.arm_summary(tables[n], stats) for n in labels},
            'illegal': False}


def arena_verdict(block: dict, r3_ok: bool) -> str:
    if not r3_ok:
        return 'STOP_RUNTIME'
    if block['illegal']:
        return 'STOP_ILLEGAL'
    return 'PLAYED'


def arm_name(cand: str, label: str) -> str:
    return f'b4-{cand}_{label}_{cand}-S400_vs_champion-S400'


def arena_identity(eid: str, cand: str, label: str, suite: dict, seed: int, plan: dict, c: dict, device: str,
                   git: dict) -> dict:
    from analysis import tb_v3
    from analysis import tb_v3_bignet_b4 as b4f

    rt = plan['runtime']
    return {'format': 'v9-bignet-b4-arena-game-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid,
            'arena': cand, 'suite': label, 'suite_sha256': suite['sha256'], 'pairs': ARENA_PAIRS, 'seed': seed,
            'tested': {'name': cand, 'identity': plan['model']['identity']},
            'opponent': {'name': 'champion', 'identity': c['models']['champion']['identity']},
            'engine_id': tb_v3.ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH, 'runtime': rt,
            'runtime_hash': b4f.runtime_hash(rt, device), 'device': device, 'git': git, 'workers': WORKERS}


def arena_stage(args, root=ROOT, log=print, *, cand: str) -> dict:
    import h7c_arena as ar
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    stage = f'arena-{cand}'
    root = Path(root)
    c, sha, eid = begin(args, root, stage)
    plan = arena_plan(root, c, eid, cand)
    if isinstance(plan, str):
        return skipped(args, root, stage, c, sha, eid, plan, log)
    no_play_in_finish(args, stage)
    device = check_device(args)
    memory = preflight(args)
    suites_rec = committed_record(root, 'suites', eid)
    deps = [record_path(s) for s in STAGES[:STAGES.index(stage)]]
    g = guard(root, args, c, deps)
    git = g.start['git']
    rt = plan['runtime']
    sides = arena_sides(root, c, cand, plan, rt)
    sides5 = arena_sides(root, c, cand, plan, 'fast5')
    threads = getattr(args, 'threads_for_tests', False)
    arms, tables, r3 = {}, {}, {}
    for label, seed in seeds.ARENA_GAME_SEEDS[cand].items():
        meta, body = ls.suite_openings(root, suites_rec, label)
        openings = op.pick(body, ARENA_PAIRS, seed)
        name = arm_name(cand, label)
        identity = arena_identity(eid, cand, label, meta, seed, plan, c, device, git)
        sig = cli._sha_json(identity)
        tasks = ls.arm_tasks(name, seed, openings)
        ctx = {'models': {'candidate': sides['tested'], 'parent': sides['opponent']}, 'sides': sides,
               'device': device, 'signature': sig, 'arm': name}
        jsonl = runs_dir(root, stage, f'{label}.jsonl')
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        finished = ar.load_finished(jsonl, {t['key'] for t in tasks}, sig, log=log)
        cli.check_games(list(finished.values()), tasks, name, sig)
        check_arena_rows(list(finished.values()), sides, rt, device, f'{name} (resumed)')
        ls.terminate_last_line(jsonl)
        todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
        log(f'[bignet-b4] {name}: {len(tasks)} games ({len(finished)} done), {rt}', flush=True)
        started = perf_counter()
        with jsonl.open('a', encoding='utf-8') as fh:
            def keep(rows, name=name, sig=sig, tasks=tasks, fh=fh, finished=finished):
                cli.check_games(rows, tasks, name, sig)
                check_arena_rows(rows, sides, rt, device, name)
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                fh.flush()
            run_pool(rt, WORKERS, _arena_chunk, todo, f'b4-{stage}-{label}', on_result=keep,
                     threads_for_tests=threads, log=log)
        games = [finished[t['key']] for t in tasks]
        tables[label] = ev.pair_table(games, openings)
        arms[label] = {'name': name, 'seed': seed, 'suite': meta, 'signature': sig, 'identity': identity,
                       'jsonl': rel_of(root, jsonl), 'jsonl_sha256': file_sha256(jsonl),
                       'wall_seconds': round(perf_counter() - started, 1)}
        if not plan['r3']:
            r3[label] = dict(R3_SKIPPED)
            continue
        r3_tasks = [t for t in tasks if t['pair'] < R3_PAIRS]
        ctx5 = {**ctx, 'models': {'candidate': sides5['tested'], 'parent': sides5['opponent']}, 'sides': sides5}
        replay = run_pool('fast5', WORKERS, _arena_chunk, [{**t, 'context': ctx5} for t in r3_tasks],
                          f'b4-{stage}-{label}-r3', threads_for_tests=threads, log=log)
        cli.check_games(replay, tasks, name, sig)
        keys = [t['key'] for t in r3_tasks]
        r3[label] = r3_compare([finished[k] for k in keys], replay, keys, sides, sides5, rt, device)
        raw = runs_dir(root, stage, f'{label}_r3_fast5.jsonl.gz')
        r3[label]['raw'] = {'path': rel_of(root, raw),
                            'sha256': ls.jsonl_gz_write(raw, sorted(replay, key=lambda x: x['key']))}
    r3_ok = all(r['verdict'] in ('PASS', 'SKIPPED') for r in r3.values())
    block = arena_block(tables)
    rec = {'format': record_format(stage), **log_field(args, stage), **stamp(sha, eid, g.check()), 'device': device,
           'memory': memory, 'runtime': rt, 'certified': plan['certified'], 'r3_rule': plan['r3'], 'arms': arms,
           'r3': r3, 'r3_ok': r3_ok, 'tables': tables, 'block': block, 'verdict': arena_verdict(block, r3_ok)}
    if rec['verdict'] != 'PLAYED':
        rec['reason'] = 'R3: a fast5 replay differs or an identity fails' if not r3_ok else 'an illegal move'
    p1.publish(root / record_path(stage), rec)
    pb = block['P'] or {}
    log(f"[bignet-b4] {stage}: {rec['verdict']} P {pb.get('estimate')} "
        f"[{pb.get('lower_one_sided')}, {pb.get('upper_one_sided')}] p {pb.get('p_value')}", flush=True)
    return rec


# --- judge -----------------------------------------------------------------------------------------------------------
def holm(pvalues: dict) -> dict:
    """Holm over the family of two (draft 7): the smaller p against 0.0125, then the larger against 0.025; equal p:
    V first. name -> passed."""
    order = sorted(CANDIDATES, key=lambda n: (pvalues[n], CANDIDATES.index(n)))
    out = {n: False for n in CANDIDATES}
    for level, name in zip(HOLM, order):
        if pvalues[name] <= level:
            out[name] = True
        else:
            break
    return out


def judge_body(arenas: dict) -> dict:
    """Draft 7: any arena STOP stops the judge; else Holm, per-candidate classes and the generation verdict."""
    for cand in CANDIDATES:
        v = arenas[cand]['verdict']
        if is_stop(v):
            return {'verdict': v, 'reason': f'arena-{cand} recorded {v}: {arenas[cand].get("reason")}',
                    'candidates': None, 'holm': None, 'next_actor': None, 'marks': []}
    P = {n: (arenas[n]['block']['P'] if arenas[n]['verdict'] == 'PLAYED' else None) for n in CANDIDATES}
    pvalues = {n: (P[n]['p_value'] if P[n] is not None else 1.0) for n in CANDIDATES}
    passed = holm(pvalues)
    classes = {}
    for n in CANDIDATES:
        if P[n] is None:
            classes[n] = 'NOT_AVAILABLE'
        elif passed[n]:
            classes[n] = 'STRONGER'
        elif P[n]['upper_one_sided'] < 0:
            classes[n] = 'WEAKER'
        else:
            classes[n] = 'NOT_ESTABLISHED'
    stronger = [n for n in CANDIDATES if classes[n] == 'STRONGER']
    out = {'candidates': {n: {'class': classes[n], 'p_value': pvalues[n], 'P': P[n]} for n in CANDIDATES},
           'holm': {'levels': list(HOLM), 'order': sorted(CANDIDATES, key=lambda n: (pvalues[n], CANDIDATES.index(n))),
                    'passed': passed},
           'reason': None}
    if stronger:
        best = max(stronger, key=lambda n: (P[n]['estimate'], -CANDIDATES.index(n)))
        return {**out, 'verdict': 'GEN_STRONGER', 'next_actor': best, 'marks': []}
    marks = ['GEN_WEAKER'] if all(classes[n] == 'WEAKER' for n in CANDIDATES) else []
    return {**out, 'verdict': 'GEN_NOT_STRONGER', 'next_actor': None, 'marks': marks}


def judge_inputs(root: Path, eid: str) -> dict:
    return {n: committed_record(root, f'arena-{n}', eid) for n in CANDIDATES}


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'judge')
    g = guard(root, args, c, [record_path(s) for s in STAGES[:-1]])
    body = judge_body(judge_inputs(root, eid))
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, g.check()), **body}
    p1.publish(root / record_path('judge'), rec)
    cls = {n: x['class'] for n, x in (rec['candidates'] or {}).items()}
    log(f"[bignet-b4] judge: {rec['verdict']} {cls} next actor {rec.get('next_actor')} {rec['marks']}", flush=True)
    return rec


# --- verify ----------------------------------------------------------------------------------------------------------
def check_stamp(c: dict, eid: str, rec: dict, stage: str, root: Path, crel: str = CONTRACT) -> None:
    git = rec.get('git') or {}
    require(rec.get('format') == record_format(stage) and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{stage}: not a valid record from a clean commit')
    text = vhc.git_blob(root, git['commit'], crel).decode('utf-8')
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{stage}: contract file SHA mismatch')
    then = json.loads(text)
    require(p1.experiment_sha256(then) == eid and then['approved'].get(APPROVAL[stage]) is True,
            f'{stage}: {APPROVAL[stage]} was not approved at its commit')


def check_stop(rec: dict, stage: str) -> bool:
    require(rec.get('verdict') in VERDICTS[stage], f'{stage}: verdict {rec.get("verdict")!r}')
    if is_stop(rec['verdict']):
        require(isinstance(rec.get('reason'), str) and rec['reason'], f'{stage}: a stop without a reason')
        return True
    return False


def check_memory(rec: dict, stage: str) -> None:
    m = rec.get('memory')
    require(isinstance(m, dict) and set(m) == {'MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree', 'floor_kib'}
            and all(type(v) is int and v >= 0 for v in m.values()) and m['MemTotal'] >= m['floor_kib'],
            f'{stage}: the memory snapshot')
    require(m['floor_kib'] == MEM_MIN_KIB or rec.get('device') != DEVICE, f'{stage}: the memory floor')


def verify_prepare(root: Path, c: dict, rec: dict) -> None:
    from analysis import tb_v3_bignet as bn

    require(rec.get('device') in DEVICES, 'prepare: device')
    check_memory(rec, 'prepare')
    if check_stop(rec, 'prepare'):
        return
    x = rec['checked']
    require(x['champion']['model_hash'] == bn.model_hash(c['models']['champion']['identity'])
            and x['champion']['policy_arch'] == [128, 10] and x['champion']['value_head'] == [8, 128],
            'prepare: champion B')
    require(x['earlier']['b2_judge'] == 'CPU_POLICY_OK' and x['earlier']['b3_judge'] == 'BIGNET_STRONGER'
            and x['earlier']['champion_fast6_key'] == champion_key_fast6(c)
            and x['earlier']['fast6_runtime_hash'] == c['models']['b2_r1']['identity']['runtime_hash'],
            'prepare: earlier records / key')
    require(x['b2_r1_raw_sha256'] == c['models']['b2_r1']['raw_sha256']
            and x['evidence'] == {'fast6': 'PASS', 'fast7g': 'PASS'}, 'prepare: raw file / evidence')
    exp = c['data']['renjunet_cache']['expected']
    require(x['data']['renjunet_states'] == {s: exp[s]['states'] for s in ('train', 'val')}
            and all(type(v) is int and v > 0 for v in x['data']['h6_replay_rows'].values()), 'prepare: data')
    sm = x['smoke']
    require(sm['game_index'] == seeds.SMOKE_INDEX and type(sm['moves']) is int and sm['moves'] > 0
            and finite(sm['seconds_per_move']) and sm['seconds_per_move'] > 0, 'prepare: smoke game')


def verify_gate(root: Path, c: dict, eid: str, rec: dict, stage: str, files: bool) -> None:
    require(rec.get('device') in DEVICES, f'{stage}: device')
    check_memory(rec, stage)
    stopped = check_stop(rec, stage)
    if stage == 'g7':
        require(rec.get('certified_keys') == ([rec['worker']['cert_key']] if rec['verdict'] == 'G7_PASS' else []),
                'g7: certification keys')
    if stopped and 'identity' not in rec:
        return
    name, _, ident, worker = gate_plan(root, c, eid, stage, rec['device'])
    check_comparison(rec['comparison'], [G0_REF, name], len(gate_indices(stage)), stage)
    require(isinstance(rec.get('seed_problems'), list), f'{stage}: seed problems')
    require(rec['verdict'] == gate_verdict(stage, rec['comparison'], rec['seed_problems']),
            f'{stage}: verdict does not recompute')
    require(as_json(rec['identity']) == as_json(ident) and as_json(rec['worker']) == as_json(worker),
            f'{stage}: the pass and worker identities are not the contract\'s')
    if rec['verdict'] not in ('G0_PASS', 'G7_PASS'):
        require(isinstance(rec.get('reason'), str) and rec['reason'], f'{stage}: a failure without a reason')
    if files:
        rows = raw_passes(root, rec['raw']).get(name, [])
        got = gate_results(root, c, stage, name, rows, ident, worker)
        require(as_json(got) == as_json({k: rec.get(k) for k in got}), f'{stage}: does not recompute from its raw '
                                                                       'file')


def verify_selfplay(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    import h7c_selfplay as sp

    require(rec.get('verdict') == 'PLAYED' and rec.get('device') in DEVICES, 'selfplay: verdict / device')
    check_memory(rec, 'selfplay')
    rt = runtime_r(root, eid)
    keys = champion_keys(root, c, eid)
    side = champion_side(root, c, 'selfplay', rt, [keys[rt]])
    require(rec['runtime'] == rt and rec['certified_key'] == keys[rt] and rec['models'] == side['expected']
            and as_json(rec['side_info']) == as_json(expected_info(side, rec['device'])),
            'selfplay: runtime, key, models or side info are not the plan\'s')
    git = rec['generator_git']
    require(git == rec['git'] and git.get('dirty') is False and rec['generator_file'] == {'commit': git['commit'],
                                                                                          'dirty': False},
            'selfplay: the generator commit')
    require(list(rec['runs']) == [n for n, _, _ in SELFPLAY_RUNS], 'selfplay: runs')
    for name, run_seed, games in SELFPLAY_RUNS:
        r = rec['runs'][name]
        require(r['run_seed'] == run_seed and r['games'] == games and r['summary'].get('games') == games,
                f'selfplay {name}: seed / games')
        if files:
            p = root / r['jsonl']
            require(p.is_file() and file_sha256(p) == r['jsonl_sha256'], f'selfplay {name}: file')
            rows = ls.read_jsonl(p)
            ident = selfplay_identity(run_seed, side, rec['device'], git)
            require(sorted(x['game_index'] for x in rows) == list(range(games)), f'selfplay {name}: game list')
            require(all(all(x.get(k) == v for k, v in ident.items()) for x in rows), f'selfplay {name}: identity')
            require(not seed_problems({name: rows}, run_seed) and not any(x['truncated'] for x in rows),
                    f'selfplay {name}: seeds / truncated games')
            require(as_json(sp.summarize(sorted(rows, key=lambda x: x['game_index']))) == as_json(r['summary']),
                    f'selfplay {name}: summary')


def verify_labels(root: Path, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('verdict') == 'PASS', 'labels: verdict')
    want = {k: LABELS_SETTINGS[k] for k in ('from_ply', 'outcome_weight', 'proof_weight', 'prove_losses', 'vct1',
                                            'probe_game_min_ply', 'fast')}
    require(rec['settings'] == want, 'labels: settings')
    sp_rec = committed_record(root, 'selfplay', eid)
    games = sum(r['games'] for r in sp_rec['runs'].values())
    require(rec['summary'].get('games_in') == games, 'labels: not every self-play game')
    if files:
        for k in ('value_rows', 'policy_rows'):
            require(file_sha256(root / rec[k]) == rec[f'{k}_sha256'], f'labels: {k} changed')


def verify_split(root: Path, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('verdict') == 'PASS', 'split: verdict')
    lab = committed_record(root, 'labels', eid)
    v, p = rec['value'], rec['policy']
    require(sum(v['restored'].values()) + v['cross_split_with_other_flags']
            == sum(lab['summary']['value']['cross_split_masked'].values()), 'split: value rows lifted')
    require(p['restored'] + p['cross_split_with_other_flags']
            == lab['summary']['policy']['masked']['cross_split_duplicate'], 'split: policy rows lifted')
    require(set(k.split(':')[1] for k in p['unmasked']) <= POLICY_KINDS
            and {k.split(':')[0] for k in p['unmasked']} == {'train', 'val'}, 'split: policy kinds / splits')
    require(all(type(x) is int and x >= 0 for x in (v['val_rows_masked'], v['train_rows_labelled'],
                                                     v['val_rows_labelled'], rec['replay']['val_rows'],
                                                     rec['replay']['val_rows_dropped'], *p['val_masked'].values()))
            and v['train_rows_labelled'] > 0 and v['val_rows_labelled'] > 0, 'split: counts')
    if files:
        for path, want in ((v['rows'], v['rows_sha256']), (p['rows'], p['rows_sha256']),
                           (rec['replay']['keep']['path'], rec['replay']['keep']['sha256']),
                           (f"{rec['cache']['dir']}/manifest.json", rec['cache']['manifest_sha256'])):
            require(file_sha256(root / path) == want, f'split: {path} changed')


def check_candidate_meta(root: Path, c: dict, stage: str, cand: dict) -> None:
    meta = json.loads((root / cand['checkpoint']).with_name('best.json').read_text(encoding='utf-8'))
    n3 = c['models']['lineage']['n3_policy_checkpoint_sha256']
    if stage == 'train-v':
        require(meta.get('parent_h3_checkpoint_sha256') == n3
                and meta.get('parent_value_checkpoint_sha256') == c['models']['lineage']['b1b_value_checkpoint_sha256']
                and meta.get('trunk_frozen') is True and meta.get('policy_head_frozen') is True,
                'train-v: the V metadata (parent_h3 N3, parent_value B1 b, frozen trunk and policy head)')
    else:
        require(meta.get('parent_checkpoint_sha256') == n3 and meta.get('teacher_checkpoint_sha256') == n3
                and meta.get('policy_trained') is True and meta.get('value_trained') is False
                and meta['config'].get('channels') == 128 and meta['config'].get('blocks') == 10,
                'train-pv: the PV metadata (parent and teacher N3, policy only, 128 x 10)')


def check_train_inputs(root: Path, c: dict, eid: str, rec: dict, stage: str) -> None:
    """The trainer read the split stage's outputs and the contract's settings (records-only: hashes and settings)."""
    from hybrid import h7c_train as tr

    split = committed_record(root, 'split', eid)
    x = rec['inputs']
    if stage == 'train-v':
        require(x['cycle_labels_sha256'] == split['cache']['labels_sha256']
                and x['replay_val_keep_sha256'] == split['replay']['keep']['sha256']
                and x['replay_labels_sha256'] == REPLAY_ANCHOR_SHA, 'train-v: the inputs are not the split stage\'s')
        want = tr.ValueConfig.from_dict({**read_json(root, VALUE_CONFIG), 'device': rec['device']})
    else:
        require(x['policy_rows_sha256'] == split['policy']['rows_sha256'],
                'train-pv: the inputs are not the split stage\'s')
        require(x['renjunet'] == {s: c['data']['renjunet_cache']['expected'][s]['tensor_sha256']
                                  for s in ('train', 'val')}, 'train-pv: the RenjuNet cache')
        want = tr.PolicyConfig.from_dict({**read_json(root, POLICY_CONFIG), 'device': rec['device']})
    require(as_json(rec['config']) == as_json(tr.config_dict(want)), f'{stage}: the trainer settings')


def verify_train(root: Path, c: dict, eid: str, rec: dict, stage: str, files: bool) -> None:
    require(rec.get('device') in DEVICES, f'{stage}: device')
    if check_stop(rec, stage):
        require('candidate' not in rec, f'{stage}: a stop with a candidate')
        return
    require(rec['verdict'] == rec['result']['verdict'], f'{stage}: the verdict is not the trainer\'s')
    check_train_inputs(root, c, eid, rec, stage)
    champ = c['models']['champion']['identity']
    if stage == 'train-v':
        require(all(v == 0 for v in rec['result']['union_masking'].values()), 'train-v: union masking dropped rows')
        require({k: rec['inputs'][k] for k in ('value_checkpoint_sha256', 'value_metadata_sha256')}
                == {k: champ[k] for k in ('value_checkpoint_sha256', 'value_metadata_sha256')}, 'train-v: parent')
        path = c['models']['candidates']['v']['value']
    else:
        require(as_json(rec['pv_value']) == as_json(pv_value(root, c, eid)) and rec['replay'] == POLICY_REPLAY,
                'train-pv: the PV value or replay settings')
        require({k: rec['inputs'][k] for k in ('policy_checkpoint_sha256', 'policy_metadata_sha256')}
                == {k: champ[k] for k in ('policy_checkpoint_sha256', 'policy_metadata_sha256')}, 'train-pv: parent')
        path = c['models']['candidates']['pv']['policy']
    if rec['verdict'] == 'NO_CANDIDATE':
        require('candidate' not in rec, f'{stage}: a candidate without CANDIDATE')
        return
    cand = rec['candidate']
    require(cand['checkpoint'] == path, f'{stage}: the candidate is not at the contract path')
    if stage == 'train-pv':
        require(as_json(cand['value']) == as_json(rec['pv_value']), 'train-pv: the candidate value')
    if files:
        p = root / cand['checkpoint']
        require(file_sha256(p) == cand['checkpoint_sha256'] and file_sha256(p.with_name('best.json'))
                == cand['metadata_sha256'], f'{stage}: the candidate files are not the record\'s')
        check_candidate_meta(root, c, stage, cand)


def verify_r1(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('verdict') in VERDICTS['r1'], f"r1: verdict {rec.get('verdict')!r}")
    planned = candidates(root, c, eid)
    if not planned:
        require(rec['verdict'] == 'SKIPPED', 'r1: should be SKIPPED (no candidate)')
        return
    require(rec['verdict'] != 'SKIPPED' and rec.get('device') in DEVICES and rec['runtime'] == runtime_r(root, eid),
            'r1: should have run on R')
    check_memory(rec, 'r1')
    names = list(rec['candidates'])
    require(names == list(planned)[:len(names)] and names, 'r1: not the candidates in order')
    if len(names) < len(planned):
        require(is_stop(rec['candidates'][names[-1]]['verdict']), 'r1: a candidate left out without a stop')
    plans = r1_plan(root, c, eid, rec['device'])
    for name in names:
        out = rec['candidates'][name]
        require(out.get('verdict') in R1_VERDICTS, f'r1 {name}: verdict')
        if is_stop(out['verdict']) and 'identities' not in out:
            require(isinstance(out.get('reason'), str) and out['reason'] and out.get('certified_keys') == [],
                    f'r1 {name}: a stop without a reason')
            continue
        entry = plans[name]
        check_comparison(out['comparison'], entry['passes'], len(seeds.R1_INDICES), f'r1 {name}')
        require(isinstance(out.get('seed_problems'), list), f'r1 {name}: seed problems')
        v = comparison_verdict([out['comparison']])
        want = 'STOP_RUNTIME' if out['seed_problems'] else {'PASS': 'R1_PASS', 'FAIL': 'R1_FAIL'}.get(v, v)
        require(out['verdict'] == want, f'r1 {name}: verdict does not recompute')
        require(as_json(out['identities']) == as_json(entry['identities'])
                and as_json(out['workers']) == as_json(entry['workers']), f'r1 {name}: identities')
        require(out['certified_keys'] == ([entry['workers'][entry['passes'][1]]['cert_key']]
                                          if out['verdict'] == 'R1_PASS' else []), f'r1 {name}: keys')
        if files:
            got = r1_outcome(name, entry, raw_passes(root, out['raw']))
            require(as_json(got) == as_json({k: out.get(k) for k in got}), f'r1 {name}: does not recompute')
    require(rec['verdict'] == r1_stage_verdict(rec['candidates']), 'r1: the stage verdict')


def recompute_arena(root: Path, c: dict, rec: dict, cand: str, plan: dict) -> dict:
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    device, rt = rec['device'], plan['runtime']
    sides, sides5 = arena_sides(root, c, cand, plan, rt), arena_sides(root, c, cand, plan, 'fast5')
    tables, r3 = {}, {}
    for label, arm in rec['arms'].items():
        p = root / arm['jsonl']
        require(p.is_file() and file_sha256(p) == arm['jsonl_sha256'], f'{p}: missing or SHA changed')
        require(cli._sha_json(arm['identity']) == arm['signature'], f'{label}: the signature is not its identity')
        suite = root / arm['suite']['path']
        require(suite.is_file() and file_sha256(suite) == arm['suite']['sha256'], f'{suite}: not the recorded suite')
        openings = op.pick(json.loads(suite.read_text(encoding='utf-8')), ARENA_PAIRS, arm['seed'])
        tasks = ls.arm_tasks(arm['name'], arm['seed'], openings)
        rows = ls.read_jsonl(p)
        cli.check_games(rows, tasks, arm['name'], arm['signature'])
        games = ls.check_game_list(rows, tasks, runtime_worker(rt, device), f'{label} {rt}')
        check_arena_rows(rows, sides, rt, device, f'{label} {rt}')
        tables[label] = ev.pair_table([games[t['key']] for t in tasks], openings)
        if not plan['r3']:
            r3[label] = dict(R3_SKIPPED)
            continue
        raw = root / rec['r3'][label]['raw']['path']
        require(raw.is_file() and file_sha256(raw) == rec['r3'][label]['raw']['sha256'], f'{raw}: R3 raw changed')
        replay = ls.jsonl_gz_read(raw)
        cli.check_games(replay, tasks, arm['name'], arm['signature'])
        got = [g.get('key') for g in replay]
        require(len(got) == len(set(got)), f'{label}: R3 replay games in the file twice')
        keys = [t['key'] for t in tasks if t['pair'] < R3_PAIRS]
        r3[label] = r3_compare([games[k] for k in keys if k in games], replay, keys, sides, sides5, rt, device)
    r3_ok = all(r['verdict'] in ('PASS', 'SKIPPED') for r in r3.values())
    block = arena_block(tables)
    return {'tables': tables, 'block': block, 'r3': r3, 'r3_ok': r3_ok, 'verdict': arena_verdict(block, r3_ok)}


def verify_arena(root: Path, c: dict, eid: str, rec: dict, cand: str, files: bool) -> None:
    from hybrid import h7r_openings as op

    stage = f'arena-{cand}'
    require(rec.get('verdict') in VERDICTS[stage], f'{stage}: verdict {rec.get("verdict")!r}')
    plan = arena_plan(root, c, eid, cand)
    if isinstance(plan, str):
        require(rec['verdict'] == 'SKIPPED' and rec.get('reason') == plan, f'{stage}: the plan does not recompute')
        return
    require(rec['verdict'] != 'SKIPPED' and rec.get('device') in DEVICES, f'{stage}: should have played')
    check_memory(rec, stage)
    require(rec['runtime'] == plan['runtime'] and rec['certified'] == plan['certified']
            and rec['r3_rule'] is plan['r3'], f'{stage}: runtime, keys or R3 rule are not the plan\'s')
    labels = list(seeds.ARENA_GAME_SEEDS[cand])
    require(list(rec['arms']) == labels and all(rec['arms'][lb]['seed'] == sd
                                                for lb, sd in seeds.ARENA_GAME_SEEDS[cand].items()),
            f'{stage}: not the registered suites and seeds')
    suites_rec = committed_record(root, 'suites', eid)
    picked = {}
    for label, seed in seeds.ARENA_GAME_SEEDS[cand].items():
        arm, meta = rec['arms'][label], suites_rec['suites'][label]
        require(arm['suite'] == meta and meta['path'] == suite_path(label), f'{stage} {label}: not the suite')
        want = arena_identity(eid, cand, label, meta, seed, plan, c, rec['device'], rec['git'])
        require(as_json(arm['identity']) == as_json(want), f'{stage} {label}: the identity does not recompute')
        require(arm['name'] == arm_name(cand, label), f'{stage} {label}: not the planned arm')
        _, body = ls.suite_openings(root, suites_rec, label)
        picked[label] = op.pick(body, ARENA_PAIRS, seed)
    require(list(rec.get('r3') or {}) == labels, f'{stage}: R3 is not of the two suites')
    for label in labels:
        if plan['r3']:
            check_comparison(rec['r3'][label], ['fast5', plan['runtime']], 2 * R3_PAIRS, f'{stage} R3 {label}')
        else:
            require(rec['r3'][label] == R3_SKIPPED, f'{stage} R3 {label}: should be SKIPPED (fast5 arena)')
    check_tables(rec.get('tables'), picked, stage)
    require(as_json(arena_block(rec['tables'])) == as_json(rec['block']), f'{stage}: the block does not recompute '
                                                                          'from its pair tables')
    require(rec['r3_ok'] == all(rec['r3'][lb]['verdict'] in ('PASS', 'SKIPPED') for lb in labels)
            and rec['verdict'] == arena_verdict(rec['block'], rec['r3_ok']), f'{stage}: the verdict')
    if files:
        again = recompute_arena(root, c, rec, cand, plan)
        for label, r in again['r3'].items():
            for k in ('verdict', 'failure', 'reasons', 'passes'):
                require(as_json(r.get(k)) == as_json(rec['r3'][label].get(k)),
                        f'{stage} R3 {label}: {k} does not recompute')
        require(as_json(again['tables']) == as_json(rec['tables']), f'{stage}: the pair tables do not recompute')
        require(again['r3_ok'] == rec['r3_ok'] and as_json(again['block']) == as_json(rec['block'])
                and again['verdict'] == rec['verdict'], f'{stage}: R3, the block or the verdict does not recompute')


def check_tables(tables, openings: dict, what: str) -> None:
    b3.check_tables(tables, openings, what)


def verify_judge(root: Path, eid: str, rec: dict) -> None:
    require(rec.get('verdict') in VERDICTS['judge'], f"judge: verdict {rec.get('verdict')!r}")
    want = judge_body(judge_inputs(root, eid))
    require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'judge: does not recompute')


def verify_stage(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, committed_only: bool = True,
                 files: bool = True) -> dict:
    root = Path(root)
    rel = record_path(stage)
    path = root / rel
    require(path.is_file() and (committed(path, root) or not committed_only), f'{rel}: the {stage} record is not '
                                                                             'committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    check_stamp(c, eid, rec, stage, root, crel)
    if stage == 'prepare':
        verify_prepare(root, c, rec)
    elif stage in ('g0', 'g7'):
        verify_gate(root, c, eid, rec, stage, files)
    elif stage == 'suites':
        check_suites_record(root, rec, c)
    elif stage == 'selfplay':
        verify_selfplay(root, c, eid, rec, files)
    elif stage == 'labels':
        verify_labels(root, eid, rec, files)
    elif stage == 'split':
        verify_split(root, eid, rec, files)
    elif stage in ('train-v', 'train-pv'):
        verify_train(root, c, eid, rec, stage, files)
    elif stage == 'r1':
        verify_r1(root, c, eid, rec, files)
    elif stage in ('arena-v', 'arena-pv'):
        verify_arena(root, c, eid, rec, stage.split('-')[1], files)
    elif stage == 'judge':
        verify_judge(root, eid, rec)
    return rec


def verify_prior(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, files: bool = True) -> None:
    """Every earlier stage's record verifies; the chain stages must have passed."""
    for s in STAGES[:STAGES.index(stage)]:
        rec = verify_stage(root, c, eid, s, crel, files=files)
        if s in CHAIN:
            require(rec.get('verdict') in PASSED[s], f'{s} recorded {rec.get("verdict")}: no later stage is valid')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(getattr(args, 'contract', None), root)
    crel = contract_rel(args, root)
    files = not getattr(args, 'records_only', False)
    verify_prior(root, c, eid, args.stage, crel, files)
    rec = verify_stage(root, c, eid, args.stage, crel, committed_only=False, files=files)
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare,
               'g0': lambda a, root=ROOT, log=print: gate_stage(a, root, log, stage='g0'),
               'g7': lambda a, root=ROOT, log=print: gate_stage(a, root, log, stage='g7'),
               'suites': suites_stage, 'selfplay': selfplay_stage, 'labels': labels_stage, 'split': split_stage,
               'train-v': train_v_stage, 'train-pv': train_pv_stage, 'r1': r1_stage,
               'arena-v': lambda a, root=ROOT, log=print: arena_stage(a, root, log, cand='v'),
               'arena-pv': lambda a, root=ROOT, log=print: arena_stage(a, root, log, cand='pv'),
               'judge': judge_stage}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument('--contract', default=None)
        p.add_argument('--log-name', default=None)
        p.add_argument('--device', default=DEVICE)
        p.add_argument('--finish', action='store_true', help='refuse to play (the runner\'s finish mode)')
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pv.add_argument('--records-only', action='store_true', help='skip checks that need runs/')
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args(argv)
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': p1.experiment_sha256(body)}), flush=True)
        return 0
    import torch
    torch.set_num_threads(THREADS)
    try:
        out = verify(args) if args.cmd == 'verify' else STAGE_FUNCS[args.cmd](args, ROOT)
    except MemoryShort as exc:
        print(f'[bignet-b4] {exc}', flush=True)
        return EXIT_MEMORY
    except WorkerStall as exc:
        print(f'[bignet-b4] STOP_STALL: {exc} (no record; the finished games are kept: run the runner again to '
              'resume)', flush=True)
        return EXIT_STALL
    print(json.dumps({k: out.get(k) for k in ('verdict', 'exit_code', 'log_name') if k in out} or
                     {'stage': args.cmd, 'published': record_path(args.cmd)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
