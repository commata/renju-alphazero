"""BIGNET-VR-1: is VW (N3 policy + the BIGNET-DIAG-1 VW value head) stronger than champion B (N3 + B1 b) at S400?

Contract draft: ``docs/h7r/v9/BIGNET-VR-1-draft.md`` (v2; every section 9 decision approved 2026-12-28 23:51 KST).
The engine is TB-V3 unchanged; the models and runtimes come through ``analysis.tb_v3_bignet_vr`` (draft 4), which
imports the BIGNET-B4-1 factory. No self-play and no training: VW is the checkpoint BIGNET-DIAG-1 recorded. The
runtime R of the arenas is fast7g after r1's R1_PASS, else fast5 on both sides. Every stage publishes a record.

    prepare        contract, sources, seeds, memory; the champion and VW files against the records; BIGNET-B4-1 g7
                   (G7_PASS) and BIGNET-DIAG-1 train / judge (DONE, VW VALUE_PROMISING) verified records-only by their
                   tools; today's fast7g runtime hash the one g7 recorded and the recomputed champion key among g7's
                   keys; the g7 raw file; the fast6 / fast7g records; an empty runs folder; then a one-game smoke test
                   of champion B on fast7g (seed 8800, game 70; never data)
    g0             the new factory's champion B on fast7g (value caches cleared between games) against the B4 g7 raw
                   games 10-29; any failure STOP_RUNTIME
    r1             VW on fast5 and on fast7g, G2 games 10-69: R1_PASS (R = fast7g), R1_FAIL (both arena sides on
                   fast5, R3 SKIPPED), STOP_RUNTIME / STOP_ILLEGAL
    suites         O1-vr-d (200), O1-vr-a, O1-vr-b (600 each): no symmetry class shared with B4's exclusion list, a
                   contract sample or each other
    arena-dev      VW vs champion B, S400, 200 pairs on O1-vr-d, R3 on pairs 0-9 (fast5)
    judge-dev      DEV_PASS when the point estimate P > 0, else DEV_FAIL
    arena-confirm  DEV_PASS: 600 pairs on O1-vr-a and on O1-vr-b, R3 per suite; DEV_FAIL: SKIPPED (no games)
    judge          NOT_STRONGER_DEV (DEV_FAIL), STRONGER (p <= 0.025), WEAKER (upper 97.5th percentile < 0), else
                   NOT_ESTABLISHED

A STOP in any stage from prepare to arena-confirm ends the contract there (the runner stops; no later stage). Long-run
stability as BIGNET-B4-1 (draft 8.1 there): value caches cleared after every game, memory figures in the progress
lines, a memory pre-flight in every playing stage (MemTotal below 18 GiB: exit 2, no record) and a stall watch (30
minutes without a finished game, or a broken pool: workers killed, exit 3, no record); a rerun resumes.

    python scripts/bignet_vr.py write-contract      # after the code review; approvals all false
    bash scripts/bignet_vr_run.sh                   # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bignet_b4 as b4  # noqa: E402  (imported only: a finished contract's source)
import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402
import learn_scale as ls  # noqa: E402
import value_head_confirm as vhc  # noqa: E402
from hybrid import bignet_vr_seeds as seeds  # noqa: E402

FORMAT = 'v9-bignet-vr-contract-v1'
CONTRACT_ID = 'BIGNET-VR-1'
D = 'docs/h7r/v9/BIGNET-VR-1'
CONTRACT = f'{D}/bignet-vr-contract.json'
DRAFT = 'docs/h7r/v9/BIGNET-VR-1-draft.md'
TASK = 'docs/agents/tasks/T-025-bignet-vr.md'
RUNS = 'runs/h7r/BIGNET-VR-1'
DIAG_D = 'docs/h7r/v9/BIGNET-DIAG-1'
DIAG_CONTRACT = f'{DIAG_D}/bignet-diag-contract.json'
DIAG_RESULT = 'docs/h7r/v9/BIGNET-DIAG-1-result.md'
B4_RESULT = 'docs/h7r/v9/BIGNET-B4-1-result.md'
B4_G7 = f'{b4.D}/g7.json'
DIAG_RECORDS = {s: f'{DIAG_D}/{s}.json' for s in ('train', 'judge')}

DEVICE = b4.DEVICE
DEVICES = (DEVICE,)            # tests add 'cpu'
WORKERS = b4.WORKERS
THREADS = b4.THREADS
CYCLE = seeds.CYCLE
MODEL_KEYS = b4.MODEL_KEYS
POLICY_KEYS = ('policy_checkpoint_sha256', 'policy_metadata_sha256')
VALUE_KEYS = ('value_checkpoint_sha256', 'value_metadata_sha256')
R3_PAIRS = b4.R3_PAIRS
ALPHA = 0.025
ARENAS = {   # arena -> its suites and pairs per suite (draft 5)
    'dev': {'stage': 'arena-dev', 'pairs': seeds.SUITE_COUNTS['vr-d'], 'labels': list(seeds.ARENA_GAME_SEEDS['dev'])},
    'confirm': {'stage': 'arena-confirm', 'pairs': seeds.SUITE_COUNTS['vr-a'],
                'labels': list(seeds.ARENA_GAME_SEEDS['confirm'])},
}
BOOT_BASE = {'samples': seeds.BOOTSTRAP_SAMPLES, 'seed': seeds.BOOTSTRAP_SEED, 'method': 'percentile',
             'unit': 'opening pair'}
SUITE_DIR = b4.SUITE_DIR
SUITE_RULE = b4.SUITE_RULE
FIXED_SUITES = b4.FIXED_SUITES + tuple(f'{SUITE_DIR}/O1-{lb}.json' for lb, _ in b4.seeds.SUITE_ORDER)
CONTRACT_DIRS = b4.CONTRACT_DIRS + (b4.D, DIAG_D)
MEM_MIN_KIB = b4.MEM_MIN_KIB
STALL_SECONDS = b4.STALL_SECONDS
EXIT_MEMORY = b4.EXIT_MEMORY
EXIT_STALL = b4.EXIT_STALL

STAGES = ('prepare', 'g0', 'r1', 'suites', 'arena-dev', 'judge-dev', 'arena-confirm', 'judge')
CHAIN = STAGES[:-1]          # a stop here ends the contract (no later stage runs)
APPROVALS = ('prepare', 'run')
APPROVAL = {'prepare': 'prepare', **{s: 'run' for s in STAGES[1:]}}
PASSED = {'prepare': ('PASS',), 'g0': ('G0_PASS',), 'r1': ('R1_PASS', 'R1_FAIL'), 'suites': ('PASS',),
          'arena-dev': ('PLAYED',), 'judge-dev': ('DEV_PASS', 'DEV_FAIL'), 'arena-confirm': ('PLAYED', 'SKIPPED')}
VERDICTS = {
    'prepare': ('PASS', 'STOP_RUNTIME'),
    'g0': ('G0_PASS', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'r1': ('R1_PASS', 'R1_FAIL', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'suites': ('PASS',),
    'arena-dev': ('PLAYED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'judge-dev': ('DEV_PASS', 'DEV_FAIL'),
    'arena-confirm': ('PLAYED', 'SKIPPED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'judge': ('NOT_STRONGER_DEV', 'STRONGER', 'WEAKER', 'NOT_ESTABLISHED'),
}
SOURCES = (
    'scripts/bignet_vr.py',
    'src/analysis/tb_v3_bignet_vr.py',
    'src/hybrid/bignet_vr_seeds.py',
    'scripts/bignet_diag.py',
    'src/hybrid/bignet_diag_seeds.py',
    'src/hybrid/bignet_b4_seeds.py',
    *[s for s in b4.SOURCES if s != 'src/hybrid/bignet_b4_seeds.py'],
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'models', 'gate', 'suites',
        'arena', 'rules', 'seeds', 'stability', 'stages', 'output', 'sources', 'scope'}


# --- small helpers ---------------------------------------------------------------------------------------------------
as_json = b4.as_json
read_json = b4.read_json
read_jsonl_gz = b4.read_jsonl_gz
finite = b4.finite
stop_kind = b4.stop_kind
comparison_reason = b4.comparison_reason
comparison_verdict = b4.comparison_verdict
check_comparison = b4.check_comparison
raw_rows = b4.raw_rows
digest = b4.digest
MemoryShort = b4.MemoryShort
WorkerStall = b4.WorkerStall
memory_preflight = b4.memory_preflight
run_pool = b4.run_pool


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
    return f'v9-bignet-vr-{stage}-v1'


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


def boot_of(arena: str) -> dict:
    """The bootstrap of one arena: its suites as strata (50:50 in the confirmation)."""
    labels = sorted(ARENAS[arena]['labels'])
    return {**BOOT_BASE, 'labels': labels, 'suite_weights': ':'.join(['50'] * len(labels)) if len(labels) > 1
            else 'one suite'}


# --- suite exclusions (BIGNET-B4-1's method with this contract's suites and B4's list) -------------------------------
def exclusion_sources_at(root: Path, commit: str) -> list[dict]:
    """The exclusion list at ``commit`` (read from git): every opening suite of ``SUITE_DIR`` except this contract's
    own, then every contract sample (``*contract*.json``) of ``CONTRACT_DIRS``, each with the SHA-256 of its bytes
    there. Every suite BIGNET-B4-1 excluded and its own two suites must be among them."""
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
def vw_pair(root: Path, champion: dict) -> dict:
    """VW: champion B's N3 policy with the value BIGNET-DIAG-1 train recorded for ``vw`` (its CANDIDATE)."""
    rec = read_json(root, DIAG_RECORDS['train'])
    vw = rec['candidates']['vw']
    require(rec.get('verdict') == 'DONE' and vw.get('verdict') == 'CANDIDATE', 'BIGNET-DIAG-1 train: VW is no '
                                                                               'candidate')
    cand = vw['candidate']
    ident = {**{k: champion['identity'][k] for k in POLICY_KEYS},
             'value_checkpoint_sha256': cand['checkpoint_sha256'], 'value_metadata_sha256': cand['metadata_sha256']}
    return {'policy': champion['policy'], 'value': cand['checkpoint'], 'identity': ident}


def g7_entry(root: Path) -> dict:
    """What this contract uses of the BIGNET-B4-1 g7 record: champion B's fast7g key, its runtime hash, the pass and
    worker identities and the raw file of the 60 games."""
    rec = read_json(root, B4_G7)
    require(rec.get('verdict') == 'G7_PASS' and len(rec.get('certified_keys') or []) == 1,
            'BIGNET-B4-1 g7 did not certify champion B on fast7g')
    return {'record': B4_G7, 'verdict': rec['verdict'], 'certified_keys': list(rec['certified_keys']),
            'runtime_hash': rec['identity']['runtime_hash'], 'identity': rec['identity'], 'worker': rec['worker'],
            'raw': dict(rec['raw'])}


def contract_body(root=ROOT, exclude=True) -> dict:
    from analysis import tb_v3_bignet_vr as vrf

    root = Path(root)
    champ = b4.champion_pair(root)
    basis = {'b4_contract': b4.CONTRACT, 'b4_g7': B4_G7, 'b4_result': B4_RESULT, 'diag_contract': DIAG_CONTRACT,
             **{f'diag_{k}': v for k, v in DIAG_RECORDS.items()}, 'diag_result': DIAG_RESULT}
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'BIGNET-DIAG-1 VALUE-RECIPE: VW (N3 policy + the value head retrained with proof weight 0.3) meets '
                   'champion B (N3 + B1 b) at S400, first in a 200-pair development arena (pass if P > 0), then in a '
                   'new 1,200-pair confirmation arena (one-sided alpha 0.025). Never a promotion',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'task': TASK,
                  'approval': 'user 2026-12-28 23:51 KST: all seven section 9 decisions as recommended (draft 9.1)'},
        'basis': {k: {'path': p, 'sha256': file_sha256(root / p)} for k, p in basis.items()},
        'models': {'champion': champ, 'lineage': b4.lineage_of(root), 'vw': vw_pair(root, champ),
                   'b4_g7': g7_entry(root)},
        'gate': {'factory': 'analysis.tb_v3_bignet_vr', 'factor': vrf.FACTOR, 'runtimes': list(vrf.RUNTIMES),
                 'roles': list(vrf.ROLES), 'b4_roles': dict(vrf.B4_ROLE), 'policy_arch': vrf.POLICY_ARCH,
                 'value_head': vrf.VALUE_HEAD,
                 'stages': {s: {r: list(x) for r, x in rows.items()} for s, rows in vrf.GATE.items()},
                 'cert_stages': list(vrf.CERT_STAGES),
                 'cert_key': 'tb_v3_bignet.cert_key: SHA-256 of {models (4 SHA-256), runtime, runtime_hash, '
                             'factor 8}; champion B fast7g: the BIGNET-B4-1 g7 key, recomputed with today\'s fast7g '
                             'runtime hash; VW fast7g: its r1 key; fast5: no key',
                 'runtime_r': 'r1 R1_PASS: fast7g; R1_FAIL: fast5 on both sides (R3 SKIPPED)'},
        'suites': {'order': [list(x) for x in seeds.SUITE_ORDER], 'counts': dict(seeds.SUITE_COUNTS),
                   'rule': SUITE_RULE, 'seed_policy': seeds.POLICY,
                   'distinct': 'no symmetry class (position under the 8 symmetries, transposition-free) shared with '
                               'an excluded file or between the three suites',
                   'exclude': exclusion_body(root) if exclude else None},
        'arena': {'tested': 'VW (S400)', 'opponent': 'champion B (S400)',
                  'arenas': {a: {'stage': x['stage'], 'pairs_per_suite': x['pairs'], 'suites': x['labels'],
                                 'seeds': seeds.ARENA_GAME_SEEDS[a], 'bootstrap': boot_of(a)}
                             for a, x in ARENAS.items()},
                  'r3_pairs_per_suite': R3_PAIRS, 'device': DEVICE, 'workers': WORKERS,
                  'runtime': 'R on both sides; both on fast5 after r1 R1_FAIL (R3 then SKIPPED)',
                  'rows': 'every game: both sides\' role, loaded models, budget, runtime, runtime hash, factor and '
                          'certification key read from the built agents, checked against the plan',
                  'stats': {'p_value': 'p = (1 + #{P* <= 0}) / (1 + B)', 'alpha_one_sided': ALPHA}},
        'rules': {
            'order': 'prepare, g0, r1, suites, arena-dev, judge-dev, arena-confirm (a stop or a failed chain verdict '
                     'ends the contract), judge',
            'g0': 'champion B fast7g (caches cleared between games) vs the BIGNET-B4-1 g7 raw games 10-29; any '
                  'failure STOP_RUNTIME',
            'r1': 'VW fast5 vs fast7g, G2 games 10-69: R1_PASS (R fast7g) / R1_FAIL (R fast5) / STOP_RUNTIME / '
                  'STOP_ILLEGAL',
            'judge_dev': 'DEV_PASS when the arena-dev point estimate P > 0, else DEV_FAIL (a filter: no claim)',
            'arena_confirm': 'DEV_FAIL: SKIPPED with reason DEV_FAIL, no games',
            'judge': ['DEV_FAIL: NOT_STRONGER_DEV',
                      'p <= 0.025 (one-sided, nominal, one candidate: no Holm): STRONGER',
                      'else upper 97.5th percentile < 0: WEAKER',
                      'else NOT_ESTABLISHED',
                      'the development arena never enters the confirmation verdict'],
            'stronger': 'N3 + VW is the big-network champion of later contracts (never canonical)',
            'alpha_one_sided': ALPHA, 'nominal': True},
        'seeds': {'g2': {'seed': seeds.G2_SEED, 'cycle': CYCLE, 'g0': [seeds.G0_INDICES.start, seeds.G0_INDICES.stop],
                         'r1': [seeds.R1_INDICES.start, seeds.R1_INDICES.stop], 'smoke': seeds.SMOKE_INDEX},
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
        'scope': 'arena only: never canonical; the web, benchmarks and analysis.canonical unchanged; no self-play, no '
                 'training; RenjuNet-derived data and models stay under data/ and runs/',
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


def publish(root: Path, stage: str, rec: dict, log) -> dict:
    p1.publish(Path(root) / record_path(stage), rec)
    log(f"[bignet-vr] {stage} {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


# --- keys and sides --------------------------------------------------------------------------------------------------
def champion_key(c: dict) -> str:
    """Champion B's fast7g key: the BIGNET-B4-1 g7 key (prepare recomputes it with today's runtime hash)."""
    return c['models']['b4_g7']['certified_keys'][0]


def side_of(root: Path, stage: str, role: str, runtime: str, model: dict, lineage: dict, certified=()) -> dict:
    return b4.side_of(root, stage, role, runtime, model, lineage, certified)


def champion_side(root: Path, c: dict, stage: str, runtime: str, certified=()) -> dict:
    return side_of(root, stage, 'champion', runtime, c['models']['champion'], c['models']['lineage'], certified)


def vw_side(root: Path, c: dict, stage: str, runtime: str, certified=()) -> dict:
    return side_of(root, stage, 'vw', runtime, c['models']['vw'], c['models']['lineage'], certified)


expected_info = b4.expected_info
runtime_worker = b4.runtime_worker
expected_worker = b4.expected_worker


def pass_identity(eid: str, name: str, side: dict, device: str, run_seed: int) -> dict:
    import h7c_selfplay as sp

    from analysis import tb_v3_bignet_vr as vrf

    ident = {**sp.run_identity(CYCLE, run_seed, side['expected'], device), 'experiment_sha256': eid,
             'bignet_vr_pass': name, 'budget_factor': vrf.FACTOR}
    if side['runtime'] != 'fast5':
        ident.update(runtime=side['runtime'], runtime_hash=vrf.runtime_hash(side['runtime'], device))
    return ident


def tasks_of(identity: dict, side: dict, device: str, run_seed: int, indices, **extra) -> list[dict]:
    import h7c_selfplay as sp

    return [{'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(run_seed, CYCLE, i),
             'opening_seed': sp.opening_seed(run_seed, CYCLE, i), 'side': side, 'device': device,
             'expect': expected_info(side, device), **extra} for i in indices]


# --- worker side (the B4 worker state: ``bignet_b4._init_worker`` puts each worker on its runtime) --------------------
def make_side(side: dict, seed: int, device: str, expect: dict | None = None):
    """One agent in a runtime-pure worker, built by this contract's factory; its info read back from the built agent
    must be ``expect``."""
    from analysis import tb_v3_bignet_vr as vrf

    w = b4._W
    require(w.get('runtime') == side['runtime'], f"a {side.get('runtime')} side in a {w.get('runtime')} worker")
    agent = vrf.make_agent(side['stage'], side['role'], side['runtime'], side['policy'], side['value'], seed, device,
                           expected=side['expected'], lineage=side['lineage'],
                           certified=frozenset(side.get('certified', ())))
    if expect is not None:
        got = vrf.side_info(agent)
        require(as_json(got) == as_json(expect), f'the built {side["role"]} agent is not the planned one: {got}')
    w['agent'] = agent
    return agent


def _game_chunk(tasks: list[dict]) -> list[dict]:
    """Gate games (smoke, g0, r1): the row with the worker identity read from the worker."""
    import h7c_selfplay as sp

    out = []
    for t in tasks:
        b4._W.pop('agent', None)
        try:
            row = sp.play_game(t, make_agent=lambda seed, t=t: make_side(t['side'], seed, t['device'], t['expect']))
            out.append({**row, 'worker_identity': b4.worker_info(t['device'])})
        finally:
            b4._end_game()
    return out


def _arena_chunk(tasks: list[dict]) -> list[dict]:
    """Arena games (``h7c_arena.play_game``): each side built by the factory, its info read from the built agent."""
    import h7c_arena as ar

    from analysis import tb_v3_bignet_vr as vrf

    out = []
    for t in tasks:
        ctx = t['context']
        b4._W.pop('agent', None)
        seen: dict = {'tested': [], 'opponent': []}

        def build(role, seed, ctx=ctx, seen=seen):
            agent = make_side(ctx['sides'][role], seed, ctx['device'])
            info = vrf.side_info(agent)
            if info not in seen[role]:
                seen[role].append(info)
            return agent
        try:
            game = ar.play_game(t, make_tested=lambda _, seed: build('tested', seed),
                                make_opponent=lambda seed: build('opponent', seed), max_plies=t.get('max_plies'))
            out.append({**game, 'arm': ctx['arm'], 'opening_id': t['opening_id'], 'sides': seen,
                        'worker_identity': b4.worker_identity(ctx['device'])})
        finally:
            b4._end_game()
    return out


def run_pass(runtime: str, tasks: list[dict], label: str, workers: int, log=print, **kw) -> tuple[list[dict], float]:
    started = perf_counter()
    rows = run_pool(runtime, workers, _game_chunk, tasks, label, log=log, **kw)
    return rows, round(perf_counter() - started, 1)


def compare(passes: dict, identities: dict, workers: dict, want: list) -> dict:
    return ls.compare_passes(passes, identities, workers, 'game_index', want)


def seed_problems(passes: dict, run_seed: int) -> list[str]:
    """Every game's derived seeds recomputed from the run seed and its index."""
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


def write_raw(path: Path, rows: list[dict]) -> str:
    return ls.jsonl_gz_write(path, sorted(rows, key=lambda r: (r['bignet_vr_pass'], r['game_index'])))


def raw_passes(root: Path, raw: dict) -> dict:
    path = Path(root) / raw['path']
    require(path.is_file() and file_sha256(path) == raw['sha256'], f"{raw['path']}: missing or not the recorded file")
    out: dict = {}
    for r in read_jsonl_gz(path):
        out.setdefault(r['bignet_vr_pass'], []).append(r)
    return out


G7_PASS_NAME = 'g7-fast7g'


def reference_rows(root: Path, c: dict, indices) -> list[dict]:
    """The recorded fast7g games ``indices`` of the BIGNET-B4-1 g7 run, from the raw file whose SHA-256 the contract
    pins; every index exactly once."""
    want = set(indices)
    m = c['models']['b4_g7']
    rows = [r for r in raw_rows(root, m['raw']['path'], m['raw']['sha256'], 'BIGNET-B4-1 g7')
            if r.get('bignet_b4_pass') == G7_PASS_NAME and r.get('game_index') in want]
    got = sorted(r['game_index'] for r in rows)
    require(got == sorted(want), f'B4 g7 raw: games {min(want)}-{max(want)} are not each there once')
    return rows


# --- prepare ---------------------------------------------------------------------------------------------------------
def check_earlier(root: Path, c: dict, device: str) -> dict:
    """BIGNET-B4-1 g7 (G7_PASS) and BIGNET-DIAG-1 train / judge (DONE) verified records-only by their tools, VW the
    judge's VALUE_PROMISING candidate and the train record's checkpoint, the g7 entry the contract's, and today's
    fast7g runtime hash with the recomputed champion key the ones g7 certified (draft 4, 5.1)."""
    import bignet_diag as diag

    from analysis import tb_v3_bignet_vr as vrf

    g7 = b4.verify(argparse.Namespace(contract=None, stage='g7', records_only=True), root)
    require(g7['verdict'] == 'G7_PASS', f"BIGNET-B4-1 g7 recorded {g7['verdict']}")
    tr = diag.verify(argparse.Namespace(contract=None, stage='train', records_only=True), root)
    require(tr['verdict'] == 'DONE', f"BIGNET-DIAG-1 train recorded {tr['verdict']}")
    jd = diag.verify(argparse.Namespace(contract=None, stage='judge', records_only=True), root)
    require(jd['verdict'] == 'DONE', f"BIGNET-DIAG-1 judge recorded {jd['verdict']}")
    readings = read_json(root, DIAG_RECORDS['judge'])['readings']
    require('vw' in readings.get('VALUE_PROMISING', []), 'BIGNET-DIAG-1 judge: VW is not VALUE_PROMISING')
    require(as_json(g7_entry(root)) == as_json(c['models']['b4_g7']), 'the B4 g7 record is not the contract\'s')
    require(as_json(vw_pair(root, c['models']['champion'])) == as_json(c['models']['vw']),
            'the BIGNET-DIAG-1 VW checkpoint is not the contract\'s')
    rhash = vrf.runtime_hash('fast7g', device)
    require(rhash == c['models']['b4_g7']['runtime_hash'],
            'the fast7g runtime hash of this checkout is not the one BIGNET-B4-1 g7 certified')
    key = vrf.cert_key(c['models']['champion']['identity'], 'fast7g', rhash)
    require(key in c['models']['b4_g7']['certified_keys'], 'the recomputed champion fast7g key is not g7\'s')
    return {'b4_g7': g7['verdict'], 'diag_train': tr['verdict'], 'diag_judge': jd['verdict'],
            'vw_value_promising': True, 'fast7g_runtime_hash': rhash, 'champion_fast7g_key': key}


def check_model_files(root: Path, c: dict, device: str) -> dict:
    """Champion B and VW: the files' four SHA-256 the contract's, then the role rules of the factory (``vw`` checked
    as B4's ``v``: value warm-started from B1 b on the frozen N3 trunk)."""
    from analysis import tb_v3_bignet as bn
    from analysis import tb_v3_bignet_b4 as b4f
    from analysis import tb_v3_bignet_vr as vrf

    out = {}
    for role in vrf.ROLES:
        p = c['models'][role if role == 'vw' else 'champion']
        ppath, vpath = str(root / p['policy']), str(root / p['value'])
        got = bn.model_identity(ppath, vpath)
        bad = sorted(k for k in MODEL_KEYS if got[k] != p['identity'][k])
        require(not bad, f'{role}: files differ from the contract in {bad}')
        lineage = side_of(root, 'prepare', role, 'fast5', p, c['models']['lineage'])['lineage']
        policy, leaf = b4f.loaded(ppath, vpath, device, 'fast5', p['identity']['value_checkpoint_sha256'])
        models = vrf.check_models(role, policy, leaf, ppath, vpath, lineage)
        out[role] = {'model_hash': bn.model_hash(p['identity']), 'policy_arch': models['policy_arch'],
                     'value_head': models['value_head']}
    return out


def check_seed_plan() -> None:
    import h7c_selfplay as sp

    for idx in (seeds.G0_INDICES, seeds.R1_INDICES, [seeds.SMOKE_INDEX]):
        sp.check_seeds(seeds.G2_SEED, CYCLE, idx, measurement=True)


def release_models(device: str) -> None:
    """The model checks loaded N3, B1 b and VW in this process: free them (and their CUDA memory) before the smoke
    worker loads its own copies."""
    from analysis import tb_v3_bignet_vr as vrf

    vrf.release_models()
    if device.startswith('cuda'):
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()


def smoke(root: Path, c: dict, eid: str, device: str, log, args) -> dict:
    """One game of champion B on fast7g (single worker): never a certification or arena sample."""
    side = champion_side(root, c, 'prepare', 'fast7g', [champion_key(c)])
    ident = pass_identity(eid, 'smoke', side, device, seeds.G2_SEED)
    idx = seeds.SMOKE_INDEX
    rows, wall = run_pass('fast7g', tasks_of(ident, side, device, seeds.G2_SEED, [idx]), 'smoke', 1, log,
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
    log(f"[bignet-vr] smoke: {out['seconds_per_move']:.3f} s / move, game {r['game_seconds']:.0f} s", flush=True)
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
        checked = {'models': check_model_files(root, c, device), 'earlier': check_earlier(root, c, device)}
        reference_rows(root, c, seeds.G0_INDICES)
        checked['b4_g7_raw_sha256'] = c['models']['b4_g7']['raw']['sha256']
        tb_v3_fast6_evidence.check_fast6_evidence(root)
        b4f.check_fast7g_records()
        checked['evidence'] = {'fast6': 'PASS', 'fast7g': 'PASS'}
        rpath = runs_dir(root)
        left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                      if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
        require(not left, f'{RUNS} is not empty: {left[:5]}')
        release_models(device)
        checked['smoke'] = smoke(root, c, eid, device, log, args)
        rec.update(verdict='PASS', checked=checked)
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        release_models(device)
        rec.update(verdict='STOP_RUNTIME', reason=f'{type(exc).__name__}: {exc}')
    return publish(root, 'prepare', {**rec, **stamp(sha, eid, g.check())}, log)


# --- g0: champion B against the recorded B4 g7 fast7g games ----------------------------------------------------------
G0_REF = 'b4-g7-fast7g'
G0_NAME = 'g0-fast7g'


def g0_plan(root: Path, c: dict, eid: str, device: str) -> tuple[dict, dict, dict]:
    """Champion B on fast7g with the g7 key: the side, the pass identity, the worker identity."""
    side = champion_side(root, c, 'g0', 'fast7g', [champion_key(c)])
    return side, pass_identity(eid, G0_NAME, side, device, seeds.G2_SEED), expected_worker(side, device)


def g0_verdict(comparison: dict, seeds_bad: list) -> str:
    return 'G0_PASS' if comparison_verdict([comparison]) == 'PASS' and not seeds_bad else 'STOP_RUNTIME'


def g0_results(root: Path, c: dict, rows: list[dict], ident: dict, worker: dict) -> dict:
    want = list(seeds.G0_INDICES)
    ref = reference_rows(root, c, want)
    m = c['models']['b4_g7']
    comparison = compare({G0_REF: ref, G0_NAME: rows}, {G0_REF: m['identity'], G0_NAME: ident},
                         {G0_REF: m['worker'], G0_NAME: worker}, want)
    seeds_bad = seed_problems({G0_NAME: rows, G0_REF: ref}, seeds.G2_SEED)
    out = {'verdict': g0_verdict(comparison, seeds_bad), 'comparison': comparison, 'seed_problems': seeds_bad,
           'identity': ident, 'worker': worker}
    reason = '; '.join(x for x in (comparison_reason([comparison]), *seeds_bad) if x)
    return {**out, 'reason': reason} if reason else out


def g0_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'g0')
    device = check_device(args)
    memory = preflight(args)
    g = guard(root, args, c)
    rec = {'format': record_format('g0'), **log_field(args, 'g0'), 'device': device, 'memory': memory}
    try:
        side, ident, worker = g0_plan(root, c, eid, device)
        rows, wall = run_pass('fast7g', tasks_of(ident, side, device, seeds.G2_SEED, seeds.G0_INDICES), G0_NAME,
                              WORKERS, log, threads_for_tests=getattr(args, 'threads_for_tests', False))
        raw = runs_dir(root, 'g0', 'g0.jsonl.gz')
        raw_sha = write_raw(raw, rows)
        rec.update(g0_results(root, c, rows, ident, worker), wall_seconds=wall,
                   raw={'path': rel_of(root, raw), 'sha256': raw_sha})
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}')
    return publish(root, 'g0', {**rec, **stamp(sha, eid, g.check())}, log)


# --- r1: VW on fast5 and fast7g --------------------------------------------------------------------------------------
R1_PASSES = ('r1-vw-fast5', 'r1-vw-fast7g')


def r1_plan(root: Path, c: dict, eid: str, device: str) -> dict:
    """{pass name: (runtime, side)}, the fast5 pass first, with identities and worker identities."""
    plan = {n: (rt, vw_side(root, c, 'r1', rt)) for n, rt in zip(R1_PASSES, ('fast5', 'fast7g'))}
    return {'passes': list(plan), 'plan': plan,
            'identities': {n: pass_identity(eid, n, side, device, seeds.G2_SEED) for n, (_, side) in plan.items()},
            'workers': {n: expected_worker(side, device) for n, (_, side) in plan.items()}}


def r1_outcome(entry: dict, passes: dict) -> dict:
    names = entry['passes']
    require(sorted(passes) == sorted(names), f'r1: the passes are {sorted(passes)}, not {names}')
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


def r1_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'r1')
    device = check_device(args)
    memory = preflight(args)
    g = guard(root, args, c)
    rec = {'format': record_format('r1'), **log_field(args, 'r1'), 'device': device, 'memory': memory}
    try:
        entry = r1_plan(root, c, eid, device)
        passes, walls = {}, {}
        for pname, (rt, side) in entry['plan'].items():
            passes[pname], walls[pname] = run_pass(
                rt, tasks_of(entry['identities'][pname], side, device, seeds.G2_SEED, seeds.R1_INDICES), pname,
                WORKERS, log, threads_for_tests=getattr(args, 'threads_for_tests', False))
        raw = runs_dir(root, 'r1', 'r1-vw.jsonl.gz')
        raw_sha = write_raw(raw, [r for rows in passes.values() for r in rows])
        rec.update(r1_outcome(entry, passes), wall_seconds=walls, raw={'path': rel_of(root, raw), 'sha256': raw_sha})
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}', certified_keys=[])
    return publish(root, 'r1', {**rec, **stamp(sha, eid, g.check())}, log)


# --- suites ----------------------------------------------------------------------------------------------------------
def build_suites(srcs: list[dict]) -> dict:
    import h7r_dev_suites as ds

    from hybrid import h7r_openings as op

    base = ds.excluded_classes(srcs)
    out, extra = {}, set()
    for label, seed in seeds.SUITE_ORDER:
        require(seed in seeds.SUITE_SEEDS, f'{seed}: not a {seeds.POLICY} suite seed')
        body = op.build_suite(SUITE_RULE, seeds.SUITE_COUNTS[label], seed, exclude_classes=base | extra,
                              distinct_classes=True)
        body['seed_policy'] = seeds.POLICY
        out[label] = body
        extra |= {o['class_id'] for o in body['openings']}
    return out


def suite_problems(srcs: list[dict], suites: dict) -> list[str]:
    from hybrid import h7r_openings as op

    bad = []
    for label, body in suites.items():
        n = seeds.SUITE_COUNTS[label]
        if body['count'] != n or len({o['class_id'] for o in body['openings']}) != n:
            bad.append(f'O1-{label}: not {n} distinct symmetry classes')
        by_source = op.overlap(body['openings'], {s['path']: s['moves'] for s in srcs if s['moves']})
        bad += [f'O1-{label} shares {k} with {p}' for p, v in by_source.items() for k, x in v.items() if x]
    labels = [lb for lb, _ in seeds.SUITE_ORDER]
    for i, la in enumerate(labels):
        for lb in labels[i + 1:]:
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
    require(list(rec['suites']) == list(want), 'suites: other labels')
    for label, meta in rec['suites'].items():
        path = root / suite_path(label)
        require(meta['path'] == suite_path(label) and path.is_file() and file_sha256(path) == meta['sha256']
                and meta['count'] == seeds.SUITE_COUNTS[label], f'suites: {label} file')
        body = json.loads(path.read_text(encoding='utf-8'))
        require(as_json(body) == as_json(want[label]), f'suites: {label} does not rebuild')
    require(not suite_problems(srcs, want), 'suites: the suite check fails')


def suite_openings(root: Path, suites_rec: dict, label: str) -> tuple[dict, dict]:
    """``learn_scale.suite_openings`` with this contract's counts (200 for O1-vr-d)."""
    from hybrid import h7r_openings as op

    meta = suites_rec['suites'][label]
    path = Path(root) / meta['path']
    require(path.is_file() and file_sha256(path) == meta['sha256'] and committed(path, root),
            f"{meta['path']}: not the committed suite")
    body = json.loads(path.read_text(encoding='utf-8'))
    op.check_suite(body)
    require(body['count'] == seeds.SUITE_COUNTS[label], f"{meta['path']}: not {seeds.SUITE_COUNTS[label]} openings")
    return meta, body


# --- arenas ----------------------------------------------------------------------------------------------------------
def arena_plan(root: Path, c: dict, eid: str, arena: str) -> dict | str:
    """The runtime, the sides' certified keys and the R3 rule from r1, or why the arena is SKIPPED."""
    if arena == 'confirm':
        jd = committed_record(root, 'judge-dev', eid)
        if jd['verdict'] == 'DEV_FAIL':
            return 'DEV_FAIL'
        require(jd['verdict'] == 'DEV_PASS', f"judge-dev recorded {jd['verdict']}")
    r1 = committed_record(root, 'r1', eid)
    require(r1['verdict'] in PASSED['r1'], f"r1 recorded {r1['verdict']}")
    if r1['verdict'] == 'R1_PASS':
        return {'runtime': 'fast7g', 'r3': True,
                'certified': {'tested': sorted(r1['certified_keys']), 'opponent': [champion_key(c)]}}
    return {'runtime': 'fast5', 'r3': False, 'certified': {'tested': [], 'opponent': []}}


def arena_sides(root: Path, c: dict, plan: dict, runtime: str) -> dict:
    return {'tested': vw_side(root, c, 'arena', runtime, plan['certified']['tested']),
            'opponent': champion_side(root, c, 'arena', runtime, plan['certified']['opponent'])}


expected_sides = b4.expected_sides
check_arena_rows = b4.check_arena_rows
r3_compare = b4.r3_compare
R3_SKIPPED = dict(b4.R3_SKIPPED)


def arena_block(tables: dict, arena: str) -> dict:
    from hybrid import h7r_eval as ev

    boot = boot_of(arena)
    labels = list(boot['labels'])
    illegal = any(tables[n]['tested_illegal'] > 0 or not tables[n]['valid'] or not tables[n]['pairs']
                  for n in labels)
    if illegal:
        return {'P': None, 'per_suite': None, 'illegal': True}
    stats = {'alpha_one_sided': ALPHA, 'bootstrap': {k: boot[k] for k in ('samples', 'seed', 'method', 'unit')}}
    return {'P': vhc.bootstrap(tables, boot), 'per_suite': {n: ev.arm_summary(tables[n], stats) for n in labels},
            'illegal': False}


arena_verdict = b4.arena_verdict


def arm_name(arena: str, label: str) -> str:
    return f'vr-{arena}_{label}_vw-S400_vs_champion-S400'


def arena_identity(eid: str, arena: str, label: str, suite: dict, seed: int, plan: dict, c: dict, device: str,
                   git: dict) -> dict:
    from analysis import tb_v3
    from analysis import tb_v3_bignet_vr as vrf

    rt = plan['runtime']
    return {'format': 'v9-bignet-vr-arena-game-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid,
            'arena': arena, 'suite': label, 'suite_sha256': suite['sha256'], 'pairs': ARENAS[arena]['pairs'],
            'seed': seed, 'tested': {'name': 'vw', 'identity': c['models']['vw']['identity']},
            'opponent': {'name': 'champion', 'identity': c['models']['champion']['identity']},
            'engine_id': tb_v3.ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH, 'runtime': rt,
            'runtime_hash': vrf.runtime_hash(rt, device), 'device': device, 'git': git, 'workers': WORKERS}


def skipped(args, root: Path, stage: str, c: dict, sha: str, eid: str, reason: str, log) -> dict:
    g = guard(root, args, c)
    rec = {'format': record_format(stage), **log_field(args, stage), **stamp(sha, eid, g.check()),
           'verdict': 'SKIPPED', 'reason': reason}
    return publish(root, stage, rec, log)


def arena_stage(args, root=ROOT, log=print, *, arena: str) -> dict:
    import h7c_arena as ar
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    stage = ARENAS[arena]['stage']
    pairs = ARENAS[arena]['pairs']
    root = Path(root)
    c, sha, eid = begin(args, root, stage)
    plan = arena_plan(root, c, eid, arena)
    if isinstance(plan, str):
        return skipped(args, root, stage, c, sha, eid, plan, log)
    device = check_device(args)
    memory = preflight(args)
    suites_rec = committed_record(root, 'suites', eid)
    deps = [record_path(s) for s in STAGES[:STAGES.index(stage)]]
    g = guard(root, args, c, deps)
    git = g.start['git']
    rt = plan['runtime']
    sides = arena_sides(root, c, plan, rt)
    sides5 = arena_sides(root, c, plan, 'fast5')
    threads = getattr(args, 'threads_for_tests', False)
    arms, tables, r3 = {}, {}, {}
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        meta, body = suite_openings(root, suites_rec, label)
        openings = op.pick(body, pairs, seed)
        name = arm_name(arena, label)
        identity = arena_identity(eid, arena, label, meta, seed, plan, c, device, git)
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
        log(f'[bignet-vr] {name}: {len(tasks)} games ({len(finished)} done), {rt}', flush=True)
        started = perf_counter()
        with jsonl.open('a', encoding='utf-8') as fh:
            def keep(rows, name=name, sig=sig, tasks=tasks, fh=fh, finished=finished):
                cli.check_games(rows, tasks, name, sig)
                check_arena_rows(rows, sides, rt, device, name)
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                fh.flush()
            run_pool(rt, WORKERS, _arena_chunk, todo, f'vr-{stage}-{label}', on_result=keep,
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
                          f'vr-{stage}-{label}-r3', threads_for_tests=threads, log=log)
        cli.check_games(replay, tasks, name, sig)
        keys = [t['key'] for t in r3_tasks]
        r3[label] = r3_compare([finished[k] for k in keys], replay, keys, sides, sides5, rt, device)
        raw = runs_dir(root, stage, f'{label}_r3_fast5.jsonl.gz')
        r3[label]['raw'] = {'path': rel_of(root, raw),
                            'sha256': ls.jsonl_gz_write(raw, sorted(replay, key=lambda x: x['key']))}
    r3_ok = all(r['verdict'] in ('PASS', 'SKIPPED') for r in r3.values())
    block = arena_block(tables, arena)
    rec = {'format': record_format(stage), **log_field(args, stage), **stamp(sha, eid, g.check()), 'device': device,
           'memory': memory, 'runtime': rt, 'certified': plan['certified'], 'r3_rule': plan['r3'], 'arms': arms,
           'r3': r3, 'r3_ok': r3_ok, 'tables': tables, 'block': block, 'verdict': arena_verdict(block, r3_ok)}
    if rec['verdict'] != 'PLAYED':
        rec['reason'] = 'R3: a fast5 replay differs or an identity fails' if not r3_ok else 'an illegal move'
    p1.publish(root / record_path(stage), rec)
    pb = block['P'] or {}
    log(f"[bignet-vr] {stage}: {rec['verdict']} P {pb.get('estimate')} "
        f"[{pb.get('lower_one_sided')}, {pb.get('upper_one_sided')}] p {pb.get('p_value')}", flush=True)
    return rec


# --- judge-dev and judge ---------------------------------------------------------------------------------------------
def judge_dev_body(arena_dev: dict) -> dict:
    """Draft 6: DEV_PASS when the development point estimate is above 0 (a filter; no claim)."""
    require(arena_dev['verdict'] == 'PLAYED', f"arena-dev recorded {arena_dev['verdict']}")
    P = arena_dev['block']['P']
    return {'verdict': 'DEV_PASS' if P['estimate'] > 0 else 'DEV_FAIL', 'rule': 'estimate > 0', 'P': P}


def judge_body(arena_confirm: dict, judge_dev: dict) -> dict:
    """Draft 6: DEV_FAIL -> NOT_STRONGER_DEV; else on the confirmation arena alone p <= 0.025 STRONGER, upper < 0
    WEAKER, else NOT_ESTABLISHED. The development P is descriptive only."""
    dev = {'verdict': judge_dev['verdict'], 'P': judge_dev['P']}
    if arena_confirm['verdict'] == 'SKIPPED':
        require(judge_dev['verdict'] == 'DEV_FAIL' and arena_confirm.get('reason') == 'DEV_FAIL',
                'arena-confirm SKIPPED without DEV_FAIL')
        return {'verdict': 'NOT_STRONGER_DEV', 'P': None, 'alpha_one_sided': ALPHA, 'development': dev}
    require(arena_confirm['verdict'] == 'PLAYED', f"arena-confirm recorded {arena_confirm['verdict']}")
    P = arena_confirm['block']['P']
    if P['p_value'] <= ALPHA:
        v = 'STRONGER'
    elif P['upper_one_sided'] < 0:
        v = 'WEAKER'
    else:
        v = 'NOT_ESTABLISHED'
    return {'verdict': v, 'P': P, 'alpha_one_sided': ALPHA, 'development': dev}


def judge_dev_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'judge-dev')
    g = guard(root, args, c, [record_path(s) for s in STAGES[:STAGES.index('judge-dev')]])
    body = judge_dev_body(committed_record(root, 'arena-dev', eid))
    rec = {'format': record_format('judge-dev'), **log_field(args, 'judge-dev'), **stamp(sha, eid, g.check()), **body}
    p1.publish(root / record_path('judge-dev'), rec)
    log(f"[bignet-vr] judge-dev: {rec['verdict']} (P {body['P']['estimate']})", flush=True)
    return rec


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'judge')
    g = guard(root, args, c, [record_path(s) for s in STAGES[:-1]])
    body = judge_body(committed_record(root, 'arena-confirm', eid), committed_record(root, 'judge-dev', eid))
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, g.check()), **body}
    p1.publish(root / record_path('judge'), rec)
    pb = body['P'] or {}
    log(f"[bignet-vr] judge: {rec['verdict']} P {pb.get('estimate')} [{pb.get('lower_one_sided')}, "
        f"{pb.get('upper_one_sided')}] p {pb.get('p_value')}", flush=True)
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
    for role, key in (('champion', 'champion'), ('vw', 'vw')):
        require(x['models'][role]['model_hash'] == bn.model_hash(c['models'][key]['identity'])
                and x['models'][role]['policy_arch'] == [128, 10] and x['models'][role]['value_head'] == [8, 128],
                f'prepare: {role} models')
    e = x['earlier']
    require(e['b4_g7'] == 'G7_PASS' and e['diag_train'] == 'DONE' and e['diag_judge'] == 'DONE'
            and e['vw_value_promising'] is True and e['fast7g_runtime_hash'] == c['models']['b4_g7']['runtime_hash']
            and e['champion_fast7g_key'] == champion_key(c), 'prepare: earlier records / runtime hash / key')
    require(x['b4_g7_raw_sha256'] == c['models']['b4_g7']['raw']['sha256']
            and x['evidence'] == {'fast6': 'PASS', 'fast7g': 'PASS'}, 'prepare: raw file / evidence')
    sm = x['smoke']
    require(sm['game_index'] == seeds.SMOKE_INDEX and type(sm['moves']) is int and sm['moves'] > 0
            and finite(sm['seconds_per_move']) and sm['seconds_per_move'] > 0, 'prepare: smoke game')


def verify_g0(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('device') in DEVICES, 'g0: device')
    check_memory(rec, 'g0')
    stopped = check_stop(rec, 'g0')
    if stopped and 'identity' not in rec:
        return
    _, ident, worker = g0_plan(root, c, eid, rec['device'])
    check_comparison(rec['comparison'], [G0_REF, G0_NAME], len(seeds.G0_INDICES), 'g0')
    require(isinstance(rec.get('seed_problems'), list), 'g0: seed problems')
    require(rec['verdict'] == g0_verdict(rec['comparison'], rec['seed_problems']), 'g0: verdict does not recompute')
    require(as_json(rec['identity']) == as_json(ident) and as_json(rec['worker']) == as_json(worker),
            'g0: the pass and worker identities are not the contract\'s')
    if files:
        rows = raw_passes(root, rec['raw']).get(G0_NAME, [])
        got = g0_results(root, c, rows, ident, worker)
        require(as_json(got) == as_json({k: rec.get(k) for k in got}), 'g0: does not recompute from its raw file')


def verify_r1(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('device') in DEVICES, 'r1: device')
    check_memory(rec, 'r1')
    stopped = check_stop(rec, 'r1')
    if stopped and 'identities' not in rec:
        require(rec.get('certified_keys') == [], 'r1: a stop with keys')
        return
    entry = r1_plan(root, c, eid, rec['device'])
    check_comparison(rec['comparison'], entry['passes'], len(seeds.R1_INDICES), 'r1')
    require(isinstance(rec.get('seed_problems'), list), 'r1: seed problems')
    v = comparison_verdict([rec['comparison']])
    want = 'STOP_RUNTIME' if rec['seed_problems'] else {'PASS': 'R1_PASS', 'FAIL': 'R1_FAIL'}.get(v, v)
    require(rec['verdict'] == want, 'r1: verdict does not recompute')
    require(as_json(rec['identities']) == as_json(entry['identities'])
            and as_json(rec['workers']) == as_json(entry['workers']), 'r1: identities')
    require(rec['certified_keys'] == ([entry['workers'][entry['passes'][1]]['cert_key']]
                                      if rec['verdict'] == 'R1_PASS' else []), 'r1: keys')
    if files:
        got = r1_outcome(entry, raw_passes(root, rec['raw']))
        require(as_json(got) == as_json({k: rec.get(k) for k in got}), 'r1: does not recompute from its raw file')


def recompute_arena(root: Path, c: dict, rec: dict, arena: str, plan: dict) -> dict:
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    device, rt = rec['device'], plan['runtime']
    sides, sides5 = arena_sides(root, c, plan, rt), arena_sides(root, c, plan, 'fast5')
    tables, r3 = {}, {}
    for label, arm in rec['arms'].items():
        p = root / arm['jsonl']
        require(p.is_file() and file_sha256(p) == arm['jsonl_sha256'], f'{p}: missing or SHA changed')
        require(cli._sha_json(arm['identity']) == arm['signature'], f'{label}: the signature is not its identity')
        suite = root / arm['suite']['path']
        require(suite.is_file() and file_sha256(suite) == arm['suite']['sha256'], f'{suite}: not the recorded suite')
        openings = op.pick(json.loads(suite.read_text(encoding='utf-8')), ARENAS[arena]['pairs'], arm['seed'])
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
    block = arena_block(tables, arena)
    return {'tables': tables, 'block': block, 'r3': r3, 'r3_ok': r3_ok, 'verdict': arena_verdict(block, r3_ok)}


def check_tables(tables, openings: dict, pairs: int, what: str) -> None:
    """``bignet_b3.check_tables`` with this arena's suites and pairs per suite (200 or 600): each pair the picked
    opening of its suite in pick order with that opening's class (set aside only for an opponent's illegal move), both
    results known, and the pair score and split the ones the two results give (``h7r_eval.pair_table``)."""
    from hybrid import h7r_eval as ev

    labels = list(openings)
    require(isinstance(tables, dict) and sorted(tables) == sorted(labels), f'{what}: not the tables of {labels}')
    for label, t in tables.items():
        rows, invalid = t.get('pairs'), t.get('opponent_illegal_pairs')
        require(isinstance(rows, list) and isinstance(invalid, list), f'{what} {label}: table fields')
        picked = openings[label]
        require(len(picked) == pairs, f'{what} {label}: not {pairs} picked openings')
        order = [o['history_id'] for o in picked]
        require(set(invalid) <= set(order) and len(set(invalid)) == len(invalid),
                f'{what} {label}: a set-aside pair is not an opening of the suite')
        want = [o for o in picked if o['history_id'] not in set(invalid)]
        require([p.get('opening_id') for p in rows] == [o['history_id'] for o in want],
                f'{what} {label}: the pairs are not the picked openings in order ({pairs} in all)')
        for p, o in zip(rows, want):
            require(p.get('class_id') == o['class_id'], f"{what} {label}: pair {o['history_id'][:12]} class")
            require(p.get('black') in ev.SCORE and p.get('white') in ev.SCORE,
                    f"{what} {label}: pair {o['history_id'][:12]} results")
            score = (ev.SCORE[p['black']] + ev.SCORE[p['white']]) / 2
            require(p.get('pair_score') == score, f"{what} {label}: pair {o['history_id'][:12]} score differs from "
                                                   'its two game results')
            require(p.get('score_split') is (score != 0.5) and isinstance(p.get('move_split'), bool),
                    f"{what} {label}: pair {o['history_id'][:12]} split fields")
        require(t.get('valid') is (not invalid) and isinstance(t.get('tested_illegal'), int)
                and t['tested_illegal'] >= 0, f'{what} {label}: validity fields')


def verify_arena(root: Path, c: dict, eid: str, rec: dict, arena: str, files: bool) -> None:
    from hybrid import h7r_openings as op

    stage = ARENAS[arena]['stage']
    pairs = ARENAS[arena]['pairs']
    require(rec.get('verdict') in VERDICTS[stage], f'{stage}: verdict {rec.get("verdict")!r}')
    plan = arena_plan(root, c, eid, arena)
    if isinstance(plan, str):
        require(rec['verdict'] == 'SKIPPED' and rec.get('reason') == plan, f'{stage}: the plan does not recompute')
        return
    require(rec['verdict'] != 'SKIPPED' and rec.get('device') in DEVICES, f'{stage}: should have played')
    check_memory(rec, stage)
    require(rec['runtime'] == plan['runtime'] and rec['certified'] == plan['certified']
            and rec['r3_rule'] is plan['r3'], f'{stage}: runtime, keys or R3 rule are not the plan\'s')
    labels = list(seeds.ARENA_GAME_SEEDS[arena])
    require(list(rec['arms']) == labels and all(rec['arms'][lb]['seed'] == sd
                                                for lb, sd in seeds.ARENA_GAME_SEEDS[arena].items()),
            f'{stage}: not the registered suites and seeds')
    suites_rec = committed_record(root, 'suites', eid)
    picked = {}
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        arm, meta = rec['arms'][label], suites_rec['suites'][label]
        require(arm['suite'] == meta and meta['path'] == suite_path(label), f'{stage} {label}: not the suite')
        want = arena_identity(eid, arena, label, meta, seed, plan, c, rec['device'], rec['git'])
        require(as_json(arm['identity']) == as_json(want), f'{stage} {label}: the identity does not recompute')
        require(arm['name'] == arm_name(arena, label), f'{stage} {label}: not the planned arm')
        _, body = suite_openings(root, suites_rec, label)
        picked[label] = op.pick(body, pairs, seed)
    require(list(rec.get('r3') or {}) == labels, f'{stage}: R3 is not of its suites')
    for label in labels:
        if plan['r3']:
            check_comparison(rec['r3'][label], ['fast5', plan['runtime']], 2 * R3_PAIRS, f'{stage} R3 {label}')
        else:
            require(rec['r3'][label] == R3_SKIPPED, f'{stage} R3 {label}: should be SKIPPED (fast5 arena)')
    check_tables(rec.get('tables'), picked, pairs, stage)
    require(as_json(arena_block(rec['tables'], arena)) == as_json(rec['block']),
            f'{stage}: the block does not recompute from its pair tables')
    require(rec['r3_ok'] == all(rec['r3'][lb]['verdict'] in ('PASS', 'SKIPPED') for lb in labels)
            and rec['verdict'] == arena_verdict(rec['block'], rec['r3_ok']), f'{stage}: the verdict')
    if rec['verdict'] != 'PLAYED':
        require(isinstance(rec.get('reason'), str) and rec['reason'], f'{stage}: a stop without a reason')
    if files:
        again = recompute_arena(root, c, rec, arena, plan)
        for label, r in again['r3'].items():
            for k in ('verdict', 'failure', 'reasons', 'passes'):
                require(as_json(r.get(k)) == as_json(rec['r3'][label].get(k)),
                        f'{stage} R3 {label}: {k} does not recompute')
        require(as_json(again['tables']) == as_json(rec['tables']), f'{stage}: the pair tables do not recompute')
        require(again['r3_ok'] == rec['r3_ok'] and as_json(again['block']) == as_json(rec['block'])
                and again['verdict'] == rec['verdict'], f'{stage}: R3, the block or the verdict does not recompute')


def verify_judge_dev(root: Path, eid: str, rec: dict) -> None:
    require(rec.get('verdict') in VERDICTS['judge-dev'], f"judge-dev: verdict {rec.get('verdict')!r}")
    want = judge_dev_body(committed_record(root, 'arena-dev', eid))
    require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'judge-dev: does not recompute')


def verify_judge(root: Path, eid: str, rec: dict) -> None:
    require(rec.get('verdict') in VERDICTS['judge'], f"judge: verdict {rec.get('verdict')!r}")
    want = judge_body(committed_record(root, 'arena-confirm', eid), committed_record(root, 'judge-dev', eid))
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
    elif stage == 'g0':
        verify_g0(root, c, eid, rec, files)
    elif stage == 'r1':
        verify_r1(root, c, eid, rec, files)
    elif stage == 'suites':
        check_suites_record(root, rec, c)
    elif stage == 'arena-dev':
        verify_arena(root, c, eid, rec, 'dev', files)
    elif stage == 'judge-dev':
        verify_judge_dev(root, eid, rec)
    elif stage == 'arena-confirm':
        verify_arena(root, c, eid, rec, 'confirm', files)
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


STAGE_FUNCS = {'prepare': prepare, 'g0': g0_stage, 'r1': r1_stage, 'suites': suites_stage,
               'arena-dev': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='dev'),
               'judge-dev': judge_dev_stage,
               'arena-confirm': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='confirm'),
               'judge': judge_stage}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument('--contract', default=None)
        p.add_argument('--log-name', default=None)
        p.add_argument('--device', default=DEVICE)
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
        print(f'[bignet-vr] {exc}', flush=True)
        return EXIT_MEMORY
    except WorkerStall as exc:
        print(f'[bignet-vr] STOP_STALL: {exc} (no record; the finished games are kept: run the runner again to '
              'resume)', flush=True)
        return EXIT_STALL
    print(json.dumps({k: out.get(k) for k in ('verdict', 'exit_code', 'log_name') if k in out} or
                     {'stage': args.cmd, 'published': record_path(args.cmd)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
