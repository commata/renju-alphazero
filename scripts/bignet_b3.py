"""BIGNET-B3-1: is the big network (N3 policy + B1 b value) stronger than H3 + C5 at equal simulations and at equal
time?

Contract draft: ``docs/h7r/v9/BIGNET-B3-1-draft.md`` (v2.1; every section 9 decision approved 2026-12-23). The engine
is TB-V3 unchanged; the models and the budget come through ``analysis.tb_v3_bignet_b3`` (draft 2.3; the B2 factory
``tb_v3_bignet`` stays pinned by the B2 contract). Arena S is played and judged first; calibrate, R1 and arena T only
after S passed (draft 4.0, a fixed-sequence test). Every stage publishes a record, so a stage that does not run after
an earlier verdict records SKIPPED with its reason.

    prepare    contract, sources, seeds, the model files against the B0 / B1 / LEARN-SCALE-1 records, the BIGNET-B2-1
               records (verified records-only by the B2 tool), the B2 R1 and LEARN-SCALE-1 R1 raw files and fast6
               keys, the fast6 evidence, an empty runs folder, then a one-game smoke test of the big network on fast6
    g0         the new factory at k = 8 on fast6 against recorded games 10-29: the big network against the B2 R1 fast6
               raw games, H3 + C5 against the LEARN-SCALE-1 R1 fast6 raw games (draft 2.4); any failure STOP_RUNTIME
    suites     O1-b3-a then O1-b3-b (600 openings each), no symmetry class shared with a pinned earlier suite, a
               contract sample or each other
    arena-s    big S400 vs H3 + C5 S400, 600 pairs per suite, fast6 both sides, then R3 (first 10 pairs per suite on
               fast5); every game records both sides' loaded models, budgets, runtime and certification key (4.5)
    judge-s    arena S alone: S_PASS (lower one-sided bound > 0), S_FAIL or S_STOP
    calibrate  after S_PASS only: per configuration a fresh 8-worker pool (B2's measure method): big S400 and H3 + C5
               k = 24 / 28 / 32 / 36; d(k) = |T_H(k) / T_B - 1| in exact fractions; MATCHED (<= 1/10), APPROX
               (<= 1/5) or NOT_MATCHED; ties to the larger k
    r1         after MATCHED / APPROX only: H3 + C5 at k_eq on fast5 and fast6, G2 games 10-69: R1_PASS, R1_FAIL
               (identity, completion and legality fine, a game differs), STOP_RUNTIME or STOP_ILLEGAL
    arena-t    after R1_PASS only: big S400 vs H3 + C5 S(50 k_eq), same suites, R3
    judge      draft section 5, in order: the verdict and, for NET_BETTER_SLOW, its reason

    python scripts/bignet_b3.py write-contract      # after the code review; approvals all false
    bash scripts/bignet_b3_run.sh                   # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bignet_b2 as b2  # noqa: E402  (imported only: a finished contract's source)
import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402
import learn_scale as ls  # noqa: E402
import value_head_confirm as vhc  # noqa: E402
from hybrid import bignet_b3_seeds as seeds  # noqa: E402

FORMAT = 'v9-bignet-b3-contract-v1'
CONTRACT_ID = 'BIGNET-B3-1'
D = 'docs/h7r/v9/BIGNET-B3-1'
CONTRACT = f'{D}/bignet-b3-contract.json'
DRAFT = 'docs/h7r/v9/BIGNET-B3-1-draft.md'
PLAN = 'docs/h7r/v9/V9-BIGNET-PLAN.md'
TASK = 'docs/agents/tasks/T-022-bignet-b3.md'
RUNS = 'runs/h7r/BIGNET-B3-1'

DEVICE = 'cuda'
DEVICES = (DEVICE,)            # tests add 'cpu'
WORKERS = 8
THREADS = 4                    # the parent's torch threads (the engine workers run the policy on 1 thread)
MODEL_KEYS = b2.MODEL_KEYS
PAIRS_USED = ('big', 'h3c5')
B2_RECORDS = {s: f'{b2.D}/{s}.json' for s in ('r1', 'judge')}
B2_RESULT = 'docs/h7r/v9/BIGNET-B2-1-result.md'
ARENA_PAIRS = 600
R3_PAIRS = 10
DELTA = 0.02
ALPHA = 0.025
MATCHED = Fraction(1, 10)
APPROX = Fraction(1, 5)
BOOT = {'samples': seeds.BOOTSTRAP_SAMPLES, 'seed': seeds.BOOTSTRAP_SEED, 'method': 'percentile',
        'unit': 'opening pair', 'labels': [lb for lb, _ in seeds.SUITE_ORDER], 'suite_weights': '50:50'}
SUITE_DIR = ls.SUITE_DIR
SUITE_COUNT = ls.SUITE_COUNT
SUITE_RULE = ls.SUITE_RULE
FIXED_SUITES = vhc.FIXED_SUITES + tuple(f'{SUITE_DIR}/O1-{lb}.json' for lb, _ in vhc.seeds.SUITE_ORDER)
CONTRACT_DIRS = vhc.CONTRACT_DIRS + (vhc.D,)
ARENAS = {'s': 8, 't': None}        # arena -> the H3 + C5 factor (arena T: k_eq from calibrate)
CAL_CONFIGS = (
    {'name': 'big-s400', 'pair': 'big', 'runtime': 'fast6', 'factor': 8},
    {'name': 'h3c5-s1200', 'pair': 'h3c5', 'runtime': 'fast6', 'factor': 24},
    {'name': 'h3c5-s1400', 'pair': 'h3c5', 'runtime': 'fast6', 'factor': 28},
    {'name': 'h3c5-s1600', 'pair': 'h3c5', 'runtime': 'fast6', 'factor': 32},
    {'name': 'h3c5-s1800', 'pair': 'h3c5', 'runtime': 'fast6', 'factor': 36},
)

STAGES = ('prepare', 'g0', 'suites', 'arena-s', 'judge-s', 'calibrate', 'r1', 'arena-t', 'judge')
CHAIN = ('prepare', 'g0', 'suites')         # a stop here ends the contract (no arena, no judge)
T_CHAIN = ('calibrate', 'r1', 'arena-t')
APPROVALS = ('prepare', 'run')
APPROVAL = {'prepare': 'prepare', **{s: 'run' for s in STAGES[1:]}}
PASSED = {'prepare': ('PASS',), 'g0': ('G0_PASS',), 'suites': ('PASS',)}
VERDICTS = {
    'prepare': ('PASS', 'STOP_RUNTIME'),
    'g0': ('G0_PASS', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'suites': ('PASS',),
    'arena-s': ('PLAYED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'judge-s': ('S_PASS', 'S_FAIL', 'S_STOP'),
    'calibrate': ('MATCHED', 'APPROX', 'NOT_MATCHED', 'SKIPPED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'r1': ('R1_PASS', 'R1_FAIL', 'SKIPPED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'arena-t': ('PLAYED', 'SKIPPED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'judge': ('BIGNET_STRONGER', 'BIGNET_APPROX_STRONGER', 'NET_BETTER_SLOW', 'NOT_STRONGER', 'STOP_RUNTIME',
              'STOP_ILLEGAL'),
}
REASONS = ('T_NOT_SIGNIFICANT', 'T_NOT_MATCHED', 'T_R1_FAILED', 'T_STOPPED')
SOURCES = (
    'scripts/bignet_b3.py',
    'src/analysis/tb_v3_bignet_b3.py',
    'src/hybrid/bignet_b3_seeds.py',
    'scripts/bignet_b2.py',
    'src/analysis/tb_v3_bignet.py',
    'src/hybrid/bignet_b2_seeds.py',
    'scripts/value_head_confirm.py',
    'src/hybrid/value_head_confirm_seeds.py',
    'scripts/value_head.py',
    'scripts/learn_scale.py',
    'scripts/h7c_selfplay.py',
    'scripts/h7c_arena.py',
    'scripts/h7c_budget.py',
    'scripts/h7r_eval.py',
    'scripts/h7r_dev_suites.py',
    'scripts/h7r_p1.py',
    'scripts/h7r_budget.py',
    'scripts/run_mcts_v8_benchmark.py',
    'scripts/selfplay_throughput_s400.py',
    'src/analysis/canonical.py',
    'src/analysis/tb_v3_net.py',
    'src/analysis/tb_v3_fast6_evidence.py',
    'src/hybrid/h4_policy.py',
    'src/hybrid/h6_value_leaf.py',
    'src/hybrid/h7c_targets.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_ledger.py',
    'src/hybrid/h7r_openings.py',
    'src/hybrid/progress.py',
    'src/model/network.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'models', 'gate', 'suites',
        'arena', 'calibrate', 'rules', 'seeds', 'stages', 'output', 'sources', 'scope'}


# --- small helpers ---------------------------------------------------------------------------------------------------
as_json = b2.as_json
read_json = b2.read_json
read_jsonl_gz = b2.read_jsonl_gz
finite = b2.finite
stop_kind = b2.stop_kind
json_number = b2.json_number
comparison_reason = b2.comparison_reason
comparison_verdict = b2.comparison_verdict
strip_pass = b2.strip_pass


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
    return f'v9-bignet-b3-{stage}-v1'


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


def is_stop(verdict) -> bool:
    return str(verdict or '').startswith('STOP')


# --- suite exclusions (VALUE-HEAD-CONFIRM-1's method with this contract's suites and folders) ------------------------
def exclusion_sources_at(root: Path, commit: str) -> list[dict]:
    """The exclusion list at ``commit`` (read from git): every opening suite of ``SUITE_DIR`` except this contract's
    own, then every contract sample (``*contract*.json``) of ``CONTRACT_DIRS``, each with the SHA-256 of its bytes
    there. Every suite VALUE-HEAD-CONFIRM-1 excluded and its own two suites must be among them."""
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
def b2_r1_entry(root: Path) -> dict:
    """The B2 R1 record's pass data this contract relies on (G0 reference games, the big network's fast6 key)."""
    rec = read_json(root, B2_RECORDS['r1'])
    return {'record': B2_RECORDS['r1'], 'verdict': rec['verdict'], 'raw': rec['raw']['path'],
            'raw_sha256': rec['raw']['sha256'], 'certified_keys': list(rec.get('certified_keys') or []),
            'identity': rec['identities']['r1-fast6'], 'worker': rec['workers']['r1-fast6']}


def ls_r1_entry(root: Path) -> dict:
    ls_r1 = read_json(root, b2.LS_PREPARE)['r1']
    return {'raw': b2.LS_R1_RAW, 'raw_sha256': ls_r1['raw']['sha256'], 'verdict': ls_r1['verdict'],
            'identity': ls_r1['identities']['fast6']}


def contract_body(root=ROOT, exclude=True) -> dict:
    from analysis import tb_v3_bignet_b3 as b3f

    root = Path(root)
    pairs = b2.model_pairs(root)
    basis = {**{f'b0_{k}': v for k, v in b2.B0.items()}, **{f'b1_{k}': v for k, v in b2.B1.items()},
             **{f'b2_{k}': v for k, v in B2_RECORDS.items()}, 'b2_contract': b2.CONTRACT, 'b2_result': B2_RESULT,
             'ls_prepare': b2.LS_PREPARE, 'ls_contract': b2.LS_CONTRACT, 'plan': PLAN}
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'V9-BIGNET-PLAN B3: TB-V3 with the BIGNET-B0-1 N3 policy and the BIGNET-B1-1 b value (S400) against '
                   'H3 + C5 at equal simulations (S400) and, only after that passes, at the equal-time budget measured '
                   'here (fixed sequence). Never a promotion',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'plan': PLAN, 'task': TASK,
                  'approval': 'user 2026-12-23 12:11 KST: all eight section 9 decisions as recommended (draft 9.1)'},
        'basis': {k: {'path': p, 'sha256': file_sha256(root / p)} for k, p in basis.items()},
        'models': {'pairs': {n: pairs[n] for n in PAIRS_USED}, 'b2_r1': b2_r1_entry(root), 'ls_r1': ls_r1_entry(root)},
        'gate': {'factory': 'analysis.tb_v3_bignet_b3', 'factors': list(b3f.FACTORS),
                 'pairs': b3f.PAIRS, 'stages': {s: {p: {r: list(f) for r, f in m.items()} for p, m in rows.items()}
                                                for s, rows in b3f.GATE.items()},
                 'arena_stages': list(b3f.ARENA_STAGES),
                 'cert_key': 'tb_v3_bignet.cert_key: SHA-256 of {models (4 SHA-256), runtime, runtime_hash, factor}; '
                             'an arena-stage fast6 agent needs its key in the certified set'},
        'suites': {'order': [list(x) for x in seeds.SUITE_ORDER], 'count': SUITE_COUNT, 'rule': SUITE_RULE,
                   'seed_policy': seeds.POLICY, 'distinct': 'no symmetry class (position under the 8 symmetries, '
                                                            'transposition-free) shared with an excluded file or '
                                                            'between the two suites',
                   'exclude': exclusion_body(root) if exclude else None},
        'arena': {'tested': 'big (factor 8)', 'opponent': 'h3c5 (s: factor 8, t: factor k_eq)',
                  'pairs_per_suite': ARENA_PAIRS, 'r3_pairs_per_suite': R3_PAIRS, 'device': DEVICE,
                  'runtime': 'fast6 both sides, R3 on fast5', 'seeds': seeds.ARENA_GAME_SEEDS,
                  'rows': 'every game: both sides\' loaded models, budget, runtime, runtime hash, factor and '
                          'certification key read from the built agents, checked against the contract',
                  'stats': {'bootstrap': BOOT, 'p_value': 'p = (1 + #{P* <= 0}) / (1 + B): descriptive'}},
        'calibrate': {'configs': [dict(x) for x in CAL_CONFIGS], 'method': 'BIGNET-B2-1 measure: 8 workers, fresh '
                      'pool per configuration, one warm-up game per worker, barrier, measured games 0-39 all counted, '
                      'filler games stopped between moves', 'matched': str(MATCHED), 'approx': str(APPROX)},
        'rules': {
            'order': 'prepare, g0, suites, arena-s, judge-s; calibrate only after S_PASS, r1 only after MATCHED / '
                     'APPROX, arena-t only after R1_PASS (else SKIPPED); judge',
            'g0': 'factory k=8 fast6: big vs the B2 R1 fast6 raw games 10-29, h3c5 vs the LEARN-SCALE-1 R1 fast6 raw '
                  'games 10-29 (file SHA-256 pinned, every game once); any failure STOP_RUNTIME',
            'calibrate': 'd(k) = |T_H(k) / T_B - 1| in exact fractions of the recorded floats; a non-finite or '
                         'non-positive T: STOP_RUNTIME; k_eq = argmin d, ties to the larger k; d <= 1/10 MATCHED, '
                         '<= 1/5 APPROX, else NOT_MATCHED; NON_MONOTONIC warning only',
            'r1': 'h3c5 k_eq fast5 vs fast6, G2 games 10-69: PASS R1_PASS; equality failure R1_FAIL; identity failure '
                  'or a crash STOP_RUNTIME; an illegal move STOP_ILLEGAL',
            'judge_s': 'arena-s STOP: S_STOP; lower one-sided bound > 0: S_PASS; else S_FAIL (WEAKER mark when the '
                       f'upper bound < -{DELTA})',
            'judge': ['S_STOP: the arena-s STOP, arena T NOT_TESTED', 'S_FAIL: NOT_STRONGER, arena T NOT_TESTED',
                      'S_PASS and calibrate, r1 or arena-t STOP: NET_BETTER_SLOW T_STOPPED',
                      'S_PASS and NOT_MATCHED: NET_BETTER_SLOW T_NOT_MATCHED',
                      'S_PASS and R1_FAIL: NET_BETTER_SLOW T_R1_FAILED',
                      'S_PASS and arena T lower bound <= 0: NET_BETTER_SLOW T_NOT_SIGNIFICANT',
                      'S_PASS, T lower bound > 0, APPROX: BIGNET_APPROX_STRONGER',
                      'S_PASS, T lower bound > 0, MATCHED: BIGNET_STRONGER'],
            'alpha_one_sided': ALPHA, 'delta': DELTA, 'nominal': True,
            'error_rate': 'fixed sequence S then T: family-wise error of the two superiority claims <= 0.025'},
        'seeds': {'g2': {'seed': seeds.G2_SEED, 'cycle': seeds.CYCLE,
                         'g0': [seeds.G0_INDICES.start, seeds.G0_INDICES.stop],
                         'r1': [seeds.R1_INDICES.start, seeds.R1_INDICES.stop]},
                  'suite': {label: s for label, s in seeds.SUITE_ORDER}, 'arena': seeds.ARENA_GAME_SEEDS,
                  'calibrate_run_seed': seeds.CALIBRATE_RUN_SEED,
                  'blocks': {k: [r.start, r.stop] for k, r in (('measured', seeds.MEASURED), ('warmup', seeds.WARMUP),
                                                                ('smoke', seeds.SMOKE), ('filler', seeds.FILLER))},
                  'bootstrap_seed': seeds.BOOTSTRAP_SEED, 'bootstrap_samples': seeds.BOOTSTRAP_SAMPLES,
                  'timing_resamples': seeds.TIMING_RESAMPLES, 'policy': seeds.POLICY},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS,
                   'suites': [suite_path(lb) for lb, _ in seeds.SUITE_ORDER]},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in SOURCES],
        'scope': 'development arena only: never canonical, no promotion; the web, benchmarks and analysis.canonical '
                 'unchanged; RenjuNet-derived models stay under runs/',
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
    """The earlier records this stage needs (draft 4.0): the chain stages passed, and every stage before this one has
    a committed record (a stage that does not play records SKIPPED; a STOP after the chain is carried to the judge)."""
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
        import h7r_budget as b1
        import torch

        require(torch.cuda.is_available(), 'CUDA is not available')
        b1.no_cublas()
    return device


def guard(root: Path, args, c: dict, extra=()) -> Guard:
    files = [DRAFT, *[r['path'] for r in c['basis'].values()], *extra]
    return Guard(root, contract_path(getattr(args, 'contract', None), root), c, files)


def no_play_in_finish(args, stage: str) -> None:
    """``--finish`` (the runner's finish mode) only records stages that do not play (code review M3)."""
    require(not getattr(args, 'finish', False), f'{stage} would play games or measure: the finish mode only records '
                                                'the stages an earlier STOP leaves without a run')


def skipped(args, root: Path, stage: str, c: dict, sha: str, eid: str, reason: str, log, **extra) -> dict:
    g = guard(root, args, c)
    rec = {'format': record_format(stage), **log_field(args, stage), **stamp(sha, eid, g.check()),
           'verdict': 'SKIPPED', 'reason': reason, **extra}
    p1.publish(root / record_path(stage), rec)
    log(f'[bignet-b3] {stage}: SKIPPED ({reason})', flush=True)
    return rec


# --- sides, keys, identities -----------------------------------------------------------------------------------------
def side_of(c: dict, root: Path, stage: str, pair: str, runtime: str, factor: int, certified=()) -> dict:
    p = c['models']['pairs'][pair]
    return {'stage': stage, 'pair': pair, 'runtime': runtime, 'factor': factor,
            'policy': str(Path(root) / p['policy']), 'value': str(Path(root) / p['value']),
            'expected': dict(p['identity']), 'certified': sorted(certified)}


def base_keys(c: dict) -> dict:
    """The fast6 keys certified before this contract: the big network at k = 8 (B2 R1) and H3 + C5 at k = 8
    (LEARN-SCALE-1 R1), each on the runtime hash its run recorded."""
    from analysis import tb_v3_bignet as bn

    m = c['models']
    out = {}
    if m['b2_r1']['verdict'] == 'R1_PASS':
        out['big'] = bn.cert_key(m['pairs']['big']['identity'], 'fast6', m['b2_r1']['identity']['runtime_hash'], 8)
    if m['ls_r1']['verdict'] == 'PASS':
        out['h3c5'] = bn.cert_key(m['pairs']['h3c5']['identity'], 'fast6', m['ls_r1']['identity']['runtime_hash'], 8)
    return out


def expected_info(side: dict, device: str) -> dict:
    """What ``tb_v3_bignet_b3.side_info`` must read from the agent built for ``side``."""
    from analysis import tb_v3_bignet as bn
    from analysis import tb_v3_bignet_b3 as b3f

    rt, k = side['runtime'], side['factor']
    rhash = bn.runtime_hash(rt, device)
    b = b3f.budget(k)
    return {'models': {x: side['expected'][x] for x in MODEL_KEYS}, 'budget': [b['simulations'],
                                                                              b['tactical_simulations']],
            'runtime': rt, 'runtime_hash': rhash, 'factor': k,
            'cert_key': bn.cert_key(side['expected'], rt, rhash, k), 'model_hash': bn.model_hash(side['expected'])}


def expected_worker(side: dict, device: str) -> dict:
    """A self-play game's worker identity (g0, r1, calibrate, smoke): runtime bindings, budget, models, key."""
    info = expected_info(side, device)
    rt = side['runtime']
    return {**ls.expected_worker(rt, device), 'budget': info['budget'], 'model_hash': info['model_hash'],
            'cert_key': info['cert_key'],
            'uncertified': rt == 'fast6' and info['cert_key'] not in set(side.get('certified', ()))}


def arena_worker(runtime: str, device: str) -> dict:
    """An arena game's worker identity: the bindings only (each side's budget and models are in the row's sides)."""
    return {**ls.expected_worker(runtime, device), 'budget': None}


def pass_identity(eid: str, name: str, runtime: str, factor: int, models: dict, device: str, run_seed: int) -> dict:
    import h7c_selfplay as sp

    from analysis import tb_v3_bignet as bn

    ident = {**sp.run_identity(1, run_seed, models, device), 'experiment_sha256': eid, 'bignet_b3_pass': name,
             'budget_factor': factor}
    if runtime == 'fast6':
        ident.update(runtime='fast6', runtime_hash=bn.runtime_hash('fast6', device))
    return ident


def tasks_of(identity: dict, side: dict, device: str, run_seed: int, indices, **extra) -> list[dict]:
    import h7c_selfplay as sp

    return [{'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(run_seed, 1, i),
             'opening_seed': sp.opening_seed(run_seed, 1, i), 'side': side, 'device': device, **extra}
            for i in indices]


# --- worker side -----------------------------------------------------------------------------------------------------
_W: dict = {}
_STOP = None


class Stopped(Exception):
    """A filler game stopped between moves once the last measured game ended."""


class Stoppable:
    def __init__(self, agent):
        self._agent = agent

    def select_move(self, game):
        if _STOP is not None and _STOP.is_set():
            raise Stopped()
        return self._agent.select_move(game)

    def __getattr__(self, name):
        return getattr(self._agent, name)


def make_side(side: dict, seed: int, device: str):
    """One agent in a worker of ``learn_scale``'s runtime-pure pools (the side's runtime must be the worker's)."""
    from analysis import tb_v3_bignet_b3 as b3f

    require(ls._W.get('runtime') == side['runtime'], f"a {side.get('runtime')} side in a {ls._W.get('runtime')} worker")
    agent = b3f.make_agent(side['stage'], side['pair'], side['runtime'], side['factor'], side['policy'],
                           side['value'], seed, device, expected=side['expected'],
                           certified=frozenset(side.get('certified', ())))
    if _W.get('calls0') is None:
        base = getattr(agent, 'base', agent)
        _W['models'] = (base.root_policy, base.leaf_value)
        _W['calls0'] = counters()
    _W['agent'] = agent
    return agent


def counters() -> list:
    policy, leaf = _W['models']
    return [policy.calls, leaf.calls, leaf.cache_hits]


def worker_info(device: str) -> dict:
    agent = _W.get('agent')
    info = agent.bignet if agent is not None else {}
    return {**ls.worker_identity(device, agent), 'model_hash': info.get('model_hash'),
            'cert_key': info.get('cert_key'), 'uncertified': info.get('uncertified')}


def _reset() -> None:
    for k in ('agent', 'calls0', 'models'):
        _W.pop(k, None)


def _game_chunk(tasks: list[dict]) -> list[dict]:
    import h7c_selfplay as sp

    out = []
    for t in tasks:
        _reset()
        row = sp.play_game(t, make_agent=lambda seed, t=t: make_side(t['side'], seed, t['device']))
        out.append({**row, 'worker_identity': worker_info(t['device'])})
    return out


def _arena_chunk(tasks: list[dict]) -> list[dict]:
    """Arena games (``h7c_arena.play_game``): each side built by this factory, its info read from the built agent."""
    import h7c_arena as ar

    from analysis import tb_v3_bignet_b3 as b3f

    out = []
    for t in tasks:
        ctx = t['context']
        _reset()
        seen: dict = {'tested': [], 'opponent': []}

        def build(role, seed, ctx=ctx, seen=seen):
            agent = make_side(ctx['sides'][role], seed, ctx['device'])
            info = b3f.side_info(agent)
            if info not in seen[role]:
                seen[role].append(info)
            return agent
        game = ar.play_game(t, make_tested=lambda _, seed: build('tested', seed),
                            make_opponent=lambda seed: build('opponent', seed), max_plies=t.get('max_plies'))
        out.append({**game, 'arm': ctx['arm'], 'opening_id': t['opening_id'], 'sides': seen,
                    'worker_identity': ls.worker_identity(ctx['device'], None)})
    return out


def _measure_init(mode, side, device, warm, counter, ready, start, stop):
    global _STOP
    import h7c_selfplay as sp

    (ls._init_fast5 if mode == 'fast5' else ls._init_fast6)()
    _STOP = stop
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    _reset()
    sp.play_game(warm[i % len(warm)], make_agent=lambda seed: make_side(side, seed, device))   # untimed warm-up
    if device.startswith('cuda'):
        import torch
        torch.cuda.reset_peak_memory_stats()
    ready.put(os.getpid())
    start.wait()


def _measure_game(task: dict) -> dict:
    import h7c_selfplay as sp

    side, device = task['side'], task['device']
    _reset()
    if task.get('filler'):
        try:
            sp.play_game(task, make_agent=lambda seed: Stoppable(make_side(side, seed, device)))
        except Stopped:
            return {'filler': True, 'stopped': True, 'game_index': task['game_index']}
        return {'filler': True, 'stopped': False, 'game_index': task['game_index']}
    row = sp.play_game(task, make_agent=lambda seed: make_side(side, seed, device))
    ended = perf_counter()
    calls = [b - a for a, b in zip(_W['calls0'], counters())]
    vram = None
    if device.startswith('cuda'):
        import torch
        vram = int(torch.cuda.max_memory_allocated())
    return {**row, 'worker_identity': worker_info(device), 'worker_pid': os.getpid(), 'ended': ended,
            'calls': {'policy': calls[0], 'value': calls[1], 'value_cache_hits': calls[2]},
            'peak_vram_bytes': vram}


# --- passes ----------------------------------------------------------------------------------------------------------
def run_pass(mode: str, tasks: list[dict], label: str, workers: int, log=print) -> tuple[list[dict], float]:
    started = perf_counter()
    rows = ls.run_pool(mode, workers, _game_chunk, tasks, label, log=log)
    return rows, round(perf_counter() - started, 1)


def compare(passes: dict, identities: dict, workers: dict, want: list) -> dict:
    return ls.compare_passes(passes, identities, workers, 'game_index', want)


def seed_problems(passes: dict, run_seed: int) -> list[str]:
    """Every game's derived seeds recomputed from the run seed and its index (code review M1): two passes that agree
    on a wrong seed are not a certification."""
    import h7c_selfplay as sp

    out = []
    for name, rows in passes.items():
        bad = sorted(r.get('game_index') for r in rows
                     if not isinstance(r.get('game_index'), int)
                     or r.get('game_seed') != sp.game_seed(run_seed, 1, r['game_index'])
                     or r.get('opening_seed') != sp.opening_seed(run_seed, 1, r['game_index']))
        if bad:
            out.append(f'{name}: games {bad[:5]} do not carry the seeds of run seed {run_seed}')
    return out


def check_comparison(comp: dict, names: list, games: int, what: str) -> None:
    """A recorded comparison (records-only, code review M2): exactly the planned passes, each with its game count
    complete, and the verdict the one its failure gives."""
    require(isinstance(comp, dict) and list(comp.get('passes') or {}) == list(names),
            f'{what}: the comparison is not of the passes {names}')
    v, failure = comp.get('verdict'), comp.get('failure')
    require((v, failure) in (('PASS', None), ('FAIL', 'identity'), ('FAIL', 'equality')), f'{what}: verdict')
    if failure != 'identity':
        for n in names:
            x = comp['passes'][n]
            require(x.get('games') == games and x.get('complete') is True and not x.get('identity_mismatch')
                    and not x.get('worker_mismatch'), f'{what}: pass {n} is not {games} complete games')
        for n in names[1:]:
            same = comp['passes'][n].get('same')
            require(isinstance(same, int) and (same == games) == (v == 'PASS'), f'{what}: pass {n} equal count')
    else:
        require(comp.get('reasons'), f'{what}: an identity failure without its reasons')


def raw_rows(root: Path, path: str, sha: str, what: str) -> list[dict]:
    f = Path(root) / path
    require(f.is_file(), f'{path}: the {what} raw file is missing')
    require(file_sha256(f) == sha, f'{path}: not the recorded {what} raw file')
    return read_jsonl_gz(f)


def reference_rows(root: Path, c: dict, which: str, indices) -> list[dict]:
    """The recorded fast6 games ``indices`` of the B2 R1 run (``which`` = 'b2') or the LEARN-SCALE-1 R1 run ('ls'),
    from the raw file whose SHA-256 the contract pins (draft 2.4); every index exactly once."""
    want = set(indices)
    if which == 'b2':
        m = c['models']['b2_r1']
        rows = [r for r in raw_rows(root, m['raw'], m['raw_sha256'], 'BIGNET-B2-1 R1')
                if r.get('bignet_pass') == 'r1-fast6' and r.get('game_index') in want]
    else:
        m = c['models']['ls_r1']
        rows = strip_pass([r for r in raw_rows(root, m['raw'], m['raw_sha256'], 'LEARN-SCALE-1 R1')
                           if r.get('pass') == 'fast6' and r.get('game_index') in want])
    got = sorted(r['game_index'] for r in rows)
    require(got == sorted(want), f'{which} R1 raw: games {sorted(want)[0]}-{sorted(want)[-1]} are not each there once')
    return rows


def write_raw(path: Path, rows: list[dict]) -> str:
    return ls.jsonl_gz_write(path, sorted(rows, key=lambda r: (r['bignet_b3_pass'], r['game_index'])))


def raw_passes(root: Path, raw: dict) -> dict:
    path = Path(root) / raw['path']
    require(path.is_file() and file_sha256(path) == raw['sha256'], f"{raw['path']}: missing or not the recorded file")
    out: dict = {}
    for r in read_jsonl_gz(path):
        out.setdefault(r['bignet_b3_pass'], []).append(r)
    return out


# --- prepare ---------------------------------------------------------------------------------------------------------
def check_b2(root: Path, c: dict, device: str) -> dict:
    """The BIGNET-B2-1 records verified records-only by the B2 tool (contract, every stage up to judge), its judge
    CPU_POLICY_OK, its R1 the contract's pass data with the big network's key, and today's fast6 runtime hash the one
    both recorded R1 runs certified (draft 2.2)."""
    from analysis import tb_v3_bignet as bn

    out = b2.verify(argparse.Namespace(contract=None, stage='judge', records_only=True), root)
    require(out['verdict'] == 'CPU_POLICY_OK', f"BIGNET-B2-1 judge recorded {out['verdict']}")
    require(as_json(b2_r1_entry(root)) == as_json(c['models']['b2_r1']), 'the B2 R1 record is not the contract\'s')
    m = c['models']
    require(m['b2_r1']['verdict'] == 'R1_PASS' and m['ls_r1']['verdict'] == 'PASS', 'a recorded R1 did not pass')
    keys = base_keys(c)
    require(keys['big'] in m['b2_r1']['certified_keys'], 'the big network key is not the B2 R1 record\'s')
    rhash = bn.runtime_hash('fast6', device)
    require(m['b2_r1']['identity']['runtime_hash'] == rhash and m['ls_r1']['identity']['runtime_hash'] == rhash,
            'the fast6 runtime hash of this checkout is not the one the recorded R1 runs certified')
    return {'b2_judge': out['verdict'], 'keys': keys, 'fast6_runtime_hash': rhash}


def check_model_files(root: Path, c: dict, device: str) -> dict:
    from analysis import tb_v3_bignet as bn
    from analysis import tb_v3_bignet_b3 as b3f

    out = {}
    for name, p in c['models']['pairs'].items():
        ppath, vpath = str(root / p['policy']), str(root / p['value'])
        got = bn.model_identity(ppath, vpath)
        bad = sorted(k for k in MODEL_KEYS if got[k] != p['identity'][k])
        require(not bad, f'pair {name}: files differ from the contract in {bad}')
        policy, leaf = bn.loaded(ppath, vpath, device)
        models = bn.check_models(policy, leaf, ppath, vpath)
        b3f.check_pair(name, models)
        out[name] = {'model_hash': bn.model_hash(p['identity']), 'policy_arch': models['policy_arch'],
                     'value_head': models['value_head']}
    return out


def smoke(root: Path, c: dict, eid: str, device: str, log) -> dict:
    """One game of the big network on fast6 (single worker): never a measurement, certification or arena sample."""
    side = side_of(c, root, 'prepare', 'big', 'fast6', 8, base_keys(c).values())
    ident = pass_identity(eid, 'smoke', 'fast6', 8, side['expected'], device, seeds.CALIBRATE_RUN_SEED)
    idx = seeds.SMOKE.start
    rows, wall = run_pass('fast6', tasks_of(ident, side, device, seeds.CALIBRATE_RUN_SEED, [idx]), 'smoke', 1, log)
    require(len(rows) == 1, f'smoke: {len(rows)} games')
    r = rows[0]
    require(r.get('worker_identity') == expected_worker(side, device), 'smoke: not the expected runtime / budget / '
                                                                       'models')
    require(not r.get('truncated') and r.get('plies'), 'smoke: truncated or no engine move')
    require(all(r.get(k) == v for k, v in ident.items()), 'smoke: another pass identity')
    require(not seed_problems({'smoke': rows}, seeds.CALIBRATE_RUN_SEED), 'smoke: not the game seeds')
    secs = [p['seconds'] for p in r['plies']]
    per_move = math.fsum(secs) / len(secs)
    out = {'game_index': idx, 'moves': len(secs), 'seconds_per_move': per_move, 'game_seconds': r['game_seconds'],
           'wall_seconds': wall}
    log(f'[bignet-b3] smoke: {per_move:.3f} s / move, game {r["game_seconds"]:.0f} s (single worker)', flush=True)
    return out


def prepare(args, root=ROOT, log=print) -> dict:
    from analysis import tb_v3_fast6_evidence
    import h7c_selfplay as sp

    root = Path(root)
    c, sha, eid = begin(args, root, 'prepare')
    device = check_device(args)
    g = guard(root, args, c)
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), 'device': device}
    try:
        bad = {k: v for k, v in seeds.conflicts(root).items() if v}
        require(not bad, f'seed conflicts: {bad}')
        sp.check_seeds(seeds.G2_SEED, seeds.CYCLE, seeds.R1_INDICES, measurement=True)
        checked = {'models': check_model_files(root, c, device), 'b2': check_b2(root, c, device)}
        reference_rows(root, c, 'b2', seeds.G0_INDICES)
        reference_rows(root, c, 'ls', seeds.G0_INDICES)
        checked['raw_sha256'] = {'b2_r1': c['models']['b2_r1']['raw_sha256'],
                                 'ls_r1': c['models']['ls_r1']['raw_sha256']}
        tb_v3_fast6_evidence.check_fast6_evidence(root)
        checked['fast6_evidence'] = 'PASS'
        rpath = runs_dir(root)
        left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                      if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
        require(not left, f'{RUNS} is not empty: {left[:5]}')
        b2.release_models(device)
        checked['smoke'] = smoke(root, c, eid, device, log)
        rec.update(verdict='PASS', checked=checked)
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict='STOP_RUNTIME', reason=f'{type(exc).__name__}: {exc}')
    rec = {**rec, **stamp(sha, eid, g.check())}
    p1.publish(root / record_path('prepare'), rec)
    log(f"[bignet-b3] prepare {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


# --- g0 --------------------------------------------------------------------------------------------------------------
def g0_plan(root: Path, c: dict, eid: str, device: str) -> tuple[dict, dict, dict]:
    """The two G0 passes of the new factory (name -> side) with their identities and worker identities."""
    keys = base_keys(c)
    plan = {f'g0-{p}': side_of(c, root, 'g0', p, 'fast6', 8, keys.values()) for p in PAIRS_USED}
    idents = {n: pass_identity(eid, n, 'fast6', 8, s['expected'], device, seeds.G2_SEED) for n, s in plan.items()}
    workers = {n: expected_worker(s, device) for n, s in plan.items()}
    return plan, idents, workers


G0_PASSES = [f'g0-{p}' for p in PAIRS_USED]
R1_PASSES = ['r1-fast5', 'r1-fast6']


def g0_results(root: Path, c: dict, passes: dict, idents: dict, workers: dict, device: str) -> dict:
    require(sorted(passes) == sorted(G0_PASSES), f'g0: the passes are {sorted(passes)}, not {G0_PASSES}')
    want = list(seeds.G0_INDICES)
    m = c['models']
    ref = {'big': ('b2', m['b2_r1']['identity'], m['b2_r1']['worker']),
           'h3c5': ('ls', m['ls_r1']['identity'], ls.expected_worker('fast6', device))}
    out = {}
    for pair, (which, ident, worker) in ref.items():
        mine = f'g0-{pair}'
        out[pair] = compare({f'{which}-r1-fast6': reference_rows(root, c, which, want), mine: passes[mine]},
                            {f'{which}-r1-fast6': ident, mine: idents[mine]},
                            {f'{which}-r1-fast6': worker, mine: workers[mine]}, want)
    v = comparison_verdict(list(out.values()))
    seeds_bad = seed_problems({**passes, 'b2-r1-fast6': reference_rows(root, c, 'b2', want),
                               'ls-r1-fast6': reference_rows(root, c, 'ls', want)}, seeds.G2_SEED)
    body = {'verdict': 'G0_PASS' if v == 'PASS' and not seeds_bad else 'STOP_RUNTIME', 'comparisons': out,
            'seed_problems': seeds_bad, 'identities': idents, 'workers': workers}
    reason = '; '.join(x for x in (comparison_reason(list(out.values())), *seeds_bad) if x)
    return {**body, 'reason': reason} if reason else body


def g0_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'g0')
    device = check_device(args)
    g = guard(root, args, c)
    rec = {'format': record_format('g0'), **log_field(args, 'g0'), 'device': device}
    try:
        plan, idents, workers = g0_plan(root, c, eid, device)
        passes, walls = {}, {}
        for name, side in plan.items():
            passes[name], walls[name] = run_pass(
                'fast6', tasks_of(idents[name], side, device, seeds.G2_SEED, seeds.G0_INDICES), name, WORKERS, log)
        raw = runs_dir(root, 'g0', 'g0.jsonl.gz')
        raw_sha = write_raw(raw, [r for rows in passes.values() for r in rows])
        rec.update(g0_results(root, c, passes, idents, workers, device), wall_seconds=walls,
                   raw={'path': raw.relative_to(root).as_posix(), 'sha256': raw_sha})
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}')
    rec = {**rec, **stamp(sha, eid, g.check())}
    p1.publish(root / record_path('g0'), rec)
    log(f"[bignet-b3] g0 {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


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
    p1.publish(root / record_path('suites'), rec)
    log(f'[bignet-b3] suites: {sorted(meta)}', flush=True)
    return rec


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


# --- arenas ----------------------------------------------------------------------------------------------------------
def arena_sides(c: dict, root: Path, arena: str, factor: int, certified, runtime: str) -> dict:
    stage = f'arena-{arena}'
    return {'tested': side_of(c, root, stage, 'big', runtime, 8, certified),
            'opponent': side_of(c, root, stage, 'h3c5', runtime, factor, certified)}


def expected_sides(sides: dict, device: str) -> dict:
    return {role: [expected_info(side, device)] for role, side in sides.items()}


def check_arena_rows(rows: list[dict], sides: dict, runtime: str, device: str, what: str) -> None:
    """Every game names exactly the expected loaded models, budget, runtime, factor and key per side, and ended in a
    worker on ``runtime`` (draft 4.5)."""
    want, worker = expected_sides(sides, device), arena_worker(runtime, device)
    bad = [r.get('key') for r in rows if as_json(r.get('sides')) != as_json(want)]
    require(not bad, f'{what}: games whose sides are not the expected models / budgets / runtime: {bad[:3]}')
    bad = [r.get('key') for r in rows if r.get('worker_identity') != worker]
    require(not bad, f'{what}: games ended in a worker not on {runtime}: {bad[:3]}')


def r3_compare(fast6_games: list[dict], fast5_games: list[dict], keys: list[str], sides6: dict, sides5: dict,
               device: str) -> dict:
    """R3 of one suite: identity first (each pass's sides and worker), then every game equal without time fields."""
    by6 = {g['key']: g for g in fast6_games}
    passes = {'fast5': fast5_games, 'fast6': [by6[k] for k in keys if k in by6]}
    idents = {'fast5': {'sides': expected_sides(sides5, device)}, 'fast6': {'sides': expected_sides(sides6, device)}}
    workers = {'fast5': arena_worker('fast5', device), 'fast6': arena_worker('fast6', device)}
    return ls.compare_passes(passes, as_json(idents), workers, 'key', keys)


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


def arm_name(arena: str, label: str, factor: int) -> str:
    return f'b3-{arena}_{label}_big-S400_vs_h3c5-S{50 * factor}'


def arena_identity(eid: str, arena: str, label: str, suite: dict, seed: int, c: dict, factor: int, device: str,
                   git: dict) -> dict:
    from analysis import tb_v3, tb_v3_fast6

    pairs = c['models']['pairs']
    return {'format': 'v9-bignet-b3-arena-game-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid,
            'arena': arena, 'suite': label, 'suite_sha256': suite['sha256'], 'pairs': ARENA_PAIRS, 'seed': seed,
            'tested': {'name': 'big', 'identity': pairs['big']['identity'], 'factor': 8},
            'opponent': {'name': 'h3c5', 'identity': pairs['h3c5']['identity'], 'factor': factor},
            'engine_id': tb_v3.ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH, 'runtime': 'fast6',
            'runtime_hash': tb_v3_fast6.runtime_hash(device), 'device': device, 'git': git, 'workers': WORKERS}


def arena_plan(root: Path, c: dict, eid: str, arena: str) -> dict | str:
    """The arena's opponent factor and certified keys from the earlier records, or the reason it is SKIPPED."""
    keys = base_keys(c)
    if arena == 's':
        return {'factor': 8, 'certified': sorted(keys.values())}
    r1 = committed_record(root, 'r1', eid)
    if r1['verdict'] != 'R1_PASS':
        return f"r1 recorded {r1['verdict']}"
    cal = committed_record(root, 'calibrate', eid)
    return {'factor': cal['k_eq'], 'certified': sorted({keys['big'], *r1['certified_keys']})}


def arena_stage(args, root=ROOT, log=print, *, arena: str) -> dict:
    import h7c_arena as ar
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    stage = f'arena-{arena}'
    root = Path(root)
    c, sha, eid = begin(args, root, stage)
    plan = arena_plan(root, c, eid, arena)
    if isinstance(plan, str):
        return skipped(args, root, stage, c, sha, eid, plan, log)
    no_play_in_finish(args, stage)
    device = check_device(args)
    suites_rec = committed_record(root, 'suites', eid)
    deps = [record_path(s) for s in STAGES[:STAGES.index(stage)]]
    g = guard(root, args, c, deps)
    git = g.start['git']
    factor, certified = plan['factor'], plan['certified']
    sides6 = arena_sides(c, root, arena, factor, certified, 'fast6')
    sides5 = arena_sides(c, root, arena, factor, certified, 'fast5')
    threads = getattr(args, 'threads_for_tests', False)
    arms, tables, r3 = {}, {}, {}
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        meta, body = ls.suite_openings(root, suites_rec, label)
        openings = op.pick(body, ARENA_PAIRS, seed)
        name = arm_name(arena, label, factor)
        identity = arena_identity(eid, arena, label, meta, seed, c, factor, device, git)
        sig = cli._sha_json(identity)
        tasks = ls.arm_tasks(name, seed, openings)
        ctx = {'models': {'candidate': sides6['tested'], 'parent': sides6['opponent']}, 'sides': sides6,
               'device': device, 'signature': sig, 'arm': name}
        jsonl = runs_dir(root, stage, f'{label}.jsonl')
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        finished = ar.load_finished(jsonl, {t['key'] for t in tasks}, sig, log=log)
        cli.check_games(list(finished.values()), tasks, name, sig)
        check_arena_rows(list(finished.values()), sides6, 'fast6', device, f'{name} (resumed)')
        ls.terminate_last_line(jsonl)
        todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
        log(f'[bignet-b3] {name}: {len(tasks)} games ({len(finished)} done)', flush=True)
        started = perf_counter()
        with jsonl.open('a', encoding='utf-8') as fh:
            def keep(rows, name=name, sig=sig, tasks=tasks, fh=fh, finished=finished):
                cli.check_games(rows, tasks, name, sig)
                check_arena_rows(rows, sides6, 'fast6', device, name)
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                fh.flush()
            ls.run_pool('fast6', WORKERS, _arena_chunk, todo, f'b3-{stage}-{label}', on_result=keep,
                        threads_for_tests=threads, log=log)
        games = [finished[t['key']] for t in tasks]
        tables[label] = ev.pair_table(games, openings)
        arms[label] = {'name': name, 'seed': seed, 'suite': meta, 'signature': sig, 'identity': identity,
                       'jsonl': jsonl.relative_to(root).as_posix(), 'jsonl_sha256': file_sha256(jsonl),
                       'wall_seconds': round(perf_counter() - started, 1)}
        r3_tasks = [t for t in tasks if t['pair'] < R3_PAIRS]
        ctx5 = {**ctx, 'models': {'candidate': sides5['tested'], 'parent': sides5['opponent']}, 'sides': sides5}
        replay = ls.run_pool('fast5', WORKERS, _arena_chunk, [{**t, 'context': ctx5} for t in r3_tasks],
                             f'b3-{stage}-{label}-r3', threads_for_tests=threads, log=log)
        cli.check_games(replay, tasks, name, sig)
        keys = [t['key'] for t in r3_tasks]
        r3[label] = r3_compare([finished[k] for k in keys], replay, keys, sides6, sides5, device)
        raw = runs_dir(root, stage, f'{label}_r3_fast5.jsonl.gz')
        r3[label]['raw'] = {'path': raw.relative_to(root).as_posix(),
                            'sha256': ls.jsonl_gz_write(raw, sorted(replay, key=lambda x: x['key']))}
    r3_ok = all(r['verdict'] == 'PASS' for r in r3.values())
    block = arena_block(tables)
    rec = {'format': record_format(stage), **log_field(args, stage), **stamp(sha, eid, g.check()), 'device': device,
           'factor': factor, 'certified': certified, 'arms': arms, 'r3': r3, 'r3_ok': r3_ok, 'tables': tables,
           'block': block, 'verdict': arena_verdict(block, r3_ok)}
    if rec['verdict'] != 'PLAYED':
        rec['reason'] = 'R3: a fast5 replay differs or an identity fails' if not r3_ok else 'an illegal move'
    p1.publish(root / record_path(stage), rec)
    pb = block['P'] or {}
    log(f"[bignet-b3] {stage}: {rec['verdict']} P {pb.get('estimate')} "
        f"[{pb.get('lower_one_sided')}, {pb.get('upper_one_sided')}]", flush=True)
    return rec


def recompute_arena(root: Path, c: dict, rec: dict, arena: str) -> dict:
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    device = rec['device']
    factor, certified = rec['factor'], rec['certified']
    sides6 = arena_sides(c, root, arena, factor, certified, 'fast6')
    sides5 = arena_sides(c, root, arena, factor, certified, 'fast5')
    tables, r3 = {}, {}
    for label, arm in rec['arms'].items():
        p = Path(root) / arm['jsonl']
        require(p.is_file() and file_sha256(p) == arm['jsonl_sha256'], f'{p}: missing or SHA changed')
        require(cli._sha_json(arm['identity']) == arm['signature'], f'{label}: the signature is not its identity')
        suite = Path(root) / arm['suite']['path']
        require(suite.is_file() and file_sha256(suite) == arm['suite']['sha256'], f'{suite}: not the recorded suite')
        openings = op.pick(json.loads(suite.read_text(encoding='utf-8')), ARENA_PAIRS, arm['seed'])
        tasks = ls.arm_tasks(arm['name'], arm['seed'], openings)
        rows = ls.read_jsonl(p)
        cli.check_games(rows, tasks, arm['name'], arm['signature'])
        games = ls.check_game_list(rows, tasks, arena_worker('fast6', device), f'{label} fast6')
        check_arena_rows(rows, sides6, 'fast6', device, f'{label} fast6')
        tables[label] = ev.pair_table([games[t['key']] for t in tasks], openings)
        raw = Path(root) / rec['r3'][label]['raw']['path']
        require(raw.is_file() and file_sha256(raw) == rec['r3'][label]['raw']['sha256'], f'{raw}: R3 raw changed')
        replay = ls.jsonl_gz_read(raw)
        cli.check_games(replay, tasks, arm['name'], arm['signature'])
        got = [g.get('key') for g in replay]
        require(len(got) == len(set(got)), f'{label}: R3 replay games in the file twice')
        keys = [t['key'] for t in tasks if t['pair'] < R3_PAIRS]
        r3[label] = r3_compare([games[k] for k in keys if k in games], replay, keys, sides6, sides5, device)
    r3_ok = all(r['verdict'] == 'PASS' for r in r3.values())
    block = arena_block(tables)
    return {'tables': tables, 'block': block, 'r3': r3, 'r3_ok': r3_ok, 'verdict': arena_verdict(block, r3_ok)}


def check_tables(tables, openings: dict, what: str) -> None:
    """The recorded pair tables (records-only, code review M2 and its re-review): the two suites, each pair the picked
    opening of its suite in pick order with that opening's class (set aside only for an opponent's illegal move),
    both results known, and the pair score and split the ones the two results give (``h7r_eval.pair_table``)."""
    from hybrid import h7r_eval as ev

    labels = list(openings)
    require(isinstance(tables, dict) and sorted(tables) == sorted(labels), f'{what}: not the tables of {labels}')
    for label, t in tables.items():
        pairs, invalid = t.get('pairs'), t.get('opponent_illegal_pairs')
        require(isinstance(pairs, list) and isinstance(invalid, list), f'{what} {label}: table fields')
        picked = openings[label]
        require(len(picked) == ARENA_PAIRS, f'{what} {label}: not {ARENA_PAIRS} picked openings')
        order = [o['history_id'] for o in picked]
        require(set(invalid) <= set(order) and len(set(invalid)) == len(invalid),
                f'{what} {label}: a set-aside pair is not an opening of the suite')
        want = [o for o in picked if o['history_id'] not in set(invalid)]
        require([p.get('opening_id') for p in pairs] == [o['history_id'] for o in want],
                f'{what} {label}: the pairs are not the picked openings in order ({ARENA_PAIRS} in all)')
        for p, o in zip(pairs, want):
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
    stage = f'arena-{arena}'
    require(rec.get('verdict') in VERDICTS[stage], f'{stage}: verdict {rec.get("verdict")!r}')
    plan = arena_plan(root, c, eid, arena)
    if isinstance(plan, str):
        require(rec['verdict'] == 'SKIPPED' and rec.get('reason') == plan, f'{stage}: the plan does not recompute')
        return
    require(rec['verdict'] != 'SKIPPED' and rec.get('device') in DEVICES, f'{stage}: should have played')
    require(rec['factor'] == plan['factor'] and rec['certified'] == plan['certified'],
            f'{stage}: factor or certified keys are not the plan\'s')
    require(set(rec['arms']) == set(seeds.ARENA_GAME_SEEDS[arena])
            and all(rec['arms'][lb]['seed'] == sd for lb, sd in seeds.ARENA_GAME_SEEDS[arena].items()),
            f'{stage}: not the registered suites and seeds')
    suites_rec = committed_record(root, 'suites', eid)
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        arm, meta = rec['arms'][label], suites_rec['suites'][label]
        require(arm['suite'] == meta and meta['path'] == suite_path(label), f'{stage} {label}: not the suite')
        want = arena_identity(eid, arena, label, meta, seed, c, rec['factor'], rec['device'], rec['git'])
        require(as_json(arm['identity']) == as_json(want), f'{stage} {label}: the identity does not recompute')
        require(arm['name'] == arm_name(arena, label, rec['factor']), f'{stage} {label}: not the planned arm')
    labels = list(seeds.ARENA_GAME_SEEDS[arena])
    require(sorted(rec.get('r3') or {}) == sorted(labels), f'{stage}: R3 is not of the two suites')
    for label in labels:
        check_comparison(rec['r3'][label], ['fast5', 'fast6'], 2 * R3_PAIRS, f'{stage} R3 {label}')
    from hybrid import h7r_openings as op

    picked = {}
    for label in labels:
        _, body = ls.suite_openings(root, suites_rec, label)
        picked[label] = op.pick(body, ARENA_PAIRS, rec['arms'][label]['seed'])
    check_tables(rec.get('tables'), picked, stage)
    require(as_json(arena_block(rec['tables'])) == as_json(rec['block']), f'{stage}: the block does not recompute '
                                                                          'from its pair tables')
    require(rec['r3_ok'] == all(rec['r3'][lb]['verdict'] == 'PASS' for lb in labels)
            and rec['verdict'] == arena_verdict(rec['block'], rec['r3_ok']), f'{stage}: the verdict')
    if files:
        again = recompute_arena(root, c, rec, arena)
        for label, r in again['r3'].items():
            for k in ('verdict', 'failure', 'reasons', 'passes'):
                require(as_json(r[k]) == as_json(rec['r3'][label][k]), f'{stage} R3 {label}: {k} does not recompute')
        require(as_json(again['tables']) == as_json(rec['tables']), f'{stage}: the pair tables do not recompute')
        require(again['r3_ok'] == rec['r3_ok'] and as_json(again['block']) == as_json(rec['block'])
                and again['verdict'] == rec['verdict'], f'{stage}: R3, the block or the verdict does not recompute')


# --- judge-s ---------------------------------------------------------------------------------------------------------
def judge_s_body(arena_s: dict) -> dict:
    v = arena_s['verdict']
    if is_stop(v):
        return {'verdict': 'S_STOP', 'arena_s': v, 'P': None, 'marks': [], 'reason': f'arena-s recorded {v}'}
    P = arena_s['block']['P']
    marks = ['WEAKER'] if P['upper_one_sided'] < -DELTA else []
    return {'verdict': 'S_PASS' if P['lower_one_sided'] > 0 else 'S_FAIL', 'arena_s': v, 'P': P, 'marks': marks}


def judge_s_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'judge-s')
    g = guard(root, args, c, [record_path('arena-s')])
    body = judge_s_body(committed_record(root, 'arena-s', eid))
    rec = {'format': record_format('judge-s'), **log_field(args, 'judge-s'), **stamp(sha, eid, g.check()), **body}
    p1.publish(root / record_path('judge-s'), rec)
    P = rec['P'] or {}
    log(f"[bignet-b3] judge-s: {rec['verdict']} P {P.get('estimate')} [{P.get('lower_one_sided')}, "
        f"{P.get('upper_one_sided')}] {rec['marks']}", flush=True)
    return rec


# --- calibrate -------------------------------------------------------------------------------------------------------
def timing_bootstrap(per_game: list[dict]) -> dict:
    s = [x['seconds'] for x in per_game]
    m = [x['moves'] for x in per_game]
    n, rng, vals = len(per_game), random.Random(seeds.BOOTSTRAP_SEED), []
    for _ in range(seeds.TIMING_RESAMPLES):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(math.fsum(s[i] for i in idx) / sum(m[i] for i in idx))
    vals.sort()
    N = len(vals)
    return {'lower': vals[int(0.025 * N)], 'upper': vals[int(0.975 * N) - 1], 'resamples': N,
            'seed': seeds.BOOTSTRAP_SEED}


def per_game_of(rows: list[dict]) -> list[dict]:
    rows = sorted(rows, key=lambda r: r['game_index'])
    require([r['game_index'] for r in rows] == list(seeds.MEASURED), 'the measured games are not games 0-39')
    require(not any(r.get('truncated') for r in rows), 'a measured game is truncated')
    for r in rows:
        require(r.get('plies') and all(finite(p.get('seconds')) and p['seconds'] >= 0 for p in r['plies']),
                f"game {r['game_index']}: no engine move or a move time that is not a finite number >= 0")
        require(finite(r.get('game_seconds')) and r['game_seconds'] > 0, f"game {r['game_index']}: game seconds")
    return [{'game_index': r['game_index'], 'seconds': math.fsum(p['seconds'] for p in r['plies']),
             'moves': len(r['plies']), 'game_seconds': r['game_seconds']} for r in rows]


def summary_of(per_game: list[dict]) -> dict:
    moves = sum(g['moves'] for g in per_game)
    require(moves > 0, 'no engine move')
    T = math.fsum(g['seconds'] for g in per_game) / moves
    G = math.fsum(g['game_seconds'] for g in per_game) / len(per_game)
    require(finite(T) and T > 0 and finite(G) and G > 0, f'T {T!r} / G {G!r}: not finite and positive')
    return {'T': T, 'G': G, 'moves': moves, 'games': len(per_game), 'bootstrap': timing_bootstrap(per_game)}


def run_measure_config(cfg: dict, side: dict, ident: dict, device: str, workers: int, log=print, *,
                       init=None, game=None) -> tuple:
    """One configuration in a fresh pool (BIGNET-B2-1's measure with this contract's seeds and factory)."""
    from hybrid.progress import Progress
    from selfplay_throughput_s400 import _wait_ready

    run_seed = seeds.CALIBRATE_RUN_SEED
    warm = tasks_of(ident, side, device, run_seed, seeds.WARMUP)
    measured = tasks_of(ident, side, device, run_seed, seeds.MEASURED)
    filler = tasks_of(ident, side, device, run_seed, seeds.FILLER, filler=True)
    ctx = get_context('spawn')
    start, stop, ready, counter = ctx.Event(), ctx.Event(), ctx.Queue(), ctx.Value('i', 0)
    rows = []
    try:
        init, game = init or _measure_init, game or _measure_game
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=init,
                                 initargs=(cfg['runtime'], side, device, warm, counter, ready, start, stop)) as pool:
            try:
                left = {pool.submit(game, t) for t in measured}
                fill = [pool.submit(game, t) for t in filler]
                _wait_ready(ready, left | set(fill), Progress(f"{cfg['name']}-warmup", workers, 'workers', log=log))
                progress = Progress(cfg['name'], len(measured), 'games', log=log)
                t0 = perf_counter()
                start.set()
                while left:
                    done, left = wait(left, timeout=progress.every, return_when=FIRST_COMPLETED)
                    for f in done:
                        rows.append(f.result())
                        progress.update()
                    if not done:
                        progress.heartbeat()
                    for f in fill:
                        if f.done() and not f.cancelled() and f.exception() is not None:
                            raise f.exception()
                stop.set()
                for f in fill:
                    f.cancel()
            except BaseException:
                stop.set()
                start.set()
                pool.shutdown(cancel_futures=True)
                raise
        # the pool has shut down: a filler that failed after the last measured game is a run error too (review m1)
        for f in fill:
            if not f.cancelled() and f.exception() is not None:
                raise f.exception()
    finally:
        ready.close()
        ready.join_thread()
    wall = max(r['ended'] for r in rows) - t0
    return rows, wall


def cal_side(root: Path, c: dict, eid: str, cfg: dict, device: str) -> tuple[dict, dict, dict]:
    side = side_of(c, root, 'calibrate', cfg['pair'], cfg['runtime'], cfg['factor'], base_keys(c).values())
    ident = pass_identity(eid, cfg['name'], cfg['runtime'], cfg['factor'], side['expected'], device,
                          seeds.CALIBRATE_RUN_SEED)
    return side, ident, expected_worker(side, device)


def config_files(root: Path, name: str) -> tuple[Path, Path]:
    d = runs_dir(root, 'calibrate')
    return d / f'{name}.jsonl.gz', d / f'{name}.json'


def config_result(cfg: dict, rows: list[dict], wall: float, expected: dict, raw_sha: str, ident: dict) -> dict:
    import h7c_selfplay as sp

    bad = [r.get('game_index') for r in rows if any(r.get(k) != v for k, v in ident.items())]
    require(not bad, f"{cfg['name']}: games {bad[:5]} carry another pass identity")
    bad = [r['game_index'] for r in rows
           if r.get('game_seed') != sp.game_seed(seeds.CALIBRATE_RUN_SEED, 1, r['game_index'])
           or r.get('opening_seed') != sp.opening_seed(seeds.CALIBRATE_RUN_SEED, 1, r['game_index'])]
    require(not bad, f"{cfg['name']}: games {bad[:5]} have other seeds")
    bad = [r['game_index'] for r in rows if r.get('worker_identity') != expected]
    require(not bad, f"{cfg['name']}: games {bad[:5]} ended in a worker not on the expected runtime / budget / models")
    require(finite(wall) and wall > 0, f"{cfg['name']}: measured wall time {wall!r}")
    per_game = per_game_of(rows)
    return {'config': cfg, 'per_game': per_game, 'summary': summary_of(per_game),
            'descriptive': b2.descriptive_of(rows, wall), 'expected_worker': expected, 'identity': ident,
            'raw_sha256': raw_sha}


def kept_result(cfg: dict, raw: Path, summ: Path, eid: str, device: str, expected: dict, ident: dict):
    if not (raw.is_file() and summ.is_file()):
        return None
    try:
        kept = json.loads(summ.read_text(encoding='utf-8'))
        if not (kept.get('experiment_sha256') == eid and kept.get('device') == device
                and kept.get('raw_sha256') == file_sha256(raw) and as_json(kept.get('config')) == as_json(cfg)):
            return None
        return config_result(cfg, read_jsonl_gz(raw), kept['wall'], expected, kept['raw_sha256'], ident)
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None


def select_budget(T_B, T_H: dict) -> dict:
    """Draft 4.3: exact fractions of the recorded floats; ties to the larger k; STOP_RUNTIME on a bad T."""
    from analysis import tb_v3_bignet_b3 as b3f

    ks = list(b3f.H_FACTORS)
    if not all(finite(v) and v > 0 for v in [T_B, *[T_H.get(k) for k in ks]]):
        return {'verdict': 'STOP_RUNTIME', 'reason': 'a non-finite or non-positive T', 'k_eq': None}
    b = Fraction(T_B)
    d = {k: abs(Fraction(T_H[k]) / b - 1) for k in ks}
    best = min(d.values())
    nearest = max(k for k in ks if d[k] == best)
    monotonic = all(T_H[x] < T_H[y] for x, y in zip(ks, ks[1:]))
    verdict = 'MATCHED' if best <= MATCHED else 'APPROX' if best <= APPROX else 'NOT_MATCHED'
    return {'verdict': verdict, 'k_eq': nearest if verdict != 'NOT_MATCHED' else None, 'k_nearest': nearest,
            'd': {str(k): float(d[k]) for k in ks}, 'd_exact': {str(k): f'{d[k].numerator}/{d[k].denominator}'
                                                                for k in ks},
            'monotonic': monotonic, 'warnings': [] if monotonic else ['NON_MONOTONIC']}


def calibrate_body(results: dict) -> dict:
    big = results['big-s400']['summary']
    T_H = {cfg['factor']: results[cfg['name']]['summary']['T'] for cfg in CAL_CONFIGS if cfg['pair'] == 'h3c5'}
    sel = select_budget(big['T'], T_H)
    body = {'T_B': json_number(big['T']), 'T_H': {str(k): json_number(v) for k, v in T_H.items()}, 'selection': sel,
            'k_eq': sel['k_eq'], 'verdict': sel['verdict']}
    if sel['verdict'] == 'STOP_RUNTIME':
        body['reason'] = sel['reason']
    return body


def calibrate_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'calibrate')
    js = committed_record(root, 'judge-s', eid)
    if js['verdict'] != 'S_PASS':
        return skipped(args, root, 'calibrate', c, sha, eid, f"judge-s recorded {js['verdict']}", log)
    no_play_in_finish(args, 'calibrate')
    device = check_device(args)
    g = guard(root, args, c)
    rec = {'format': record_format('calibrate'), **log_field(args, 'calibrate'), 'device': device}
    try:
        results = {}
        for cfg in CAL_CONFIGS:
            side, ident, expected = cal_side(root, c, eid, cfg, device)
            raw, summ = config_files(root, cfg['name'])
            kept = kept_result(cfg, raw, summ, eid, device, expected, ident)
            if kept is not None:
                results[cfg['name']] = kept
                log(f"[bignet-b3] {cfg['name']}: kept from an earlier run", flush=True)
                continue
            for p in (raw, summ):
                p.unlink(missing_ok=True)
            rows, wall = run_measure_config(cfg, side, ident, device, WORKERS, log)
            raw_sha = ls.jsonl_gz_write(raw, sorted(rows, key=lambda r: r['game_index']))
            results[cfg['name']] = config_result(cfg, rows, wall, expected, raw_sha, ident)
            p1.publish(summ, {'experiment_sha256': eid, 'config': cfg, 'device': device, 'raw_sha256': raw_sha,
                              'wall': wall})
            s = results[cfg['name']]['summary']
            log(f"[bignet-b3] {cfg['name']}: T {s['T']:.4f} s / move [{s['bootstrap']['lower']:.4f}, "
                f"{s['bootstrap']['upper']:.4f}], G {s['G']:.1f} s", flush=True)
        rec.update(configs=results, **calibrate_body(results))
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}', k_eq=None)
    rec = {**rec, **stamp(sha, eid, g.check())}
    p1.publish(root / record_path('calibrate'), rec)
    log(f"[bignet-b3] calibrate {rec['verdict']} k_eq {rec.get('k_eq')}"
        + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


def verify_calibrate(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('verdict') in VERDICTS['calibrate'], f"calibrate: verdict {rec.get('verdict')!r}")
    js = committed_record(root, 'judge-s', eid)
    if js['verdict'] != 'S_PASS':
        require(rec['verdict'] == 'SKIPPED' and rec.get('reason') == f"judge-s recorded {js['verdict']}",
                'calibrate: should be SKIPPED')
        return
    require(rec['verdict'] != 'SKIPPED' and rec.get('device') in DEVICES, 'calibrate: should have run')
    if is_stop(rec['verdict']) and 'configs' not in rec:
        require(isinstance(rec.get('reason'), str) and rec['reason'] and rec.get('k_eq') is None,
                'calibrate: a stop without a reason')
        return
    require(list(rec['configs']) == [x['name'] for x in CAL_CONFIGS], 'calibrate: configuration set')
    for cfg in CAL_CONFIGS:
        res = rec['configs'][cfg['name']]
        _, ident, expected = cal_side(root, c, eid, cfg, rec['device'])
        require(as_json(res['config']) == as_json(cfg), f"calibrate {cfg['name']}: config")
        require(as_json(res['expected_worker']) == as_json(expected) and as_json(res['identity']) == as_json(ident),
                f"calibrate {cfg['name']}: expected worker or pass identity is not the contract's")
        require([x['game_index'] for x in res['per_game']] == list(seeds.MEASURED), f"calibrate {cfg['name']}: games")
        require(as_json(summary_of(res['per_game'])) == as_json(res['summary']),
                f"calibrate {cfg['name']}: the summary does not recompute")
        if files:
            raw, _ = config_files(root, cfg['name'])
            require(raw.is_file() and file_sha256(raw) == res['raw_sha256'], f"calibrate {cfg['name']}: raw file")
            got = config_result(cfg, read_jsonl_gz(raw), res['descriptive']['measured_wall_seconds'], expected,
                                res['raw_sha256'], ident)
            require(as_json(got) == as_json(res), f"calibrate {cfg['name']}: does not recompute from its raw file")
    want = calibrate_body(rec['configs'])
    require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'calibrate: the selection does not recompute')


# --- r1 --------------------------------------------------------------------------------------------------------------
def r1_plan(root: Path, c: dict, eid: str, k: int, device: str) -> tuple[dict, dict, dict]:
    models = c['models']['pairs']['h3c5']['identity']
    plan = {f'r1-{rt}': (rt, side_of(c, root, 'r1', 'h3c5', rt, k)) for rt in ('fast5', 'fast6')}
    idents = {n: pass_identity(eid, n, rt, k, models, device, seeds.G2_SEED) for n, (rt, _) in plan.items()}
    workers = {n: expected_worker(side, device) for n, (_, side) in plan.items()}
    return plan, idents, workers


def r1_verdict(result: dict, seeds_bad: list) -> str:
    if seeds_bad:
        return 'STOP_RUNTIME'
    v = comparison_verdict([result])
    return {'PASS': 'R1_PASS', 'FAIL': 'R1_FAIL'}.get(v, v)


def r1_results(passes: dict, idents: dict, workers: dict) -> dict:
    require(sorted(passes) == sorted(R1_PASSES), f'r1: the passes are {sorted(passes)}, not {R1_PASSES}')
    result = compare({k: passes[k] for k in R1_PASSES}, idents, workers, list(seeds.R1_INDICES))
    seeds_bad = seed_problems(passes, seeds.G2_SEED)
    verdict = r1_verdict(result, seeds_bad)
    key = workers['r1-fast6']['cert_key'] if verdict == 'R1_PASS' else None
    out = {'verdict': verdict, 'comparison': result, 'seed_problems': seeds_bad, 'identities': idents,
           'workers': workers, 'certified_keys': [key] if key else []}
    reason = '; '.join(x for x in (comparison_reason([result]), *seeds_bad) if x)
    return {**out, 'reason': reason} if reason else out


def r1_skip_reason(root: Path, eid: str) -> str | None:
    cal = committed_record(root, 'calibrate', eid)
    return None if cal['verdict'] in ('MATCHED', 'APPROX') else f"calibrate recorded {cal['verdict']}"


def r1_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'r1')
    why = r1_skip_reason(root, eid)
    if why is not None:
        return skipped(args, root, 'r1', c, sha, eid, why, log)
    no_play_in_finish(args, 'r1')
    k = committed_record(root, 'calibrate', eid)['k_eq']
    device = check_device(args)
    g = guard(root, args, c)
    rec = {'format': record_format('r1'), **log_field(args, 'r1'), 'device': device, 'factor': k}
    try:
        plan, idents, workers = r1_plan(root, c, eid, k, device)
        passes, walls = {}, {}
        for name, (rt, side) in plan.items():
            passes[name], walls[name] = run_pass(
                rt, tasks_of(idents[name], side, device, seeds.G2_SEED, seeds.R1_INDICES), name, WORKERS, log)
        raw = runs_dir(root, 'r1', 'r1.jsonl.gz')
        raw_sha = write_raw(raw, [r for rows in passes.values() for r in rows])
        rec.update(r1_results(passes, idents, workers), wall_seconds=walls,
                   raw={'path': raw.relative_to(root).as_posix(), 'sha256': raw_sha})
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}', certified_keys=[])
    rec = {**rec, **stamp(sha, eid, g.check())}
    p1.publish(root / record_path('r1'), rec)
    log(f"[bignet-b3] r1 {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


def verify_r1(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('verdict') in VERDICTS['r1'], f"r1: verdict {rec.get('verdict')!r}")
    why = r1_skip_reason(root, eid)
    if why is not None:
        require(rec['verdict'] == 'SKIPPED' and rec.get('reason') == why, 'r1: should be SKIPPED')
        return
    k = committed_record(root, 'calibrate', eid)['k_eq']
    require(rec['verdict'] != 'SKIPPED' and rec.get('device') in DEVICES and rec.get('factor') == k,
            'r1: should have run at k_eq')
    if is_stop(rec['verdict']) and 'identities' not in rec:
        require(isinstance(rec.get('reason'), str) and rec['reason'] and rec.get('certified_keys') == [],
                'r1: a stop without a reason')
        return
    check_comparison(rec['comparison'], R1_PASSES, len(seeds.R1_INDICES), 'r1')
    require(isinstance(rec.get('seed_problems'), list), 'r1: seed problems')
    require(rec['verdict'] == r1_verdict(rec['comparison'], rec['seed_problems']), 'r1: verdict does not recompute')
    _, idents, workers = r1_plan(root, c, eid, k, rec['device'])
    require(as_json(rec['identities']) == as_json(idents) and as_json(rec['workers']) == as_json(workers),
            'r1: the pass and worker identities are not the contract\'s')
    require(rec.get('certified_keys') == ([workers['r1-fast6']['cert_key']] if rec['verdict'] == 'R1_PASS' else []),
            'r1: certification keys')
    if rec['verdict'] != 'R1_PASS':
        require(isinstance(rec.get('reason'), str) and rec['reason'], 'r1: a failure without a reason')
    if files:
        got = r1_results(raw_passes(root, rec['raw']), idents, workers)
        require(as_json(got) == as_json({k2: rec.get(k2) for k2 in got}), 'r1: does not recompute from its raw file')


# --- judge -----------------------------------------------------------------------------------------------------------
def judge_body(recs: dict) -> dict:
    """Draft section 5, first matching row."""
    js = recs['judge-s']
    out = {'S': js['P'], 'S_marks': js['marks'], 'T': None, 'T_marks': [], 'k_eq': None, 'match': None,
           'arena_t': 'NOT_TESTED', 'reason': None}
    if js['verdict'] == 'S_STOP':
        return {**out, 'verdict': js['arena_s'], 'reason': js['reason']}
    if js['verdict'] == 'S_FAIL':
        return {**out, 'verdict': 'NOT_STRONGER'}
    require(js['verdict'] == 'S_PASS', f"judge-s verdict {js['verdict']!r}")
    cal, r1, at = recs['calibrate'], recs['r1'], recs['arena-t']
    out.update(arena_t='NOT_AVAILABLE', k_eq=cal.get('k_eq'), match=cal['verdict'])
    if is_stop(cal['verdict']):
        return {**out, 'verdict': 'NET_BETTER_SLOW', 'reason': 'T_STOPPED', 'stopped': ['calibrate', cal['verdict'],
                                                                                         cal.get('reason')]}
    require(cal['verdict'] != 'SKIPPED', 'calibrate SKIPPED after S_PASS')
    if cal['verdict'] == 'NOT_MATCHED':
        return {**out, 'verdict': 'NET_BETTER_SLOW', 'reason': 'T_NOT_MATCHED'}
    if is_stop(r1['verdict']):
        return {**out, 'verdict': 'NET_BETTER_SLOW', 'reason': 'T_STOPPED', 'stopped': ['r1', r1['verdict'],
                                                                                         r1.get('reason')]}
    if r1['verdict'] == 'R1_FAIL':
        return {**out, 'verdict': 'NET_BETTER_SLOW', 'reason': 'T_R1_FAILED'}
    require(r1['verdict'] == 'R1_PASS', f"r1 verdict {r1['verdict']!r} after {cal['verdict']}")
    if is_stop(at['verdict']):
        return {**out, 'verdict': 'NET_BETTER_SLOW', 'reason': 'T_STOPPED', 'stopped': ['arena-t', at['verdict'],
                                                                                         at.get('reason')]}
    require(at['verdict'] == 'PLAYED', f"arena-t verdict {at['verdict']!r} after R1_PASS")
    P = at['block']['P']
    marks = ['WEAKER'] if P['upper_one_sided'] < -DELTA else []
    out.update(T=P, T_marks=marks, arena_t='TESTED')
    if P['lower_one_sided'] > 0:
        return {**out, 'verdict': 'BIGNET_STRONGER' if cal['verdict'] == 'MATCHED' else 'BIGNET_APPROX_STRONGER'}
    return {**out, 'verdict': 'NET_BETTER_SLOW', 'reason': 'T_NOT_SIGNIFICANT'}


def judge_inputs(root: Path, eid: str) -> dict:
    return {s: committed_record(root, s, eid) for s in ('judge-s', 'calibrate', 'r1', 'arena-t')}


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'judge')
    g = guard(root, args, c, [record_path(s) for s in STAGES[:-1]])
    body = judge_body(judge_inputs(root, eid))
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, g.check()), **body}
    p1.publish(root / record_path('judge'), rec)
    log(f"[bignet-b3] judge: {rec['verdict']} reason {rec.get('reason')} arena T {rec['arena_t']} "
        f"k_eq {rec.get('k_eq')} ({rec.get('match')})", flush=True)
    return rec


# --- verify ----------------------------------------------------------------------------------------------------------
def check_stamp(c: dict, eid: str, rec: dict, stage: str, root: Path, crel: str = CONTRACT) -> None:
    git = rec.get('git') or {}
    require(rec.get('format') == record_format(stage) and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{stage}: not a valid record from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{crel}"], cwd=root, text=True)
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


def verify_prepare(c: dict, rec: dict) -> None:
    from analysis import tb_v3_bignet as bn

    require(rec.get('device') in DEVICES, 'prepare: device')
    if check_stop(rec, 'prepare'):
        return
    x = rec['checked']
    require(set(x['models']) == set(c['models']['pairs']), 'prepare: model pairs')
    for name, m in x['models'].items():
        require(m['model_hash'] == bn.model_hash(c['models']['pairs'][name]['identity']), f'prepare: pair {name}')
    require(x['b2']['keys'] == base_keys(c) and x['b2']['b2_judge'] == 'CPU_POLICY_OK', 'prepare: B2 records / keys')
    require(x['raw_sha256'] == {'b2_r1': c['models']['b2_r1']['raw_sha256'],
                                'ls_r1': c['models']['ls_r1']['raw_sha256']} and x['fast6_evidence'] == 'PASS',
            'prepare: raw files / fast6 evidence')
    require(x['smoke']['game_index'] == seeds.SMOKE.start, 'prepare: smoke game')


def verify_g0(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('device') in DEVICES, 'g0: device')
    if check_stop(rec, 'g0') and 'identities' not in rec:
        return
    m = c['models']
    require(list(rec['comparisons']) == list(PAIRS_USED), 'g0: not the two pairs')
    refs = {'big': 'b2-r1-fast6', 'h3c5': 'ls-r1-fast6'}
    for pair in PAIRS_USED:
        check_comparison(rec['comparisons'][pair], [refs[pair], f'g0-{pair}'], len(seeds.G0_INDICES), f'g0 {pair}')
    require(m['b2_r1']['raw_sha256'] and m['ls_r1']['raw_sha256'], 'g0: reference raw files')
    require(isinstance(rec.get('seed_problems'), list), 'g0: seed problems')
    v = comparison_verdict(list(rec['comparisons'].values()))
    require(rec['verdict'] == ('G0_PASS' if v == 'PASS' and not rec['seed_problems'] else 'STOP_RUNTIME'),
            'g0: verdict does not recompute')
    _, idents, workers = g0_plan(root, c, eid, rec['device'])
    require(as_json(rec['identities']) == as_json(idents) and as_json(rec['workers']) == as_json(workers),
            'g0: the pass and worker identities are not the contract\'s')
    if files:
        got = g0_results(root, c, raw_passes(root, rec['raw']), idents, workers, rec['device'])
        require(as_json(got) == as_json({k: rec.get(k) for k in got}), 'g0: does not recompute from its raw file')


def verify_judge_s(root: Path, eid: str, rec: dict) -> None:
    want = judge_s_body(committed_record(root, 'arena-s', eid))
    require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'judge-s: does not recompute')


def verify_judge(root: Path, eid: str, rec: dict) -> None:
    want = judge_body(judge_inputs(root, eid))
    require(rec.get('verdict') in VERDICTS['judge'], f"judge: verdict {rec.get('verdict')!r}")
    require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'judge: does not recompute')
    require(want.get('reason') in (None, *REASONS) or is_stop(want['verdict']), 'judge: reason')


def verify_stage(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, committed_only: bool = True,
                 files: bool = True) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and (committed(path, root) or not committed_only), f'{rel}: the {stage} record is not '
                                                                             'committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    check_stamp(c, eid, rec, stage, root, crel)
    if stage == 'prepare':
        verify_prepare(c, rec)
    elif stage == 'g0':
        verify_g0(root, c, eid, rec, files)
    elif stage == 'suites':
        check_suites_record(root, rec, c)
    elif stage in ('arena-s', 'arena-t'):
        verify_arena(root, c, eid, rec, stage[-1], files)
    elif stage == 'judge-s':
        verify_judge_s(root, eid, rec)
    elif stage == 'calibrate':
        verify_calibrate(root, c, eid, rec, files)
    elif stage == 'r1':
        verify_r1(root, c, eid, rec, files)
    elif stage == 'judge':
        verify_judge(root, eid, rec)
    return rec


def verify_prior(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, files: bool = True) -> None:
    """Every earlier stage's record verifies; the chain stages must have passed (draft 4.0)."""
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


STAGE_FUNCS = {'prepare': prepare, 'g0': g0_stage, 'suites': suites_stage,
               'arena-s': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='s'),
               'judge-s': judge_s_stage, 'calibrate': calibrate_stage, 'r1': r1_stage,
               'arena-t': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='t'),
               'judge': judge_stage}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument('--contract', default=None)
        p.add_argument('--log-name', default=None)
        p.add_argument('--device', default=DEVICE)
        p.add_argument('--finish', action='store_true', help='refuse to play or measure (the runner\'s finish mode)')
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
        return
    import torch
    torch.set_num_threads(THREADS)
    out = verify(args) if args.cmd == 'verify' else STAGE_FUNCS[args.cmd](args, ROOT)
    print(json.dumps({k: out.get(k) for k in ('verdict', 'exit_code', 'log_name') if k in out} or
                     {'stage': args.cmd, 'published': record_path(args.cmd)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
