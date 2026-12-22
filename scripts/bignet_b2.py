"""BIGNET-B2-1: how long does a TB-V3 move take with the big network (N3 policy + B1 value), and which H3 budget
takes as long?

Contract draft: ``docs/h7r/v9/BIGNET-B2-1-draft.md`` (v3; every section 9 decision approved 2026-12-23). Timing only,
never strength. The engine is TB-V3 unchanged; the models and the tree budget come through the new factory
``analysis.tb_v3_bignet`` (draft 2.1), on fast5 (the reference runtime) and fast6.

    prepare   contract, sources, seeds, the model files against the B0 / B1 / LEARN-SCALE-1 records, every model pair
              through the factory checks, the fast6 evidence, the LEARN-SCALE-1 R1 raw file, an empty runs folder,
              then a one-game smoke test of the big network on fast5 and on fast6 (time estimate only)
    g0        G0-a: the factory at S50 (H3 + H6 v3, fast5) against the canonical fast5 agent on the G2 games 10-29;
              G0-b: the factory at S400 (H3 + C5) on fast5 and on fast6 against the LEARN-SCALE-1 R1 raw games 10-29.
              Every game equal after the identity checks (``learn_scale.compare_passes``), else G0_FAIL
    r1        the big network at S400 on fast5 and on fast6, G2 games 10-69, 8 workers: R1_PASS, R1_FAIL (identity,
              completion and legality fine, a game record differs) or STOP_RUNTIME / STOP_ILLEGAL
    measure   per configuration a fresh 8-worker pool: a warm-up game per worker, a barrier, the 40 measured games
              from one queue (all counted), filler games while the queue is empty, stopped between moves when the
              last measured game ends (draft 3.3). The runtime of the H3 side follows R1 (fast6 on R1_PASS, fast5 on
              R1_FAIL); a finished configuration is kept, an interrupted one starts again
    judge     draft 4: the equal-time budget (MATCHED / NON_MONOTONIC_REVIEW / FASTER / OUT_OF_GRID_HIGH / BETWEEN),
              the B3 hours and CPU_POLICY_OK / GPU_POLICY_FIRST, the G0 / R1 results and the fast6 certification key

    python scripts/bignet_b2.py write-contract      # after the review; approvals all false
    bash scripts/bignet_b2_run.sh                   # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
import gzip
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

import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402

FORMAT = 'v9-bignet-b2-contract-v1'
CONTRACT_ID = 'BIGNET-B2-1'
D = 'docs/h7r/v9/BIGNET-B2-1'
CONTRACT = f'{D}/bignet-b2-contract.json'
DRAFT = 'docs/h7r/v9/BIGNET-B2-1-draft.md'
PLAN = 'docs/h7r/v9/V9-BIGNET-PLAN.md'
TASK = 'docs/agents/tasks/T-021-bignet-b2.md'
RUNS = 'runs/h7r/BIGNET-B2-1'

DEVICE = 'cuda'
DEVICES = (DEVICE,)            # tests add 'cpu'
WORKERS = 8
THREADS = 4                    # the parent's torch threads (the engine workers run the policy on 1 thread)

PATHS = {'n3': 'runs/h7r/BIGNET-B0-1/n3/e10/best.pt', 'h3': 'runs/h3_policy_64x4/best.pt',
         'h6v3': 'runs/h6_value_head_v3/best.pt', 'c5': 'runs/h7c/c5/value/best.pt',
         'b1a': 'runs/h7r/BIGNET-B1-1/a/sp/best.pt', 'b1b': 'runs/h7r/BIGNET-B1-1/b/sp/best.pt'}
PAIR_FILES = {'big': ('n3', 'b1b'), 'h3c5': ('h3', 'c5'), 'h3b1a': ('h3', 'b1a'), 'h3h6': ('h3', 'h6v3')}
B0 = {'judge': 'docs/h7r/v9/BIGNET-B0-1/judge.json', 'train_n3': 'docs/h7r/v9/BIGNET-B0-1/train-n3.json'}
B1 = {s: f'docs/h7r/v9/BIGNET-B1-1/{s}.json' for s in ('prepare', 'sp-a', 'sp-b', 'judge')}
LS_PREPARE = 'docs/h7r/v9/LEARN-SCALE-1/prepare.json'
LS_CONTRACT = 'docs/h7r/v9/LEARN-SCALE-1/learn-scale-contract.json'
LS_R1_RAW = 'runs/h7r/LEARN-SCALE-1/recert/r1.jsonl.gz'
MODEL_KEYS = ('policy_checkpoint_sha256', 'policy_metadata_sha256', 'value_checkpoint_sha256',
              'value_metadata_sha256')
POLICY_KEYS = MODEL_KEYS[:2]

# measure configurations (draft 3.3): runtime 'r' is fast6 on R1_PASS, fast5 on R1_FAIL
CONFIGS = (
    {'name': 'big-fast5', 'pair': 'big', 'runtime': 'fast5', 'factor': 8},
    {'name': 'big-fast6', 'pair': 'big', 'runtime': 'fast6', 'factor': 8, 'only': 'R1_PASS'},
    {'name': 'h3c5-s400', 'pair': 'h3c5', 'runtime': 'r', 'factor': 8},
    {'name': 'h3c5-s600', 'pair': 'h3c5', 'runtime': 'r', 'factor': 12},
    {'name': 'h3c5-s800', 'pair': 'h3c5', 'runtime': 'r', 'factor': 16},
    {'name': 'h3c5-s1200', 'pair': 'h3c5', 'runtime': 'r', 'factor': 24},
    {'name': 'h3b1a-s400', 'pair': 'h3b1a', 'runtime': 'r', 'factor': 8, 'descriptive': True},
)
H_FACTORS = (8, 12, 16, 24)
TOLERANCE = Fraction(1, 10)
B3_PAIRS = 1_200
B3_LIMIT_HOURS = 48
EQUAL_TIME = ('MATCHED', 'NON_MONOTONIC_REVIEW', 'FASTER', 'OUT_OF_GRID_HIGH', 'BETWEEN')

STAGES = ('prepare', 'g0', 'r1', 'measure', 'judge')
APPROVALS = ('prepare', 'run')
APPROVAL = {'prepare': 'prepare', **{s: 'run' for s in STAGES[1:]}}
PASSED = {'prepare': ('PASS',), 'g0': ('G0_PASS',), 'r1': ('R1_PASS', 'R1_FAIL'), 'measure': ('MEASURED',)}
VERDICTS = {'prepare': ('PASS', 'STOP_RUNTIME'), 'g0': ('G0_PASS', 'G0_FAIL', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
            'r1': ('R1_PASS', 'R1_FAIL', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
            'measure': ('MEASURED', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
            'judge': ('CPU_POLICY_OK', 'GPU_POLICY_FIRST', 'STOP_RUNTIME')}
SOURCES = (
    'scripts/bignet_b2.py',
    'src/analysis/tb_v3_bignet.py',
    'src/hybrid/bignet_b2_seeds.py',
    'scripts/learn_scale.py',
    'scripts/h7c_selfplay.py',
    'scripts/h7c_arena.py',
    'scripts/h7c_budget.py',
    'scripts/run_mcts_v8_benchmark.py',
    'scripts/selfplay_throughput_s400.py',
    'scripts/h7r_budget.py',
    'scripts/h7r_p1.py',
    'src/analysis/canonical.py',
    'src/analysis/tb_v3_net.py',
    'src/analysis/tb_v3_fast6_evidence.py',
    'src/hybrid/h4_policy.py',
    'src/hybrid/h7c_targets.py',
    'src/hybrid/h7r_ledger.py',
    'src/hybrid/progress.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'models', 'gate', 'configs',
        'rules', 'seeds', 'stages', 'output', 'sources', 'scope'}


# --- small helpers ---------------------------------------------------------------------------------------------------
def as_json(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def read_json(root: Path, rel: str) -> dict:
    return json.loads((Path(root) / rel).read_text(encoding='utf-8'))


def read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return [json.loads(x) for x in handle if x.strip()]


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
    return f'v9-bignet-b2-{stage}-v1'


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def committed_record(root: Path, stage: str, eid: str) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: the {stage} record is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {stage} record is of another experiment')
    return rec


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def runs_dir(root: Path, *parts: str) -> Path:
    return Path(root).joinpath(RUNS, *parts)


def stop_kind(exc: BaseException) -> str:
    """``h7c_selfplay.play_game`` raises 'is not legal' for an illegal move; anything else is a runtime stop."""
    return 'STOP_ILLEGAL' if 'is not legal' in str(exc) else 'STOP_RUNTIME'


# --- contract --------------------------------------------------------------------------------------------------------
def model_pairs(root: Path) -> dict:
    """The four SHA-256 of every model pair, read from the records (draft 2): N3 from B0 train-n3 and B1 prepare (they
    must agree; the metadata only B1 has), the B1 values from their sp records, H3 / H6 v3 from ``tb_v3.MODELS``, C5
    from the LEARN-SCALE-1 R1 record."""
    from analysis import tb_v3

    root = Path(root)
    b0, b1p = read_json(root, B0['train_n3']), read_json(root, B1['prepare'])
    spa, spb = read_json(root, B1['sp-a']), read_json(root, B1['sp-b'])
    require(read_json(root, B0['judge']).get('verdict') == 'GO', 'BIGNET-B0-1 is not GO')
    require(read_json(root, B1['judge']).get('verdict') == 'PASS', 'BIGNET-B1-1 is not PASS')
    arm_b = b1p['checked']['arms']['b']
    require(b0['files']['best.pt'] == arm_b['checkpoint_sha256'], 'N3: B0 train-n3 and B1 prepare disagree')
    require(spa['verdict'] == 'CANDIDATE' and spb['verdict'] == 'CANDIDATE', 'B1: an arm has no candidate')
    h3 = {k: tb_v3.MODELS[k] for k in POLICY_KEYS}
    ls = read_json(root, LS_PREPARE)['r1']
    h3c5 = {k: ls['model'][k] for k in MODEL_KEYS}
    require({k: h3c5[k] for k in POLICY_KEYS} == h3, 'LEARN-SCALE-1 R1 was not on H3')

    def value(rec):
        return {'value_checkpoint_sha256': rec['candidate']['checkpoint_sha256'],
                'value_metadata_sha256': rec['candidate']['metadata_sha256']}
    ids = {'big': {'policy_checkpoint_sha256': arm_b['checkpoint_sha256'],
                   'policy_metadata_sha256': arm_b['metadata_sha256'], **value(spb)},
           'h3c5': h3c5, 'h3b1a': {**h3, **value(spa)}, 'h3h6': {k: tb_v3.MODELS[k] for k in MODEL_KEYS}}
    return {name: {'policy': PATHS[p], 'value': PATHS[v], 'identity': ids[name]}
            for name, (p, v) in PAIR_FILES.items()}


def contract_body(root=ROOT) -> dict:
    from analysis import tb_v3_bignet as bn
    from hybrid import bignet_b2_seeds as seeds

    root = Path(root)
    basis = {**{f'b0_{k}': v for k, v in B0.items()}, **{f'b1_{k}': v for k, v in B1.items()},
             'ls_prepare': LS_PREPARE, 'ls_contract': LS_CONTRACT, 'plan': PLAN}
    ls = read_json(root, LS_PREPARE)['r1']
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'V9-BIGNET-PLAN B2: per-move time of TB-V3 with the BIGNET-B0-1 N3 policy and the BIGNET-B1-1 b '
                   'value at S400 against H3 + C5 at S400-S1200, the equal-time budget for B3 and whether B3 needs a '
                   'GPU policy first; the factory gates G0 and the fast6 re-certification R1. Timing only, never '
                   'strength, never a model adoption',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'plan': PLAN, 'task': TASK,
                  'approval': 'user 2026-12-23 00:11 KST: all seven section 9 decisions as recommended'},
        'basis': {k: {'path': p, 'sha256': file_sha256(root / p)} for k, p in basis.items()},
        'models': {'pairs': model_pairs(root),
                   'ls_r1': {'raw': LS_R1_RAW, 'raw_sha256': ls['raw']['sha256'], 'verdict': ls['verdict'],
                             'identities': {k: ls['identities'][k] for k in ('fast5', 'fast6')}}},
        'gate': {'factory': 'analysis.tb_v3_bignet', 'stages': {s: {r: list(f) for r, f in m.items()}
                                                               for s, m in bn.GATE.items()},
                 'factors': list(bn.FACTORS), 'policy_archs': [list(a) for a in bn.POLICY_ARCHS],
                 'heads': [list(h) for h in bn.HEADS], 'pair_keys': list(bn.PAIR_KEYS),
                 'cert_key': 'SHA-256 of {models (4 SHA-256), runtime, runtime_hash, factor}; a fast6 agent without '
                             'its key in the certified set is uncertified (timing only)'},
        'configs': [dict(c) for c in CONFIGS],
        'rules': {
            'g0': 'G0-a: factory k=1 fast5 (H3 + H6 v3) vs analysis.canonical fast5, G2 games 10-29; G0-b: factory '
                  'k=8 (H3 + C5) fast5 and fast6 vs the LEARN-SCALE-1 R1 raw fast5 / fast6 games 10-29; every '
                  'comparison learn_scale.compare_passes PASS -> G0_PASS; an equality failure -> G0_FAIL; an identity '
                  'failure, a missing or changed raw file or a crash -> STOP_RUNTIME (STOP_ILLEGAL for an illegal '
                  'move). Anything but G0_PASS stops the contract',
            'r1': "big network k=8 fast5 vs fast6, G2 games 10-69, 8 workers: PASS -> R1_PASS (certification key "
                  "(big, fast6, k=8)); failure 'equality' -> R1_FAIL (measure and B3 on fast5); failure 'identity' "
                  'or a crash -> STOP_RUNTIME, an illegal move -> STOP_ILLEGAL (contract stops)',
            'measure': '8 workers, one warm-up game per worker (games 40-47), barrier, the 40 measured games (0-39) '
                       'all counted, filler games (50-249) keep every worker busy until the last measured game ends; '
                       'T = sum of the seconds of every engine move / their number; G = mean game seconds; game '
                       'bootstrap of T (ratio of sums, 10,000 resamples, seed fixed); runtime r = fast6 on R1_PASS, '
                       'fast5 on R1_FAIL; big-fast6 only on R1_PASS; a finished configuration is kept, an interrupted '
                       'one is measured again from the start',
            'equal_time': 'T_B = T(big, r), T_H(k) = T(h3c5, r, k); d(k) = |T_H(k) / T_B - 1| (exact fractions of the '
                          'recorded floats); in order: a non-finite or non-positive T -> STOP_RUNTIME; MATCHED(k) for '
                          'the smallest d <= 1/10 (ties: smaller k); NON_MONOTONIC_REVIEW unless T_H(8) < T_H(12) < '
                          'T_H(16) < T_H(24); FASTER if T_B < T_H(8); OUT_OF_GRID_HIGH if T_B > T_H(24); else '
                          'BETWEEN(k1, k2) for the neighbours around T_B. MATCHED with a non-monotonic T_H carries the '
                          'warning NON_MONOTONIC',
            'b3': 'B3_hours = [2400 (G_B + G_H(8)) / 2 + 2400 (G_B + G_eq) / 2] / (8 x 3600); G_eq = G_H(k) for '
                  'MATCHED(k), G_H(8) for FASTER, G_B otherwise; <= 48 -> CPU_POLICY_OK, else GPU_POLICY_FIRST (an '
                  'operational estimate; the user decides)',
            'limit_hours': B3_LIMIT_HOURS, 'tolerance': str(TOLERANCE), 'b3_pairs': B3_PAIRS},
        'seeds': {'g2': {'seed': seeds.G2_SEED, 'cycle': seeds.CYCLE, 'g0': [seeds.G0_INDICES.start,
                                                                           seeds.G0_INDICES.stop],
                         'r1': [seeds.R1_INDICES.start, seeds.R1_INDICES.stop]},
                  'measure_run_seed': seeds.MEASURE_RUN_SEED,
                  'blocks': {k: [r.start, r.stop] for k, r in (('measured', seeds.MEASURED), ('warmup', seeds.WARMUP),
                                                                ('smoke', seeds.SMOKE), ('filler', seeds.FILLER))},
                  'bootstrap_seed': seeds.BOOTSTRAP_SEED, 'bootstrap_resamples': seeds.BOOTSTRAP_RESAMPLES},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in SOURCES],
        'scope': 'timing and same-move gates only: no arena, no model adoption, never canonical; the web, benchmarks '
                 'and analysis.canonical unchanged; RenjuNet-derived models stay under runs/',
    }


def load_contract(path=None, root=ROOT, stage=None) -> tuple[dict, str, str]:
    """The committed contract checked in full: every field except the approval flags equals ``contract_body``."""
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
    want = contract_body(root)
    require([r.get('path') for r in c['sources']] == list(SOURCES), f'{path}: the source list is not {list(SOURCES)}')
    changed = [r['path'] for r, w in zip(c['sources'], want['sources']) if r.get('sha256') != w['sha256']]
    require(not changed, f'checkout differs from pinned sources: {changed}')
    got, exp = as_json(c), as_json(want)
    got.pop('approved')
    exp.pop('approved')
    diff = sorted(k for k in KEYS if got.get(k) != exp.get(k))
    require(not diff, f'{path}: the contract differs from this checkout in {diff}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[APPROVAL[stage]] is True, f'{path}: {APPROVAL[stage]} (stage {stage}) is not approved')
    return c, file_sha256(path), p1.experiment_sha256(c)


def check_previous(root: Path, stage: str, eid: str) -> None:
    """Every earlier stage recorded a verdict that lets this one run (the runner stops before, this refuses too)."""
    for s in STAGES[:STAGES.index(stage)]:
        rec = committed_record(root, s, eid)
        require(rec.get('verdict') in PASSED[s], f'{s} recorded {rec.get("verdict")}: the experiment stopped there')


def begin(args, root: Path, stage: str) -> tuple[dict, str, str]:
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    out = Path(root) / record_path(stage)
    require(not out.exists(), f'{out} exists: never overwritten')
    if stage != 'prepare':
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


def guard(root: Path, args, c: dict) -> Guard:
    files = [DRAFT, *[r['path'] for r in c['basis'].values()]]
    return Guard(root, contract_path(getattr(args, 'contract', None), root), c, files)


# --- worker side: one runtime per process (learn_scale's initialisers) -----------------------------------------------
_W: dict = {}
_STOP = None


class Stopped(Exception):
    """A filler game stopped between moves once the last measured game ended."""


class Stoppable:
    """A filler game's agent: refuses the next move once the stop event is set (the game is dropped)."""

    def __init__(self, agent):
        self._agent = agent

    def select_move(self, game):
        if _STOP is not None and _STOP.is_set():
            raise Stopped()
        return self._agent.select_move(game)

    def __getattr__(self, name):
        return getattr(self._agent, name)


def make_side(side: dict, seed: int, device: str):
    """One agent in a worker: the canonical fast5 agent (G0-a reference) or a ``tb_v3_bignet`` gate agent."""
    import learn_scale as ls

    from analysis import tb_v3, tb_v3_bignet as bn

    if side['kind'] == 'canonical':
        import h7c_arena as ar

        from analysis import canonical

        require(ls._W.get('runtime') == 'fast5', 'the canonical agent outside a fast5 worker')
        policy, leaf = ar._loaded(side['policy'], side['value'], device)
        agent = canonical.make_canonical_agent(policy, leaf, seed, side['policy'], side['value'])
        info = {'model_hash': bn.model_hash({k: tb_v3.MODELS[k] for k in MODEL_KEYS}), 'cert_key': None,
                'uncertified': False}
    else:
        require(side['kind'] == 'gate' and ls._W.get('runtime') == side['runtime'],
                f"a {side.get('runtime')} side in a {ls._W.get('runtime')} worker")
        agent = bn.make_gate_agent(side['stage'], side['runtime'], side['factor'], side['policy'], side['value'],
                                   seed, device, expected=side['expected'],
                                   certified=frozenset(side.get('certified', ())))
        info = {k: agent.bignet[k] for k in ('model_hash', 'cert_key', 'uncertified')}
    if _W.get('calls0') is None:
        base = getattr(agent, 'base', agent)
        _W['models'] = (base.root_policy, base.leaf_value)
        _W['calls0'] = counters()
    _W['agent'], _W['info'] = agent, info
    return agent


def counters() -> list:
    policy, leaf = _W['models']
    return [policy.calls, leaf.calls, leaf.cache_hits]


def worker_info(device: str) -> dict:
    import learn_scale as ls

    return {**ls.worker_identity(device, _W.get('agent')), **(_W.get('info') or {})}


def _reset() -> None:
    for k in ('agent', 'info', 'calls0', 'models'):
        _W.pop(k, None)


def _game_chunk(tasks: list[dict]) -> list[dict]:
    import h7c_selfplay as sp

    out = []
    for t in tasks:
        _reset()
        row = sp.play_game(t, make_agent=lambda seed, t=t: make_side(t['side'], seed, t['device']))
        out.append({**row, 'worker_identity': worker_info(t['device'])})
    return out


def _measure_init(mode, side, device, warm, counter, ready, start, stop):
    global _STOP
    import h7c_selfplay as sp
    import learn_scale as ls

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


# --- parent side: identities, passes, comparisons --------------------------------------------------------------------
def pass_identity(eid: str, name: str, runtime: str, factor: int, models: dict, device: str, run_seed: int) -> dict:
    """What every game of one pass shares (``h7c_selfplay.run_identity`` with this pass's runtime and budget)."""
    import h7c_selfplay as sp

    from analysis import tb_v3_bignet as bn

    ident = {**sp.run_identity(1, run_seed, models, device), 'experiment_sha256': eid, 'bignet_pass': name,
             'budget_factor': factor}
    if runtime == 'fast6':
        ident.update(runtime='fast6', runtime_hash=bn.runtime_hash('fast6', device))
    return ident


def gate_side(c: dict, stage: str, pair: str, runtime: str, factor: int, root: Path, certified=()) -> dict:
    p = c['models']['pairs'][pair]
    return {'kind': 'gate', 'stage': stage, 'runtime': runtime, 'factor': factor,
            'policy': str(Path(root) / p['policy']), 'value': str(Path(root) / p['value']),
            'expected': dict(p['identity']), 'certified': sorted(certified)}


def expected_worker(side: dict, device: str) -> dict:
    """The worker identity every game of a pass must end with (runtime bindings, budget, models, certification)."""
    import learn_scale as ls

    from analysis import tb_v3, tb_v3_bignet as bn

    if side['kind'] == 'canonical':
        return {**ls.expected_worker('fast5', device), 'budget': [50, 100],
                'model_hash': bn.model_hash({k: tb_v3.MODELS[k] for k in MODEL_KEYS}), 'cert_key': None,
                'uncertified': False}
    rt, k = side['runtime'], side['factor']
    key = bn.cert_key(side['expected'], rt, bn.runtime_hash(rt, device), k)
    b = bn.budget(k)
    return {**ls.expected_worker(rt, device), 'budget': [b['simulations'], b['tactical_simulations']],
            'model_hash': bn.model_hash(side['expected']), 'cert_key': key,
            'uncertified': rt == 'fast6' and key not in set(side.get('certified', ()))}


def tasks_of(identity: dict, side: dict, device: str, run_seed: int, indices, **extra) -> list[dict]:
    import h7c_selfplay as sp

    return [{'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(run_seed, 1, i),
             'opening_seed': sp.opening_seed(run_seed, 1, i), 'side': side, 'device': device, **extra}
            for i in indices]


def run_pass(mode: str, tasks: list[dict], label: str, workers: int, log=print) -> tuple[list[dict], float]:
    """A pass of games in a fresh spawn pool on ``mode`` (``learn_scale.run_pool``); the rows and the wall seconds."""
    import learn_scale as ls

    started = perf_counter()
    rows = ls.run_pool(mode, workers, _game_chunk, tasks, label, log=log)
    return rows, round(perf_counter() - started, 1)


def compare(passes: dict, identities: dict, workers: dict, want: list) -> dict:
    import learn_scale as ls

    return ls.compare_passes(passes, identities, workers, 'game_index', want)


def strip_pass(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != 'pass'} for r in rows]


def ls_r1_rows(root: Path, c: dict, mode: str, indices) -> list[dict]:
    """The LEARN-SCALE-1 R1 raw games of one pass, checked against the recorded file SHA-256."""
    m = c['models']['ls_r1']
    path = Path(root) / m['raw']
    require(path.is_file(), f'{m["raw"]}: the LEARN-SCALE-1 R1 raw file is missing')
    require(file_sha256(path) == m['raw_sha256'], f'{m["raw"]}: not the recorded LEARN-SCALE-1 R1 raw file')
    want = set(indices)
    return strip_pass([r for r in read_jsonl_gz(path) if r.get('pass') == mode and r.get('game_index') in want])


def write_raw(path: Path, rows: list[dict]) -> str:
    import learn_scale as ls

    return ls.jsonl_gz_write(path, sorted(rows, key=lambda r: (r['bignet_pass'], r['game_index'])))


def comparison_reason(results: list[dict]) -> str | None:
    """The failed comparisons' reasons in one line (a STOP / FAIL record carries it; None when all passed)."""
    failed = [r for r in results if r['verdict'] != 'PASS']
    if not failed:
        return None
    return '; '.join(str(x) for r in failed for x in (r.get('reasons') or [r.get('failure') or 'FAIL']))


def comparison_verdict(results: list[dict]) -> str:
    """PASS for all; an identity failure anywhere is a runtime stop, otherwise an equality failure is FAIL."""
    if any(r['verdict'] != 'PASS' and r['failure'] == 'identity' for r in results):
        return 'STOP_RUNTIME'
    if any(r['verdict'] != 'PASS' for r in results):
        return 'FAIL'
    return 'PASS'


# --- prepare ---------------------------------------------------------------------------------------------------------
def prepare(args, root=ROOT, log=print) -> dict:
    from analysis import tb_v3_fast6_evidence
    import h7c_selfplay as sp
    from hybrid import bignet_b2_seeds as seeds

    root = Path(root)
    c, sha, eid = begin(args, root, 'prepare')
    device = check_device(args)
    g = guard(root, args, c)
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), 'device': device}
    try:
        bad = {k: v for k, v in seeds.conflicts(root).items() if v}
        require(not bad, f'seed conflicts: {bad}')
        sp.check_seeds(seeds.G2_SEED, seeds.CYCLE, seeds.R1_INDICES, measurement=True)
        checked = {'models': check_model_files(root, c, device)}
        m = c['models']['ls_r1']
        require(m['verdict'] == 'PASS', 'LEARN-SCALE-1 R1 did not pass')
        path = root / m['raw']
        require(path.is_file() and file_sha256(path) == m['raw_sha256'], f'{m["raw"]}: missing or changed')
        checked['ls_r1_raw_sha256'] = m['raw_sha256']
        tb_v3_fast6_evidence.check_fast6_evidence(root)
        checked['fast6_evidence'] = 'PASS'
        rpath = runs_dir(root)
        left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                      if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
        require(not left, f'{RUNS} is not empty: {left[:5]}')
        release_models(device)
        checked['smoke'] = smoke(root, c, eid, device, log)
        rec.update(verdict='PASS', checked=checked)
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict='STOP_RUNTIME', reason=f'{type(exc).__name__}: {exc}')
    rec = {**rec, **stamp(sha, eid, g.check())}
    p1.publish(root / record_path('prepare'), rec)
    log(f"[bignet-b2] prepare {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


def check_model_files(root: Path, c: dict, device: str) -> dict:
    """Every pair's files have the contract's four SHA-256 and pass the factory's model checks (no agent built)."""
    from analysis import tb_v3_bignet as bn

    out = {}
    for name, p in c['models']['pairs'].items():
        ppath, vpath = str(root / p['policy']), str(root / p['value'])
        got = bn.model_identity(ppath, vpath)
        bad = sorted(k for k in MODEL_KEYS if got[k] != p['identity'][k])
        require(not bad, f'pair {name}: files differ from the contract in {bad}')
        policy, leaf = bn.loaded(ppath, vpath, device)
        models = bn.check_models(policy, leaf, ppath, vpath)
        out[name] = {'model_hash': bn.model_hash(p['identity']), 'policy_arch': models['policy_arch'],
                     'value_head': models['value_head']}
    return out


def release_models(device: str) -> None:
    """The parent's model checks loaded every pair: free them before the smoke workers load theirs."""
    from analysis import tb_v3_bignet as bn

    bn._MODELS.clear()
    bn._TRUNK.clear()
    if device.startswith('cuda'):
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()


def smoke(root: Path, c: dict, eid: str, device: str, log) -> dict:
    """One game of the big network on fast5 and on fast6 (single worker, uncertified): the time estimate only."""
    from hybrid import bignet_b2_seeds as seeds

    out = {}
    for rt in ('fast5', 'fast6'):
        side = gate_side(c, 'prepare', 'big', rt, 8, root)
        ident = pass_identity(eid, f'smoke-{rt}', rt, 8, side['expected'], device, seeds.MEASURE_RUN_SEED)
        idx = seeds.SMOKE.start
        rows, wall = run_pass(rt, tasks_of(ident, side, device, seeds.MEASURE_RUN_SEED, [idx]), f'smoke-{rt}', 1,
                              log)
        require(len(rows) == 1, f'smoke {rt}: {len(rows)} games')
        r = rows[0]
        require(r.get('worker_identity') == expected_worker(side, device),
                f'smoke {rt}: the worker is not on the expected runtime / budget / models')
        require(not r.get('truncated') and r.get('plies'), f'smoke {rt}: truncated or no engine move')
        require(all(r.get(k) == v for k, v in ident.items()), f'smoke {rt}: another pass identity')
        secs = [p['seconds'] for p in r['plies']]
        per_move = math.fsum(secs) / len(secs)
        out[rt] = {'game_index': idx, 'moves': len(secs), 'seconds_per_move': per_move,
                   'game_seconds': r['game_seconds'], 'wall_seconds': wall,
                   'estimate_r1_hours': 60 * r['game_seconds'] / WORKERS / 3600}
        log(f'[bignet-b2] smoke {rt}: {per_move:.3f} s / move, game {r["game_seconds"]:.0f} s, R1 pass about '
            f'{out[rt]["estimate_r1_hours"]:.2f} h (single-worker estimate)', flush=True)
    return out


# --- g0 --------------------------------------------------------------------------------------------------------------
def g0_plan(root: Path, c: dict, eid: str, device: str) -> tuple[dict, dict, dict]:
    """The four G0 passes from the contract: name -> (runtime, side), and each pass's identity and worker identity
    (what g0 runs and what verify demands of its record)."""
    from analysis import tb_v3
    from hybrid import bignet_b2_seeds as seeds

    h6, c5 = c['models']['pairs']['h3h6'], c['models']['pairs']['h3c5']
    require(h6['identity'] == {k: tb_v3.MODELS[k] for k in MODEL_KEYS}, 'G0-a pair is not tb_v3.MODELS')
    canon = {'kind': 'canonical', 'policy': str(Path(root) / h6['policy']), 'value': str(Path(root) / h6['value'])}
    spec = {'g0a-canonical': ('fast5', canon, 1, h6['identity']),
            'g0a-factory': ('fast5', gate_side(c, 'g0', 'h3h6', 'fast5', 1, root), 1, h6['identity']),
            'g0b-fast5': ('fast5', gate_side(c, 'g0', 'h3c5', 'fast5', 8, root), 8, c5['identity']),
            'g0b-fast6': ('fast6', gate_side(c, 'g0', 'h3c5', 'fast6', 8, root), 8, c5['identity'])}
    plan = {n: (rt, side) for n, (rt, side, _, _) in spec.items()}
    idents = {n: pass_identity(eid, n, rt, k, m, device, seeds.G2_SEED) for n, (rt, _, k, m) in spec.items()}
    workers = {n: expected_worker(side, device) for n, (_, side, _, _) in spec.items()}
    return plan, idents, workers


def g0_stage(args, root=ROOT, log=print) -> dict:
    from hybrid import bignet_b2_seeds as seeds

    root = Path(root)
    c, sha, eid = begin(args, root, 'g0')
    device = check_device(args)
    g = guard(root, args, c)
    rec = {'format': record_format('g0'), **log_field(args, 'g0'), 'device': device}
    try:
        plan, idents, workers = g0_plan(root, c, eid, device)
        passes, walls = {}, {}
        for name, (rt, side) in plan.items():
            passes[name], walls[name] = run_pass(
                rt, tasks_of(idents[name], side, device, seeds.G2_SEED, seeds.G0_INDICES), name, WORKERS, log)
        raw = runs_dir(root, 'g0', 'g0.jsonl.gz')
        raw_sha = write_raw(raw, [r for rows in passes.values() for r in rows])
        rec.update(g0_results(root, c, passes, idents, workers, device), wall_seconds=walls,
                   raw={'path': raw.relative_to(root).as_posix(), 'sha256': raw_sha})
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}')
    rec = {**rec, **stamp(sha, eid, g.check())}
    p1.publish(root / record_path('g0'), rec)
    log(f"[bignet-b2] g0 {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


def g0_results(root: Path, c: dict, passes: dict, idents: dict, workers: dict, device: str) -> dict:
    """The three comparisons and the G0 verdict (also what verify recomputes from the raw files)."""
    import learn_scale as ls
    from hybrid import bignet_b2_seeds as seeds

    want = list(seeds.G0_INDICES)
    a = compare({k: passes[k] for k in ('g0a-canonical', 'g0a-factory')},
                {k: idents[k] for k in ('g0a-canonical', 'g0a-factory')},
                {k: workers[k] for k in ('g0a-canonical', 'g0a-factory')}, want)
    ls_ident = c['models']['ls_r1']['identities']
    b = {}
    for rt in ('fast5', 'fast6'):
        mine = f'g0b-{rt}'
        b[rt] = compare({f'ls-{rt}': ls_r1_rows(root, c, rt, want), mine: passes[mine]},
                        {f'ls-{rt}': ls_ident[rt], mine: idents[mine]},
                        {f'ls-{rt}': ls.expected_worker(rt, device), mine: workers[mine]}, want)
    v = comparison_verdict([a, b['fast5'], b['fast6']])
    out = {'verdict': {'PASS': 'G0_PASS', 'FAIL': 'G0_FAIL'}.get(v, v), 'g0a': a, 'g0b': b,
           'identities': idents, 'workers': workers}
    reason = comparison_reason([a, b['fast5'], b['fast6']])
    return {**out, 'reason': reason} if reason else out


# --- r1 --------------------------------------------------------------------------------------------------------------
def r1_plan(root: Path, c: dict, eid: str, device: str) -> tuple[dict, dict, dict]:
    """The two R1 passes from the contract (the big network at k = 8 on fast5 and fast6)."""
    from hybrid import bignet_b2_seeds as seeds

    models = c['models']['pairs']['big']['identity']
    plan = {f'r1-{rt}': (rt, gate_side(c, 'r1', 'big', rt, 8, root)) for rt in ('fast5', 'fast6')}
    idents = {n: pass_identity(eid, n, rt, 8, models, device, seeds.G2_SEED) for n, (rt, _) in plan.items()}
    workers = {n: expected_worker(side, device) for n, (_, side) in plan.items()}
    return plan, idents, workers


def r1_stage(args, root=ROOT, log=print) -> dict:
    from hybrid import bignet_b2_seeds as seeds

    root = Path(root)
    c, sha, eid = begin(args, root, 'r1')
    device = check_device(args)
    g = guard(root, args, c)
    rec = {'format': record_format('r1'), **log_field(args, 'r1'), 'device': device}
    try:
        plan, idents, workers = r1_plan(root, c, eid, device)
        passes, walls = {}, {}
        for name, (rt, side) in plan.items():
            passes[name], walls[name] = run_pass(
                rt, tasks_of(idents[name], side, device, seeds.G2_SEED, seeds.R1_INDICES), name, WORKERS, log)
        raw = runs_dir(root, 'r1', 'r1.jsonl.gz')
        raw_sha = write_raw(raw, [r for rows in passes.values() for r in rows])
        rec.update(r1_results(passes, idents, workers), wall_seconds=walls,
                   time_ratio_descriptive=walls['r1-fast6'] / walls['r1-fast5'] if walls['r1-fast5'] else None,
                   raw={'path': raw.relative_to(root).as_posix(), 'sha256': raw_sha})
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}')
    rec = {**rec, **stamp(sha, eid, g.check())}
    p1.publish(root / record_path('r1'), rec)
    log(f"[bignet-b2] r1 {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''), flush=True)
    return rec


def r1_results(passes: dict, idents: dict, workers: dict) -> dict:
    from hybrid import bignet_b2_seeds as seeds

    result = compare({k: passes[k] for k in ('r1-fast5', 'r1-fast6')}, idents, workers, list(seeds.R1_INDICES))
    v = comparison_verdict([result])
    verdict = {'PASS': 'R1_PASS', 'FAIL': 'R1_FAIL'}.get(v, v)
    key = workers['r1-fast6']['cert_key'] if verdict == 'R1_PASS' else None
    out = {'verdict': verdict, 'comparison': result, 'identities': idents, 'workers': workers,
           'certified_keys': [key] if key else []}
    reason = comparison_reason([result])
    return {**out, 'reason': reason} if reason else out


# --- measure ---------------------------------------------------------------------------------------------------------
def certified_keys(c: dict, r1: dict) -> set:
    """fast6 keys certified for measure: the R1 pass record's and LEARN-SCALE-1 R1's (H3 + C5, fast6, k = 8) on the
    runtime hash that run recorded (a changed runtime gives another key: uncertified, timing only)."""
    from analysis import tb_v3_bignet as bn

    ls = c['models']['ls_r1']
    out = set(r1.get('certified_keys') or [])
    if ls['verdict'] == 'PASS':
        out.add(bn.cert_key(c['models']['pairs']['h3c5']['identity'], 'fast6',
                            ls['identities']['fast6']['runtime_hash'], 8))
    return out


def measure_runtime(r1_verdict: str) -> str:
    require(r1_verdict in PASSED['r1'], f'R1 {r1_verdict}: no measurement')
    return 'fast6' if r1_verdict == 'R1_PASS' else 'fast5'


def measure_plan(r1_verdict: str) -> list[dict]:
    """The configurations measured after this R1 verdict, each with its runtime resolved (draft 3.3)."""
    r = measure_runtime(r1_verdict)
    out = []
    for cfg in CONFIGS:
        if cfg.get('only') and cfg['only'] != r1_verdict:
            continue
        out.append({**cfg, 'runtime': r if cfg['runtime'] == 'r' else cfg['runtime']})
    return out


def bootstrap(per_game: list[dict]) -> dict:
    """Game bootstrap of T = sum(seconds) / sum(moves): the same ratio on every resample (seed fixed)."""
    from hybrid import bignet_b2_seeds as seeds

    s = [g['seconds'] for g in per_game]
    m = [g['moves'] for g in per_game]
    n, rng, vals = len(per_game), random.Random(seeds.BOOTSTRAP_SEED), []
    for _ in range(seeds.BOOTSTRAP_RESAMPLES):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(math.fsum(s[i] for i in idx) / sum(m[i] for i in idx))
    vals.sort()
    N = len(vals)
    return {'lower': vals[int(0.025 * N)], 'upper': vals[int(0.975 * N) - 1], 'resamples': N,
            'seed': seeds.BOOTSTRAP_SEED}


def per_game_of(rows: list[dict]) -> list[dict]:
    from hybrid import bignet_b2_seeds as seeds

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
    """T, G and the bootstrap from the per-game sums (what the record keeps and verify recomputes)."""
    moves = sum(g['moves'] for g in per_game)
    require(moves > 0, 'no engine move')
    T = math.fsum(g['seconds'] for g in per_game) / moves
    G = math.fsum(g['game_seconds'] for g in per_game) / len(per_game)
    require(finite(T) and T > 0 and finite(G) and G > 0, f'T {T!r} / G {G!r}: not finite and positive')
    return {'T': T, 'G': G, 'moves': moves, 'games': len(per_game), 'bootstrap': bootstrap(per_game)}


def descriptive_of(rows: list[dict], wall: float) -> dict:
    secs = sorted(p['seconds'] for r in rows for p in r['plies'])
    routes: dict[str, list] = {}
    for r in rows:
        for p in r['plies']:
            routes.setdefault(p['route'], []).append(p['seconds'])
    calls = {k: sum(r['calls'][k] for r in rows) for k in ('policy', 'value', 'value_cache_hits')}
    vram = [r['peak_vram_bytes'] for r in rows if r.get('peak_vram_bytes') is not None]
    return {'median_seconds': secs[len(secs) // 2], 'route_mean_seconds': {k: math.fsum(v) / len(v)
                                                                            for k, v in sorted(routes.items())},
            'route_moves': {k: len(v) for k, v in sorted(routes.items())}, 'calls': calls,
            'peak_vram_bytes': max(vram) if vram else None, 'workers_seen': len({r['worker_pid'] for r in rows}),
            'measured_wall_seconds': wall, 'moves_per_second': len(secs) / wall if wall > 0 else None}


def run_measure_config(cfg: dict, side: dict, ident: dict, device: str, workers: int, log=print, *,
                       init=None, game=None) -> tuple:
    """One configuration in a fresh pool (draft 3.3): the measured rows and the wall seconds of the measured phase.
    ``init`` / ``game`` replace the worker functions in tests only (module-level stand-ins, no engine)."""
    from hybrid import bignet_b2_seeds as seeds
    from hybrid.progress import Progress
    from selfplay_throughput_s400 import _wait_ready

    run_seed = seeds.MEASURE_RUN_SEED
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
    finally:
        ready.close()
        ready.join_thread()
    wall = max(r['ended'] for r in rows) - t0
    return rows, wall


def config_files(root: Path, name: str) -> tuple[Path, Path]:
    d = runs_dir(root, 'measure')
    return d / f'{name}.jsonl.gz', d / f'{name}.json'


def config_result(cfg: dict, rows: list[dict], wall: float, expected: dict, raw_sha: str, ident: dict) -> dict:
    """One configuration's result, after every row is checked: its pass identity (experiment, pass, models, runtime,
    budget), its game and opening seeds (run seed 9211, games 0-39) and its worker identity."""
    import h7c_selfplay as sp
    from hybrid import bignet_b2_seeds as seeds

    bad = [r.get('game_index') for r in rows if any(r.get(k) != v for k, v in ident.items())]
    require(not bad, f"{cfg['name']}: games {bad[:5]} carry another pass identity")
    bad = [r['game_index'] for r in rows
           if r.get('game_seed') != sp.game_seed(seeds.MEASURE_RUN_SEED, 1, r['game_index'])
           or r.get('opening_seed') != sp.opening_seed(seeds.MEASURE_RUN_SEED, 1, r['game_index'])]
    require(not bad, f"{cfg['name']}: games {bad[:5]} have other seeds")
    bad = [r['game_index'] for r in rows if r.get('worker_identity') != expected]
    require(not bad, f"{cfg['name']}: games {bad[:5]} ended in a worker not on the expected runtime / budget / models")
    require(finite(wall) and wall > 0, f"{cfg['name']}: measured wall time {wall!r}")
    per_game = per_game_of(rows)
    return {'config': cfg, 'per_game': per_game, 'summary': summary_of(per_game),
            'descriptive': descriptive_of(rows, wall), 'expected_worker': expected, 'identity': ident,
            'raw_sha256': raw_sha}


def measure_side(root: Path, c: dict, eid: str, cfg: dict, certified: set, device: str) -> tuple[dict, dict, dict]:
    """A configuration's side, pass identity and expected worker identity, from the contract."""
    from hybrid import bignet_b2_seeds as seeds

    side = gate_side(c, 'measure', cfg['pair'], cfg['runtime'], cfg['factor'], root, certified)
    ident = pass_identity(eid, cfg['name'], cfg['runtime'], cfg['factor'], side['expected'], device,
                          seeds.MEASURE_RUN_SEED)
    return side, ident, expected_worker(side, device)


def kept_result(cfg: dict, raw: Path, summ: Path, eid: str, device: str, expected: dict, ident: dict):
    """A finished configuration from an earlier run, or None (missing, unreadable or not this experiment, device,
    configuration and identity: it is measured again; draft 3.3)."""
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


def measure_stage(args, root=ROOT, log=print) -> dict:
    import learn_scale as ls

    root = Path(root)
    c, sha, eid = begin(args, root, 'measure')
    device = check_device(args)
    g = guard(root, args, c)
    r1 = committed_record(root, 'r1', eid)
    rec = {'format': record_format('measure'), **log_field(args, 'measure'), 'device': device,
           'r1_verdict': r1['verdict']}
    try:
        plan = measure_plan(r1['verdict'])
        certified = certified_keys(c, r1)
        results = {}
        for cfg in plan:
            side, ident, expected = measure_side(root, c, eid, cfg, certified, device)
            raw, summ = config_files(root, cfg['name'])
            kept = kept_result(cfg, raw, summ, eid, device, expected, ident)
            if kept is not None:
                results[cfg['name']] = kept
                log(f"[bignet-b2] {cfg['name']}: kept from an earlier run", flush=True)
                continue
            for p in (raw, summ):
                p.unlink(missing_ok=True)
            rows, wall = run_measure_config(cfg, side, ident, device, WORKERS, log)
            raw_sha = ls.jsonl_gz_write(raw, sorted(rows, key=lambda r: r['game_index']))
            results[cfg['name']] = config_result(cfg, rows, wall, expected, raw_sha, ident)
            p1.publish(summ, {'experiment_sha256': eid, 'config': cfg, 'device': device, 'raw_sha256': raw_sha,
                              'wall': wall})
            s = results[cfg['name']]['summary']
            log(f"[bignet-b2] {cfg['name']}: T {s['T']:.4f} s / move [{s['bootstrap']['lower']:.4f}, "
                f"{s['bootstrap']['upper']:.4f}], G {s['G']:.1f} s", flush=True)
        rec.update(verdict='MEASURED', runtime=measure_runtime(r1['verdict']), plan=plan, configs=results)
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=stop_kind(exc), reason=f'{type(exc).__name__}: {exc}')
    rec = {**rec, **stamp(sha, eid, g.check())}
    p1.publish(root / record_path('measure'), rec)
    log(f"[bignet-b2] measure {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''),
        flush=True)
    return rec


# --- judge -----------------------------------------------------------------------------------------------------------
def equal_time(T_B, T_H: dict) -> dict:
    """Draft 4.1, in order; the exact fractions of the recorded floats."""
    values = [T_B, *[T_H.get(k) for k in H_FACTORS]]
    if not all(finite(v) and v > 0 for v in values):
        return {'verdict': 'STOP_RUNTIME', 'reason': 'a non-finite or non-positive T'}
    b = Fraction(T_B)
    d = {k: abs(Fraction(T_H[k]) / b - 1) for k in H_FACTORS}
    monotonic = all(T_H[x] < T_H[y] for x, y in zip(H_FACTORS, H_FACTORS[1:]))
    out = {'d': {str(k): float(d[k]) for k in H_FACTORS}, 'monotonic': monotonic, 'k': None, 'between': None,
           'warnings': []}
    matched = sorted((d[k], k) for k in H_FACTORS if d[k] <= TOLERANCE)
    if matched:
        out.update(verdict='MATCHED', k=matched[0][1])
        if not monotonic:
            out['warnings'].append('NON_MONOTONIC')
    elif not monotonic:
        out['verdict'] = 'NON_MONOTONIC_REVIEW'
    elif T_B < T_H[H_FACTORS[0]]:
        out['verdict'] = 'FASTER'
    elif T_B > T_H[H_FACTORS[-1]]:
        out['verdict'] = 'OUT_OF_GRID_HIGH'
    else:
        k1 = max(k for k in H_FACTORS if T_H[k] < T_B)
        k2 = min(k for k in H_FACTORS if T_H[k] > T_B)
        out.update(verdict='BETWEEN', between=[k1, k2])
    return out


def b3_estimate(G_B: float, G_H: dict, et: dict) -> dict:
    """Draft 4.2: arena game = (G_B + G_H) / 2; 2 x 1,200 pairs = 2 x 2,400 games over 8 workers."""
    v = et['verdict']
    g_eq = G_H[et['k']] if v == 'MATCHED' else G_H[H_FACTORS[0]] if v == 'FASTER' else G_B
    games = 2 * B3_PAIRS
    hours = (games * (G_B + G_H[H_FACTORS[0]]) / 2 + games * (G_B + g_eq) / 2) / (WORKERS * 3600)
    return {'G_eq': g_eq, 'hours': hours,
            'verdict': 'CPU_POLICY_OK' if Fraction(hours) <= B3_LIMIT_HOURS else 'GPU_POLICY_FIRST'}


def json_number(v):
    """A number for a record (``allow_nan=False``): a finite float as it is, anything else as its repr."""
    return v if finite(v) else repr(v)


def judge_body(g0: dict, r1: dict, measure: dict) -> dict:
    r = measure['runtime']
    cfgs = measure['configs']
    big = cfgs['big-fast6' if r == 'fast6' else 'big-fast5']['summary']
    T_H = {k: cfgs[f'h3c5-s{50 * k}']['summary']['T'] for k in H_FACTORS}
    G_H = {k: cfgs[f'h3c5-s{50 * k}']['summary']['G'] for k in H_FACTORS}
    et = equal_time(big['T'], T_H)
    body = {'runtime': r, 'T_B': json_number(big['T']), 'G_B': json_number(big['G']),
            'T_H': {str(k): json_number(v) for k, v in T_H.items()},
            'G_H': {str(k): json_number(v) for k, v in G_H.items()}, 'equal_time': et, 'g0': g0['verdict'],
            'r1': r1['verdict'], 'certified_keys': r1.get('certified_keys') or []}
    if et['verdict'] == 'STOP_RUNTIME':
        return {**body, 'verdict': 'STOP_RUNTIME', 'b3': None, 'reason': f"equal time: {et['reason']}"}
    if not all(finite(v) and v > 0 for v in [big['G'], *G_H.values()]):
        return {**body, 'verdict': 'STOP_RUNTIME', 'b3': None, 'reason': 'a game time G is not finite and positive'}
    b3 = b3_estimate(big['G'], G_H, et)
    return {**body, 'verdict': b3['verdict'], 'b3': b3}


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'judge')
    g = guard(root, args, c)
    body = judge_body(*(committed_record(root, s, eid) for s in ('g0', 'r1', 'measure')))
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, g.check()), **body}
    p1.publish(root / record_path('judge'), rec)
    et = rec['equal_time']
    log(f"[bignet-b2] judge: {rec['verdict']}; equal time {et['verdict']} {et.get('k') or et.get('between') or ''}; "
        f"B3 {(rec.get('b3') or {}).get('hours')} h; runtime {rec['runtime']}", flush=True)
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
    """True for a stop record (verdict and reason checked); False for a result record."""
    require(rec.get('verdict') in VERDICTS[stage], f'{stage}: verdict {rec.get("verdict")!r}')
    if rec['verdict'].startswith('STOP'):
        require(isinstance(rec.get('reason'), str) and rec['reason'], f'{stage}: a stop without a reason')
        return True
    return False


def verify_prepare(c: dict, rec: dict) -> None:
    require(rec.get('device') in DEVICES, 'prepare: device')
    if check_stop(rec, 'prepare'):
        return
    x = rec['checked']
    require(set(x['models']) == set(c['models']['pairs']), 'prepare: model pairs')
    for name, m in x['models'].items():
        from analysis import tb_v3_bignet as bn
        require(m['model_hash'] == bn.model_hash(c['models']['pairs'][name]['identity']), f'prepare: pair {name}')
    require(x['ls_r1_raw_sha256'] == c['models']['ls_r1']['raw_sha256'] and x['fast6_evidence'] == 'PASS',
            'prepare: LEARN-SCALE-1 raw / fast6 evidence')
    require(set(x['smoke']) == {'fast5', 'fast6'}, 'prepare: smoke runtimes')


def raw_passes(root: Path, raw: dict) -> dict:
    path = Path(root) / raw['path']
    require(path.is_file() and file_sha256(path) == raw['sha256'], f"{raw['path']}: missing or not the recorded file")
    out: dict = {}
    for r in read_jsonl_gz(path):
        out.setdefault(r['bignet_pass'], []).append(r)
    return out


def verify_g0(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('device') in DEVICES, 'g0: device')
    if check_stop(rec, 'g0') and 'identities' not in rec:
        return
    v = comparison_verdict([rec['g0a'], rec['g0b']['fast5'], rec['g0b']['fast6']])
    require(rec['verdict'] == {'PASS': 'G0_PASS', 'FAIL': 'G0_FAIL'}.get(v, v), 'g0: verdict does not recompute')
    _, idents, workers = g0_plan(root, c, eid, rec['device'])
    require(as_json(rec['identities']) == as_json(idents) and as_json(rec['workers']) == as_json(workers),
            'g0: the pass and worker identities are not the contract\'s')
    if files:
        passes = raw_passes(root, rec['raw'])
        got = g0_results(root, c, passes, idents, workers, rec['device'])
        require(as_json(got) == as_json({k: rec.get(k) for k in got}), 'g0: does not recompute from its raw file')


def verify_r1(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    require(rec.get('device') in DEVICES, 'r1: device')
    if check_stop(rec, 'r1') and 'identities' not in rec:
        return
    v = comparison_verdict([rec['comparison']])
    require(rec['verdict'] == {'PASS': 'R1_PASS', 'FAIL': 'R1_FAIL'}.get(v, v), 'r1: verdict does not recompute')
    _, idents, workers = r1_plan(root, c, eid, rec['device'])
    require(as_json(rec['identities']) == as_json(idents) and as_json(rec['workers']) == as_json(workers),
            'r1: the pass and worker identities are not the contract\'s')
    keys = rec.get('certified_keys')
    require(keys == ([workers['r1-fast6']['cert_key']] if rec['verdict'] == 'R1_PASS' else []),
            'r1: certification keys')
    if files:
        passes = raw_passes(root, rec['raw'])
        got = r1_results(passes, idents, workers)
        require(as_json(got) == as_json({k: rec.get(k) for k in got}), 'r1: does not recompute from its raw file')


def verify_measure(root: Path, c: dict, eid: str, rec: dict, r1: dict, files: bool) -> None:
    from hybrid import bignet_b2_seeds as seeds

    require(rec.get('device') in DEVICES and rec.get('r1_verdict') == r1['verdict'], 'measure: device / R1')
    if check_stop(rec, 'measure'):
        return
    plan = measure_plan(r1['verdict'])
    require(as_json(rec['plan']) == as_json(plan) and rec['runtime'] == measure_runtime(r1['verdict']),
            'measure: the configurations are not the plan for this R1 verdict')
    require(list(rec['configs']) == [p['name'] for p in plan], 'measure: configuration set')
    certified = certified_keys(c, r1)
    for cfg in plan:
        res = rec['configs'][cfg['name']]
        _, ident, expected = measure_side(root, c, eid, cfg, certified, rec['device'])
        require(as_json(res['config']) == as_json(cfg), f"measure {cfg['name']}: config")
        require(as_json(res['expected_worker']) == as_json(expected) and as_json(res['identity']) == as_json(ident),
                f"measure {cfg['name']}: expected worker or pass identity is not the contract's")
        require([g['game_index'] for g in res['per_game']] == list(seeds.MEASURED), f"measure {cfg['name']}: games")
        require(as_json(summary_of(res['per_game'])) == as_json(res['summary']),
                f"measure {cfg['name']}: the summary does not recompute from the per-game sums")
        if files:
            raw, _ = config_files(root, cfg['name'])
            require(raw.is_file() and file_sha256(raw) == res['raw_sha256'], f"measure {cfg['name']}: raw file")
            got = config_result(cfg, read_jsonl_gz(raw), res['descriptive']['measured_wall_seconds'],
                                expected, res['raw_sha256'], ident)
            require(as_json(got) == as_json(res), f"measure {cfg['name']}: does not recompute from its raw file")


def applicable(stage: str) -> list[str]:
    return list(STAGES[:STAGES.index(stage)])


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
    elif stage == 'r1':
        verify_r1(root, c, eid, rec, files)
    elif stage == 'measure':
        verify_measure(root, c, eid, rec, committed_record(root, 'r1', eid), files)
    elif stage == 'judge':
        want = judge_body(*(committed_record(root, s, eid) for s in ('g0', 'r1', 'measure')))
        require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'judge: does not recompute')
    return rec


def verify_prior(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, files: bool = True) -> None:
    """Every earlier stage's record verifies and recorded a verdict that lets the next stage run."""
    for s in applicable(stage):
        rec = verify_stage(root, c, eid, s, crel, files=files)
        require(rec.get('verdict') in PASSED[s], f'{s} recorded {rec.get("verdict")}: no later stage is valid')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(getattr(args, 'contract', None), root)
    crel = contract_rel(args, root)
    files = not getattr(args, 'records_only', False)
    verify_prior(root, c, eid, args.stage, crel, files)
    rec = verify_stage(root, c, eid, args.stage, crel, committed_only=False, files=files)
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare, 'g0': g0_stage, 'r1': r1_stage, 'measure': measure_stage, 'judge': judge_stage}


def main(argv=None) -> None:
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
        return
    import torch
    torch.set_num_threads(THREADS)
    out = verify(args) if args.cmd == 'verify' else STAGE_FUNCS[args.cmd](args, ROOT)
    print(json.dumps({k: out.get(k) for k in ('verdict', 'exit_code', 'log_name') if k in out} or
                     {'stage': args.cmd, 'published': record_path(args.cmd)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
