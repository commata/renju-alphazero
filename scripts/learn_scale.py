"""LEARN-SCALE-1: the per-generation S400 self-play game-count curve (value training), TB-V3 + fast6, from H3 + C5.

Contract draft: ``docs/h7r/v9/LEARN-SCALE-1-draft.md`` (v3; every section 9 decision approved 2026-12-13, option A:
H3 + C5 with in-contract fast6 re-certification). The h7c tools pinned by finished contracts are imported, never
edited; ``h7c_train_value.run`` is not called (it cannot take the common replay val), its checks are repeated here.

Stages (each requires the previous stage's committed record; approvals: prepare, suites, selfplay, train for
labels / split / cache / train, eval, arena for arena-main / arena-aux / judge):
    prepare     models, config, replay anchor, seeds (registry and committed JSON), probe files, empty runs folder,
                the fast6 certification records, then R1: H3 + C5 on the G2 game set (seed 8800, cycle 1, games
                10-69) on fast5 and on fast6 (``make_recert_agent('r1')``), 6 workers; every game equal or
                STOP_RUNTIME. Then the worker check: the fast6 pass again with 8 workers; 8 is used only if every game
                equals the 6-worker pass and the 8-worker pass was faster, else 6
    suites      O1-ls-a then O1-ls-b (600 openings each), excluding every pinned earlier suite and contract sample
    selfplay    the validation run (8822, games 0-499) then the training run (8821, games 0-9,999), ONE stage from
                ONE clean generator commit (``h7c_train.rows_source`` needs one): the commit is written to a resume
                file first and a resume from another HEAD or a dirty tree is refused (STOP_SOURCE); nothing is
                committed until both runs are complete
    labels      one ``h7c_labels.build`` call over both runs (the ACTOR-1 settings)
    split       run split (8821 train, 8822 val), the salt split's cross_split_duplicate masks lifted (value_mask and
                weight together), the common cycle val and replay val masks built once against the full 10,000-game
                train run and the replay train, one label file per condition (its prefix + the same val rows)
    cache       one value cache per condition (``h6_value_cache.build_value_cache``)
    train       the four conditions with ``h7c_train.train_value``: the replay cache SHA checked, the common replay val
                applied; the trainer must drop 0 val rows and the val tensors must be equal across conditions, else
                STOP_SPLIT
    eval        offline metrics (descriptive), then R2 for every arena candidate (10,000; 1,000) on the G2 game set
    arena-main  10,000 vs champion (H3 + C5), 600 pairs per suite, fast6 on both sides, then R3 (first 10 pairs per
                suite replayed on fast5, every game equal)
    arena-aux   10,000 vs 1,000, same; AUX_NO_CANDIDATE without a 1,000 candidate
    judge       verdicts by the contract's table
    verify      re-check a published record (clean commit, approval, contract SHA); R1 / R2 / R3 recomputed from
                their raw files, the arena blocks and the judge recomputed
A stage refuses to start while an earlier record carries a STOP_* verdict.

    python scripts/learn_scale.py write-contract       # after the Codex code review; approvals all false
    bash scripts/learn_scale_run.sh                    # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, digest, file_sha256, require  # noqa: E402
import h7r_s400_actor as actor  # noqa: E402
from hybrid import learn_scale_seeds as seeds  # noqa: E402

FORMAT = 'v9-learn-scale-contract-v1'
CONTRACT_ID = 'LEARN-SCALE-1'
D = 'docs/h7r/v9/LEARN-SCALE-1'
CONTRACT = f'{D}/learn-scale-contract.json'
DRAFT = 'docs/h7r/v9/LEARN-SCALE-1-draft.md'
DRAFT_JSON = f'{D}/learn-scale-contract.draft.json'
RUNS = 'runs/h7r/LEARN-SCALE-1'
STAGES = ('prepare', 'suites', 'selfplay', 'labels', 'split', 'cache', 'train', 'eval', 'arena-main', 'arena-aux',
          'judge')
APPROVALS = ('prepare', 'suites', 'selfplay', 'train', 'eval', 'arena')
APPROVAL = {'prepare': 'prepare', 'suites': 'suites', 'selfplay': 'selfplay', 'labels': 'train', 'split': 'train',
            'cache': 'train', 'train': 'train', 'eval': 'eval', 'arena-main': 'arena', 'arena-aux': 'arena',
            'judge': 'arena'}
PREVIOUS = {s: STAGES[i - 1] for i, s in enumerate(STAGES) if i}
CYCLE = 1
FACTOR = 8
CONDITIONS = (1000, 3000, 5000, 10000)
TRAIN_GAMES = 10_000
VAL_GAMES = 500
ARENA_CONDITIONS = (10000, 1000)            # R2 candidates: the ones that play an arena
WORKER_CHOICES = (6, 8)
DEFAULT_WORKERS = 6
LABELS_WORKERS = 12
PAIRS = 600
R3_PAIRS = 10                               # per suite: 20 pairs, 40 games
DELTA = 0.02
DEVICE = 'cuda'
STATS = {'alpha_one_sided': 0.025,
         'bootstrap': {'samples': 20_000, 'seed': seeds.BOOTSTRAP_SEED, 'method': 'percentile', 'unit': 'opening pair'}}
H3_PATH = actor.H3_PATH
C5_VALUE_PATH = actor.C5_VALUE_PATH
VALUE_CONFIG_PATH = actor.VALUE_CONFIG_PATH
VALUE_CONFIG_SHA = actor.VALUE_CONFIG_SHA
REPLAY_CACHE_DIR = actor.REPLAY_CACHE_DIR
REPLAY_ANCHOR_SHA = actor.REPLAY_ANCHOR_SHA
TRAINING_SEED = actor.TRAINING_SEED
LABELS_SETTINGS = {**actor.LABELS_SETTINGS, 'workers': LABELS_WORKERS}
RESTORED_WEIGHT = {'outcome': LABELS_SETTINGS['outcome_weight']}   # proof_*: proof_weight (below)
COMMON_VAL_FLAG = 'learn_scale_common_val'
SUITE_DIR = 'docs/h7r/suites'
SUITE_COUNT = 600
SUITE_RULE = 'O1'
SOURCE_SUITES = ('O0', 'O1', 'O2', 'O1-confirm-main', 'O1-confirm-anchor', 'O1-dev-a', 'O1-dev-b', 'O1-dev-c',
                 'O1-dev-d', 'O1-confirm-b2', 'O1-dev-e', 'O1-dev-f', 'O1-v9-a', 'O1-v9-b', 'O1-v9c-a', 'O1-v9c-b')
CONTRACT_DIRS = ('docs/h7r/contracts', 'docs/h7r/contracts-v2')
TIME_FIELDS = {'seconds', 'game_seconds'}
SOURCES = (
    'scripts/learn_scale.py',
    'src/hybrid/learn_scale_seeds.py',
    'src/analysis/tb_v3_fast6_net.py',
    'src/analysis/tb_v3_fast6_evidence.py',
    'scripts/h7c_selfplay.py',
    'scripts/h7c_labels.py',
    'scripts/build_h6_value_cache.py',
    'src/hybrid/h6_value_cache.py',
    'src/hybrid/h6_labels.py',
    'scripts/h7c_train_value.py',
    'src/hybrid/h7c_train.py',
    'src/hybrid/h6_value_train.py',
    'scripts/h7c_budget.py',
    'scripts/h7c_arena.py',
    'scripts/h7r_eval.py',
    'scripts/h7r_p1.py',
    'scripts/h7r_budget.py',
    'scripts/h7r_s400_actor.py',
    'scripts/h7r_s400_arena.py',
    'scripts/h7r_dev_suites.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_openings.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'single_variable_change',
        'engine', 'runtime', 'start', 'recertification', 'selfplay', 'labels', 'split', 'conditions', 'training',
        'offline_eval', 'suites', 'arena', 'rules', 'seeds', 'workers', 'stages', 'output', 'sources', 'scope'}
VERDICTS = ('STRONGER', 'WEAKER', 'NOT_ESTABLISHED', 'STOP_ILLEGAL', 'STOP_RUNTIME', 'END_NO_CANDIDATE',
            'AUX_NO_CANDIDATE')


# --- paths and records ----------------------------------------------------------------------------------------------

def contract_path(path=None, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def record_path(stage: str) -> str:
    return f'{D}/{stage}.json'


def record_format(stage: str) -> str:
    return f'v9-learn-scale-{stage}-v1'


def cond_dir(n: int) -> str:
    return f'{RUNS}/cond_{n}'


def suite_path(label: str) -> str:
    return f'{SUITE_DIR}/O1-{label}.json'


def experiment_sha256(c: dict) -> str:
    return p1.experiment_sha256(c)


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def log_field(args, stage: str) -> dict:
    name = getattr(args, 'log_name', None)
    if name is None:
        return {}
    require(re.fullmatch(rf'{re.escape(stage)}-[A-Za-z0-9]+\.log', name) is not None, f'--log-name {name!r}')
    return {'log_name': name}


def committed_record(root: Path, stage: str, eid: str) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: the {stage} record is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {stage} record is of another experiment')
    return rec


def jsonl_gz_write(path: Path, rows) -> str:
    """Rows as gzip JSONL (mtime 0: the same rows, the same bytes), atomically; the file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as handle:
        for row in rows:
            handle.write((json.dumps(row, separators=(',', ':')) + '\n').encode('utf-8'))
    os.replace(tmp, path)
    return file_sha256(path)


def terminate_last_line(path: Path) -> None:
    """Before an append: a file whose last (complete, already loaded) row lacks its newline gets one, so the next
    row never lands on the same line. The frozen loaders cut an unreadable last line before this is called."""
    if path.is_file() and path.stat().st_size > 0:
        with path.open('rb+') as handle:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b'\n':
                handle.write(b'\n')
                handle.flush()
                os.fsync(handle.fileno())


def jsonl_gz_read(path: Path) -> list[dict]:
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


MODEL_KEYS = ('policy_checkpoint_sha256', 'policy_metadata_sha256', 'value_checkpoint_sha256',
              'value_metadata_sha256')


def model_identity(c: dict, value: dict) -> dict:
    return {'policy_checkpoint_sha256': c['start']['policy']['policy_checkpoint_sha256'],
            'policy_metadata_sha256': c['start']['policy']['policy_metadata_sha256'],
            'value_checkpoint_sha256': value['value_checkpoint_sha256'],
            'value_metadata_sha256': value['value_metadata_sha256']}


def champion(c: dict) -> dict:
    return {'name': 'champion', 'policy': H3_PATH, 'value': C5_VALUE_PATH,
            'identity': model_identity(c, c['start']['value'])}


# --- the contract ---------------------------------------------------------------------------------------------------

def suite_source_rels(root: Path) -> list[str]:
    """The exclusion files at contract-writing time (named suites, committed contract JSON); the contract pins them."""
    rels = [f'{SUITE_DIR}/{name}.json' for name in SOURCE_SUITES]
    for folder in CONTRACT_DIRS:
        require((root / folder).is_dir(), f'{folder}: an exclusion folder is missing')
        rels += [p.relative_to(root).as_posix() for p in sorted((root / folder).glob('*.json')) if committed(p, root)]
    for rel in rels:
        require(committed(root / rel, root), f'{rel}: an exclusion file is not committed')
    return rels


def contract_body(root=ROOT, sources=SOURCES) -> dict:
    root = Path(root)
    actor.verified_probe_files(root)
    ac = json.loads((root / actor.CONTRACT).read_text(encoding='utf-8'))
    g2 = json.loads((root / 'docs/h7r/v9/V9-FAST6-1/g2.json').read_text(encoding='utf-8'))
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'R3 development experiment: from H3 + C5, one TB-V3 + fast6 S400 self-play run of 10,000 games '
                   '(plus a common 500-game validation run); value-only training on the 1,000 / 3,000 / 5,000 / '
                   '10,000-game prefixes with the unchanged ACTOR-1 recipe; offline curves; S400 arenas 10,000 vs '
                   'champion (primary) and 10,000 vs 1,000 (secondary). Never a promotion',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'draft_json': DRAFT_JSON,
                  'task': 'docs/agents/tasks/T-011-learn-scale.md',
                  'approval': 'user 2026-12-13: all ten section 9 decisions, decision 1 option A (draft section 9.1)'},
        'basis': {'actor_contract': {'path': actor.CONTRACT, 'sha256': file_sha256(root / actor.CONTRACT)},
                  'fast6_g2': {'path': 'docs/h7r/v9/V9-FAST6-1/g2.json',
                               'sha256': file_sha256(root / 'docs/h7r/v9/V9-FAST6-1/g2.json')}},
        'single_variable_change': {
            'changed': 'number of S400 self-play games one value generation trains on: 1,000 / 3,000 / 5,000 / 10,000 '
                       '(prefixes of one run)',
            'unchanged': 'engine, actor budget, start models, self-play rules, labels, cache, ACTOR-1 value recipe '
                         'and selection rule',
            'note': 'epochs fixed: training steps and replay rows seen grow with the games (data and volume together)'},
        'engine': {'id': 'TB-V3', 'engine_hash': g2['engine_hash']},
        'runtime': {'name': 'fast6', 'runtime_hash': g2['runtime_hash'], 'fast5_runtime_hash': g2['fast5_runtime_hash'],
                    'certified_models': g2['models'],
                    'note': 'fast6 is certified with the canonical models only; C5 and the arena candidates are '
                            're-certified in this contract (recertification)'},
        'start': {'policy': ac['start']['policy'], 'value': ac['start']['value'],
                  'champion': 'H3 + C5: self-play actor, parent value of every condition, primary arena opponent'},
        'recertification': {
            'games': {'seed': seeds.RECERT_SEED, 'cycle': CYCLE, 'indices': [seeds.RECERT_INDICES.start,
                                                                            seeds.RECERT_INDICES.stop - 1]},
            'compare': 'identity first (engine, runtime and hash, four model SHA-256 and model hash, budget 400 / 800, '
                       'derived seeds, worker bindings), then every game equal to fast5 without time and identity '
                       'fields; fast5 only in processes without a fast6 binding',
            'R1': 'prepare: H3 + C5 (make_recert_agent r1: the contract C5 only)',
            'R2': 'eval: each arena candidate (10000; 1000) (make_recert_agent r2: the train record candidate only)',
            'R3': f'after each arena: the first {R3_PAIRS} pairs per suite replayed on fast5, every game equal',
            'agent': 'make_agent: self-play R1-passed (C5); arenas and R3 R1- or R2-passed models only',
            'failure': 'STOP_RUNTIME; no automatic fall-back to fast5'},
        'selfplay': {'rules': 'h7c_selfplay.play_game unchanged', 'opening_rule': {'random_plies': 2, 'radius': 2},
                     'sampling': {'format': 'h7c-sampling-v1', 'plies': 4, 'temperature': 1.0},
                     'target_format': 'h7c-target-v1', 'actor_budget_factor': FACTOR, 'device': DEVICE,
                     'train_run': {'run_seed': seeds.TRAIN_RUN_SEED, 'cycle': CYCLE, 'games': TRAIN_GAMES},
                     'validation_run': {'run_seed': seeds.VAL_RUN_SEED, 'cycle': CYCLE, 'games': VAL_GAMES},
                     'generator': 'one stage, one clean commit, nothing committed until both runs finish; resume '
                                  'from another HEAD or a dirty tree: STOP_SOURCE', 'early_stop': None},
        'labels': LABELS_SETTINGS,
        'split': {'train': seeds.TRAIN_RUN_SEED, 'val': seeds.VAL_RUN_SEED,
                  'unmask': 'rows flagged exactly cross_split_duplicate: value_mask False, flag removed, weight '
                            f"restored (proof_* {LABELS_SETTINGS['proof_weight']}, outcome "
                            f"{LABELS_SETTINGS['outcome_weight']}, other kinds STOP_SPLIT); other masks kept",
                  'common_val': 'val rows and replay val rows whose position is in the full 10,000-game train run or '
                                'replay train, masked once',
                  'checks': 'trainer union_masks drops 0; val tensors equal across conditions; else STOP_SPLIT'},
        'conditions': {'games': list(CONDITIONS), 'prefix': 'train run games 0..N-1'},
        'training': {'mode': 'VALUE_ONLY', 'trainer': 'src/hybrid/h7c_train.py train_value (h7c_train_value.run '
                                                       'checks repeated)',
                     'config_path': VALUE_CONFIG_PATH, 'config_sha256': file_sha256(root / VALUE_CONFIG_PATH),
                     'seed': TRAINING_SEED, 'parent_value': 'C5', 'mix': 'cycle:replay = 50:50 per epoch',
                     'replay_cache': REPLAY_CACHE_DIR, 'replay_anchor_labels_sha256': REPLAY_ANCHOR_SHA,
                     'selection': ac['training']['selection']},
        'offline_eval': {'metrics': ['common val weighted MSE and sign accuracy', 'replay val weighted MSE',
                                     'train weighted MSE (no augmentation) and val - train gap'],
                         'use': 'descriptive only'},
        'suites': {'order': [list(x) for x in seeds.SUITE_ORDER], 'count': SUITE_COUNT, 'rule': SUITE_RULE,
                   'seed_policy': seeds.POLICY,
                   'exclude': {'sources': [{'path': rel, 'sha256': file_sha256(root / rel)}
                                           for rel in suite_source_rels(root)]}},
        'arena': {'budget': 'S400 vs S400', 'pairs_per_suite': PAIRS, 'device': DEVICE, 'runtime': 'fast6 both sides',
                  'main': {'tested': 10000, 'opponent': 'champion', 'seeds': seeds.ARENA_GAME_SEEDS['main']},
                  'aux': {'tested': 10000, 'opponent': 1000, 'seeds': seeds.ARENA_GAME_SEEDS['aux']},
                  'stats': {'suite_weights': '50:50', **STATS},
                  'optional': '3000 / 5000 vs champion only by a later recorded decision (not in these tools)'},
        'rules': {'delta': DELTA, 'table': [
            '10000 NO_CANDIDATE: END_NO_CANDIDATE (aux skipped)', '1000 NO_CANDIDATE: aux AUX_NO_CANDIDATE',
            'generator commit changed or dirty during selfplay: STOP_SOURCE',
            'trainer drops a val row or the val tensors differ across conditions: STOP_SPLIT',
            'R1 / R2 / R3 mismatch: STOP_RUNTIME',
            'illegal (tested > 0 or opponent illegal pairs): STOP_ILLEGAL',
            'lower > 0: STRONGER (independent confirmation required)', f'upper < -{DELTA}: WEAKER',
            'otherwise: NOT_ESTABLISHED'],
            'multiplicity': 'main and aux reported separately, no correction'},
        'seeds': {'selfplay_run': {'train': seeds.TRAIN_RUN_SEED, 'validation': seeds.VAL_RUN_SEED},
                  'recert': seeds.RECERT_SEED, 'training': TRAINING_SEED,
                  'suite': {label: s for label, s in seeds.SUITE_ORDER},
                  'arena': seeds.ARENA_GAME_SEEDS, 'bootstrap': seeds.BOOTSTRAP_SEED, 'policy': seeds.POLICY},
        'workers': {'choices': list(WORKER_CHOICES), 'default': DEFAULT_WORKERS, 'labels': LABELS_WORKERS,
                    'rule': 'prepare runs R1 with 6 workers, then the R1 fast6 pass with 8 workers: 8 only if '
                            'every game equals the 6-worker pass and it was faster; fixed at prepare for every '
                            'later pool stage'},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS, 'suites': [suite_path(lb) for lb, _ in
                                                                            seeds.SUITE_ORDER]},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in sources],
        'scope': 'development only: no champion change, canonical change, confirmation or promotion',
    }


def load_contract(path=None, root=ROOT, stage=None, *, check_sources: bool = True) -> tuple[dict, str, str]:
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
    require(c['conditions']['games'] == list(CONDITIONS) and c['labels'] == LABELS_SETTINGS
            and c['training']['config_sha256'] == VALUE_CONFIG_SHA and c['training']['seed'] == TRAINING_SEED
            and c['selfplay']['train_run'] == {'run_seed': seeds.TRAIN_RUN_SEED, 'cycle': CYCLE, 'games': TRAIN_GAMES}
            and c['selfplay']['validation_run'] == {'run_seed': seeds.VAL_RUN_SEED, 'cycle': CYCLE,
                                                    'games': VAL_GAMES}
            and c['arena']['pairs_per_suite'] == PAIRS and c['rules']['delta'] == DELTA
            and c['seeds']['bootstrap'] == seeds.BOOTSTRAP_SEED and c['stages'] == {s: APPROVAL[s] for s in STAGES},
            f'{path}: core contract parameters differ')
    if check_sources:
        changed = [r['path'] for r in c['sources'] if file_sha256(root / r['path']) != r['sha256']]
        require(not changed, f'checkout differs from pinned sources: {changed}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[APPROVAL[stage]] is True, f'{path}: {APPROVAL[stage]} (stage {stage}) is not approved')
    return c, file_sha256(path), experiment_sha256(c)


def check_not_stopped(root: Path, stage: str) -> None:
    """No stage after a record whose verdict is a STOP_* (R1 / R2 / R3, split, source, illegal moves)."""
    for s in STAGES[:STAGES.index(stage)]:
        path = Path(root) / record_path(s)
        if path.is_file():
            verdict = str(json.loads(path.read_text(encoding='utf-8')).get('verdict') or '')
            require(not verdict.startswith('STOP_'), f'{s} recorded {verdict}: the experiment stopped there')


def _begin(args, root: Path, stage: str) -> tuple[dict, str, str, dict | None]:
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    out = root / record_path(stage)
    require(not out.exists(), f'{out} exists: never overwritten')
    check_not_stopped(root, stage)
    prev = committed_record(root, PREVIOUS[stage], eid) if stage in PREVIOUS else None
    return c, sha, eid, prev


def _workers(args, root: Path, eid: str) -> int:
    prep = committed_record(root, 'prepare', eid)
    w = getattr(args, 'workers', None)
    require(w is None or w == prep['workers'], f'--workers {w}: prepare fixed {prep["workers"]} for every stage')
    return prep['workers']


def _check_device(args) -> str:
    import h7r_budget as b1

    device = getattr(args, 'device', DEVICE)
    require(device == DEVICE, f'{device}: every engine stage runs on {DEVICE}')
    b1.no_cublas()
    return device


# --- worker processes: fast5 and fast6 never share one --------------------------------------------------------------

_W: dict = {}


def _init_fast5() -> None:
    import h7c_arena as ar

    from rt30 import fast6

    ar.install_runtime()
    require(fast6.frozen_bindings() and not fast6.installed_parts(), 'a fast5 worker holds a fast6 binding')
    _W['runtime'] = 'fast5'


def _init_fast6() -> None:
    from analysis import tb_v2_runtime, tb_v3_fast6

    tb_v2_runtime.install()
    tb_v3_fast6.install(tb_v3_fast6.PARTS)
    _W['runtime'] = 'fast6'


def worker_identity(device: str, agent=None) -> dict:
    """What the worker process is on, read from its bindings (not from the task)."""
    from analysis import tb_v3_fast5, tb_v3_fast6
    from rt30 import fast5, fast6

    mode = _W.get('runtime')
    base = getattr(agent, 'base', agent)
    return {'runtime': mode, 'fast5_installed': fast5.installed(), 'fast6_parts': list(fast6.installed_parts()),
            'runtime_hash': tb_v3_fast5.runtime_hash(device) if mode == 'fast5' else tb_v3_fast6.runtime_hash(device),
            'budget': None if base is None else [getattr(base, 'simulations', None),
                                                 getattr(base, 'tactical_simulations', None)]}


def expected_worker(mode: str, device: str) -> dict:
    from analysis import tb_v3_fast5, tb_v3_fast6

    return {'runtime': mode, 'fast5_installed': True,
            'fast6_parts': [] if mode == 'fast5' else list(tb_v3_fast6.PARTS),
            'runtime_hash': tb_v3_fast5.runtime_hash(device) if mode == 'fast5' else tb_v3_fast6.runtime_hash(device),
            'budget': [400, 800]}


def loaded_models(side: dict) -> dict:
    """The four SHA-256 of the files a fast5 side loaded (``check_models`` in ``h7c_budget`` ties the loaded models
    to these paths), hashed once per worker process."""
    from analysis import tb_v3_net

    key = ('models', side['policy'], side['value'])
    if key not in _W:
        _W[key] = tb_v3_net.model_identity(side['policy'], side['value'])
    return _W[key]


def check_side_models(side: dict, actual: dict) -> None:
    """The models the agent was built with are exactly the side's expected identity (the contract's or the train
    record's four SHA-256), on fast5 and on fast6."""
    want = side.get('models')
    require(isinstance(want, dict) and set(want) == set(MODEL_KEYS), 'a side without its expected model identity')
    got = {k: (actual or {}).get(k) for k in MODEL_KEYS}
    bad = sorted(k for k in MODEL_KEYS if got[k] != want[k])
    require(not bad, f'the agent loaded other models than expected: {bad}')


def make_side(side: dict, seed: int, device: str):
    """One side's agent in a worker: fast5 (R3 / R1 / R2 reference), fast6 re-certification, or fast6 by the pass
    records. ``side``: {'policy', 'value', 'models' (four SHA-256), 'mode': fast5 | recert | agent, 'stage',
    'value_sha256', 'passed'}."""
    from analysis import tb_v3_fast6_net as net

    mode = side['mode']
    if mode == 'fast5':
        import h7c_budget as hb

        require(_W.get('runtime') == 'fast5', 'a fast5 agent outside a fast5 worker')
        agent = hb.make_budget_agent(FACTOR, side['policy'], side['value'], seed, device)
        net.check_budget(agent)
        check_side_models(side, loaded_models(side))
    elif mode == 'recert':
        require(_W.get('runtime') == 'fast6', 'a fast6 agent outside a fast6 worker')
        agent = net.make_recert_agent(side['stage'], side['policy'], side['value'], seed, device,
                                      value_sha256=side['value_sha256'])
    else:
        require(mode == 'agent' and _W.get('runtime') == 'fast6', f'side mode {mode!r} in a {_W.get("runtime")} worker')
        agent = net.make_agent(side['policy'], side['value'], seed, device, passed=frozenset(side['passed']))
    if mode != 'fast5':
        check_side_models(side, getattr(agent, 'learn_scale_models', None))
    _W['agent'] = agent
    return agent


def _selfplay_chunk(tasks: list[dict]) -> list[dict]:
    import h7c_selfplay as sp

    out = []
    for t in tasks:
        _W.pop('agent', None)
        row = sp.play_game(t, make_agent=lambda seed: make_side(t['side'], seed, t['device']),
                           max_plies=t.get('max_plies'))
        if t.get('with_worker'):
            row = {**row, 'worker_identity': worker_identity(t['device'], _W.get('agent'))}
        out.append(row)
    return out


def _arena_chunk(tasks: list[dict]) -> list[dict]:
    import h7c_arena as ar

    out = []
    for t in tasks:
        ctx = t['context']
        tested, opponent = ctx['sides']['tested'], ctx['sides']['opponent']
        _W.pop('agent', None)
        game = ar.play_game(t, make_tested=lambda _, seed: make_side(tested, seed, ctx['device']),
                            make_opponent=lambda seed: make_side(opponent, seed, ctx['device']),
                            max_plies=t.get('max_plies'))
        out.append({**game, 'arm': ctx['arm'], 'opening_id': t['opening_id'],
                    'worker_identity': worker_identity(ctx['device'], _W.get('agent'))})
    return out


def run_pool(mode: str, workers: int, chunk_fn, tasks: list[dict], label: str, on_result=None, *,
             threads_for_tests: bool = False, log=print) -> list[dict]:
    """``tasks`` in a fresh spawn pool whose workers are all on ``mode`` (fast5 or fast6)."""
    from hybrid.progress import Progress, run_chunks

    require(mode in ('fast5', 'fast6'), mode)
    init = _init_fast5 if mode == 'fast5' else _init_fast6
    rows = []

    def keep(_, part):
        rows.extend(part)
        if on_result is not None:
            on_result(part)
    if not tasks:
        return rows
    if threads_for_tests:
        pool = ThreadPoolExecutor(max_workers=1)
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'), initializer=init)
    with pool:
        run_chunks(pool, chunk_fn, [[t] for t in tasks], Progress(label, len(tasks), 'games', log=log), len,
                   unit_name='games', on_result=keep)
    return rows


# --- identities and the pair checks (R1 / R2 / R3) -----------------------------------------------------------------

def selfplay_identity(run_seed: int, models: dict, device: str, git: dict, runtime: str, purpose=None) -> dict:
    """``h7c_selfplay.run_identity`` with this run's runtime (fast6 or the fast5 reference) and generator commit."""
    import h7c_selfplay as sp

    from analysis import tb_v3_fast6

    ident = {**sp.run_identity(CYCLE, run_seed, models, device), 'generator_git': git,
             'actor_budget_factor': FACTOR, 'actor_budget_name': f'S{50 * FACTOR}'}
    if runtime == 'fast6':
        ident.update(runtime='fast6', runtime_hash=tb_v3_fast6.runtime_hash(device))
    else:
        require(runtime == 'fast5', runtime)
    if purpose is not None:
        ident['purpose'] = purpose
    return ident


def recert_tasks(identity: dict, side: dict, device: str) -> list[dict]:
    import h7c_selfplay as sp

    sp.check_seeds(seeds.RECERT_SEED, CYCLE, seeds.RECERT_INDICES, measurement=True)
    return [{'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(seeds.RECERT_SEED, CYCLE, i),
             'opening_seed': sp.opening_seed(seeds.RECERT_SEED, CYCLE, i), 'side': side, 'device': device,
             'with_worker': True} for i in seeds.RECERT_INDICES]


def untimed(value):
    if isinstance(value, dict):
        return {k: untimed(v) for k, v in value.items() if k not in TIME_FIELDS}
    if isinstance(value, list):
        return [untimed(v) for v in value]
    return value


def first_difference(a, b, path='') -> str | None:
    if type(a) is not type(b):
        return f'{path or "/"}: {type(a).__name__} != {type(b).__name__}'
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f'{path}/{k}: only on one side'
            d = first_difference(a[k], b[k], f'{path}/{k}')
            if d is not None:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f'{path}: length {len(a)} != {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f'{path}/{i}')
            if d is not None:
                return d
        return None
    return None if a == b else f'{path}: {a!r} != {b!r}'


def compare_passes(passes: dict, identities: dict, workers: dict, key: str, want: list) -> dict:
    """``passes``: name -> rows (first name the reference). Identity first: every row carries exactly its pass's
    identity, every row's worker identity is its pass's, the keys are ``want``, nothing truncated. Only then the
    content without identity, worker and time fields is compared with the reference. FAIL on the first part that
    fails (identity before equality)."""
    names = list(passes)
    ident_keys = set().union(*(set(i) for i in identities.values())) | {'worker_identity'}
    reasons, out = [], {'passes': {}}
    for name in names:
        rows = passes[name]
        keys = sorted(r.get(key) for r in rows)
        bad_identity = sorted(r.get(key) for r in rows if any(r.get(k) != v for k, v in identities[name].items()))
        bad_worker = sorted(r.get(key) for r in rows if r.get('worker_identity') != workers[name])
        incomplete = keys != sorted(want) or any(r.get('truncated') for r in rows)
        out['passes'][name] = {'games': len(rows), 'identity_mismatch': bad_identity[:20],
                               'worker_mismatch': bad_worker[:20], 'complete': not incomplete}
        if bad_identity:
            reasons.append(f'{name}: {len(bad_identity)} games carry another identity')
        if bad_worker:
            reasons.append(f'{name}: {len(bad_worker)} games ended in a worker not on its runtime / budget')
        if incomplete:
            reasons.append(f'{name}: the games are not the wanted set, complete and untruncated')
    if reasons:
        return {**out, 'verdict': 'FAIL', 'failure': 'identity', 'reasons': reasons}
    ref = {r[key]: untimed({k: v for k, v in r.items() if k not in ident_keys}) for r in passes[names[0]]}
    for name in names[1:]:
        diffs = {}
        for r in sorted(passes[name], key=lambda r: r[key]):  # key order: live and raw-file rows compare alike
            d = first_difference(ref[r[key]], untimed({k: v for k, v in r.items() if k not in ident_keys}))
            if d is not None:
                diffs[str(r[key])] = d
        out['passes'][name].update(same=len(passes[name]) - len(diffs), differences=dict(list(diffs.items())[:20]))
        if diffs:
            reasons.append(f'{name}: {len(diffs)} games differ from {names[0]} (first: {next(iter(diffs.items()))})')
    if reasons:
        return {**out, 'verdict': 'FAIL', 'failure': 'equality', 'reasons': reasons}
    return {**out, 'verdict': 'PASS', 'failure': None,
            'reasons': [f'every game of {names[1:]} equal to {names[0]} after the identity checks']}


def tree_seconds(rows: list[dict]) -> float:
    return sum(p['seconds'] for r in rows for p in r.get('plies', []) if p.get('route') == 'tree')


def run_recert(stage: str, model: dict, workers: int, device: str, git: dict, raw: Path, *,
               extra_fast6_workers: int | None = None, threads_for_tests: bool = False, log=print) -> dict:
    """R1 / R2: the G2 game set with ``model`` on fast5 and on fast6 (``make_recert_agent(stage)``); the verdict is
    fast5 vs fast6 only. With ``extra_fast6_workers`` also a fast6 pass at that worker count, compared with the fast6
    pass separately (the worker check: it never changes the R1 verdict). Raw rows of every pass to ``raw``."""
    require(stage in ('r1', 'r2'), stage)
    ident = model['identity']
    base = {'policy': model['policy'], 'value': model['value'], 'models': ident}
    sides = {'fast5': {**base, 'mode': 'fast5'},
             'fast6': {**base, 'mode': 'recert', 'stage': stage, 'value_sha256': ident['value_checkpoint_sha256']}}
    identities = {'fast5': selfplay_identity(seeds.RECERT_SEED, ident, device, git, 'fast5', f'learn-scale-{stage}'),
                  'fast6': selfplay_identity(seeds.RECERT_SEED, ident, device, git, 'fast6', f'learn-scale-{stage}')}
    plan = [('fast5', 'fast5', workers), ('fast6', 'fast6', workers)]
    if extra_fast6_workers is not None:
        identities[f'fast6_w{extra_fast6_workers}'] = identities['fast6']
        sides[f'fast6_w{extra_fast6_workers}'] = sides['fast6']
        plan.append((f'fast6_w{extra_fast6_workers}', 'fast6', extra_fast6_workers))
    passes, walls = {}, {}
    for name, mode, n in plan:
        started = perf_counter()
        passes[name] = run_pool(mode, n, _selfplay_chunk, recert_tasks(identities[name], sides[name], device),
                                f'{stage}-{name}', threads_for_tests=threads_for_tests, log=log)
        walls[name] = round(perf_counter() - started, 1)
    workers_want = {name: expected_worker(mode, device) for name, mode, _ in plan}
    want = list(seeds.RECERT_INDICES)
    result = compare_passes({k: passes[k] for k in ('fast5', 'fast6')}, identities, workers_want, 'game_index', want)
    extra = None
    if extra_fast6_workers is not None:
        name = f'fast6_w{extra_fast6_workers}'
        extra = {'workers': extra_fast6_workers,
                 **compare_passes({'fast6': passes['fast6'], name: passes[name]}, identities, workers_want,
                                  'game_index', want)}
    raw_sha = jsonl_gz_write(raw, ({'pass': name, **r} for name in passes
                                   for r in sorted(passes[name], key=lambda r: r['game_index'])))
    t5, t6 = tree_seconds(passes['fast5']), tree_seconds(passes['fast6'])
    return {'stage': stage, 'model': ident, 'workers': {name: n for name, _, n in plan},
            'identities': identities, **result, 'worker_check': extra, 'wall_seconds': walls,
            'time_ratio_tree_descriptive': (t6 / t5) if t5 > 0 else None,
            'raw': {'path': raw.as_posix(), 'sha256': raw_sha}}


# --- prepare --------------------------------------------------------------------------------------------------------

def prepare(args, root=ROOT, log=print) -> dict:
    import h7c_selfplay as sp
    import h7r_s400_arena as sa

    from analysis import tb_v3_fast6_evidence

    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'prepare')
    device = _check_device(args)
    require(getattr(args, 'workers', None) is None, '--workers: prepare chooses the worker count itself')
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, [VALUE_CONFIG_PATH, DRAFT])
    bad = {k: v for k, v in seeds.conflicts(root).items() if v}
    require(not bad, f'seed conflicts: {bad}')
    sp.check_seeds(seeds.TRAIN_RUN_SEED, CYCLE, range(TRAIN_GAMES))
    sp.check_seeds(seeds.VAL_RUN_SEED, CYCLE, range(VAL_GAMES))
    sp.check_seeds(seeds.RECERT_SEED, CYCLE, seeds.RECERT_INDICES, measurement=True)
    actor.verified_probe_files(root)
    champ = champion(c)
    models = sa.check_models({'models': {'champion': champ}}, root)
    rm = json.loads((root / REPLAY_CACHE_DIR / 'manifest.json').read_text(encoding='utf-8'))
    require(rm.get('labels_sha256') == REPLAY_ANCHOR_SHA, f'{REPLAY_CACHE_DIR}: replay anchor mismatch')
    rpath = root / RUNS
    left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                  if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
    require(not left, f'{RUNS} is not empty: {left[:5]}')
    evidence = tb_v3_fast6_evidence.check_fast6_evidence(root)
    git = guard.start['git']
    r1 = run_recert('r1', {**champ, 'policy': str(root / H3_PATH), 'value': str(root / C5_VALUE_PATH)},
                    DEFAULT_WORKERS, device, git, root / RUNS / 'recert' / 'r1.jsonl.gz',
                    extra_fast6_workers=max(WORKER_CHOICES),
                    threads_for_tests=getattr(args, 'threads_for_tests', False), log=log)
    r1['raw']['path'] = Path(r1['raw']['path']).relative_to(root).as_posix()
    passed = r1['verdict'] == 'PASS'
    workers = choose_workers(r1)
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), **stamp(sha, eid, guard.check()),
           'verdict': 'PASS' if passed else 'STOP_RUNTIME', 'workers': workers, 'device': device,
           'models': models, 'replay_anchor_labels_sha256': rm['labels_sha256'],
           'value_config_sha256': file_sha256(root / VALUE_CONFIG_PATH),
           'fast6_evidence': evidence, 'r1': r1,
           'passed_models': [champ['identity']['value_checkpoint_sha256']] if passed else []}
    p1.publish(root / record_path('prepare'), rec)
    log(f"[learn-scale] prepare {rec['verdict']}: R1 {r1['verdict']} ({r1['reasons'][0]})", flush=True)
    return rec


def choose_workers(r1: dict) -> int:
    """8 workers only if the 8-worker fast6 pass equals the 6-worker one game for game and was faster; else 6."""
    check = r1.get('worker_check') or {}
    n = check.get('workers')
    if n is None or check.get('verdict') != 'PASS':
        return DEFAULT_WORKERS
    walls = r1['wall_seconds']
    return n if walls[f'fast6_w{n}'] < walls['fast6'] else DEFAULT_WORKERS


def passed_models(root: Path, eid: str, *, through: str) -> frozenset:
    """The value SHA-256 of every model a committed R1 / R2 pass record holds (``through``: 'prepare' or 'eval')."""
    prep = committed_record(root, 'prepare', eid)
    require(prep['verdict'] == 'PASS' and prep['r1']['verdict'] == 'PASS', 'R1 did not pass: STOP_RUNTIME')
    out = set(prep['passed_models'])
    if through == 'eval':
        ev = committed_record(root, 'eval', eid)
        require(ev['verdict'] == 'PASS', 'R2 did not pass: STOP_RUNTIME')
        out |= set(ev['passed_models'])
    else:
        require(through == 'prepare', through)
    return frozenset(out)


# --- suites ---------------------------------------------------------------------------------------------------------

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


def suite_sources(root: Path, c: dict) -> list[dict]:
    import h7r_dev_suites as ds

    out = []
    for ref in c['suites']['exclude']['sources']:
        require(file_sha256(root / ref['path']) == ref['sha256'] and committed(root / ref['path'], root),
                f"{ref['path']}: not the committed exclusion file the contract pinned")
        out.append(ds.source(root, ref['path']))
    return out


def suite_problems(srcs: list[dict], suites: dict) -> list[str]:
    from hybrid import h7r_openings as op

    bad = []
    for label, body in suites.items():
        if body['count'] != SUITE_COUNT or len({o['class_id'] for o in body['openings']}) != SUITE_COUNT:
            bad.append(f'O1-{label}: not {SUITE_COUNT} distinct symmetry classes')
        by_source = op.overlap(body['openings'], {s['path']: s['moves'] for s in srcs if s['moves']})
        bad += [f'O1-{label} shares {v["class_id"]} class(es) with {p}' for p, v in by_source.items() if v['class_id']]
    (la, _), (lb, _) = seeds.SUITE_ORDER
    if {o['class_id'] for o in suites[la]['openings']} & {o['class_id'] for o in suites[lb]['openings']}:
        bad.append(f'O1-{la} and O1-{lb} share a class')
    return bad


def suites_stage(args, root=ROOT, log=print) -> dict:
    from hybrid.h7r_ledger import publish_json

    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'suites')
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [r['path'] for r in c['suites']['exclude']['sources']])
    srcs = suite_sources(root, c)
    suites = build_suites(srcs)
    bad = suite_problems(srcs, suites)
    require(not bad, f'suite check failed: {bad}')
    meta = {}
    for label, body in suites.items():
        path = root / suite_path(label)
        require(not path.exists(), f'{path} exists: never overwritten')
        publish_json(path, body)
        meta[label] = {'path': suite_path(label), 'sha256': file_sha256(path), 'count': body['count']}
    rec = {'format': record_format('suites'), **log_field(args, 'suites'), **stamp(sha, eid, guard.check()),
           'sources': [{'path': s['path'], 'sha256': s['sha256']} for s in srcs], 'suites': meta}
    p1.publish(root / record_path('suites'), rec)
    log(f'[learn-scale] suites: {sorted(meta)}', flush=True)
    return rec


def check_suites_record(root: Path, rec: dict, c: dict) -> None:
    import h7r_dev_suites as ds

    want = [(r['path'], r['sha256']) for r in c['suites']['exclude']['sources']]
    require([(r['path'], r['sha256']) for r in rec['sources']] == want, 'the recorded exclusion sources differ')
    srcs = [ds.source(root, ref['path']) for ref in rec['sources']]
    rebuilt = build_suites(srcs)
    require(not suite_problems(srcs, rebuilt), 'suite check failed on the rebuild')
    for label, m in rec['suites'].items():
        disk = json.loads((root / m['path']).read_text(encoding='utf-8'))
        require(m['path'] == suite_path(label) and file_sha256(root / m['path']) == m['sha256']
                and disk == rebuilt[label], f"{m['path']}: differs from the record or the rebuild")


# --- selfplay (one stage, one generator commit) ---------------------------------------------------------------------

def check_generator(path: Path, git: dict) -> dict:
    """The resume file of the selfplay stage: written once with the clean HEAD; a later start must be on it."""
    require(git.get('dirty') is False and git.get('commit'), 'STOP_SOURCE: the tree is dirty')
    if path.is_file():
        then = json.loads(path.read_text(encoding='utf-8'))
        require(then.get('commit') == git['commit'],
                f"STOP_SOURCE: self-play started at {str(then.get('commit'))[:12]}, HEAD is {git['commit'][:12]}: "
                'both runs must come from one generator commit (h7c_train.rows_source)')
        return then
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {'commit': git['commit'], 'dirty': False}
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(body) + '\n', encoding='utf-8')
    os.replace(tmp, path)
    return body


def selfplay_stage(args, root=ROOT, log=print) -> dict:
    import h7c_selfplay as sp

    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'selfplay')
    device = _check_device(args)
    workers = _workers(args, root, eid)
    passed = passed_models(root, eid, through='prepare')
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [record_path('prepare'), record_path('suites')])
    git = guard.start['git']
    check_generator(root / RUNS / 'selfplay' / 'generator.json', git)
    champ = champion(c)
    require(champ['identity']['value_checkpoint_sha256'] in passed, 'C5 is not R1-passed')
    side = {'policy': str(root / H3_PATH), 'value': str(root / C5_VALUE_PATH), 'models': champ['identity'],
            'mode': 'agent', 'passed': sorted(passed)}
    runs = {}
    for name, run_seed, games in (('validation', seeds.VAL_RUN_SEED, VAL_GAMES),
                                  ('train', seeds.TRAIN_RUN_SEED, TRAIN_GAMES)):
        sp.check_seeds(run_seed, CYCLE, range(games))
        identity = selfplay_identity(run_seed, champ['identity'], device, git, 'fast6')
        jsonl = root / RUNS / 'selfplay' / f'{name}.jsonl'
        finished = sp.load_finished(jsonl, identity, log=log)
        terminate_last_line(jsonl)
        todo = [{'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(run_seed, CYCLE, i),
                 'opening_seed': sp.opening_seed(run_seed, CYCLE, i), 'side': side, 'device': device}
                for i in range(games) if i not in finished]
        log(f'[learn-scale] selfplay {name}: {games} games ({len(finished)} done), seed {run_seed}', flush=True)
        started = perf_counter()
        with jsonl.open('a', encoding='utf-8') as fh:
            def keep(rows):
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['game_index']] = row
                fh.flush()
            run_pool('fast6', workers, _selfplay_chunk, todo, f'ls-sp-{name}', on_result=keep,
                     threads_for_tests=getattr(args, 'threads_for_tests', False), log=log)
        rows = [finished[i] for i in range(games)]
        require(not any(r['truncated'] for r in rows), f'{name}: a truncated game')
        runs[name] = {'run_seed': run_seed, 'games': games, 'jsonl': jsonl.relative_to(root).as_posix(),
                      'jsonl_sha256': file_sha256(jsonl), 'wall_seconds': round(perf_counter() - started, 1),
                      'summary': sp.summarize(rows)}
    rec = {'format': record_format('selfplay'), **log_field(args, 'selfplay'), **stamp(sha, eid, guard.check()),
           'generator_git': git, 'workers': workers, 'models': champ['identity'], 'passed_models': sorted(passed),
           'runtime': 'fast6', 'runs': runs}
    p1.publish(root / record_path('selfplay'), rec)
    return rec


# --- labels ---------------------------------------------------------------------------------------------------------

def labels_stage(args, root=ROOT, log=print) -> dict:
    import h7c_labels as lab

    root = Path(root)
    c, sha, eid, prev = _begin(args, root, 'labels')
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, [record_path('selfplay')])
    paths = []
    for name in ('validation', 'train'):
        r = prev['runs'][name]
        require(file_sha256(root / r['jsonl']) == r['jsonl_sha256'], f"{r['jsonl']} changed")
        paths.append(root / r['jsonl'])
    v_out, p_out = root / RUNS / 'labels' / 'value_rows.jsonl.gz', root / RUNS / 'labels' / 'policy_rows.jsonl.gz'
    r_out = root / RUNS / 'labels' / 'labels_report.json'
    require(not v_out.exists() and not p_out.exists(), f'{v_out} or {p_out} exists')
    v_out.parent.mkdir(parents=True, exist_ok=True)
    probe_files = actor.verified_probe_files(root)
    s = LABELS_SETTINGS
    rows, policy, summary = lab.build(
        lab.read_games(paths), probes=lab.probe_positions(probe_files, root), from_ply=s['from_ply'],
        outcome_weight=s['outcome_weight'], proof_weight=s['proof_weight'], prove_losses=s['prove_losses'],
        vct1=s['vct1'], probe_game_min_ply=s['probe_game_min_ply'], workers=getattr(args, 'workers', None) or
        s['workers'], fast=s['fast'])
    settings = {k: s[k] for k in ('from_ply', 'outcome_weight', 'proof_weight', 'prove_losses', 'vct1',
                                  'probe_game_min_ply', 'fast')}
    payload = {'format': lab.FORMAT, 'value_row_format': rows[0].to_dict()['format'] if rows else None,
               'policy_row_format': lab.POLICY_FORMAT, 'git_commit': guard.start['git']['commit'],
               'git_dirty': guard.start['git']['dirty'], 'games': [p.relative_to(root).as_posix() for p in paths],
               'settings': settings, 'split': {'salt': lab.SPLIT_SALT, 'fractions': dict(lab.SPLIT_FRACTIONS)},
               'probe_files': list(actor.C5_PROBE_FILES), 'summary': summary}
    lab.write_atomic({v_out: [lab.value_row_dict(r) for r in rows], p_out: policy},
                     (r_out, json.dumps(payload, indent=1) + '\n'))
    rec = {'format': record_format('labels'), **log_field(args, 'labels'), **stamp(sha, eid, guard.check()),
           'value_rows': v_out.relative_to(root).as_posix(), 'value_rows_sha256': file_sha256(v_out),
           'policy_rows_sha256': file_sha256(p_out), 'report_sha256': file_sha256(r_out), 'settings': settings,
           'summary': summary}
    p1.publish(root / record_path('labels'), rec)
    return rec


# --- split: run split, lifted salt masks, the common val masks ------------------------------------------------------

def run_seed_of(game_id: str) -> int:
    parts = str(game_id).split(':')
    require(len(parts) == 4 and parts[0] == 'h7c' and parts[1] == f'c{CYCLE}' and parts[2].isdigit(),
            f'{game_id}: not an h7c cycle {CYCLE} game id')
    return int(parts[2])


def game_index_of(game_id: str) -> int:
    return int(str(game_id).split(':')[3])


def resplit(rows: list[dict]) -> dict:
    """Train run rows -> train, validation run rows -> val; rows masked only by the salt split's cross-split rule get
    their mask and weight back (``h6_labels.mask_cross_split`` writes both). Returns the rows and counts."""
    out, restored, kept_masked = [], {'proof': 0, 'outcome': 0}, 0
    split_of = {seeds.TRAIN_RUN_SEED: 'train', seeds.VAL_RUN_SEED: 'val'}
    for row in rows:
        seed = run_seed_of(row['game_id'])
        require(seed in split_of, f"{row['game_id']}: not a LEARN-SCALE-1 run")
        row = {**row, 'split': split_of[seed], 'flags': list(row.get('flags') or [])}
        if 'cross_split_duplicate' in row['flags']:
            if row['flags'] == ['cross_split_duplicate']:
                kind = row['label_kind']
                if kind.startswith('proof_'):
                    weight = LABELS_SETTINGS['proof_weight']
                    restored['proof'] += 1
                elif kind == 'outcome':
                    weight = RESTORED_WEIGHT['outcome']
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


def train_hashes(rows: list[dict]) -> set:
    """Positions the full train run puts in the train cache (labelled, unmasked rows)."""
    return {r['canonical_hash'] for r in rows if r['split'] == 'train' and not r['value_mask']}


def mask_common_val(rows: list[dict], excluded: set) -> int:
    """Mask (once) every unmasked val row whose position is in ``excluded``; how many."""
    n = 0
    for r in rows:
        if r['split'] == 'val' and not r['value_mask'] and r['canonical_hash'] in excluded:
            r.update(value_mask=True, weight=0.0, flags=[*r['flags'], COMMON_VAL_FLAG])
            n += 1
    return n


def check_rows(rows: list[dict]) -> None:
    """``h6_labels.check_leakage`` on the re-split rows; every unmasked row has weight (the cache builder's rule)."""
    from dataclasses import fields

    from hybrid.h6_labels import Row, check_leakage

    names = {f.name for f in fields(Row)}
    check_leakage([Row(**{k: v for k, v in r.items() if k in names}) for r in rows])
    bad = [(r['game_id'], r['ply']) for r in rows if not r['value_mask'] and not r['weight'] > 0]
    require(not bad, f'STOP_SPLIT: unmasked rows without weight: {bad[:5]}')


def condition_rows(rows: list[dict], n: int) -> list[dict]:
    """The condition's label file: train games 0..n-1 then every val row, each game contiguous, in a fixed order."""
    train = [r for r in rows if r['split'] == 'train' and game_index_of(r['game_id']) < n]
    val = [r for r in rows if r['split'] == 'val']
    key = lambda r: (game_index_of(r['game_id']), r['ply'])  # noqa: E731
    return sorted(train, key=key) + sorted(val, key=key)


def split_stage(args, root=ROOT, log=print) -> dict:
    from hybrid.h6_value_cache import load_value_cache
    from hybrid.h7c_train import state_hashes

    root = Path(root)
    c, sha, eid, prev = _begin(args, root, 'split')
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, [record_path('labels')])
    vpath = root / prev['value_rows']
    require(file_sha256(vpath) == prev['value_rows_sha256'], 'value rows changed')
    raw_rows = jsonl_gz_read(vpath)
    rs = resplit(raw_rows)
    rows = rs['rows']
    cross = prev['summary']['value']['cross_split_masked']
    require(sum(rs['restored'].values()) + rs['cross_split_with_other_flags'] == sum(cross.values()),
            f"STOP_SPLIT: lifted {rs['restored']} (+{rs['cross_split_with_other_flags']} kept) != the label report "
            f'{cross}')
    replay = {}
    for split in ('train', 'val'):
        replay[split], man = load_value_cache(root / REPLAY_CACHE_DIR, split, verify_hash=True)
        require(man['labels_sha256'] == REPLAY_ANCHOR_SHA, 'replay cache: not the anchor')
    replay_splits = {s: man['splits'][s]['sha256'] for s in ('train', 'val')}
    log('[learn-scale] split: hashing the replay train positions', flush=True)
    excluded = train_hashes(rows) | set(state_hashes(replay['train']))
    masked_cycle_val = mask_common_val(rows, excluded)
    replay_keep = [h not in excluded for h in state_hashes(replay['val'])]
    check_rows(rows)
    out_dir = root / RUNS / 'split'
    keep_path = out_dir / 'replay_val_keep.json'
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    keep_path.write_text(json.dumps(replay_keep, separators=(',', ':')) + '\n', encoding='utf-8')
    conds = {}
    for n in CONDITIONS:
        part = condition_rows(rows, n)
        path = root / cond_dir(n) / 'value_rows.jsonl.gz'
        file_sha = jsonl_gz_write(path, part)
        train = [r for r in part if r['split'] == 'train']
        val = [r for r in part if r['split'] == 'val']
        conds[str(n)] = {
            'games_generated': n, 'games_trained': len({r['game_id'] for r in train}),
            'train_rows_labelled': sum(1 for r in train if not r['value_mask']),
            'train_weight_sum': sum(r['weight'] for r in train if not r['value_mask']),
            'val_rows_labelled': sum(1 for r in val if not r['value_mask']),
            'val_weight_sum': sum(r['weight'] for r in val if not r['value_mask']),
            'val_rows_sha256': digest([[r['game_id'], r['ply'], r['value_mask'], r['weight']] for r in val]),
            'rows': path.relative_to(root).as_posix(), 'rows_sha256': file_sha}
    val_digests = {v['val_rows_sha256'] for v in conds.values()}
    require(len(val_digests) == 1, 'STOP_SPLIT: the conditions got different val rows')
    rec = {'format': record_format('split'), **log_field(args, 'split'), **stamp(sha, eid, guard.check()),
           'restored': rs['restored'], 'cross_split_with_other_flags': rs['cross_split_with_other_flags'],
           'common_val': {'cycle_val_rows_masked': masked_cycle_val, 'replay_val_rows': len(replay_keep),
                          'replay_val_rows_dropped': replay_keep.count(False)},
           'replay_cache_splits': replay_splits,
           'replay_val_keep': {'path': keep_path.relative_to(root).as_posix(), 'sha256': file_sha256(keep_path)},
           'conditions': conds}
    p1.publish(root / record_path('split'), rec)
    return rec


# --- cache ----------------------------------------------------------------------------------------------------------

def cache_stage(args, root=ROOT, log=print) -> dict:
    from hybrid.h6_value_cache import build_value_cache

    root = Path(root)
    c, sha, eid, prev = _begin(args, root, 'cache')
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, [record_path('split')])
    conds = {}
    for n in CONDITIONS:
        meta = prev['conditions'][str(n)]
        require(file_sha256(root / meta['rows']) == meta['rows_sha256'], f"{meta['rows']} changed")
        out = root / cond_dir(n) / 'value_cache'
        require(not (out / 'manifest.json').exists(), f'{out} already holds a cache')
        manifest = build_value_cache(root / meta['rows'], out, workers=getattr(args, 'workers', None) or
                                     LABELS_WORKERS, git_commit=guard.start['git']['commit'])
        conds[str(n)] = {'cache_dir': out.relative_to(root).as_posix(),
                         'manifest_sha256': file_sha256(out / 'manifest.json'),
                         'splits': {s: manifest['splits'][s] for s in ('train', 'val')},
                         'labels_sha256': manifest['labels_sha256']}
    vals = {json.dumps(v['splits']['val'], sort_keys=True) for v in conds.values()}
    require(len(vals) == 1, 'STOP_SPLIT: the val caches differ across conditions')
    rec = {'format': record_format('cache'), **log_field(args, 'cache'), **stamp(sha, eid, guard.check()),
           'conditions': conds}
    p1.publish(root / record_path('cache'), rec)
    return rec


# --- train ----------------------------------------------------------------------------------------------------------

def val_digest(data: dict) -> dict:
    from hybrid.h3_cache import tensor_sha256

    return {'rows': int(data['value'].shape[0]), 'weight_sum': float(data['weight'].double().sum()),
            'sha256': tensor_sha256(data)}


def apply_keep(data: dict, keep: list) -> dict:
    import torch

    from hybrid.h7c_train import select_rows

    require(len(keep) == int(data['value'].shape[0]), 'STOP_SPLIT: the replay val keep list is not one per row')
    return select_rows(data, torch.tensor(keep, dtype=torch.bool))


def as_json(value):
    return json.loads(json.dumps(value))


def write_json_atomic(path: Path, body: dict) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(body, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def check_resumed(out: Path, record: dict, want: dict, n: int) -> None:
    """A condition finished by an interrupted train stage is reused only if it is this experiment's run of these
    inputs: format, cycle, config, every input SHA, the experiment SHA, condition and val digests, and (if it chose a
    candidate) the candidate files and their metadata."""
    from hybrid import h7c_train as tr

    for k in ('format', 'cycle', 'config', 'inputs', 'learn_scale'):
        require(as_json(record.get(k)) == as_json(want[k]), f'{out}: a run of another {k}: remove it to train again')
    cand = record.get('candidate')
    require((record.get('verdict') == 'CANDIDATE') == (cand is not None), f'{out}: verdict and candidate disagree')
    if cand is None:
        require(not (out / 'best.pt').exists() and not (out / 'best.json').exists(),
                f'{out}: candidate files without a candidate in the record')
        return
    require(tr.file_sha256(out / 'best.pt') == cand['checkpoint_sha256']
            and tr.file_sha256(out / 'best.json') == cand['metadata_sha256'],
            f'{out}: the candidate files are not the record\'s')
    meta = json.loads((out / 'best.json').read_text(encoding='utf-8'))
    inputs = want['inputs']
    require(meta.get('learn_scale_condition') == n and as_json(meta.get('config')) == as_json(want['config'])
            and meta.get('parent_value_checkpoint_sha256') == inputs['parent_checkpoint_sha256']
            and as_json(meta.get('training_sources')) == {'cycle_labels_sha256': inputs['cycle_labels_sha256'],
                                                          'replay_anchor_labels_sha256': inputs['replay_labels_sha256']}
            and as_json(meta.get('source_models')) == as_json(inputs['source']['models']),
            f'{out}: the candidate metadata is not of this condition\'s run')


def train_condition(n: int, c: dict, root: Path, split_rec: dict, cache_rec: dict, device: str, git: dict,
                    log=print, *, eid: str) -> dict:
    """``h7c_train_value.run`` for one condition, with the common replay val: the same checks, the same outputs."""
    import h7c_train_value as tv

    from hybrid import h7c_train as tr
    from model.checkpoint import load_checkpoint, save_checkpoint
    from model.config import ACTION_INDEX_VERSION, ENCODER_VERSION, ModelConfig

    out = root / cond_dir(n) / 'value'
    parent_path = root / C5_VALUE_PATH
    parent_meta = json.loads(parent_path.with_name('best.json').read_text(encoding='utf-8'))
    require(parent_meta.get('stage') == tr.VALUE_LOADER_STAGE and parent_meta.get('value_trained') is True
            and parent_meta.get('trunk_frozen') is True and parent_meta.get('policy_head_frozen') is True,
            f'{parent_path}: not an H6-2a value head on a frozen trunk')
    anchor = tv.replay_anchor(parent_path, parent_meta)
    require(anchor == REPLAY_ANCHOR_SHA, "the parent's replay anchor is not the contract's")
    cmeta = cache_rec['conditions'][str(n)]
    cache = root / cmeta['cache_dir']
    rows = root / split_rec['conditions'][str(n)]['rows']
    require(file_sha256(cache / 'manifest.json') == cmeta['manifest_sha256'], f'{cache}: manifest changed')
    tv.check_cycle_cache(cache, CYCLE, None, rows=rows)
    cycle, cman = tv.load_cache_splits(cache)
    source = tr.value_rows_source(rows, CYCLE, cman['labels_sha256'])
    parent_shas = {'value_checkpoint_sha256': tr.file_sha256(parent_path),
                   'value_metadata_sha256': tr.file_sha256(parent_path.with_name('best.json'))}
    require({k: source['models'][k] for k in parent_shas} == parent_shas and
            source['models'] == model_identity(c, c['start']['value']),
            'the rows were not played by the parent (C5) models')
    replay, rman = tv.load_cache_splits(root / REPLAY_CACHE_DIR)
    require(rman['labels_sha256'] == anchor and {s: rman['splits'][s]['sha256'] for s in ('train', 'val')}
            == split_rec['replay_cache_splits'], 'the replay cache is not the one the split stage read')
    kp = root / split_rec['replay_val_keep']['path']
    require(file_sha256(kp) == split_rec['replay_val_keep']['sha256'], 'the replay val keep list changed')
    replay['val'] = apply_keep(replay['val'], json.loads(kp.read_text(encoding='utf-8')))
    digests = {'cycle_val': val_digest(cycle['val']), 'replay_val': val_digest(replay['val'])}
    cfg = tr.ValueConfig.from_dict({**json.loads((root / VALUE_CONFIG_PATH).read_text(encoding='utf-8')),
                                    'device': device})
    want = {'format': tv.FORMAT, 'cycle': CYCLE, 'config': tr.config_dict(cfg),
            'inputs': {'parent_checkpoint_sha256': parent_shas['value_checkpoint_sha256'],
                       'parent_metadata_sha256': parent_shas['value_metadata_sha256'],
                       'config_sha256': tr.file_sha256(root / VALUE_CONFIG_PATH), 'selfplay_run_seed': None,
                       'cycle_labels_sha256': cman['labels_sha256'], 'replay_labels_sha256': rman['labels_sha256'],
                       'source': source,
                       'cycle_cache_splits': {k: v['sha256'] for k, v in cman['splits'].items()},
                       'replay_cache_splits': {k: v['sha256'] for k, v in rman['splits'].items()},
                       'recipe_decision_sha256': None},
            'learn_scale': {'experiment_sha256': eid, 'condition': n, 'val_digests': digests,
                            'cache_manifest_sha256': cmeta['manifest_sha256'],
                            'replay_val_keep_sha256': split_rec['replay_val_keep']['sha256']}}
    if (out / 'record.json').is_file():  # a finished condition of an interrupted stage: re-checked, reused
        record = json.loads((out / 'record.json').read_text(encoding='utf-8'))
        check_resumed(out, record, want, n)
        return record
    require(not (out / 'best.pt').exists() and not (out / 'best.json').exists(),
            f'{out} holds a partial run: remove it to train again')
    parent = load_checkpoint(parent_path, ModelConfig(**parent_meta['model_config']), device=device)
    result = tr.train_value(cfg, parent, cycle, replay, log=log)
    dropped = result['record']['union_masking']
    require(all(v == 0 for v in dropped.values()), f'STOP_SPLIT: the trainer dropped val rows {dropped}')
    record = {**want, 'git': git, **result['record']}
    out.mkdir(parents=True, exist_ok=True)
    if result['state'] is not None:
        parent.load_state_dict(result['state'])
        save_checkpoint(out / 'best.pt.tmp', parent)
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
                'config': tr.config_dict(cfg), 'recipe_decision_sha256': None, 'learn_scale_condition': n,
                'best': result['record']['best'], 'git': git}
        (out / 'best.json.tmp').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
        (out / 'best.pt.tmp').replace(out / 'best.pt')
        (out / 'best.json.tmp').replace(out / 'best.json')
        record['candidate'] = {'checkpoint_sha256': tr.file_sha256(out / 'best.pt'),
                               'metadata_sha256': tr.file_sha256(out / 'best.json')}
    write_json_atomic(out / 'record.json', record)
    return record


def check_val_digests(records: dict) -> None:
    """The val tensors handed to the trainer are the same in every condition (STOP_SPLIT otherwise)."""
    seen = {json.dumps(r['learn_scale']['val_digests'], sort_keys=True) for r in records.values()}
    require(len(seen) == 1, f'STOP_SPLIT: the conditions trained with different val sets ({len(seen)})')


def train_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, prev = _begin(args, root, 'train')
    device = _check_device(args)
    split_rec = committed_record(root, 'split', eid)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [VALUE_CONFIG_PATH, record_path('split'), record_path('cache')])
    records = {}
    for n in CONDITIONS:
        log(f'[learn-scale] train: condition {n}', flush=True)
        records[n] = train_condition(n, c, root, split_rec, prev, device, guard.start['git'], log=log, eid=eid)
    check_val_digests(records)
    conds = {str(n): {'verdict': r['verdict'], 'best': r.get('best'), 'parent_val': r.get('parent_val'),
                      'candidate': r.get('candidate'), 'union_masking': r['union_masking'],
                      'total_steps': r['total_steps'], 'val_digests': r['learn_scale']['val_digests'],
                      'value_record_sha256': file_sha256(root / cond_dir(n) / 'value' / 'record.json')}
             for n, r in records.items()}
    rec = {'format': record_format('train'), **log_field(args, 'train'), **stamp(sha, eid, guard.check()),
           'conditions': conds}
    p1.publish(root / record_path('train'), rec)
    return rec


# --- eval: offline metrics, R2 ----------------------------------------------------------------------------------------

def candidate_model(c: dict, root: Path, train_rec: dict, n: int) -> dict | None:
    """The condition's selected value as a model entry, its files checked against the train record (None: none)."""
    t = train_rec['conditions'][str(n)]
    if t['verdict'] != 'CANDIDATE':
        return None
    vpath, mpath = f'{cond_dir(n)}/value/best.pt', f'{cond_dir(n)}/value/best.json'
    require(file_sha256(root / vpath) == t['candidate']['checkpoint_sha256']
            and file_sha256(root / mpath) == t['candidate']['metadata_sha256'],
            f'condition {n}: the value files are not the train record candidate')
    return {'name': f'V{n}', 'policy': H3_PATH, 'value': vpath,
            'identity': model_identity(c, {'value_checkpoint_sha256': t['candidate']['checkpoint_sha256'],
                                           'value_metadata_sha256': t['candidate']['metadata_sha256']})}


def offline_metrics(root: Path, c: dict, split_rec: dict, cache_rec: dict, value_path: Path, n: int,
                    device: str) -> dict:
    from hybrid.h6_value_train import evaluate
    from model.checkpoint import load_checkpoint
    from model.config import ModelConfig

    import h7c_train_value as tv

    meta = json.loads(value_path.with_name('best.json').read_text(encoding='utf-8'))
    model = load_checkpoint(value_path, ModelConfig(**meta['model_config']), device=device)
    model.eval()
    cycle, _ = tv.load_cache_splits(root / cache_rec['conditions'][str(n)]['cache_dir'])
    replay, _ = tv.load_cache_splits(root / REPLAY_CACHE_DIR, splits=('val',))
    kp = root / split_rec['replay_val_keep']['path']
    replay_val = apply_keep(replay['val'], json.loads(kp.read_text(encoding='utf-8')))
    cv, rv, tr_ = (evaluate(model, d, device) for d in (cycle['val'], replay_val, cycle['train']))
    pick = lambda m: {'weighted_mse': m['weighted_mse'], 'sign_acc': m['all'].get('sign_acc'),  # noqa: E731
                      'states': m['states']}
    a, b = cv['weighted_mse'], tr_['weighted_mse']
    gap = None if a is None or b is None else a - b
    return {'common_val': pick(cv), 'replay_val': pick(rv), 'train': pick(tr_), 'val_minus_train': gap}


def eval_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, prev = _begin(args, root, 'eval')
    device = _check_device(args)
    workers = _workers(args, root, eid)
    split_rec, cache_rec = committed_record(root, 'split', eid), committed_record(root, 'cache', eid)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [record_path('split'), record_path('cache'), record_path('train')])
    offline = {'parent_C5': offline_metrics(root, c, split_rec, cache_rec, root / C5_VALUE_PATH, TRAIN_GAMES,
                                            device)}
    for n in CONDITIONS:
        model = candidate_model(c, root, prev, n)
        offline[str(n)] = None if model is None else offline_metrics(root, c, split_rec, cache_rec,
                                                                     root / model['value'], n, device)
    r2, passed = {}, []
    no_main = candidate_model(c, root, prev, 10000) is None
    for n in ARENA_CONDITIONS:
        model = candidate_model(c, root, prev, n)
        if model is None:
            r2[str(n)] = {'verdict': 'NO_CANDIDATE'}
            continue
        if no_main:  # END_NO_CANDIDATE: no arena is played, so no candidate needs fast6
            r2[str(n)] = {'verdict': 'SKIPPED_NO_10000'}
            continue
        res = run_recert('r2', {**model, 'policy': str(root / model['policy']), 'value': str(root / model['value'])},
                         workers, device, guard.start['git'], root / RUNS / 'recert' / f'r2_{n}.jsonl.gz',
                         threads_for_tests=getattr(args, 'threads_for_tests', False), log=log)
        res['raw']['path'] = Path(res['raw']['path']).relative_to(root).as_posix()
        r2[str(n)] = res
        if res['verdict'] == 'PASS':
            passed.append(model['identity']['value_checkpoint_sha256'])
    failed = [n for n, r in r2.items() if r['verdict'] == 'FAIL']
    rec = {'format': record_format('eval'), **log_field(args, 'eval'), **stamp(sha, eid, guard.check()),
           'offline': offline, 'r2': r2, 'passed_models': passed,
           'verdict': 'STOP_RUNTIME' if failed else 'PASS', 'failed': failed}
    p1.publish(root / record_path('eval'), rec)
    log(f"[learn-scale] eval {rec['verdict']}: R2 {({n: r['verdict'] for n, r in r2.items()})}", flush=True)
    return rec


# --- arenas -----------------------------------------------------------------------------------------------------------

def arena_plan(arena: str, train_rec: dict) -> dict:
    """Who plays, or why the arena is skipped (draft section 6.1)."""
    have = {n: train_rec['conditions'][str(n)]['verdict'] == 'CANDIDATE' for n in CONDITIONS}
    if not have[10000]:
        return {'play': False, 'verdict': 'END_NO_CANDIDATE'}
    if arena == 'aux' and not have[1000]:
        return {'play': False, 'verdict': 'AUX_NO_CANDIDATE'}
    return {'play': True, 'tested': 10000, 'opponent': 'champion' if arena == 'main' else 1000}


def arena_identity(eid: str, arena: str, label: str, suite: dict, seed: int, tested: dict, opponent: dict,
                   device: str, git: dict, workers: int, runtime: str = 'fast6') -> dict:
    from analysis import tb_v3, tb_v3_fast5, tb_v3_fast6

    return {'format': 'v9-learn-scale-arena-game-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid,
            'arena': arena, 'suite': label, 'suite_sha256': suite['sha256'], 'pairs': PAIRS, 'seed': seed,
            'tested': {'name': tested['name'], 'identity': tested['identity'], 'budget': FACTOR},
            'opponent': {'name': opponent['name'], 'identity': opponent['identity'], 'budget': FACTOR},
            'engine_id': tb_v3.ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH, 'runtime': runtime,
            'runtime_hash': (tb_v3_fast6 if runtime == 'fast6' else tb_v3_fast5).runtime_hash(device),
            'device': device, 'git': git, 'workers': workers}


def suite_openings(root: Path, suites_rec: dict, label: str) -> tuple[dict, dict]:
    from hybrid import h7r_openings as op

    meta = suites_rec['suites'][label]
    path = root / meta['path']
    require(path.is_file() and file_sha256(path) == meta['sha256'] and committed(path, root),
            f"{meta['path']}: not the committed suite")
    body = json.loads(path.read_text(encoding='utf-8'))
    op.check_suite(body)
    require(body['count'] == SUITE_COUNT, f"{meta['path']}: not {SUITE_COUNT} openings")
    return meta, body


def arm_tasks(name: str, seed: int, openings: list[dict]) -> list[dict]:
    import h7r_eval as cli

    return cli.build_tasks({'name': name, 'seed': seed}, openings)


def side_of(model: dict, root: Path, mode: str, passed=None) -> dict:
    side = {'policy': str(root / model['policy']), 'value': str(root / model['value']), 'models': model['identity'],
            'mode': mode}
    if mode == 'agent':
        side['passed'] = sorted(passed)
    return side


def judge_block(tables: dict, stats: dict = STATS) -> dict:
    from hybrid import h7r_eval as ev

    labels = [label for label, _ in seeds.SUITE_ORDER]
    strata = {n: [(p['pair_score'], 0.5, p['class_id']) for p in tables[n]['pairs']] for n in labels}
    main = p1.stratified_bounds(strata, stats['bootstrap']['samples'], stats['bootstrap']['seed'],
                                stats['alpha_one_sided'], unit='opening')
    sens = p1.stratified_bounds(strata, stats['bootstrap']['samples'], stats['bootstrap']['seed'],
                                stats['alpha_one_sided'], unit='class')
    illegal = any(tables[n]['tested_illegal'] > 0 or not tables[n]['valid'] for n in labels)
    return {'bounds': {'P': main['P'], 'unit': 'opening', 'units': {n: len(strata[n]) for n in labels}},
            'reading': reading(main['P']), 'sensitivity_class_level': {'P': sens['P'], 'reading': reading(sens['P'])},
            'per_suite': {n: ev.arm_summary(tables[n], stats) for n in labels}, 'illegal': illegal}


def reading(p: dict) -> str:
    """The contract's reading of one bound pair (delta ``DELTA``): the block reading and the verdict agree."""
    if p['lower_one_sided'] > 0:
        return 'STRONGER'
    if p['upper_one_sided'] < -DELTA:
        return 'WEAKER'
    return 'NOT_ESTABLISHED'


def decide(block: dict | None, *, r3_ok: bool) -> str:
    if not r3_ok:
        return 'STOP_RUNTIME'
    if block['illegal']:
        return 'STOP_ILLEGAL'
    return reading(block['bounds']['P'])


def r3_compare(fast6_games: list[dict], fast5_games: list[dict], keys: list[str], workers: dict) -> dict:
    """R3: the replayed games equal the arena's game for game (signature, worker and time fields left out, the
    task identity checked first by ``h7r_eval.check_games`` in the caller)."""
    by6 = {g['key']: g for g in fast6_games}
    passes = {'fast5': fast5_games, 'fast6': [by6[k] for k in keys if k in by6]}
    return compare_passes(passes, {'fast5': {}, 'fast6': {}}, workers, 'key', keys)


def arena_stage(args, root=ROOT, log=print, *, arena: str) -> dict:
    import h7c_arena as ar
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    stage = f'arena-{arena}'
    root = Path(root)
    c, sha, eid, _ = _begin(args, root, stage)
    device = _check_device(args)
    workers = _workers(args, root, eid)
    train_rec, suites_rec = committed_record(root, 'train', eid), committed_record(root, 'suites', eid)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [record_path('suites'), record_path('train'), record_path('eval')])
    plan = arena_plan(arena, train_rec)
    base = {'format': record_format(stage), **log_field(args, stage)}
    if not plan['play']:
        rec = {**base, **stamp(sha, eid, guard.check()), 'played': False, 'verdict': plan['verdict']}
        p1.publish(root / record_path(stage), rec)
        return rec
    passed = passed_models(root, eid, through='eval')
    tested = candidate_model(c, root, train_rec, plan['tested'])
    opponent = champion(c) if plan['opponent'] == 'champion' else candidate_model(c, root, train_rec, 1000)
    for m in (tested, opponent):
        require(m['identity']['value_checkpoint_sha256'] in passed, f"{m['name']} is not R1 / R2-passed")
    git = guard.start['git']
    threads = getattr(args, 'threads_for_tests', False)
    arms, tables, r3 = {}, {}, {}
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        meta, body = suite_openings(root, suites_rec, label)
        openings = op.pick(body, PAIRS, seed)
        name = f'{stage}_{label}_V{plan["tested"]}_vs_{opponent["name"]}_S400'
        identity = arena_identity(eid, arena, label, meta, seed, tested, opponent, device, git, workers)
        sig = cli._sha_json(identity)
        tasks = arm_tasks(name, seed, openings)
        ctx = {'models': {'candidate': side_of(tested, root, 'agent', passed),
                          'parent': side_of(opponent, root, 'agent', passed)},
               'sides': {'tested': side_of(tested, root, 'agent', passed),
                         'opponent': side_of(opponent, root, 'agent', passed)},
               'device': device, 'signature': sig, 'arm': name}
        jsonl = root / RUNS / stage / f'{label}.jsonl'
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        finished = ar.load_finished(jsonl, {t['key'] for t in tasks}, sig, log=log)
        cli.check_games(list(finished.values()), tasks, name, sig)
        terminate_last_line(jsonl)
        todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
        log(f'[learn-scale] {name}: {len(tasks)} games ({len(finished)} done)', flush=True)
        started = perf_counter()
        with jsonl.open('a', encoding='utf-8') as fh:
            def keep(rows):
                cli.check_games(rows, tasks, name, sig)
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                fh.flush()
            run_pool('fast6', workers, _arena_chunk, todo, f'ls-{stage}-{label}', on_result=keep,
                     threads_for_tests=threads, log=log)
        games = [finished[t['key']] for t in tasks]
        bad_worker = [g['key'] for g in games if g.get('worker_identity') != expected_worker('fast6', device)]
        require(not bad_worker, f'{name}: games ended in a worker not on fast6 / 400-800: {bad_worker[:3]}')
        tables[label] = ev.pair_table(games, openings)
        arms[label] = {'name': name, 'seed': seed, 'suite': meta, 'signature': sig, 'identity': identity,
                       'jsonl': jsonl.relative_to(root).as_posix(), 'jsonl_sha256': file_sha256(jsonl),
                       'wall_seconds': round(perf_counter() - started, 1),
                       'summary': ev.arm_summary(tables[label], STATS)}
        # R3: the first pairs replayed on fast5 (same tasks, same seeds)
        r3_tasks = [t for t in tasks if t['pair'] < R3_PAIRS]
        ctx5 = {**ctx, 'sides': {'tested': side_of(tested, root, 'fast5'), 'opponent': side_of(opponent, root,
                                                                                                'fast5')}}
        replay = run_pool('fast5', workers, _arena_chunk, [{**t, 'context': ctx5} for t in r3_tasks],
                          f'ls-{stage}-{label}-r3', threads_for_tests=threads, log=log)
        cli.check_games(replay, tasks, name, sig)
        keys = [t['key'] for t in r3_tasks]
        r3[label] = r3_compare([finished[k] for k in keys], replay, keys,
                               {'fast6': expected_worker('fast6', device), 'fast5': expected_worker('fast5', device)})
        raw = root / RUNS / stage / f'{label}_r3_fast5.jsonl.gz'
        r3[label]['raw'] = {'path': raw.relative_to(root).as_posix(),
                            'sha256': jsonl_gz_write(raw, sorted(replay, key=lambda g: g['key']))}
    r3_ok = all(r['verdict'] == 'PASS' for r in r3.values())
    block = judge_block(tables)
    rec = {**base, **stamp(sha, eid, guard.check()), 'played': True, 'tested': tested['identity'],
           'opponent': opponent['identity'], 'arms': arms, 'r3': r3, 'r3_ok': r3_ok, 'block': block,
           'verdict': decide(block, r3_ok=r3_ok)}
    p1.publish(root / record_path(stage), rec)
    log(f"[learn-scale] {stage}: {rec['verdict']} P {block['bounds']['P']}", flush=True)
    return rec


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def recompute_r3(root: Path, arm: dict, r3: dict, games: dict, tasks: list[dict], device: str) -> dict:
    """R3 of one suite from its raw fast5 replay file and the arena's game file (never the stored verdict)."""
    import h7r_eval as cli

    raw = root / r3['raw']['path']
    require(raw.is_file() and file_sha256(raw) == r3['raw']['sha256'], f'{raw}: the R3 raw file is missing or changed')
    replay = jsonl_gz_read(raw)
    r3_tasks = [t for t in tasks if t['pair'] < R3_PAIRS]
    cli.check_games(replay, tasks, arm['name'], arm['signature'])
    keys = [g.get('key') for g in replay]
    require(len(keys) == len(set(keys)), f"{arm['name']}: R3 replay games in the file twice")
    keys = [t['key'] for t in r3_tasks]
    return r3_compare([games[k] for k in keys if k in games], replay, keys,
                      {'fast6': expected_worker('fast6', device), 'fast5': expected_worker('fast5', device)})


def check_game_list(rows: list[dict], tasks: list[dict], worker: dict, what: str) -> dict:
    """The raw game list before it becomes a dict: every task's key exactly once, no other key, every game ended in
    a worker on ``worker``."""
    keys = [g.get('key') for g in rows]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    require(not dup, f'{what}: games in the file twice: {dup[:3]}')
    want = {t['key'] for t in tasks}
    require(set(keys) == want, f'{what}: missing {sorted(want - set(keys))[:3]}, extra {sorted(set(keys) - want)[:3]}')
    bad = [g['key'] for g in rows if g.get('worker_identity') != worker]
    require(not bad, f'{what}: games ended in a worker not on its runtime / budget: {bad[:3]}')
    return {g['key']: g for g in rows}


def recompute_arena(root: Path, rec: dict, c: dict | None = None) -> dict:
    """The arena's R3 results, block and verdict recomputed from the raw game files of the record (the suites,
    identities and signatures are checked against the contract and earlier records by ``verify_arena``)."""
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    tables, r3 = {}, {}
    for label, arm in rec['arms'].items():
        p = root / arm['jsonl']
        require(file_sha256(p) == arm['jsonl_sha256'], f'{p}: SHA changed')
        require(cli._sha_json(arm['identity']) == arm['signature'], f'{label}: the signature is not its identity')
        require(arm['identity']['tested']['identity'] == rec['tested']
                and arm['identity']['opponent']['identity'] == rec['opponent'], f'{label}: other models than recorded')
        suite = root / arm['suite']['path']
        require(suite.is_file() and file_sha256(suite) == arm['suite']['sha256'], f'{suite}: not the recorded suite')
        body = json.loads(suite.read_text(encoding='utf-8'))
        openings = op.pick(body, PAIRS, arm['seed'])
        tasks = arm_tasks(arm['name'], arm['seed'], openings)
        rows = read_jsonl(p)
        cli.check_games(rows, tasks, arm['name'], arm['signature'])
        games = check_game_list(rows, tasks, expected_worker('fast6', arm['identity']['device']), f'{label} fast6')
        tables[label] = ev.pair_table([games[t['key']] for t in tasks], openings)
        r3[label] = recompute_r3(root, arm, rec['r3'][label], games, tasks, arm['identity']['device'])
    r3_ok = all(r['verdict'] == 'PASS' for r in r3.values())
    block = judge_block(tables)
    return {'block': block, 'r3': r3, 'r3_ok': r3_ok, 'verdict': decide(block, r3_ok=r3_ok)}


def recert_plan(stage: str, workers: int | None = None) -> dict:
    """The passes an R1 / R2 record must hold, fixed by the contract, never read from the record: R1 fast5 and
    fast6 with 6 workers plus the 8-worker fast6 check; R2 fast5 and fast6 with prepare's worker count."""
    if stage == 'r1':
        n = max(WORKER_CHOICES)
        return {'fast5': DEFAULT_WORKERS, 'fast6': DEFAULT_WORKERS, f'fast6_w{n}': n}
    require(stage == 'r2' and workers in WORKER_CHOICES, f'{stage} with {workers} workers')
    return {'fast5': workers, 'fast6': workers}


def recompute_recert(root: Path, r: dict, stage: str, model: dict, device: str, git: dict,
                     workers: int | None = None) -> dict:
    """R1 / R2 from the raw file: its SHA, the model the contract or the train record names, the passes and worker
    counts of ``recert_plan``, the identities and derived seeds of every pass, the exact game set, then fast5 vs fast6
    (and the R1 worker check) compared again."""
    import h7c_selfplay as sp

    require(r.get('stage') == stage and r.get('model') == model, f'{stage}: re-certified another model')
    plan = recert_plan(stage, workers)
    require(r.get('workers') == plan, f"{stage}: passes / workers {r.get('workers')}, the contract fixes {plan}")
    extra_n = max(WORKER_CHOICES) if stage == 'r1' else None
    require((r.get('worker_check') or {}).get('workers') == extra_n,
            f'{stage}: the worker check is not the contract\'s ({extra_n})')
    raw = root / r['raw']['path']
    require(raw.is_file() and file_sha256(raw) == r['raw']['sha256'],
            f'{raw}: the {stage} raw file is missing or changed')
    rows = jsonl_gz_read(raw)
    names = list(plan)
    extra = r.get('worker_check')
    want_names = names
    passes = {n: [{k: v for k, v in row.items() if k != 'pass'} for row in rows if row.get('pass') == n]
              for n in names}
    require(sum(len(v) for v in passes.values()) == len(rows), f'{stage}: rows of an unknown pass')
    purpose = f'learn-scale-{stage}'
    identities = {n: selfplay_identity(seeds.RECERT_SEED, model, device, git, 'fast5' if n == 'fast5' else 'fast6',
                                       purpose) for n in names}
    require(as_json(identities) == as_json(r['identities']), f'{stage}: the recorded identities are not recomputed')
    for n, prows in passes.items():
        for row in prows:
            i = row.get('game_index')
            require(row.get('game_seed') == sp.game_seed(seeds.RECERT_SEED, CYCLE, i)
                    and row.get('opening_seed') == sp.opening_seed(seeds.RECERT_SEED, CYCLE, i),
                    f'{stage} {n}: game {i} was not played with its derived seeds')
    workers = {n: expected_worker('fast5' if n == 'fast5' else 'fast6', device) for n in names}
    want = list(seeds.RECERT_INDICES)
    out = compare_passes({k: passes[k] for k in ('fast5', 'fast6')}, identities, workers, 'game_index', want)
    if extra:
        n = want_names[2]
        out['worker_check'] = {'workers': extra['workers'],
                               **compare_passes({'fast6': passes['fast6'], n: passes[n]}, identities, workers,
                                                'game_index', want)}
    for k in ('verdict', 'failure', 'reasons', 'passes'):
        require(as_json(out[k]) == as_json(r[k]), f'{stage}: {k} does not recompute')
    if extra:
        require(as_json(out['worker_check']) == as_json(extra), f'{stage}: the worker check does not recompute')
    return out


def verify_prepare(root: Path, c: dict, rec: dict) -> None:
    champ = champion(c)
    require(rec.get('device') == DEVICE, f"prepare: R1 ran on {rec.get('device')!r}, the contract certifies {DEVICE}")
    r1 = recompute_recert(root, rec['r1'], 'r1', champ['identity'], DEVICE, rec['git'])
    ok = r1['verdict'] == 'PASS'
    require(rec['verdict'] == ('PASS' if ok else 'STOP_RUNTIME'), 'prepare: the verdict does not recompute')
    require(rec['passed_models'] == ([champ['identity']['value_checkpoint_sha256']] if ok else []),
            'prepare: the passed models do not recompute')
    require(rec['workers'] == choose_workers(rec['r1']), 'prepare: the worker choice does not recompute')


def verify_eval(root: Path, c: dict, eid: str, rec: dict) -> None:
    train_rec = committed_record(root, 'train', eid)
    prep_workers = committed_record(root, 'prepare', eid)['workers']

    def ident(n):
        t = train_rec['conditions'][str(n)]
        if t['verdict'] != 'CANDIDATE':
            return None
        return model_identity(c, {'value_checkpoint_sha256': t['candidate']['checkpoint_sha256'],
                                  'value_metadata_sha256': t['candidate']['metadata_sha256']})
    no_main = ident(10000) is None
    passed, failed = [], []
    for n in ARENA_CONDITIONS:
        r, m = rec['r2'][str(n)], ident(n)
        if m is None or no_main:
            require(r == {'verdict': 'NO_CANDIDATE' if m is None else 'SKIPPED_NO_10000'},
                    f'eval: condition {n} should not have been re-certified')
            continue
        out = recompute_recert(root, r, 'r2', m, DEVICE, rec['git'], workers=prep_workers)
        if out['verdict'] == 'PASS':
            passed.append(m['value_checkpoint_sha256'])
        else:
            failed.append(str(n))
    require(rec['passed_models'] == passed and rec['failed'] == failed
            and rec['verdict'] == ('STOP_RUNTIME' if failed else 'PASS'), 'eval: R2 does not recompute')


def verify_arena(root: Path, c: dict, eid: str, rec: dict, arena: str) -> None:
    train_rec = committed_record(root, 'train', eid)
    plan = arena_plan(arena, train_rec)
    if not plan['play']:
        require(rec['played'] is False and rec['verdict'] == plan['verdict'], f'arena-{arena}: plan does not recompute')
        return
    require(rec['played'] is True, f'arena-{arena}: should have been played')
    t = train_rec['conditions']
    cand = lambda n: model_identity(c, {'value_checkpoint_sha256': t[str(n)]['candidate']['checkpoint_sha256'],  # noqa: E731
                                        'value_metadata_sha256': t[str(n)]['candidate']['metadata_sha256']})
    want_opp = champion(c)['identity'] if plan['opponent'] == 'champion' else cand(1000)
    require(rec['tested'] == cand(plan['tested']) and rec['opponent'] == want_opp,
            f'arena-{arena}: not the planned models')
    passed = passed_models(root, eid, through='eval')
    require(rec['tested']['value_checkpoint_sha256'] in passed
            and rec['opponent']['value_checkpoint_sha256'] in passed, f'arena-{arena}: a model not R1 / R2-passed')
    require(set(rec['arms']) == set(seeds.ARENA_GAME_SEEDS[arena])
            and all(rec['arms'][lb]['seed'] == sd for lb, sd in seeds.ARENA_GAME_SEEDS[arena].items()),
            f'arena-{arena}: not the registered suites and seeds')
    suites_rec = committed_record(root, 'suites', eid)
    workers = committed_record(root, 'prepare', eid)['workers']
    tested = {'name': f"V{plan['tested']}", 'identity': rec['tested']}
    opponent = {'name': 'champion' if plan['opponent'] == 'champion' else 'V1000', 'identity': rec['opponent']}
    stage = f'arena-{arena}'
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        arm, meta = rec['arms'][label], suites_rec['suites'][label]
        require(arm['suite'] == meta and meta['path'] == suite_path(label),
                f'{stage} {label}: not the suite the committed suites record holds')
        want = arena_identity(eid, arena, label, meta, seed, tested, opponent, DEVICE, rec['git'], workers)
        require(as_json(arm['identity']) == as_json(want), f'{stage} {label}: the identity does not recompute')
        require(arm['name'] == f"{stage}_{label}_V{plan['tested']}_vs_{opponent['name']}_S400",
                f'{stage} {label}: not the planned arm')
    again = recompute_arena(root, rec, c)
    for label, r in again['r3'].items():
        for k in ('verdict', 'failure', 'reasons', 'passes'):
            require(as_json(r[k]) == as_json(rec['r3'][label][k]), f'arena-{arena} R3 {label}: {k} does not recompute')
    require(again['r3_ok'] == rec['r3_ok'] and as_json(again['block']) == rec['block']
            and again['verdict'] == rec['verdict'], f'arena-{arena}: R3, the block or the verdict does not recompute')


# --- judge -----------------------------------------------------------------------------------------------------------

def judge_of(main: dict, aux: dict, offline: dict) -> dict:
    curve = {n: (offline.get(str(n)) or {}).get('common_val') for n in CONDITIONS}
    return {'main': {'verdict': main['verdict'], 'P': main.get('block', {}).get('bounds', {}).get('P')},
            'aux': {'verdict': aux['verdict'], 'P': aux.get('block', {}).get('bounds', {}).get('P')},
            'offline_common_val': curve,
            'scope': 'development reading: STRONGER only names a candidate for an independent confirmation'}


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'judge')
    main, aux = committed_record(root, 'arena-main', eid), committed_record(root, 'arena-aux', eid)
    ev_rec = committed_record(root, 'eval', eid)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [record_path('eval'), record_path('arena-main'), record_path('arena-aux')])
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, guard.check()),
           **judge_of(main, aux, ev_rec['offline'])}
    p1.publish(root / record_path('judge'), rec)
    log(f"[learn-scale] judge: main {rec['main']['verdict']}, aux {rec['aux']['verdict']}", flush=True)
    return rec


# --- verify ----------------------------------------------------------------------------------------------------------

def check_stamp(c: dict, eid: str, rec: dict, stage: str, root: Path, contract_rel: str = CONTRACT) -> None:
    git = rec.get('git') or {}
    require(rec.get('format') == record_format(stage) and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{stage}: not a valid record from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{stage}: contract file SHA mismatch')
    then = json.loads(text)
    require(experiment_sha256(then) == eid and then['approved'].get(APPROVAL[stage]) is True,
            f'{stage}: {APPROVAL[stage]} was not approved at its commit')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(getattr(args, 'contract', None), root)
    crel = contract_path(getattr(args, 'contract', None), root).relative_to(root).as_posix()
    stage = args.stage
    rec = json.loads((root / record_path(stage)).read_text(encoding='utf-8'))
    check_stamp(c, eid, rec, stage, root, contract_rel=crel)
    if stage == 'prepare':
        verify_prepare(root, c, rec)
    elif stage == 'suites':
        check_suites_record(root, rec, c)
    elif stage == 'selfplay':
        require(rec['generator_git'] == rec['git'], 'selfplay: the generator commit is not the record commit')
        for r in rec['runs'].values():
            require(file_sha256(root / r['jsonl']) == r['jsonl_sha256'], f"{r['jsonl']} changed")
    elif stage == 'train':
        check_val_digests({n: {'learn_scale': {'val_digests': t['val_digests']}} for n, t in rec['conditions'].items()})
        require(all(all(v == 0 for v in t['union_masking'].values()) for t in rec['conditions'].values()),
                'train: the trainer dropped val rows')
    elif stage == 'eval':
        verify_eval(root, c, eid, rec)
    elif stage in ('arena-main', 'arena-aux'):
        verify_arena(root, c, eid, rec, stage.split('-')[1])
    elif stage == 'judge':
        main, aux = committed_record(root, 'arena-main', eid), committed_record(root, 'arena-aux', eid)
        want = judge_of(main, aux, committed_record(root, 'eval', eid)['offline'])
        require(json.loads(json.dumps(want)) == {k: rec[k] for k in want}, 'judge: does not recompute')
    return {'stage': stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare, 'suites': suites_stage, 'selfplay': selfplay_stage, 'labels': labels_stage,
               'split': split_stage, 'cache': cache_stage, 'train': train_stage, 'eval': eval_stage,
               'arena-main': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='main'),
               'arena-aux': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='aux'),
               'judge': judge_stage}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument('--contract', default=None)
        p.add_argument('--log-name', default=None)
        p.add_argument('--device', default=DEVICE)
        p.add_argument('--workers', type=int, default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args(argv)
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(body)}), flush=True)
        return
    out = verify(args) if args.cmd == 'verify' else STAGE_FUNCS[args.cmd](args, ROOT)
    print(json.dumps({k: out.get(k) for k in ('verdict', 'exit_code', 'log_name') if k in out} or
                     {'stage': args.cmd, 'published': record_path(args.cmd)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
