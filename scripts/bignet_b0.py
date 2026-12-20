"""BIGNET-B0-1: do bigger trunks predict RenjuNet moves clearly better than H3 under the same supervised recipe?

Contract draft: ``docs/h7r/v9/BIGNET-B0-1-draft.md`` (v3; every section 9 decision approved 2026-12-21). Policy-only
supervised training of 96x6 (n1), 128x6 (n2) and 128x10 (n3), plus a 64x4 seed baseline (n0b, descriptive), on the
H3 cache with the H3 recipe; offline val / probe / test evaluation only. No engine, no self-play, no factory.

Training uses ``hybrid.h3_train.Trainer`` (pinned, never edited) through a subclass that changes two things only
(draft section 3.3): ``resume`` reads the snapshot on the CPU (``Trainer.resume`` maps the CPU RNG states to CUDA),
cleans log lines and eval checkpoints written after the snapshot, and ``_validate`` also keeps the model of every
evaluation under ``evals/``. The training loop, sample order, augmentation, LR schedule and val selection are H3's.

Stages (each requires the earlier committed records; approvals: prepare, smoke, train, extend, test):
    prepare      contract, sources, seeds, the cache manifest and the train / val / test tensor SHA-256 against the
                 H3 records, the H3 reference values, an empty runs folder
    smoke        300 steps per candidate on the 10-epoch schedule: batch 1,024, else 512, else NOT_MEASURED; rates,
                 peak memory, time estimate; the deterministic CUDA resume test (A / A' / B) on n0b and the largest
                 measured judged candidate. A failed resume test only forbids resuming
    train-<c>    10 epochs into runs/.../<c>/e10 (n0b, n1, n2, n3); probes on the selected weights
    select       bands (draft section 6.1), convergence windows, the automatic finalists, the extension list
    extend-<c>   a fresh 15-epoch run into .../<c>/e15, only for candidates the select record lists
    choose       the user's seat choice (draft section 6.2); required before test when an extension rose a band or
                 an automatic finalist trained at batch 512
    test         the finalists (at most two) on the test split once
    judge        the main verdict (10-epoch results only) and the extension side verdicts (draft section 6.4)
    verify       re-check a published record (``--records-only`` skips the checks that need runs/ and the cache)

    python scripts/bignet_b0.py write-contract      # after the Codex code review; approvals all false
    bash scripts/bignet_b0_run.sh                   # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter, strftime

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402

FORMAT = 'v9-bignet-b0-contract-v1'
CONTRACT_ID = 'BIGNET-B0-1'
D = 'docs/h7r/v9/BIGNET-B0-1'
CONTRACT = f'{D}/bignet-b0-contract.json'
DRAFT = 'docs/h7r/v9/BIGNET-B0-1-draft.md'
PLAN = 'docs/h7r/v9/V9-BIGNET-PLAN.md'
TASK = 'docs/agents/tasks/T-019-bignet-b0.md'
RUNS = 'runs/h7r/BIGNET-B0-1'
RECIPE = 'configs/hybrid/h3_policy_64x4.yaml'
PROBES = 'tests/fixtures/stage7_probes_v1.json'
H3 = {'best': 'docs/mcts-v8-results/h3_best.json', 'gate': 'docs/mcts-v8-results/h3_gate.json',
      'metrics': 'docs/mcts-v8-results/h3_metrics.jsonl', 'cache_report': 'docs/mcts-v8-results/h3_cache_report.json'}
DEVICE = 'cuda'
DEVICES = (DEVICE,)            # tests add 'cpu'
SPLITS = ('train', 'val', 'test')

H3_SEED = 20261003
N0B_SEED = 20261290            # registered here (draft section 2.1); seed + 1 is its augmentation stream
CANDIDATES = {
    'n0b': {'channels': 64, 'blocks': 4, 'seed': N0B_SEED},
    'n1': {'channels': 96, 'blocks': 6, 'seed': H3_SEED},
    'n2': {'channels': 128, 'blocks': 6, 'seed': H3_SEED},
    'n3': {'channels': 128, 'blocks': 10, 'seed': H3_SEED},
}
JUDGED = ('n1', 'n2', 'n3')    # ascending compute
TRAIN_STATES = 3_178_091
BATCH = {
    1024: {'batch_size': 1024, 'learning_rate': 0.002, 'warmup_steps': 1000, 'eval_every': 3000,
           'checkpoint_every': 1000, 'log_every': 100, 'window_start': 27000},
    512: {'batch_size': 512, 'learning_rate': 0.001, 'warmup_steps': 2000, 'eval_every': 6000,
          'checkpoint_every': 2000, 'log_every': 200, 'window_start': 54000},
}
EPOCHS = {'e10': 10, 'e15': 15}
GO, MARGINAL = Fraction(2, 100), Fraction(1, 100)
UNCONVERGED = Fraction(3, 1000)
TEST_MIN = Fraction(1, 100)
BANDS = ('STOP', 'MARGINAL', 'GO')
TACTICAL_KINDS = ('must_block', 'immediate_win', 'vcf')
SMOKE_STEPS = 300
RESUME = {'steps': 300, 'restart': 150, 'log_every': 50, 'eval_every': 150, 'checkpoint_every': 150,
          'outputs': 256, 'cublas': ':4096:8', 'candidates': ('n0b', 'n3')}

STAGES = ('prepare', 'smoke', 'train-n0b', 'train-n1', 'train-n2', 'train-n3', 'select', 'extend-n1', 'extend-n2',
          'extend-n3', 'choose', 'test', 'judge')
APPROVALS = ('prepare', 'smoke', 'train', 'extend', 'test')
APPROVAL = {'prepare': 'prepare', 'smoke': 'smoke', **{f'train-{c}': 'train' for c in CANDIDATES}, 'select': 'train',
            **{f'extend-{c}': 'extend' for c in JUDGED}, 'choose': 'train', 'test': 'test', 'judge': 'test'}
CHAIN = ('prepare', 'smoke')   # a STOP_* here stops every later stage
SOURCES = (
    'scripts/bignet_b0.py',
    'src/hybrid/h3_train.py',
    'src/hybrid/h3_cache.py',
    'src/model/network.py',
    'src/model/config.py',
    'src/model/checkpoint.py',
    'src/model/symmetry.py',
    'src/training/probes.py',
    'scripts/h7r_p1.py',
    RECIPE,
    PROBES,
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'data', 'reference', 'recipe',
        'candidates', 'smoke', 'rules', 'seeds', 'stages', 'output', 'sources', 'scope'}
MAIN_VERDICTS = ('GO', 'MARGINAL', 'NO_PRIMARY_SELECTION', 'STOP', 'NOT_MEASURED', 'STOP_RUNTIME')


# --- small helpers ---------------------------------------------------------------------------------------------------
def as_json(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def read_json(root: Path, rel: str) -> dict:
    return json.loads((Path(root) / rel).read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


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
    return f'v9-bignet-b0-{stage}-v1'


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def committed_record(root: Path, stage: str, eid: str) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: the {stage} record is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {stage} record is of another experiment')
    return rec


def record_if_committed(root: Path, stage: str, eid: str) -> dict | None:
    path = Path(root) / record_path(stage)
    return committed_record(root, stage, eid) if path.is_file() and committed(path, root) else None


def compute(cand: str) -> Fraction:
    """Trunk compute relative to 64x4 (channels^2 x blocks)."""
    x = CANDIDATES[cand]
    return Fraction(x['channels'] ** 2 * x['blocks'], 64 ** 2 * 4)


def hits(top1: float, states: int) -> int:
    """The integer count behind a recorded rate (``evaluate`` divides an integer by ``states``)."""
    n = round(top1 * states)
    require(abs(n / states - top1) < 1e-12, f'{top1} is not a count over {states} states')
    return n


def frac(entry: dict) -> Fraction:
    return Fraction(entry['hits'], entry['states'])


def pp(x: Fraction) -> float:
    return float(x * 100)


# --- the recipe ------------------------------------------------------------------------------------------------------
def recipe(root: Path) -> dict:
    import yaml
    return yaml.safe_load((Path(root) / RECIPE).read_text(encoding='utf-8'))


def steps_per_epoch(batch: int) -> int:
    return TRAIN_STATES // BATCH[batch]['batch_size']


def total_steps(batch: int, epochs: int) -> int:
    return int(epochs * steps_per_epoch(batch))


def eval_steps(batch: int, epochs: int) -> list[int]:
    """The steps ``Trainer.train`` validates at: every ``eval_every`` and the last step."""
    total, every = total_steps(batch, epochs), BATCH[batch]['eval_every']
    out = list(range(every, total + 1, every))
    return out if out and out[-1] == total else out + [total]


def eval_count(batch: int, epochs: int) -> int:
    return math.ceil(total_steps(batch, epochs) / BATCH[batch]['eval_every'])


def window(batch: int) -> tuple[int, int]:
    return BATCH[batch]['window_start'], total_steps(batch, EPOCHS['e10'])


def batch_table() -> dict:
    return {str(b): {**BATCH[b], 'steps_per_epoch': steps_per_epoch(b),
                     'total_steps': {e: total_steps(b, n) for e, n in EPOCHS.items()},
                     'eval_count': {e: eval_count(b, n) for e, n in EPOCHS.items()},
                     'window': list(window(b))} for b in BATCH}


def make_config(root: Path, cand: str, batch: int, epochs: int, out: Path, device: str, overrides: dict | None = None):
    from hybrid.h3_train import H3Config

    base = recipe(root)
    b = {k: v for k, v in BATCH[batch].items() if k != 'window_start'}
    x = CANDIDATES[cand]
    return H3Config.from_dict({**base, 'cache_dir': str(Path(root) / base['cache_dir']), 'out_dir': str(out),
                               'device': device, 'channels': x['channels'], 'blocks': x['blocks'], 'seed': x['seed'],
                               **b, 'epochs': epochs, **(overrides or {})})


# --- H3 reference and data identity ----------------------------------------------------------------------------------
def h3_reference(root: Path) -> dict:
    """H3 baselines read from its committed records: val top-1 of best.pt, test top-1 and probe hits from the gate,
    the val top-1 at the convergence window steps."""
    root = Path(root)
    best, gate = read_json(root, H3['best']), read_json(root, H3['gate'])
    metrics = {m['step']: m['val'] for m in read_jsonl(root / H3['metrics'])}
    start, end = window(1024)
    require(best['step'] == end and {start, end} <= set(metrics), 'H3 records: not the 10-epoch batch-1,024 run')
    val, test = best['val'], gate['test']
    summary = gate['probes']['summary']
    probes = {}
    for k in TACTICAL_KINDS:
        n = summary[k]['probes']
        probes[k] = {'hits': hits(summary[k]['top1'], n), 'probes': n}
    require(gate['probes']['sha256'] == file_sha256(root / PROBES), 'H3 gate: another probe file')
    w = {s: {'hits': hits(metrics[s]['top1'], metrics[s]['states']), 'states': metrics[s]['states']}
         for s in (start, end)}
    return {'val': {'hits': hits(val['top1'], val['states']), 'states': val['states'], 'top1': val['top1']},
            'test': {'hits': hits(test['top1'], test['states']), 'states': test['states'], 'top1': test['top1']},
            'probes': probes,
            'window': {'start': start, 'end': end,
                       'delta_pp': pp(frac(w[end]) - frac(w[start]))},
            'config': best['config']}


def data_identity(root: Path) -> dict:
    root = Path(root)
    report, best = read_json(root, H3['cache_report']), read_json(root, H3['best'])
    splits = {s: {'states': report['splits'][s]['states'], 'sha256': report['splits'][s]['sha256']} for s in SPLITS}
    require({s: v['sha256'] for s, v in splits.items()} == best['cache_sha256']
            and report['h2_output_sha256'] == best['h2_output_sha256'], 'H3 records: cache report and best.json differ')
    require(splits['train']['states'] == TRAIN_STATES, 'H3 cache report: train states')
    return {'cache_dir': recipe(root)['cache_dir'], 'format': report['format'],
            'h2_output_sha256': report['h2_output_sha256'], 'rules_sha256': report['rules_sha256'],
            'encoder_version': report['encoder_version'], 'action_index_version': report['action_index_version'],
            'splits': splits, 'probes': {'path': PROBES, 'sha256': file_sha256(root / PROBES)}}


def check_cache(root: Path, c: dict, splits=SPLITS) -> dict:
    """The cache manifest equals the contract's data identity and each split's tensors hash to it
    (``load_cache(verify_hash=True)``, draft section 3.4)."""
    from hybrid.h3_cache import load_cache, tensor_sha256

    data = c['data']
    cache = Path(root) / data['cache_dir']
    manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    for k in ('format', 'h2_output_sha256', 'rules_sha256', 'encoder_version', 'action_index_version'):
        require(manifest.get(k) == data[k], f'cache manifest {k} differs from the contract')
    out = {}
    for s in splits:
        require({k: manifest['splits'][s][k] for k in ('states', 'sha256')} == data['splits'][s],
                f'cache manifest: {s} differs from the contract')
        tensors, _ = load_cache(cache, s, verify_hash=True)
        require(int(tensors['target'].shape[0]) == data['splits'][s]['states'], f'{s}: state count')
        out[s] = {'states': int(tensors['target'].shape[0]), 'sha256': tensor_sha256(tensors)}
        del tensors
    return out


# --- seeds -----------------------------------------------------------------------------------------------------------
def own_seeds() -> set[int]:
    return {N0B_SEED, N0B_SEED + 1}


def seed_conflicts(root: Path | None = None) -> dict[str, list]:
    """The n0b seed and its augmentation stream against every registry and (with ``root``) every committed JSON
    record outside this contract's folder (any key containing ``seed``)."""
    from hybrid import h7r_seeds as v2
    from hybrid import h7r_suite_seeds_dev2 as dev2
    from hybrid import h7r_suite_seeds_s400 as s400
    from hybrid import h7r_suite_seeds_v9 as v9
    from hybrid import h7r_suite_seeds_v9c as v9c
    from hybrid import h7r_v9_stage1_seeds as stage1
    from hybrid import learn_scale_seeds as ls
    from hybrid import value_head_confirm_seeds as vhc
    from hybrid import value_head_seeds as vh
    from hybrid.h6_labels import RESERVED_SEEDS

    mine = own_seeds() | {N0B_SEED * 1000 + e for e in range(EPOCHS['e15'] + 1)}
    known = (set(v2.ARENA_SEEDS) | set(v2.TRAINING_RUN_SEEDS) | set(RESERVED_SEEDS) | set(v2.SUITE_SEEDS)
             | set(dev2.SUITE_SEEDS) | set(s400.SUITE_SEEDS) | set(s400.E1_SOURCE_SEEDS) | set(stage1.SEEDS)
             | {stage1.P2A_REPLAY_SEED, v2.MEASURE_SEED, v2.S1_PROBE_BASE_SEED, H3_SEED, H3_SEED + 1}
             | v9.own_seeds() | set(v9.ARENA_GAME_SEEDS.values()) | v9c.all_seeds() | ls.all_seeds() | vh.all_seeds()
             | vhc.all_seeds())
    out = {'registries': sorted(mine & known)}
    if root is not None:
        from hybrid.h7r_suite_seeds_v9c import seed_values

        files = subprocess.run(['git', 'ls-files', '-z', '--', '*.json'], cwd=root, check=True,
                               capture_output=True).stdout.decode('utf-8').split('\0')
        hit = set()
        for rel in files:
            if not rel or rel.startswith(D + '/'):
                continue
            try:
                body = json.loads((Path(root) / rel).read_text(encoding='utf-8'))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f'{rel}: unreadable committed JSON ({exc}); the seed check never skips it') from exc
            hit |= seed_values(body) & own_seeds()
        out['committed_json'] = sorted(hit)
    return out


# --- the contract ----------------------------------------------------------------------------------------------------
def contract_body(root=ROOT) -> dict:
    root = Path(root)
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'V9-BIGNET-PLAN B0-s / B0: policy-only RenjuNet supervised training of bigger trunks (96x6, 128x6, '
                   '128x10) with the H3 data and recipe; offline val / probe / test reading only. Never a model '
                   'adoption, never an engine path',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'plan': PLAN, 'task': TASK,
                  'approval': 'user 2026-12-21: all five section 9 decisions as recommended'},
        'basis': {k: {'path': p, 'sha256': file_sha256(root / p)} for k, p in {**H3, 'plan': PLAN}.items()},
        'data': data_identity(root),
        'reference': h3_reference(root),
        'recipe': {'file': RECIPE, 'base': recipe(root), 'train_states': TRAIN_STATES, 'epochs': EPOCHS,
                   'changed': 'channels, blocks, seed (n0b only), out_dir, the batch row below; epochs 15 for an '
                              'extension; the smoke resume test alone uses its own log / eval / checkpoint intervals',
                   'batch': batch_table(), 'determinism': 'training sets no determinism flag (as H3)',
                   'trainer': 'hybrid.h3_train.Trainer subclass: CPU-mapped resume with log / eval cleanup, eval '
                              'checkpoints kept; loop, order, augmentation, schedule and selection unchanged'},
        'candidates': {c: {**x, 'compute': str(compute(c)), 'judged': c in JUDGED} for c, x in CANDIDATES.items()},
        'smoke': {'steps': SMOKE_STEPS, 'batches': [1024, 512], 'resume_test': RESUME,
                  'resume_candidates': 'n0b and n3, both required: either not measured or failing forbids resume',
                  'resume_pass': 'A = A2 and B = A, bit for bit (weights and BN buffers, optimizer state, scheduler, '
                                 'LR of every step, train / val log lines without rates, RNG states, policy outputs '
                                 'on the first 256 val states); otherwise no resume in training'},
        'rules': {'go_pp': pp(GO), 'marginal_pp': pp(MARGINAL), 'unconverged_pp': pp(UNCONVERGED),
                  'test_min_pp': pp(TEST_MIN),
                  'tactical_min': {k: v['hits'] for k, v in h3_reference(root)['probes'].items()},
                  'table': [
                      ('band: delta = val top-1 - H3 val top-1; GO >= 2.0pp, MARGINAL >= 1.0pp, else STOP; a probe '
                       'count below H3 makes STOP'),
                      'unconverged: val top-1 gain over the window >= 0.30pp; a fresh 15-epoch run (extension)',
                      'extension: EXT_GO / EXT_MARGINAL / EXT_STOP, never the main band; a band rise is only marked',
                      'automatic finalists: the smallest 10-epoch GO; also the best GO when >= 1.0pp above it',
                      ('choose before test when an extension rose a band or an automatic finalist trained at 512: '
                       'one seat stays a 10-epoch candidate; extensions fill the free seat or replace the second; a '
                       'removed 512 candidate passes its seat to the next GO; at most two finalists'),
                      'test: test top-1 - H3 test top-1 < 1.0pp lowers one band; no re-picking',
                      ('main verdict: GO if a tested 10-epoch finalist stays GO; NO_PRIMARY_SELECTION when choose '
                       'removed every 10-epoch GO; MARGINAL when a 10-epoch finalist was lowered or a measured '
                       'candidate is MARGINAL; STOP otherwise; NOT_MEASURED / STOP_RUNTIME when no judged candidate '
                       'trained')]},
        'seeds': {'n0b': N0B_SEED, 'h3': H3_SEED, 'augmentation': 'seed + 1', 'order': 'seed * 1000 + epoch'},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS, 'models': f'{RUNS}/<candidate>/e10 | e15'},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in SOURCES],
        'scope': 'offline development measurement: no model enters any engine path; RenjuNet-derived files stay '
                 'under runs/',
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


def check_not_stopped(root: Path, stage: str) -> None:
    for s in CHAIN:
        if s == stage:
            return
        path = Path(root) / record_path(s)
        if path.is_file():
            verdict = str(json.loads(path.read_text(encoding='utf-8')).get('verdict') or '')
            require(not verdict.startswith('STOP_'), f'{s} recorded {verdict}: the experiment stopped there')


def begin(args, root: Path, stage: str) -> tuple[dict, str, str]:
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    out = Path(root) / record_path(stage)
    require(not out.exists(), f'{out} exists: never overwritten')
    check_not_stopped(root, stage)
    verify_prior(root, c, eid, stage, contract_rel(args, root), files=True)
    return c, sha, eid


def check_device(args) -> str:
    device = getattr(args, 'device', DEVICE)
    require(device in DEVICES, f'{device}: the training stages run on {DEVICE}')
    if device == 'cuda':
        import torch
        require(torch.cuda.is_available(), 'CUDA is not available')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None, 'CUBLAS_WORKSPACE_CONFIG is set: training keeps '
                                                                   "H3's conditions (only the resume test sets it)")
    return device


def guard(root: Path, args, c: dict) -> Guard:
    return Guard(root, contract_path(getattr(args, 'contract', None), root), c, [DRAFT, PLAN, *H3.values()])


# --- the trainer subclass --------------------------------------------------------------------------------------------
_TRAINER = None


def trainer_class():
    """``Trainer`` with the CPU-mapped resume and the kept eval checkpoints (draft section 3.3)."""
    global _TRAINER
    if _TRAINER is not None:
        return _TRAINER
    import torch

    from hybrid.h3_train import SNAPSHOT_FORMAT, Trainer
    from model.checkpoint import save_checkpoint

    class B0Trainer(Trainer):
        def resume(self, path: Path) -> dict:
            snap = torch.load(path, map_location='cpu', weights_only=False)
            require(snap.get('format') == SNAPSHOT_FORMAT, 'not an H3 training snapshot')
            cache = {k: v['sha256'] for k, v in self.manifest['splits'].items()}
            require(snap['h2_output_sha256'] == self.manifest['h2_output_sha256'] and snap['cache_sha256'] == cache,
                    'snapshot was trained on a different cache')
            critical = ('seed', 'channels', 'blocks', 'batch_size', 'epochs', 'max_steps', 'learning_rate',
                        'weight_decay', 'warmup_steps', 'min_lr_ratio', 'augment_d4')
            changed = [k for k in critical if snap['config'][k] != getattr(self.cfg, k)]
            require(not changed, f'training-critical config changed since the snapshot: {changed}')
            self.model.load_state_dict(snap['model'])
            self.optimizer.load_state_dict(snap['optimizer'])
            self.scheduler.load_state_dict(snap['scheduler'])
            self.augment_rng.set_state(snap['augment_rng'])
            torch.set_rng_state(snap['torch_rng'])
            self.step, self.best = snap['step'], snap['best']
            return clean_after_snapshot(self.out, self.cfg, self.manifest, self.step, self.best)

        def _validate(self) -> dict:
            metrics = super()._validate()
            (self.out / 'evals').mkdir(exist_ok=True)
            save_checkpoint(self.out / 'evals' / f'step-{self.step}.pt', self.model)
            return metrics

    _TRAINER = B0Trainer
    return B0Trainer


def eval_file_step(path: Path) -> int | None:
    m = re.fullmatch(r'step-(\d+)\.pt', path.name)
    return int(m.group(1)) if m else None


def clean_after_snapshot(out: Path, cfg, manifest: dict, step: int, best: dict | None) -> dict:
    """Undo what the interrupted process wrote after its last snapshot: log lines with a later step and later eval
    checkpoints move to ``discarded-<time>/``; ``best.pt`` / ``best.json`` go back to the snapshot's best."""
    from hybrid.h3_train import _metadata

    out = Path(out)
    trash = aside(out / 'x', 'discarded')
    moved = {'lines': {}, 'evals': [], 'best_restored': False}
    for name in ('train.jsonl', 'metrics.jsonl'):
        path = out / name
        if not path.is_file():
            continue
        lines = [x for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
        keep, drop = [], []
        for x in lines:
            try:
                (keep if json.loads(x)['step'] <= step else drop).append(x)
            except (ValueError, KeyError, TypeError):   # a line cut off by the interruption: always after it
                drop.append(x)
        if drop:
            trash.mkdir(exist_ok=True)
            (trash / name).write_text('\n'.join(drop) + '\n', encoding='utf-8')
            tmp = path.with_name(name + '.tmp')
            tmp.write_text(''.join(x + '\n' for x in keep), encoding='utf-8')
            tmp.replace(path)
        moved['lines'][name] = len(drop)
    evals = out / 'evals'
    if evals.is_dir():
        for f in sorted(evals.iterdir()):
            n = eval_file_step(f)
            if n is not None and n > step:
                trash.mkdir(exist_ok=True)
                shutil.move(str(f), str(trash / f.name))
                moved['evals'].append(n)
    # best.pt / best.json always come back from the snapshot's best and its eval checkpoint: an interruption
    # between the two writes can leave a new best.pt beside an old best.json
    want_step = best['step'] if best else None
    meta = json.dumps(_metadata(cfg, manifest, want_step, best['metrics']), indent=1) if best else None
    same = (best is not None and (out / 'best.json').is_file() and (out / 'best.pt').is_file()
            and (out / 'best.json').read_text(encoding='utf-8') == meta
            and same_state(out / 'best.pt', evals / f'step-{want_step}.pt'))
    if not same and (best is not None or (out / 'best.pt').exists() or (out / 'best.json').exists()):
        trash.mkdir(exist_ok=True)
        for name in ('best.pt', 'best.json'):
            if (out / name).exists():
                shutil.move(str(out / name), str(trash / name))
        if best:
            shutil.copyfile(evals / f'step-{want_step}.pt', out / 'best.pt')
            (out / 'best.json').write_text(meta, encoding='utf-8')
        moved['best_restored'] = True
    return {'snapshot_step': step, **moved, 'discarded_dir': trash.name if trash.exists() else None}


def same_state(a: Path, b: Path) -> bool:
    import torch

    try:
        x = torch.load(a, map_location='cpu', weights_only=True)['model_state']
        y = torch.load(b, map_location='cpu', weights_only=True)['model_state']
    except Exception:   # noqa: BLE001 - a cut-off file is simply not the same
        return False
    return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


def make_trainer(cfg, log=print):
    return trainer_class()(cfg, log=log)


def progress_log(trainer_ref: dict, label: str):
    """Trainer log lines pass through (they carry step / total and samples/s); a progress line with percent,
    elapsed and ETA follows at most once a minute (AGENTS.md section 1)."""
    from hybrid.progress import Progress

    state = {'p': None, 'last': 0}

    def log(msg, **_):
        print(msg, flush=True)
        t = trainer_ref.get('t')
        if t is None:
            return
        if state['p'] is None:
            state['p'] = Progress(label, t.total_steps - t.step, 'steps', log=print)
            state['last'] = t.step
        state['p'].update(t.step - state['last'])
        state['last'] = t.step
    return log


# --- run directories -------------------------------------------------------------------------------------------------
def run_dir(root: Path, cand: str, ep: str) -> Path:
    return Path(root) / RUNS / cand / ep


def append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(event, sort_keys=True) + '\n')


def aside(path: Path, prefix: str) -> Path:
    """A new sibling name ``<prefix>-<time>[-n]`` that does not exist yet (two moves within a second stay apart)."""
    stem = path.parent / f'{prefix}-{strftime("%Y%m%d-%H%M%S")}'
    dest, n = stem, 1
    while dest.exists():
        dest, n = stem.with_name(f'{stem.name}-{n}'), n + 1
    return dest


def prepare_run_dir(out: Path, resume_ok: bool, log=print) -> Path | None:
    """The snapshot to resume from, or None for a fresh run. Without a PASS resume test, or without a snapshot,
    anything an earlier process left moves to ``aborted-<name>-<time>/`` (draft section 3.3)."""
    events = out.parent / 'events.jsonl'
    if not out.exists() or not any(out.iterdir()):
        return None
    snap = out / 'snapshot.pt'
    if resume_ok and snap.is_file():
        return snap
    dest = aside(out, f'aborted-{out.name}')
    shutil.move(str(out), str(dest))
    append_event(events, {'event': 'aborted', 'run': out.name, 'moved_to': dest.name, 'resume_ok': resume_ok,
                          'had_snapshot': (dest / 'snapshot.pt').is_file(), 'time': strftime('%F %T')})
    log(f'[bignet-b0] {out.name}: earlier output moved to {dest.name} (fresh start)', flush=True)
    return None


# --- probes and run summaries ----------------------------------------------------------------------------------------
def probe_counts(model) -> dict:
    """Raw masked policy on the stage-7 probes (CPU, no search). forced_loss is a value kind: not read."""
    from training.probes import evaluate_probes, load_probe_set

    probes, sha = load_probe_set(ROOT / PROBES)
    result = evaluate_probes(model.to('cpu'), probes)
    out = {}
    for k in TACTICAL_KINDS:
        rows = [r for r in result['rows'] if r['kind'] == k]
        out[k] = {'hits': sum(bool(r['top1']) for r in rows), 'probes': len(rows)}
    out['avoid'] = result['summary'].get('avoid')
    summary = {k: result['summary'][k] for k in (*TACTICAL_KINDS, 'avoid') if k in result['summary']}
    return {'file_sha256': sha, 'counts': out, 'summary': summary}


def tactical_ok(c: dict, counts: dict) -> bool:
    return all(counts[k]['hits'] >= c['rules']['tactical_min'][k] for k in TACTICAL_KINDS)


def state_digest(state: dict) -> dict:
    from hybrid.h3_cache import tensor_bytes

    return {k: hashlib.sha256(tensor_bytes(v.detach())).hexdigest() for k, v in state.items()}


def load_model(path: Path, cand: str):
    from model.checkpoint import load_checkpoint
    from model.config import ModelConfig

    x = CANDIDATES[cand]
    return load_checkpoint(path, ModelConfig(channels=x['channels'], blocks=x['blocks']), device='cpu')


def run_summary(c: dict, out: Path, cand: str, batch: int, ep: str, *, probes: bool = True) -> dict:
    """Everything the train / extend record states about a finished run, recomputed from its folder: the eval
    steps, the selected step (Trainer's rule), best.pt = the eval checkpoint of that step, the window, the probes."""
    import torch

    epochs = EPOCHS[ep]
    metrics = read_jsonl(out / 'metrics.jsonl')
    steps = [m['step'] for m in metrics]
    require(steps == eval_steps(batch, epochs), f'{out}: eval steps {steps[:3]}... differ from the schedule')
    best = None
    for m in metrics:
        key = (m['val']['top1'], -m['val']['ce'])
        if best is None or key > best[0]:
            best = (key, m)
    bm = best[1]
    meta = json.loads((out / 'best.json').read_text(encoding='utf-8'))
    require(meta['step'] == bm['step'] and meta['value_trained'] is False, f'{out}: best.json is not the selected step')
    evals = {eval_file_step(f): f for f in (out / 'evals').iterdir() if eval_file_step(f) is not None}
    require(sorted(evals) == steps, f'{out}: eval checkpoints differ from the eval steps')
    a = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)['model_state']
    require(same_state(out / 'best.pt', evals[bm['step']]), f'{out}: best.pt is not its eval model')
    require((out / 'last.pt').is_file(), f'{out}: last.pt missing (training did not finish)')
    by_step = {m['step']: m['val'] for m in metrics}

    def at(x: int) -> Fraction:
        return Fraction(hits(by_step[x]['top1'], by_step[x]['states']), by_step[x]['states'])
    val = bm['val']
    rec = {'batch': batch, 'epochs': epochs, 'total_steps': total_steps(batch, epochs),
           'evals': [{'step': m['step'], 'hits': hits(m['val']['top1'], m['val']['states']),
                      'states': m['val']['states'], 'top1': m['val']['top1'], 'ce': m['val']['ce']} for m in metrics],
           'best': {'step': bm['step'], 'hits': hits(val['top1'], val['states']), 'states': val['states'],
                    'top1': val['top1'], 'top3': val['top3'], 'top5': val['top5'], 'ce': val['ce'],
                    'top1_by_ply': val['top1_by_ply']},
           'files': {'metrics.jsonl': file_sha256(out / 'metrics.jsonl'),
                     'train.jsonl': file_sha256(out / 'train.jsonl'),
                     'best.pt': file_sha256(out / 'best.pt'), 'last.pt': file_sha256(out / 'last.pt'),
                     'best_state': hashlib.sha256(json.dumps(state_digest(a), sort_keys=True).encode()).hexdigest()}}
    train_log = {r['step']: r for r in read_jsonl(out / 'train.jsonl')}
    if ep == 'e10':
        s, e = window(batch)
        gain = at(e) - at(s)
        rec['window'] = {'start': s, 'end': e, 'top1': [by_step[s]['top1'], by_step[e]['top1']], 'gain_pp': pp(gain),
                         'unconverged': gain >= UNCONVERGED,
                         'val_ce': [by_step[s]['ce'], by_step[e]['ce']],
                         'train_loss': [train_log.get(s, {}).get('loss'), train_log.get(e, {}).get('loss')]}
    else:
        s, e = steps[-2], steps[-1]
        rec['last_two_evals'] = {'steps': [s, e], 'gain_pp': pp(at(e) - at(s))}
    if probes:
        rec['probes'] = probe_counts(load_model(out / 'best.pt', cand))
        rec['tactical_ok'] = tactical_ok(c, rec['probes']['counts'])
    return rec


def band(c: dict, entry: dict, ok: bool) -> tuple[str, float]:
    ref = c['reference']['val']
    delta = Fraction(entry['hits'], entry['states']) - Fraction(ref['hits'], ref['states'])
    if not ok:
        return 'STOP', pp(delta)
    return ('GO' if delta >= GO else 'MARGINAL' if delta >= MARGINAL else 'STOP'), pp(delta)


# --- prepare ---------------------------------------------------------------------------------------------------------
def prepare(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'prepare')
    device = check_device(args)
    g = guard(root, args, c)
    bad = {k: v for k, v in seed_conflicts(root).items() if v}
    require(not bad, f'seed conflicts: {bad}')
    rpath = root / RUNS
    left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                  if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
    require(not left, f'{RUNS} is not empty: {left[:5]}')
    env = environment(device)
    try:
        data = check_cache(root, c)
        verdict, reason = 'PASS', None
    except (ValueError, OSError) as exc:
        data, verdict, reason = None, 'STOP_RUNTIME', f'data identity: {exc}'
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), **stamp(sha, eid, g.check()),
           'verdict': verdict, 'reason': reason, 'device': device, 'environment': env, 'data': data,
           'reference': c['reference']}
    p1.publish(root / record_path('prepare'), rec)
    log(f'[bignet-b0] prepare {verdict}' + (f': {reason}' if reason else ''), flush=True)
    return rec


def environment(device: str) -> dict:
    import torch
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version()}
    if device == 'cuda':
        env['gpu'] = torch.cuda.get_device_name(0)
    return env


# --- smoke -----------------------------------------------------------------------------------------------------------
def child(root: Path, argv: list[str], env_extra: dict | None = None, *, check: bool = True) -> int:
    env = {**os.environ, **(env_extra or {})}
    if not env_extra:
        env.pop('CUBLAS_WORKSPACE_CONFIG', None)
    r = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), *argv], cwd=root, env=env,
                       check=False)
    require(r.returncode == 0 or not check, f'child {argv[0]} {argv[1:4]} exited {r.returncode}')
    return r.returncode


def smoke_part(ns, root=ROOT) -> dict:
    """One 300-step attempt on the 10-epoch schedule (child process): rates, peak memory, eval time; OOM recorded."""
    import torch

    from hybrid.h3_train import evaluate, lr_factor

    out = Path(ns.out)
    require(not out.exists(), f'{out} exists')
    out.mkdir(parents=True)
    batch = int(ns.batch)
    cfg = make_config(root, ns.cand, batch, EPOCHS['e10'], out, ns.device)
    result = {'batch': batch, 'oom': False}
    try:
        if ns.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        t = make_trainer(cfg)
        full = total_steps(batch, EPOCHS['e10'])
        require(t.total_steps == full, f'schedule {t.total_steps} != {full}')
        t.total_steps = SMOKE_STEPS          # stop only: the LR schedule stays the 10-epoch one
        started = perf_counter()
        t.train()
        train_s = perf_counter() - started
        lr = t.scheduler.get_last_lr()[0]
        require(lr == cfg.learning_rate * lr_factor(SMOKE_STEPS, full, cfg), 'the smoke run changed the LR schedule')
        started = perf_counter()
        evaluate(t.model, t.val_data, cfg, ns.device)
        eval_s = perf_counter() - started
        rates = [r['samples_per_second'] for r in read_jsonl(out / 'train.jsonl')][1:]
        result.update(steps=SMOKE_STEPS, train_seconds=train_s, eval_seconds=eval_s, window_rates=rates,
                      samples_per_second=sum(rates) / len(rates) if rates else None,
                      peak_memory_bytes=torch.cuda.max_memory_allocated() if ns.device == 'cuda' else None)
    except torch.cuda.OutOfMemoryError as exc:
        result.update(oom=True, error=str(exc)[:300])
    (out / 'result.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def estimate_hours(res: dict) -> dict:
    b = res['batch']
    rate = res['samples_per_second']
    out = {}
    for e, n in EPOCHS.items():
        out[e] = (total_steps(b, n) * BATCH[b]['batch_size'] / rate + eval_count(b, n) * res['eval_seconds']) / 3600
    return out


def resume_config(root: Path, cand: str, batch: int, out: Path, device: str):
    return make_config(root, cand, batch, EPOCHS['e10'], out, device,
                       {k: RESUME[k] for k in ('log_every', 'eval_every', 'checkpoint_every')})


def resume_part(ns, root=ROOT) -> dict:
    """One phase of the resume test (child process, deterministic mode): A = 150 then 300 steps in one process,
    B1 = 150 steps and exit, B2 = resume through ``B0Trainer.resume`` and run to 300 (draft section 3.3)."""
    import torch

    from hybrid.h3_cache import planes_from_cache
    from hybrid.h3_train import policy_logits

    if ns.device == 'cuda':
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == RESUME['cublas'], 'CUBLAS_WORKSPACE_CONFIG')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resume_config(root, ns.cand, int(ns.batch), out, ns.device)
    t = make_trainer(cfg, log=lambda *a, **k: None)
    trace = []
    t.optimizer.register_step_pre_hook(lambda opt, a, k: trace.append(opt.param_groups[0]['lr']))
    cleanup = None
    if ns.phase == 'B2':
        cleanup = t.resume(out / 'snapshot.pt')
    if ns.phase in ('A', 'B1'):
        t.total_steps = RESUME['restart']
        t.train()
    if ns.phase in ('A', 'B2'):
        t.total_steps = RESUME['steps']
        t.train()
    result = {'phase': ns.phase, 'step': t.step, 'lr_trace': trace, 'cleanup': cleanup}
    if ns.phase != 'B1':
        index = torch.arange(RESUME['outputs'])
        planes, _, _ = planes_from_cache(t.val_data, index, ns.device)
        t.model.eval()
        with torch.no_grad():
            logits = policy_logits(t.model, planes).float()
        t.model.train()
        opt = t.optimizer.state_dict()
        tensors = {f'opt.{pid}.{k}': v for pid, st in opt['state'].items() for k, v in st.items()
                   if torch.is_tensor(v)}
        result['state'] = {
            'model': state_digest(t.model.state_dict()),
            'optimizer': state_digest(tensors),
            'optimizer_groups': as_json([{k: v for k, v in gr.items() if k != 'params'} for gr in opt['param_groups']]),
            'scheduler': as_json({k: v for k, v in t.scheduler.state_dict().items() if k != 'lr_lambdas'}),
            'augment_rng': hashlib.sha256(bytes(t.augment_rng.get_state().tolist())).hexdigest(),
            'torch_rng': hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest(),
            'outputs': state_digest({'logits': logits})['logits']}
        torch.save({'model': {k: v.detach().cpu() for k, v in t.model.state_dict().items()}, 'outputs': logits.cpu()},
                   out / 'final.pt')
    (out / f'{ns.phase}.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def log_lines(path: Path) -> list[dict]:
    return [{k: v for k, v in r.items() if k != 'samples_per_second'} for r in read_jsonl(path)]


def compare_resume(base: Path) -> dict:
    """A vs A2 and B vs A from the three run folders (bit equality of every compared item)."""
    import torch

    def run(name, phases):
        parts = [json.loads((base / name / f'{p}.json').read_text(encoding='utf-8')) for p in phases]
        return {'lr_trace': [x for p in parts for x in p['lr_trace']], 'state': parts[-1]['state'],
                'train_log': log_lines(base / name / 'train.jsonl'),
                'val_log': read_jsonl(base / name / 'metrics.jsonl'), 'cleanup': parts[-1].get('cleanup')}
    runs = {'A': run('A', ['A']), 'A2': run('A2', ['A']), 'B': run('B', ['B1', 'B2'])}

    def same(x, y):
        return {k: as_json(runs[x][k]) == as_json(runs[y][k]) for k in RESUME_ITEMS}
    finals = {n: torch.load(base / n / 'final.pt', map_location='cpu', weights_only=True) for n in runs}

    def maxdiff(x, y):
        a, b = finals[x], finals[y]
        w = max((float((a['model'][k].double() - b['model'][k].double()).abs().max()) for k in a['model']
                 if a['model'][k].is_floating_point() and a['model'][k].numel()), default=0.0)
        return {'weights': w, 'outputs': float((a['outputs'].double() - b['outputs'].double()).abs().max())}
    eq = {'A_A2': same('A', 'A2'), 'B_A': same('B', 'A')}
    return {'equal': eq, 'max_abs_diff': {'A_A2': maxdiff('A', 'A2'), 'B_A': maxdiff('B', 'A')},
            'lr_steps': len(runs['A']['lr_trace']), 'cleanup_on_resume': runs['B']['cleanup'],
            'files': {f'{n}/{f}': file_sha256(base / n / f) for n, fs in
                      (('A', ['A.json']), ('A2', ['A.json']), ('B', ['B1.json', 'B2.json'])) for f in fs},
            'pass': all(all(v.values()) for v in eq.values())}


def run_resume_test(root: Path, cand: str, batch: int, device: str) -> dict:
    base = Path(root) / RUNS / 'smoke' / 'resume' / cand
    require(not base.exists(), f'{base} exists')
    env = {'CUBLAS_WORKSPACE_CONFIG': RESUME['cublas']}
    for name, phases in (('A', ['A']), ('A2', ['A']), ('B', ['B1', 'B2'])):
        for ph in phases:
            rc = child(root, ['_resume-part', '--cand', cand, '--batch', str(batch), '--out', str(base / name),
                              '--phase', ph, '--device', device], env, check=False)
            if rc != 0:     # e.g. an operation without a deterministic implementation: a failed test, no resume
                return {'candidate': cand, 'batch': batch, 'pass': False, 'failed_phase': f'{name}/{ph}',
                        'exit_code': rc}
    return {'candidate': cand, 'batch': batch, **compare_resume(base)}


def resume_allowed(tests: list[dict]) -> bool:
    """Draft section 3.3: n0b and n3 both tested and both passing; anything else forbids resume."""
    return [t['candidate'] for t in tests] == list(RESUME['candidates']) and all(t['pass'] for t in tests)


def total_hours(cands: dict) -> dict:
    return {e: sum(v['estimate_hours'][e] for x, v in cands.items() if v['estimate_hours'] and
                   (e == 'e10' or x != 'n0b')) for e in EPOCHS}


def smoke_candidate(attempts: list[dict]) -> dict:
    ok = [a for a in attempts if not a['oom']]
    return {'batch': ok[0]['batch'] if ok else None,
            'recipe_deviation': 'batch_512' if ok and ok[0]['batch'] == 512 else None,
            'attempts': attempts, 'estimate_hours': estimate_hours(ok[0]) if ok else None}


def check_attempts(cand: str, attempts: list[dict]) -> None:
    """1,024 first; 512 only after a 1,024 OOM; every attempt before the last an OOM."""
    require(1 <= len(attempts) <= len(BATCH) and [a['batch'] for a in attempts] == list(BATCH)[:len(attempts)],
            f'smoke {cand}: attempt order')
    require(all(a['oom'] for a in attempts[:-1]), f'smoke {cand}: an attempt after a working batch')
    require(attempts[-1]['oom'] is False or len(attempts) == len(BATCH), f'smoke {cand}: stopped after an OOM')
    for a in attempts:
        if not a['oom']:
            require(a['steps'] == SMOKE_STEPS and a['samples_per_second'] and a['samples_per_second'] > 0
                    and a['eval_seconds'] >= 0, f'smoke {cand}: incomplete attempt')


def smoke_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'smoke')
    device = check_device(args)
    g = guard(root, args, c)
    check_cache(root, c, ('train', 'val'))
    sdir = root / RUNS / 'smoke'
    if sdir.exists():
        dest = aside(sdir, 'aborted-smoke')
        shutil.move(str(sdir), str(dest))
        log(f'[bignet-b0] smoke: an earlier smoke folder moved to {dest.name}', flush=True)
    cands = {}
    for cand in CANDIDATES:
        attempts = []
        for batch in BATCH:
            d = sdir / f'{cand}-b{batch}'
            child(root, ['_smoke-part', '--cand', cand, '--batch', str(batch), '--out', str(d), '--device', device])
            res = json.loads((d / 'result.json').read_text(encoding='utf-8'))
            attempts.append(res)
            log(f"[bignet-b0] smoke {cand} batch {batch}: " + ('OOM' if res['oom'] else
                f"{res['samples_per_second']:.0f} samples/s, peak {res['peak_memory_bytes']}"), flush=True)
            if not res['oom']:
                break
        cands[cand] = smoke_candidate(attempts)
    measured = [x for x in JUDGED if cands[x]['batch']]
    tests = [run_resume_test(root, x, cands[x]['batch'], device) for x in RESUME['candidates'] if cands[x]['batch']]
    resume_ok = resume_allowed(tests)
    hours = total_hours(cands)
    verdict = 'PASS' if cands['n0b']['batch'] else 'STOP_RUNTIME'
    rec = {'format': record_format('smoke'), **log_field(args, 'smoke'), **stamp(sha, eid, g.check()),
           'verdict': verdict, 'device': device, 'environment': environment(device), 'candidates': cands,
           'measured': measured, 'resume_test': {'runs': tests, 'verdict': 'PASS' if resume_ok else 'FAIL'},
           'resume_allowed': resume_ok, 'estimate_hours_total': hours}
    p1.publish(root / record_path('smoke'), rec)
    log(f"[bignet-b0] smoke {verdict}: measured {measured}, resume test {rec['resume_test']['verdict']}", flush=True)
    return rec


# --- train / extend --------------------------------------------------------------------------------------------------
def train_stage(args, root=ROOT, log=print, *, cand: str, ep: str) -> dict:
    import torch

    root = Path(root)
    stage = f"{'train' if ep == 'e10' else 'extend'}-{cand}"
    c, sha, eid = begin(args, root, stage)
    smoke = committed_record(root, 'smoke', eid)
    if ep == 'e15':
        sel = committed_record(root, 'select', eid)
        require(cand in sel['extend'], f'{cand} is not in the select record extension list {sel["extend"]}')
    device = check_device(args)
    g = guard(root, args, c)
    entry = smoke['candidates'][cand]
    head = {'format': record_format(stage), **log_field(args, stage), 'candidate': cand, 'epochs_label': ep}
    if entry['batch'] is None:
        rec = {**head, **stamp(sha, eid, g.check()), 'verdict': 'NOT_MEASURED', 'reason': 'OOM at batch 1,024 and 512'}
        p1.publish(root / record_path(stage), rec)
        log(f'[bignet-b0] {stage} NOT_MEASURED', flush=True)
        return rec
    batch = entry['batch']
    out = run_dir(root, cand, ep)
    check_cache(root, c, ('train', 'val'))
    cfg = make_config(root, cand, batch, EPOCHS[ep], out, device)
    snap = prepare_run_dir(out, smoke['resume_allowed'], log)
    ref = {}
    t = make_trainer(cfg, log=progress_log(ref, stage))
    ref['t'] = t
    if snap is not None:
        info = t.resume(snap)
        append_event(out.parent / 'events.jsonl', {'event': 'resumed', 'run': ep, **info, 'time': strftime('%F %T')})
        log(f"[bignet-b0] {stage}: resumed at step {info['snapshot_step']}", flush=True)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    try:
        t.train()
    except FloatingPointError as exc:
        rec = {**head, **stamp(sha, eid, g.check()), 'verdict': 'STOP_RUNTIME', 'reason': str(exc), 'step': t.step}
        p1.publish(root / record_path(stage), rec)
        log(f'[bignet-b0] {stage} STOP_RUNTIME: {exc}', flush=True)
        return rec
    seconds = perf_counter() - started
    summary = run_summary(c, out, cand, batch, ep)
    events = read_jsonl(out.parent / 'events.jsonl') if (out.parent / 'events.jsonl').is_file() else []
    config = asdict(cfg) | {'cache_dir': c['data']['cache_dir'], 'out_dir': out.relative_to(root).as_posix()}
    rec = {**head, **stamp(sha, eid, g.check()), 'verdict': 'TRAINED', 'device': device,
           'recipe_deviation': entry['recipe_deviation'], 'config': config,
           **summary, 'seconds_this_process': seconds,
           'peak_memory_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
           'events': [e for e in events if e.get('run') == ep]}
    if cand in JUDGED:
        b, delta = band(c, summary['best'], summary['tactical_ok'])
        rec['band' if ep == 'e10' else 'ext_band'] = b if ep == 'e10' else f'EXT_{b}'
        rec['delta_pp'] = delta
    p1.publish(root / record_path(stage), rec)
    log(f"[bignet-b0] {stage} TRAINED: val top-1 {summary['best']['top1']:.6f} at step {summary['best']['step']}"
        + (f", {rec.get('band') or rec.get('ext_band')} ({rec['delta_pp']:+.3f}pp)" if cand in JUDGED else ''),
        flush=True)
    return rec


def verify_train(root: Path, c: dict, rec: dict, cand: str, ep: str, files: bool, smoke: dict) -> None:
    """The batch and recipe deviation come from the smoke record, never from the train record itself."""
    entry = smoke['candidates'][cand]
    require(rec['candidate'] == cand and rec['epochs_label'] == ep, f'{cand}: candidate / epochs label')
    if entry['batch'] is None:
        require(rec['verdict'] == 'NOT_MEASURED', f'{cand}: smoke measured no batch, the record says {rec["verdict"]}')
        return
    if rec['verdict'] == 'STOP_RUNTIME':
        require(isinstance(rec.get('reason'), str) and rec['reason'] and isinstance(rec.get('step'), int),
                f'{cand}: STOP_RUNTIME without its reason and step')
        return
    require(rec['verdict'] == 'TRAINED', f'{cand}: verdict {rec["verdict"]}')
    batch = entry['batch']
    require(rec['batch'] == batch and rec['recipe_deviation'] == entry['recipe_deviation'] and rec['device'] in DEVICES,
            f'{cand}: batch / recipe deviation / device differ from the smoke record')
    val = c['data']['splits']['val']['states']
    require(rec['best']['states'] == val and all(e['states'] == val for e in rec['evals'])
            and 0 <= rec['best']['hits'] <= val and rec['best']['top1'] == rec['best']['hits'] / val,
            f'{cand}: val counts are not the contract val split')
    require(rec['total_steps'] == total_steps(batch, EPOCHS[ep]) and rec['epochs'] == EPOCHS[ep], f'{cand}: schedule')
    cfg = make_config(root, cand, batch, EPOCHS[ep], Path(root) / rec['config']['out_dir'], rec['device'])
    want = asdict(cfg) | {'cache_dir': c['data']['cache_dir'], 'out_dir': rec['config']['out_dir']}
    require(as_json(want) == as_json(rec['config']), f'{cand}: the training config is not the contract recipe')
    if files:
        got = run_summary(c, run_dir(root, cand, ep), cand, batch, ep)
        require(as_json(got) == as_json({k: rec.get(k) for k in got}), f'{cand} {ep}: the record does not recompute '
                                                                       'from its run folder')
    if cand in JUDGED:
        b, delta = band(c, rec['best'], rec['tactical_ok'])
        require(rec.get('band' if ep == 'e10' else 'ext_band') == (b if ep == 'e10' else f'EXT_{b}')
                and rec['delta_pp'] == delta, f'{cand} {ep}: band')


# --- select ----------------------------------------------------------------------------------------------------------
def candidate_entry(c: dict, rec: dict) -> dict:
    e = {'verdict': rec['verdict']}
    if rec['verdict'] == 'TRAINED':
        e.update(batch=rec['batch'], recipe_deviation=rec['recipe_deviation'], hits=rec['best']['hits'],
                 states=rec['best']['states'], top1=rec['best']['top1'], tactical_ok=rec['tactical_ok'],
                 probes=rec['probes']['counts'], window_gain_pp=rec['window']['gain_pp'],
                 unconverged=rec['window']['unconverged'])
        if rec['candidate'] in JUDGED:
            e.update(band=rec['band'], delta_pp=rec['delta_pp'])
    return e


def auto_finalists(entries: dict, exclude=()) -> list[str]:
    go = [x for x in JUDGED if entries[x].get('band') == 'GO' and x not in exclude]
    if not go:
        return []
    smallest = go[0]
    best = max(go, key=lambda x: (frac(entries[x]), -compute(x)))
    return [smallest] + ([best] if best != smallest and frac(entries[best]) - frac(entries[smallest]) >= MARGINAL
                         else [])


def select_body(c: dict, recs: dict) -> dict:
    entries = {x: candidate_entry(c, recs[x]) for x in CANDIDATES}
    auto = auto_finalists(entries)
    ref = c['reference']['val']
    n0b = entries['n0b']
    return {'candidates': entries, 'auto_finalists': auto,
            'extend': [x for x in JUDGED if entries[x]['verdict'] == 'TRAINED' and entries[x]['unconverged']],
            'deviated_finalists': [x for x in auto if entries[x]['recipe_deviation']],
            'n0b_minus_h3_pp': (pp(frac(n0b) - Fraction(ref['hits'], ref['states']))
                                if n0b['verdict'] == 'TRAINED' else None),
            'n0b_note': 'descriptive: two observations do not estimate seed noise (draft section 2.1)'}


def select_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'select')
    g = guard(root, args, c)
    recs = {x: committed_record(root, f'train-{x}', eid) for x in CANDIDATES}
    rec = {'format': record_format('select'), **log_field(args, 'select'), **stamp(sha, eid, g.check()),
           'verdict': 'SELECTED', **select_body(c, recs)}
    p1.publish(root / record_path('select'), rec)
    bands = {x: rec['candidates'][x].get('band', rec['candidates'][x]['verdict']) for x in JUDGED}
    log(f"[bignet-b0] select: bands {bands} auto {rec['auto_finalists']} extend {rec['extend']}", flush=True)
    return rec


# --- choose ----------------------------------------------------------------------------------------------------------
def upgrades(sel: dict, exts: dict) -> list[str]:
    out = []
    for x, r in exts.items():
        if r['verdict'] != 'TRAINED':
            continue
        if BANDS.index(r['ext_band'].removeprefix('EXT_')) > BANDS.index(sel['candidates'][x]['band']):
            out.append(x)
    return out


def choose_needed(sel: dict, exts: dict) -> bool:
    return bool(upgrades(sel, exts)) or bool(sel['deviated_finalists'])


def succeed(entries: dict, exclude) -> list[str]:
    """The automatic seats with each removed candidate's seat passed to the next 10-epoch GO candidate by compute
    (draft section 6.2), without re-applying the 1.0pp rule."""
    auto = auto_finalists(entries)
    spare = [x for x in JUDGED if entries[x].get('band') == 'GO' and x not in auto and x not in exclude]
    seats = []
    for x in auto:
        if x not in exclude:
            seats.append(x)
        elif spare:
            seats.append(spare.pop(0))
    return seats


def choose_body(sel: dict, exts: dict, exclude: list[str], extension: list[str], replace_second: bool) -> dict:
    """Draft section 6.2: one seat stays a 10-epoch candidate while any 10-epoch GO remains; extensions fill the
    free seat or (``replace_second``) the second; a removed 512 candidate passes its seat on."""
    require(choose_needed(sel, exts), 'choose is not needed: no extension rose a band and no finalist trained at 512')
    entries = sel['candidates']
    require(len(set(exclude)) == len(exclude) and len(set(extension)) == len(extension), 'a candidate named twice')
    for x in exclude:
        require(x in JUDGED and entries[x].get('band') == 'GO' and entries[x]['recipe_deviation'],
                f'{x}: only a 10-epoch GO candidate trained at batch 512 can be removed')
    up = upgrades(sel, exts)
    for x in extension:
        require(x in up, f'{x}: its extension did not rise a band ({up})')
    seats = succeed(entries, exclude)
    if replace_second:
        require(len(seats) == 2 and len(extension) == 1, '--replace-second needs two 10-epoch seats and one extension')
        seats = seats[:1]
    require(len(seats) + len(extension) <= 2, f'at most two finalists: {seats} + {extension}')
    any_go = any(entries[x].get('band') == 'GO' for x in JUDGED)
    primary = 'SELECTED' if seats else 'NO_PRIMARY_SELECTION' if any_go else 'NONE'
    return {'exclude': exclude, 'extension': extension, 'replace_second': replace_second, 'upgrades': up,
            'confirmed_deviation': [x for x in seats if entries[x]['recipe_deviation']],
            'finalists': seats + [f'{x}-e15' for x in extension], 'primary': primary}


def extension_records(root: Path, eid: str, sel: dict) -> dict:
    return {x: committed_record(root, f'extend-{x}', eid) for x in sel['extend']}


def choose_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'choose')
    g = guard(root, args, c)
    sel = committed_record(root, 'select', eid)
    exts = extension_records(root, eid, sel)
    body = choose_body(sel, exts, list(args.exclude or []), list(args.extension or []), bool(args.replace_second))
    rec = {'format': record_format('choose'), **log_field(args, 'choose'), **stamp(sha, eid, g.check()),
           'verdict': body['primary'], **body, 'decided_by': 'the user (bignet_b0.py choose)'}
    p1.publish(root / record_path('choose'), rec)
    log(f"[bignet-b0] choose: finalists {body['finalists']} ({body['primary']})", flush=True)
    return rec


# --- test ------------------------------------------------------------------------------------------------------------
def finalists_of(root: Path, eid: str, sel: dict, exts: dict) -> tuple[list[str], dict | None]:
    ch = record_if_committed(root, 'choose', eid)
    if choose_needed(sel, exts):
        require(ch is not None, 'choose is required before test (draft section 6.2): run bignet_b0.py choose')
        return ch['finalists'], ch
    require(ch is None, 'a choose record exists although none was needed')
    return sel['auto_finalists'], None


def test_result(c: dict, name: str, base_band: str, metrics: dict) -> dict:
    ref = c['reference']['test']
    n = hits(metrics['top1'], metrics['states'])
    delta = Fraction(n, metrics['states']) - Fraction(ref['hits'], ref['states'])
    ext = name.endswith('-e15')
    raw = base_band.removeprefix('EXT_')
    after = raw if delta >= TEST_MIN else BANDS[max(0, BANDS.index(raw) - 1)]
    return {'hits': n, 'states': metrics['states'], 'top1': metrics['top1'], 'delta_pp': pp(delta),
            'passed': delta >= TEST_MIN, 'band_before': base_band, 'band_after': f'EXT_{after}' if ext else after}


def test_stage(args, root=ROOT, log=print) -> dict:
    import torch

    from hybrid.h3_cache import load_cache
    from hybrid.h3_train import evaluate

    root = Path(root)
    c, sha, eid = begin(args, root, 'test')
    device = check_device(args)
    g = guard(root, args, c)
    sel = committed_record(root, 'select', eid)
    exts = extension_records(root, eid, sel)
    finalists, _ = finalists_of(root, eid, sel, exts)
    results = {}
    if finalists:
        tdata = check_cache(root, c, ('test',))
        test, _ = load_cache(Path(root) / c['data']['cache_dir'], 'test', verify_hash=True)
        recipe_cfg = make_config(root, 'n1', 1024, 10, Path(RUNS), device)
        for name in finalists:
            cand, ep = (name[:-4], 'e15') if name.endswith('-e15') else (name, 'e10')
            r = committed_record(root, f"{'train' if ep == 'e10' else 'extend'}-{cand}", eid)
            path = run_dir(root, cand, ep) / 'best.pt'
            require(file_sha256(path) == r['files']['best.pt'], f'{path}: not the recorded model')
            model = load_model(path, cand).to(device)
            with torch.no_grad():
                metrics = evaluate(model, test, recipe_cfg, device)
            results[name] = {**test_result(c, name, r['band'] if ep == 'e10' else r['ext_band'], metrics),
                             'model_sha256': r['files']['best.pt'], 'top3': metrics['top3'], 'top5': metrics['top5'],
                             'ce': metrics['ce']}
            log(f"[bignet-b0] test {name}: top-1 {metrics['top1']:.6f} ({results[name]['delta_pp']:+.3f}pp) "
                f"{results[name]['band_after']}", flush=True)
    else:
        tdata = None
    rec = {'format': record_format('test'), **log_field(args, 'test'), **stamp(sha, eid, g.check()),
           'verdict': 'TESTED' if finalists else 'NO_FINALIST', 'device': device, 'finalists': finalists,
           'data': tdata, 'results': results}
    p1.publish(root / record_path('test'), rec)
    return rec


# --- judge -----------------------------------------------------------------------------------------------------------
def judge(sel: dict, exts: dict, ch: dict | None, test: dict) -> dict:
    entries = sel['candidates']
    measured = [x for x in JUDGED if entries[x]['verdict'] == 'TRAINED']
    tested10 = {k: v for k, v in test['results'].items() if not k.endswith('-e15')}
    if not measured:
        verdict = 'STOP_RUNTIME' if any(entries[x]['verdict'] == 'STOP_RUNTIME' for x in JUDGED) else 'NOT_MEASURED'
    elif any(v['band_after'] == 'GO' for v in tested10.values()):
        verdict = 'GO'
    elif ch is not None and ch['primary'] == 'NO_PRIMARY_SELECTION':
        verdict = 'NO_PRIMARY_SELECTION'
    elif (any(v['band_after'] == 'MARGINAL' for v in tested10.values())
          or any(entries[x]['band'] == 'MARGINAL' for x in measured)):
        verdict = 'MARGINAL'
    else:
        verdict = 'STOP'
    ext = {}
    for x, r in exts.items():
        t = test['results'].get(f'{x}-e15')
        ext[x] = {'verdict': r['verdict'], 'ext_band': r.get('ext_band'), 'delta_pp': r.get('delta_pp'),
                  'tested': t is not None, 'ext_band_after': t['band_after'] if t else None}
    ext_go = any((v['ext_band_after'] or v['ext_band']) == 'EXT_GO' for v in ext.values())
    nxt = {'GO': 'B1 contract draft (value head on the finalist trunk)',
           'MARGINAL': 'user decision (draft section 6.3 indicators)',
           'NO_PRIMARY_SELECTION': 'user decision (with the extension side verdicts)',
           'STOP': ('user decision on the extension results' if ext_go else
                    'shelve this recipe at larger trunks; result document'),
           'NOT_MEASURED': 'record the cause; no STOP conclusion',
           'STOP_RUNTIME': 'record the cause; no verdict'}[verdict]
    return {'verdict': verdict, 'measured': measured,
            'not_measured': [x for x in JUDGED if entries[x]['verdict'] != 'TRAINED'],
            'finalists': test['finalists'], 'tested': {k: v['band_after'] for k, v in test['results'].items()},
            'extensions': ext, 'next': nxt}


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'judge')
    g = guard(root, args, c)
    sel = committed_record(root, 'select', eid)
    exts = extension_records(root, eid, sel)
    ch = record_if_committed(root, 'choose', eid)
    test = committed_record(root, 'test', eid)
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, g.check()),
           **judge(sel, exts, ch, test)}
    p1.publish(root / record_path('judge'), rec)
    log(f"[bignet-b0] judge: {rec['verdict']}; tested {rec['tested']}; next {rec['next']}", flush=True)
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


def smoke_dir(root: Path, cand: str, batch: int) -> Path:
    return Path(root) / RUNS / 'smoke' / f'{cand}-b{batch}'


def attempts_on_disk(root: Path, cand: str) -> list[dict]:
    """The attempts as the child processes wrote them (``result.json``): 1,024 first, 512 only after a 1,024 OOM,
    and no folder for a batch that was never tried (Codex re-review of a18b9b1, M1)."""
    out, tried = [], True
    for batch in BATCH:
        d = smoke_dir(root, cand, batch)
        if not tried:
            require(not d.exists(), f'smoke {cand}: {d.name} exists although an earlier batch worked')
            continue
        require((d / 'result.json').is_file(), f'smoke {cand}: {d.name}/result.json missing')
        res = json.loads((d / 'result.json').read_text(encoding='utf-8'))
        require(res.get('batch') == batch, f'smoke {cand}: {d.name}/result.json is of batch {res.get("batch")}')
        out.append(res)
        tried = res['oom'] is True
    return out


RESUME_ITEMS = ('lr_trace', 'state', 'train_log', 'val_log')


def verify_smoke(root: Path, rec: dict, files: bool) -> None:
    cands = rec['candidates']
    require(list(cands) == list(CANDIDATES), f'smoke: candidates {list(cands)}')
    for x, v in cands.items():
        check_attempts(x, v['attempts'])
        if files:
            require(as_json(attempts_on_disk(root, x)) == as_json(v['attempts']),
                    f'smoke {x}: the recorded attempts differ from the result.json files')
        require(as_json(smoke_candidate(v['attempts'])) == as_json(v), f'smoke {x}: does not recompute')
    measured = [x for x in JUDGED if cands[x]['batch']]
    runs = rec['resume_test']['runs']
    require([t['candidate'] for t in runs] == [x for x in RESUME['candidates'] if cands[x]['batch']],
            'smoke: resume test candidates')
    for t in runs:
        require(t['batch'] == cands[t['candidate']]['batch'], f"smoke: resume test {t['candidate']} batch")
        if 'failed_phase' in t:
            require(t['pass'] is False, 'smoke: a failed resume phase marked as passing')
            continue
        require(t['lr_steps'] == RESUME['steps'], f"smoke: resume test {t['candidate']} LR trace length")
        require(list(t['equal']) == ['A_A2', 'B_A'] and all(list(v) == list(RESUME_ITEMS) and
                                                            all(type(f) is bool for f in v.values())
                                                            for v in t['equal'].values()),
                f"smoke: resume test {t['candidate']} comparisons incomplete")
        require(t['pass'] == all(all(v.values()) for v in t['equal'].values()), 'smoke: resume pass')
        if files:
            got = compare_resume(Path(root) / RUNS / 'smoke' / 'resume' / t['candidate'])
            require(as_json(got) == as_json({k: t[k] for k in got}), f"smoke: resume test {t['candidate']} "
                                                                      'does not recompute')
    require(rec['measured'] == measured and rec['resume_allowed'] == resume_allowed(runs)
            and rec['resume_test']['verdict'] == ('PASS' if rec['resume_allowed'] else 'FAIL')
            and rec['estimate_hours_total'] == total_hours(cands)
            and rec['verdict'] == ('PASS' if cands['n0b']['batch'] else 'STOP_RUNTIME')
            and rec['device'] in DEVICES, 'smoke: summary fields do not recompute')


def applicable(root: Path, eid: str, upto: str) -> list[str]:
    """The stages before ``upto`` whose records the experiment needs: extensions only as the select record lists
    them, choose only when its record exists (test refuses when it was needed and is missing)."""
    out = []
    sel = record_if_committed(root, 'select', eid)
    for s in STAGES[:STAGES.index(upto)]:
        if s.startswith('extend-') and (sel is None or s.split('-')[1] not in sel['extend']):
            continue
        if s == 'choose' and record_if_committed(root, 'choose', eid) is None:
            continue
        out.append(s)
    return out


def verify_stage(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, committed_only: bool = True,
                 files: bool = True) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and (committed(path, root) or not committed_only), f'{rel}: the {stage} record is not '
                                                                             'committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    check_stamp(c, eid, rec, stage, root, crel)
    if stage == 'prepare':
        require(rec['reference'] == c['reference'], 'prepare: the H3 reference differs')
        if rec['verdict'] == 'PASS':
            require(set(rec['data']) == set(SPLITS) and all(rec['data'][s] == c['data']['splits'][s] for s in SPLITS),
                    'prepare: the checked data differ from the contract')
    elif stage == 'smoke':
        verify_smoke(root, rec, files)
    elif stage.startswith(('train-', 'extend-')):
        kind, cand = stage.split('-')
        verify_train(root, c, rec, cand, 'e10' if kind == 'train' else 'e15', files,
                     committed_record(root, 'smoke', eid))
    elif stage == 'select':
        recs = {x: committed_record(root, f'train-{x}', eid) for x in CANDIDATES}
        want = select_body(c, recs)
        require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'select: does not recompute')
    elif stage == 'choose':
        sel = committed_record(root, 'select', eid)
        want = choose_body(sel, extension_records(root, eid, sel), rec['exclude'], rec['extension'],
                           rec['replace_second'])
        require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'choose: does not recompute')
    elif stage == 'test':
        sel = committed_record(root, 'select', eid)
        exts = extension_records(root, eid, sel)
        finalists, _ = finalists_of(root, eid, sel, exts)
        require(rec['finalists'] == finalists and sorted(rec['results']) == sorted(finalists), 'test: finalists')
        tsplit = c['data']['splits']['test']
        require(rec['device'] in DEVICES and rec['verdict'] == ('TESTED' if finalists else 'NO_FINALIST')
                and rec['data'] == ({'test': tsplit} if finalists else None), 'test: device, verdict or data identity')
        for name, r in rec['results'].items():
            require(r['states'] == tsplit['states'] and 0 <= r['hits'] <= tsplit['states']
                    and r['top1'] == r['hits'] / tsplit['states'], f'test {name}: not a count over the test split')
            cand, ep = (name[:-4], 'e15') if name.endswith('-e15') else (name, 'e10')
            src = committed_record(root, f"{'train' if ep == 'e10' else 'extend'}-{cand}", eid)
            want = test_result(c, name, src['band'] if ep == 'e10' else src['ext_band'],
                               {'top1': r['top1'], 'states': r['states']})
            require(as_json(want) == as_json({k: r[k] for k in want}) and r['model_sha256'] == src['files']['best.pt'],
                    f'test {name}: does not recompute')
    elif stage == 'judge':
        sel = committed_record(root, 'select', eid)
        want = judge(sel, extension_records(root, eid, sel), record_if_committed(root, 'choose', eid),
                     committed_record(root, 'test', eid))
        require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'judge: does not recompute')
    return rec


def verify_prior(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, files: bool = True) -> None:
    for s in applicable(root, eid, stage):
        verify_stage(root, c, eid, s, crel, files=files)


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(getattr(args, 'contract', None), root)
    crel = contract_rel(args, root)
    files = not getattr(args, 'records_only', False)
    verify_prior(root, c, eid, args.stage, crel, files)
    rec = verify_stage(root, c, eid, args.stage, crel, committed_only=False, files=files)
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


def needs(args, root=ROOT) -> dict:
    """Runner helper: the extension list, and whether choose is required (after the listed extensions)."""
    root = Path(root)
    _, _, eid = load_contract(getattr(args, 'contract', None), root)
    sel = committed_record(root, 'select', eid)
    done = {x: record_if_committed(root, f'extend-{x}', eid) for x in sel['extend']}
    out = {'extend': sel['extend'], 'extensions_done': all(done.values())}
    if out['extensions_done']:
        out['choose'] = choose_needed(sel, done)
    return out


STAGE_FUNCS = {'prepare': prepare, 'smoke': smoke_stage, 'select': select_stage, 'choose': choose_stage,
               'test': test_stage, 'judge': judge_stage,
               **{f'train-{x}': (lambda a, root=ROOT, log=print, x=x: train_stage(a, root, log, cand=x, ep='e10'))
                  for x in CANDIDATES},
               **{f'extend-{x}': (lambda a, root=ROOT, log=print, x=x: train_stage(a, root, log, cand=x, ep='e15'))
                  for x in JUDGED}}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument('--contract', default=None)
        p.add_argument('--log-name', default=None)
        p.add_argument('--device', default=DEVICE)
        if stage == 'choose':
            p.add_argument('--exclude', nargs='*', default=[], help='10-epoch GO candidates trained at 512 to remove')
            p.add_argument('--extension', nargs='*', default=[], help='candidates whose 15-epoch run takes a seat')
            p.add_argument('--replace-second', action='store_true', help='the extension replaces the second seat')
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pv.add_argument('--records-only', action='store_true', help='skip checks that need runs/ and the cache')
    pn = sub.add_parser('needs')
    pn.add_argument('--contract', default=None)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    for name, extra in (('_smoke-part', ()), ('_resume-part', ('--phase',))):
        p = sub.add_parser(name)
        for a in ('--cand', '--batch', '--out', '--device', *extra):
            p.add_argument(a, required=True)
    args = parser.parse_args(argv)
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': p1.experiment_sha256(body)}), flush=True)
        return
    if args.cmd == '_smoke-part':
        require(args.cand in CANDIDATES and int(args.batch) in BATCH and args.device in DEVICES, 'smoke part args')
        smoke_part(args)
        return
    if args.cmd == '_resume-part':
        require(args.cand in CANDIDATES and int(args.batch) in BATCH and args.device in DEVICES
                and args.phase in ('A', 'B1', 'B2'), 'resume part args')
        resume_part(args)
        return
    if args.cmd == 'needs':
        print(json.dumps(needs(args)), flush=True)
        return
    out = verify(args) if args.cmd == 'verify' else STAGE_FUNCS[args.cmd](args, ROOT)
    print(json.dumps({k: out.get(k) for k in ('verdict', 'exit_code', 'log_name') if k in out} or
                     {'stage': args.cmd, 'published': record_path(args.cmd)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
