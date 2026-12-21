"""BIGNET-B1-1: does the frozen N3 trunk give a better value than the H3 trunk under the same head and recipe?

Contract draft: ``docs/h7r/v9/BIGNET-B1-1-draft.md`` (v2; every section 9 decision approved 2026-12-22). Two arms,
both with a new 8x128 value head on a frozen trunk and policy head: ``a`` on H3 (64x4, the control), ``b`` on the
BIGNET-B0-1 N3 (128x10). Each arm runs the two-stage H3-lineage recipe:

    h6-<arm>   stage 1: the H6-2a' recipe (``configs/hybrid/h6_value_head.yaml``, the H6 v3 value cache) through
               ``hybrid.h6_value_train.Trainer`` (pinned, never edited) by a subclass that changes three things only:
               the model gets the 8x128 head initialised by this contract's own generators (draft section 3.1, so the
               layers of equal shape are bit for bit the same in both arms), ``resume`` reads the snapshot on the CPU
               and cleans what was written after it, ``_validate`` also keeps every evaluated model under ``evals/``
    sp-<arm>   stage 2: ``hybrid.h7c_train.train_value`` (pinned) from the arm's stage-1 best with ``c1_value.json``
               on the LEARN-SCALE-1 condition 10000 cache and the replay anchor (val: the split record's keep list)
    judge      the verdict on the stage-2 models' raw cycle val and raw replay val weighted MSE, B over A (draft
               section 4), with the reference models (H6 v3, C5, LS10000, h8x128) measured beside them (descriptive)

Offline only: no engine, no arena, no factory; the H6 test split is never opened. Every command fixes the CPU thread
count (``THREADS``) before any torch work (BIGNET-B0-1 result section 1.1).

    python scripts/bignet_b1.py write-contract      # after the Codex code review; approvals all false
    bash scripts/bignet_b1_run.sh                   # the user's runner on the desktop, after approval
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

FORMAT = 'v9-bignet-b1-contract-v1'
CONTRACT_ID = 'BIGNET-B1-1'
D = 'docs/h7r/v9/BIGNET-B1-1'
CONTRACT = f'{D}/bignet-b1-contract.json'
DRAFT = 'docs/h7r/v9/BIGNET-B1-1-draft.md'
PLAN = 'docs/h7r/v9/V9-BIGNET-PLAN.md'
TASK = 'docs/agents/tasks/T-020-bignet-b1.md'
RUNS = 'runs/h7r/BIGNET-B1-1'

DEVICE = 'cuda'
DEVICES = (DEVICE,)            # tests add 'cpu'
THREADS = 4

H6_RECIPE = 'configs/hybrid/h6_value_head.yaml'
SP_RECIPE = 'configs/h7c/c1_value.json'
H6_CACHE = 'data/tactical/h6/value_cache_v3'
H6_REPORT = 'docs/h6/h6_1_report_v3.json'
V2_CACHE = 'data/tactical/h6/value_cache_v2'
V2_BEST = 'docs/h6/h6_2a_best.json'
H6_VAL_STATES = 106_274
REPLAY_VAL_STATES = 106_059
CYCLE_VAL_STATES = 8_491
H6_TOTAL_STEPS = 7_860         # 3 epochs x (H6 v3 train rows // 1,024), draft section 3.1
CE_BATCH = 512                 # cross-eval positions per batch before the D4 x8 expansion (both arms)

B0 = {'judge': 'docs/h7r/v9/BIGNET-B0-1/judge.json', 'train_n3': 'docs/h7r/v9/BIGNET-B0-1/train-n3.json',
      'result': 'docs/h7r/v9/BIGNET-B0-1-result.md'}
LS = {s: f'docs/h7r/v9/LEARN-SCALE-1/{s}.json' for s in ('prepare', 'split', 'cache', 'train')}
VH_TRAIN = 'docs/h7r/v9/VALUE-HEAD-1/train.json'
TRUNKS = {
    'h3': {'path': 'runs/h3_policy_64x4/best.pt', 'channels': 64, 'blocks': 4,
           'checkpoint_sha256': 'efee483284dfdd87eb6caa59d0ea3fd015c9dd5862e5e26925b9a23095d0ce61',
           'metadata_sha256': '5648b7fbe71dfa4ab92f6c9bc505ee9ec0af68414f86b97ea22744c9fc022609'},
    'n3': {'path': 'runs/h7r/BIGNET-B0-1/n3/e10/best.pt', 'channels': 128, 'blocks': 10},
}
ARMS = {'a': 'h3', 'b': 'n3'}
HEAD = {'value_channels': 8, 'value_hidden': 128}
INIT_SEEDS = {'linear': 20261012, 'conv': 20261013}
H6V3 = {'path': 'runs/h6_value_head_v3/best.pt',     # tb_v3.MODELS value (the canonical H6 v3)
        'checkpoint_sha256': 'a0fcccc401a833a08994e21cd7e963d5e7adc7a7cff715de14259bbed733ceca',
        'metadata_sha256': '51fd3fa4623314d415e1c75140c048a88daf9526098bd38ef771e11929d306ea'}
H8_PATH = 'runs/h7r/VALUE-HEAD-1/train/h8x128/best.pt'
GUARD = Fraction(105, 100)
NEAR_ONE = Fraction(1, 100)

STAGES = ('prepare', 'h6-a', 'h6-b', 'sp-a', 'sp-b', 'judge')
APPROVALS = ('prepare', 'train')
APPROVAL = {'prepare': 'prepare', **{s: 'train' for s in STAGES[1:]}}
SOURCES = (
    'scripts/bignet_b1.py',
    'src/hybrid/h6_value_train.py',
    'src/hybrid/h6_value_cache.py',
    'src/hybrid/h7c_train.py',
    'scripts/h7c_train_value.py',
    'scripts/value_diag.py',
    'scripts/h6_cross_eval.py',
    'src/hybrid/h6_gate.py',
    'src/hybrid/h3_train.py',
    'src/model/network.py',
    'src/model/config.py',
    'src/model/checkpoint.py',
    'scripts/h7r_p1.py',
    H6_RECIPE,
    SP_RECIPE,
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'trunks', 'head', 'data',
        'references', 'recipes', 'rules', 'seeds', 'stages', 'output', 'sources', 'scope'}
VERDICTS = ('PASS', 'MIXED', 'FAIL', 'PASS_NO_CONTROL', 'STOP_RUNTIME')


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
    return f'v9-bignet-b1-{stage}-v1'


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def committed_record(root: Path, stage: str, eid: str) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: the {stage} record is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {stage} record is of another experiment')
    return rec


def fix_threads() -> None:
    """One CPU thread count in every process (training, evaluation, verify): float sums do not depend on it then."""
    import torch
    torch.set_num_threads(THREADS)


def run_dir(root: Path, arm: str, part: str) -> Path:
    return Path(root) / RUNS / arm / part


def aside(path: Path, prefix: str) -> Path:
    stem = path.parent / f'{prefix}-{strftime("%Y%m%d-%H%M%S")}'
    dest, n = stem, 1
    while dest.exists():
        dest, n = stem.with_name(f'{stem.name}-{n}'), n + 1
    return dest


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def nonfinite(value, path: str = '') -> list[str]:
    """The paths of NaN / infinite floats in a JSON-like value (records are written with allow_nan=False)."""
    if isinstance(value, float):
        return [] if math.isfinite(value) else [path or '.']
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in nonfinite(v, f'{path}.{k}')]
    if isinstance(value, (list, tuple)):
        return [x for i, v in enumerate(value) for x in nonfinite(v, f'{path}[{i}]')]
    return []


def scrub(value):
    """NaN / infinite floats as the strings 'NaN' / 'Infinity' / '-Infinity' (the record stays valid JSON)."""
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if value != value else ('Infinity' if value > 0 else '-Infinity')
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return value


def stop_if_nonfinite(rec: dict) -> dict:
    """A record holding a non-finite value becomes STOP_RUNTIME (values kept as strings, their paths listed)."""
    bad = nonfinite(as_json(rec))
    if not bad:
        return rec
    why = f'non-finite values at {bad[:8]}' + (f' (+{len(bad) - 8})' if len(bad) > 8 else '')
    return {**scrub(as_json(rec)), 'verdict': 'STOP_RUNTIME', 'reason': '; '.join(x for x in (rec.get('reason'), why)
                                                                                    if x), 'nonfinite': bad}


# --- identities read from committed records (cloud-safe) --------------------------------------------------------------
def n3_identity(root: Path) -> dict:
    rec, judge = read_json(root, B0['train_n3']), read_json(root, B0['judge'])
    require(judge.get('verdict') == 'GO' and rec.get('verdict') == 'TRAINED' and rec.get('candidate') == 'n3'
            and rec.get('epochs_label') == 'e10', 'BIGNET-B0-1: N3 is not the GO finalist')
    require(rec['files']['best.pt'] and rec['config']['out_dir'] == 'runs/h7r/BIGNET-B0-1/n3/e10',
            'BIGNET-B0-1 train-n3: unexpected run folder')
    return {**TRUNKS['n3'], 'checkpoint_sha256': rec['files']['best.pt'],
            'b0_experiment_sha256': rec['experiment_sha256']}


def trunks(root: Path) -> dict:
    return {'h3': dict(TRUNKS['h3']), 'n3': n3_identity(root)}


def ls_identity(root: Path) -> dict:
    """``value_diag.recipe_inputs`` from the committed records only (prepare re-derives it with the file checks)."""
    import value_diag as vd

    prep, split = read_json(root, LS['prepare']), read_json(root, LS['split'])
    cmeta = read_json(root, LS['cache'])['conditions'][str(vd.PROBE_CONDITION)]
    return {'parent_checkpoint_sha256': prep['models']['champion']['value_checkpoint_sha256'],
            'config_sha256': prep['value_config_sha256'], 'cycle_cache_manifest_sha256': cmeta['manifest_sha256'],
            'cycle_labels_sha256': cmeta['labels_sha256'], 'replay_labels_sha256': prep['replay_anchor_labels_sha256'],
            'replay_cache_splits': split['replay_cache_splits'],
            'replay_val_keep_sha256': split['replay_val_keep']['sha256']}


def references(root: Path) -> dict:
    """The descriptive reference models by checkpoint and metadata SHA-256."""
    import value_diag as vd

    ls = vd.expected_models(root)
    h8 = read_json(root, VH_TRAIN)['candidates']['h8']
    require('LS10000' in ls and h8['verdict'] == 'CANDIDATE', 'reference candidates')
    return {'H6v3': dict(H6V3), 'C5': ls['C5'], 'LS10000': ls['LS10000'],
            'h8x128': {'path': H8_PATH, **h8['candidate']}}


def data_identity(root: Path) -> dict:
    from hybrid.h6_value_train import text_sha256

    ls = ls_identity(root)
    v2 = read_json(root, V2_BEST)
    return {'h6': {'cache_dir': H6_CACHE, 'report': H6_REPORT, 'report_sha256': text_sha256(Path(root) / H6_REPORT),
                   'labels_sha256': ls['replay_labels_sha256'],
                   'splits': {s: ls['replay_cache_splits'][s] for s in ('train', 'val')}, 'val_states': H6_VAL_STATES},
            'v2_val': {'cache_dir': V2_CACHE, 'labels_sha256': v2['labels_sha256'], 'val': v2['cache_sha256']['val'],
                       'use': 'descriptive cross-eval only (new_loss / old_loss); SKIPPED when the cache is absent'},
            'ls': ls,
            'sets': {'h6_val': H6_VAL_STATES, 'replay_val': REPLAY_VAL_STATES, 'cycle_val': CYCLE_VAL_STATES},
            'test': 'never opened (H6 test, part A included, and the fresh probes stay sealed)'}


# --- the contract ----------------------------------------------------------------------------------------------------
def contract_body(root=ROOT) -> dict:
    root = Path(root)
    basis = {**{f'b0_{k}': v for k, v in B0.items()}, **{f'ls_{k}': v for k, v in LS.items()},
             'value_head_train': VH_TRAIN, 'h6_v2_best': V2_BEST, 'plan': PLAN}
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'V9-BIGNET-PLAN B1: an 8x128 value head on the frozen BIGNET-B0-1 N3 trunk against the same head '
                   'on the frozen H3 trunk, both through H6 v3 labels then the LEARN-SCALE-1 condition 10000 cache; '
                   'offline val reading only. Never a model adoption, never an engine path',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'plan': PLAN, 'task': TASK,
                  'approval': 'user 2026-12-22 00:15 KST: all five section 9 decisions as recommended'},
        'basis': {k: {'path': p, 'sha256': file_sha256(root / p)} for k, p in basis.items()},
        'trunks': trunks(root),
        'head': {**HEAD, 'init': {'linear': ('both Linear layers in order (weight, bias): U(-1/sqrt(fan_in), '
                                             '1/sqrt(fan_in)) from Generator(seed linear)'),
                                  'batchnorm': 'defaults (weight 1, bias 0, running mean 0, var 1)',
                                  'conv': '1x1 conv: Kaiming normal, fan_out (std sqrt(2/8)) from Generator(seed conv)',
                                  'check': 'the common layers (BatchNorm, both Linear) hash equal in both arms'}},
        'data': data_identity(root),
        'references': references(root),
        'recipes': {'h6': {'file': H6_RECIPE, 'sha256': file_sha256(root / H6_RECIPE),
                           'changed': 'h3_checkpoint (the arm trunk), channels, blocks, cache_dir and h6_report (v3, '
                                      'as H6-2a\'), out_dir, torch_threads 4; value head 8x128',
                           'trainer': 'hybrid.h6_value_train.Trainer subclass: 8x128 head with the contract init, '
                                      'CPU-mapped resume with log / eval cleanup, eval models kept; loop, order, '
                                      'augmentation, schedule and selection unchanged',
                           'selection': 'lowest H6 val weighted MSE over the evaluations (106,274 states)',
                           'total_steps': H6_TOTAL_STEPS},
                    'cross_eval': {'sets': 'H6 v3 val only, split by h6_cross_eval.subsets against the v2 val',
                                   'batch_size': CE_BATCH, 'modes': ['raw', 'd4'],
                                   'use': 'descriptive; SKIPPED without the v2 cache; a failed descriptive '
                                          'evaluation is written as an error, never a stop'},
                    'sp': {'file': SP_RECIPE, 'sha256': file_sha256(root / SP_RECIPE),
                           'trainer': 'hybrid.h7c_train.train_value from the arm stage-1 best',
                           'data': 'LEARN-SCALE-1 condition 10000 cache + replay anchor 50:50; replay val = H6 v3 '
                                   'val minus the 215 rows the split record keep list drops (106,059)',
                           'guard': 'replay val weighted MSE <= 1.05 x the parent (stage-1 best) on the same rows',
                           'masking': 'union_masks must drop no val row'}},
        'rules': {'metric': "value_diag.model_metrics(...)['cycle_val' | 'replay_val']['raw']['all']['weighted_mse'] "
                            'of the stage-2 models; calibrated values descriptive',
                  'ratio': 'r = MSE_B / MSE_A before rounding (exact fractions of the recorded floats); NaN, '
                           'infinity or a zero denominator is STOP_RUNTIME',
                  'guard_ratio': str(GUARD), 'near_one': str(NEAR_ONE),
                  'table': [
                      'STOP_RUNTIME: an arm stopped (non-finite loss, frozen check, dropped val rows, bad metric)',
                      'FAIL: arm b NO_CANDIDATE',
                      'PASS_NO_CONTROL: arm a NO_CANDIDATE, arm b CANDIDATE (the user decides)',
                      'PASS: r_cycle <= 1 and r_replay <= 1',
                      'MIXED: one r <= 1 and the other <= 1.05 (the user decides)',
                      'FAIL: otherwise'],
                  'reading': 'an operational threshold for spending on B2 / B3, not a statistical superiority test; '
                             '|r - 1| <= 0.01 is reported as close to no difference',
                  'next': {'PASS': 'B2 contract draft', 'MIXED': 'user decision', 'PASS_NO_CONTROL': 'user decision',
                           'FAIL': 'B1 failed: joint training (B4 style) considered separately',
                           'STOP_RUNTIME': 'check the cause; a rerun is the user\'s decision'}},
        'seeds': {'h6': {'seed': 20261012, 'augmentation': 'seed + 1', 'order': 'seed * 1000 + epoch'},
                  'sp': {'seed': 20261025}, 'head_init': INIT_SEEDS,
                  'note': 'recipe seeds on purpose (H6-2a\' and c1), the same in both arms; no new seed'},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS, 'models': f'{RUNS}/<arm>/h6 | sp'},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in SOURCES],
        'scope': 'offline development measurement: no model enters any engine path; RenjuNet-derived files stay '
                 'under runs/; the H6 test split is never opened',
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
    path = Path(root) / record_path('prepare')
    if stage != 'prepare' and path.is_file():
        verdict = json.loads(path.read_text(encoding='utf-8')).get('verdict')
        require(verdict == 'PASS', f'prepare recorded {verdict}: the experiment stopped there')


def begin(args, root: Path, stage: str) -> tuple[dict, str, str]:
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    out = Path(root) / record_path(stage)
    require(not out.exists(), f'{out} exists: never overwritten')
    check_not_stopped(root, stage)
    verify_prior(root, c, eid, stage, contract_rel(args, root), files=True)
    return c, sha, eid


def check_device(args) -> str:
    device = getattr(args, 'device', DEVICE)
    require(device in DEVICES, f'{device}: the stages run on {DEVICE}')
    if device == 'cuda':
        import torch
        require(torch.cuda.is_available(), 'CUDA is not available')
    return device


def guard(root: Path, args, c: dict) -> Guard:
    files = [DRAFT, *[r['path'] for r in c['basis'].values()]]
    return Guard(root, contract_path(getattr(args, 'contract', None), root), c, files)


def environment(device: str) -> dict:
    import torch
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
           'threads': torch.get_num_threads()}
    if device == 'cuda':
        env['gpu'] = torch.cuda.get_device_name(0)
    return env


# --- models: the 8x128 head on a frozen trunk ------------------------------------------------------------------------
def init_value_head(model) -> None:
    """The contract init (draft section 3.1): Linear layers from one generator, BatchNorm defaults, the 1x1 conv
    (whose input channels follow the trunk) from its own generator, so equal-shape layers match across arms."""
    import torch

    vh = model.value_head
    conv, bn, first, last = vh[0], vh[1], vh[4], vh[6]
    with torch.no_grad():
        g = torch.Generator().manual_seed(INIT_SEEDS['linear'])
        for lin in (first, last):
            bound = 1.0 / math.sqrt(lin.in_features)
            for t in (lin.weight, lin.bias):
                t.copy_((torch.rand(t.shape, generator=g) * 2 - 1) * bound)
        bn.reset_parameters()
        bn.reset_running_stats()
        gc = torch.Generator().manual_seed(INIT_SEEDS['conv'])
        fan_out = conv.out_channels * conv.kernel_size[0] * conv.kernel_size[1]
        conv.weight.copy_(torch.randn(conv.weight.shape, generator=gc) * math.sqrt(2.0 / fan_out))


def head_digests(model) -> dict:
    from hybrid.h6_value_train import state_sha256

    state = model.value_head.state_dict()
    return {'common': state_sha256({k: v for k, v in state.items() if not k.startswith('0.')}),
            'conv': state_sha256({k: v for k, v in state.items() if k.startswith('0.')}),
            'params': sum(p.numel() for p in model.value_head.parameters())}


def with_head(base, channels: int, blocks: int):
    """A new network with the 8x128 head: trunk and policy head copied from ``base``, the head initialised."""
    from model.config import ModelConfig
    from model.network import PolicyValueNet

    model = PolicyValueNet(ModelConfig(channels=channels, blocks=blocks, **HEAD))
    state = {k: v for k, v in base.state_dict().items() if not k.startswith('value_head.')}
    res = model.load_state_dict(state, strict=False)
    want = {k for k in model.state_dict() if k.startswith('value_head.') and not k.endswith('.num_batches_tracked')}
    require(not res.unexpected_keys and set(res.missing_keys) == want, 'the trunk / policy head do not load strictly')
    init_value_head(model)
    return model.eval()


def load_trunk(root: Path, t: dict, device='cpu'):
    from model.checkpoint import load_checkpoint
    from model.config import ModelConfig

    return load_checkpoint(Path(root) / t['path'], ModelConfig(channels=t['channels'], blocks=t['blocks']),
                           device=device).eval()


def arm_identity(root: Path, c: dict, arm: str) -> dict:
    """The trunk's file and metadata SHA-256, its frozen state SHA-256 and the initial head digests."""
    from hybrid.h6_value_train import check_h3_metadata, frozen_state, state_sha256, H6ValueConfig

    t = c['trunks'][ARMS[arm]]
    path = Path(root) / t['path']
    require(file_sha256(path) == t['checkpoint_sha256'], f"{t['path']}: not the contract checkpoint")
    meta_path = path.with_name('best.json')
    if 'metadata_sha256' in t:
        require(file_sha256(meta_path) == t['metadata_sha256'], f'{meta_path}: not the contract metadata')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    check_h3_metadata(meta, H6ValueConfig(channels=t['channels'], blocks=t['blocks']))
    base = load_trunk(root, t)
    model = with_head(base, t['channels'], t['blocks'])
    frozen = state_sha256(frozen_state(base))
    require(state_sha256(frozen_state(model)) == frozen, 'the new model changed the trunk or policy head')
    return {'trunk': ARMS[arm], 'checkpoint_sha256': t['checkpoint_sha256'],
            'metadata_sha256': file_sha256(meta_path), 'frozen_state_sha256': frozen, 'head': head_digests(model)}


# --- stage 1: the H6-2a' recipe through a Trainer subclass -----------------------------------------------------------
_TRAINER = None


def trainer_class():
    global _TRAINER
    if _TRAINER is not None:
        return _TRAINER
    import torch

    from hybrid import h6_value_train as h6
    from model.checkpoint import save_checkpoint

    class B1H6Trainer(h6.Trainer):
        """``h6.Trainer`` with the 8x128 head and the contract init; CPU-mapped resume; eval models kept."""

        def __init__(self, cfg, *, log=print, extra_meta=None):
            super().__init__(cfg, log=log)
            frozen = self.frozen_sha256
            self.model = with_head(self.model.cpu(), cfg.channels, cfg.blocks).to(self.device)
            self.frozen_sha256 = h6.state_sha256(h6.frozen_state(self.model))
            require(self.frozen_sha256 == frozen, 'the 8x128 model changed the trunk or policy head')
            self.head_init = head_digests(self.model)
            self.params = h6.freeze(self.model)
            self.optimizer = torch.optim.AdamW(self.params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            schedule_steps = self.total_steps
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lambda s: h6.lr_factor(s, schedule_steps, cfg))
            self.extra_meta = dict(extra_meta or {})

        def _identity(self):
            """The H6 identity plus what this contract adds: a snapshot of another experiment, arm or head init is
            refused by ``resume`` before anything is changed."""
            meta = getattr(self, 'extra_meta', {})
            return {**super()._identity(),
                    'bignet_b1': {'experiment_sha256': meta.get('bignet_b1_experiment_sha256'), 'arm': meta.get('arm'),
                                  'value_head': [HEAD['value_channels'], HEAD['value_hidden']],
                                  'init_seeds': INIT_SEEDS, 'head_init': self.head_init}}

        def metadata(self, step, metrics):
            return {**super().metadata(step, metrics), 'value_head': [HEAD['value_channels'], HEAD['value_hidden']],
                    'value_head_init': {'seeds': INIT_SEEDS, **self.head_init}, **self.extra_meta}

        def _validate(self):
            metrics = super()._validate()
            evals = self.out / 'evals'
            evals.mkdir(exist_ok=True)
            save_checkpoint(evals / f'step-{self.step}.pt.tmp', self.model)
            os.replace(evals / f'step-{self.step}.pt.tmp', evals / f'step-{self.step}.pt')
            return metrics

        def resume(self, path):
            """``h6.Trainer.resume`` with the snapshot read on the CPU (its RNG states are CPU tensors), then the
            outputs written after the snapshot are removed and best.pt / best.json come from the eval model."""
            snap = torch.load(path, map_location='cpu', weights_only=False)
            require(snap.get('format') == h6.SNAPSHOT_FORMAT, 'not an H6-2a training snapshot')
            identity = self._identity()
            changed = [k for k in identity if snap['identity'].get(k) != identity[k]]
            require(not changed, f'snapshot was trained from other inputs: {changed}')
            require(snap['frozen_sha256'] == self.frozen_sha256, 'the frozen trunk / policy head differ')
            changed = [k for k in h6.CRITICAL if snap['config'][k] != getattr(self.cfg, k)]
            require(not changed, f'training-critical config changed since the snapshot: {changed}')
            self.model.value_head.load_state_dict(snap['value_head'])
            self.optimizer.load_state_dict(snap['optimizer'])
            self.scheduler.load_state_dict(snap['scheduler'])
            self.augment_rng.set_state(snap['augment_rng'])
            torch.set_rng_state(snap['torch_rng'])
            self.step, self.best = snap['step'], snap['best']
            return clean_after_snapshot(self, snap['step'], snap['best'])

    _TRAINER = B1H6Trainer
    return _TRAINER


def same_state(a: Path, b: Path) -> bool:
    """Two checkpoints hold the same model state, tensor for tensor (file bytes may differ in provenance)."""
    import torch

    x = torch.load(a, map_location='cpu', weights_only=False)['model_state']
    y = torch.load(b, map_location='cpu', weights_only=False)['model_state']
    return list(x) == list(y) and all(x[k].dtype == y[k].dtype and torch.equal(x[k], y[k]) for k in x)


def eval_step(path: Path) -> int | None:
    m = re.fullmatch(r'step-(\d+)\.pt', path.name)
    return int(m.group(1)) if m else None


def clean_after_snapshot(trainer, step: int, best: dict | None) -> dict:
    """Drop log lines past the snapshot (a cut-off last line too), eval models past it, and put back best.pt and
    best.json from the best evaluation the snapshot knows."""
    out = Path(trainer.out)
    dropped = {}
    for name in ('train.jsonl', 'metrics.jsonl'):
        path = out / name
        if not path.is_file():
            continue
        lines = path.read_text(encoding='utf-8').splitlines()
        keep = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                require(i == len(lines) - 1, f'{path}: an unreadable line before the last')
                continue
            if row['step'] <= step:
                keep.append(line)
        dropped[name] = len([x for x in lines if x.strip()]) - len(keep)
        path.write_text(''.join(x + '\n' for x in keep), encoding='utf-8')
    evals = out / 'evals'
    gone = []
    if evals.is_dir():
        for p in sorted(evals.iterdir()):
            s = eval_step(p)
            if s is None or s > step:
                p.unlink()
                gone.append(p.name)
    for name in ('best.pt', 'best.json', 'best.pt.tmp', 'last.pt', 'last.json'):
        (out / name).unlink(missing_ok=True)
    if best is not None:
        src = evals / f"step-{best['step']}.pt"
        require(src.is_file(), f'{src}: the best evaluation model is missing')
        shutil.copyfile(src, out / 'best.pt')
        (out / 'best.json').write_text(json.dumps(trainer.metadata(best['step'], best['metrics']), indent=1),
                                       encoding='utf-8')
    return {'snapshot_step': step, 'dropped_lines': dropped, 'removed_evals': gone,
            'best_step': best and best['step']}


def h6_config(root: Path, c: dict, arm: str, device: str):
    import yaml

    from hybrid.h6_value_train import H6ValueConfig

    t = c['trunks'][ARMS[arm]]
    base = yaml.safe_load((Path(root) / H6_RECIPE).read_text(encoding='utf-8'))
    return H6ValueConfig.from_dict({**base, 'h3_checkpoint': str(Path(root) / t['path']), 'h3_metadata': '',
                                    'cache_dir': str(Path(root) / H6_CACHE), 'h6_report': str(Path(root) / H6_REPORT),
                                    'out_dir': str(run_dir(root, arm, 'h6')), 'device': device,
                                    'torch_threads': THREADS, 'channels': t['channels'], 'blocks': t['blocks']})


def config_record(root: Path, cfg) -> dict:
    """The config with paths relative to the root (the record is checked against it)."""
    out = asdict(cfg)
    for k in ('h3_checkpoint', 'cache_dir', 'h6_report', 'out_dir'):
        out[k] = Path(out[k]).resolve().relative_to(Path(root).resolve()).as_posix()
    return out


def eval_steps(total: int, every: int) -> list[int]:
    return sorted({s for s in range(every, total + 1, every)} | {total})


def h6_summary(out: Path, total: int, every: int) -> dict:
    """What the run folder says: the evaluations, the best (first lowest val weighted MSE), the file SHA-256."""
    rows = read_jsonl(out / 'metrics.jsonl')
    steps = [r['step'] for r in rows]
    require(steps == eval_steps(total, every), f'{out}: evaluation steps {steps}')
    wmse = [r['val']['weighted_mse'] for r in rows]
    require(all(finite(x) for x in wmse), f'{out}: a non-finite evaluation')
    i = min(range(len(wmse)), key=lambda k: (wmse[k], k))
    meta = json.loads((out / 'best.json').read_text(encoding='utf-8'))
    require(meta.get('step') == steps[i] and meta.get('stage') == 'H6-2a', f'{out}: best.json is not the best step')
    require(same_state(out / 'best.pt', out / 'evals' / f'step-{steps[i]}.pt'),
            f'{out}: best.pt is not the best evaluation model')
    return {'total_steps': total, 'evaluations': [{'step': s, 'weighted_mse': w} for s, w in zip(steps, wmse)],
            'best': {'step': steps[i], 'weighted_mse': wmse[i], 'val': rows[i]['val']},
            'files': {k: file_sha256(out / k) for k in ('best.pt', 'best.json', 'last.pt', 'metrics.jsonl',
                                                        'train.jsonl')}}


def load_value(path: Path, device: str):
    from model.checkpoint import load_checkpoint
    from model.config import ModelConfig

    meta = json.loads(Path(path).with_name('best.json').read_text(encoding='utf-8'))
    return load_checkpoint(path, ModelConfig(**meta['model_config']), device=device).eval()


# --- data ------------------------------------------------------------------------------------------------------------
def ls_sets(root: Path, c: dict) -> dict:
    """cycle train / val and the replay val (keep list applied), checked against the contract."""
    import value_diag as vd

    require(vd.recipe_inputs(root) == c['data']['ls'], 'the LEARN-SCALE-1 inputs differ from the contract')
    sets = vd.load_sets(root, splits=('train', 'val'))
    require(int(sets['replay_val']['value'].shape[0]) == REPLAY_VAL_STATES
            and int(sets['cycle_val']['value'].shape[0]) == CYCLE_VAL_STATES, 'replay / cycle val state counts')
    return sets


def set_digests(sets: dict) -> dict:
    from hybrid.h3_cache import tensor_sha256
    return {k: {'states': int(v['value'].shape[0]), 'sha256': tensor_sha256(v)} for k, v in sets.items()}


def h6_val(root: Path, c: dict) -> dict:
    from hybrid.h6_value_cache import load_value_cache

    data, manifest = load_value_cache(Path(root) / H6_CACHE, 'val', verify_hash=True)
    h6 = c['data']['h6']
    require(manifest['labels_sha256'] == h6['labels_sha256'] and manifest['splits']['val']['sha256']
            == h6['splits']['val'] and int(data['value'].shape[0]) == H6_VAL_STATES, 'the H6 v3 val split')
    return data


def cross_eval_sets(root: Path, c: dict, games: dict | None = None):
    """The val states of the v3 cache split by what v3 changed (``h6_cross_eval.subsets``), val only; None when the
    v2 cache is absent (SKIPPED). ``games``: the val_games.json SHA-256 prepare recorded (checked when given)."""
    if not (Path(root) / V2_CACHE / 'manifest.json').is_file():
        return None
    import h6_cross_eval as ce

    if games is not None:
        now = {'v3': file_sha256(Path(root) / H6_CACHE / 'val_games.json'),
               'v2': file_sha256(Path(root) / V2_CACHE / 'val_games.json')}
        require(now == games, 'val_games.json changed since prepare')

    v3, v3_games, _ = ce.load_set(Path(root) / H6_CACHE, 'val')
    v2, v2_games, info = ce.load_set(Path(root) / V2_CACHE, 'val')
    v2m = c['data']['v2_val']
    require(info['labels_sha256'] == v2m['labels_sha256'], 'the v2 val cache labels')
    return v3, ce.subsets(v3, v3_games, v2, v2_games)


def cross_eval(model, ce_sets, device: str) -> dict | None:
    if ce_sets is None:
        return None
    import h6_cross_eval as ce
    from hybrid.h6_gate import d4_average, values
    from hybrid.h6_value_train import value_forward

    v3, masks = ce_sets
    raw = lambda planes: value_forward(model, planes)  # noqa: E731
    out = {}
    for mode, fn in (('raw', raw), ('d4', d4_average(raw, device))):
        v = values(fn, v3, device, batch_size=CE_BATCH)
        out[mode] = {k: ce.metrics(v, v3['value'], m) for k, m in masks.items()}
    return out


def metrics_of(model, sets: dict, device: str) -> dict:
    import value_diag as vd
    return vd.model_metrics(model.eval(), sets, device)


# --- stages ----------------------------------------------------------------------------------------------------------
def prepare(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'prepare')
    device = check_device(args)
    g = guard(root, args, c)
    rpath = root / RUNS
    left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                  if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
    require(not left, f'{RUNS} is not empty: {left[:5]}')
    try:
        body = prepare_checks(root, c)
        verdict, reason = 'PASS', None
    except (ValueError, OSError, KeyError) as exc:
        body, verdict, reason = None, 'STOP_RUNTIME', f'{type(exc).__name__}: {exc}'
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), **stamp(sha, eid, g.check()),
           'verdict': verdict, 'reason': reason, 'device': device, 'environment': environment(device),
           'checked': body}
    p1.publish(root / record_path('prepare'), rec)
    log(f'[bignet-b1] prepare {verdict}' + (f': {reason}' if reason else ''), flush=True)
    return rec


def prepare_checks(root: Path, c: dict) -> dict:
    from hybrid.h6_value_cache import load_value_cache
    from hybrid.h6_value_train import text_sha256
    import value_diag as vd

    arms = {a: arm_identity(root, c, a) for a in ARMS}
    require(arms['a']['head']['common'] == arms['b']['head']['common'],
            'the common head layers differ between the arms')
    h6 = c['data']['h6']
    cache = root / H6_CACHE
    splits = {}
    for s in ('train', 'val'):
        data, manifest = load_value_cache(cache, s, verify_hash=True)
        require(manifest['splits'][s]['sha256'] == h6['splits'][s], f'H6 v3 {s}: not the contract split')
        splits[s] = int(data['value'].shape[0])
        del data
    require(manifest['labels_sha256'] == h6['labels_sha256'], 'H6 v3 cache: labels')
    require(manifest.get('h6_report_sha256') == text_sha256(root / H6_REPORT) == h6['report_sha256'],
            'H6 v3 cache: report')
    require(splits['val'] == H6_VAL_STATES, 'H6 v3 val: state count')
    import yaml
    recipe = yaml.safe_load((root / H6_RECIPE).read_text(encoding='utf-8'))
    total = int(recipe['epochs'] * (splits['train'] // recipe['batch_size']))
    require(total == c['recipes']['h6']['total_steps'], f'H6 v3 train: {total} steps, not the contract\'s')
    sets = ls_sets(root, c)
    games = {'v3': file_sha256(cache / 'val_games.json')}
    v2 = root / V2_CACHE
    if (v2 / 'manifest.json').is_file():
        data, man = load_value_cache(v2, 'val', verify_hash=True)
        require(man['labels_sha256'] == c['data']['v2_val']['labels_sha256']
                and man['splits']['val']['sha256'] == c['data']['v2_val']['val'], 'H6 v2 val cache: not H6-2a\'s')
        games['v2'] = file_sha256(v2 / 'val_games.json')
        cross = {'status': 'AVAILABLE', 'val_games_sha256': games}
    else:
        cross = {'status': 'SKIPPED', 'reason': f'{V2_CACHE} is absent', 'val_games_sha256': games}
    refs = {}
    for name, m in c['references'].items():
        vd.check_model(root, name, m)
        refs[name] = {'checkpoint_sha256': m['checkpoint_sha256'], 'metadata_sha256': m['metadata_sha256']}
    return {'arms': arms, 'h6_splits': splits, 'h6_total_steps': total, 'sets': set_digests(sets),
            'cross_eval': cross, 'references': refs}


def h6_stage(args, root=ROOT, log=print, *, arm: str) -> dict:
    import torch

    root = Path(root)
    stage = f'h6-{arm}'
    c, sha, eid = begin(args, root, stage)
    prep = committed_record(root, 'prepare', eid)
    device = check_device(args)
    g = guard(root, args, c)
    head = {'format': record_format(stage), **log_field(args, stage), 'arm': arm, 'trunk': ARMS[arm]}
    out = run_dir(root, arm, 'h6')
    cfg = h6_config(root, c, arm, device)
    snap = out / 'snapshot.pt'
    events = []
    if out.exists() and any(out.iterdir()) and not snap.is_file():
        dest = aside(out, 'aborted-h6')
        shutil.move(str(out), str(dest))
        events.append({'event': 'aborted', 'moved_to': dest.name, 'time': strftime('%F %T')})
    want = prep['checked']['arms'][arm]
    trunk = trunk_files(root, c, arm)
    require(trunk == {k: want[k] for k in trunk}, f'{stage}: the trunk files are not the ones prepare checked')
    t = make_h6_trainer(cfg, log, {'bignet_b1_experiment_sha256': eid, 'arm': arm})
    require(t.frozen_sha256 == want['frozen_state_sha256'] and t.head_init == want['head'],
            f'{stage}: the model is not the one prepare checked')
    h6 = c['data']['h6']
    require(t.manifest['labels_sha256'] == h6['labels_sha256']
            and all(t.manifest['splits'][x]['sha256'] == h6['splits'][x] for x in ('train', 'val')),
            f'{stage}: the trainer read other H6 v3 splits')
    require(t.total_steps == c['recipes']['h6']['total_steps'], f'{stage}: {t.total_steps} steps, not the contract\'s')
    sets = ls_sets(root, c)
    require(set_digests(sets) == prep['checked']['sets'], f'{stage}: the LEARN-SCALE-1 sets are not prepare\'s')
    if snap.is_file():
        info = t.resume(snap)
        events.append({'event': 'resumed', **info, 'time': strftime('%F %T')})
        log(f"[bignet-b1] {stage}: resumed at step {info['snapshot_step']}", flush=True)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    try:
        result = t.train()
    except (FloatingPointError, RuntimeError, ValueError) as exc:
        return h6_stop(root, stage, {**head, **stamp(sha, eid, g.check()), 'trunk_files': trunk}, exc, t.step,
                       events, log)
    seconds = perf_counter() - started
    try:
        summary = h6_summary(out, t.total_steps, cfg.eval_every)
    except ValueError as exc:
        return h6_stop(root, stage, {**head, **stamp(sha, eid, g.check()), 'trunk_files': trunk}, exc, t.step,
                       events, log)
    require(summary['best']['step'] == result['best']['step'], f'{stage}: the trainer best differs from its folder')
    games = prep['checked']['cross_eval']['val_games_sha256']
    rec = {**head, **stamp(sha, eid, g.check()), 'verdict': 'TRAINED', 'reason': None, 'device': device,
           'trunk_files': trunk, 'config': config_record(root, cfg), 'frozen_state_sha256': t.frozen_sha256,
           'head_init': t.head_init,
           **summary, 'samples_per_second': result['samples_per_second'], 'seconds_this_process': seconds,
           'peak_memory_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None, 'events': events,
           'descriptive': h6_descriptive(root, c, out, sets, games, prep, device)}
    rec = stop_if_nonfinite(rec)
    p1.publish(root / record_path(stage), rec)
    log(f"[bignet-b1] {stage} {rec['verdict']}: H6 val wmse {summary['best']['weighted_mse']:.5f} at step "
        f"{summary['best']['step']}" + (f" ({rec['reason']})" if rec['reason'] else ''), flush=True)
    return rec


def h6_descriptive(root, c, out, sets, games, prep, device) -> dict:
    """The stage-1 best on the LEARN-SCALE-1 sets and the cross-eval: descriptive only, so a failure (e.g. CUDA OOM)
    is written down in its place and the arm goes on (stage 2 reads only best.pt)."""
    def attempt(fn):
        try:
            return fn()
        except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:
            return {'error': f'{type(exc).__name__}: {exc}'}

    model = attempt(lambda: load_value(out / 'best.pt', device))
    if isinstance(model, dict):
        return {'ls_sets': model, 'cross_eval_val': model}
    ce = (attempt(lambda: cross_eval(model, cross_eval_sets(root, c, games), device))
          if prep['checked']['cross_eval']['status'] == 'AVAILABLE' else 'SKIPPED')
    return {'ls_sets': attempt(lambda: metrics_of(model, sets, device)), 'cross_eval_val': ce}


def h6_stop(root: Path, stage: str, head: dict, exc: Exception, step: int, events: list, log) -> dict:
    rec = {**head, 'verdict': 'STOP_RUNTIME', 'reason': f'{type(exc).__name__}: {exc}', 'step': step,
           'events': events}
    p1.publish(root / record_path(stage), rec)
    log(f'[bignet-b1] {stage} STOP_RUNTIME: {exc}', flush=True)
    return rec


def trunk_files(root: Path, c: dict, arm: str) -> dict:
    """The arm trunk checkpoint and its metadata file, as they are now."""
    path = Path(root) / c['trunks'][ARMS[arm]]['path']
    return {'checkpoint_sha256': file_sha256(path), 'metadata_sha256': file_sha256(path.with_name('best.json'))}


def make_h6_trainer(cfg, log, extra_meta):
    return trainer_class()(cfg, log=lambda *a, **k: log(*a, flush=True), extra_meta=extra_meta)


def sp_config(root: Path, device: str):
    from hybrid import h7c_train as tr
    return tr.ValueConfig.from_dict({**read_json(root, SP_RECIPE), 'device': device})


def offline_text(model_sha256: str, device: str, sets: dict, metrics: dict) -> str:
    """offline.json: a fixed serialisation, so its SHA-256 also recomputes from the stage record alone."""
    body = {'model_sha256': model_sha256, 'device': device, 'sets': sets, 'metrics': scrub(as_json(metrics))}
    return json.dumps(body, indent=1, sort_keys=True) + '\n'


def offline_states_problem(offline: dict, sets: dict) -> str | None:
    """Every val reading (raw and calibrated) must cover all the rows prepare recorded for that set."""
    bad = {}
    for split in ('cycle_val', 'replay_val'):
        for mode in ('raw', 'calibrated'):
            got = (((offline.get(split) or {}).get(mode) or {}).get('all') or {}).get('states')
            if got != sets[split]['states']:
                bad[f'{split}.{mode}'] = got
    return f'offline metrics over too few rows: {bad}' if bad else None


def sp_inputs(root: Path, c: dict, prep: dict) -> tuple[dict, dict, dict]:
    """The stage-2 training data and the offline sets, each checked against the prepare record's tensor SHA-256."""
    import h7c_train_value as tv
    import value_diag as vd

    sets = ls_sets(root, c)
    digests = set_digests(sets)
    require(digests == prep['checked']['sets'], 'the LEARN-SCALE-1 sets are not prepare\'s')
    inputs = c['data']['ls']
    cmeta = read_json(root, LS['cache'])['conditions'][str(vd.PROBE_CONDITION)]
    cycle, cman = tv.load_cache_splits(root / cmeta['cache_dir'])
    require(cman['labels_sha256'] == inputs['cycle_labels_sha256'], 'the cycle cache labels are not the record\'s')
    require(set_digests({f'cycle_{x}': cycle[x] for x in ('train', 'val')})
            == {k: digests[k] for k in ('cycle_train', 'cycle_val')}, 'the cycle cache is not prepare\'s')
    replay, rman = tv.load_cache_splits(root / vd.REPLAY_CACHE_DIR)
    vd.check_replay_manifest(rman, inputs, ('train', 'val'))
    replay['val'] = sets['replay_val']
    return cycle, replay, sets


def sp_candidate(root, c, out, src, result, rec_t, cfg, arm, parent_id, eid, g, sets, prep, device):
    """The stage-2 best as a checkpoint, its metadata, and its offline metrics written to offline.json."""
    from hybrid import h7c_train as tr
    from model.checkpoint import save_checkpoint

    model = load_value(src, device)
    model.load_state_dict(result['state'])
    save_checkpoint(out / 'best.pt.tmp', model)
    meta = {'stage': tr.VALUE_LOADER_STAGE, 'h7c_stage': tr.VALUE_STAGE, 'track': 'B', 'policy_trained': True,
            'value_trained': True, 'trunk_frozen': True, 'policy_head_frozen': True,
            'parent_h3_checkpoint_sha256': c['trunks'][ARMS[arm]]['checkpoint_sha256'],
            'parent_value_checkpoint_sha256': parent_id['checkpoint_sha256'],
            'value_head': [HEAD['value_channels'], HEAD['value_hidden']], 'bignet_b1_arm': arm,
            'frozen_state_sha256': rec_t['frozen_state_sha256'], 'model_config': asdict(model.config),
            'training_sources': {'cycle_labels_sha256': c['data']['ls']['cycle_labels_sha256'],
                                 'replay_anchor_labels_sha256': c['data']['ls']['replay_labels_sha256']},
            'mix': 'cycle:replay = 50:50 per epoch', 'config': tr.config_dict(cfg), 'best': rec_t['best'],
            'bignet_b1_experiment_sha256': eid, 'git': g.start['git']}
    (out / 'best.json.tmp').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    os.replace(out / 'best.pt.tmp', out / 'best.pt')
    os.replace(out / 'best.json.tmp', out / 'best.json')
    cand = {'checkpoint_sha256': file_sha256(out / 'best.pt'), 'metadata_sha256': file_sha256(out / 'best.json')}
    offline = as_json(metrics_of(model, sets, device))
    (out / 'offline.json').write_text(offline_text(cand['checkpoint_sha256'], device, prep['checked']['sets'],
                                                   offline), encoding='utf-8')
    source = {'file_sha256': file_sha256(out / 'offline.json'), 'model_sha256': cand['checkpoint_sha256'],
              'sets': prep['checked']['sets']}
    return cand, offline, source


def sp_stage(args, root=ROOT, log=print, *, arm: str) -> dict:
    from hybrid import h7c_train as tr

    root = Path(root)
    stage = f'sp-{arm}'
    c, sha, eid = begin(args, root, stage)
    prep = committed_record(root, 'prepare', eid)
    h6rec = committed_record(root, f'h6-{arm}', eid)
    device = check_device(args)
    g = guard(root, args, c)
    head = {'format': record_format(stage), **log_field(args, stage), 'arm': arm, 'trunk': ARMS[arm]}
    if h6rec['verdict'] != 'TRAINED':
        rec = {**head, **stamp(sha, eid, g.check()), 'verdict': 'STOP_RUNTIME', 'parent': None,
               'reason': f"stage 1 recorded {h6rec['verdict']}"}
        p1.publish(root / record_path(stage), rec)
        log(f'[bignet-b1] {stage} STOP_RUNTIME: stage 1 stopped', flush=True)
        return rec
    parent_id = {'checkpoint_sha256': h6rec['files']['best.pt']}
    head = {**head, 'device': device, 'parent': parent_id}
    src = run_dir(root, arm, 'h6') / 'best.pt'
    require(file_sha256(src) == parent_id['checkpoint_sha256'], f'{src}: not the stage-1 best of the record')
    out = run_dir(root, arm, 'sp')
    if out.exists() and any(out.iterdir()):
        dest = aside(out, 'aborted-sp')
        shutil.move(str(out), str(dest))
    cfg = sp_config(root, device)
    started = perf_counter()
    try:
        parent = load_value(src, device)
        cycle, replay, sets = sp_inputs(root, c, prep)
        result = tr.train_value(cfg, parent, cycle, replay, log=log)
    except (ValueError, RuntimeError, FloatingPointError) as exc:   # CUDA OOM is a RuntimeError
        rec = {**head, **stamp(sha, eid, g.check()), 'verdict': 'STOP_RUNTIME',
               'reason': f'training: {type(exc).__name__}: {exc}', 'config': tr.config_dict(cfg)}
        p1.publish(root / record_path(stage), rec)
        log(f'[bignet-b1] {stage} STOP_RUNTIME: {exc}', flush=True)
        return rec
    rec_t = result['record']
    frozen = prep['checked']['arms'][arm]['frozen_state_sha256']
    problems = []
    if rec_t['union_masking'] != {'cycle_val_dropped': 0, 'replay_val_dropped': 0}:
        problems.append(f"union masking dropped val rows: {rec_t['union_masking']}")
    if rec_t['frozen_state_sha256'] != frozen:
        problems.append('the trunk / policy head are not the checked ones')
    out.mkdir(parents=True, exist_ok=True)
    cand, offline, source = None, None, None
    if result['state'] is not None and not problems:
        try:
            cand, offline, source = sp_candidate(root, c, out, src, result, rec_t, cfg, arm, parent_id, eid, g,
                                                 sets, prep, device)
            problem = offline_states_problem(offline, prep['checked']['sets'])
            if problem:
                problems.append(problem)
        except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:     # e.g. CUDA OOM in the metrics
            problems.append(f'offline evaluation: {type(exc).__name__}: {exc}')
            cand, offline, source = None, None, None
    (out / 'record.json').write_text(json.dumps({'record': scrub(as_json(rec_t))}, indent=1) + '\n',
                                     encoding='utf-8')
    rec = {**head, **stamp(sha, eid, g.check()), 'verdict': 'STOP_RUNTIME' if problems else rec_t['verdict'],
           'reason': '; '.join(problems) or None, 'config': tr.config_dict(cfg), 'training': as_json(rec_t),
           'run_record_sha256': file_sha256(out / 'record.json'), 'candidate': cand, 'offline': offline,
           'offline_source': source, 'seconds': perf_counter() - started,
           'parent_offline': h6rec['descriptive']['ls_sets']}
    rec = stop_if_nonfinite(rec)
    p1.publish(root / record_path(stage), rec)
    log(f"[bignet-b1] {stage} {rec['verdict']}" + (f": {rec['reason']}" if rec['reason'] else ''), flush=True)
    return rec


# --- judge -----------------------------------------------------------------------------------------------------------
def primary(rec: dict) -> dict:
    return {s: rec['offline'][s]['raw']['all']['weighted_mse'] for s in ('cycle_val', 'replay_val')}


def judge_verdict(sp: dict) -> dict:
    """Draft section 4 from the two stage-2 records (``sp``: arm -> record)."""
    stopped = [a for a in ARMS if sp[a]['verdict'] not in ('CANDIDATE', 'NO_CANDIDATE')]
    out = {'arms': {a: sp[a]['verdict'] for a in ARMS}, 'mse': None, 'ratio': None, 'near_one': None}
    if stopped:
        return {**out, 'verdict': 'STOP_RUNTIME', 'reason': f'arm(s) {stopped} stopped'}
    if sp['b']['verdict'] == 'NO_CANDIDATE':
        return {**out, 'verdict': 'FAIL', 'reason': 'arm b NO_CANDIDATE'}
    mb = primary(sp['b'])
    if not all(finite(v) and v >= 0 for v in mb.values()):
        return {**out, 'verdict': 'STOP_RUNTIME', 'reason': 'arm b: a non-finite or negative metric'}
    if sp['a']['verdict'] == 'NO_CANDIDATE':
        return {**out, 'mse': {'b': mb}, 'verdict': 'PASS_NO_CONTROL', 'reason': 'arm a NO_CANDIDATE'}
    ma = primary(sp['a'])
    if not all(finite(v) and v > 0 for v in ma.values()):
        return {**out, 'mse': {'a': ma, 'b': mb}, 'verdict': 'STOP_RUNTIME',
                'reason': 'arm a: a non-finite or zero metric'}
    r = {s: Fraction(mb[s]) / Fraction(ma[s]) for s in mb}
    le1 = {s: r[s] <= 1 for s in r}
    within = {s: r[s] <= GUARD for s in r}
    if all(le1.values()):
        verdict = 'PASS'
    elif any(le1.values()) and all(within.values()):
        verdict = 'MIXED'
    else:
        verdict = 'FAIL'
    return {**out, 'mse': {'a': ma, 'b': mb}, 'ratio': {s: float(v) for s, v in r.items()},
            'near_one': {s: abs(v - 1) <= NEAR_ONE for s, v in r.items()}, 'verdict': verdict, 'reason': None}


def judge_stage(args, root=ROOT, log=print) -> dict:
    import value_diag as vd

    root = Path(root)
    c, sha, eid = begin(args, root, 'judge')
    device = check_device(args)
    g = guard(root, args, c)
    sp = {a: committed_record(root, f'sp-{a}', eid) for a in ARMS}
    body = judge_verdict(sp)
    sets = ls_sets(root, c)
    refs = {}
    for name, m in c['references'].items():
        vd.check_model(root, name, m)
        model = load_value(root / m['path'], device)
        refs[name] = {'ls_sets': metrics_of(model, sets, device)}
        if name == 'H6v3':
            from hybrid.h6_value_train import evaluate
            refs[name]['h6_val'] = evaluate(model, h6_val(root, c), device)
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, g.check()), **body,
           'next': c['rules']['next'][body['verdict']], 'references': scrub(as_json(refs)), 'device': device}
    p1.publish(root / record_path('judge'), rec)
    log(f"[bignet-b1] judge: {rec['verdict']}; ratio {rec['ratio']}; next {rec['next']}", flush=True)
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


def verify_prepare(c: dict, rec: dict) -> None:
    require(rec['verdict'] in ('PASS', 'STOP_RUNTIME') and rec['device'] in DEVICES, 'prepare: verdict / device')
    if rec['verdict'] != 'PASS':
        return
    x = rec['checked']
    for a in ARMS:
        t = c['trunks'][ARMS[a]]
        arm = x['arms'][a]
        require(arm['trunk'] == ARMS[a] and arm['checkpoint_sha256'] == t['checkpoint_sha256']
                and arm['metadata_sha256'] == t.get('metadata_sha256', arm['metadata_sha256']),
                f'prepare: arm {a} trunk')
    require(x['arms']['a']['head']['common'] == x['arms']['b']['head']['common'], 'prepare: common head layers')
    require(x['h6_total_steps'] == c['recipes']['h6']['total_steps'], 'prepare: H6 steps')
    require(set(x['sets']) == {'cycle_train', 'cycle_val', 'replay_val'}, 'prepare: sets')
    require(x['h6_splits']['val'] == H6_VAL_STATES and x['sets']['replay_val']['states'] == REPLAY_VAL_STATES
            and x['sets']['cycle_val']['states'] == CYCLE_VAL_STATES, 'prepare: state counts')
    require(x['cross_eval']['status'] in ('AVAILABLE', 'SKIPPED'), 'prepare: cross-eval status')
    require(x['references'] == {k: {kk: m[kk] for kk in ('checkpoint_sha256', 'metadata_sha256')}
                                for k, m in c['references'].items()}, 'prepare: references')


def verify_h6(root: Path, c: dict, rec: dict, arm: str, files: bool, prep: dict) -> None:
    require(rec['arm'] == arm and rec['trunk'] == ARMS[arm], f'h6-{arm}: arm')
    require(rec['verdict'] in ('TRAINED', 'STOP_RUNTIME'), f'h6-{arm}: verdict')
    if rec['verdict'] != 'TRAINED':
        require(isinstance(rec.get('reason'), str) and rec['reason'], f'h6-{arm}: a stop without a reason')
        return
    want = prep['checked']['arms'][arm]
    require(rec['device'] in DEVICES, f'h6-{arm}: device')
    require(rec['trunk_files'] == {k: want[k] for k in ('checkpoint_sha256', 'metadata_sha256')},
            f'h6-{arm}: trunk files')
    require(rec['frozen_state_sha256'] == want['frozen_state_sha256'] and rec['head_init'] == want['head'],
            f'h6-{arm}: model identity')
    cfg = h6_config(root, c, arm, rec['device'])
    require(as_json(rec['config']) == as_json(config_record(root, cfg)), f'h6-{arm}: config')
    total = c['recipes']['h6']['total_steps']
    require(rec['total_steps'] == total, f'h6-{arm}: {rec["total_steps"]} steps, not the contract\'s {total}')
    ev = rec['evaluations']
    require([e['step'] for e in ev] == eval_steps(total, cfg.eval_every), f'h6-{arm}: eval steps')
    require(all(finite(e['weighted_mse']) for e in ev), f'h6-{arm}: a non-finite evaluation')
    i = min(range(len(ev)), key=lambda k: (ev[k]['weighted_mse'], k))
    require(rec['best']['step'] == ev[i]['step'] and rec['best']['weighted_mse'] == ev[i]['weighted_mse'],
            f'h6-{arm}: best does not recompute')
    if files:
        require(trunk_files(root, c, arm) == rec['trunk_files'], f'h6-{arm}: the trunk files changed')
        got = h6_summary(run_dir(root, arm, 'h6'), total, cfg.eval_every)
        require(as_json(got) == as_json({k: rec.get(k) for k in got}), f'h6-{arm}: does not recompute from its run '
                                                                       'folder')


def sp_schedule(cfg, cycle_train_states: int) -> dict:
    """``h7c_train.train_value``'s step counts from the recipe and the cycle train rows prepare recorded."""
    from hybrid import h7c_train as tr

    n = 2 * cycle_train_states
    per = math.ceil(n / cfg.batch_size)
    total = max(1, round(cfg.epochs * per))
    return {'train_rows_per_epoch': n, 'steps_per_epoch': per, 'total_steps': total,
            'warmup_steps': tr.warmup_steps(total), 'evaluations': tr.evaluation_steps(total, cfg.evaluations)}


def verify_sp(root: Path, c: dict, rec: dict, arm: str, files: bool, h6rec: dict, prep: dict) -> None:
    from hybrid import h7c_train as tr

    require(rec['arm'] == arm and rec['trunk'] == ARMS[arm], f'sp-{arm}: arm')
    require(rec['verdict'] in ('CANDIDATE', 'NO_CANDIDATE', 'STOP_RUNTIME'), f'sp-{arm}: verdict')
    if h6rec['verdict'] != 'TRAINED':
        require(rec['verdict'] == 'STOP_RUNTIME' and rec.get('parent') is None, f'sp-{arm}: stage 1 stopped')
        return
    require((rec.get('parent') or {}).get('checkpoint_sha256') == h6rec['files']['best.pt'], f'sp-{arm}: parent')
    require(rec.get('device') in DEVICES, f'sp-{arm}: device')
    cfg = sp_config(root, rec['device'])
    require(as_json(rec.get('config')) == as_json(tr.config_dict(cfg)), f'sp-{arm}: config is not the recipe')
    if rec['verdict'] == 'STOP_RUNTIME':
        require(isinstance(rec.get('reason'), str) and rec['reason'], f'sp-{arm}: a stop without a reason')
        return
    t = rec['training']
    plan = sp_schedule(cfg, prep['checked']['sets']['cycle_train']['states'])
    require(all(t.get(k) == plan[k] for k in ('train_rows_per_epoch', 'steps_per_epoch', 'total_steps',
                                              'warmup_steps')), f'sp-{arm}: schedule is not the recipe\'s')
    require([e['step'] for e in t['evaluations']] == plan['evaluations'], f'sp-{arm}: evaluation steps')
    require(t.get('verdict') == rec['verdict'] and t.get('union_masking') == {'cycle_val_dropped': 0,
                                                                               'replay_val_dropped': 0},
            f'sp-{arm}: training verdict or masking')
    require(t['frozen_state_sha256'] == prep['checked']['arms'][arm]['frozen_state_sha256'], f'sp-{arm}: frozen')
    pv = t['parent_val']
    require(pv['objective'] == sum([pv['cycle_wmse'], pv['replay_wmse']]) / 2, f'sp-{arm}: parent objective')
    for e in t['evaluations']:
        require(e['objective'] == sum([e['cycle_wmse'], e['replay_wmse']]) / 2, f'sp-{arm}: objective at step '
                                                                                  f'{e["step"]}')
        require(e['eligible'] == (e['replay_wmse'] <= cfg.h6_guard_ratio * pv['replay_wmse']),
                f'sp-{arm}: guard at step {e["step"]}')
    best = t['best']
    evs = [e for e in t['evaluations'] if e['eligible']]
    if rec['verdict'] == 'CANDIDATE':
        k = min(range(len(evs)), key=lambda j: (evs[j]['objective'], j))
        require(best == evs[k] and rec['candidate'] is not None and rec['offline'] is not None,
                f'sp-{arm}: best is not the lowest eligible objective')
        src = rec['offline_source']
        require(src['model_sha256'] == rec['candidate']['checkpoint_sha256']
                and src['sets'] == prep['checked']['sets'], f'sp-{arm}: the offline metrics are not linked to the '
                                                            'model and the prepare sets')
        require(set(rec['offline']) == {'calibration', 'cycle_val', 'replay_val'}
                and all(finite(rec['offline'][s]['raw']['all']['weighted_mse']) for s in ('cycle_val', 'replay_val')),
                f'sp-{arm}: offline metrics')
        problem = offline_states_problem(rec['offline'], prep['checked']['sets'])
        require(problem is None, f'sp-{arm}: {problem}')
        text = offline_text(rec['candidate']['checkpoint_sha256'], rec['device'], prep['checked']['sets'],
                            rec['offline'])
        require(hashlib.sha256(text.encode('utf-8')).hexdigest() == src['file_sha256'],
                f'sp-{arm}: the offline metrics do not recompute offline.json\'s SHA-256')
    else:
        require(not evs and best is None and rec['candidate'] is None and rec['offline'] is None
                and rec['offline_source'] is None, f'sp-{arm}: NO_CANDIDATE with an eligible step or a model')
    if files:
        out = run_dir(root, arm, 'sp')
        require(file_sha256(out / 'record.json') == rec['run_record_sha256'], f'sp-{arm}: run record')
        run = json.loads((out / 'record.json').read_text(encoding='utf-8'))['record']
        require(as_json(run) == as_json(t), f'sp-{arm}: the record does not match its run folder')
        if rec['candidate'] is not None:
            require(file_sha256(out / 'best.pt') == rec['candidate']['checkpoint_sha256']
                    and file_sha256(out / 'best.json') == rec['candidate']['metadata_sha256'], f'sp-{arm}: model files')
            require(file_sha256(out / 'offline.json') == rec['offline_source']['file_sha256'],
                    f'sp-{arm}: offline.json is not the recorded file')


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
    elif stage.startswith('h6-'):
        verify_h6(root, c, rec, stage[3:], files, committed_record(root, 'prepare', eid))
    elif stage.startswith('sp-'):
        verify_sp(root, c, rec, stage[3:], files, committed_record(root, f'h6-{stage[3:]}', eid),
                  committed_record(root, 'prepare', eid))
    elif stage == 'judge':
        want = judge_verdict({a: committed_record(root, f'sp-{a}', eid) for a in ARMS})
        require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'judge: does not recompute')
        require(rec['next'] == c['rules']['next'][want['verdict']], 'judge: next')
        require(set(rec['references']) == set(c['references']), 'judge: references')
    return rec


def verify_prior(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, files: bool = True) -> None:
    for s in applicable(stage):
        verify_stage(root, c, eid, s, crel, files=files)


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(getattr(args, 'contract', None), root)
    crel = contract_rel(args, root)
    files = not getattr(args, 'records_only', False)
    verify_prior(root, c, eid, args.stage, crel, files)
    rec = verify_stage(root, c, eid, args.stage, crel, committed_only=False, files=files)
    if args.stage == 'prepare' and files and rec['verdict'] == 'PASS':
        require(set_digests(ls_sets(root, c)) == rec['checked']['sets'], 'prepare: the set SHA-256 do not '
                                                                         'recompute')
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare, 'judge': judge_stage,
               **{f'h6-{a}': (lambda x, root=ROOT, log=print, a=a: h6_stage(x, root, log, arm=a)) for a in ARMS},
               **{f'sp-{a}': (lambda x, root=ROOT, log=print, a=a: sp_stage(x, root, log, arm=a)) for a in ARMS}}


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
    fix_threads()
    out = verify(args) if args.cmd == 'verify' else STAGE_FUNCS[args.cmd](args, ROOT)
    print(json.dumps({k: out.get(k) for k in ('verdict', 'exit_code', 'log_name') if k in out} or
                     {'stage': args.cmd, 'published': record_path(args.cmd)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
