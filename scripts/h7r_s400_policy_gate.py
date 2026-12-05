"""R3-S400-POLICY-GATE-1 (P2a): on-policy S400 self-play policy training and offline gate G1-G4.

Trains a policy candidate from H3 on the union of R3-S400-ACTOR-1 c1-c3 ``policy_rows.jsonl.gz``
using ``hybrid.h7r_p1_train.train_policy`` with the exact R3-POLICY-LOOP-1 / R2-S400-TRAIN
settings, evaluates H3, L1, and P on the held-out game-split validation set plus the BUDGET-2
E1 tactical suite at S400 (fast5 B2 truth), and mechanically decides G1-G4.

Never modifies frozen files or existing contract tools; imports ``h7r_budget2`` E1 evaluators
read-only. Never creates or runs P2b arena.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
from random import Random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, digest, file_sha256, require  # noqa: E402
from hybrid import h7r_v9_stage1_seeds as s1_seeds  # noqa: E402

FORMAT = 'h7r-s400-policy-gate-contract-v1'
CONTRACT_ID = 'R3-S400-POLICY-GATE-1'
D = 'docs/h7r/r3/R3-S400-POLICY-GATE-1'
CONTRACT = f'{D}/policy-gate-contract.json'
RUNS = 'runs/h7r/R3-S400-POLICY-GATE-1'
STAGES = ('prepare', 'train', 'eval', 'gate')

BOOTSTRAP_SAMPLES = 20_000
E1_FACTOR = 8
E1_WORKERS = 6

G1_IMPROVEMENT_MIN = 0.02
G2_VS_L1_MIN = 0.01
G3_GUARD_DROP_MAX = 0.02

ACTOR_POLICY_ROWS = (
    {'cycle': 1, 'path': 'runs/h7r/R3-S400-ACTOR-1/c1/policy_rows.jsonl.gz',
     'labels_record': 'docs/h7r/r3/R3-S400-ACTOR-1/c1/labels.json'},
    {'cycle': 2, 'path': 'runs/h7r/R3-S400-ACTOR-1/c2/policy_rows.jsonl.gz',
     'labels_record': 'docs/h7r/r3/R3-S400-ACTOR-1/c2/labels.json'},
    {'cycle': 3, 'path': 'runs/h7r/R3-S400-ACTOR-1/c3/policy_rows.jsonl.gz',
     'labels_record': 'docs/h7r/r3/R3-S400-ACTOR-1/c3/labels.json'},
)

MODELS = {
    'H3': {
        'path': 'runs/h3_policy_64x4/best.pt',
        'metadata_path': 'runs/h3_policy_64x4/best.json',
        'checkpoint_sha256': 'efee483284dfdd87eb6caa59d0ea3fd015c9dd5862e5e26925b9a23095d0ce61',
        'metadata_sha256': '5648b7fbe71dfa4ab92f6c9bc505ee9ec0af68414f86b97ea22744c9fc022609',
    },
    'L1': {
        'path': 'runs/h7r/R3-POLICY-LOOP-1/c1/model/best.pt',
        'metadata_path': 'runs/h7r/R3-POLICY-LOOP-1/c1/model/best.json',
        'checkpoint_sha256': 'd7ebb40bdb2176f9ccd4662e8ddcb93f5dce6183c4eedd5ef3265641dd77caa0',
        'metadata_sha256': 'acf2b244dd134e8cfbce7e61f143c4ce1f30ac377624989a21d601b269dd2d32',
    },
    'c5_value': {
        'path': 'runs/h7c/c5/value/best.pt',
        'metadata_path': 'runs/h7c/c5/value/best.json',
        'checkpoint_sha256': '4e28a62a4a31e462ea116a28d625a80bf2833fdcb30dccbd308b7271c2803024',
        'metadata_sha256': '1fcb49ead057881e964c4fac81f99968ee86f7494701343c6083eb82516008f1',
    },
}

S400_TRAIN_CONTRACT = 'docs/h7r/r2/R2-S400-TRAIN/s400-train-contract.json'
S400_TRAIN_GATE = 'docs/h7r/r2/R2-S400-TRAIN/gate.json'
BUDGET2_E1_MANIFEST = 'docs/h7r/budget/TB-V3-BUDGET-2/e1_budget2_manifest.json'
BUDGET2_E1_RECORD = 'docs/h7r/budget/TB-V3-BUDGET-2/e1-build.json'

TRAINING_SETTINGS = {
    'trainer': 'hybrid.h7r_p1_train.train_policy',
    'batch_size': 512,
    'epochs': 2.0,
    'learning_rate': 2e-4,
    'weight_decay': 1e-4,
    'min_lr_ratio': 0.05,
    'kl_lambda': 0.5,
    'augment_d4': True,
    'evaluations': 10,
    'guard_drop': G3_GUARD_DROP_MAX,
    'bn_eval': True,
    'replay': {
        'positions': 'RenjuNet train split (data/external/renjunet/h3_cache)',
        'batch': 512,
        'weight_mu': 0.5,
        'seed_offset': s1_seeds.P2A_REPLAY_SEED_OFFSET,
    },
    'selection': 'guard (RenjuNet val top-1 within 0.02 of H3), lowest cycle val objective; none -> NO_CANDIDATE',
    'determinism': 'R2-S400-TRAIN gate numeric settings (h7r_p1a1.deterministic)',
}

SOURCES = (
    'scripts/h7r_s400_policy_gate.py',
    'src/hybrid/h7r_v9_stage1_seeds.py',
    'src/hybrid/h7r_p1_train.py',
    'src/hybrid/h7c_train.py',
    'scripts/h7r_p1.py',
    'scripts/h7r_p1a1.py',
    'scripts/h7r_budget2.py',
    'scripts/h7r_budget.py',
    'scripts/h7c_budget.py',
)
KEYS = {
    'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'inputs',
    'models', 'training', 'evaluation', 'e1', 'gate', 'bootstrap', 'seeds',
    'stages', 'output', 'sources', 'scope',
}


# --- contract -----------------------------------------------------------------------------------------------------

def contract_path(path, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def experiment_sha256(contract: dict) -> str:
    body = {k: v for k, v in contract.items() if k != 'approved'}
    return digest(body)


def _policy_rows_manifest(root: Path) -> dict:
    items = []
    tot_visits, tot_proof, tot_train, tot_val = 0, 0, 0, 0
    for spec in ACTOR_POLICY_ROWS:
        lpath = root / spec['labels_record']
        lrec = json.loads(lpath.read_text(encoding='utf-8'))
        pol = lrec['summary']['policy']
        v = int(pol['unmasked_by_kind']['visits'])
        p = int(pol['unmasked_by_kind']['proof_one_hot'])
        tr_n = int(pol['unmasked_by_split']['train'])
        va_n = int(pol['unmasked_by_split']['val'])
        tot_visits += v
        tot_proof += p
        tot_train += tr_n
        tot_val += va_n
        items.append({
            'cycle': spec['cycle'],
            'path': spec['path'],
            'sha256': lrec['policy_rows_sha256'],
            'labels_record': spec['labels_record'],
            'labels_record_sha256': file_sha256(lpath),
            'unmasked_visits': v,
            'unmasked_proof_one_hot': p,
            'unmasked_train': tr_n,
            'unmasked_val': va_n,
        })
    return {
        'cycles': items,
        'expected_totals': {
            'visits': tot_visits,
            'proof_one_hot': tot_proof,
            'train': tot_train,
            'val': tot_val,
            'steps_per_epoch': math.ceil(tot_train / TRAINING_SETTINGS['batch_size']),
            'total_steps': round(TRAINING_SETTINGS['epochs'] * math.ceil(tot_train / TRAINING_SETTINGS['batch_size'])),
        },
    }


def contract_body(root=ROOT, sources=SOURCES) -> dict:
    root = Path(root)
    s4 = json.loads((root / S400_TRAIN_CONTRACT).read_text(encoding='utf-8'))
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in STAGES},
        'purpose': 'P2a offline gate for on-policy S400 self-play policy training (c1-c3 union, 55,456 visits + '
                   '16,986 proof rows); filters before any P2b arena contract',
        'draft': {'path': 'docs/h7r/r3/R3-S400-POLICY-GATE-1-draft.md'},
        'basis': {
            'v9_entry': {'path': 'docs/h7r/v9/V9-ENTRY-2.md',
                         'sha256': file_sha256(root / 'docs/h7r/v9/V9-ENTRY-2.md')},
            's400_train_contract': {'path': S400_TRAIN_CONTRACT,
                                    'sha256': file_sha256(root / S400_TRAIN_CONTRACT)},
            's400_train_gate': {'path': S400_TRAIN_GATE,
                                'sha256': file_sha256(root / S400_TRAIN_GATE)},
        },
        'inputs': {
            'policy_rows': _policy_rows_manifest(root),
            'renjunet_cache': s4['inputs']['renjunet_cache'],
        },
        'models': MODELS,
        'training': {
            **TRAINING_SETTINGS,
            'seed': s1_seeds.P2A_TRAIN_SEED,
            'replay_generator_seed': s1_seeds.P2A_REPLAY_SEED,
        },
        'evaluation': {
            'val_split': 'union of c1-c3 game-split val rows (disjoint from train)',
            'models_compared': ['H3', 'L1', 'P'],
            'metrics': ['top1_vs_target_mode', 'ce', 'kl', 'proof_top1', 'renjunet_val_top1'],
            'subgroups': ['all_val', 'visits_val', 'proof_val'],
            'bootstrap_unit': '(cycle, game_id)',
        },
        'e1': {
            'manifest_path': BUDGET2_E1_MANIFEST,
            'manifest_sha256': file_sha256(root / BUDGET2_E1_MANIFEST),
            'e1_build_record': BUDGET2_E1_RECORD,
            'e1_build_record_sha256': file_sha256(root / BUDGET2_E1_RECORD),
            'factor': E1_FACTOR,
            'runtime': 'fast5',
            'truth_budget': {'name': 'B2', 'node_limit': 20_000, 'call_limit': 1_000_000, 'node_budget': 100_000_000},
            'candidate_pair': 'P + c5_value (S400)',
            'baseline_pair': 'H3 + c5_value (S400)',
        },
        'gate': {
            'G1': {'metric': 'visits_val top1_vs_target_mode (P - H3)',
                   'min_improvement': G1_IMPROVEMENT_MIN, 'require_ci95_low_gt': 0.0},
            'G2': {'metric': 'visits_val top1_vs_target_mode ((P - H3) - (L1 - H3))',
                   'min_improvement': G2_VS_L1_MIN},
            'G3': {'metric': 'renjunet_val_top1 drop (H3 - P)', 'max_drop': G3_GUARD_DROP_MAX},
            'G4': {'metric': 'E1 S400 tactical non-regression vs H3+c5',
                   'rules': ['rescue_rate >= H3', 'veto_recall >= H3', 'false_veto <= H3', 'unsound_witness == 0']},
            'on_pass': 'record PASS and recommend opening P2b arena contract draft (not created here)',
            'on_fail': 'record FAIL; close policy training track under frozen TB-V3 64ch 4-block architecture',
        },
        'bootstrap': {
            'samples': BOOTSTRAP_SAMPLES,
            'seed': s1_seeds.P2A_BOOTSTRAP_SEED,
            'method': 'percentile',
            'unit': 'game_id',
        },
        'seeds': {
            'policy': s1_seeds.POLICY,
            'training': s1_seeds.P2A_TRAIN_SEED,
            'replay_generator': s1_seeds.P2A_REPLAY_SEED,
            'bootstrap': s1_seeds.P2A_BOOTSTRAP_SEED,
        },
        'stages': list(STAGES),
        'output': {
            'prepare': f'{D}/prepare.json',
            'train': f'{D}/train.json',
            'eval': f'{D}/eval.json',
            'gate': f'{D}/gate.json',
            'runs_dir': RUNS,
        },
        'sources': {rel: file_sha256(root / rel) for rel in sources},
        'scope': 'offline policy training and gate G1-G4 only; no arena, no promotion, no canonical/web changes',
    }


def load_contract(path=None, root=ROOT, stage=None, *, check_sources: bool = True) -> tuple[dict, str, str]:
    root = Path(root)
    cpath = contract_path(path, root)
    require(cpath.is_file(), f'{cpath}: policy gate contract missing')
    raw = cpath.read_text(encoding='utf-8')
    c = json.loads(raw)
    require(set(c) == KEYS and c.get('format') == FORMAT and c.get('contract_id') == CONTRACT_ID
            and c.get('status') == 'fixed', f'{cpath}: invalid P2a contract')
    require(set(c.get('approved', {})) == set(STAGES)
            and all(isinstance(v, bool) for v in c['approved'].values()),
            f'{cpath}: invalid approved stage map')
    cfl = s1_seeds.conflicts(root)
    require(all(not v for v in cfl.values()), f'seed registry conflicts: {cfl}')
    if check_sources:
        for rel, want in c['sources'].items():
            actual = file_sha256(root / rel)
            require(actual == want, f'{rel}: source SHA mismatch ({actual[:12]} != {want[:12]})')
    if stage is not None:
        require(stage in STAGES, f'unknown stage {stage!r}')
        require(c['approved'].get(stage) is True, f'{cpath}: stage {stage!r} is not approved')
    return c, hashlib.sha256(raw.encode('utf-8')).hexdigest(), experiment_sha256(c)


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def log_field(args, prefix: str) -> dict:
    name = getattr(args, 'log_name', None)
    return {'log_name': name} if name else {'log_name': f'{prefix}.log'}


def committed_record(root: Path, rel: str, what: str, eid: str) -> dict:
    path = root / rel
    require(path.is_file() and committed(path, root), f'{rel}: {what} must be committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: {what} belongs to another experiment')
    return rec


# --- data loading, game-level bootstrap, and mechanical gate G1-G4 ------------------------------------------------

def load_union_policy_rows(c: dict, root: Path) -> dict:
    """Load and SHA-verify c1-c3 unmasked policy rows, keeping cycle-scoped game IDs and train/val disjointness."""
    from hybrid import h7c_train as tr

    train_rows, val_rows = [], []
    counts = {'visits': 0, 'proof_one_hot': 0, 'train': 0, 'val': 0}
    train_games, val_games = set(), set()

    for spec in c['inputs']['policy_rows']['cycles']:
        path = root / spec['path']
        require(path.is_file(), f'{path}: policy rows missing')
        require(file_sha256(path) == spec['sha256'], f'{path}: policy rows SHA mismatch')
        split_rows = tr.load_policy_rows(path)
        cyc = int(spec['cycle'])
        for sname, dest, gset in (('train', train_rows, train_games), ('val', val_rows, val_games)):
            for row in split_rows.get(sname, []):
                tagged = {**row, '_cycle': cyc, '_game_uid': f"c{cyc}:{row['game_id']}"}
                dest.append(tagged)
                gset.add(tagged['_game_uid'])
                counts[sname] += 1
                kind = row.get('kind')
                if kind in counts:
                    counts[kind] += 1

    require(not (train_games & val_games), 'train and val game splits overlap')
    exp = c['inputs']['policy_rows']['expected_totals']
    for k in ('visits', 'proof_one_hot', 'train', 'val'):
        require(counts[k] == exp[k], f'policy row count mismatch for {k}: {counts[k]} != {exp[k]}')
    return {'train': train_rows, 'val': val_rows, 'counts': counts}


def game_level_diff_bootstrap(per_game_a: dict[str, tuple[int, int]],
                              per_game_b: dict[str, tuple[int, int]],
                              samples: int, seed: int) -> dict:
    """Paired game-level percentile bootstrap 95% CI for rate(A) - rate(B).

    Each dict maps ``game_uid -> (hits, count)`` over the exact same set of games.
    """
    keys = sorted(set(per_game_a) | set(per_game_b))
    require(set(per_game_a) == set(per_game_b), 'paired game-level bootstrap requires identical game sets')
    if not keys:
        return {'games': 0, 'rows': 0, 'rate_a': None, 'rate_b': None, 'diff': None,
                'ci95': [None, None], 'ci95_low': None, 'ci95_high': None}
    ha = [per_game_a[k][0] for k in keys]
    na = [per_game_a[k][1] for k in keys]
    hb = [per_game_b[k][0] for k in keys]
    nb = [per_game_b[k][1] for k in keys]
    tot_n = sum(na)
    require(na == nb, 'paired game-level bootstrap requires identical row counts per game')
    rate_a = sum(ha) / tot_n if tot_n else 0.0
    rate_b = sum(hb) / tot_n if tot_n else 0.0
    diff = rate_a - rate_b

    m = len(keys)
    rng = Random(seed)
    diffs = []
    for _ in range(samples):
        sa, sb, sn = 0, 0, 0
        for _ in range(m):
            i = rng.randrange(m)
            sa += ha[i]
            sb += hb[i]
            sn += na[i]
        diffs.append((sa - sb) / sn if sn else 0.0)
    diffs.sort()
    lo = diffs[int(0.025 * samples)]
    hi = diffs[min(samples - 1, int(0.975 * samples))]
    return {
        'games': m,
        'rows': tot_n,
        'rate_a': round(rate_a, 6),
        'rate_b': round(rate_b, 6),
        'diff': round(diff, 6),
        'ci95': [round(lo, 6), round(hi, 6)],
        'ci95_low': round(lo, 6),
        'ci95_high': round(hi, 6),
    }


def judge_gate(train_verdict: str, eval_summary: dict | None) -> dict:
    """Mechanical G1-G4 gate decision per R3-S400-POLICY-GATE-1-draft.md §3."""
    if train_verdict != 'CANDIDATE' or eval_summary is None:
        return {
            'verdict': 'FAIL',
            'reason': 'NO_CANDIDATE',
            'items': {'G1': False, 'G2': False, 'G3': False, 'G4': False},
            'failed': ['NO_CANDIDATE', 'G1', 'G2', 'G3', 'G4'],
            'next_step': 'close policy training track under frozen TB-V3 64ch 4-block architecture; '
                         'feed into v9 candidate generation (C1/C2)',
        }

    p_vs_h3 = eval_summary['bootstrap']['visits_val']['P_minus_H3']
    p_vs_l1 = eval_summary['bootstrap']['visits_val']['P_minus_L1']
    h3_guard = float(eval_summary['models']['H3']['renjunet_val_top1'])
    p_guard = float(eval_summary['models']['P']['renjunet_val_top1'])
    guard_drop = h3_guard - p_guard

    e1_p = eval_summary['e1']['candidate']['metrics']
    e1_h3 = eval_summary['e1']['baseline']['metrics']

    def _mval(m: dict, key: str) -> float:
        v = m[key]
        return float(v['value'] if isinstance(v, dict) else v)

    g1 = (p_vs_h3['diff'] is not None and p_vs_h3['ci95_low'] is not None
          and p_vs_h3['diff'] >= G1_IMPROVEMENT_MIN and p_vs_h3['ci95_low'] > 0.0)
    g2 = p_vs_l1['diff'] is not None and p_vs_l1['diff'] >= G2_VS_L1_MIN
    g3 = guard_drop <= G3_GUARD_DROP_MAX + 1e-12
    g4_checks = {
        'rescue_rate >= H3': _mval(e1_p, 'rescue_rate') >= _mval(e1_h3, 'rescue_rate'),
        'veto_recall >= H3': _mval(e1_p, 'veto_recall') >= _mval(e1_h3, 'veto_recall'),
        'false_veto <= H3': _mval(e1_p, 'false_veto') <= _mval(e1_h3, 'false_veto'),
        'unsound_witness == 0': _mval(e1_p, 'unsound_witness') == 0,
    }
    g4 = all(g4_checks.values())

    items = {'G1': g1, 'G2': g2, 'G3': g3, 'G4': g4}
    passed = all(items.values())
    return {
        'verdict': 'PASS' if passed else 'FAIL',
        'items': items,
        'failed': [k for k, v in items.items() if not v],
        'details': {
            'G1_P_minus_H3': p_vs_h3['diff'],
            'G1_ci95_low': p_vs_h3['ci95_low'],
            'G2_P_minus_L1': p_vs_l1['diff'],
            'G3_guard_drop': round(guard_drop, 6),
            'G4_checks': g4_checks,
        },
        'next_step': ('open P2b arena contract draft (separate approval required; P2b not created here)'
                      if passed else
                      'close policy training track under frozen TB-V3 64ch 4-block architecture; '
                      'feed into v9 candidate generation (C1/C2)'),
    }


# --- per-model offline evaluation helper --------------------------------------------------------------------------

def _eval_policy_on_rows(model, teacher, rows: list[dict], kl_lambda: float, device) -> dict:
    """Compute aggregate policy metrics and per-game top-1 hit counts for game-level bootstrap."""
    import torch
    from hybrid import h7c_train as tr
    from hybrid.h3_train import policy_logits

    data = tr.policy_tensors(rows)
    agg = tr.policy_objective(model, teacher, data, kl_lambda, device)
    # Per-game top-1 hits for game-level bootstrap.
    per_game: dict[str, list[int]] = {}
    n = data['target'].shape[0]
    with torch.no_grad():
        for start in range(0, n, 2048):
            end = min(n, start + 2048)
            index = torch.arange(start, end)
            planes, legal = tr.planes_from_states(data, index, device)
            target = data['target'][index].to(device)
            best = policy_logits(model, planes).float().masked_fill(~legal, -torch.inf).argmax(1)
            hits = (target.gather(1, best[:, None]).squeeze(1) == target.max(1).values).cpu().tolist()
            for r_obj, h in zip(rows[start:end], hits):
                uid = r_obj['_game_uid']
                cur = per_game.setdefault(uid, [0, 0])
                cur[0] += int(bool(h))
                cur[1] += 1
    return {'metrics': agg, 'per_game': {k: (v[0], v[1]) for k, v in per_game.items()}}


def _run_e1_s400(manifest_path: Path, policy_path: Path, value_path: Path, device: str,
                 label: str, workers: int = E1_WORKERS, threads_for_tests: bool = False) -> dict:
    """Run BUDGET-2 E1 suite at S400 under fast5 B2 truth via read-only import of h7r_budget2."""
    import h7r_budget2 as b2
    from e1_evaluate import summarize as e1_summarize
    from hybrid.progress import Progress, run_chunks

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    positions = manifest['positions']
    rows = {}
    pool_of = (lambda: ThreadPoolExecutor(max_workers=1)) if threads_for_tests else (
        lambda: ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')))
    with pool_of() as pool:
        def keep(_, res):
            rows[res['key']] = res
        run_chunks(pool, b2._e1_b2_task,
                   [(p, E1_FACTOR, str(policy_path), str(value_path), device) for p in positions],
                   Progress(f'p2a-e1-{label}', len(positions), 'positions'), lambda _: 1,
                   unit_name='positions', on_result=keep)
    ordered = [rows[p['key']] for p in positions]
    truths_of = {p['key']: {**p['truths'], **rows[p['key']]['truths_added']} for p in positions}
    summary = e1_summarize(ordered, truths_of)
    return {
        'label': label,
        'factor': E1_FACTOR,
        'manifest_sha256': file_sha256(manifest_path),
        'truth_budget': b2.TRUTH_BUDGET,
        'vcf_binding': b2.REQUIRED_VCF_BINDING,
        'positions': len(positions),
        'metrics': summary['metrics'],
        'outcomes': summary['outcomes'],
    }


# --- CLI stages (prepare, train, eval, gate, verify) --------------------------------------------------------------

def _run_frozen_check(root: Path) -> dict:
    cmd = [sys.executable, str(root / 'scripts/check_track_b_frozen.py')]
    env = {**subprocess.os.environ, 'PYTHONPATH': str(root / 'src')}
    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    require(proc.returncode == 0, f'check_track_b_frozen.py failed:\n{proc.stdout}\n{proc.stderr}')
    return {'passed': True, 'lines': proc.stdout.strip().splitlines()[-3:]}


def _check_models(c: dict, root: Path) -> dict:
    out = {}
    for name, info in c['models'].items():
        p, mp = root / info['path'], root / info['metadata_path']
        require(p.is_file() and mp.is_file(), f'{name}: checkpoint or metadata missing')
        psha, msha = file_sha256(p), file_sha256(mp)
        require(psha == info['checkpoint_sha256'] and msha == info['metadata_sha256'],
                f'{name}: SHA mismatch')
        out[name] = {'checkpoint_sha256': psha, 'metadata_sha256': msha}
    return out


def prepare(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'prepare')
    out = root / c['output']['prepare']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, list(c['sources']))
    frozen = _run_frozen_check(root)
    models = _check_models(c, root)
    data = load_union_policy_rows(c, root)
    cache = p1.check_cache(root / c['inputs']['renjunet_cache']['path'],
                           c['inputs']['renjunet_cache']['expected'])
    mpath = root / c['e1']['manifest_path']
    require(mpath.is_file() and file_sha256(mpath) == c['e1']['manifest_sha256'],
            f'{mpath}: E1 manifest SHA mismatch')
    rec = {
        'format': 'h7r-s400-policy-gate-prepare-v1',
        **log_field(args, 'prepare'),
        **stamp(sha, eid, guard.check()),
        'frozen': frozen,
        'models': models,
        'policy_row_counts': data['counts'],
        'renjunet_cache': {s: int(cache[s]['target'].shape[0]) for s in ('train', 'val')},
        'e1_manifest_sha256': c['e1']['manifest_sha256'],
    }
    p1.publish(out, rec)
    return rec


def train(args, root=ROOT, log=print, *, trainer_fn=None) -> dict:
    import torch
    import h7r_p1a1 as a1
    from h7c_train_policy import load_policy_net
    from hybrid import h7c_train as tr, h7r_p1_train as pt
    from hybrid.h3_train import H3Config, evaluate
    from model.checkpoint import save_checkpoint

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'train')
    committed_record(root, c['output']['prepare'], 'prepare record', eid)
    out = root / c['output']['train']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c,
                  [*c['sources'], c['output']['prepare']])
    _check_models(c, root)
    data = load_union_policy_rows(c, root)
    cache = p1.check_cache(root / c['inputs']['renjunet_cache']['path'],
                           c['inputs']['renjunet_cache']['expected'])
    s4 = json.loads((root / S400_TRAIN_CONTRACT).read_text(encoding='utf-8'))
    gate_ref = json.loads((root / S400_TRAIN_GATE).read_text(encoding='utf-8'))

    t = c['training']
    cfg = tr.PolicyConfig(
        seed=int(t['seed']), batch_size=int(t['batch_size']), epochs=float(t['epochs']),
        learning_rate=float(t['learning_rate']), weight_decay=float(t['weight_decay']),
        min_lr_ratio=float(t['min_lr_ratio']), kl_lambda=float(t['kl_lambda']),
        augment_d4=bool(t['augment_d4']), evaluations=int(t['evaluations']),
        guard_drop=float(t['guard_drop']), device=args.device,
    )
    replay = pt.Replay(mu=float(t['replay']['weight_mu']), batch=int(t['replay']['batch']),
                       seed_offset=int(t['replay']['seed_offset']))

    started = time.time()
    train_fn = trainer_fn or pt.train_policy
    with a1.deterministic(s4, args.device) as settings:
        require(args.device == 'cpu' or settings == gate_ref['settings'],
                f"numeric settings differ from R2-S400-TRAIN gate: {settings} != {gate_ref['settings']}")
        h3_path = root / c['models']['H3']['path']
        parent, _ = load_policy_net(h3_path, args.device)
        teacher, _ = load_policy_net(h3_path, args.device)
        tr_t, va_t = tr.policy_tensors(data['train']), tr.policy_tensors(data['val'])
        h3_cfg = H3Config(seed=cfg.seed)
        ge = lambda m, d: evaluate(m, d, h3_cfg, torch.device(args.device))  # noqa: E731
        result = train_fn(cfg, parent, teacher, tr_t, va_t, cache['val'], ge,
                          replay=replay, replay_data=cache['train'], diag=cache['val'], log=log)

    model_dir = root / RUNS / 'model'
    cand_info = None
    if result['state'] is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
        parent.load_state_dict(result['state'])
        best_pt = model_dir / 'best.pt'
        best_json = model_dir / 'best.json'
        require(not best_pt.exists() and not best_json.exists(), f'{model_dir}: model exists (never overwritten)')
        parent_meta = json.loads((root / c['models']['H3']['metadata_path']).read_text(encoding='utf-8'))
        meta = {
            'stage': tr.POLICY_STAGE, 'track': 'B', 'policy_trained': True, 'value_trained': False,
            'config': {'channels': parent_meta['config']['channels'], 'blocks': parent_meta['config']['blocks'],
                       **tr.config_dict(cfg)},
            'parent_checkpoint_sha256': c['models']['H3']['checkpoint_sha256'],
            'teacher_checkpoint_sha256': c['models']['H3']['checkpoint_sha256'],
            'best': result['record']['best'],
            'teacher_guard_top1': result['record']['teacher_guard']['top1'],
            'policy_gate': {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'seed': cfg.seed},
        }
        save_checkpoint(best_pt, parent)
        best_json.write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
        cand_info = {
            'path': best_pt.relative_to(root).as_posix(),
            'metadata_path': best_json.relative_to(root).as_posix(),
            'checkpoint_sha256': file_sha256(best_pt),
            'metadata_sha256': file_sha256(best_json),
        }

    rec = {
        'format': 'h7r-s400-policy-gate-train-v1',
        **log_field(args, 'train'),
        **stamp(sha, eid, guard.check()),
        'seed': cfg.seed,
        'config': tr.config_dict(cfg),
        'settings': settings,
        'verdict': result['record']['verdict'],
        'record': result['record'],
        'p1': result['p1'],
        'candidate': cand_info,
        'seconds': round(time.time() - started, 1),
    }
    p1.publish(out, rec)
    return rec


def evaluate_stage(args, root=ROOT, log=print) -> dict:
    import torch
    from h7c_train_policy import load_policy_net
    from hybrid.h3_train import H3Config, evaluate as h3_eval

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'eval')
    trec = committed_record(root, c['output']['train'], 'train record', eid)
    out = root / c['output']['eval']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, [*c['sources'], c['output']['train']])

    if trec.get('verdict') != 'CANDIDATE' or not trec.get('candidate'):
        rec = {
            'format': 'h7r-s400-policy-gate-eval-v1',
            **log_field(args, 'eval'),
            **stamp(sha, eid, guard.check()),
            'status': 'SKIPPED_NO_CANDIDATE',
            'summary': None,
        }
        p1.publish(out, rec)
        return rec

    _check_models(c, root)
    cand = trec['candidate']
    require(file_sha256(root / cand['path']) == cand['checkpoint_sha256'], 'candidate checkpoint SHA mismatch')
    data = load_union_policy_rows(c, root)
    cache = p1.check_cache(root / c['inputs']['renjunet_cache']['path'],
                           c['inputs']['renjunet_cache']['expected'])
    device = torch.device(args.device)
    h3_net, _ = load_policy_net(root / c['models']['H3']['path'], args.device)
    l1_net, _ = load_policy_net(root / c['models']['L1']['path'], args.device)
    p_net, _ = load_policy_net(root / cand['path'], args.device)

    val_all = data['val']
    val_visits = [r for r in val_all if r.get('kind') == 'visits']
    val_proof = [r for r in val_all if r.get('kind') == 'proof_one_hot']
    kl_lam = float(c['training']['kl_lambda'])
    h3_cfg = H3Config(seed=int(c['training']['seed']))

    model_results: dict[str, dict] = {}
    per_game: dict[str, dict[str, dict]] = {'all_val': {}, 'visits_val': {}, 'proof_val': {}}
    for mname, net in (('H3', h3_net), ('L1', l1_net), ('P', p_net)):
        g_res = h3_eval(net, cache['val'], h3_cfg, device)
        r_all = _eval_policy_on_rows(net, h3_net, val_all, kl_lam, device)
        r_vis = _eval_policy_on_rows(net, h3_net, val_visits, kl_lam, device)
        r_prf = _eval_policy_on_rows(net, h3_net, val_proof, kl_lam, device)
        per_game['all_val'][mname] = r_all['per_game']
        per_game['visits_val'][mname] = r_vis['per_game']
        per_game['proof_val'][mname] = r_prf['per_game']
        model_results[mname] = {
            'renjunet_val_top1': float(g_res['top1']),
            'all_val': r_all['metrics'],
            'visits_val': r_vis['metrics'],
            'proof_val': r_prf['metrics'],
        }

    bs_samples = int(c['bootstrap']['samples'])
    bs_seed = int(c['bootstrap']['seed'])
    boot = {}
    for idx, sub in enumerate(('visits_val', 'all_val', 'proof_val')):
        boot[sub] = {
            'P_minus_H3': game_level_diff_bootstrap(per_game[sub]['P'], per_game[sub]['H3'],
                                                    bs_samples, bs_seed + 10 * idx),
            'P_minus_L1': game_level_diff_bootstrap(per_game[sub]['P'], per_game[sub]['L1'],
                                                    bs_samples, bs_seed + 10 * idx + 1),
            'L1_minus_H3': game_level_diff_bootstrap(per_game[sub]['L1'], per_game[sub]['H3'],
                                                     bs_samples, bs_seed + 10 * idx + 2),
        }

    mpath = root / c['e1']['manifest_path']
    vpath = root / c['models']['c5_value']['path']
    e1_cand = _run_e1_s400(mpath, root / cand['path'], vpath, args.device, 'P',
                           workers=int(getattr(args, 'workers', E1_WORKERS)))
    e1_base = _run_e1_s400(mpath, root / c['models']['H3']['path'], vpath, args.device, 'H3',
                           workers=int(getattr(args, 'workers', E1_WORKERS)))

    summary = {
        'models': model_results,
        'bootstrap': boot,
        'e1': {'candidate': e1_cand, 'baseline': e1_base},
    }
    rec = {
        'format': 'h7r-s400-policy-gate-eval-v1',
        **log_field(args, 'eval'),
        **stamp(sha, eid, guard.check()),
        'status': 'EVALUATED',
        'summary': summary,
    }
    p1.publish(out, rec)
    return rec


def gate(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'gate')
    trec = committed_record(root, c['output']['train'], 'train record', eid)
    erec = committed_record(root, c['output']['eval'], 'eval record', eid)
    out = root / c['output']['gate']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c,
                  [*c['sources'], c['output']['train'], c['output']['eval']])
    decision = judge_gate(trec.get('verdict', 'NO_CANDIDATE'), erec.get('summary'))
    rec = {
        'format': 'h7r-s400-policy-gate-gate-v1',
        **log_field(args, 'gate'),
        **stamp(sha, eid, guard.check()),
        **decision,
    }
    p1.publish(out, rec)
    return rec


def check_stamp(c: dict, eid: str, rec: dict, stage: str, root, contract_rel: str = CONTRACT) -> None:
    rel = c['output'][stage]
    git = rec.get('git') or {}
    require(rec.get('format') == f'h7r-s400-policy-gate-{stage}-v1' and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{rel}: not a {stage} record of this experiment from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{rel}: contract file SHA mismatch at commit {git["commit"][:12]}')
    then = json.loads(text)
    require(experiment_sha256(then) == eid and then['approved'].get(stage) is True,
            f'{rel}: {stage} was not approved at its commit')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(args.contract, root)
    rel = c['output'][args.stage]
    rec = json.loads((root / rel).read_text(encoding='utf-8'))
    crel = contract_path(args.contract, root).relative_to(root).as_posix()
    check_stamp(c, eid, rec, args.stage, root, contract_rel=crel)
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'exit_code': 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd')
    for name in STAGES:
        p = sub.add_parser(name)
        p.add_argument('--contract', default=None)
        p.add_argument('--device', default='cuda')
        p.add_argument('--workers', type=int, default=E1_WORKERS)
        p.add_argument('--log-name', default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args()
    if not args.cmd:
        parser.error('command required')
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(body)}), flush=True)
        return
    fn = {'prepare': prepare, 'train': train, 'eval': evaluate_stage, 'gate': gate, 'verify': verify}[args.cmd]
    print(json.dumps(fn(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
