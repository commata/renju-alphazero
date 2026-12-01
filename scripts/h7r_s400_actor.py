"""R3-S400-ACTOR-1: S400 actor self-play loop keeping the exact c3-c5 VALUE_ONLY recipe
(docs/h7r/r3/R3-S400-ACTOR-1-draft.md).

    prepare  (approved.prepare) verify H3/c5 models, c1_value.json, H6 v3 replay cache, seeds, and empty runs dir
    suites   (approved.suites)  build or check the fixed-order S400 suites (O1-confirm-b2 -> O1-dev-e -> O1-dev-f)
    next     (approved.loop)    report the next step (run / record / done) as JSON
    step     (approved.loop)    run one cycle step (--cycle K --name selfplay|labels|cache|train|arena-contract|arena)
    verify   re-verify prepare, suites, or one cycle step record against its commit, approval, and raw artifacts
    files    list the commit paths for one cycle step

Option B (confirmed): each cycle's Arena plays both primary S400 arms (O1-dev-e/f, 300 pairs each; drives the
progression rule) and descriptive S50 arms (O1-dev-e/f, 300 pairs each; descriptive only, never in the rule).
Development experiment only; END_STRONGER only selects a candidate for an independent confirmation contract.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_budget as b1  # noqa: E402
import h7r_eval as cli  # noqa: E402
import h7r_p1 as p1  # noqa: E402
import h7r_s400_arena as sa  # noqa: E402
import h7r_s400_suites as s400_suites  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402
from hybrid import h7r_eval as ev  # noqa: E402
from hybrid import h7r_eval_v2 as ev2  # noqa: E402
from hybrid import h7r_openings as op  # noqa: E402
from hybrid import h7r_seeds as v2_seeds  # noqa: E402
from hybrid.progress import Progress, run_chunks  # noqa: E402

FORMAT = 'h7r-s400-actor-contract-v1'
CONTRACT_ID = 'R3-S400-ACTOR-1'
D = 'docs/h7r/r3/R3-S400-ACTOR-1'
CONTRACT = f'{D}/actor-contract.json'
RUNS = 'runs/h7r/R3-S400-ACTOR-1'
STAGES = ('prepare', 'suites', 'loop')
CYCLE_STEPS = ('selfplay', 'labels', 'cache', 'train', 'arena-contract', 'arena')
MAX_CYCLES = 3
GAMES = 1000
FACTOR = 8
S50_FACTOR = 1
SELFPLAY_WORKERS = 6
LABELS_WORKERS = 12
ARENA_WORKERS = 6
PAIRS = 300
DELTA = 0.02
BOOTSTRAP_SEED = 20261251
STATS = {'alpha_one_sided': 0.025,
         'bootstrap': {'samples': 20_000, 'seed': BOOTSTRAP_SEED, 'method': 'percentile', 'unit': 'opening pair'}}
SELFPLAY_SEEDS = (8812, 8813, 8814)
SUITE_NAMES = ('O1-dev-e', 'O1-dev-f')
SUITE_PATHS = {'O1-dev-e': 'docs/h7r/suites/O1-dev-e.json', 'O1-dev-f': 'docs/h7r/suites/O1-dev-f.json'}
ARENA_S400_SEEDS = {
    1: {'O1-dev-e': 9118, 'O1-dev-f': 9119},
    2: {'O1-dev-e': 9120, 'O1-dev-f': 9121},
    3: {'O1-dev-e': 9122, 'O1-dev-f': 9123},
}
ARENA_S50_SEEDS = {
    1: {'O1-dev-e': 9124, 'O1-dev-f': 9125},
    2: {'O1-dev-e': 9126, 'O1-dev-f': 9127},
    3: {'O1-dev-e': 9128, 'O1-dev-f': 9129},
}
H3_PATH = 'runs/h3_policy_64x4/best.pt'
C5_VALUE_PATH = 'runs/h7c/c5/value/best.pt'
VALUE_CONFIG_PATH = 'configs/h7c/c1_value.json'
VALUE_CONFIG_SHA = 'd151bc73923549e1e68787a98b676483a21dbda6f89258f01c9768609311aaa0'
REPLAY_CACHE_DIR = 'data/tactical/h6/value_cache_v3'
REPLAY_ANCHOR_SHA = 'b80f617f203b7bf1a579ff48a1056fe4d54fa2b1718818d5d83187a7ecda5084'
TRAINING_SEED = 20261025
C5_PROBE_FILES = (
    'tests/fixtures/stage7_probes_defense_v1.json',
    'tests/fixtures/stage7_probes_v1.json',
    'tests/fixtures/v8_budget_probes_v1.json',
    'tests/fixtures/v8c_divergence_probes_v1.json',
    'tests/fixtures/v8c_root_probes_v1.json',
    'tests/fixtures/vct_probes_v1.json',
    'docs/mcts-v8-results/probe_web_v8_loss_20261007.json',
    'docs/mcts-v8-results/e1/e1_manifest.json',
    'docs/mcts-v8-results/e1h/e1h_manifest.json',
    'docs/mcts-v8-results/e1s/e1s_manifest.json',
    'docs/h6/h6_fresh_dev_probes_v1.json',
    'docs/h6/h6_fresh_dev_probes_v2.json',
    'docs/h6/h6_fresh_final_probes_v1.json',
)
LABELS_SETTINGS = {
    'from_ply': 5, 'outcome_weight': 0.1, 'proof_weight': 1.0, 'prove_losses': False, 'vct1': False,
    'probe_game_min_ply': 4, 'fast': 'fast4', 'split_salt': 'h7c-v1', 'val_fraction': 0.05, 'workers': LABELS_WORKERS,
    'probe_files': list(C5_PROBE_FILES),
}
C5_REF_RECORDS = (
    'docs/h7c/c5/decision.json',
    'docs/h7c/c5/selfplay_c5_seed8805.json',
    'docs/h7c/c5/labels_c5_report.json',
    'docs/h7c/c5/value_record.json',
    'docs/h7c/c5/value_best.json',
)
SOURCES = (
    'scripts/h7r_s400_actor.py',
    'scripts/h7r_s400_suites.py',
    'src/hybrid/h7r_suite_seeds_s400.py',
    'scripts/h7c_selfplay.py',
    'scripts/h7c_labels.py',
    'scripts/build_h6_value_cache.py',
    'src/hybrid/h6_value_cache.py',
    'scripts/h7c_train_value.py',
    'src/hybrid/h7c_train.py',
    'scripts/h7c_budget.py',
    'scripts/h7c_arena.py',
    'scripts/h7r_budget.py',
    'scripts/h7r_s400_arena.py',
    'scripts/h7r_eval.py',
    'scripts/h7r_p1.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_eval_v2.py',
    'src/hybrid/h7r_openings.py',
)
KEYS = {
    'format', 'contract_id', 'status', 'approved', 'purpose', 'basis', 'draft', 'single_variable_change',
    'start', 'cycles', 'training', 'suites', 'arena', 'rules', 'seeds', 'stages', 'output', 'sources', 'scope',
}
SEED_KEY = re.compile(r'"(?:seed|run_seed|base_seed|confirm_seed|arena_seed)": (\d+)')


def contract_path(path, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def arena_id(k: int) -> str:
    return f'R3-S400-ACTOR-ARENA-{k}'


def arena_contract_path(k: int) -> str:
    return f'docs/h7r/contracts-v2/{arena_id(k)}.json'


def arm_name(suite_name: str, k: int, budget_tag: str) -> str:
    return f'{suite_name}_V{k}_{budget_tag}_vs_champion_{budget_tag}'


def cdir(k: int) -> str:
    return f'{D}/c{k}'


def rdir(k: int) -> str:
    return f'{RUNS}/c{k}'


def step_record_path(k: int, step_name: str) -> str:
    return f'{cdir(k)}/judge.json' if step_name == 'arena' else f'{cdir(k)}/{step_name}.json'


def verified_probe_files(root: Path = ROOT) -> list[Path]:
    """Assert that h7c_labels.default_probe_files(root) matches the exact 13 probe files of c5."""
    import h7c_labels as lab

    root = Path(root)
    paths = lab.default_probe_files(root)
    rels = [Path(p).resolve().relative_to(root.resolve()).as_posix()
            if Path(p).resolve().is_relative_to(root.resolve()) else str(p) for p in paths]
    require(rels == list(C5_PROBE_FILES),
            f'default_probe_files differs from pinned c5 13-file list: got {rels!r}')
    c5_rep = json.loads((root / 'docs/h7c/c5/labels_c5_report.json').read_text(encoding='utf-8'))
    require(c5_rep.get('probe_files') == list(C5_PROBE_FILES),
            'C5_PROBE_FILES differs from docs/h7c/c5/labels_c5_report.json')
    return paths


def contract_body(root=ROOT, sources=SOURCES) -> dict:
    root = Path(root)
    verified_probe_files(root)
    c5_val_rec = json.loads((root / 'docs/h7c/c5/value_record.json').read_text(encoding='utf-8'))
    c5_dec = json.loads((root / 'docs/h7c/c5/decision.json').read_text(encoding='utf-8'))
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in STAGES},
        'purpose': 'R3 development experiment: from H3 + c5, keep the exact c3-c5 VALUE_ONLY recipe and change only '
                   'the self-play actor search budget from S50 to S400 (factor 8), evaluating primarily at S400 '
                   '(plus descriptive S50 Option B) on fresh suites O1-dev-e/f for at most 3 cycles; never a promotion',
        'basis': {
            'survey': 'docs/h7r/research/RL-SURVEY-1.md',
            'c5_records': {Path(rel).name: {'path': rel, 'sha256': file_sha256(root / rel)} for rel in C5_REF_RECORDS},
            'historical_caveat': 'c3-c5 PROMOTE used 50-pair non-inferiority (score > 0.50, lower >= -0.05; c5 was '
                                 '0.515, lower -0.03), not proven superiority; 600-pair END_STRONGER (lower > 0) has '
                                 '~2%p half-width and low power for smaller per-cycle gains',
        },
        'draft': {'path': f'{D}-draft.md'},
        'single_variable_change': {
            'changed': 'self-play actor search budget factor 1 (S50: 50/100) -> factor 8 (S400: 400/800) via '
                       'h7c_budget.make_budget_agent(factor=8); no separate S400 retarget step',
            'unchanged': 'c3-c5 VALUE_ONLY selfplay, labels, cache, training config (c1_value.json), 1 seed/cycle, '
                         '50:50 H6 v3 replay, and checkpoint selection rule',
        },
        'start': {
            'policy': {
                'path': H3_PATH,
                'policy_checkpoint_sha256': c5_dec['parent']['policy_checkpoint_sha256'],
                'policy_metadata_sha256': c5_dec['parent']['policy_metadata_sha256'],
            },
            'value': {
                'path': C5_VALUE_PATH,
                'value_checkpoint_sha256': c5_val_rec['candidate']['checkpoint_sha256'],
                'value_metadata_sha256': c5_val_rec['candidate']['metadata_sha256'],
            },
            'champion': 'H3 policy + c5 value (also fixed Arena opponent of every cycle)',
        },
        'cycles': {
            'max': MAX_CYCLES,
            'selfplay': {
                'games': GAMES, 'workers': SELFPLAY_WORKERS, 'device': 'cuda',
                'actor_budget_factor': FACTOR, 'actor_budget_name': f'S{50 * FACTOR}',
                'opening_rule': {'random_plies': 2, 'radius': 2},
                'sampling': {'format': 'h7c-sampling-v1', 'plies': 4, 'temperature': 1.0},
                'target_format': 'h7c-target-v1',
                'actor_model': 'H3 policy + value selected in cycle k-1 (cycle 1: c5)',
            },
            'labels': LABELS_SETTINGS,
            'data': 'each cycle trains on its own 1,000 self-play games only',
        },
        'training': {
            'mode': 'VALUE_ONLY',
            'trainer': 'scripts/h7c_train_value.py',
            'config_path': VALUE_CONFIG_PATH,
            'config_sha256': file_sha256(root / VALUE_CONFIG_PATH),
            'seeds_per_cycle': 1,
            'seed': TRAINING_SEED,
            'mix': 'cycle:replay = 50:50 per epoch',
            'replay_cache': REPLAY_CACHE_DIR,
            'replay_anchor_labels_sha256': REPLAY_ANCHOR_SHA,
            'frozen': {'policy': 'H3', 'trunk_frozen': True, 'policy_head_frozen': True},
            'selection': 'among 10 evenly spaced evaluations, eligible = replay_val.weighted_mse <= 1.05 * '
                         'parent.replay_val.weighted_mse; best = lowest objective = 0.5 * (cycle_val.weighted_mse + '
                         'replay_val.weighted_mse) (first on tie); none: NO_CANDIDATE',
        },
        'suites': {
            'order_record': s400_suites.RECORD,
            'seed_policy': 'h7r-suite-seeds-s400',
            'specs': [
                {'name': 'O1-dev-e', 'path': SUITE_PATHS['O1-dev-e'], 'pairs': PAIRS, 'suite_seed': 202612012},
                {'name': 'O1-dev-f', 'path': SUITE_PATHS['O1-dev-f'], 'pairs': PAIRS, 'suite_seed': 202612013},
            ],
            'use': 'development only; never a confirmation',
        },
        'arena': {
            'primary_s400': {
                'tested_budget_factor': FACTOR, 'opponent_budget_factor': FACTOR, 'budget_name': 'S400',
                'workers': ARENA_WORKERS, 'device': 'cuda', 'pairs_per_suite': PAIRS,
                'stats': {'suite_weights': '50:50 fixed', **STATS},
                'comparability_note': 'not directly comparable to historical H7-c c3-c8 S50 50-pair Arena records',
            },
            'descriptive_s50': {
                'enabled': True, 'option': 'B',
                'tested_budget_factor': S50_FACTOR, 'opponent_budget_factor': S50_FACTOR, 'budget_name': 'S50',
                'workers': ARENA_WORKERS, 'device': 'cuda', 'pairs_per_suite': PAIRS,
                'role': 'descriptive only; NEVER enters progression rules (CONTINUE / STOP_REGRESSION / END_STRONGER)',
            },
        },
        'rules': {
            'delta': DELTA,
            'max_cycles': MAX_CYCLES,
            'table': [
                'train NO_CANDIDATE: END_NO_CANDIDATE',
                'primary S400 illegal move (tested > 0 or opponent illegal pairs): STOP_ILLEGAL',
                'primary S400 lower > 0: END_STRONGER (independent confirmation required before promotion or R4)',
                'primary S400 upper < -0.02: STOP_REGRESSION (do not run next self-play with that model)',
                'otherwise, k < 3: CONTINUE',
                'otherwise, k = 3: END_BUDGET',
            ],
            'multiplicity': 'at most 3 STRONGER tests at nominal one-sided 2.5% each (union bound ~7.5%)',
        },
        'seeds': {
            'selfplay_run': list(SELFPLAY_SEEDS),
            'suite': {'O1-dev-e': 202612012, 'O1-dev-f': 202612013},
            'training': [TRAINING_SEED, TRAINING_SEED, TRAINING_SEED],
            'arena_s400': {str(k): v for k, v in ARENA_S400_SEEDS.items()},
            'arena_s50_descriptive': {str(k): v for k, v in ARENA_S50_SEEDS.items()},
            'bootstrap': BOOTSTRAP_SEED,
        },
        'stages': {
            'prepare': 'verify models, c5 config, replay cache, seeds, and empty runs directory',
            'suites': 'build or check the fixed-order S400 opening suites (O1-confirm-b2 -> O1-dev-e -> O1-dev-f)',
            'loop': 'one approval for at most 3 cycles; every step committed on its own; next cycle requires '
                    'committed CONTINUE and verified candidate SHA',
        },
        'output': {
            'prepare': f'{D}/prepare.json',
            'suites': f'{D}/suites.json',
            'cycle': f'{D}/c{{k}}/<step>.json',
            'judge': f'{D}/c{{k}}/judge.json',
            'runs': f'{RUNS}/c{{k}}',
            'arena_contract': 'docs/h7r/contracts-v2/R3-S400-ACTOR-ARENA-{k}.json',
        },
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in sources],
        'scope': 'development only: no champion change, confirmation, promotion, or formal R4',
    }


def experiment_sha256(c: dict) -> str:
    return p1.experiment_sha256(c)


def load_contract(path=None, root=ROOT, stage=None, *, check_sources=True) -> tuple[dict, str, str]:
    root = Path(root)
    path = contract_path(path, root)
    c = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(c, dict) and set(c) == KEYS, f'{path}: contract keys differ')
    require(c['format'] == FORMAT and c['contract_id'] == CONTRACT_ID and c['status'] == 'fixed',
            f'{path}: not the fixed {CONTRACT_ID} contract')
    a = c['approved']
    require(isinstance(a, dict) and list(a) == list(STAGES) and all(type(v) is bool for v in a.values()),
            f'{path}: approved flags')
    for i, s in enumerate(STAGES):
        if a[s]:
            require(all(a[x] for x in STAGES[:i]), f'{path}: {s} approved before {list(STAGES[:i])}')
    require(c['cycles']['max'] == MAX_CYCLES and c['cycles']['selfplay']['actor_budget_factor'] == FACTOR
            and c['cycles']['selfplay']['games'] == GAMES and c['cycles']['labels'] == LABELS_SETTINGS
            and c['training']['config_sha256'] == VALUE_CONFIG_SHA and c['training']['seed'] == TRAINING_SEED
            and c['training']['seeds_per_cycle'] == 1 and c['arena']['descriptive_s50']['enabled'] is True
            and c['seeds']['selfplay_run'] == list(SELFPLAY_SEEDS)
            and c['rules']['delta'] == DELTA,
            f'{path}: core contract parameters differ')
    if check_sources:
        changed = [r['path'] for r in c['sources'] if file_sha256(root / r['path']) != r['sha256']]
        require(not changed, f'checkout differs from pinned sources: {changed}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[stage] is True, f'{path}: {stage} is not approved')
    return c, file_sha256(path), experiment_sha256(c)


def stamp(sha, eid, git) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def log_field(args, prefix: str) -> dict:
    name = getattr(args, 'log_name', None)
    if name is None:
        return {}
    require(re.fullmatch(rf'{prefix}-[A-Za-z0-9]+\.log', name) is not None, f'--log-name {name!r}')
    return {'log_name': name}


def committed_record(root, rel, what, eid) -> dict:
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: {what} is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: {what} is of another experiment')
    return rec


def used_seeds(root) -> dict:
    root = Path(root)
    want = set(SELFPLAY_SEEDS)
    for table in (ARENA_S400_SEEDS, ARENA_S50_SEEDS):
        for pair in table.values():
            want.update(pair.values())
    hits = {}
    for path in (root / 'docs').rglob('*.json'):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(D + '/') or rel == f'{D}-draft.json' or rel.startswith('docs/h7r/contracts-v2/R3-S400-ACTOR-ARENA-'):
            continue
        for s in sorted({int(x) for x in SEED_KEY.findall(path.read_text(errors='ignore'))} & want):
            hits.setdefault(s, []).append(rel)
    return hits


# --- prepare & suites ---------------------------------------------------------------------------------------------

def prepare(args, root=ROOT, log=print) -> dict:
    import h7c_selfplay as sp
    from hybrid import h7r_suite_seeds_s400 as s400_seeds

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'prepare')
    out = root / c['output']['prepare']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, [VALUE_CONFIG_PATH, *C5_REF_RECORDS])
    require(not any(s400_seeds.conflicts().values()), f'suite seed conflict: {s400_seeds.conflicts()}')
    verified_probe_files(root)
    for s in SELFPLAY_SEEDS:
        sp.check_seeds(s, 1, [0])
    for table in (ARENA_S400_SEEDS, ARENA_S50_SEEDS):
        for pair in table.values():
            for s in pair.values():
                v2_seeds.check_arena_seed(s)
    hits = used_seeds(root)
    require(not hits, f'seeds already used in docs: {hits}')
    champ = {'policy': H3_PATH, 'value': C5_VALUE_PATH, 'identity': {
        'policy_checkpoint_sha256': c['start']['policy']['policy_checkpoint_sha256'],
        'policy_metadata_sha256': c['start']['policy']['policy_metadata_sha256'],
        'value_checkpoint_sha256': c['start']['value']['value_checkpoint_sha256'],
        'value_metadata_sha256': c['start']['value']['value_metadata_sha256'],
    }}
    models = sa.check_models({'models': {'champion': champ}}, root)
    rm = json.loads((root / REPLAY_CACHE_DIR / 'manifest.json').read_text(encoding='utf-8'))
    require(rm.get('labels_sha256') == REPLAY_ANCHOR_SHA, f'{REPLAY_CACHE_DIR}: replay anchor mismatch')
    rpath = root / RUNS
    left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                  if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
    require(not left, f'{RUNS} is not empty: {left}')
    rec = {
        'format': 'h7r-s400-actor-prepare-v1', **log_field(args, 'prepare'), **stamp(sha, eid, guard.check()),
        'passed': True, 'models': models, 'replay_anchor_labels_sha256': rm['labels_sha256'],
        'value_config_sha256': file_sha256(root / VALUE_CONFIG_PATH),
    }
    p1.publish(out, rec)
    log(f'[s400-actor] prepare PASS -> {out}', flush=True)
    return rec


def suites(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'suites')
    committed_record(root, c['output']['prepare'], 'prepare record', eid)
    out = root / c['output']['suites']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['prepare']])
    rec_path = root / s400_suites.RECORD
    if rec_path.is_file():
        checked = s400_suites.check(root=root, log=log)
        action = 'checked_existing'
    else:
        s400_suites.build(argparse.Namespace(by='actor', skip_auth_for_tests=False), root=root, log=log)
        checked = s400_suites.check(root=root, log=log)
        action = 'built'
    rec = {
        'format': 'h7r-s400-actor-suites-v1', **log_field(args, 'suites'), **stamp(sha, eid, guard.check()),
        'action': action,
        'suites_record_path': s400_suites.RECORD,
        'suites_record_sha256': checked['record_sha256'],
        'suites': {'O1-dev-e': checked['suites']['dev-e'], 'O1-dev-f': checked['suites']['dev-f']},
    }
    p1.publish(out, rec)
    log(f'[s400-actor] suites PASS ({action}) -> {out}', flush=True)
    return rec


# --- loop state & cycle actor -------------------------------------------------------------------------------------

def cycle_parent_value(c: dict, eid: str, k: int, root: Path) -> dict:
    """Value model (path + checkpoint/metadata SHA) used as cycle k actor and training parent."""
    if k == 1:
        return dict(c['start']['value'])
    prev_judge = committed_record(root, step_record_path(k - 1, 'arena'), f'c{k - 1} judge', eid)
    require(prev_judge['decision'] == 'CONTINUE', f'c{k - 1} judge ended {prev_judge["decision"]}')
    prev_train = committed_record(root, step_record_path(k - 1, 'train'), f'c{k - 1} train', eid)
    require(prev_train['verdict'] == 'CANDIDATE', f'c{k - 1} train had no candidate')
    vpath = f'{rdir(k - 1)}/value/best.pt'
    mpath = f'{rdir(k - 1)}/value/best.json'
    require(file_sha256(root / vpath) == prev_train['candidate']['checkpoint_sha256']
            and file_sha256(root / mpath) == prev_train['candidate']['metadata_sha256'],
            f'c{k - 1} value files do not match committed train record')
    return {
        'path': vpath,
        'value_checkpoint_sha256': prev_train['candidate']['checkpoint_sha256'],
        'value_metadata_sha256': prev_train['candidate']['metadata_sha256'],
    }


def next_state(c: dict, eid: str, root: Path) -> dict:
    for k in range(1, MAX_CYCLES + 1):
        for s in CYCLE_STEPS:
            rel = step_record_path(k, s)
            p = root / rel
            if not p.is_file():
                return {'action': 'run', 'cycle': k, 'step': s, 'record': rel}
            if not committed(p, root):
                return {'action': 'record', 'cycle': k, 'step': s, 'record': rel}
            rec = json.loads(p.read_text(encoding='utf-8'))
            require(rec.get('experiment_sha256') == eid, f'{rel}: another experiment')
            if s == 'train' and rec.get('verdict') == 'NO_CANDIDATE':
                return {'action': 'done', 'cycle': k, 'decision': 'END_NO_CANDIDATE'}
            if s == 'arena' and rec.get('decision') != 'CONTINUE':
                return {'action': 'done', 'cycle': k, 'decision': rec.get('decision')}
    return {'action': 'done', 'cycle': MAX_CYCLES, 'decision': 'END_BUDGET'}


# --- S400 self-play worker & cycle steps --------------------------------------------------------------------------

def _s400_selfplay_chunk(tasks: list[dict]) -> list[dict]:
    import h7c_budget as hb
    import h7c_selfplay as sp

    out = []
    for task in tasks:
        pol, val, dev, fac = task['policy'], task['value'], task['device'], task['factor']
        out.append(sp.play_game(task, make_agent=lambda seed: hb.make_budget_agent(fac, pol, val, seed, dev),
                                max_plies=task.get('max_plies')))
    return out


def step_selfplay(c: dict, sha: str, eid: str, k: int, args, root: Path, log=print) -> dict:
    import h7c_selfplay as sp

    b1.no_cublas()
    require(args.device == 'cuda', 'selfplay runs on cuda only')
    out = root / step_record_path(k, 'selfplay')
    require(not out.exists(), f'{out} exists')
    parent_v = cycle_parent_value(c, eid, k, root)
    models = {
        'policy_checkpoint_sha256': c['start']['policy']['policy_checkpoint_sha256'],
        'policy_metadata_sha256': c['start']['policy']['policy_metadata_sha256'],
        'value_checkpoint_sha256': parent_v['value_checkpoint_sha256'],
        'value_metadata_sha256': parent_v['value_metadata_sha256'],
    }
    sa.check_models({'models': {'actor': {'policy': H3_PATH, 'value': parent_v['path'], 'identity': models}}}, root)
    run_seed = SELFPLAY_SEEDS[k - 1]
    sp.check_seeds(run_seed, k, list(range(GAMES)))
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['prepare'], c['output']['suites']])
    git = guard.start['git']
    identity = {**sp.run_identity(k, run_seed, models, args.device), 'generator_git': git,
                'actor_budget_factor': FACTOR, 'actor_budget_name': f'S{50 * FACTOR}'}
    jsonl = root / rdir(k) / 'selfplay.jsonl'
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    finished = sp.load_finished(jsonl, identity, log=log)
    todo = [
        {'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(run_seed, k, i),
         'opening_seed': sp.opening_seed(run_seed, k, i), 'policy': str(root / H3_PATH),
         'value': str(root / parent_v['path']), 'device': args.device, 'factor': FACTOR}
        for i in range(GAMES) if i not in finished
    ]
    log(f'[s400-actor] c{k} selfplay S400: {GAMES} games ({len(finished)} done), seed {run_seed}', flush=True)
    started = perf_counter()
    if todo:
        threads = getattr(args, 'threads_for_tests', False)
        pool_of = (lambda: ThreadPoolExecutor(max_workers=1)) if threads else (
            lambda: ProcessPoolExecutor(max_workers=SELFPLAY_WORKERS, mp_context=get_context('spawn')))
        with jsonl.open('a', encoding='utf-8') as fh, pool_of() as pool:
            def keep(_, rows):
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['game_index']] = row
                fh.flush()
            run_chunks(pool, _s400_selfplay_chunk, [[t] for t in todo],
                       Progress(f'actor-c{k}-sp', len(todo), 'games'), len, unit_name='games', on_result=keep)
    games = [finished[i] for i in range(GAMES)]
    rec = {
        'format': 'h7r-s400-actor-selfplay-v1', **log_field(args, f'c{k}-selfplay'), **stamp(sha, eid, guard.check()),
        'cycle': k, 'run_seed': run_seed, 'actor_budget_factor': FACTOR, 'models': models,
        'jsonl': jsonl.relative_to(root).as_posix(), 'jsonl_sha256': file_sha256(jsonl),
        'games': len(games), 'wall_seconds': round(perf_counter() - started, 1),
        'summary': sp.summarize(games),
    }
    p1.publish(out, rec)
    return rec


def step_labels(c: dict, sha: str, eid: str, k: int, args, root: Path, log=print) -> dict:
    import h7c_labels as lab

    sp_rec = committed_record(root, step_record_path(k, 'selfplay'), f'c{k} selfplay', eid)
    out = root / step_record_path(k, 'labels')
    require(not out.exists(), f'{out} exists')
    guard = Guard(root, contract_path(args.contract, root), c, [step_record_path(k, 'selfplay')])
    gpath = root / sp_rec['jsonl']
    require(file_sha256(gpath) == sp_rec['jsonl_sha256'], 'selfplay JSONL changed')
    v_out = root / rdir(k) / 'value_rows.jsonl.gz'
    p_out = root / rdir(k) / 'policy_rows.jsonl.gz'
    r_out = root / rdir(k) / 'labels_report.json'
    require(not v_out.exists() and not p_out.exists(), f'{v_out} or {p_out} exists')
    workers = getattr(args, 'workers', LABELS_WORKERS)
    probe_files = verified_probe_files(root)
    rows, policy, summary = lab.build(
        lab.read_games([gpath]), probes=lab.probe_positions(probe_files, root),
        from_ply=LABELS_SETTINGS['from_ply'], outcome_weight=LABELS_SETTINGS['outcome_weight'],
        proof_weight=LABELS_SETTINGS['proof_weight'], prove_losses=LABELS_SETTINGS['prove_losses'],
        vct1=LABELS_SETTINGS['vct1'], probe_game_min_ply=LABELS_SETTINGS['probe_game_min_ply'],
        workers=workers, fast=LABELS_SETTINGS['fast'],
    )
    settings = {k_: LABELS_SETTINGS[k_] for k_ in (
        'from_ply', 'outcome_weight', 'proof_weight', 'prove_losses', 'vct1', 'probe_game_min_ply', 'fast',
    )}
    payload = {
        'format': lab.FORMAT,
        'value_row_format': rows[0].to_dict()['format'] if rows else None,
        'policy_row_format': lab.POLICY_FORMAT,
        'git_commit': guard.start['git']['commit'], 'git_dirty': guard.start['git']['dirty'],
        'games': [gpath.relative_to(root).as_posix()],
        'settings': settings,
        'split': {'salt': lab.SPLIT_SALT, 'fractions': dict(lab.SPLIT_FRACTIONS)},
        'probe_files': [Path(p).resolve().relative_to(root.resolve()).as_posix()
                        if Path(p).resolve().is_relative_to(root.resolve()) else str(p) for p in probe_files],
        'summary': summary,
    }
    lab.write_atomic(
        {v_out: [lab.value_row_dict(r) for r in rows], p_out: policy},
        (r_out, json.dumps(payload, indent=1) + '\n'),
    )
    rec = {
        'format': 'h7r-s400-actor-labels-v1', **log_field(args, f'c{k}-labels'), **stamp(sha, eid, guard.check()),
        'cycle': k, 'selfplay_sha256': sp_rec['jsonl_sha256'],
        'value_rows': v_out.relative_to(root).as_posix(), 'value_rows_sha256': file_sha256(v_out),
        'policy_rows': p_out.relative_to(root).as_posix(), 'policy_rows_sha256': file_sha256(p_out),
        'report_sha256': file_sha256(r_out), 'settings': settings, 'summary': summary,
    }
    p1.publish(out, rec)
    return rec


def step_cache(c: dict, sha: str, eid: str, k: int, args, root: Path, log=print) -> dict:
    from hybrid.h6_value_cache import build_value_cache

    l_rec = committed_record(root, step_record_path(k, 'labels'), f'c{k} labels', eid)
    out = root / step_record_path(k, 'cache')
    require(not out.exists(), f'{out} exists')
    guard = Guard(root, contract_path(args.contract, root), c, [step_record_path(k, 'labels')])
    vpath = root / l_rec['value_rows']
    require(file_sha256(vpath) == l_rec['value_rows_sha256'], 'value_rows changed')
    c_out = root / rdir(k) / 'value_cache'
    require(not (c_out / 'manifest.json').exists(), f'{c_out} already holds a cache')
    workers = getattr(args, 'workers', LABELS_WORKERS)
    manifest = build_value_cache(vpath, c_out, workers=workers, git_commit=guard.start['git']['commit'])
    mpath = c_out / 'manifest.json'
    rec = {
        'format': 'h7r-s400-actor-cache-v1', **log_field(args, f'c{k}-cache'), **stamp(sha, eid, guard.check()),
        'cycle': k, 'value_rows_sha256': l_rec['value_rows_sha256'],
        'cache_dir': c_out.relative_to(root).as_posix(),
        'manifest_sha256': file_sha256(mpath), 'manifest': manifest,
    }
    p1.publish(out, rec)
    return rec


def step_train(c: dict, sha: str, eid: str, k: int, args, root: Path, log=print) -> dict:
    import h7c_train_value as tv

    l_rec = committed_record(root, step_record_path(k, 'labels'), f'c{k} labels', eid)
    c_rec = committed_record(root, step_record_path(k, 'cache'), f'c{k} cache', eid)
    out = root / step_record_path(k, 'train')
    require(not out.exists(), f'{out} exists')
    require(args.device == 'cuda', 'value training runs on cuda only')
    parent_v = cycle_parent_value(c, eid, k, root)
    guard = Guard(root, contract_path(args.contract, root), c, [
        VALUE_CONFIG_PATH, step_record_path(k, 'labels'), step_record_path(k, 'cache'),
    ])
    v_dir = root / rdir(k) / 'value'
    targs = argparse.Namespace(
        cycle=k, parent=str(root / parent_v['path']), cycle_cache=str(root / c_rec['cache_dir']),
        cycle_rows=str(root / l_rec['value_rows']), replay_cache=str(root / REPLAY_CACHE_DIR),
        config=str(root / VALUE_CONFIG_PATH), out_dir=str(v_dir), device=args.device,
        recipe_decision=None, allow_dirty=getattr(args, 'allow_dirty_for_tests', False),
        allow_stand_in=getattr(args, 'allow_stand_in_for_tests', False),
    )
    trec = tv.run(targs, log=log)
    rec = {
        'format': 'h7r-s400-actor-train-v1', **log_field(args, f'c{k}-train'), **stamp(sha, eid, guard.check()),
        'cycle': k, 'parent_value': parent_v, 'config_sha256': file_sha256(root / VALUE_CONFIG_PATH),
        'verdict': trec['verdict'], 'best': trec.get('best'), 'parent_val': trec.get('parent_val'),
        'evaluations': trec.get('evaluations'), 'candidate': trec.get('candidate'),
        'value_record_sha256': file_sha256(v_dir / 'record.json'),
    }
    p1.publish(out, rec)
    return rec


def arena_contract_body(c: dict, eid: str, k: int, srec: dict, trec: dict) -> dict:
    require(trec['verdict'] == 'CANDIDATE', f'c{k} train has no candidate')
    cand_id = {
        'policy_checkpoint_sha256': c['start']['policy']['policy_checkpoint_sha256'],
        'policy_metadata_sha256': c['start']['policy']['policy_metadata_sha256'],
        'value_checkpoint_sha256': trec['candidate']['checkpoint_sha256'],
        'value_metadata_sha256': trec['candidate']['metadata_sha256'],
    }
    champ_id = {
        'policy_checkpoint_sha256': c['start']['policy']['policy_checkpoint_sha256'],
        'policy_metadata_sha256': c['start']['policy']['policy_metadata_sha256'],
        'value_checkpoint_sha256': c['start']['value']['value_checkpoint_sha256'],
        'value_metadata_sha256': c['start']['value']['value_metadata_sha256'],
    }
    models = {
        f'V{k}': {'policy': H3_PATH, 'value': f'{rdir(k)}/value/best.pt', 'identity': cand_id},
        'champion': {'policy': H3_PATH, 'value': C5_VALUE_PATH, 'identity': champ_id},
    }
    arms = []
    for sname in SUITE_NAMES:
        sref = {'path': srec['suites'][sname]['path'], 'sha256': srec['suites'][sname]['sha256']}
        arms.append({
            'name': arm_name(sname, k, 'S400'),
            'tested': {'model': f'V{k}', 'budget': FACTOR},
            'opponent': {'model': 'champion', 'budget': FACTOR},
            'pairs': PAIRS, 'seed': ARENA_S400_SEEDS[k][sname], 'suite': sref,
        })
        arms.append({
            'name': arm_name(sname, k, 'S50'),
            'tested': {'model': f'V{k}', 'budget': S50_FACTOR},
            'opponent': {'model': 'champion', 'budget': S50_FACTOR},
            'pairs': PAIRS, 'seed': ARENA_S50_SEEDS[k][sname], 'suite': sref,
        })
    return {
        'format': ev2.CONTRACT_FORMAT,
        'seed_policy': v2_seeds.POLICY,
        'contract_id': arena_id(k),
        'purpose': 'pilot',
        'status': 'fixed',
        'meaning': f'R3-S400-ACTOR-1 cycle {k} ({eid[:12]}): primary S400 + descriptive S50 (Option B); dev only',
        'models': models,
        'arms': arms,
        'stats': STATS,
        'actor': {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'cycle': k},
    }


def step_arena_contract(c: dict, sha: str, eid: str, k: int, args, root: Path, log=print) -> dict:
    srec = committed_record(root, c['output']['suites'], 'suites record', eid)
    trec = committed_record(root, step_record_path(k, 'train'), f'c{k} train', eid)
    out = root / step_record_path(k, 'arena-contract')
    apath = root / arena_contract_path(k)
    require(not out.exists() and not apath.exists(), f'{out} or {apath} exists')
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['suites'], step_record_path(k, 'train')])
    body = arena_contract_body(c, eid, k, srec, trec)
    ev2.check_contract(body, apath, root, check_files=False)
    ev2.check_unique(body, apath, root)
    p1.publish(apath, body)
    rec = {
        'format': 'h7r-s400-actor-arena-contract-v1', **log_field(args, f'c{k}-arena-contract'),
        **stamp(sha, eid, guard.check()), 'cycle': k,
        'arena_contract_path': arena_contract_path(k), 'arena_contract_sha256': file_sha256(apath),
    }
    p1.publish(out, rec)
    return rec


def decide_cycle(p_s400: dict, k: int, *, illegal: bool) -> str:
    """Progression decision from PRIMARY S400 bounds only (descriptive S50 never enters this function)."""
    if illegal:
        return 'STOP_ILLEGAL'
    if p_s400['lower_one_sided'] > 0:
        return 'END_STRONGER'
    if p_s400['upper_one_sided'] < -DELTA:
        return 'STOP_REGRESSION'
    return 'CONTINUE' if k < MAX_CYCLES else 'END_BUDGET'


def _judge_block(tables: dict[str, dict], stats: dict = STATS) -> dict:
    strata = {name: [(p['pair_score'], 0.5, p['class_id']) for p in tables[name]['pairs']] for name in SUITE_NAMES}
    main = p1.stratified_bounds(strata, stats['bootstrap']['samples'], stats['bootstrap']['seed'],
                                stats['alpha_one_sided'], unit='opening')
    sens = p1.stratified_bounds(strata, stats['bootstrap']['samples'], stats['bootstrap']['seed'],
                                stats['alpha_one_sided'], unit='class')
    illegal = any(tables[n]['tested_illegal'] > 0 or not tables[n]['valid'] for n in SUITE_NAMES)
    return {
        'bounds': {'P': main['P'], 'unit': 'opening', 'units': {n: len(strata[n]) for n in SUITE_NAMES}},
        'reading': b1.label(main['P']),
        'sensitivity_class_level': {'P': sens['P'], 'reading': b1.label(sens['P'])},
        'per_suite': {n: ev.arm_summary(tables[n], stats) for n in SUITE_NAMES},
        'illegal': illegal,
    }


def step_arena(c: dict, sha: str, eid: str, k: int, args, root: Path, log=print) -> dict:
    import h7r_s400_rearena as ra
    from hybrid.h7r_ledger import publish_json

    b1.no_cublas()
    require(args.device == 'cuda', 'arena runs on cuda only')
    srec = committed_record(root, c['output']['suites'], 'suites record', eid)
    trec = committed_record(root, step_record_path(k, 'train'), f'c{k} train', eid)
    ac_rec = committed_record(root, step_record_path(k, 'arena-contract'), f'c{k} arena-contract', eid)
    apath = root / arena_contract_path(k)
    require(apath.is_file() and committed(apath, root) and file_sha256(apath) == ac_rec['arena_contract_sha256'],
            f'{apath}: not the committed arena contract')
    a_body, asha = ev2.load_contract(apath, root, check_files=False)
    require(a_body == json.loads(json.dumps(arena_contract_body(c, eid, k, srec, trec))),
            f'{apath}: differs from expected arena contract')
    out = root / step_record_path(k, 'arena')
    require(not out.exists(), f'{out} exists')
    guard = Guard(root, contract_path(args.contract, root), c, [
        c['output']['suites'], step_record_path(k, 'train'), step_record_path(k, 'arena-contract'), arena_contract_path(k),
    ])
    sa.check_models(a_body, root)
    threads = getattr(args, 'threads_for_tests', False)
    adir = root / rdir(k) / 'arena'
    adir.mkdir(parents=True, exist_ok=True)
    arm_shas = {}
    s400_tables, s50_tables = {}, {}
    for arm in a_body['arms']:
        ajson = adir / f"{arm['name']}.json"
        ajsonl = adir / f"{arm['name']}.jsonl"
        if ajson.is_file():
            arec = json.loads(ajson.read_text(encoding='utf-8'))
            require(arec.get('identity', {}).get('arena_contract_sha256') == asha
                    and len(arec.get('games', [])) == 2 * PAIRS,
                    f'{ajson}: arm record mismatch or incomplete')
        else:
            arec = ra.play_arm(a_body, asha, arm, root, args.device, ajsonl, log=log, threads_for_tests=threads)
            publish_json(ajson, arec)
        arm_shas[arm['name']] = file_sha256(ajson)
        sname = next(n for n in SUITE_NAMES if arm['name'].startswith(n + '_'))
        tbl = ev.pair_table(arec['games'], arec['openings'])
        if arm['tested']['budget'] == FACTOR:
            s400_tables[sname] = tbl
        else:
            s50_tables[sname] = tbl
    primary = _judge_block(s400_tables, STATS)
    descriptive_s50 = _judge_block(s50_tables, STATS)
    decision = decide_cycle(primary['bounds']['P'], k, illegal=primary['illegal'])
    rec = {
        'format': 'h7r-s400-actor-arena-v1', **log_field(args, f'c{k}-arena'), **stamp(sha, eid, guard.check()),
        'cycle': k, 'arena_contract_id': arena_id(k), 'arena_contract_sha256': asha,
        'arm_records_sha256': arm_shas, 'models': {m: v['identity'] for m, v in a_body['models'].items()},
        'primary_s400': primary,
        'descriptive_s50': {**descriptive_s50, 'role': 'descriptive only; excluded from progression decision'},
        'decision': decision,
        'rule': f'primary S400 lower > 0: END_STRONGER; upper < -{DELTA}: STOP_REGRESSION; else CONTINUE (cycle {k}/{MAX_CYCLES})',
        'scope': 'development reading; END_STRONGER only names a candidate for an independent confirmation',
    }
    p1.publish(out, rec)
    return rec


def files_of(k: int, step_name: str) -> list[str]:
    paths = [step_record_path(k, step_name)]
    if step_name == 'arena-contract':
        paths.append(arena_contract_path(k))
    return paths


def check_stamp(c: dict, eid: str, rec: dict, stage_for_approval: str, fmt: str, rel: str, root,
                contract_rel: str = CONTRACT) -> None:
    git = rec.get('git') or {}
    require(rec.get('format') == fmt and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{rel}: not a valid {fmt} record from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{rel}: contract file SHA mismatch')
    then = json.loads(text)
    require(experiment_sha256(then) == eid and then['approved'].get(stage_for_approval) is True,
            f'{rel}: {stage_for_approval} was not approved at its commit')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(args.contract, root)
    crel = contract_path(args.contract, root).relative_to(root).as_posix()
    if args.stage:
        rel = c['output'][args.stage]
        rec = json.loads((root / rel).read_text(encoding='utf-8'))
        check_stamp(c, eid, rec, args.stage, f'h7r-s400-actor-{args.stage}-v1', rel, root, contract_rel=crel)
        if args.stage == 'suites':
            s400_suites.check(root=root, log=lambda *a, **k: None)
        return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'exit_code': 0}
    k, s = args.cycle, args.name
    rel = step_record_path(k, s)
    rec = json.loads((root / rel).read_text(encoding='utf-8'))
    check_stamp(c, eid, rec, 'loop', f'h7r-s400-actor-{s}-v1', rel, root, contract_rel=crel)
    if s == 'arena':
        s400_tables, s50_tables = {}, {}
        for sname in SUITE_NAMES:
            for tag, target in (('S400', s400_tables), ('S50', s50_tables)):
                aname = arm_name(sname, k, tag)
                p = root / rdir(k) / 'arena' / f'{aname}.json'
                require(file_sha256(p) == rec['arm_records_sha256'][aname], f'{p}: SHA changed')
                arec = json.loads(p.read_text(encoding='utf-8'))
                target[sname] = ev.pair_table(arec['games'], arec['openings'])
        primary = _judge_block(s400_tables, STATS)
        desc = _judge_block(s50_tables, STATS)
        dec = decide_cycle(primary['bounds']['P'], k, illegal=primary['illegal'])
        require(rec['primary_s400'] == json.loads(json.dumps(primary))
                and rec['descriptive_s50']['bounds'] == json.loads(json.dumps(desc['bounds']))
                and rec['decision'] == dec, 'arena judge mismatch')
    return {'cycle': k, 'step': s, 'log_name': rec.get('log_name', ''), 'exit_code': 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'suites', 'next'):
        p = sub.add_parser(name)
        p.add_argument('--contract', default=None)
        p.add_argument('--log-name', default=None)
    ps = sub.add_parser('step')
    ps.add_argument('--contract', default=None)
    ps.add_argument('--cycle', type=int, choices=range(1, MAX_CYCLES + 1), required=True)
    ps.add_argument('--name', choices=CYCLE_STEPS, required=True)
    ps.add_argument('--device', default='cuda')
    ps.add_argument('--log-name', default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=('prepare', 'suites'), default=None)
    pv.add_argument('--cycle', type=int, choices=range(1, MAX_CYCLES + 1), default=None)
    pv.add_argument('--name', choices=CYCLE_STEPS, default=None)
    pf = sub.add_parser('files')
    pf.add_argument('--cycle', type=int, choices=range(1, MAX_CYCLES + 1), required=True)
    pf.add_argument('--name', choices=CYCLE_STEPS, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args()
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        p1.publish(out, contract_body(ROOT))
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(contract_body(ROOT))}),
              flush=True)
        return
    if args.cmd == 'files':
        for f in files_of(args.cycle, args.name):
            print(f)
        return
    if args.cmd == 'prepare':
        out = prepare(args)
    elif args.cmd == 'suites':
        out = suites(args)
    elif args.cmd == 'next':
        c, _, eid = load_contract(args.contract, ROOT, 'loop')
        committed_record(ROOT, c['output']['prepare'], 'prepare record', eid)
        committed_record(ROOT, c['output']['suites'], 'suites record', eid)
        out = next_state(c, eid, ROOT)
    elif args.cmd == 'step':
        c, sha, eid = load_contract(args.contract, ROOT, 'loop')
        committed_record(ROOT, c['output']['prepare'], 'prepare record', eid)
        committed_record(ROOT, c['output']['suites'], 'suites record', eid)
        st = next_state(c, eid, ROOT)
        require(st['action'] == 'run' and st['cycle'] == args.cycle and st['step'] == args.name,
                f'expected {st}, got c{args.cycle} {args.name}')
        fn = {'selfplay': step_selfplay, 'labels': step_labels, 'cache': step_cache,
              'train': step_train, 'arena-contract': step_arena_contract, 'arena': step_arena}[args.name]
        out = fn(c, sha, eid, args.cycle, args, ROOT)
    else:
        out = verify(args)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
