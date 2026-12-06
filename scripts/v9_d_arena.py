"""V9-D-ARENA-1: stage-2 S400 arena of the candidate D package (V9-D1 vs TB-V3, both S400, canonical models).

Contract draft: ``docs/h7r/v9/V9-D-ARENA-1-draft.md`` (approved 2026-12-06, §12 items 1-6).
New engine version V9-D1 (``analysis.v9_d1``, never canonical); no frozen engine / runtime / model / canonical / web
file is edited. Follows the H7-R contract pattern: fixed contract JSON, experiment SHA excluding ``approved``,
``Guard``, ``p1.publish`` (never overwrite), ``Progress`` + ``run_chunks``, resumable JSONL, ``verify``.

Stages (each requires the previous stage's committed record):
    prepare   frozen check, fast5 binding, canonical models, seed registry conflicts 0, V9-D0-1 and V9-OBSERVE-1
              records and raw files by SHA-256, the G0 manifest (S400-A + S400-B games, replay diagnostics, D0 rows)
    unit      tests.test_v9_d1 (draft §9 items 1-8) under fast5
    equiv     G0 (GPU): forced replay of the 518 S400 games with V9-D1, every loser move: G0-a base unchanged,
              G0-b D decision = V9-D0-1 normal row, G0-c other routes = recorded move; G0_FAIL stops the contract
    suites    O1-v9-a (202612061) then O1-v9-b (202612062), 600 class-distinct O1 openings each, excluding every
              earlier suite and committed evaluation contract
    e1-build  fresh E1 sample (canonical S50 root_vct2_check=False sources, seeds 202612071..80, BUDGET-2 method);
              E1-P < 5 after 10 batches: INVALID_INSUFFICIENT_E1P (END, no judgement)
    arena-a   600 colour-swapped pairs on O1-v9-a, seed 9130 (GPU, 6 workers)
    arena-b   600 pairs on O1-v9-b, seed 9131
    e1-eval   V9-D1 S400 and TB-V3 S400 on the E1 sample (3 seeds per position, fast5 B2 truth)
    judge     §7 verdict (STRONGER / END_TACTICAL / WEAKER / NOT_ESTABLISHED, COST_EXCEEDED), §6 time, §8 tables
    verify    re-check a published stage record (clean commit, approval, contract SHA, recomputed contents)
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_budget as b1  # noqa: E402
import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, digest, file_sha256, require  # noqa: E402
from hybrid import h7r_suite_seeds_v9 as seeds  # noqa: E402

FORMAT = 'v9-d-arena-contract-v1'
CONTRACT_ID = 'V9-D-ARENA-1'
D = 'docs/h7r/v9/V9-D-ARENA-1'
CONTRACT = f'{D}/arena-contract.json'
RUNS = 'runs/h7r/V9-D-ARENA-1'
STAGES = ('prepare', 'unit', 'equiv', 'suites', 'e1-build', 'arena-a', 'arena-b', 'e1-eval', 'judge')
PREVIOUS = {s: STAGES[i - 1] for i, s in enumerate(STAGES) if i}
D0_DOC = 'docs/h7r/v9/V9-D0-1'
OBS_DOC = 'docs/h7r/v9/V9-OBSERVE-1'

FACTOR = 8
DEVICE = 'cuda'
WORKERS = 6
TESTED_ENGINE = 'V9-D1'
OPPONENT_ENGINE = 'TB-V3'
CHECKED_ROUTES = ('stage4', 'stage5', 'tree')
G0_BUNDLES = ('S400-A', 'S400-B')
SUITE_DIR = 'docs/h7r/suites'
SOURCE_SUITES = ('O0', 'O1', 'O2', 'O1-confirm-main', 'O1-confirm-anchor', 'O1-dev-a', 'O1-dev-b', 'O1-dev-c',
                 'O1-dev-d', 'O1-confirm-b2', 'O1-dev-e', 'O1-dev-f')
CONTRACT_DIRS = ('docs/h7r/contracts', 'docs/h7r/contracts-v2')
SUITE_COUNT = 600
SUITE_RULE = 'O1'
ARENA = {'arena-a': ('v9-a', seeds.ARENA_GAME_SEEDS['v9-a']), 'arena-b': ('v9-b', seeds.ARENA_GAME_SEEDS['v9-b'])}
TIME_CAP = 1.5
STATS = {'alpha_one_sided': 0.025,
         'bootstrap': {'samples': 20_000, 'seed': seeds.BOOTSTRAP_SEED, 'method': 'percentile',
                       'unit': 'opening pair', 'strata': 'suite (O1-v9-a, O1-v9-b), equal weight'}}
E1_BATCH_GAMES = 100
E1_MAX_BATCHES = 10
E1_MIN_E1P = 5
E1_CONTROL_COUNT = 40
E1_RUNS = 3
E1_EXCLUDE = (
    'docs/mcts-v8-results/e1/e1_manifest.json',
    'docs/mcts-v8-results/e1s/e1s_manifest.json',
    'docs/mcts-v8-results/e1h/e1h_manifest.json',
    'docs/h7r/budget/TB-V3-BUDGET-2/e1_budget2_manifest.json',
)
E1_HIGHER_IS_BETTER = ('rescue_rate', 'veto_recall')
E1_LOWER_IS_BETTER = ('false_veto',)
MODELS = {'policy': 'runs/h3_policy_64x4/best.pt', 'value': 'runs/h6_value_head_v3/best.pt'}

SOURCES = (
    'scripts/v9_d_arena.py',
    'scripts/v9_d_arena_run.sh',
    'src/analysis/v9_d1.py',
    'src/analysis/v9_relevance.py',
    'src/hybrid/h7r_suite_seeds_v9.py',
    'tests/test_v9_d1.py',
    'tests/test_v9_d_arena.py',
    'scripts/v9_d0.py',
    'scripts/h7r_p1.py',
    'scripts/h7r_budget.py',
    'scripts/h7r_budget2.py',
    'scripts/h7c_budget.py',
    'scripts/h7c_arena.py',
    'scripts/h7r_eval.py',
    'scripts/h7r_dev_suites.py',
    'scripts/e1_build_suite.py',
    'scripts/e1_evaluate.py',
    'scripts/s1_loss_analysis.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_openings.py',
    'src/hybrid/progress.py',
    'src/analysis/e3_arms.py',
    'src/analysis/mcts_v8.py',
    'src/analysis/mcts_v8_agent.py',
    'src/analysis/selective_vct.py',
    'src/analysis/threats.py',
    'src/analysis/tb_v2_value.py',
    'src/analysis/tb_v2_value_e4v2.py',
    'src/analysis/tb_v3.py',
    'src/analysis/tb_v3_fast5.py',
    'src/analysis/tb_v3_net.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'inputs', 'engines', 'models',
        'g0', 'suites', 'arena', 'e1', 'time', 'verdicts', 'seeds', 'stages', 'output', 'sources', 'scope'}

Move = tuple[int, int]


# --- contract -----------------------------------------------------------------------------------------------------

def contract_path(path, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def experiment_sha256(contract: dict) -> str:
    return digest({k: v for k, v in contract.items() if k != 'approved'})


def suite_path(label: str) -> str:
    return f'{SUITE_DIR}/O1-{label}.json'


def _record_refs(root: Path, folder: str, stages) -> dict:
    out = {}
    for stage in stages:
        rel = f'{folder}/{stage}.json'
        require((root / rel).is_file(), f'{rel}: missing committed record')
        out[stage] = {'path': rel, 'sha256': file_sha256(root / rel)}
    return out


def _inputs(root: Path) -> dict:
    d0 = _record_refs(root, D0_DOC, ('prepare', 'unit', 'mistakes', 'normal', 'report'))
    obs = _record_refs(root, OBS_DOC, ('prepare', 'replay'))
    normal = json.loads((root / d0['normal']['path']).read_text(encoding='utf-8'))
    report = json.loads((root / d0['report']['path']).read_text(encoding='utf-8'))
    oprep = json.loads((root / obs['prepare']['path']).read_text(encoding='utf-8'))
    orep = json.loads((root / obs['replay']['path']).read_text(encoding='utf-8'))
    return {
        'd0': {'experiment_sha256': report['experiment_sha256'], 'verdict': report['verdict'], 'records': d0,
               'normal_jsonl': {'path': normal['jsonl'], 'expected_sha256': normal['jsonl_sha256']}},
        'observe': {'experiment_sha256': oprep['experiment_sha256'], 'records': obs,
                    'samples': {'path': oprep['samples_path'], 'expected_sha256': oprep['samples_sha256']},
                    'replay': {'path': orep['replay_jsonl'], 'expected_sha256': orep['replay_jsonl_sha256']}},
        'e1_exclude': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in E1_EXCLUDE],
    }


def contract_body(root=ROOT, *, approved_all: bool = True) -> dict:
    from analysis import tb_v3, v9_d1

    root = Path(root)
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {stage: bool(approved_all) for stage in STAGES},
        'purpose': ('Stage-2 S400 arena: with the canonical models and the same S400 budget, is V9-D1 (TB-V3 + the '
                    'candidate D package) stronger than TB-V3, without tactical regression (E1) and within 1.5x the '
                    'per-move time? A STRONGER verdict goes to an independent confirmation contract, never promotion'),
        'draft': {
            'path': 'docs/h7r/v9/V9-D-ARENA-1-draft.md',
            'approved_date': '2026-12-06',
            'decisions': {
                '1_two_arms_only_v9_d1_vs_tb_v3': True,
                '2_base_without_vct2_plus_wrapper_veto': True,
                '3_g0_518_s400_games_three_checks_recorded_fields_only': True,
                '4_no_s50_descriptive_arena': True,
                '5_seeds': {'suites': [202612061, 202612062], 'arena': [9130, 9131],
                            'e1_sources': [202612071, 202612080], 'e1_control': 20261272, 'bootstrap': 20261271},
                '6_on_failure_user_chooses_next_candidate': True,
            },
        },
        'basis': {
            'v9_entry': {'path': 'docs/h7r/v9/V9-ENTRY-2.md',
                         'sha256': file_sha256(root / 'docs/h7r/v9/V9-ENTRY-2.md')},
            'd0_draft': {'path': 'docs/h7r/v9/V9-D0-1-draft.md',
                         'sha256': file_sha256(root / 'docs/h7r/v9/V9-D0-1-draft.md')},
        },
        'inputs': _inputs(root),
        'engines': {
            'tested': {**v9_d1.identity(), 'factor': FACTOR, 'factory': 'analysis.v9_d1.make_v9_d1_agent'},
            'opponent': {'engine_id': tb_v3.ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH, 'factor': FACTOR,
                         'factory': 'h7c_budget.make_budget_agent after the canonical model check'},
            'runtime': 'fast5 (tb_v3_fast5.runtime_hash recorded per stage)',
        },
        'models': {'policy': MODELS['policy'], 'value': MODELS['value'], 'identity': dict(tb_v3.MODELS),
                   'rule': 'arena and E1: both sides require the canonical pair (four SHA-256 = tb_v3.MODELS); '
                           'G0: each recorded game with its own models (tb_v3_net.check_models, identity matched)'},
        'g0': {
            'bundles': list(G0_BUNDLES), 'device': DEVICE, 'workers': WORKERS,
            'seed_rule': 'run_mcts_v8_benchmark.derive_seed(game seed, loser side) (v9_observe replay)',
            'checks': {
                'G0-a': 'base snapshot route (after E4) / v8_root_visits / v8_vct_checked / v8_root_checked equal the '
                        'replay diagnostics; on a tree base the pre-veto move equals v8_vct2_checked[0][0]',
                'G0-b': 'recorded stage4 / stage5 / tree plies: D checks (move, status, in order) and D final equal '
                        'the V9-D0-1 normal row d',
                'G0-c': 'every other recorded route (stage1-3, own_vcf, own_vct, E4): final move = recorded move',
                'models': 'agent model identity = the recorded game model identity',
            },
            'max_mismatches': 0,
        },
        'suites': {'order': [label for label, _ in seeds.SUITE_ORDER], 'seeds': dict(seeds.SUITE_ORDER),
                   'count': SUITE_COUNT, 'rule': SUITE_RULE, 'distinct_classes': True,
                   'exclude': {'suites': list(SOURCE_SUITES), 'contract_dirs': list(CONTRACT_DIRS)},
                   'paths': {label: suite_path(label) for label, _ in seeds.SUITE_ORDER}},
        'arena': {'stages': {k: {'suite': v[0], 'seed': v[1]} for k, v in ARENA.items()},
                  'pairs_per_suite': SUITE_COUNT, 'openings': 'the whole suite in its order, colours swapped',
                  'device': DEVICE, 'workers': WORKERS, 'stats': STATS,
                  'strength': 'one-sided lower bound of P = score - 0.5 above 0 (opening unit, suites 50:50); '
                              'class-unit bounds reported'},
        'e1': {'sources': {'seeds': list(seeds.E1_SOURCE_SEED_LIST), 'games_per_batch': E1_BATCH_GAMES,
                           'max_batches': E1_MAX_BATCHES, 'engine': 'canonical S50, root_vct2_check=False'},
               'min_e1_p': E1_MIN_E1P, 'control_count': E1_CONTROL_COUNT, 'control_seed': seeds.E1_CONTROL_SEED,
               'runs_per_position': E1_RUNS, 'exclude_d4': list(E1_EXCLUDE),
               'truth': 'h7r_budget2.truth_b2 (fast5, TRUTH_BUDGET, per-move timeout)',
               'arms': {'tested': 'V9-D1 S400', 'opponent': 'TB-V3 S400'},
               'gate': {'unsound_witness': 'V9-D1: exactly 0', 'rescue_rate': 'V9-D1 >= TB-V3',
                        'veto_recall': 'V9-D1 >= TB-V3', 'false_veto': 'V9-D1 <= TB-V3',
                        'fractions': 'exact; no denominator on both sides = no regression, on one side = FAIL'}},
        'time': {'cap': TIME_CAP, 'formula': 'mean(V9-D1)/mean(TB-V3) and p95/p95 over every arena move '
                                             '(h7r_budget.percentile nearest-rank), cap on ratio_exact',
                 'keys': ['tested_v9_d1', 'opponent_tb_v3_s400'], 'over_cap': 'COST_EXCEEDED, recorded apart'},
        'verdicts': ['G0_FAIL', 'INVALID_INSUFFICIENT_E1P', 'STRONGER', 'STRONGER (COST_EXCEEDED)', 'END_TACTICAL',
                     'WEAKER', 'NOT_ESTABLISHED'],
        'seeds': {'policy': seeds.POLICY, 'registered': seeds.REGISTERED},
        'stages': list(STAGES),
        'output': {**{s: f'{D}/{s}.json' for s in STAGES}, 'e1_manifest': f'{D}/e1_v9d1_manifest.json',
                   'runs_dir': RUNS},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in SOURCES],
        'scope': 'S400 vs S400 on the desktop GPU, canonical models; V9-D1 is never canonical; no frozen engine, '
                 'runtime, model, canonical, web or self-play change; STRONGER is not promotion',
    }


def load_contract(path=None, root=ROOT, stage=None, *, check_sources: bool = True) -> tuple[dict, str, str]:
    root = Path(root)
    cpath = contract_path(path, root)
    require(cpath.is_file(), f'{cpath}: arena contract missing')
    raw = cpath.read_text(encoding='utf-8')
    c = json.loads(raw)
    require(set(c) == KEYS and c.get('format') == FORMAT and c.get('contract_id') == CONTRACT_ID
            and c.get('status') == 'fixed', f'{cpath}: invalid {CONTRACT_ID} contract')
    require(set(c.get('approved', {})) == set(STAGES) and all(isinstance(v, bool) for v in c['approved'].values()),
            f'{cpath}: invalid approved stage map')
    if check_sources:
        for entry in c['sources']:
            actual = file_sha256(root / entry['path'])
            require(actual == entry['sha256'], f"{entry['path']}: source SHA mismatch ({actual[:12]} != "
                                               f"{entry['sha256'][:12]})")
    if stage is not None:
        require(stage in STAGES, f'unknown stage {stage!r}')
        require(c['approved'].get(stage) is True, f'{cpath}: stage {stage!r} is not approved')
    return c, hashlib.sha256(raw.encode('utf-8')).hexdigest(), experiment_sha256(c)


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def log_field(args, prefix: str) -> dict:
    name = getattr(args, 'log_name', None)
    return {'log_name': name or f'{prefix}.log'}


def record_format(stage: str) -> str:
    return f'v9-d-arena-{stage}-v1'


def committed_record(root: Path, rel: str, what: str, eid: str, *, require_committed: bool = True) -> dict:
    """A stage record of this experiment; committed unless ``require_committed`` is False (``verify`` runs before
    the runner commits the record it checks)."""
    path = Path(root) / rel
    require(path.is_file(), f'{rel}: the {what} is missing')
    require(not require_committed or committed(path, root), f'{rel}: the {what} is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('contract_id') == CONTRACT_ID and rec.get('experiment_sha256') == eid,
            f'{rel}: the {what} is of another experiment')
    return rec


def _begin(args, root: Path, stage: str):
    """Contract (stage approved), the previous stage's committed record, the output that must not exist yet."""
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    prev = committed_record(root, c['output'][PREVIOUS[stage]], f'{PREVIOUS[stage]} record', eid) \
        if stage in PREVIOUS else None
    out = root / c['output'][stage]
    require(not out.exists(), f'{out} exists: never overwritten')
    return c, sha, eid, prev, out


def _runtime(args) -> dict:
    if getattr(args, 'skip_runtime_for_tests', False):
        return {'bound': True, 'skipped_for_tests': True}
    import h7r_budget2 as b2
    return b2.install_and_verify_fast5()


def _device(args) -> str:
    device = getattr(args, 'device', DEVICE)
    if not getattr(args, 'skip_runtime_for_tests', False):
        b1.no_cublas()
        require(device == DEVICE, f'--device {device!r}: {CONTRACT_ID} runs on {DEVICE!r} only (desktop GPU)')
    return device


def check_models(c: dict, root: Path) -> dict:
    from analysis import tb_v3, tb_v3_net

    for rel in (MODELS['policy'], Path(MODELS['policy']).with_suffix('.json').as_posix(), MODELS['value'],
                Path(MODELS['value']).with_name('best.json').as_posix()):
        require((root / rel).is_file(), f'{rel} is missing')
    ident = tb_v3_net.model_identity(root / MODELS['policy'], root / MODELS['value'])
    require(ident == c['models']['identity'] == dict(tb_v3.MODELS), 'the model files are not the canonical pair')
    return ident


def _pool(args, workers: int):
    if getattr(args, 'threads_for_tests', False):
        return ThreadPoolExecutor(max_workers=1)
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))


# --- agents -------------------------------------------------------------------------------------------------------

def make_tested(policy: str, value: str, seed: int, device: str, factor: int = FACTOR):
    from analysis import v9_d1

    return v9_d1.make_v9_d1_agent(factor, policy, value, seed, device, require_canonical_models=True)


def make_opponent(policy: str, value: str, seed: int, device: str, factor: int = FACTOR):
    """TB-V3 at S(50 * factor) (``h7c_budget.make_budget_agent``) after the canonical model check."""
    import h7c_budget as hb

    from analysis import tb_v3, tb_v3_net

    require(tb_v3_net.model_identity(policy, value) == dict(tb_v3.MODELS),
            f'TB-V3 opponent: the models are not the canonical pair ({policy}, {value})')
    agent = hb.make_budget_agent(factor, policy, value, seed, device)
    agent.engine_id = tb_v3.ENGINE_ID
    return agent


def tested_move_info(agent) -> dict | None:
    from analysis import v9_d1

    inner = getattr(agent, 'base', None)
    if inner is None or not hasattr(inner, 'd1_info'):
        return None
    return v9_d1.compact_info(agent)


def opponent_move_info(agent) -> dict | None:
    d = getattr(agent, 'diagnostics', None)
    if d is None or not getattr(d, 'v8_vct2_checked', ()):
        return None
    return {'checked': [[[int(m[0]), int(m[1])], str(s)] for m, s in d.v8_vct2_checked],
            'check_nodes': [int(n) for n in d.v8_vct2_check_nodes], 'nodes': int(d.v8_vct2_nodes),
            'switched': bool(d.v8_vct2_switched), 'seconds': round(float(d.v8_vct2_seconds), 5)}


# --- G0 equivalence -----------------------------------------------------------------------------------------------

def _pairs(rows) -> list:
    return [[[int(m[0]), int(m[1])], str(s)] for m, s in rows]


def compare_ply(ply: int, rep: dict, d0: dict | None, final: Move, final_route: str, d1_info: dict) -> list[dict]:
    """The G0 mismatches of one replayed loser move (an empty list when equivalent)."""
    rdiag = rep['diagnostics']
    base = d1_info['base']
    bad = []

    def miss(check, field, recorded, measured):
        bad.append({'ply': ply, 'check': check, 'field': field, 'recorded': recorded, 'measured': measured})

    if final_route != rdiag['v8_route']:
        miss('G0-a', 'v8_route', rdiag['v8_route'], final_route)
    for field in ('v8_root_visits', 'v8_vct_checked', 'v8_root_checked'):
        if base[field] != rdiag[field]:
            miss('G0-a', field, rdiag[field], base[field])
    if base['route'] == 'tree':
        rec = rdiag.get('v8_vct2_checked') or []
        if not rec or list(rec[0][0]) != base['move']:
            miss('G0-a', 'pre-veto move', rec[0][0] if rec else None, base['move'])
    if rdiag['v8_route'] in CHECKED_ROUTES:
        if d0 is None:
            miss('G0-b', 'd0 row', 'present', None)
        else:
            check = d1_info.get('check') or {'checked': []}
            measured = [[list(c['move']), c['status']] for c in check['checked']]
            if measured != _pairs((c['move'], c['status']) for c in d0['checked']):
                miss('G0-b', 'checks', _pairs((c['move'], c['status']) for c in d0['checked']), measured)
            if list(d1_info['final']) != list(d0['final']):
                miss('G0-b', 'final', list(d0['final']), list(d1_info['final']))
    elif list(final) != list(rep['recorded_move']):
        miss('G0-c', 'final', list(rep['recorded_move']), [int(final[0]), int(final[1])])
    return bad


def equiv_game(task: dict, make_agent) -> dict:
    """Forced replay of one recorded game with V9-D1 (``v9_observe.replay_game_record``'s loop): the loser's every
    move from the opening is recomputed and compared; the record's moves are played whatever V9-D1 chose."""
    from renju import Game

    item = task['item']
    loser_parity = 0 if item['loser_color'] == 'black' else 1
    agent = make_agent(item)
    mismatches = []
    if getattr(agent, 'models', None) != item['model_identity']:
        mismatches.append({'ply': None, 'check': 'models', 'field': 'identity', 'recorded': item['model_identity'],
                           'measured': getattr(agent, 'models', None)})
    game = Game()
    moves = [tuple(m) for m in item['moves']]
    opening_len = int(item.get('opening_len', 5))
    plies, counts = [], Counter()
    started = perf_counter()
    for idx, mv in enumerate(moves):
        ply = idx + 1
        if idx >= opening_len and idx % 2 == loser_parity:
            rep = task['plies'][str(ply)]
            t0 = perf_counter()
            final = tuple(agent.select_move(game))
            dt = perf_counter() - t0
            info = agent.base.d1_info
            route = str(agent.diagnostics.v8_route)
            bad = compare_ply(ply, rep, task['d0'].get(str(ply)), final, route, info)
            mismatches += bad
            recorded_route = rep['diagnostics']['v8_route']
            counts[f"route:{recorded_route}"] += 1
            check = info.get('check') or {}
            plies.append({'ply': ply, 'route': recorded_route, 'kind': info.get('kind'), 'seconds': round(dt, 4),
                          't_replay': rep['seconds'], 'final': [int(final[0]), int(final[1])],
                          'switched': bool(check.get('switched')), 'd_seconds': check.get('seconds'),
                          'e4_over_d': bool(info.get('kind')) and route != info.get('route'), 'ok': not bad})
        game.play(*mv)
    return {'game_key': item['game_key'], 'bundle': item['bundle'], 'model_identity': item['model_identity'],
            'plies': plies, 'route_counts': dict(counts), 'mismatches': mismatches,
            'seconds': round(perf_counter() - started, 3)}


def _equiv_worker(args_tuple) -> dict:
    task, root, device, skip_runtime = args_tuple
    from analysis import v9_d1
    from run_mcts_v8_benchmark import derive_seed

    if not skip_runtime:
        import h7r_budget2 as b2
        b2.install_and_verify_fast5()

    def make(item):
        seed = derive_seed(item['seed'], item['loser_side'])
        return v9_d1.make_v9_d1_agent(int(item['factor']), str(Path(root) / item['policy_path']),
                                      str(Path(root) / item['value_path']), seed, device,
                                      require_canonical_models=False)
    return equiv_game(task, make)


def build_g0_manifest(c: dict, root: Path) -> dict:
    """The S400-A / S400-B games with their replay diagnostics and the V9-D0-1 normal rows (raw files by SHA)."""
    obs, d0 = c['inputs']['observe'], c['inputs']['d0']
    for ref in (obs['samples'], obs['replay'], d0['normal_jsonl']):
        path = root / ref['path']
        require(path.is_file() and file_sha256(path) == ref['expected_sha256'], f"{ref['path']}: raw input missing "
                                                                                f'or SHA differs')
    samples = json.loads((root / obs['samples']['path']).read_text(encoding='utf-8'))['bundles']
    replay = {}
    for line in (root / obs['replay']['path']).read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            replay[row['game_key']] = row
    normal = {}
    for line in (root / d0['normal_jsonl']['path']).read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            normal[row['row_id']] = {'checked': [{'move': c_['move'], 'status': c_['status']}
                                                 for c_ in row['d']['checked']], 'final': row['d']['final']}
    tasks = []
    for bundle in G0_BUNDLES:
        for item in samples[bundle]:
            gk = item['game_key']
            rep = replay[gk]
            require(rep['whole_game_reproduced'] is True, f'{gk}: the replay did not reproduce the game')
            plies = {p: {'recorded_move': e['recorded_move'], 'seconds': e['seconds'],
                         'diagnostics': {k: e['diagnostics'][k] for k in
                                         ('v8_route', 'v8_root_visits', 'v8_vct_checked', 'v8_root_checked',
                                          'v8_vct2_checked')}}
                     for p, e in rep['plies'].items()}
            d0_rows = {p: normal[f'{gk}@{p}'] for p, e in plies.items()
                       if e['diagnostics']['v8_route'] in CHECKED_ROUTES}
            keep = ('game_key', 'bundle', 'seed', 'loser_side', 'loser_color', 'factor', 'model_name',
                    'policy_path', 'value_path', 'model_identity', 'opening_len', 'moves')
            tasks.append({'game_key': gk, 'item': {k: item[k] for k in keep}, 'plies': plies, 'd0': d0_rows})
    require(all(int(t['item']['factor']) == FACTOR for t in tasks), 'a G0 game is not an S400 game')
    return {'games': len(tasks), 'checked_plies': sum(len(t['d0']) for t in tasks),
            'loser_plies': sum(len(t['plies']) for t in tasks), 'tasks': tasks}


def judge_equiv(rows: list[dict], manifest_games: int) -> dict:
    mism = [m for r in rows for m in r['mismatches']]
    by = Counter(m['check'] for m in mism)
    plies = [p for r in rows for p in r['plies']]
    complete = len(rows) == manifest_games
    verdict = 'G0_PASS' if complete and not mism else 'G0_FAIL'
    times = {}
    for name, sel in (('all', plies), ('checked', [p for p in plies if p['route'] in CHECKED_ROUTES])):
        if sel:
            t_new, t_old = [p['seconds'] for p in sel], [p['t_replay'] for p in sel]
            times[name] = {'moves': len(sel), 'mean_seconds': round(sum(t_new) / len(t_new), 4),
                           'replay_mean_seconds': round(sum(t_old) / len(t_old), 4),
                           'mean_ratio': round((sum(t_new) / len(t_new)) / max(sum(t_old) / len(t_old), 1e-12), 4),
                           'p95_ratio': round(b1.percentile(t_new, 0.95) / max(b1.percentile(t_old, 0.95), 1e-12), 4)}
    return {'verdict': verdict, 'complete': complete, 'games': len(rows), 'plies': len(plies),
            'mismatches': {k: by.get(k, 0) for k in ('G0-a', 'G0-b', 'G0-c', 'models')},
            'first_mismatches': mism[:50],
            'routes': dict(Counter(p['route'] for p in plies)),
            'd_switched': sum(p['switched'] for p in plies), 'e4_over_d': sum(p['e4_over_d'] for p in plies),
            'times_descriptive': times}


# --- arena games --------------------------------------------------------------------------------------------------

def play_game(task: dict, make_tested_agent=None, make_opponent_agent=None) -> dict:
    """One game V9-D1 S400 (tested) vs TB-V3 S400: ``h7r_budget.play_game``'s loop; every move's side, factor,
    engine, route, seconds, plus V9-D1's D record and TB-V3's tree veto record."""
    from renju import BLACK, Game, IllegalMove
    from run_mcts_v8_benchmark import derive_seed

    ctx = task['context']
    make_tested_agent = make_tested_agent or (lambda s: make_tested(ctx['policy'], ctx['value'], s, ctx['device']))
    make_opponent_agent = make_opponent_agent or (
        lambda s: make_opponent(ctx['policy'], ctx['value'], s, ctx['device']))
    seed, tested_color = task['seed'], task['tested_color']
    agents = {'tested': (make_tested_agent(derive_seed(seed, 'tested')), TESTED_ENGINE),
              'opponent': (make_opponent_agent(derive_seed(seed, 'opponent')), OPPONENT_ENGINE)}
    game = Game()
    for move in task['opening']:
        game.play(*move)
    times, illegal = [], None
    started_game = perf_counter()
    while not game.done:
        side = 'tested' if game.to_play == tested_color else 'opponent'
        agent, engine = agents[side]
        started = perf_counter()
        move = agent.select_move(game)
        seconds = perf_counter() - started
        route = getattr(getattr(agent, 'diagnostics', None), 'v8_route', '') or ''
        entry = {'ply': len(game.history), 'side': side, 'factor': FACTOR, 'engine': engine, 'route': route,
                 'seconds': round(seconds, 5)}
        extra = tested_move_info(agent) if side == 'tested' else opponent_move_info(agent)
        if extra is not None:
            entry['d1' if side == 'tested' else 'vct2'] = extra
        times.append(entry)
        try:
            game.play(*move)
        except IllegalMove as exc:
            illegal = {'side': side, 'ply': len(game.history), 'color': 'black' if game.to_play == BLACK else 'white',
                       'move': [int(move[0]), int(move[1])], 'reason': str(exc)}
            break
    if illegal is not None:
        result = 'loss' if illegal['side'] == 'tested' else 'opponent_illegal'
    else:
        result = 'draw' if game.winner is None else 'win' if game.winner == tested_color else 'loss'
    return {'key': task['key'], 'signature': ctx['signature'], 'arm': ctx['arm'], 'pair': task['pair'], 'seed': seed,
            'tested_color': 'black' if tested_color == BLACK else 'white', 'opening_id': task['opening_id'],
            'result': result, 'winner': game.winner, 'length': len(game.history),
            'moves': [list(m) for m in game.history], 'illegal': illegal, 'truncated': False, 'move_times': times,
            'game_seconds': round(perf_counter() - started_game, 2)}


def _chunk(tasks: list[dict]) -> list[dict]:
    if not tasks or not tasks[0]['context'].get('skip_runtime'):
        import h7r_budget2 as b2
        b2.install_and_verify_fast5()
    return [play_game(t) for t in tasks]


def check_times(game: dict, task: dict) -> None:
    """Every move after the opening carries its time, its side (by colour), factor 8 and its side's engine."""
    from renju import BLACK

    times = game.get('move_times')
    first = len(task['opening'])
    end = game['length'] + (1 if game.get('illegal') else 0)
    require(isinstance(times, list) and [t.get('ply') for t in times] == list(range(first, end)),
            f"{game['key']}: a move without its time (the times do not cover plies {first}-{end - 1})")
    tested_parity = 0 if task['tested_color'] == BLACK else 1
    for t in times:
        side = 'tested' if t['ply'] % 2 == tested_parity else 'opponent'
        engine = TESTED_ENGINE if side == 'tested' else OPPONENT_ENGINE
        require(t.get('side') == side and t.get('factor') == FACTOR and t.get('engine') == engine,
                f"{game['key']} ply {t['ply']}: the time is not the {side} side's ({engine} S{50 * FACTOR})")
        s = t.get('seconds')
        require(isinstance(s, (int, float)) and math.isfinite(s) and s >= 0, f"{game['key']} ply {t['ply']}: seconds")


def check_game(game: dict, tasks_by_key: dict, arm_name: str, sig: str) -> None:
    import h7r_eval as cli

    task = tasks_by_key.get(game.get('key'))
    require(task is not None, f"{game.get('key')}: not a game of this arena stage")
    cli.check_games([game], [task], arm_name, sig)
    check_times(game, task)


def _dist(values: list[float]) -> dict:
    if not values:
        return {'moves': 0}
    return {'moves': len(values), 'mean_seconds': round(sum(values) / len(values), 4),
            'p95_seconds': round(b1.percentile(values, 0.95), 4)}


def route_group(route: str) -> str:
    return route if route in CHECKED_ROUTES else 'other'


def times_summary(games: list[dict]) -> dict:
    """§6: V9-D1 per-move time over TB-V3 S400's, mean and nearest-rank p95; the cap applies to ``ratio_exact``."""
    tested = [t['seconds'] for g in games for t in g['move_times'] if t['side'] == 'tested']
    opponent = [t['seconds'] for g in games for t in g['move_times'] if t['side'] == 'opponent']
    require(tested and opponent, 'no timed moves')
    mean_t, mean_o = sum(tested) / len(tested), sum(opponent) / len(opponent)
    p95_t, p95_o = b1.percentile(tested, 0.95), b1.percentile(opponent, 0.95)
    require(mean_o > 0 and p95_o > 0, 'the TB-V3 moves took no time')
    exact = {'mean': mean_t / mean_o, 'p95': p95_t / p95_o}
    by_route = {}
    for key, side in (('tested_v9_d1', 'tested'), ('opponent_tb_v3_s400', 'opponent')):
        groups = {}
        for g in games:
            for t in g['move_times']:
                if t['side'] == side:
                    groups.setdefault(route_group(t['route']), []).append(t['seconds'])
        by_route[key] = {r: _dist(v) for r, v in sorted(groups.items())}
    return {'tested_v9_d1': _dist(tested), 'opponent_tb_v3_s400': _dist(opponent),
            'ratio': {k: round(v, 4) for k, v in exact.items()}, 'ratio_exact': exact, 'cap': TIME_CAP,
            'by_route': by_route,
            'note': 'the cap is applied to ratio_exact (unrounded); ratio and the seconds are rounded for display'}


def within_time_cap(t: dict) -> bool:
    exact = t['ratio_exact']
    return exact['mean'] <= TIME_CAP and exact['p95'] <= TIME_CAP


def d_descriptive(games: list[dict]) -> dict:
    """§8: V9-D1's D processing per route, and its tree veto cost next to TB-V3's."""
    tested = [t for g in games for t in g['move_times'] if t['side'] == 'tested' and t.get('d1')]
    opp_tree = [t['vct2'] for g in games for t in g['move_times'] if t['side'] == 'opponent' and t.get('vct2')]
    out = {'tested_moves_by_route': dict(Counter(route_group(t['route']) for g in games for t in g['move_times']
                                                 if t['side'] == 'tested'))}
    for kind in ('stage', 'tree'):
        rows = [t['d1'] for t in tested if t['d1'].get('kind') == kind]
        checks = [c for r in rows for c in r.get('checks', [])]
        out[kind] = {
            'moves': len(rows),
            'by_route': dict(Counter(r['route'] for r in rows)),
            'first_proven_lost': sum(bool(r.get('checks')) and r['checks'][0][1] == 'UNSAFE' for r in rows),
            'switched': sum(bool(r.get('switched')) for r in rows),
            'switch_tier': dict(Counter(r['final_tier'] for r in rows if r.get('switched'))),
            'switch_status': dict(Counter(r['final_status'] for r in rows if r.get('switched'))),
            'covered_by_e4': sum(bool(r.get('e4')) for r in rows),
            'order_errors': sum(bool(r.get('order_error')) for r in rows),
            'checks': len(checks),
            'replay_attempts': sum(r.get('replay_attempts', 0) for r in rows),
            'replay_hits': sum(r.get('replay_hits', 0) for r in rows),
            'per_check': {'nodes_mean': round(sum(c[2] for c in checks) / len(checks), 1) if checks else None,
                          'calls_mean': round(sum(c[3] for c in checks) / len(checks), 1) if checks else None,
                          'seconds_mean': round(sum(c[4] for c in checks) / len(checks), 5) if checks else None},
        }
    onodes = [n for r in opp_tree for n in r['check_nodes']]
    out['tb_v3_tree_veto'] = {'moves': len(opp_tree), 'switched': sum(r['switched'] for r in opp_tree),
                              'checks': len(onodes),
                              'per_check_nodes_mean': round(sum(onodes) / len(onodes), 1) if onodes else None,
                              'seconds_mean': round(sum(r['seconds'] for r in opp_tree) / len(opp_tree), 5)
                              if opp_tree else None}
    return out


def games_summary(games: list[dict], openings: list[dict]) -> dict:
    from hybrid import h7r_eval as ev

    table = ev.pair_table(games, openings)
    res = Counter(g['result'] for g in games)
    return {'pairs': len(table['pairs']), 'results': dict(res), 'tested_illegal': table['tested_illegal'],
            'opponent_illegal_pairs': table['opponent_illegal_pairs'], 'valid': table['valid'],
            'mean_length': round(sum(g['length'] for g in games) / len(games), 2),
            'summary': ev.arm_summary(table, STATS)}


def arena_identity(c: dict, eid: str, stage: str, suite: dict, seed: int, device: str, git: dict) -> dict:
    from analysis import tb_v3_fast5

    return {'format': 'v9-d-arena-games-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'stage': stage,
            'suite': suite, 'pairs': SUITE_COUNT, 'seed': seed,
            'tested': {'engine_id': TESTED_ENGINE, 'engine_hash': c['engines']['tested']['engine_hash'],
                       'factor': FACTOR},
            'opponent': {'engine_id': OPPONENT_ENGINE, 'engine_hash': c['engines']['opponent']['engine_hash'],
                         'factor': FACTOR},
            'models': c['models']['identity'], 'runtime_hash': tb_v3_fast5.runtime_hash(device), 'device': device,
            'git': git}


def arm_of(stage: str, seed: int) -> dict:
    return {'name': f'{stage}_V9-D1_vs_TB-V3_S{50 * FACTOR}', 'seed': seed}


def stage_openings(root: Path, srec: dict, label: str) -> tuple[dict, list[dict]]:
    from hybrid import h7r_openings as op

    ref = srec['suites'][label]
    path = root / ref['path']
    require(path.is_file() and file_sha256(path) == ref['sha256'] and committed(path, root),
            f"{ref['path']}: not the committed suite of the suites record")
    body = json.loads(path.read_text(encoding='utf-8'))
    op.check_suite(body)
    require(body['count'] == SUITE_COUNT, f"{ref['path']}: not {SUITE_COUNT} openings")
    return {'name': f'O1-{label}', 'path': ref['path'], 'sha256': ref['sha256']}, body['openings']


# --- E1 -----------------------------------------------------------------------------------------------------------

def _load_excluded_d4(root: Path) -> set:
    import h7r_budget2 as b2

    out = set()
    for rel in E1_EXCLUDE:
        for p in json.loads((root / rel).read_text(encoding='utf-8'))['positions']:
            out.add(b2._d4_canonical(p['history']))
    return out


def _jsonl_rows(path: Path, key: str) -> dict:
    done = {}
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                done[row[key]] = row
    return done


def _e1_task(task) -> dict:
    import h7r_budget2 as b2

    position, arm, policy, value, device = task
    b2.install_and_verify_fast5()
    make = (lambda s: make_tested(policy, value, s, device)) if arm == 'v9_d1' else (
        lambda s: make_opponent(policy, value, s, device))
    return b2.evaluate_position_b2(position, make, arm)


def e1_gate(tested: dict, opponent: dict) -> dict:
    """§5: V9-D1's unsound witnesses 0; rescue rate and veto recall not lower than TB-V3's, false vetoes not more
    (exact fractions; no denominator on both sides is no regression, on one side only fails)."""
    t, o = tested['metrics'], opponent['metrics']
    items = {'unsound_witness == 0 (V9-D1)': b1.fraction(t['unsound_witness']) == 0}
    compare = {}
    for name in (*E1_HIGHER_IS_BETTER, *E1_LOWER_IS_BETTER):
        x, y = b1.fraction(t[name]), b1.fraction(o[name])
        compare[name] = {'v9_d1': t[name], 'tb_v3': o[name]}
        if x is None and y is None:
            items[f'{name}: no data on either side'] = True
        elif x is None or y is None:
            items[f'{name}: not comparable (a denominator on one side only)'] = False
        elif name in E1_HIGHER_IS_BETTER:
            items[f'{name} V9-D1 >= TB-V3'] = x >= y
        else:
            items[f'{name} V9-D1 <= TB-V3'] = x <= y
    return {'items': items, 'verdict': 'PASS' if all(items.values()) else 'FAIL', 'compare': compare,
            'reported': {k: {'v9_d1': t[k], 'tb_v3': o[k]} for k in t if k not in compare}}


# --- verdict ------------------------------------------------------------------------------------------------------

def label(bounds: dict) -> str:
    return 'STRONGER' if bounds['lower_one_sided'] > 0 else 'WEAKER' if bounds['upper_one_sided'] < 0 \
        else 'NOT_ESTABLISHED'


def verdict_of(strength: str, illegal_ok: bool, e1_ok: bool, time_ok: bool) -> str:
    """§7 (fixed before any result)."""
    if strength == 'STRONGER':
        if illegal_ok and e1_ok:
            return 'STRONGER' if time_ok else 'STRONGER (COST_EXCEEDED)'
        return 'END_TACTICAL'
    return strength


def judge_body(tables: dict, times: dict, gate: dict) -> dict:
    """``tables``: suite name -> h7r_eval.pair_table; the stratified bounds, items and verdict."""
    strata = {name: [(p['pair_score'], 0.5, p['class_id']) for p in t['pairs']] for name, t in tables.items()}
    boot = STATS['bootstrap']
    main = p1.stratified_bounds(strata, boot['samples'], boot['seed'], STATS['alpha_one_sided'], unit='opening')
    sens = p1.stratified_bounds(strata, boot['samples'], boot['seed'], STATS['alpha_one_sided'], unit='class')
    tested_illegal = sum(t['tested_illegal'] for t in tables.values())
    opp_illegal = sum(len(t['opponent_illegal_pairs']) for t in tables.values())
    strength = label(main['P'])
    items = {'strength: P lower bound > 0': strength == 'STRONGER',
             'illegal: V9-D1 0 and opponent illegal pairs 0': tested_illegal == 0 and opp_illegal == 0,
             'E1 gate': gate['verdict'] == 'PASS',
             f'time: mean and p95 ratio <= {TIME_CAP}': within_time_cap(times)}
    verdict = verdict_of(strength, items['illegal: V9-D1 0 and opponent illegal pairs 0'], items['E1 gate'],
                         items[f'time: mean and p95 ratio <= {TIME_CAP}'])
    closed = 'END: D package closed; the user chooses the next candidate (§11)'
    return {'P': main['P'], 'reading': strength, 'units': main['units'],
            'sensitivity_class_level': {'P': sens['P'], 'reading': label(sens['P']), 'units': sens['units']},
            'tested_illegal': tested_illegal, 'opponent_illegal_pairs': opp_illegal, 'items': items,
            'cost_exceeded': not within_time_cap(times), 'verdict': verdict,
            'next_step': {'STRONGER': 'independent confirmation contract on a fresh sample',
                          'STRONGER (COST_EXCEEDED)': 'the user decides whether to open the independent confirmation',
                          'END_TACTICAL': 'END (failed items recorded)',
                          'WEAKER': closed, 'NOT_ESTABLISHED': closed}[verdict]}


# --- stages -------------------------------------------------------------------------------------------------------

def _run_frozen_check(root: Path) -> dict:
    env = {**os.environ, 'PYTHONPATH': str(root / 'src')}
    proc = subprocess.run([sys.executable, str(root / 'scripts/check_track_b_frozen.py')], cwd=root, env=env,
                          capture_output=True, text=True)
    require(proc.returncode == 0, f'check_track_b_frozen.py failed:\n{proc.stdout}\n{proc.stderr}')
    return {'passed': True, 'lines': proc.stdout.strip().splitlines()[-3:]}


def prepare(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'prepare')
    guard = Guard(root, contract_path(args.contract, root), c, [])
    frozen, models = {'passed': True, 'skipped_for_tests': True}, None
    rt = _runtime(args)
    if not getattr(args, 'skip_runtime_for_tests', False):
        frozen = _run_frozen_check(root)
        models = check_models(c, root)
    conflicts = seeds.conflicts(root)
    require(not any(conflicts.values()), f'seed registry conflicts: {conflicts}')
    for part in ('d0', 'observe'):
        for ref in c['inputs'][part]['records'].values():
            require(file_sha256(root / ref['path']) == ref['sha256'] and committed(root / ref['path'], root),
                    f"{ref['path']}: committed record SHA differs from the contract")
    require(c['inputs']['d0']['verdict'] == 'D0_PASS', 'V9-D0-1 did not pass')
    for ref in c['inputs']['e1_exclude']:
        require(file_sha256(root / ref['path']) == ref['sha256'], f"{ref['path']}: E1 exclusion manifest changed")
    from analysis import v9_d1
    require(v9_d1.engine_hash() == c['engines']['tested']['engine_hash'], 'V9-D1 engine hash differs')
    v9_d1.check_config()
    manifest = build_g0_manifest(c, root)
    runs = root / RUNS
    runs.mkdir(parents=True, exist_ok=True)
    mpath = runs / 'g0-manifest.json'
    mpath.write_text(json.dumps({'experiment_sha256': eid, **manifest}, separators=(',', ':')) + '\n',
                     encoding='utf-8')
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), **stamp(sha, eid, guard.check()),
           'frozen': frozen, 'fast5': rt, 'models': models, 'seed_conflicts': conflicts,
           'engine': v9_d1.identity(),
           'g0_manifest': {'path': mpath.relative_to(root).as_posix(), 'sha256': file_sha256(mpath),
                           'games': manifest['games'], 'loser_plies': manifest['loser_plies'],
                           'checked_plies': manifest['checked_plies'],
                           'by_bundle': dict(Counter(t['item']['bundle'] for t in manifest['tasks']))}}
    p1.publish(out, rec)
    log(f"[v9-d-arena] prepare: {manifest['games']} G0 games, {manifest['loser_plies']} loser plies", flush=True)
    return rec


def unit_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'unit')
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['prepare']])
    rt = _runtime(args)
    started = perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromName(getattr(args, 'test_module', None) or 'tests.test_v9_d1')
    result = unittest.TestResult()
    suite.run(result)
    passed = result.wasSuccessful() and result.testsRun > 0
    require(passed, f'unit tests failed: failures={result.failures} errors={result.errors}')
    rec = {'format': record_format('unit'), **log_field(args, 'unit'), **stamp(sha, eid, guard.check()),
           'fast5': rt, 'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
           'passed': passed, 'seconds': round(perf_counter() - started, 3)}
    p1.publish(out, rec)
    return rec


def _load_g0_manifest(root: Path, eid: str) -> tuple[dict, dict]:
    prep = committed_record(root, f'{D}/prepare.json', 'prepare record', eid)
    ref = prep['g0_manifest']
    mpath = root / ref['path']
    require(mpath.is_file() and file_sha256(mpath) == ref['sha256'], 'g0-manifest.json SHA mismatch')
    return prep, json.loads(mpath.read_text(encoding='utf-8'))


def equiv(args, root=ROOT, log=print) -> dict:
    import v9_d0
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'equiv')
    device = _device(args)
    prep, manifest = _load_g0_manifest(root, eid)
    model_files = sorted({f"{t['item'][k]}" for t in manifest['tasks'] for k in ('policy_path', 'value_path')})
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['prepare'], c['output']['unit']]
                  + ([] if getattr(args, 'skip_runtime_for_tests', False) else model_files))
    rt = _runtime(args)
    msha = prep['g0_manifest']['sha256']
    tasks = manifest['tasks']
    runs = root / RUNS
    partial, final = runs / 'equiv.partial.jsonl', runs / 'equiv.jsonl'
    done = v9_d0.load_partial_rows(partial, 'game_key', {t['game_key'] for t in tasks}, eid, msha)
    skip = bool(getattr(args, 'skip_runtime_for_tests', False))
    todo = [(t, str(root), device, skip) for t in tasks if t['game_key'] not in done]
    workers = int(getattr(args, 'workers', WORKERS))
    log(f'[v9-d-arena] equiv: {len(tasks)} games, {len(done)} resumed, {len(todo)} to run, {workers} workers',
        flush=True)
    worker = getattr(args, 'equiv_worker_for_tests', None) or _equiv_worker
    started = perf_counter()
    if todo:
        with partial.open('a', encoding='utf-8') as handle, _pool(args, workers) as pool:
            def keep(_, row):
                row = {**row, 'experiment_sha256': eid, 'manifest_sha256': msha}
                handle.write(json.dumps(row, separators=(',', ':')) + '\n')
                handle.flush()
                done[row['game_key']] = row
            run_chunks(pool, worker, todo, Progress('v9-d-arena-equiv', len(todo), 'games'), lambda _: 1,
                       unit_name='games', on_result=keep)
    rows = [done[t['game_key']] for t in tasks]
    v9_d0.write_final_rows(final, rows)
    body = judge_equiv(rows, manifest['games'])
    rec = {'format': record_format('equiv'), **log_field(args, 'equiv'), **stamp(sha, eid, guard.check()),
           'device': device, 'workers': workers, 'fast5': rt, 'g0_manifest_sha256': msha,
           'jsonl': final.relative_to(root).as_posix(), 'jsonl_sha256': file_sha256(final),
           'wall_seconds': round(perf_counter() - started, 1), **body}
    p1.publish(out, rec)
    log(f"[v9-d-arena] equiv: {body['verdict']} {body['mismatches']}", flush=True)
    return rec


def suite_sources(root: Path) -> list[dict]:
    import h7r_dev_suites as ds

    rels = [f'{SUITE_DIR}/{name}.json' for name in SOURCE_SUITES]
    for folder in CONTRACT_DIRS:
        if (root / folder).exists():
            rels += [p.relative_to(root).as_posix() for p in sorted((root / folder).glob('*.json'))]
    return [ds.source(root, rel) for rel in rels]


def build_suites(srcs: list[dict], count: int = SUITE_COUNT) -> dict:
    import h7r_dev_suites as ds

    from hybrid import h7r_openings as op

    base = ds.excluded_classes(srcs)
    out, extra = {}, set()
    for label_, seed in seeds.SUITE_ORDER:
        require(seed in seeds.SUITE_SEEDS, f'{seed}: not a registered {seeds.POLICY} suite seed')
        body = op.build_suite(SUITE_RULE, count, seed, exclude_classes=base | extra, distinct_classes=True)
        body['seed_policy'] = seeds.POLICY
        out[label_] = body
        extra |= {o['class_id'] for o in body['openings']}
    return {'suites': out, 'base_classes': len(base)}


def suite_checks(srcs: list[dict], suites: dict, count: int = SUITE_COUNT) -> tuple[dict, list[str]]:
    from hybrid import h7r_openings as op

    three = [m for s in srcs for m in s['moves'] if len(m) == 3]
    overlaps, bad = {}, []
    for label_, body in suites.items():
        by_source = op.overlap(body['openings'], {s['path']: s['moves'] for s in srcs if s['moves']})
        overlaps[label_] = {'by_source_class_id_total': sum(v['class_id'] for v in by_source.values()),
                            'by_source_history_id_total': sum(v['history_id'] for v in by_source.values()),
                            'prefix_of_3_move_openings': op.prefix_overlap(body['openings'], three)}
        if body['count'] != count or len({o['class_id'] for o in body['openings']}) != count:
            bad.append(f'O1-{label_}: not {count} distinct symmetry classes')
        bad += [f'O1-{label_} shares {v["class_id"]} class_id(s) with {p}' for p, v in by_source.items()
                if v['class_id']]
    a, b = (suites[label_] for label_, _ in seeds.SUITE_ORDER)
    cross = {'class_id': len({o['class_id'] for o in a['openings']} & {o['class_id'] for o in b['openings']}),
             'history_id': len({o['history_id'] for o in a['openings']} & {o['history_id'] for o in b['openings']})}
    overlaps['v9-a_vs_v9-b'] = cross
    if any(cross.values()):
        bad.append(f'O1-v9-a vs O1-v9-b overlap {cross}')
    return overlaps, bad


def suites_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, prev, out = _begin(args, root, 'suites')
    require(prev.get('verdict') == 'G0_PASS', f"equiv ended {prev.get('verdict')}: the arena is not opened")
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['equiv']])
    for label_, _ in seeds.SUITE_ORDER:
        require(not (root / suite_path(label_)).exists(), f'{suite_path(label_)} exists: never overwritten')
    srcs = suite_sources(root)
    built = build_suites(srcs)
    overlaps, bad = suite_checks(srcs, built['suites'])
    require(not bad, f'suite checks failed: {bad}')
    meta = {}
    for label_, seed in seeds.SUITE_ORDER:
        rel = suite_path(label_)
        p1.publish(root / rel, built['suites'][label_])
        meta[label_] = {'path': rel, 'sha256': file_sha256(root / rel), 'seed': seed,
                        'count': built['suites'][label_]['count']}
    rec = {'format': record_format('suites'), **log_field(args, 'suites'), **stamp(sha, eid, guard.check()),
           'seed_policy': seeds.POLICY, 'order': [label_ for label_, _ in seeds.SUITE_ORDER],
           'sources': [{'path': s['path'], 'sha256': s['sha256']} for s in srcs],
           'excluded_base_classes': built['base_classes'], 'suites': meta, 'overlaps': overlaps}
    p1.publish(out, rec)
    return rec


def check_suites_record(root: Path, rec: dict) -> None:
    """Deterministic rebuild from the recorded sources: same suites, same files."""
    import h7r_dev_suites as ds

    srcs = []
    for ref in rec['sources']:
        require(file_sha256(root / ref['path']) == ref['sha256'], f"{ref['path']} changed since the build")
        srcs.append(ds.source(root, ref['path']))
    rebuilt = build_suites(srcs)
    _, bad = suite_checks(srcs, rebuilt['suites'])
    require(not bad, f'suite check failed: {bad}')
    for label_, meta in rec['suites'].items():
        disk = json.loads((root / meta['path']).read_text(encoding='utf-8'))
        require(file_sha256(root / meta['path']) == meta['sha256'] and disk == rebuilt['suites'][label_],
                f"{meta['path']}: differs from the record or the deterministic rebuild")


def e1_build(args, root=ROOT, log=print) -> dict:
    import h7r_budget2 as b2
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'e1-build')
    mpath = root / c['output']['e1_manifest']
    require(not mpath.exists(), f'{mpath} exists: never overwritten')
    device = _device(args)
    guard = Guard(root, contract_path(args.contract, root), c,
                  [MODELS['policy'], MODELS['value'], c['output']['suites'], *E1_EXCLUDE])
    check_models(c, root)
    rt = b2.install_and_verify_fast5()
    excluded_d4 = _load_excluded_d4(root)
    src_dir = root / RUNS / 'e1-source'
    src_dir.mkdir(parents=True, exist_ok=True)
    policy, value = str(root / MODELS['policy']), str(root / MODELS['value'])
    workers = int(getattr(args, 'workers', WORKERS))
    pfile = src_dir / 'pool-cache.jsonl'
    pcache = _jsonl_rows(pfile, 'key')
    batches, batch_meta, built = [], [], None
    for b_idx, b_seed in enumerate(seeds.E1_SOURCE_SEED_LIST, 1):
        gfile = src_dir / f'batch-{b_idx}-seed{b_seed}.jsonl'
        done = _jsonl_rows(gfile, 'game_index')
        todo = [(b_seed, i, policy, value, device) for i in range(E1_BATCH_GAMES) if i not in done]
        if todo:
            with gfile.open('a', encoding='utf-8') as fh, _pool(args, workers) as pool:
                def keep(_, row):
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    fh.flush()
                    done[row['game_index']] = row
                run_chunks(pool, b2._play_e1_source_game, todo, Progress(f'v9-e1src-b{b_idx}', len(todo), 'games'),
                           lambda _: 1, unit_name='games', on_result=keep)
        games = [done[i] for i in range(E1_BATCH_GAMES)]
        positions = [p for g in games for p in g['tree_positions']]
        sfile = src_dir / f'batch-{b_idx}-screen.jsonl'
        sdone = _jsonl_rows(sfile, 'key')
        stodo = [p for p in positions if p['key'] not in sdone]
        if stodo:
            with sfile.open('a', encoding='utf-8') as fh, _pool(args, workers) as pool:
                def skeep(_, r):
                    fh.write(json.dumps(r, separators=(',', ':')) + '\n')
                    fh.flush()
                    sdone[r['key']] = r
                run_chunks(pool, b2._screen_task, stodo, Progress(f'v9-e1scr-b{b_idx}', len(stodo), 'positions'),
                           lambda _: 1, unit_name='positions', on_result=skeep)
        sfile.touch()
        batches.append({'batch_seed': b_seed, 'screened': [sdone[p['key']] for p in positions]})
        batch_meta.append({'batch': b_idx, 'seed': b_seed, 'games': len(games), 'tree_positions': len(positions),
                           'games_sha256': file_sha256(gfile), 'screen_sha256': file_sha256(sfile)})

        def pool_batch(new_losses: list[dict], _b: int = b_idx) -> dict:
            ptodo = [(pos, policy, value, device) for pos in new_losses if pos['key'] not in pcache]
            if ptodo:
                with pfile.open('a', encoding='utf-8') as fh, _pool(args, workers) as pool:
                    def pkeep(_, res):
                        fh.write(json.dumps(res, separators=(',', ':')) + '\n')
                        fh.flush()
                        pcache[res['key']] = res
                    run_chunks(pool, b2._pool_task, ptodo, Progress(f'v9-e1pool-b{_b}', len(ptodo), 'positions'),
                               lambda _: 1, unit_name='positions', on_result=pkeep)
            return {pos['key']: pcache[pos['key']] for pos in new_losses}

        built = b2.build_e1_manifest_from_batches(batches, excluded_d4=excluded_d4, pool_batch_fn=pool_batch,
                                                  control_seed=seeds.E1_CONTROL_SEED, min_e1_p=E1_MIN_E1P,
                                                  control_count=E1_CONTROL_COUNT)
        log(f"[v9-d-arena] e1-build batch {b_idx}/{E1_MAX_BATCHES} (seed {b_seed}): "
            f"E1-P={built['e1_p_found']}/{E1_MIN_E1P}", flush=True)
        if built['status'] == 'READY':
            break
    manifest_sha = None
    if built['status'] == 'READY':
        manifest = {**built['manifest'], 'split': 'v9-d-arena-fresh-e1',
                    'policy': {k: c['models']['identity'][k]
                               for k in ('policy_checkpoint_sha256', 'policy_metadata_sha256')},
                    'git_commit': guard.start['git']['commit'], 'git_dirty': False}
        p1.publish(mpath, manifest)
        manifest_sha = file_sha256(mpath)
    status = built['status']
    rec = {'format': record_format('e1-build'), **log_field(args, 'e1-build'), **stamp(sha, eid, guard.check()),
           'status': status, 'verdict': 'INVALID_INSUFFICIENT_E1P' if status != 'READY' else None,
           'batches_used': built['batches_used'], 'e1_p_found': built['e1_p_found'],
           'e1_c_count': built.get('e1_c_count', 0), 'other_loss_found': built['other_loss_found'],
           'dropped': built.get('dropped'), 'manifest_path': c['output']['e1_manifest'] if manifest_sha else None,
           'manifest_sha256': manifest_sha, 'fast5_runtime': rt, 'batches': batch_meta}
    p1.publish(out, rec)
    log(f'[v9-d-arena] e1-build {status} -> {out}', flush=True)
    return rec


def arena_stage(args, root=ROOT, log=print) -> dict:
    import h7c_arena as ar
    import h7r_eval as cli
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    stage = args.cmd
    c, sha, eid, _, out = _begin(args, root, stage)
    erec = committed_record(root, c['output']['e1-build'], 'e1-build record', eid)
    require(erec.get('status') == 'READY', f"e1-build ended {erec.get('status')}: the arena is not played")
    srec = committed_record(root, c['output']['suites'], 'suites record', eid)
    label_, seed = ARENA[stage]
    suite, openings = stage_openings(root, srec, label_)
    device = _device(args)
    skip = bool(getattr(args, 'skip_runtime_for_tests', False))
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['suites'], c['output']['e1-build'], suite['path']]
                  + ([] if skip else [MODELS['policy'], MODELS['value']]))
    if not skip:
        check_models(c, root)
    rt = _runtime(args)
    git = guard.start['git']
    ident = arena_identity(c, eid, stage, suite, seed, device, git) if not skip else {
        'format': 'v9-d-arena-games-v1', 'stage': stage, 'experiment_sha256': eid, 'seed': seed, 'suite': suite,
        'git': git, 'skipped_runtime_for_tests': True}
    sig = digest(ident)
    arm = arm_of(stage, seed)
    tasks = cli.build_tasks(arm, openings)
    by_key = {t['key']: t for t in tasks}
    jsonl = root / RUNS / f'{stage}.jsonl'
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    finished = ar.load_finished(jsonl, set(by_key), sig, log=log)
    for g in finished.values():
        check_game(g, by_key, arm['name'], sig)
    ctx = {'policy': str(root / MODELS['policy']), 'value': str(root / MODELS['value']), 'device': device,
           'signature': sig, 'arm': arm['name'], 'skip_runtime': skip}
    todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
    workers = int(getattr(args, 'workers', WORKERS))
    log(f"[v9-d-arena] {arm['name']}: {len(tasks)} games ({len(finished)} done), workers {workers}, "
        f'signature {sig[:12]}', flush=True)
    chunk = getattr(args, 'chunk_for_tests', None) or _chunk
    started = perf_counter()
    if todo:
        with jsonl.open('a', encoding='utf-8') as fh, _pool(args, workers) as pool:
            def keep(_, rows):
                for row in rows:
                    check_game(row, by_key, arm['name'], sig)
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                fh.flush()
            run_chunks(pool, chunk, [[t] for t in todo], Progress(f'v9-d-{stage}', len(todo), 'games'), len,
                       unit_name='games', on_result=keep)
    games = [finished[t['key']] for t in tasks]
    rec = {'format': record_format(stage), **log_field(args, stage), **stamp(sha, eid, guard.check()),
           'device': device, 'workers': workers, 'fast5': rt, 'suite': suite, 'seed': seed,
           'games': {'jsonl': jsonl.relative_to(root).as_posix(), 'sha256': file_sha256(jsonl),
                     'identity': ident, 'signature': sig, 'games': len(games)},
           'wall_seconds_this_run': round(perf_counter() - started, 1),
           **games_summary(games, openings), 'times': times_summary(games), 'd_descriptive': d_descriptive(games)}
    p1.publish(out, rec)
    s = rec['summary']
    log(f"[v9-d-arena] {stage}: score {s['score']}, results {rec['results']}, time ratio "
        f"{rec['times']['ratio']}", flush=True)
    return rec


def load_arena_games(root: Path, c: dict, eid: str, stage: str, *,
                     require_committed: bool = True) -> tuple[list[dict], list[dict], dict]:
    """An arena stage's games, checked against its record. The record must be committed (judge) unless
    ``require_committed`` is False (``verify`` of the arena stage itself, run before the runner commits it); the suites
    record is always committed by then."""
    import h7r_eval as cli

    rec = committed_record(root, c['output'][stage], f'{stage} record', eid, require_committed=require_committed)
    srec = committed_record(root, c['output']['suites'], 'suites record', eid)
    _, openings = stage_openings(root, srec, ARENA[stage][0])
    gpath = root / rec['games']['jsonl']
    require(gpath.is_file() and file_sha256(gpath) == rec['games']['sha256'], f'{gpath}: games JSONL changed')
    rows = [json.loads(line) for line in gpath.read_text(encoding='utf-8').splitlines() if line.strip()]
    arm = arm_of(stage, ARENA[stage][1])
    tasks = cli.build_tasks(arm, openings)
    by_key = {t['key']: t for t in tasks}
    by = {r['key']: r for r in rows}
    require(set(by) == set(by_key) and len(rows) == len(tasks), f'{stage}: incomplete or duplicated games')
    games = [by[t['key']] for t in tasks]
    for g in games:
        check_game(g, by_key, arm['name'], rec['games']['signature'])
    require(digest(rec['games']['identity']) == rec['games']['signature'], f'{stage}: identity / signature differ')
    return games, openings, rec


def e1_eval(args, root=ROOT, log=print) -> dict:
    import v9_d0
    from e1_evaluate import summarize
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'e1-eval')
    erec = committed_record(root, c['output']['e1-build'], 'e1-build record', eid)
    require(erec.get('status') == 'READY', 'no E1 manifest')
    mpath = root / c['output']['e1_manifest']
    require(mpath.is_file() and committed(mpath, root) and file_sha256(mpath) == erec['manifest_sha256'],
            f'{mpath}: not the committed E1 manifest')
    device = _device(args)
    skip = bool(getattr(args, 'skip_runtime_for_tests', False))
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['e1-build'], c['output']['e1_manifest'], c['output']['arena-b']]
                  + ([] if skip else [MODELS['policy'], MODELS['value']]))
    if not skip:
        check_models(c, root)
    rt = _runtime(args)
    positions = json.loads(mpath.read_text(encoding='utf-8'))['positions']
    msha = erec['manifest_sha256']
    policy, value = str(root / MODELS['policy']), str(root / MODELS['value'])
    workers = int(getattr(args, 'workers', WORKERS))
    task_fn = getattr(args, 'e1_task_for_tests', None) or _e1_task
    results, files = {}, {}
    for arm in ('v9_d1', 'tb_v3'):
        partial = root / RUNS / f'e1-{arm}.partial.jsonl'
        done = v9_d0.load_partial_rows(partial, 'key', {p['key'] for p in positions}, eid, msha)
        todo = [(p, arm, policy, value, device) for p in positions if p['key'] not in done]
        log(f'[v9-d-arena] e1-eval {arm}: {len(positions)} positions, {len(done)} resumed', flush=True)
        if todo:
            with partial.open('a', encoding='utf-8') as fh, _pool(args, workers) as pool:
                def keep(_, row):
                    row = {**row, 'experiment_sha256': eid, 'manifest_sha256': msha}
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    fh.flush()
                    done[row['key']] = row
                run_chunks(pool, task_fn, todo, Progress(f'v9-e1-{arm}', len(todo), 'positions'), lambda _: 1,
                           unit_name='positions', on_result=keep)
        ordered = [done[p['key']] for p in positions]
        truths_of = {p['key']: {**p['truths'], **done[p['key']]['truths_added']} for p in positions}
        summary = summarize(ordered, truths_of)
        results[arm] = {'metrics': summary['metrics'], 'outcomes': summary['outcomes'], 'cost': summary['cost']}
        final = root / RUNS / f'e1-{arm}.jsonl'
        v9_d0.write_final_rows(final, ordered)
        files[arm] = {'path': final.relative_to(root).as_posix(), 'sha256': file_sha256(final)}
    gate = e1_gate(results['v9_d1'], results['tb_v3'])
    rec = {'format': record_format('e1-eval'), **log_field(args, 'e1-eval'), **stamp(sha, eid, guard.check()),
           'device': device, 'workers': workers, 'fast5': rt, 'manifest_sha256': msha, 'positions': len(positions),
           'arms': results, 'files': files, 'gate': gate}
    p1.publish(out, rec)
    log(f"[v9-d-arena] e1-eval gate {gate['verdict']}", flush=True)
    return rec


def judge_stage(args, root=ROOT, log=print) -> dict:
    from hybrid import h7r_eval as ev

    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'judge')
    e1rec = committed_record(root, c['output']['e1-eval'], 'e1-eval record', eid)
    equiv_rec = committed_record(root, c['output']['equiv'], 'equiv record', eid)
    require(equiv_rec.get('verdict') == 'G0_PASS', 'G0 did not pass')
    guard = Guard(root, contract_path(args.contract, root), c, [c['output'][s] for s in STAGES if s != 'judge'])
    tables, all_games, per_suite = {}, [], {}
    for stage in ('arena-a', 'arena-b'):
        games, openings, rec = load_arena_games(root, c, eid, stage)
        name = rec['suite']['name']
        tables[name] = ev.pair_table(games, openings)
        per_suite[name] = games_summary(games, openings)
        all_games += games
    times = times_summary(all_games)
    body = judge_body(tables, times, e1rec['gate'])
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, guard.check()),
           **body, 'e1_gate': e1rec['gate'], 'times': times, 'per_suite': per_suite,
           'descriptive': {'d': d_descriptive(all_games), 'g0': {k: equiv_rec[k] for k in
                                                                ('times_descriptive', 'd_switched', 'e4_over_d')},
                           'd0_offline_time_ratio_s400': 'V9-D0-1 report G_C (mean 1.098, p95 1.139)'}}
    p1.publish(out, rec)
    log(f"[v9-d-arena] judge: {body['verdict']} P {body['P']}", flush=True)
    return rec


# --- verify & CLI -------------------------------------------------------------------------------------------------

def check_stamp(c: dict, eid: str, rec: dict, stage: str, root, contract_rel: str = CONTRACT) -> None:
    rel = c['output'][stage]
    git = rec.get('git') or {}
    require(rec.get('format') == record_format(stage) and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{rel}: not a {stage} record of this experiment from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{rel}: contract file SHA mismatch at commit {git["commit"][:12]}')
    then = json.loads(text)
    require(experiment_sha256(then) == eid and then['approved'].get(stage) is True,
            f'{rel}: {stage} was not approved at its commit')


def _same(a, b) -> bool:
    return json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(args.contract, root)
    stage = args.stage
    rel = c['output'][stage]
    rec = json.loads((root / rel).read_text(encoding='utf-8'))
    crel = contract_path(args.contract, root).relative_to(root).as_posix()
    check_stamp(c, eid, rec, stage, root, contract_rel=crel)
    if stage == 'equiv':
        path = root / rec['jsonl']
        require(path.is_file() and file_sha256(path) == rec['jsonl_sha256'], 'equiv.jsonl changed')
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        prep = json.loads((root / c['output']['prepare']).read_text(encoding='utf-8'))
        body = judge_equiv(rows, prep['g0_manifest']['games'])
        require(all(_same(rec[k], v) for k, v in body.items()), 'equiv record does not match its rows')
    elif stage == 'suites':
        check_suites_record(root, rec)
    elif stage == 'e1-build' and rec.get('status') == 'READY':
        mpath = root / rec['manifest_path']
        require(mpath.is_file() and file_sha256(mpath) == rec['manifest_sha256'], 'E1 manifest missing or changed')
    elif stage in ARENA:
        games, openings, _ = load_arena_games(root, c, eid, stage, require_committed=False)
        again = {**games_summary(games, openings), 'times': times_summary(games), 'd_descriptive': d_descriptive(games)}
        require(all(_same(rec[k], v) for k, v in again.items()), f'{stage} record does not match its games')
    elif stage == 'e1-eval':
        for ref in rec['files'].values():
            require(file_sha256(root / ref['path']) == ref['sha256'], f"{ref['path']} changed")
        require(_same(rec['gate'], e1_gate(rec['arms']['v9_d1'], rec['arms']['tb_v3'])), 'E1 gate differs')
    elif stage == 'judge':
        from hybrid import h7r_eval as ev
        tables, all_games = {}, []
        for s in ('arena-a', 'arena-b'):
            games, openings, arec = load_arena_games(root, c, eid, s)
            tables[arec['suite']['name']] = ev.pair_table(games, openings)
            all_games += games
        e1rec = json.loads((root / c['output']['e1-eval']).read_text(encoding='utf-8'))
        body = judge_body(tables, times_summary(all_games), e1rec['gate'])
        require(all(_same(rec[k], v) for k, v in body.items()), 'judge record does not match the games')
    return {'stage': stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare, 'unit': unit_stage, 'equiv': equiv, 'suites': suites_stage, 'e1-build': e1_build,
               'arena-a': arena_stage, 'arena-b': arena_stage, 'e1-eval': e1_eval, 'judge': judge_stage}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd')
    for name in STAGES:
        p = sub.add_parser(name)
        p.add_argument('--contract', default=None)
        p.add_argument('--device', default=DEVICE)
        p.add_argument('--workers', type=int, default=WORKERS)
        p.add_argument('--log-name', default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    pw.add_argument('--unapproved', action='store_true')
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.error('command required')
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT, approved_all=not args.unapproved)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(body)}), flush=True)
        return
    fn = verify if args.cmd == 'verify' else STAGE_FUNCS[args.cmd]
    print(json.dumps(fn(args), ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
