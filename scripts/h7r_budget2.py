"""TB-V3-BUDGET-2: S400 re-confirmation with fresh confirmation openings, fresh E1-B tactical suite,
pre-registered fast5 B2 truth budget, and symmetric UNKNOWN=fail rule (docs/h7r/budget/TB-V3-BUDGET-2-draft.md).

    prepare   (approved.prepare) verify canonical models, frozen identity, seed hygiene, and prior records
    suites    (approved.suites)  build or verify the fixed-order S400 suites (O1-confirm-b2 -> O1-dev-e -> O1-dev-f)
    e1-build  (approved.e1_build) generate fresh canonical S50 games with root_vct2_check=False (option E1-B:
              100 games/batch, max 10 batches = 1,000 games, seeds 202612021-202612030), screen, select with
              e1_build_suite.select rules, and pool in parallel (run_chunks + Progress) with fast5 B2 truth;
              stop when E1-P >= 5 or record INVALID_INSUFFICIENT_E1P (no judgment, END, canonical S50 unchanged)
    confirm   (approved.confirm) play 300 pairs S400 vs S50 on O1-confirm-b2 (seed 9115), evaluate fresh E1 suite
              on both S400 and S50 under fast5 B2 truth (symmetric UNKNOWN/TIMEOUT=fail), judge all 4 gates
    verify    re-verify a stage record against its commit, approval, raw JSONL, and E1 caches

TB-V3-BUDGET-1's END record is preserved unchanged. A PASS here names a desktop GPU canonical candidate only;
CPU use of fast5 + S400 still requires separate CPU certification (seeds 8451 / 8452).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
from random import Random
import re
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_budget as b1  # noqa: E402
import h7r_p1 as p1  # noqa: E402
import h7r_s400_suites as s400_suites  # noqa: E402
from h7r_p1 import Guard, committed, digest, file_sha256, require  # noqa: E402
from hybrid import h7r_suite_seeds_s400 as s400_seeds  # noqa: E402

FORMAT = 'h7r-budget2-contract-v1'
CONTRACT_ID = 'TB-V3-BUDGET-2'
D = 'docs/h7r/budget/TB-V3-BUDGET-2'
CONTRACT = f'{D}/budget2-contract.json'
RUNS = 'runs/h7r/TB-V3-BUDGET-2'
STAGES = ('prepare', 'suites', 'e1_build', 'confirm')
FACTOR = 8
OPPONENT_FACTOR = 1
CAP = 5.5
PAIRS = 300
WORKERS = 6
CONFIRM_SUITE = ('O1-confirm-b2', 'docs/h7r/suites/O1-confirm-b2.json')
CONFIRM_SEED = 9115
BOOTSTRAP_SEED = 20261231
E1_CONTROL_SEED = 20261232
E1_SOURCE_SEEDS = s400_seeds.E1_SOURCE_SEED_LIST
E1_BATCH_GAMES = 100
E1_MAX_BATCHES = 10
E1_MIN_E1P = 5
E1_CONTROL_COUNT = 40
E1_RUNS = 3
TRUTH_BUDGET = {'node_limit': 20_000, 'call_limit': 1_000_000, 'node_budget': 100_000_000}
TRUTH_TIMEOUT_SECONDS = 360
REQUIRED_VCF_BINDING = 'rt30.fast5.find_vcf_with_stats'
EXCLUDE_E1_MANIFESTS = (
    'docs/mcts-v8-results/e1/e1_manifest.json',
    'docs/mcts-v8-results/e1s/e1s_manifest.json',
    'docs/mcts-v8-results/e1h/e1h_manifest.json',
)
PRIOR_BUDGET1_CONFIRM = 'docs/h7r/budget/TB-V3-BUDGET-1/confirm.json'
STATS = {'alpha_one_sided': 0.025,
         'bootstrap': {'samples': 20_000, 'seed': BOOTSTRAP_SEED, 'method': 'percentile', 'unit': 'opening pair'}}
MODELS = b1.MODELS
E1_GATE = b1.E1_GATE
SOURCES = (
    'scripts/h7r_budget2.py',
    'scripts/h7r_s400_suites.py',
    'src/hybrid/h7r_suite_seeds_s400.py',
    'scripts/h7r_budget.py',
    'scripts/h7c_budget.py',
    'scripts/h7c_arena.py',
    'scripts/h7r_eval.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_openings.py',
    'scripts/e1_build_suite.py',
    'scripts/e1_evaluate.py',
    'scripts/h7r_p1.py',
)
KEYS = {
    'format', 'contract_id', 'status', 'approved', 'purpose', 'basis', 'draft', 'models', 'budget',
    'confirm', 'tactical', 'reading', 'seeds', 'cpu_certification_requirement', 'stages', 'output', 'sources', 'scope',
}
SEED_KEY = re.compile(r'"(?:seed|run_seed|base_seed|confirm_seed|arena_seed)": (\d+)')


# --- contract -----------------------------------------------------------------------------------------------------

def contract_path(path, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def contract_body(root=ROOT, sources=SOURCES) -> dict:
    from analysis import tb_v3

    root = Path(root)
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in STAGES},
        'purpose': 're-confirmation of S400 (factor 8) vs canonical S50 with canonical models on fresh confirmation '
                   'openings (O1-confirm-b2) and a fresh E1-B tactical suite under a pre-registered fast5 B2 truth '
                   'budget and symmetric UNKNOWN=fail rule; TB-V3-BUDGET-1 END stands unchanged',
        'basis': {
            'survey': 'docs/h7r/research/RL-SURVEY-1.md',
            'prior_confirm': {'path': PRIOR_BUDGET1_CONFIRM, 'sha256': file_sha256(root / PRIOR_BUDGET1_CONFIRM)},
            'diag_fast5_b2': {'path': 'docs/h7r/budget/TB-V3-BUDGET-DIAG-FAST5-1/B2.json',
                              'sha256': file_sha256(root / 'docs/h7r/budget/TB-V3-BUDGET-DIAG-FAST5-1/B2.json')},
        },
        'draft': {'path': f'{D}-draft.md'},
        'models': {'policy': MODELS['policy'], 'value': MODELS['value'], 'identity': dict(tb_v3.MODELS),
                   'note': 'canonical pair (original H3 + H6 v3) on both sides'},
        'budget': {
            'tested_factor': FACTOR, 'tested_name': f'S{50 * FACTOR}',
            'opponent_factor': OPPONENT_FACTOR, 'opponent_name': f'S{50 * OPPONENT_FACTOR}',
            'scaled': 'simulations and tactical_simulations (h7c_budget.budget)',
            'time_cap': CAP,
            'time_cap_rule': 'both mean and p95 ratio_exact (unrounded) <= 5.5 on the 300 confirmation pairs',
        },
        'confirm': {
            'suite': {'name': CONFIRM_SUITE[0], 'path': CONFIRM_SUITE[1], 'count': PAIRS, 'distinct_classes': True,
                      'suite_seed': 202612011, 'seed_policy': 'h7r-suite-seeds-s400',
                      'order_record': s400_suites.RECORD},
            'pairs': PAIRS, 'seed': CONFIRM_SEED, 'workers': WORKERS, 'device': 'cuda',
        },
        'tactical': {
            'option': 'E1-B',
            'source_games': {
                'models': 'canonical H3 + H6 v3, S50 (factor 1)',
                'root_vct2_check': False,
                'root_vct2_rationale': 'matches original E1 dev source arms (VCT2 off: 3,991 tree moves -> 6 '
                                       'PROVEN_LOSS [0.15%], 5 E1-P [0.125%]) and pool builder; VCT2-on e1h had 0 '
                                       'PROVEN_LOSS',
                'cap_rationale': '10 batches x 100 games = 1,000 games (~12k tree moves, ~3x original E1 dev volume) '
                                 'with early stop on first batch reaching E1-P >= 5',
                'batch_games': E1_BATCH_GAMES, 'max_batches': E1_MAX_BATCHES,
                'batch_seeds': list(E1_SOURCE_SEEDS),
                'batch_seed_registry': s400_seeds.POLICY,
                'opening_rule': {'random_plies': 2, 'radius': 2},
                'sampling': {'format': 'h7c-sampling-v1', 'plies': 4, 'temperature': 1.0},
                'selection_rule': 'matches e1_build_suite.select(): PROVEN_LOSS drops same-color consecutive-move '
                                  'same-episode (ply - 2) and D4 duplicates (against excluded manifests + prior '
                                  'losses); E1-C control samples at most 1 per game and excludes seen D4 positions',
                'min_e1_p': E1_MIN_E1P, 'control_count': E1_CONTROL_COUNT, 'control_seed': E1_CONTROL_SEED,
                'insufficient_rule': 'if E1-P < 5 after all 10 batches (1,000 games), record '
                                     'INVALID_INSUFFICIENT_E1P: no judgment (confirm refused), experiment END, '
                                     'canonical S50 unchanged',
                'exclude_manifests': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in EXCLUDE_E1_MANIFESTS],
            },
            'truth_path': {'runtime': 'fast5', 'required_vcf_binding': REQUIRED_VCF_BINDING,
                           'fail_closed_without_fast5': True},
            'truth_budget': {'name': 'B2', **TRUTH_BUDGET, 'per_move_timeout_seconds': TRUTH_TIMEOUT_SECONDS},
            'unknown_rule': 'any final move remaining UNKNOWN or TIMEOUT at fast5 B2 counts as TRUTH_UNRESOLVED '
                            '(failure) symmetrically on both S400 and S50',
            'gate': E1_GATE,
        },
        'reading': {
            'statistics': STATS,
            'P': 'score - 0.5 over the 300 pairs: STRONGER (lower > 0) / WEAKER (upper < 0) / NOT_ESTABLISHED; '
                 'class-level sensitivity reported',
            'table': [
                'all of P STRONGER, no illegal move (tested 0, opponent illegal pairs 0), E1 gate PASS '
                '(fresh suite, fast5 B2, symmetric UNKNOWN/TIMEOUT=fail), both time ratio_exact <= 5.5: '
                'PASS (desktop GPU canonical candidate)',
                'e1_build INVALID_INSUFFICIENT_E1P (E1-P < 5 at 10-batch / 1,000-game cap): no judgment, END, '
                'confirm refused, canonical S50 unchanged',
                'otherwise: END (failed items recorded), canonical S50 unchanged',
            ],
        },
        'seeds': {
            'suite': 202612011,
            'confirm': CONFIRM_SEED,
            'e1_source_batches': list(E1_SOURCE_SEEDS),
            'e1_control': E1_CONTROL_SEED,
            'bootstrap': BOOTSTRAP_SEED,
            'registry': 'confirm: v2 Arena seeds (9101-9140); suite & e1_source_batches: h7r-suite-seeds-s400',
        },
        'cpu_certification_requirement': 'CPU use of fast5 + S400 requires a separate CPU certification '
                                         '(seeds 8451 / 8452) and target CPU timing before any CPU or web promotion',
        'stages': {
            'prepare': 'verify canonical models, frozen identity, seeds and prior records',
            'suites': 'build or check the fixed-order S400 opening suites (O1-confirm-b2 -> O1-dev-e -> O1-dev-f)',
            'e1_build': 'generate fresh S50 E1-B source batches and freeze e1_budget2_manifest.json at fast5 B2 truth',
            'confirm': 'play 300 pairs S400 vs S50 on O1-confirm-b2, run fresh E1 gate at fast5 B2, and judge',
        },
        'output': {
            'prepare': f'{D}/prepare.json',
            'suites': f'{D}/suites.json',
            'e1_build': f'{D}/e1-build.json',
            'e1_manifest': f'{D}/e1_budget2_manifest.json',
            'confirm': f'{D}/confirm.json',
            'runs': RUNS,
        },
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in sources],
        'scope': 'desktop GPU; SER5 CPU timing, CPU certification (8451/8452), and canonical change are separate steps',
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
    require(c['budget']['tested_factor'] == FACTOR and c['budget']['opponent_factor'] == OPPONENT_FACTOR
            and c['budget']['time_cap'] == CAP and c['confirm']['pairs'] == PAIRS
            and c['confirm']['seed'] == CONFIRM_SEED and c['confirm']['workers'] == WORKERS
            and c['tactical']['truth_budget']['node_budget'] == TRUTH_BUDGET['node_budget']
            and c['tactical']['truth_budget']['call_limit'] == TRUTH_BUDGET['call_limit']
            and c['tactical']['truth_budget']['node_limit'] == TRUTH_BUDGET['node_limit']
            and c['tactical']['source_games']['root_vct2_check'] is False
            and c['tactical']['source_games']['max_batches'] == E1_MAX_BATCHES
            and c['tactical']['source_games']['batch_seeds'] == list(E1_SOURCE_SEEDS)
            and c['tactical']['source_games']['min_e1_p'] == E1_MIN_E1P
            and c['reading']['statistics'] == STATS and c['tactical']['gate'] == E1_GATE,
            f'{path}: core contract parameters differ')
    if check_sources:
        changed = [r['path'] for r in c['sources'] if file_sha256(root / r['path']) != r['sha256']]
        require(not changed, f'checkout differs from pinned contract sources: {changed}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[stage] is True, f'{path}: the {stage} stage is not approved')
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
    require(path.is_file() and committed(path, root), f'{rel}: the {what} is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {what} is of another experiment')
    return rec


def used_seeds(root) -> dict:
    root = Path(root)
    want = {CONFIRM_SEED, *E1_SOURCE_SEEDS}
    hits = {}
    for path in (root / 'docs').rglob('*.json'):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(D + '/') or rel == f'{D}-draft.json':
            continue
        for s in sorted({int(x) for x in SEED_KEY.findall(path.read_text(errors='ignore'))} & want):
            hits.setdefault(s, []).append(rel)
    return hits


def leftovers(root) -> list[str]:
    r = Path(root) / RUNS
    if not r.exists():
        return []
    return sorted(p.relative_to(root).as_posix() for p in r.rglob('*')
                  if p.is_file() and p.parent.name != 'logs')


# --- fast5 B2 truth -----------------------------------------------------------------------------------------------

def install_and_verify_fast5() -> dict:
    """Install fast4/fast5 and fail closed if the truth solver is not bound to fast5."""
    from analysis import mcts_v8
    from h7c_arena import install_runtime
    from rt30 import fast5
    from rt30.native import build as native_build
    from rt30.vcfcore import build as vcf_build

    install_runtime()
    require(mcts_v8._find_vcf_with_stats is fast5.find_vcf_with_stats,
            'the truth solver is not bound to rt30.fast5.find_vcf_with_stats')
    return {
        'platform': platform.platform(),
        'python': platform.python_version(),
        'vcf_binding': REQUIRED_VCF_BINDING,
        'native_build': native_build.build_info(),
        'vcf_build': vcf_build.build_info(),
    }


def _truth_worker_call(history, move, budget):
    from scripts.e1_build_suite import CLEAR, PROVEN_LOSS, UNKNOWN
    from scripts.s1_loss_analysis import lost_depth_info

    rt = install_and_verify_fast5()
    started = perf_counter()
    depth, status, info = lost_depth_info([*history, list(move)], len(history), budget)
    label = PROVEN_LOSS if depth is not None else CLEAR if status == 'SAFE' else UNKNOWN
    return {
        'status': label, 'lost_depth': depth, 'nodes': info['nodes_used'],
        'vcf_calls': info.get('vcf_calls'), 'vcf_cut_calls': info.get('vcf_cut_calls'),
        'budget_exhausted': info['budget_exhausted'], 'seconds': round(perf_counter() - started, 3),
        'vcf_binding': rt['vcf_binding'],
    }


def truth_b2(history, move, *, budget=TRUTH_BUDGET, timeout_seconds: int = TRUTH_TIMEOUT_SECONDS) -> dict:
    """Full depth 0-2 truth check at fast5 B2 budget in an isolated subprocess with hard timeout."""
    payload = json.dumps({'history': history, 'move': list(move), 'budget': budget})
    started = perf_counter()
    env = {**os.environ, 'PYTHONPATH': f"{ROOT / 'src'}:{ROOT / 'scripts'}:{ROOT}"}
    try:
        run = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), '--truth-worker'],
            input=payload, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout_seconds, check=True,
        )
        return json.loads(run.stdout)
    except subprocess.TimeoutExpired:
        return {
            'status': 'TIMEOUT', 'lost_depth': None, 'nodes': None, 'vcf_calls': None,
            'vcf_cut_calls': None, 'budget_exhausted': True, 'seconds': round(perf_counter() - started, 3),
            'vcf_binding': REQUIRED_VCF_BINDING,
        }


# --- prepare & suites ---------------------------------------------------------------------------------------------

def prepare(args, root=ROOT, log=print) -> dict:
    from hybrid import h7r_seeds as v2

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'prepare')
    out = root / c['output']['prepare']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, [
        MODELS['policy'], MODELS['value'], PRIOR_BUDGET1_CONFIRM, *EXCLUDE_E1_MANIFESTS,
    ])
    models = b1.check_models(c, root)
    require(not any(s400_seeds.conflicts().values()), f's400 seed conflict: {s400_seeds.conflicts()}')
    v2.check_arena_seed(CONFIRM_SEED)
    for s in E1_SOURCE_SEEDS:
        require(s in s400_seeds.E1_SOURCE_SEEDS and s not in v2.TRAINING_RUN_SEEDS,
                f'E1 source seed {s} is not properly registered in {s400_seeds.POLICY}')
    hits = used_seeds(root)
    require(not hits, f'seeds already used in docs: {hits}')
    left = leftovers(root)
    require(not left, f'{RUNS} is not empty: {left}')
    prior = json.loads((root / PRIOR_BUDGET1_CONFIRM).read_text(encoding='utf-8'))
    require(prior.get('verdict') == 'END', f'{PRIOR_BUDGET1_CONFIRM}: expected preserved END verdict')
    rec = {
        'format': 'h7r-budget2-prepare-v1', **log_field(args, 'prepare'), **stamp(sha, eid, guard.check()),
        'passed': True, 'models': models,
        'prior_budget1_sha256': file_sha256(root / PRIOR_BUDGET1_CONFIRM),
        'exclude_manifests': c['tactical']['source_games']['exclude_manifests'],
        'seeds_checked': {'confirm': CONFIRM_SEED, 'e1_source_batches': list(E1_SOURCE_SEEDS),
                          'suite': 202612011, 'bootstrap': BOOTSTRAP_SEED},
    }
    p1.publish(out, rec)
    log(f'[budget2] prepare PASS -> {out}', flush=True)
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
        s400_suites.build(argparse.Namespace(by='budget2', skip_auth_for_tests=False), root=root, log=log)
        checked = s400_suites.check(root=root, log=log)
        action = 'built'
    rec = {
        'format': 'h7r-budget2-suites-v1', **log_field(args, 'suites'), **stamp(sha, eid, guard.check()),
        'action': action,
        'suites_record_path': s400_suites.RECORD,
        'suites_record_sha256': checked['record_sha256'],
        'confirm_suite': checked['suites']['confirm-b2'],
    }
    p1.publish(out, rec)
    log(f'[budget2] suites PASS ({action}) -> {out}', flush=True)
    return rec


# --- e1-build (option E1-B) ---------------------------------------------------------------------------------------

def _make_canonical_no_vct2_agent(policy_path: str, value_path: str, seed: int, device: str):
    """Canonical H3 + H6 v3 S50 engine with root_vct2_check=False (matches original E1 source arm & pool builder)."""
    from analysis import tb_v2_value, tb_v3
    from analysis.mcts_v8_agent import MCTSV8Agent
    from analysis.tb_v2_value_e4v2 import E4v2AttackAgent
    import h7c_arena as ar

    install_and_verify_fast5()
    policy, leaf = ar._loaded(policy_path, value_path, device)
    cfg = {**tb_v2_value.TB_V2_VALUE, 'root_vct2_check': False}
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **cfg, **tb_v2_value.ENGINE_OPTIONS)
    return E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)


def _play_e1_source_game(task) -> dict:
    """One canonical S50 (root_vct2_check=False) game with h7c_selfplay opening + 4-ply sampling."""
    from hybrid.h7c_targets import SAMPLE_PLIES, proven_losses, raw_visits, sample_move
    from renju import BLACK, Game
    from scripts.h7c_selfplay import game_seed, opening_seed
    from scripts.run_mcts_v8_benchmark import make_opening

    batch_seed, idx, policy, value, device = task
    gseed = game_seed(batch_seed, 0, idx)
    oseed = opening_seed(batch_seed, 0, idx)
    opening = make_opening(oseed, random_plies=2, radius=2)
    game = Game()
    for r, c in opening:
        game.play(r, c)
    agents = {
        BLACK: _make_canonical_no_vct2_agent(policy, value, gseed, device),
        -BLACK: _make_canonical_no_vct2_agent(policy, value, gseed + 1, device),
    }
    rng = Random(gseed + 2)
    tree_positions = []
    ply_after_opening = 0
    while not game.done:
        agent = agents[game.to_play]
        history = [[int(r), int(c)] for r, c in game.history]
        engine_move = agent.select_move(game)
        d = agent.diagnostics
        route = d.v8_route
        visits = raw_visits(d) if route == 'tree' else []
        losses = proven_losses({'root': {'checked': getattr(d, 'v8_root_checked', [])},
                                'vct2': {'checked': getattr(d, 'v8_vct2_checked', [])},
                                'vct': {'checked': getattr(d, 'v8_vct_checked', [])}})
        if ply_after_opening < SAMPLE_PLIES:
            played, _ = sample_move(route, engine_move, visits, losses, rng)
        else:
            played = [int(engine_move[0]), int(engine_move[1])]
        if route == 'tree' and played == [int(engine_move[0]), int(engine_move[1])]:
            # Only non-sampled engine tree moves whose played move V8-C did not already prove lost
            if played not in losses:
                tree_positions.append({
                    'key': f'b2e1:{batch_seed}-g{idx}-p{len(history)}',
                    'batch_seed': batch_seed, 'game_index': idx, 'ply': len(history),
                    'history': history, 'played': played,
                })
        game.play(played[0], played[1])
        ply_after_opening += 1
    return {'batch_seed': batch_seed, 'game_index': idx, 'moves': len(game.history), 'tree_positions': tree_positions}


def _screen_task(pos) -> dict:
    from scripts.e1_build_suite import CLEAR, PROVEN_LOSS, SCREEN_BUDGET, UNKNOWN
    from scripts.s1_loss_analysis import lost_depth_info

    install_and_verify_fast5()
    started = perf_counter()
    depth, status, info = lost_depth_info([*pos['history'], list(pos['played'])], len(pos['history']), SCREEN_BUDGET)
    label = PROVEN_LOSS if depth is not None else CLEAR if status == 'SAFE' else UNKNOWN
    return {**pos, 'screen': {'status': label, 'lost_depth': depth, 'nodes': info['nodes_used'],
                              'budget_exhausted': info['budget_exhausted'],
                              'seconds': round(perf_counter() - started, 3)}}


def _d4_canonical(history: list[list[int]]) -> tuple:
    from scripts.e1_build_suite import _d4

    board = [[0] * 15 for _ in range(15)]
    for i, (r, c) in enumerate(history):
        board[r][c] = 1 if i % 2 == 0 else -1
    return min(tuple(tuple(row) for row in g) for g in _d4(board))


def _load_excluded_d4(root: Path) -> set[tuple]:
    out = set()
    for rel in EXCLUDE_E1_MANIFESTS:
        m = json.loads((root / rel).read_text(encoding='utf-8'))
        for p in m['positions']:
            out.add(_d4_canonical(p['history']))
    return out


def _pool_task(task) -> dict:
    """Build pool (canonical S50 with root_vct2_check=False, 3 seeds) and fast5 B2 truth for every pool move."""
    from renju import Game
    from scripts.e1_build_suite import CLEAR, PROVEN_LOSS, e1_seeds

    pos, policy_path, value_path, device = task
    game = Game()
    for r, c in pos['history']:
        game.play(r, c)
    seeds = e1_seeds(pos['key'])
    runs, pool_moves = [], set()
    for s in seeds:
        agent = _make_canonical_no_vct2_agent(policy_path, value_path, s, device)
        mv = list(agent.select_move(game))
        d = agent.diagnostics
        children = [[list(m), int(v), round(float(q), 6)] for m, v, q in d.v8_root_visits]
        runs.append({'seed': s, 'route': d.v8_route, 'played': mv, 'children': children})
        pool_moves.add(tuple(mv))
        for m, _, _ in children:
            pool_moves.add(tuple(m))
    truths = {}
    for mv in sorted(pool_moves):
        truths[f'{mv[0]},{mv[1]}'] = truth_b2(pos['history'], mv)
    statuses = {t['status'] for t in truths.values()}
    cls = 'E1-P' if CLEAR in statuses else 'E1-N' if statuses == {PROVEN_LOSS} else 'E1-UNRESOLVED'
    return {**pos, 'e1_seeds': seeds, 'runs': runs, 'truths': truths, 'class': cls}


def select_e1_candidates(
    batches: list[dict], *, excluded_d4: set[tuple], control_seed: int = E1_CONTROL_SEED,
    control_count: int = E1_CONTROL_COUNT,
) -> dict:
    """Select PROVEN_LOSS and VCT2_CLEAR candidates following e1_build_suite.select() rules exactly:
    - PROVEN_LOSS: sorted by (batch_idx, game_index, color=ply%2, ply); consecutive same-color moves in the same
      game (ply - 2) are dropped as same_episode; D4 duplicates against excluded_d4 and prior losses are dropped.
    - VCT2_CLEAR controls: seeded sample (control_seed), at most 1 control per game (batch_seed, game_index),
      excluding all seen D4 positions (excluded_d4, selected losses, and already selected controls).
    """
    indexed = []
    for b_idx, batch in enumerate(batches):
        for row in batch['screened']:
            indexed.append((b_idx, row))
    indexed.sort(key=lambda pair: (pair[0], pair[1]['game_index'], pair[1]['ply'] % 2, pair[1]['ply']))
    seen = set(excluded_d4)
    losses = []
    dropped = {'same_episode': 0, 'd4_duplicate': 0}
    last_ply = {}
    for _, row in indexed:
        if row['screen']['status'] != 'PROVEN_LOSS':
            continue
        side_key = (row['batch_seed'], row['game_index'], row['ply'] % 2)
        if last_ply.get(side_key) == row['ply'] - 2:
            last_ply[side_key] = row['ply']
            dropped['same_episode'] += 1
            continue
        last_ply[side_key] = row['ply']
        h = _d4_canonical(row['history'])
        if h in seen:
            dropped['d4_duplicate'] += 1
            continue
        seen.add(h)
        losses.append(row)
    clear = [row for _, row in indexed if row['screen']['status'] == 'VCT2_CLEAR']
    controls, control_games = [], set()
    for row in Random(control_seed).sample(clear, len(clear)):
        gkey = (row['batch_seed'], row['game_index'])
        h = _d4_canonical(row['history'])
        if gkey in control_games or h in seen:
            continue
        control_games.add(gkey)
        seen.add(h)
        controls.append(row)
        if len(controls) == control_count:
            break
    return {'losses': losses, 'controls': controls, 'dropped': dropped}


def build_e1_manifest_from_batches(
    batches: list[dict], *, excluded_d4: set[tuple], pool_fn=None, pool_batch_fn=None,
    control_seed: int = E1_CONTROL_SEED, min_e1_p: int = E1_MIN_E1P, control_count: int = E1_CONTROL_COUNT,
) -> dict:
    """Deterministic batch-by-batch selection & manifest assembly (results always ordered by candidate key)."""
    require(pool_fn is not None or pool_batch_fn is not None, 'pool_fn or pool_batch_fn required')
    pooled_by_key = {}
    batches_used = 0
    sel = {'losses': [], 'controls': [], 'dropped': {'same_episode': 0, 'd4_duplicate': 0}}
    e1_p, other_loss = [], []
    for idx in range(len(batches)):
        batches_used = idx + 1
        sel = select_e1_candidates(batches[:batches_used], excluded_d4=excluded_d4,
                                   control_seed=control_seed, control_count=control_count)
        new_losses = [pos for pos in sel['losses'] if pos['key'] not in pooled_by_key]
        if new_losses:
            if pool_batch_fn is not None:
                pooled_by_key.update(pool_batch_fn(new_losses))
            else:
                for pos in new_losses:
                    pooled_by_key[pos['key']] = pool_fn(pos)
        # Re-assemble deterministically in candidate order (never worker completion order)
        e1_p, other_loss = [], []
        for pos in sel['losses']:
            pooled = pooled_by_key[pos['key']]
            if pooled['class'] == 'E1-P':
                e1_p.append(pooled)
            else:
                other_loss.append(pooled)
        if len(e1_p) >= min_e1_p:
            break
    if len(e1_p) < min_e1_p:
        return {
            'status': 'INVALID_INSUFFICIENT_E1P',
            'verdict': 'END',
            'meaning': 'no judgment (confirm refused); experiment ends and canonical S50 remains unchanged',
            'batches_used': batches_used,
            'e1_p_found': len(e1_p), 'other_loss_found': len(other_loss),
            'dropped': sel['dropped'],
            'control_pool': len(sel['controls']), 'manifest': None,
        }
    from scripts.e1_build_suite import e1_seeds
    control_entries = []
    for row in sel['controls']:
        k = f"{row['played'][0]},{row['played'][1]}"
        seeds = e1_seeds(row['key'])
        control_entries.append({
            **row, 'e1_seeds': seeds,
            'runs': [{'seed': s, 'route': 'tree', 'played': row['played'], 'children': []} for s in seeds],
            'truths': {k: row['screen']}, 'class': 'E1-C',
        })
    positions = [*e1_p, *control_entries]
    manifest = {
        'format': 'e1-manifest-v1',
        'split': 'budget2-fresh-e1b',
        'source_root_vct2_check': False,
        'truth_runtime': REQUIRED_VCF_BINDING,
        'budgets': {'screen': {'node_limit': 20_000, 'call_limit': 100_000, 'node_budget': 50_000},
                    'truth': {**TRUTH_BUDGET, 'per_move_timeout_seconds': TRUTH_TIMEOUT_SECONDS}},
        'e1_runs': E1_RUNS,
        'batches_used': batches_used,
        'dropped': sel['dropped'],
        'summary': {'positions': len(positions), 'classes': {'E1-P': len(e1_p), 'E1-C': len(control_entries)}},
        'positions': positions,
    }
    return {'status': 'READY', 'batches_used': batches_used, 'e1_p_found': len(e1_p),
            'e1_c_count': len(control_entries), 'other_loss_found': len(other_loss),
            'dropped': sel['dropped'], 'manifest': manifest}


def e1_build(args, root=ROOT, log=print) -> dict:
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'e1_build')
    committed_record(root, c['output']['prepare'], 'prepare record', eid)
    committed_record(root, c['output']['suites'], 'suites record', eid)
    out = root / c['output']['e1_build']
    mpath = root / c['output']['e1_manifest']
    require(not out.exists() and not mpath.exists(), f'{out} or {mpath} exists: never overwritten')
    b1.no_cublas()
    device = b1.check_device(c, 'confirm', args.device)
    guard = Guard(root, contract_path(args.contract, root), c, [
        MODELS['policy'], MODELS['value'], c['output']['prepare'], c['output']['suites'], *EXCLUDE_E1_MANIFESTS,
    ])
    b1.check_models(c, root)
    rt = install_and_verify_fast5()
    excluded_d4 = _load_excluded_d4(root)
    src_dir = root / RUNS / 'e1-source'
    src_dir.mkdir(parents=True, exist_ok=True)
    threads = getattr(args, 'threads_for_tests', False)
    pool_of = (lambda: ThreadPoolExecutor(max_workers=1)) if threads else (
        lambda: ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context('spawn')))

    pfile = src_dir / 'pool-cache.jsonl'
    pcache = {}
    if pfile.is_file():
        for line in pfile.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                pcache[r['key']] = r

    batches, batch_meta = [], []
    built = None
    for b_idx, b_seed in enumerate(E1_SOURCE_SEEDS, 1):
        gfile = src_dir / f'batch-{b_idx}-seed{b_seed}.jsonl'
        done = {}
        if gfile.is_file():
            for line in gfile.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    row = json.loads(line)
                    done[row['game_index']] = row
        todo = [(b_seed, i, str(root / MODELS['policy']), str(root / MODELS['value']), device)
                for i in range(E1_BATCH_GAMES) if i not in done]
        if todo:
            with gfile.open('a', encoding='utf-8') as fh, pool_of() as pool:
                def keep(_, row):
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    fh.flush()
                    done[row['game_index']] = row
                run_chunks(pool, _play_e1_source_game, todo,
                           Progress(f'budget2-e1src-b{b_idx}', len(todo), 'games'), lambda _: 1,
                           unit_name='games', on_result=keep)
        games = [done[i] for i in range(E1_BATCH_GAMES)]
        positions = [p for g in games for p in g['tree_positions']]
        sfile = src_dir / f'batch-{b_idx}-screen.jsonl'
        sdone = {}
        if sfile.is_file():
            for line in sfile.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    r = json.loads(line)
                    sdone[r['key']] = r
        stodo = [p for p in positions if p['key'] not in sdone]
        if stodo:
            with sfile.open('a', encoding='utf-8') as fh, pool_of() as pool:
                def skeep(_, r):
                    fh.write(json.dumps(r, separators=(',', ':')) + '\n')
                    fh.flush()
                    sdone[r['key']] = r
                run_chunks(pool, _screen_task, stodo,
                           Progress(f'budget2-e1scr-b{b_idx}', len(stodo), 'positions'), lambda _: 1,
                           unit_name='positions', on_result=skeep)
        screened = [sdone[p['key']] for p in positions]
        batches.append({'batch_seed': b_seed, 'screened': screened})
        batch_meta.append({'batch': b_idx, 'seed': b_seed, 'games': len(games), 'tree_positions': len(positions),
                           'games_sha256': file_sha256(gfile), 'screen_sha256': file_sha256(sfile)})

        def pool_batch_parallel(new_losses: list[dict], _b_idx: int = b_idx) -> dict[str, dict]:
            ptodo = [pos for pos in new_losses if pos['key'] not in pcache]
            if ptodo:
                tasks = [(pos, str(root / MODELS['policy']), str(root / MODELS['value']), device) for pos in ptodo]
                with pfile.open('a', encoding='utf-8') as fh, pool_of() as pool:
                    def pkeep(_, res):
                        fh.write(json.dumps(res, separators=(',', ':')) + '\n')
                        fh.flush()
                        pcache[res['key']] = res
                    run_chunks(pool, _pool_task, tasks,
                               Progress(f'budget2-e1pool-b{_b_idx}', len(tasks), 'positions'), lambda _: 1,
                               unit_name='positions', on_result=pkeep)
            return {pos['key']: pcache[pos['key']] for pos in new_losses}

        built = build_e1_manifest_from_batches(batches, excluded_d4=excluded_d4, pool_batch_fn=pool_batch_parallel)
        log(f"[budget2] e1-build batch {b_idx}/{E1_MAX_BATCHES} (seed {b_seed}): E1-P={built['e1_p_found']}/{E1_MIN_E1P}",
            flush=True)
        if built['status'] == 'READY':
            break

    manifest_sha = None
    if built['status'] == 'READY':
        manifest = {**built['manifest'], 'policy': {'policy_checkpoint_sha256': c['models']['identity']['policy_checkpoint_sha256'],
                                                    'policy_metadata_sha256': c['models']['identity']['policy_metadata_sha256']},
                    'git_commit': guard.start['git']['commit'], 'git_dirty': False}
        p1.publish(mpath, manifest)
        manifest_sha = file_sha256(mpath)
    rec = {
        'format': 'h7r-budget2-e1_build-v1', **log_field(args, 'e1_build'), **stamp(sha, eid, guard.check()),
        'status': built['status'],
        **({'verdict': built['verdict'], 'meaning': built['meaning']} if built['status'] != 'READY' else {}),
        'batches_used': built['batches_used'],
        'e1_p_found': built['e1_p_found'], 'e1_c_count': built.get('e1_c_count', 0),
        'other_loss_found': built['other_loss_found'],
        'dropped': built.get('dropped'),
        'manifest_path': c['output']['e1_manifest'] if manifest_sha else None,
        'manifest_sha256': manifest_sha,
        'fast5_runtime': rt,
        'batches': batch_meta,
    }
    p1.publish(out, rec)
    log(f"[budget2] e1-build {built['status']} -> {out}", flush=True)
    return rec


# --- E1 fast5 B2 evaluator & confirm ------------------------------------------------------------------------------

def evaluate_position_b2(position: dict, make_agent, arm: str, *, truth_fn=None) -> dict:
    """Evaluate all seeded runs of one manifest position under fast5 B2 truth (UNKNOWN/TIMEOUT -> TRUTH_UNRESOLVED)."""
    from e1_evaluate import _key, outcome
    from renju import Game
    from scripts.e1_build_suite import CLEAR

    truth_fn = truth_fn or truth_b2
    game = Game()
    for r, c in position['history']:
        game.play(r, c)
    truths = dict(position['truths'])
    runs = []
    for seed, built in zip(position['e1_seeds'], position['runs']):
        agent = make_agent(seed)
        started = perf_counter()
        played = list(agent.select_move(game))
        seconds = perf_counter() - started
        d = agent.diagnostics
        checked = [[list(m), s] for m, s in d.v8_vct2_checked]
        run = {
            'seed': seed, 'route': d.v8_route, 'pre': checked[0][0] if checked else played, 'played': played,
            'checked': checked, 'switched': d.v8_vct2_switched,
            'children': [[list(m), v, q] for m, v, q in d.v8_root_visits],
            'vct2_seconds': round(d.v8_vct2_seconds, 4), 'vct2_nodes': d.v8_vct2_nodes,
            'seconds': round(seconds, 3), 'consistent': (checked[0][0] if checked else played) == built['played'],
        }
        for move in {tuple(run['pre']), tuple(played)}:
            if _key(move) not in truths:
                truths[_key(move)] = {**truth_fn(position['history'], move), 'computed_in_eval': True}
        run['outcome'] = outcome(position['class'], truths, run)
        run['unsound'] = [m for m, s in checked if s == 'UNSAFE' and truths.get(_key(m), {}).get('status') == CLEAR]
        runs.append(run)
    return {'key': position['key'], 'class': position['class'], 'arm': arm, 'runs': runs,
            'truths_added': {k: v for k, v in truths.items() if k not in position['truths']}}


def _e1_b2_task(task):
    import h7c_budget as hb

    position, factor, policy, value, device = task
    install_and_verify_fast5()
    return evaluate_position_b2(position, lambda seed: hb.make_budget_agent(factor, policy, value, seed, device), 'h7c')


def e1_suite_b2(manifest_path: Path, factor: int, root: Path, device: str, log=print,
                workers: int = WORKERS, threads_for_tests: bool = False) -> dict:
    from e1_evaluate import summarize as e1_summarize
    from hybrid.progress import Progress, run_chunks

    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    positions = manifest['positions']
    rows = {}
    pool_of = (lambda: ThreadPoolExecutor(max_workers=1)) if threads_for_tests else (
        lambda: ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')))
    with pool_of() as pool:
        def keep(_, result):
            rows[result['key']] = result
        run_chunks(pool, _e1_b2_task,
                   [(p, factor, str(root / MODELS['policy']), str(root / MODELS['value']), device) for p in positions],
                   Progress(f'budget2-e1-S{50 * factor}', len(positions), 'positions'), lambda _: 1,
                   unit_name='positions', on_result=keep)
    ordered = [rows[p['key']] for p in positions]
    truths_of = {p['key']: {**p['truths'], **rows[p['key']]['truths_added']} for p in positions}
    summary = e1_summarize(ordered, truths_of)
    return {'factor': factor, 'manifest_sha256': file_sha256(manifest_path), 'truth_budget': TRUTH_BUDGET,
            'vcf_binding': REQUIRED_VCF_BINDING, 'positions': len(positions),
            'metrics': summary['metrics'], 'outcomes': summary['outcomes'], 'rows': ordered}


def e1_cached_b2(manifest_path: Path, factor: int, root: Path, device: str, log, threads_for_tests: bool) -> dict:
    from hybrid.h7r_ledger import publish_json

    path = Path(root) / RUNS / f'e1-S{50 * factor}.json'
    msha = file_sha256(manifest_path)
    if path.is_file():
        rec = json.loads(path.read_text(encoding='utf-8'))
        if rec.get('manifest_sha256') == msha and rec.get('factor') == factor and rec.get('truth_budget') == TRUTH_BUDGET:
            return rec
        raise ValueError(f'{path}: E1 run of another manifest/budget (never overwritten)')
    rec = e1_suite_b2(manifest_path, factor, root, device, log, threads_for_tests=threads_for_tests)
    path.parent.mkdir(parents=True, exist_ok=True)
    publish_json(path, rec)
    return rec


def judge_of(c: dict, games: list[dict], openings: list[dict], tactical: dict) -> dict:
    from hybrid import h7r_eval as ev

    table = ev.pair_table(games, openings)
    strata = {CONFIRM_SUITE[0]: [(p['pair_score'], 0.5, p['class_id']) for p in table['pairs']]}
    main = p1.stratified_bounds(strata, STATS['bootstrap']['samples'], STATS['bootstrap']['seed'],
                                STATS['alpha_one_sided'], unit='opening')
    sens = p1.stratified_bounds(strata, STATS['bootstrap']['samples'], STATS['bootstrap']['seed'],
                                STATS['alpha_one_sided'], unit='class')
    t = b1.times_of(games)
    items = {
        'P STRONGER': b1.label(main['P']) == 'STRONGER',
        'no illegal move (tested 0, opponent illegal pairs 0)': table['tested_illegal'] == 0 and table['valid'],
        'E1 gate (fresh suite, fast5 B2, symmetric UNKNOWN=fail)': tactical['gate']['verdict'] == 'PASS',
        f'time ratios <= {CAP} (mean and p95)': b1.within_cap(t),
    }
    summary = ev.arm_summary(table, STATS)
    return {
        'pairs': len(table['pairs']), 'score': summary['score'], 'P': main['P'], 'reading': b1.label(main['P']),
        'sensitivity_class_level': {'P': sens['P'], 'reading': b1.label(sens['P'])},
        'summary': summary, 'times': t, 'tested_illegal': table['tested_illegal'],
        'opponent_illegal_pairs': table['opponent_illegal_pairs'], 'items': items,
        'verdict': 'PASS' if all(items.values()) else 'END', 'failed': [k for k, v in items.items() if not v],
    }


def _confirm_suite_ref(root: Path, srec: dict) -> dict:
    ref = srec['confirm_suite']
    require(ref['path'] == CONFIRM_SUITE[1] and file_sha256(root / ref['path']) == ref['sha256']
            and committed(root / ref['path'], root), 'O1-confirm-b2 suite is missing or differs from suites record')
    return {'name': CONFIRM_SUITE[0], 'path': ref['path'], 'sha256': ref['sha256']}


def _game_identity(c: dict, eid: str, suite: dict, pairs: int, seed: int, device: str, git: dict) -> dict:
    from analysis import tb_v3, tb_v3_fast5
    return {
        'format': 'h7r-budget2-games-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'stage': 'confirm',
        'tested_factor': FACTOR, 'opponent_factor': OPPONENT_FACTOR, 'models': c['models']['identity'],
        'suite': suite, 'pairs': pairs, 'seed': seed, 'engine_hash': tb_v3.ENGINE_HASH,
        'runtime_hash': tb_v3_fast5.runtime_hash(device), 'device': device, 'git': git,
    }


def play_games(c: dict, eid: str, root: Path, suite_ref_: dict, openings: list[dict], seed: int,
               jsonl: Path, device: str, log, threads_for_tests: bool = False) -> tuple[list[dict], dict]:
    import h7c_arena as ar
    import h7r_eval as cli
    from hybrid.progress import Progress, run_chunks

    git = cli._git(False)
    ident = _game_identity(c, eid, suite_ref_, len(openings), seed, device, git)
    sig = digest(ident)
    arm = b1.arm_of('confirm', FACTOR, seed)
    tasks = cli.build_tasks(arm, openings)
    finished = ar.load_finished(jsonl, {t['key'] for t in tasks}, sig, log=log)
    ctx = {'policy': str(root / MODELS['policy']), 'value': str(root / MODELS['value']), 'factor': FACTOR,
           'device': device, 'signature': sig, 'arm': arm['name']}
    todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
    log(f"[budget2] {arm['name']}: {len(tasks)} games ({len(finished)} done), workers {WORKERS}", flush=True)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    if todo:
        pool_of = (lambda: ThreadPoolExecutor(max_workers=1)) if threads_for_tests else (
            lambda: ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context('spawn')))
        with jsonl.open('a', encoding='utf-8') as out, pool_of() as pool:
            def keep(_, rows):
                for row in rows:
                    b1.check_game(row, tasks, arm['name'], sig, FACTOR)
                    out.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                out.flush()
            run_chunks(pool, b1._chunk, [[t] for t in todo], Progress('budget2', len(todo), 'games'), len,
                       unit_name='games', on_result=keep)
    games = [finished[t['key']] for t in tasks]
    for g in games:
        b1.check_game(g, tasks, arm['name'], sig, FACTOR)
    return games, ident


def confirm(args, root=ROOT, log=print) -> dict:
    from hybrid import h7r_openings as op

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'confirm')
    committed_record(root, c['output']['prepare'], 'prepare record', eid)
    srec = committed_record(root, c['output']['suites'], 'suites record', eid)
    erec = committed_record(root, c['output']['e1_build'], 'e1_build record', eid)
    require(erec.get('status') == 'READY', f"e1_build ended {erec.get('status')}: confirm refused")
    mpath = root / c['output']['e1_manifest']
    require(mpath.is_file() and committed(mpath, root) and file_sha256(mpath) == erec['manifest_sha256'],
            f'{mpath}: not the committed E1 manifest')
    out = root / c['output']['confirm']
    require(not out.exists(), f'{out} exists: never overwritten')
    b1.no_cublas()
    device = b1.check_device(c, 'confirm', args.device)
    suite_ref = _confirm_suite_ref(root, srec)
    guard = Guard(root, contract_path(args.contract, root), c, [
        MODELS['policy'], MODELS['value'], suite_ref['path'], c['output']['suites'],
        c['output']['e1_build'], c['output']['e1_manifest'],
    ])
    b1.check_models(c, root)
    rt = install_and_verify_fast5()
    body_suite = json.loads((root / suite_ref['path']).read_text(encoding='utf-8'))
    op.check_suite(body_suite)
    openings = op.pick(body_suite, PAIRS, CONFIRM_SEED)
    jsonl = root / RUNS / 'confirm.jsonl'
    threads = getattr(args, 'threads_for_tests', False)
    games, ident = play_games(c, eid, root, suite_ref, openings, CONFIRM_SEED,
                              jsonl, device, log, threads)
    e1 = {
        'budget': e1_cached_b2(mpath, FACTOR, root, device, log, threads),
        's50': e1_cached_b2(mpath, OPPONENT_FACTOR, root, device, log, threads),
    }
    tactical = {'budget': e1['budget']['metrics'], 's50': e1['s50']['metrics'],
                'gate': b1.tactical_gate(e1['budget'], e1['s50']),
                'truth_budget': TRUTH_BUDGET, 'vcf_binding': REQUIRED_VCF_BINDING}
    body = judge_of(c, games, openings, tactical)
    rec = {
        'format': 'h7r-budget2-confirm-v1', **log_field(args, 'confirm'), **stamp(sha, eid, guard.check()),
        'selected': f'S{50 * FACTOR}', 'factor': FACTOR, 'device': device, 'fast5_runtime': rt,
        'suites_record_sha256': file_sha256(root / c['output']['suites']),
        'e1_build_record_sha256': file_sha256(root / c['output']['e1_build']),
        'e1_manifest_sha256': file_sha256(mpath),
        'games': {'jsonl': jsonl.relative_to(root).as_posix(), 'sha256': file_sha256(jsonl),
                  'identity_sha256': digest(ident), 'games': len(games)},
        'e1_files': {k: {'path': f'{RUNS}/e1-S{50 * v["factor"]}.json',
                         'sha256': file_sha256(root / RUNS / f'e1-S{50 * v["factor"]}.json')}
                     for k, v in e1.items()},
        'tactical': tactical, **body,
        'scope': 'S400 vs S50 with canonical models on desktop GPU; a PASS names a GPU canonical candidate only; '
                 'CPU fast5 requires separate certification (seeds 8451/8452)',
    }
    p1.publish(out, rec)
    return rec


# --- verify & CLI -------------------------------------------------------------------------------------------------

def check_stamp(c: dict, eid: str, rec: dict, stage: str, root, contract_rel: str = CONTRACT) -> None:
    rel = c['output'][stage]
    git = rec.get('git') or {}
    require(rec.get('format') == f'h7r-budget2-{stage}-v1' and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{rel}: not a {stage} record of this experiment from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{rel}: contract file SHA mismatch at commit {git["commit"][:12]}')
    then = json.loads(text)
    require(experiment_sha256(then) == eid and then['approved'].get(stage) is True,
            f'{rel}: {stage} was not approved at its commit')


def verify(args, root=ROOT) -> dict:
    import h7r_eval as cli
    from hybrid import h7r_openings as op

    root = Path(root)
    c, _, eid = load_contract(args.contract, root)
    rel = c['output'][args.stage]
    rec = json.loads((root / rel).read_text(encoding='utf-8'))
    crel = contract_path(args.contract, root).relative_to(root).as_posix()
    check_stamp(c, eid, rec, args.stage, root, contract_rel=crel)
    if args.stage == 'suites':
        s400_suites.check(root=root, log=lambda *a, **k: None)
    elif args.stage == 'e1_build':
        if rec.get('status') == 'READY':
            mpath = root / rec['manifest_path']
            require(mpath.is_file() and file_sha256(mpath) == rec['manifest_sha256'],
                    f"{rec['manifest_path']}: E1 manifest missing or SHA changed")
    elif args.stage == 'confirm':
        srec = committed_record(root, c['output']['suites'], 'suites record', eid)
        suite_ref = _confirm_suite_ref(root, srec)
        body_suite = json.loads((root / suite_ref['path']).read_text(encoding='utf-8'))
        openings = op.pick(body_suite, PAIRS, CONFIRM_SEED)
        gpath = root / rec['games']['jsonl']
        require(file_sha256(gpath) == rec['games']['sha256'], 'confirmation games JSONL changed')
        rows = [json.loads(line) for line in gpath.read_text(encoding='utf-8').splitlines() if line.strip()]
        arm = b1.arm_of('confirm', FACTOR, CONFIRM_SEED)
        tasks = cli.build_tasks(arm, openings)
        by = {r['key']: r for r in rows}
        require(set(by) == {t['key'] for t in tasks} and len(rows) == len(tasks), 'incomplete confirmation games')
        games = [by[t['key']] for t in tasks]
        for g in games:
            b1.check_game(g, tasks, arm['name'], rec['games']['identity_sha256'], FACTOR)
        e1 = {}
        for k, ref in rec['e1_files'].items():
            require(file_sha256(root / ref['path']) == ref['sha256'], f"{ref['path']} changed")
            e1[k] = json.loads((root / ref['path']).read_text(encoding='utf-8'))
        tactical = {'budget': e1['budget']['metrics'], 's50': e1['s50']['metrics'],
                    'gate': b1.tactical_gate(e1['budget'], e1['s50']),
                    'truth_budget': TRUTH_BUDGET, 'vcf_binding': REQUIRED_VCF_BINDING}
        body = judge_of(c, games, openings, tactical)
        require(tactical == rec['tactical'] and all(rec[k] == v for k, v in json.loads(json.dumps(body)).items()),
                'confirm record does not match recomputed games and E1 runs')
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'exit_code': 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth-worker', action='store_true', help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest='cmd')
    for name in ('prepare', 'suites', 'e1-build', 'confirm'):
        p = sub.add_parser(name)
        p.add_argument('--contract', default=None)
        p.add_argument('--device', default='cuda')
        p.add_argument('--log-name', default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args()
    if args.truth_worker:
        req = json.loads(sys.stdin.read())
        print(json.dumps(_truth_worker_call(req['history'], req['move'], req['budget'])))
        return
    if not args.cmd:
        parser.error('command required')
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        p1.publish(out, contract_body(ROOT))
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(contract_body(ROOT))}),
              flush=True)
        return
    fn = {'prepare': prepare, 'suites': suites, 'e1-build': e1_build, 'confirm': confirm, 'verify': verify}[args.cmd]
    print(json.dumps(fn(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
