"""V9-D0-1: offline CPU screen of Candidate D (sibling-VCF line replay) vs B0 at fixed 50k budget.

Contract draft: ``docs/h7r/v9/V9-D0-1-draft.md`` (approved 2026-12-06).
Never modifies any frozen TB-V3 / fast5 / runtime / model file; only imports frozen modules
plus ``analysis.v9_relevance``. Follows the H7-R contract pattern: fixed contract JSON,
experiment SHA excluding ``approved``, ``Guard``, ``p1.publish`` no-overwrite, ``Progress`` +
``run_chunks``, resumable JSONL, and ``verify``.

Stages:
    prepare   verify V9-OBSERVE-1 record & raw SHAs, check frozen integrity & fast5 binding,
              build deterministic M (179 mistake positions) and N (all matched plies) manifest
    unit      run all 4 required unit/property test suites of ``tests.test_v9_relevance`` under fast5
    mistakes  (CPU, fast5) run B0-50k, D-50k, R (B0-2M) + G-S truth checks on all M (179) positions
    normal    (CPU, fast5) run B0-50k & D-50k on all N stage4/stage5/tree plies + G-S / pre-m truth checks
    report    compute mechanical gates (G-S, G-R, G-E, G-C), verdict, and descriptive tables
    verify    re-verify a published stage record against git commit, clean tree, approval, and contract SHA
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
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

import h7r_budget as hb_time  # noqa: E402
import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, digest, file_sha256, require  # noqa: E402

FORMAT = 'v9-d0-contract-v1'
CONTRACT_ID = 'V9-D0-1'
D = 'docs/h7r/v9/V9-D0-1'
CONTRACT = f'{D}/d0-contract.json'
RUNS = 'runs/h7r/V9-D0-1'
OBS_DOC = 'docs/h7r/v9/V9-OBSERVE-1'
OBS_RUNS = 'runs/h7r/V9-OBSERVE-1'
STAGES = ('prepare', 'unit', 'mistakes', 'normal', 'report')

STAGE_ROUTES = ('stage4', 'stage5')
CHECKED_ROUTES = ('stage4', 'stage5', 'tree')
M_BUNDLES = ('S400-A', 'S50-A')
ALL_BUNDLES = ('S400-A', 'S50-A', 'S400-B', 'S50-B')
S400_BUNDLES = ('S400-A', 'S400-B')
S50_BUNDLES = ('S50-A', 'S50-B')

VCT2_50K_BUDGET = {'node_limit': 20_000, 'call_limit': 20_000, 'node_budget': 50_000}
REF_2M_BUDGET = {'node_limit': 100_000, 'call_limit': 100_000, 'node_budget': 2_000_000}
TRUTH_DEFAULT_BUDGET = {'node_limit': 100_000, 'call_limit': 1_000_000, 'node_budget': 10_000_000}

REPLAY_K = 4
TREE_MAX_CHILDREN = 4
MIN_RESCUED_DELTA_TOTAL = 10
MIN_RESCUED_DELTA_S400_A = 5
MAX_B0_RESCUED_REGRESSION = 0
MAX_MEAN_TIME_RATIO = 1.3
MAX_P95_TIME_RATIO = 1.5

SOURCES = (
    'scripts/v9_d0.py',
    'src/analysis/v9_relevance.py',
    'tests/test_v9_relevance.py',
    'tests/test_v9_d0.py',
    'scripts/h7r_p1.py',
    'scripts/h7r_budget.py',
    'scripts/h7r_budget2.py',
    'scripts/h7_e4_truth.py',
    'src/analysis/selective_vct.py',
    'src/analysis/e3_arms.py',
    'src/analysis/mcts_v8.py',
    'src/analysis/threats.py',
    'src/analysis/tb_v2_value.py',
    'src/analysis/tb_v3_fast5.py',
    'src/search/mcts.py',
    'src/search/mcts_v5.py',
    'src/search/mcts_v7.py',
)
KEYS = {
    'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis',
    'inputs', 'candidate', 'budgets', 'gates', 'stages', 'output', 'sources', 'scope',
}

Move = tuple[int, int]


# --- contract -----------------------------------------------------------------------------------------------------

def contract_path(path, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def experiment_sha256(contract: dict) -> str:
    body = {k: v for k, v in contract.items() if k != 'approved'}
    return digest(body)


def _observe_input_manifest(root: Path) -> dict:
    """Committed V9-OBSERVE-1 record SHAs and expected raw runs/ file SHAs."""
    records = {}
    for stage in ('prepare', 'replay', 'observe-S400', 'observe-S50', 'report'):
        rel = f'{OBS_DOC}/{stage}.json'
        path = root / rel
        require(path.is_file(), f'{rel}: missing V9-OBSERVE-1 committed record')
        records[stage] = {'path': rel, 'sha256': file_sha256(path)}
    prep = json.loads((root / records['prepare']['path']).read_text(encoding='utf-8'))
    rep = json.loads((root / records['replay']['path']).read_text(encoding='utf-8'))
    obs400 = json.loads((root / records['observe-S400']['path']).read_text(encoding='utf-8'))
    obs50 = json.loads((root / records['observe-S50']['path']).read_text(encoding='utf-8'))
    raw = {
        'samples': {'path': prep['samples_path'], 'expected_sha256': prep['samples_sha256']},
        'replay': {'path': rep['replay_jsonl'], 'expected_sha256': rep['replay_jsonl_sha256']},
        'observe_S400': {'path': obs400['jsonl'], 'expected_sha256': obs400['jsonl_sha256']},
        'observe_S50': {'path': obs50['jsonl'], 'expected_sha256': obs50['jsonl_sha256']},
    }
    return {
        'observe_experiment_sha256': prep['experiment_sha256'],
        'records': records,
        'raw': raw,
    }


def contract_body(root=ROOT, *, approved_all: bool = True) -> dict:
    root = Path(root)
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {stage: bool(approved_all) for stage in STAGES},
        'purpose': (
            'Offline CPU pre-screen of Candidate D (sibling-VCF line replay in RelevanceSelectiveSolver) '
            'versus plain SelectiveSolver (B0) at fixed TB-V3 50k budget across V9-OBSERVE-1 mistakes M '
            'and normal moves N before opening a Stage-2 S400 arena'
        ),
        'draft': {
            'path': 'docs/h7r/v9/V9-D0-1-draft.md',
            'approved_date': '2026-12-06',
            'reapprovals': [
                '2026-12-06: review of 1499f16 (G-V tree reproduction, stage order_error, '
                'resume rows pinned to experiment and manifest SHA, N G-S scope stated)',
            ],
            'decisions': {
                'offline_prescreen_before_arena': True,
                'stage5_included_in_d_package': True,
                'pause_p1_and_tactics_t2_t6_until_d_verdict': True,
                'p2b_closed': True,
            },
        },
        'basis': {
            'v9_entry': {
                'path': 'docs/h7r/v9/V9-ENTRY-2.md',
                'sha256': file_sha256(root / 'docs/h7r/v9/V9-ENTRY-2.md'),
            },
            'observe_report': {
                'path': f'{OBS_DOC}/report.json',
                'sha256': file_sha256(root / f'{OBS_DOC}/report.json'),
            },
        },
        'inputs': _observe_input_manifest(root),
        'candidate': {
            'id': 'D',
            'solver': 'analysis.v9_relevance.RelevanceSelectiveSolver',
            'baseline_solver': 'analysis.selective_vct.SelectiveSolver',
            'replay_k': REPLAY_K,
            'stage_routes': list(STAGE_ROUTES),
            'tree_max_children': TREE_MAX_CHILDREN,
            'replacement_rule': 'E3-S on stage4/stage5, S3/TB-V3 _vct2_veto on tree (unchanged)',
        },
        'budgets': {
            'vct2_50k': dict(VCT2_50K_BUDGET),
            'ref_2m': dict(REF_2M_BUDGET),
            'truth': dict(TRUTH_DEFAULT_BUDGET),
        },
        'gates': {
            'G_V': {'max_b0_tree_mismatch': 0,
                    'rule': 'B0-50k tree walk reproduces the recorded v8_vct2_checked and played move on M and N'},
            'G_S': {'max_unsound': 0},
            'G_R': {'max_missed_vs_b0': 0},
            'G_E': {
                'min_rescued_delta_total': MIN_RESCUED_DELTA_TOTAL,
                'min_rescued_delta_s400_a': MIN_RESCUED_DELTA_S400_A,
                'max_b0_rescued_regression': MAX_B0_RESCUED_REGRESSION,
            },
            'G_C': {
                'scope': 'S400',
                'bundles': list(S400_BUNDLES),
                'formula': 'mean(t_new)/mean(t_base) and p95(t_new)/p95(t_base) over all S400 matched loser moves',
                'percentile_rule': 'h7r_budget.percentile (nearest-rank)',
                'max_mean_ratio': MAX_MEAN_TIME_RATIO,
                'max_p95_ratio': MAX_P95_TIME_RATIO,
            },
        },
        'stages': list(STAGES),
        'output': {
            'prepare': f'{D}/prepare.json',
            'unit': f'{D}/unit.json',
            'mistakes': f'{D}/mistakes.json',
            'normal': f'{D}/normal.json',
            'report': f'{D}/report.json',
            'runs_dir': RUNS,
        },
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in SOURCES],
        'scope': 'offline CPU screen only; no arena games, no frozen engine/runtime/model/canonical/web changes',
    }


def load_contract(path=None, root=ROOT, stage=None, *, check_sources: bool = True) -> tuple[dict, str, str]:
    root = Path(root)
    cpath = contract_path(path, root)
    require(cpath.is_file(), f'{cpath}: D0 contract missing')
    raw = cpath.read_text(encoding='utf-8')
    c = json.loads(raw)
    require(set(c) == KEYS and c.get('format') == FORMAT and c.get('contract_id') == CONTRACT_ID
            and c.get('status') == 'fixed', f'{cpath}: invalid V9-D0-1 contract')
    require(set(c.get('approved', {})) == set(STAGES)
            and all(isinstance(v, bool) for v in c['approved'].values()),
            f'{cpath}: invalid approved stage map')
    if check_sources:
        for entry in c['sources']:
            rel, want = entry['path'], entry['sha256']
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
    require(path.is_file(), f'{rel}: missing {what}')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('contract_id') == CONTRACT_ID and rec.get('experiment_sha256') == eid,
            f'{rel}: {what} does not match experiment {eid[:12]}')
    return rec


def _run_frozen_check(root: Path) -> dict:
    cmd = [sys.executable, str(root / 'scripts/check_track_b_frozen.py')]
    env = {**subprocess.os.environ, 'PYTHONPATH': str(root / 'src')}
    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    require(proc.returncode == 0, f'check_track_b_frozen.py failed:\n{proc.stdout}\n{proc.stderr}')
    return {'passed': True, 'lines': proc.stdout.strip().splitlines()[-3:]}


# --- package evaluation (B0 vs D on stage and tree positions) -----------------------------------------------------

def _run_single_check(solver_cls, game, move: Move, budget: dict, *, replay_k: int | None = None) -> dict:
    kwargs = {'node_limit': budget['node_limit'], 'call_limit': budget['call_limit'],
              'node_budget': budget['node_budget']}
    if replay_k is not None:
        kwargs['replay_k'] = replay_k
    solver = solver_cls(**kwargs)
    started = perf_counter()
    status = solver._bounded(game, tuple(move), None, None, lambda g: solver.after_move(g, 2)[0])
    elapsed = perf_counter() - started
    return {
        'move': [int(move[0]), int(move[1])],
        'status': status,
        'nodes': int(solver.nodes_used),
        'calls': int(solver.vcf_calls),
        'seconds': round(elapsed, 6),
        'replay_attempts': int(getattr(solver, 'replay_attempts', 0)),
        'replay_hits': int(getattr(solver, 'replay_hits', 0)),
        'replay_moves': int(getattr(solver, 'replay_moves', 0)),
        'replay_seconds': round(float(getattr(solver, 'replay_seconds', 0.0)), 6),
    }


def _aggregate_checks(checks: list[dict], *, final: Move, final_tier: str, final_status: str,
                      switched: bool, total_seconds: float) -> dict:
    return {
        'checked': checks,
        'final': [int(final[0]), int(final[1])],
        'final_tier': final_tier,
        'final_status': final_status,
        'switched': bool(switched),
        'nodes': sum(c['nodes'] for c in checks),
        'calls': sum(c['calls'] for c in checks),
        'seconds': round(total_seconds, 6),
        'replay_attempts': sum(c['replay_attempts'] for c in checks),
        'replay_hits': sum(c['replay_hits'] for c in checks),
        'replay_moves': sum(c['replay_moves'] for c in checks),
        'replay_seconds': round(sum(c['replay_seconds'] for c in checks), 6),
    }


def evaluate_stage_package(game, route: str, played: Move, v8_vct_checked, *, solver_cls, budget: dict,
                           replay_k: int | None = None) -> dict:
    """E3-S stage depth-2 check + replacement walk (V9-D0-1 §2.4 & §4)."""
    from analysis.e3_arms import stage_defense_order
    from analysis.mcts_v8 import _not_immediately_lost
    from analysis.tb_v2_value import TB_V2_VALUE
    from analysis.threats import UNSAFE

    started = perf_counter()
    played = tuple(played)
    v8a = {tuple(mv): st for mv, st in v8_vct_checked}
    v7_move = tuple(v8_vct_checked[0][0]) if v8_vct_checked else played

    first = _run_single_check(solver_cls, game, played, budget, replay_k=replay_k)
    first['tier'] = 'played'
    checks = [first]
    final, tier, final_status = played, 'played', first['status']
    order_error = None
    if first['status'] == UNSAFE:
        try:
            order = stage_defense_order(
                game, route, v7_move,
                candidate_limit=TB_V2_VALUE['candidate_limit'],
                neighborhood_radius=TB_V2_VALUE['neighborhood_radius'],
            )
        except ValueError as exc:  # route / position mismatch: no replacement, recorded (never crashes the stage)
            order_error = str(exc)
            order = []
        for mv, mv_tier in order:
            if mv == played or v8a.get(mv) == UNSAFE or not _not_immediately_lost(game, mv):
                continue
            c = _run_single_check(solver_cls, game, mv, budget, replay_k=replay_k)
            c['tier'] = mv_tier
            checks.append(c)
            if c['status'] != UNSAFE:
                final, tier, final_status = mv, mv_tier, c['status']
                break
    total_seconds = perf_counter() - started
    out = _aggregate_checks(checks, final=final, final_tier=tier, final_status=final_status,
                            switched=(final != played), total_seconds=total_seconds)
    out['order_error'] = order_error
    return out


def tree_root_order(chosen: Move, v8_root_visits) -> list[Move]:
    """Exact ``mcts_v8._root_order(chosen, children)`` reconstructed from replay diagnostics."""
    chosen = tuple(chosen)
    rest = sorted(
        ((tuple(mv), int(vis), float(val)) for mv, vis, val in v8_root_visits if tuple(mv) != chosen),
        key=lambda t: (-t[1], -t[2], t[0]),
    )
    return [chosen] + [t[0] for t in rest]


def evaluate_tree_package(game, chosen: Move, v8_root_visits, v8_root_checked, *, solver_cls, budget: dict,
                          max_children: int = TREE_MAX_CHILDREN, replay_k: int | None = None) -> dict:
    """Exact ``mcts_v8._vct2_veto`` walk (V9-D0-1 §2.4 & §4)."""
    from analysis.mcts_v8 import _not_immediately_lost
    from analysis.threats import UNSAFE

    started = perf_counter()
    chosen = tuple(chosen)
    root_status = {tuple(mv): st for mv, st in v8_root_checked}
    order = tree_root_order(chosen, v8_root_visits)

    first = _run_single_check(solver_cls, game, chosen, budget, replay_k=replay_k)
    first['tier'] = 'chosen'
    checks = [first]
    final, tier, final_status = chosen, 'chosen', first['status']
    if first['status'] == UNSAFE:
        for rank, mv in enumerate(order[1:max_children], start=2):
            if root_status.get(mv) == UNSAFE or not _not_immediately_lost(game, mv):
                continue
            c = _run_single_check(solver_cls, game, mv, budget, replay_k=replay_k)
            c['tier'] = f'rank{rank}'
            checks.append(c)
            if c['status'] != UNSAFE:
                final, tier, final_status = mv, f'rank{rank}', c['status']
                break
    total_seconds = perf_counter() - started
    return _aggregate_checks(checks, final=final, final_tier=tier, final_status=final_status,
                             switched=(final != chosen), total_seconds=total_seconds)


def classify_mistake_outcome(pkg: dict, m_move: Move, a_safe: set[Move], a_unknown: set[Move]) -> str:
    """Classify package output on a mistake position M (V9-D0-1 §4)."""
    from analysis.threats import UNSAFE

    m_move = tuple(m_move)
    final = tuple(pkg['final'])
    m_check = next((c for c in pkg['checked'] if tuple(c['move']) == m_move), None)
    m_proved = (m_check is not None and m_check['status'] == UNSAFE)
    if final == m_move:
        return 'kept_m' if m_proved else 'not_detected'
    if final in a_safe:
        return 'rescued'
    if final in a_unknown:
        return 'unresolved'
    return 'lost'


def find_gr_misses(b0_pkg: dict, d_pkg: dict) -> list[dict]:
    """Every move checked by B0 as UNSAFE that D checked and did not prove UNSAFE (G-R)."""
    from analysis.threats import UNSAFE

    d_by_move = {tuple(c['move']): c['status'] for c in d_pkg['checked']}
    misses = []
    for c in b0_pkg['checked']:
        if c['status'] != UNSAFE:
            continue
        mv = tuple(c['move'])
        d_st = d_by_move.get(mv)
        if d_st != UNSAFE:
            misses.append({'move': [mv[0], mv[1]], 'b0_status': c['status'], 'd_status': d_st})
    return misses


def tree_reproduction(b0_pkg: dict, played: Move, v8_vct2_checked) -> dict:
    """Does the B0-50k tree walk reproduce the recorded TB-V3 veto (same checks, statuses and final move)?

    TB-V3 already ran ``_vct2_veto`` at this budget with this solver, so B0 must match the replay diagnostics
    exactly; any mismatch is a harness defect (V9-D0-1 §5 G-V), not an effect of D.
    """
    recorded = [[[int(mv[0]), int(mv[1])], st] for mv, st in v8_vct2_checked]
    measured = [[[int(c['move'][0]), int(c['move'][1])], c['status']] for c in b0_pkg['checked']]
    final_ok = tuple(b0_pkg['final']) == tuple(played)
    checks_ok = measured == recorded
    return {'reproduced': bool(final_ok and checks_ok), 'final_ok': final_ok, 'checks_ok': checks_ok,
            'recorded': recorded, 'measured': measured}


# --- workers ------------------------------------------------------------------------------------------------------

def _build_game(prefix_moves: list[list[int]]):
    from renju import Game

    g = Game()
    for r, c in prefix_moves:
        g.play(int(r), int(c))
    return g


def evaluate_mistake_task(task: dict, *, fast5: bool = True, replay_k: int = REPLAY_K,
                          budget_50k: dict = VCT2_50K_BUDGET, budget_2m: dict = REF_2M_BUDGET,
                          truth_budget: dict = TRUTH_DEFAULT_BUDGET) -> dict:
    """Evaluate one M position: B0-50k, D-50k, R (B0-2M), G-R check, and G-S truth/2M checks."""
    if fast5:
        import h7r_budget2 as b2
        b2.install_and_verify_fast5()
    import h7_e4_truth as truth_mod
    from analysis.selective_vct import SelectiveSolver
    from analysis.threats import SAFE, UNSAFE
    from analysis.v9_relevance import RelevanceSelectiveSolver

    prefix = task['prefix_moves']
    g = _build_game(prefix)
    route = task['route']
    m_move = tuple(task['m_move'])
    a_safe = {tuple(a) for a in task['safe_alternatives']}
    a_unknown = {tuple(a) for a in task['unknown_alternatives']}

    if route in STAGE_ROUTES:
        b0 = evaluate_stage_package(g, route, m_move, task['v8_vct_checked'],
                                    solver_cls=SelectiveSolver, budget=budget_50k)
        d = evaluate_stage_package(g, route, m_move, task['v8_vct_checked'],
                                   solver_cls=RelevanceSelectiveSolver, budget=budget_50k, replay_k=replay_k)
        ref = evaluate_stage_package(g, route, m_move, task['v8_vct_checked'],
                                     solver_cls=SelectiveSolver, budget=budget_2m)
    else:
        chosen = tuple(task['v8_vct2_checked'][0][0]) if task['v8_vct2_checked'] else m_move
        b0 = evaluate_tree_package(g, chosen, task['v8_root_visits'], task['v8_root_checked'],
                                   solver_cls=SelectiveSolver, budget=budget_50k)
        d = evaluate_tree_package(g, chosen, task['v8_root_visits'], task['v8_root_checked'],
                                  solver_cls=RelevanceSelectiveSolver, budget=budget_50k, replay_k=replay_k)
        ref = evaluate_tree_package(g, chosen, task['v8_root_visits'], task['v8_root_checked'],
                                    solver_cls=SelectiveSolver, budget=budget_2m)

    b0_tree = tree_reproduction(b0, m_move, task['v8_vct2_checked']) if route not in STAGE_ROUTES else None
    b0_outcome = classify_mistake_outcome(b0, m_move, a_safe, a_unknown)
    d_outcome = classify_mistake_outcome(d, m_move, a_safe, a_unknown)
    ref_outcome = classify_mistake_outcome(ref, m_move, a_safe, a_unknown)
    gr_misses = find_gr_misses(b0, d)

    # G-S check on every move D proved UNSAFE:
    #   (a) truth finishes NOT_FOUND -> unsound
    #   (b) R (B0-2M) finishes SAFE -> unsound
    b0_map = {tuple(c['move']): c['status'] for c in b0['checked']}
    ref_map = {tuple(c['move']): c['status'] for c in ref['checked']}
    gs_checks = []
    for c in d['checked']:
        if c['status'] != UNSAFE:
            continue
        mv = tuple(c['move'])
        # (b) B0-2M status
        if mv in ref_map:
            r_status = ref_map[mv]
        elif b0_map.get(mv) == UNSAFE:
            r_status = UNSAFE  # B0-50k already proved it UNSAFE without replay
        else:
            r_status = _run_single_check(SelectiveSolver, g, mv, budget_2m)['status']
        # (a) truth status (reuse V9-OBSERVE-1 results when already determined!)
        if mv == m_move:
            t_class = 'OBSERVE_LOSS'
        elif mv in a_safe:
            t_class = 'NOT_FOUND'  # proven safe by V9-OBSERVE-1 truth!
        elif mv in a_unknown:
            t_class = truth_mod.solve([*prefix, list(mv)], truth_budget)['class']
        else:
            # In V9-OBSERVE-1, every legal alternative to m was tested by truth; moves not in A or A_unknown were lost.
            # Double-check with truth only if B0-50k did not also prove UNSAFE (belt-and-suspenders).
            if b0_map.get(mv) == UNSAFE:
                t_class = 'OBSERVE_LOSS'
            else:
                t_class = truth_mod.solve([*prefix, list(mv)], truth_budget)['class']
        unsound_a = (t_class == 'NOT_FOUND')
        unsound_b = (r_status == SAFE)
        gs_checks.append({
            'move': [mv[0], mv[1]], 'truth_class': t_class, 'ref_2m_status': r_status,
            'unsound_truth': unsound_a, 'unsound_ref_2m': unsound_b,
        })

    # Quiet-move remainder indicator on m (R == SAFE while m is truth-losing).
    ref_m_check = next((c for c in ref['checked'] if tuple(c['move']) == m_move), None)
    if ref_m_check is not None:
        ref_m_status = ref_m_check['status']
    else:
        ref_m_status = _run_single_check(SelectiveSolver, g, m_move, budget_2m)['status']

    return {
        'game_key': task['game_key'],
        'bundle': task['bundle'],
        'route': route,
        'ply': task['ply'],
        'cause': task['cause'],
        'm_move': list(m_move),
        'b0': b0,
        'd': d,
        'ref_2m': ref,
        'b0_outcome': b0_outcome,
        'd_outcome': d_outcome,
        'ref_2m_outcome': ref_outcome,
        'ref_m_status': ref_m_status,
        'b0_tree_reproduction': b0_tree,
        'gr_misses': gr_misses,
        'gs_checks': gs_checks,
    }


def evaluate_normal_task(task: dict, *, fast5: bool = True, replay_k: int = REPLAY_K,
                         budget_50k: dict = VCT2_50K_BUDGET, budget_2m: dict = REF_2M_BUDGET,
                         truth_budget: dict = TRUTH_DEFAULT_BUDGET) -> dict:
    """Evaluate one N checked ply (stage4/stage5/tree): B0-50k, D-50k, G-R, and G-S / pre-m truth checks."""
    if fast5:
        import h7r_budget2 as b2
        b2.install_and_verify_fast5()
    import h7_e4_truth as truth_mod
    from analysis.selective_vct import SelectiveSolver
    from analysis.threats import SAFE, UNSAFE
    from analysis.v9_relevance import RelevanceSelectiveSolver

    prefix = task['prefix_moves']
    g = _build_game(prefix)
    route = task['route']
    played = tuple(task['move'])

    if route in STAGE_ROUTES:
        b0 = evaluate_stage_package(g, route, played, task['v8_vct_checked'],
                                    solver_cls=SelectiveSolver, budget=budget_50k)
        d = evaluate_stage_package(g, route, played, task['v8_vct_checked'],
                                   solver_cls=RelevanceSelectiveSolver, budget=budget_50k, replay_k=replay_k)
    else:
        chosen = tuple(task['v8_vct2_checked'][0][0]) if task['v8_vct2_checked'] else played
        b0 = evaluate_tree_package(g, chosen, task['v8_root_visits'], task['v8_root_checked'],
                                   solver_cls=SelectiveSolver, budget=budget_50k)
        d = evaluate_tree_package(g, chosen, task['v8_root_visits'], task['v8_root_checked'],
                                  solver_cls=RelevanceSelectiveSolver, budget=budget_50k, replay_k=replay_k)

    b0_tree = tree_reproduction(b0, played, task['v8_vct2_checked']) if route not in STAGE_ROUTES else None
    gr_misses = find_gr_misses(b0, d)
    b0_map = {tuple(c['move']): c['status'] for c in b0['checked']}

    # G-S verification on N (V9-D0-1 §5 G-S, scope on N):
    #   - Every move D proved UNSAFE where B0-50k did NOT prove UNSAFE -> run both R (B0-2M) and truth.
    #   - Every pre-m vetoed first move (before m, outside loss tail) -> also run truth (false-veto audit).
    is_pre_m = bool(task['is_pre_m'])
    gs_checks = []
    pre_m_veto_truth = None
    for idx, c in enumerate(d['checked']):
        if c['status'] != UNSAFE:
            continue
        mv = tuple(c['move'])
        b0_also_unsafe = (b0_map.get(mv) == UNSAFE)
        need_gs = (not b0_also_unsafe)
        need_pre_m = (idx == 0 and is_pre_m)
        if not need_gs and not need_pre_m:
            continue
        r_status = UNSAFE if b0_also_unsafe else _run_single_check(SelectiveSolver, g, mv, budget_2m)['status']
        t_class = truth_mod.solve([*prefix, list(mv)], truth_budget)['class']
        entry = {
            'move': [mv[0], mv[1]], 'is_first': (idx == 0), 'b0_also_unsafe': b0_also_unsafe,
            'truth_class': t_class, 'ref_2m_status': r_status,
            'unsound_truth': (t_class == 'NOT_FOUND'), 'unsound_ref_2m': (r_status == SAFE),
        }
        gs_checks.append(entry)
        if need_pre_m:
            pre_m_veto_truth = entry

    return {
        'row_id': task['row_id'],
        'game_key': task['game_key'],
        'bundle': task['bundle'],
        'ply': task['ply'],
        'route': route,
        'is_pre_m': is_pre_m,
        't_base': task['t_base'],
        'b0': b0,
        'd': d,
        'b0_tree_reproduction': b0_tree,
        'gr_misses': gr_misses,
        'gs_checks': gs_checks,
        'pre_m_veto_truth': pre_m_veto_truth,
    }


def _mistake_worker(args_tuple):
    task, fast5, replay_k, b50, b2m, btruth = args_tuple
    return evaluate_mistake_task(task, fast5=fast5, replay_k=replay_k,
                                 budget_50k=b50, budget_2m=b2m, truth_budget=btruth)


def _normal_worker(args_tuple):
    task, fast5, replay_k, b50, b2m, btruth = args_tuple
    return evaluate_normal_task(task, fast5=fast5, replay_k=replay_k,
                                budget_50k=b50, budget_2m=b2m, truth_budget=btruth)


# --- manifest building & reporting / mechanical gate --------------------------------------------------------------

def build_manifest(c: dict, root: Path) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Load V9-OBSERVE-1 raw files, verify SHAs, and build M and N task lists + passthrough S400/S50 times."""
    raw = c['inputs']['raw']
    verified_raw = {}
    for key, info in raw.items():
        path = root / info['path']
        require(path.is_file(), f"{info['path']}: raw input missing")
        actual = file_sha256(path)
        require(actual == info['expected_sha256'],
                f"{info['path']}: SHA mismatch ({actual[:12]} != {info['expected_sha256'][:12]})")
        verified_raw[key] = {'path': info['path'], 'sha256': actual}

    samples_data = json.loads((root / raw['samples']['path']).read_text(encoding='utf-8'))['bundles']
    items_by_key = {it['game_key']: it for b in ALL_BUNDLES for it in samples_data[b]}

    obs_by_key: dict[str, dict] = {}
    for key in ('observe_S400', 'observe_S50'):
        for line in (root / raw[key]['path']).read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                obs_by_key[row['game_key']] = row

    replay_by_key: dict[str, dict] = {}
    for line in (root / raw['replay']['path']).read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            replay_by_key[row['game_key']] = row

    m_tasks: list[dict] = []
    n_checked_tasks: list[dict] = []
    n_passthrough: list[dict] = []  # matched plies on non-checked routes (dt = 0 for G-C)
    n_route_counts: dict[str, dict[str, int]] = {}

    for gk in sorted(items_by_key):
        item = items_by_key[gk]
        bundle = item['bundle']
        moves = item['moves']
        rep = replay_by_key[gk]
        obs = obs_by_key[gk]
        m_ply = None
        if obs.get('first_loss') and obs['first_loss'].get('ply') is not None:
            m_ply = int(obs['first_loss']['ply'])

        # M: S400-A & S50-A CRITICAL_MISTAKE on stage4 / stage5 / tree
        if (bundle in M_BUNDLES and obs.get('classification') == 'CRITICAL_MISTAKE'
                and obs.get('route') in CHECKED_ROUTES):
            require(m_ply is not None, f'{gk}: CRITICAL_MISTAKE without first_loss.ply')
            entry = rep['plies'].get(str(m_ply))
            require(entry is not None and entry.get('matched') is True, f'{gk}: ply {m_ply} not reproduced')
            diag = entry['diagnostics']
            cats = obs.get('categories', [])
            cause = ('C6' if 'C6' in cats else
                     ('C4-vct2' if 'C4-vct2' in cats else
                      ('C4-stage' if 'C4-stage' in cats else 'other')))
            m_tasks.append({
                'game_key': gk, 'bundle': bundle, 'route': obs['route'], 'ply': m_ply, 'cause': cause,
                'prefix_moves': moves[:m_ply - 1], 'm_move': moves[m_ply - 1],
                'safe_alternatives': obs['first_loss']['safe_alternatives'],
                'unknown_alternatives': obs['first_loss']['unknown_alternatives'],
                'v8_vct_checked': diag.get('v8_vct_checked', []),
                'v8_root_visits': diag.get('v8_root_visits', []),
                'v8_root_checked': diag.get('v8_root_checked', []),
                'v8_vct2_checked': diag.get('v8_vct2_checked', []),
            })

        # N: every matched loser ply across all 1,085 games
        b_counts = n_route_counts.setdefault(bundle, {})
        for ply_s in sorted(rep['plies'], key=int):
            entry = rep['plies'][ply_s]
            if not entry.get('matched'):
                continue
            ply = int(ply_s)
            diag = entry['diagnostics']
            rt = diag['v8_route']
            b_counts[rt] = b_counts.get(rt, 0) + 1
            t_base = float(entry['seconds'])
            # Pre-m: strictly before the loss tail's first loss ply m (if any; Q games have m_ply=None -> all pre-m)
            is_pre_m = (m_ply is None) or (ply < m_ply)
            if rt in CHECKED_ROUTES:
                n_checked_tasks.append({
                    'row_id': f'{gk}@{ply}', 'game_key': gk, 'bundle': bundle, 'ply': ply,
                    'route': rt, 'is_pre_m': is_pre_m, 't_base': t_base,
                    'prefix_moves': moves[:ply - 1], 'move': moves[ply - 1],
                    'v8_vct_checked': diag.get('v8_vct_checked', []),
                    'v8_root_visits': diag.get('v8_root_visits', []),
                    'v8_root_checked': diag.get('v8_root_checked', []),
                    'v8_vct2_checked': diag.get('v8_vct2_checked', []),
                })
            else:
                n_passthrough.append({
                    'row_id': f'{gk}@{ply}', 'game_key': gk, 'bundle': bundle, 'ply': ply,
                    'route': rt, 'is_pre_m': is_pre_m, 't_base': t_base,
                })

    summary = {
        'verified_raw': verified_raw,
        'm_total': len(m_tasks),
        'm_by_bundle_route': dict(Counter(f"{t['bundle']}:{t['route']}" for t in m_tasks)),
        'n_total_matched': len(n_checked_tasks) + len(n_passthrough),
        'n_checked': len(n_checked_tasks),
        'n_passthrough': len(n_passthrough),
        'n_by_bundle_route': n_route_counts,
        's400_total_matched': sum(sum(v.values()) for b, v in n_route_counts.items() if b in S400_BUNDLES),
        's400_checked': sum(1 for t in n_checked_tasks if t['bundle'] in S400_BUNDLES),
    }
    return summary, m_tasks, n_checked_tasks, n_passthrough


def _time_ratio_block(normal_rows: list[dict], passthrough_rows: list[dict], bundles: tuple[str, ...]) -> dict:
    """Compute exact arena-style mean/p95 time ratios for D and B0 over all matched moves in ``bundles``."""
    t_base: list[float] = []
    t_d: list[float] = []
    t_b0: list[float] = []

    for r in passthrough_rows:
        if r['bundle'] not in bundles:
            continue
        tb = float(r['t_base'])
        t_base.append(tb)
        t_d.append(tb)
        t_b0.append(tb)

    for r in normal_rows:
        if r['bundle'] not in bundles:
            continue
        tb = float(r['t_base'])
        if r['route'] in STAGE_ROUTES:
            dt_d = float(r['d']['seconds'])
            dt_b0 = float(r['b0']['seconds'])
        else:
            dt_d = float(r['d']['seconds']) - float(r['b0']['seconds'])
            dt_b0 = 0.0
        t_base.append(tb)
        t_d.append(max(0.0, tb + dt_d))
        t_b0.append(max(0.0, tb + dt_b0))

    require(bool(t_base), f'no moves for bundles {bundles}')
    mean_base = sum(t_base) / len(t_base)
    p95_base = hb_time.percentile(t_base, 0.95)
    mean_d = sum(t_d) / len(t_d)
    p95_d = hb_time.percentile(t_d, 0.95)
    mean_b0 = sum(t_b0) / len(t_b0)
    p95_b0 = hb_time.percentile(t_b0, 0.95)
    require(mean_base > 0 and p95_base > 0, 'non-positive baseline times')

    d_exact = {'mean': mean_d / mean_base, 'p95': p95_d / p95_base}
    b0_exact = {'mean': mean_b0 / mean_base, 'p95': p95_b0 / p95_base}
    return {
        'moves': len(t_base),
        'base': {'mean_seconds': round(mean_base, 4), 'p95_seconds': round(p95_base, 4)},
        'd': {
            'mean_seconds': round(mean_d, 4), 'p95_seconds': round(p95_d, 4),
            'ratio': {k: round(v, 4) for k, v in d_exact.items()},
            'ratio_exact': d_exact,
        },
        'b0': {
            'mean_seconds': round(mean_b0, 4), 'p95_seconds': round(p95_b0, 4),
            'ratio': {k: round(v, 4) for k, v in b0_exact.items()},
            'ratio_exact': b0_exact,
        },
    }


def judge_d0(mistake_rows: list[dict], normal_rows: list[dict], passthrough_rows: list[dict],
             gates_cfg: dict) -> dict:
    """Mechanical V9-D0-1 §5 judgment (top-down: G-V -> G-S -> G-R -> G-E -> G-C) + all descriptive metrics."""
    from analysis.threats import SAFE, UNKNOWN, UNSAFE

    # G-V: harness validity. Every tree row must carry a B0 reproduction record, and all must reproduce.
    gv_rows = []
    for r in (*mistake_rows, *normal_rows):
        if r['route'] in STAGE_ROUTES:
            continue
        rec = r.get('b0_tree_reproduction')
        require(rec is not None, f"{r.get('row_id') or r['game_key']}: tree row without b0_tree_reproduction")
        gv_rows.append((r, rec))
    gv_mismatch = [
        {'id': r.get('row_id') or f"{r['game_key']}@{r['ply']}", 'final_ok': rec['final_ok'],
         'checks_ok': rec['checks_ok'], 'recorded': rec['recorded'], 'measured': rec['measured']}
        for r, rec in gv_rows if not rec['reproduced']
    ]
    gv_pass = (len(gv_mismatch) <= gates_cfg['G_V']['max_b0_tree_mismatch'])

    # G-S: soundness across M and N
    gs_unsound_m = [
        {'game_key': r['game_key'], 'ply': r['ply'], **c}
        for r in mistake_rows for c in r.get('gs_checks', [])
        if c.get('unsound_truth') or c.get('unsound_ref_2m')
    ]
    gs_unsound_n = [
        {'row_id': r['row_id'], **c}
        for r in normal_rows for c in r.get('gs_checks', [])
        if c.get('unsound_truth') or c.get('unsound_ref_2m')
    ]
    gs_total = len(gs_unsound_m) + len(gs_unsound_n)
    gs_pass = (gs_total <= gates_cfg['G_S']['max_unsound'])

    # G-R: detection kept across M and N
    gr_misses_m = [{'game_key': r['game_key'], 'ply': r['ply'], **m}
                   for r in mistake_rows for m in r.get('gr_misses', [])]
    gr_misses_n = [{'row_id': r['row_id'], **m}
                   for r in normal_rows for m in r.get('gr_misses', [])]
    gr_total = len(gr_misses_m) + len(gr_misses_n)
    gr_pass = (gr_total <= gates_cfg['G_R']['max_missed_vs_b0'])

    # G-E: effect on M
    b0_rescued_total = sum(1 for r in mistake_rows if r['b0_outcome'] == 'rescued')
    d_rescued_total = sum(1 for r in mistake_rows if r['d_outcome'] == 'rescued')
    delta_total = d_rescued_total - b0_rescued_total

    s400_m = [r for r in mistake_rows if r['bundle'] == 'S400-A']
    b0_rescued_s400 = sum(1 for r in s400_m if r['b0_outcome'] == 'rescued')
    d_rescued_s400 = sum(1 for r in s400_m if r['d_outcome'] == 'rescued')
    delta_s400 = d_rescued_s400 - b0_rescued_s400

    b0_rescued_regressions = [
        {'game_key': r['game_key'], 'bundle': r['bundle'], 'route': r['route'], 'd_outcome': r['d_outcome']}
        for r in mistake_rows if r['b0_outcome'] == 'rescued' and r['d_outcome'] != 'rescued'
    ]
    ge_pass = (
        delta_total >= gates_cfg['G_E']['min_rescued_delta_total']
        and delta_s400 >= gates_cfg['G_E']['min_rescued_delta_s400_a']
        and len(b0_rescued_regressions) <= gates_cfg['G_E']['max_b0_rescued_regression']
    )

    # G-C: S400 cost ratio (mean & p95)
    s400_time = _time_ratio_block(normal_rows, passthrough_rows, tuple(gates_cfg['G_C']['bundles']))
    s50_time = _time_ratio_block(normal_rows, passthrough_rows, S50_BUNDLES) if any(
        r['bundle'] in S50_BUNDLES for r in (*normal_rows, *passthrough_rows)
    ) else None
    gc_pass = (
        s400_time['d']['ratio_exact']['mean'] <= gates_cfg['G_C']['max_mean_ratio']
        and s400_time['d']['ratio_exact']['p95'] <= gates_cfg['G_C']['max_p95_ratio']
    )

    # Top-down verdict (V9-D0-1 §5)
    if not gv_pass:
        verdict = 'D0_INVALID'
        next_step = 'STOP: B0 does not reproduce the recorded tree veto (harness defect); fix and re-approve'
    elif not gs_pass:
        verdict = 'D0_UNSOUND'
        next_step = 'STOP: implementation soundness failure; fix and re-approve with new experiment SHA'
    elif not gr_pass or not ge_pass:
        verdict = 'D0_REJECT'
        next_step = 'Close Candidate D with no arena; proceed to T-route:stage4 contract (V9-ENTRY-2 §2.2 #2)'
    elif not gc_pass:
        verdict = 'D0_COST'
        next_step = 'User decision: move replay to C, reduce budget and re-screen, proceed to arena, or close D'
    else:
        verdict = 'D0_PASS'
        next_step = 'Open Stage-2 S400 arena contract draft for Candidate D package (V9-ENTRY-2 §2.3)'

    # --- Descriptive breakdowns (§5) ---
    by_group: dict[str, dict] = {}
    for r in mistake_rows:
        for gkey in (f"{r['bundle']}:{r['route']}", f"{r['bundle']}:all", 'ALL'):
            g = by_group.setdefault(gkey, {
                'n': 0, 'b0': Counter(), 'd': Counter(), 'ref_2m': Counter(),
                'transitions': Counter(), 'quiet_ref_safe': 0,
                'b0_unknown_lost': 0, 'd_unknown_lost': 0,
            })
            g['n'] += 1
            g['b0'][r['b0_outcome']] += 1
            g['d'][r['d_outcome']] += 1
            g['ref_2m'][r['ref_2m_outcome']] += 1
            g['transitions'][f"{r['b0_outcome']}->{r['d_outcome']}"] += 1
            if r.get('ref_m_status') == SAFE:
                g['quiet_ref_safe'] += 1
            if r['b0_outcome'] == 'lost' and r['b0']['final_status'] == UNKNOWN:
                g['b0_unknown_lost'] += 1
            if r['d_outcome'] == 'lost' and r['d']['final_status'] == UNKNOWN:
                g['d_unknown_lost'] += 1
    by_group_out = {
        k: {
            'n': v['n'], 'b0': dict(v['b0']), 'd': dict(v['d']), 'ref_2m': dict(v['ref_2m']),
            'transitions': dict(v['transitions']), 'quiet_ref_safe': v['quiet_ref_safe'],
            'b0_unknown_lost': v['b0_unknown_lost'], 'd_unknown_lost': v['d_unknown_lost'],
        }
        for k, v in sorted(by_group.items())
    }

    def _eff(rows: list[dict]) -> dict:
        b0_nodes = sum(r['b0']['nodes'] for r in rows)
        d_nodes = sum(r['d']['nodes'] for r in rows)
        b0_calls = sum(r['b0']['calls'] for r in rows)
        d_calls = sum(r['d']['calls'] for r in rows)
        att = sum(r['d']['replay_attempts'] for r in rows)
        hits = sum(r['d']['replay_hits'] for r in rows)
        rsec = sum(r['d']['replay_seconds'] for r in rows)
        dsec = sum(r['d']['seconds'] for r in rows)
        b0sec = sum(r['b0']['seconds'] for r in rows)
        return {
            'positions': len(rows),
            'b0_nodes': b0_nodes, 'd_nodes': d_nodes,
            'node_ratio_d_over_b0': round(d_nodes / b0_nodes, 4) if b0_nodes else None,
            'b0_calls': b0_calls, 'd_calls': d_calls,
            'call_ratio_d_over_b0': round(d_calls / b0_calls, 4) if b0_calls else None,
            'replay_attempts': att, 'replay_hits': hits,
            'replay_hit_rate': round(hits / att, 4) if att else None,
            'b0_seconds': round(b0sec, 3), 'd_seconds': round(dsec, 3),
            'replay_seconds': round(rsec, 3),
        }

    # N veto rate & pre-m veto truth summary
    n_veto_by_route: dict[str, dict] = {}
    pre_m_veto_truths: list[dict] = []
    for r in normal_rows:
        g = n_veto_by_route.setdefault(r['route'], {
            'n': 0, 'b0_veto': 0, 'd_veto': 0, 'pre_m_n': 0, 'pre_m_d_veto': 0,
        })
        g['n'] += 1
        if r['b0']['checked'] and r['b0']['checked'][0]['status'] == UNSAFE:
            g['b0_veto'] += 1
        if r['d']['checked'] and r['d']['checked'][0]['status'] == UNSAFE:
            g['d_veto'] += 1
        if r['is_pre_m']:
            g['pre_m_n'] += 1
            if r['d']['checked'] and r['d']['checked'][0]['status'] == UNSAFE:
                g['pre_m_d_veto'] += 1
        if r.get('pre_m_veto_truth') is not None:
            pre_m_veto_truths.append({'row_id': r['row_id'], 'route': r['route'], **r['pre_m_veto_truth']})

    return {
        'verdict': verdict,
        'next_step': next_step,
        'gates': {
            'G_V': {
                'passed': gv_pass, 'tree_rows': len(gv_rows), 'mismatch_total': len(gv_mismatch),
                'examples': gv_mismatch[:10],
            },
            'G_S': {
                'passed': gs_pass, 'unsound_total': gs_total,
                'unsound_m': len(gs_unsound_m), 'unsound_n': len(gs_unsound_n),
                'examples': (gs_unsound_m + gs_unsound_n)[:10],
            },
            'G_R': {
                'passed': gr_pass, 'missed_total': gr_total,
                'missed_m': len(gr_misses_m), 'missed_n': len(gr_misses_n),
                'examples': (gr_misses_m + gr_misses_n)[:10],
            },
            'G_E': {
                'passed': ge_pass,
                'b0_rescued_total': b0_rescued_total, 'd_rescued_total': d_rescued_total,
                'delta_total': delta_total,
                'b0_rescued_s400_a': b0_rescued_s400, 'd_rescued_s400_a': d_rescued_s400,
                'delta_s400_a': delta_s400,
                'b0_rescued_regressions': len(b0_rescued_regressions),
                'regression_examples': b0_rescued_regressions[:10],
            },
            'G_C': {
                'passed': gc_pass,
                's400': s400_time,
                'max_mean_ratio': gates_cfg['G_C']['max_mean_ratio'],
                'max_p95_ratio': gates_cfg['G_C']['max_p95_ratio'],
            },
        },
        'descriptive': {
            'mistakes_by_group': by_group_out,
            'efficiency_m': _eff(mistake_rows),
            'efficiency_n': _eff(normal_rows),
            'n_veto_by_route': n_veto_by_route,
            'pre_m_veto_truth_counts': dict(Counter(t['truth_class'] for t in pre_m_veto_truths)),
            'n_gs_truth_runs': sum(len(r['gs_checks']) for r in normal_rows),
            'order_errors': {
                'm_b0': sum(1 for r in mistake_rows if r['b0'].get('order_error')),
                'm_d': sum(1 for r in mistake_rows if r['d'].get('order_error')),
                'n_b0': sum(1 for r in normal_rows if r['b0'].get('order_error')),
                'n_d': sum(1 for r in normal_rows if r['d'].get('order_error')),
                'examples': [
                    {'id': r.get('row_id') or r['game_key'], 'error': (r['d'].get('order_error')
                                                                       or r['b0'].get('order_error'))}
                    for r in (*mistake_rows, *normal_rows)
                    if r['b0'].get('order_error') or r['d'].get('order_error')
                ][:10],
            },
            's50_time': s50_time,
        },
    }


# --- CLI stages (prepare, unit, mistakes, normal, report, verify) -------------------------------------------------

def prepare(args, root=ROOT) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'prepare')
    out = root / c['output']['prepare']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, [])

    frozen = {'passed': True, 'skipped_for_tests': True}
    fast5_info = {'bound': True, 'skipped_for_tests': True}
    if not getattr(args, 'skip_runtime_for_tests', False):
        import h7r_budget2 as b2
        frozen = _run_frozen_check(root)
        fast5_info = b2.install_and_verify_fast5()

    # Verify committed V9-OBSERVE-1 records match contract SHAs.
    for stage_name, info in c['inputs']['records'].items():
        actual = file_sha256(root / info['path'])
        require(actual == info['sha256'], f"{info['path']}: committed record SHA mismatch")

    summary, m_tasks, n_checked_tasks, n_passthrough = build_manifest(c, root)
    runs_dir = root / c['output']['runs_dir']
    runs_dir.mkdir(parents=True, exist_ok=True)
    m_path = runs_dir / 'manifest.json'
    m_body = {
        'experiment_sha256': eid,
        'summary': summary,
        'm_tasks': m_tasks,
        'n_checked_tasks': n_checked_tasks,
        'n_passthrough': n_passthrough,
    }
    m_path.write_text(json.dumps(m_body, separators=(',', ':')) + '\n', encoding='utf-8')

    rec = {
        'format': 'v9-d0-prepare-v1',
        **log_field(args, 'prepare'),
        **stamp(sha, eid, guard.check()),
        'frozen': frozen,
        'fast5': fast5_info,
        'manifest_path': m_path.relative_to(root).as_posix(),
        'manifest_sha256': file_sha256(m_path),
        'summary': summary,
    }
    p1.publish(out, rec)
    return rec


def unit_stage(args, root=ROOT) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'unit')
    prep = committed_record(root, c['output']['prepare'], 'prepare record', eid)
    out = root / c['output']['unit']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['prepare']])

    if not getattr(args, 'skip_runtime_for_tests', False):
        import h7r_budget2 as b2
        b2.install_and_verify_fast5()

    started = perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_v9_relevance')
    result = unittest.TestResult()
    suite.run(result)
    elapsed = round(perf_counter() - started, 3)
    passed = result.wasSuccessful() and result.testsRun > 0
    rec = {
        'format': 'v9-d0-unit-v1',
        **log_field(args, 'unit'),
        **stamp(sha, eid, guard.check()),
        'prepare_manifest_sha256': prep['manifest_sha256'],
        'tests_run': result.testsRun,
        'failures': len(result.failures),
        'errors': len(result.errors),
        'passed': passed,
        'seconds': elapsed,
    }
    require(passed, f'unit tests failed: failures={result.failures} errors={result.errors}')
    p1.publish(out, rec)
    return rec


def _load_manifest(root: Path, prep: dict) -> dict:
    mpath = root / prep['manifest_path']
    require(mpath.is_file() and file_sha256(mpath) == prep['manifest_sha256'], 'manifest.json SHA mismatch')
    return json.loads(mpath.read_text(encoding='utf-8'))


def load_partial_rows(path: Path, key: str, valid_keys: set, eid: str, manifest_sha: str) -> dict[str, dict]:
    """Rows already computed by an interrupted run of this experiment (resume).

    A torn last line (the process died mid-write) is cut off the file; any other unreadable line, a row of
    another experiment or manifest, or a row for a task outside the manifest stops the stage (fail closed).
    """
    done: dict[str, dict] = {}
    if not path.is_file():
        return done
    raw = path.read_bytes()
    lines = raw.split(b'\n')
    good_end = 0
    offset = 0
    for i, line in enumerate(lines):
        end = offset + len(line) + (1 if i < len(lines) - 1 else 0)
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                require(i == len(lines) - 1, f'{path}: unreadable line {i + 1} (not the last): refused')
                print(f'[v9-d0] {path.name}: torn last line dropped ({len(line)} bytes)', flush=True)
                break
            require(row.get('experiment_sha256') == eid and row.get('manifest_sha256') == manifest_sha,
                    f'{path}: line {i + 1} belongs to another experiment or manifest: move the file away')
            require(row[key] in valid_keys, f'{path}: line {i + 1} has {key}={row[key]!r} outside the manifest')
            require(row[key] not in done, f'{path}: duplicate {key}={row[key]!r}')
            done[row[key]] = row
        good_end = end
        offset = end
    if good_end < len(raw):
        with path.open('r+b') as handle:
            handle.truncate(good_end)
    return done


def write_final_rows(path: Path, rows: list[dict]) -> None:
    """Write the ordered rows of a finished stage in one piece (the record pins this file's SHA)."""
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(',', ':')) + '\n')
    os.replace(tmp, path)


def _run_rows(args, root: Path, c: dict, eid: str, prep: dict, name: str, key: str, tasks: list[dict],
              worker, unit: str) -> tuple[list[dict], Path, int]:
    """Compute one row per task (resumable, progress via ``run_chunks``) and write ``<name>.jsonl`` in task order."""
    from hybrid.progress import Progress, run_chunks

    runs_dir = root / c['output']['runs_dir']
    partial = runs_dir / f'{name}.partial.jsonl'
    final = runs_dir / f'{name}.jsonl'
    msha = prep['manifest_sha256']
    done = load_partial_rows(partial, key, {t[key] for t in tasks}, eid, msha)
    fast5 = not getattr(args, 'skip_runtime_for_tests', False)
    replay_k = int(c['candidate']['replay_k'])
    b50, b2m, btruth = c['budgets']['vct2_50k'], c['budgets']['ref_2m'], c['budgets']['truth']
    todo = [(t, fast5, replay_k, b50, b2m, btruth) for t in tasks if t[key] not in done]
    workers = int(getattr(args, 'workers', 8))
    print(f'[v9-d0] {name}: {len(tasks)} tasks, {len(done)} resumed, {len(todo)} to run, {workers} workers',
          flush=True)
    if todo:
        pool_of = (lambda: ThreadPoolExecutor(max_workers=1)) if getattr(args, 'threads_for_tests', False) else (
            lambda: ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')))
        with partial.open('a', encoding='utf-8') as handle, pool_of() as pool:
            def keep(_, row):
                row = {**row, 'experiment_sha256': eid, 'manifest_sha256': msha}
                handle.write(json.dumps(row, separators=(',', ':')) + '\n')
                handle.flush()
                done[row[key]] = row
            run_chunks(pool, worker, todo, Progress(f'v9-d0-{name}', len(todo), unit),
                       lambda _: 1, unit_name=unit, on_result=keep)
    ordered = [done[t[key]] for t in tasks]
    write_final_rows(final, ordered)
    return ordered, final, workers


def read_final_rows(path: Path, key: str, tasks: list[dict], eid: str, manifest_sha: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    require([r[key] for r in rows] == [t[key] for t in tasks], f'{path}: rows do not match the manifest tasks')
    require(all(r.get('experiment_sha256') == eid and r.get('manifest_sha256') == manifest_sha for r in rows),
            f'{path}: rows of another experiment or manifest')
    return rows


def mistakes_stage(args, root=ROOT) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'mistakes')
    prep = committed_record(root, c['output']['prepare'], 'prepare record', eid)
    unit_rec = committed_record(root, c['output']['unit'], 'unit record', eid)
    require(unit_rec.get('passed') is True, 'unit stage did not pass: mistakes refused')
    out = root / c['output']['mistakes']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['prepare'], c['output']['unit']])

    manifest = _load_manifest(root, prep)
    tasks = manifest['m_tasks']
    started = perf_counter()
    ordered, jsonl, workers = _run_rows(args, root, c, eid, prep, 'mistakes', 'game_key', tasks,
                                        _mistake_worker, 'positions')
    rec = {
        'format': 'v9-d0-mistakes-v1',
        **log_field(args, 'mistakes'),
        **stamp(sha, eid, guard.check()),
        'workers': workers,
        'positions': len(ordered),
        'jsonl': jsonl.relative_to(root).as_posix(),
        'jsonl_sha256': file_sha256(jsonl),
        'b0_outcomes': dict(Counter(r['b0_outcome'] for r in ordered)),
        'd_outcomes': dict(Counter(r['d_outcome'] for r in ordered)),
        'ref_2m_outcomes': dict(Counter(r['ref_2m_outcome'] for r in ordered)),
        'gr_misses': sum(len(r['gr_misses']) for r in ordered),
        'gs_unsound': sum(
            1 for r in ordered for g in r['gs_checks'] if g['unsound_truth'] or g['unsound_ref_2m']
        ),
        'b0_tree_mismatch': sum(
            1 for r in ordered if r['b0_tree_reproduction'] is not None and not r['b0_tree_reproduction']['reproduced']
        ),
        'order_errors': sum(1 for r in ordered if r['b0'].get('order_error') or r['d'].get('order_error')),
        'seconds': round(perf_counter() - started, 3),
    }
    p1.publish(out, rec)
    return rec


def normal_stage(args, root=ROOT) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'normal')
    prep = committed_record(root, c['output']['prepare'], 'prepare record', eid)
    unit_rec = committed_record(root, c['output']['unit'], 'unit record', eid)
    require(unit_rec.get('passed') is True, 'unit stage did not pass: normal refused')
    out = root / c['output']['normal']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['prepare'], c['output']['unit']])

    manifest = _load_manifest(root, prep)
    tasks = manifest['n_checked_tasks']
    started = perf_counter()
    ordered, jsonl, workers = _run_rows(args, root, c, eid, prep, 'normal', 'row_id', tasks,
                                        _normal_worker, 'moves')
    rec = {
        'format': 'v9-d0-normal-v1',
        **log_field(args, 'normal'),
        **stamp(sha, eid, guard.check()),
        'workers': workers,
        'checked_moves': len(ordered),
        'passthrough_moves': len(manifest['n_passthrough']),
        'jsonl': jsonl.relative_to(root).as_posix(),
        'jsonl_sha256': file_sha256(jsonl),
        'gr_misses': sum(len(r['gr_misses']) for r in ordered),
        'gs_unsound': sum(
            1 for r in ordered for g in r['gs_checks'] if g['unsound_truth'] or g['unsound_ref_2m']
        ),
        'gs_truth_runs': sum(len(r['gs_checks']) for r in ordered),
        'b0_tree_mismatch': sum(
            1 for r in ordered if r['b0_tree_reproduction'] is not None and not r['b0_tree_reproduction']['reproduced']
        ),
        'order_errors': sum(1 for r in ordered if r['b0'].get('order_error') or r['d'].get('order_error')),
        'seconds': round(perf_counter() - started, 3),
    }
    p1.publish(out, rec)
    return rec


def report_stage(args, root=ROOT) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'report')
    prep = committed_record(root, c['output']['prepare'], 'prepare record', eid)
    unit_rec = committed_record(root, c['output']['unit'], 'unit record', eid)
    m_rec = committed_record(root, c['output']['mistakes'], 'mistakes record', eid)
    n_rec = committed_record(root, c['output']['normal'], 'normal record', eid)
    require(unit_rec.get('passed') is True, 'unit stage did not pass')
    out = root / c['output']['report']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['prepare'], c['output']['unit'], c['output']['mistakes'], c['output']['normal']])

    manifest = _load_manifest(root, prep)
    m_path = root / m_rec['jsonl']
    n_path = root / n_rec['jsonl']
    require(file_sha256(m_path) == m_rec['jsonl_sha256'], 'mistakes.jsonl SHA mismatch')
    require(file_sha256(n_path) == n_rec['jsonl_sha256'], 'normal.jsonl SHA mismatch')

    m_rows = read_final_rows(m_path, 'game_key', manifest['m_tasks'], eid, prep['manifest_sha256'])
    n_rows = read_final_rows(n_path, 'row_id', manifest['n_checked_tasks'], eid, prep['manifest_sha256'])
    judged = judge_d0(m_rows, n_rows, manifest['n_passthrough'], c['gates'])

    rec = {
        'format': 'v9-d0-report-v1',
        **log_field(args, 'report'),
        **stamp(sha, eid, guard.check()),
        'normal_workers': n_rec['workers'],
        **judged,
    }
    p1.publish(out, rec)
    return rec


def check_stamp(c: dict, eid: str, rec: dict, stage: str, root, contract_rel: str = CONTRACT) -> None:
    rel = c['output'][stage]
    git = rec.get('git') or {}
    expected_fmt = f'v9-d0-{stage}-v1'
    require(rec.get('format') == expected_fmt and rec.get('contract_id') == CONTRACT_ID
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
        p.add_argument('--workers', type=int, default=8)
        p.add_argument('--log-name', default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    pw.add_argument('--unapproved', action='store_true')
    args = parser.parse_args()
    if not args.cmd:
        parser.error('command required')
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT, approved_all=not args.unapproved)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(body)}), flush=True)
        return
    fn = {
        'prepare': prepare,
        'unit': unit_stage,
        'mistakes': mistakes_stage,
        'normal': normal_stage,
        'report': report_stage,
        'verify': verify,
    }[args.cmd]
    print(json.dumps(fn(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
