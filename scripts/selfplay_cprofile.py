"""Profile S400 select_move calls and report their cumulative costs by route."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import cProfile
from multiprocessing import get_context
from pathlib import Path
from pstats import Stats
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import selfplay_throughput_s400 as s400  # noqa: E402

from hybrid.progress import Progress, run_chunks  # noqa: E402

FORMAT = 'selfplay-cprofile-s400-v1'
REQUIRED_TREE_GROUPS = ('h6_value_leaf', 'h4_policy')
GROUPS = (*REQUIRED_TREE_GROUPS, 'solver_safety', 'rest')

# These boundaries on the TB-V3/fast5 path are disjoint. A caller restriction
# counts shared helpers only where they run outside another selected boundary.
BOUNDARIES = {
    ('hybrid/h6_value_leaf.py', '__call__'): ('h6_value_leaf', None),
    ('hybrid/h4_policy.py', '__call__'): ('h4_policy', None),
    ('analysis/e4v2_attack.py', 'decide'): ('solver_safety', None),
    ('analysis/mcts_v8.py', '_own_vct_attack'): ('solver_safety', None),
    ('analysis/mcts_v8.py', '_stage_vct_move'): ('solver_safety', None),
    ('analysis/mcts_v8.py', '_verify_root_choice'): ('solver_safety', None),
    ('analysis/mcts_v8.py', '_vct2_veto'): ('solver_safety', None),
    ('analysis/puct_value_v1.py', 'exact_leaf'): ('solver_safety', None),
    ('renju/game.py', 'legal_moves'): ('solver_safety', 'mcts_search_v8'),
    ('rt30/fast5.py', 'find_vcf_with_stats'): ('solver_safety', 'mcts_search_v8'),
    ('search/mcts_v5.py', '_forced_v5_move'): ('solver_safety', 'mcts_search_v8'),
    ('search/mcts_v7.py', '_stage4_v7_move'): ('solver_safety', 'mcts_search_v8'),
    ('search/mcts_v7.py', '_vcf_safety_tiers'): ('solver_safety', 'prepare_root_moves'),
    ('search/mcts_v7.py', '_penalize_within_tiers'): ('solver_safety', 'prepare_root_moves'),
}
_worker_factory = None


def profile_cost(stats, root):
    """Partition elapsed time using inclusive call costs and count the selected calls."""
    root_stats = stats.stats.get(root)
    if root_stats is None:
        raise RuntimeError(f'cProfile did not record the root select_move call: {root}')
    move_seconds = root_stats[3]
    src_prefix = str(ROOT / 'src') + '/'
    seconds = dict.fromkeys(GROUPS, 0.0)
    boundary_calls, selected = {}, {}
    for function, (_, calls, _, cumulative, callers) in stats.stats.items():
        filename, _, name = function
        if not filename.startswith(src_prefix):
            continue
        key = (filename.removeprefix(src_prefix), name)
        boundary = BOUNDARIES.get(key)
        if boundary is None:
            continue
        group, caller = boundary
        if caller is not None:
            callers = {source: times for source, times in callers.items()
                       if source[0] == f'{src_prefix}analysis/mcts_v8.py' and source[2] == caller}
            # Caller edges store total calls first, unlike the function records above.
            calls = sum(times[0] for times in callers.values())
            cumulative = sum(times[3] for times in callers.values())
        if not calls:
            continue
        label = ':'.join(key)
        selected[function] = (label, callers)
        boundary_calls[label] = boundary_calls.get(label, 0) + calls
        seconds[group] += cumulative
    for label, callers in selected.values():
        for source in callers.keys() & selected.keys():
            parent_label, _ = selected[source]
            if parent_label != label:
                raise RuntimeError(f'overlapping cProfile boundaries: {parent_label} called {label}')
    residual = move_seconds - sum(seconds.values())
    if residual < -max(1e-6, 1e-3 * move_seconds):
        raise RuntimeError('overlapping cProfile boundaries exceeded move time')
    seconds['rest'] = max(0.0, residual)
    return {'seconds': seconds, 'boundary_calls': boundary_calls,
            'move_seconds': move_seconds, 'total_tt': stats.total_tt}


def _add_route(routes, route, moves, cost):
    if route not in routes:
        routes[route] = {
            'moves': 0,
            'move_seconds': 0.0,
            'total_tt': 0.0,
            'seconds': dict.fromkeys(GROUPS, 0.0),
            'boundary_calls': dict.fromkeys((':'.join(key) for key in BOUNDARIES), 0),
        }
    row = routes[route]
    row['moves'] += moves
    row['move_seconds'] += cost['move_seconds']
    row['total_tt'] += cost['total_tt']
    for group, duration in cost['seconds'].items():
        row['seconds'][group] += duration
    for label, calls in cost['boundary_calls'].items():
        row['boundary_calls'][label] += calls


class _ProfiledAgent:
    def __init__(self, agent, routes):
        self.agent = agent
        self.routes = routes

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def select_move(self, game):
        select_move = self.agent.select_move
        code = getattr(select_move, '__code__', None)
        if code is None:
            raise RuntimeError('cProfile requires a Python root select_move call')
        root = (code.co_filename, code.co_firstlineno, code.co_name)
        # Native call events can leave Python entries missing on the desktop runtime.
        # Their elapsed time is still included in the enclosing Python calls.
        profiler = cProfile.Profile(builtins=False)
        move = profiler.runcall(select_move, game)
        route = self.agent.diagnostics.v8_route
        if not route:
            raise RuntimeError('the engine did not report a route for the profiled move')
        _add_route(self.routes, route, 1, profile_cost(Stats(profiler), root))
        return move


def profile_game(task, make_agent, *, max_plies=None):
    routes = {}
    game = s400.selfplay.play_game(task, make_agent=lambda seed: _ProfiledAgent(make_agent(seed), routes),
                                   max_plies=max_plies)
    if sum(row['moves'] for row in routes.values()) != len(game['plies']):
        raise RuntimeError('the profiled move count differs from the game record')
    return routes


def _init_worker(model_args):
    global _worker_factory
    _worker_factory = s400.load_s400(*model_args)


def _profile_task(task):
    return profile_game(task, _worker_factory)


def summarize(game_profiles):
    routes = {}
    for game in game_profiles:
        for route, row in game.items():
            _add_route(routes, route, row['moves'], row)
    if 'tree' in routes:
        boundary_calls = routes['tree']['boundary_calls']
        for required in REQUIRED_TREE_GROUPS:
            if not any(boundary_calls[':'.join(key)] for key, (group, _) in BOUNDARIES.items() if group == required):
                raise RuntimeError(f'tree route had no calls to the {required} profile boundary')
    for row in routes.values():
        total = row['move_seconds']
        row['total_seconds'] = total
        row['shares'] = {group: duration / total if total else 0.0 for group, duration in row['seconds'].items()}
    return routes


def run(args, log=print):
    if args.games < 1:
        raise ValueError('--games must be positive')
    identity = s400.measurement_identity(args)
    tasks = s400.measurement_tasks(args.games, identity)
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'), initializer=_init_worker,
                             initargs=(s400.model_paths(args),)) as pool:
        profiles = run_chunks(pool, _profile_task, tasks, Progress('s400-profile', args.games, 'games', log=log),
                              lambda _: 1, unit_name='games')
    return {'format': FORMAT, 'identity': identity, 'games': args.games, 'by_route': summarize(profiles),
            'scope': 'select_move elapsed time under cProfile, grouped by the final route',
            'method': 'Shares use move_seconds, the sum of root select_move cumulative times. total_tt sums '
                      'cProfile self times, which can differ from root cumulative times. Native calls retain '
                      'their elapsed time in their Python callers. Rest is the remaining '
                      'time outside the value, policy and solver/safety boundaries. Small negative residuals '
                      'are clamped to zero, so shares can sum slightly above one. '
                      'cProfile overhead inflates Python-heavy work more than native or GPU work, biasing the shares.'}


def main(argv=None):
    parser = s400.measurement_parser(__doc__)
    parser.add_argument('--games', type=int, default=10)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f'{args.output} exists')
    try:
        s400.write_report(args.output, run(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
