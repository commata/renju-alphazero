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
GROUPS = ('h6_value_leaf', 'h4_policy', 'solver_safety', 'rest')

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


def profile_cost(stats):
    """Partition the profile's elapsed time using inclusive call costs."""
    src_prefix = str(ROOT / 'src') + '/'
    seconds = dict.fromkeys(GROUPS, 0.0)
    for (filename, _, name), (_, _, _, cumulative, callers) in stats.stats.items():
        if not filename.startswith(src_prefix):
            continue
        boundary = BOUNDARIES.get((filename.removeprefix(src_prefix), name))
        if boundary is None:
            continue
        group, caller = boundary
        if caller is not None:
            cumulative = sum(times[3] for source, times in callers.items()
                             if source[0] == f'{src_prefix}analysis/mcts_v8.py' and source[2] == caller)
        seconds[group] += cumulative
    residual = stats.total_tt - sum(seconds.values())
    if residual < -1e-6:
        raise RuntimeError('overlapping cProfile boundaries exceeded move time')
    seconds['rest'] = max(0.0, residual)
    return seconds


def _add_route(routes, route, moves, seconds):
    row = routes.setdefault(route, {'moves': 0, 'seconds': dict.fromkeys(GROUPS, 0.0)})
    row['moves'] += moves
    for group, duration in seconds.items():
        row['seconds'][group] += duration


class _ProfiledAgent:
    def __init__(self, agent, routes):
        self.agent = agent
        self.routes = routes

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def select_move(self, game):
        profiler = cProfile.Profile()
        move = profiler.runcall(self.agent.select_move, game)
        route = self.agent.diagnostics.v8_route
        if not route:
            raise RuntimeError('the engine did not report a route for the profiled move')
        _add_route(self.routes, route, 1, profile_cost(Stats(profiler)))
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
            _add_route(routes, route, row['moves'], row['seconds'])
    for row in routes.values():
        total = sum(row['seconds'].values())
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
            'method': 'Cumulative, disjoint value, policy and solver/safety call boundaries. Rest includes all '
                      'other profiled work, including tree bookkeeping and calls outside those boundaries.'}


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
