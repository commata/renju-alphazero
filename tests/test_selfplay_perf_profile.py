import sys
from time import perf_counter_ns

import pytest

from analysis.mcts_v8 import SearchDiagnostics
from scripts import selfplay_perf_profile as perf

pytestmark = pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='needs Python 3.12+ sys.monitoring')

SRC = perf.ROOT / 'src'


def relocated(func, module, name=None):
    """`func` whose code claims to live in src/<module> (and be called `name`), as the engine's would."""
    code = func.__code__.replace(co_filename=str(SRC / module), co_name=name or func.__code__.co_name)
    func.__code__ = code
    return func


def busy(ns):
    end = perf_counter_ns() + ns
    while perf_counter_ns() < end:
        pass


def make_boundaries():
    """Fake value / policy adapters, a solver boundary that calls the value adapter (nested) and a caller-restricted
    legal_moves helper, with the caller function the cProfile tool selects it under."""
    def value_call():
        busy(2_000_000)

    def policy_call():
        busy(1_000_000)

    def decide():
        busy(500_000)
        fns['value']()

    def legal_moves():
        busy(300_000)

    def mcts_search_v8():
        fns['legal']()

    def other_caller():
        fns['legal']()

    def failing():
        raise ValueError('inside a boundary')

    fns = {
        'value': relocated(value_call, 'hybrid/h6_value_leaf.py', '__call__'),
        'policy': relocated(policy_call, 'hybrid/h4_policy.py', '__call__'),
        'decide': relocated(decide, 'analysis/e4v2_attack.py'),
        'legal': relocated(legal_moves, 'renju/game.py'),
        'search': relocated(mcts_search_v8, 'analysis/mcts_v8.py'),
        'other': relocated(other_caller, 'analysis/other.py'),
        'exact': relocated(failing, 'analysis/puct_value_v1.py', 'exact_leaf'),
    }
    return fns


@pytest.fixture
def fns():
    return make_boundaries()


def codes_for(fns):
    mine = {id(fn.__code__) for fn in fns.values()}
    return {key: info for key, info in perf.boundary_codes().items() if key in mine}


def test_boundary_codes_resolve_by_file_and_name(fns):
    codes = codes_for(fns)
    labels = {info[1] for info in codes.values()}
    assert labels == {'hybrid/h6_value_leaf.py:__call__', 'hybrid/h4_policy.py:__call__',
                      'analysis/e4v2_attack.py:decide', 'renju/game.py:legal_moves',
                      'analysis/puct_value_v1.py:exact_leaf'}
    code = fns['legal'].__code__
    assert codes[id(code)] == (code, 'renju/game.py:legal_moves', 'solver_safety', 'mcts_search_v8')


def test_equal_code_objects_of_two_functions_both_get_events():
    first, second = make_boundaries(), make_boundaries()
    assert first['policy'].__code__ == second['policy'].__code__
    assert first['policy'].__code__ is not second['policy'].__code__
    codes = perf.boundary_codes()
    timer = perf.BoundaryTimer(codes)

    def move():
        first['policy']()
        second['policy']()

    cost = timed_move(timer, move)
    assert cost['boundary_calls']['hybrid/h4_policy.py:__call__'] == 2


def test_generator_boundary_is_refused():
    def gen():
        yield 1

    relocated(gen, 'analysis/mcts_v8.py', '_vct2_veto')
    with pytest.raises(RuntimeError, match='generator'):
        perf.boundary_codes()
    del gen


def timed_move(timer, body):
    timer.reset()
    started = perf_counter_ns()
    with perf.monitoring(timer):
        body()
    return timer.finish(perf_counter_ns() - started)


def test_outermost_boundaries_partition_the_move(fns):
    timer = perf.BoundaryTimer(codes_for(fns))

    def move():
        fns['policy']()
        fns['decide']()          # 0.5 ms plus the nested 2 ms value call
        fns['value']()
        fns['search']()          # legal_moves under mcts_search_v8: selected
        fns['other']()           # legal_moves under another caller: not a boundary there
        busy(1_000_000)          # rest

    cost = timed_move(timer, move)
    s = cost['seconds']
    # Busy loops give lower bounds only (a loaded machine can stretch them): the nested value call counts in
    # solver_safety (decide), the legal_moves call under another caller in rest.
    assert s['h4_policy'] >= 0.001
    assert s['h6_value_leaf'] >= 0.002
    assert s['solver_safety'] >= 0.0005 + 0.002 + 0.0003
    assert s['rest'] >= 0.001 + 0.0003
    assert sum(s.values()) == pytest.approx(cost['move_seconds'])
    assert cost['boundary_calls']['hybrid/h6_value_leaf.py:__call__'] == 1
    assert cost['nested_calls']['hybrid/h6_value_leaf.py:__call__'] == 1
    assert cost['boundary_calls']['analysis/e4v2_attack.py:decide'] == 1
    assert cost['boundary_calls']['renju/game.py:legal_moves'] == 1
    assert cost['nested_calls']['renju/game.py:legal_moves'] == 0


def test_unwinding_boundary_is_closed(fns):
    timer = perf.BoundaryTimer(codes_for(fns))

    def move():
        try:
            fns['exact']()
        except ValueError:
            pass
        fns['policy']()

    cost = timed_move(timer, move)
    assert cost['boundary_calls']['analysis/puct_value_v1.py:exact_leaf'] == 1
    assert cost['boundary_calls']['hybrid/h4_policy.py:__call__'] == 1


def test_events_are_off_outside_the_block(fns):
    timer = perf.BoundaryTimer(codes_for(fns))
    with perf.monitoring(timer):
        pass
    fns['policy']()
    assert timer.calls['hybrid/h4_policy.py:__call__'] == 0
    assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None


def test_broken_invariants_raise_after_the_move(fns):
    timer = perf.BoundaryTimer(codes_for(fns))
    timer.errors.append('boundary x ran on another thread')
    with pytest.raises(RuntimeError, match='another thread'):
        timer.finish(1_000_000)
    timer.reset()
    timer.ns['h4_policy'] = 2_000_000
    with pytest.raises(RuntimeError, match='exceeded the move time'):
        timer.finish(1_000_000)


class FakeAgent:
    def __init__(self, fns, seed):
        self.fns = fns
        self.diagnostics = SearchDiagnostics()

    def select_move(self, game):
        tree = len(game.history) % 2 == 0
        self.diagnostics.v8_route = 'tree' if tree else 'stage2'
        if tree:
            self.fns['value']()
            self.fns['policy']()
        return game.legal_moves()[0]


@pytest.mark.parametrize('index', [0, 1])
def test_profile_game_plays_timed_and_baseline_and_summarizes(fns, index):
    task = {**perf.s400.measurement_tasks(2, {})[index]}
    game = perf.profile_game(task, lambda seed: FakeAgent(fns, seed), codes_for(fns), max_plies=6)
    assert game['order'] == (['baseline', 'timed'] if index == 0 else ['timed', 'baseline'])
    routes, total = perf.summarize([game])
    tree = routes['tree']
    assert tree['moves'] == tree['baseline_moves'] == 1
    assert routes['stage2']['moves'] == 2
    assert tree['boundary_calls']['hybrid/h6_value_leaf.py:__call__'] == 1
    assert tree['shares']['h6_value_leaf'] > 0.3
    assert sum(tree['shares'].values()) == pytest.approx(1.0)
    assert tree['overhead'] is not None
    assert total['moves'] == 3 and total['baseline_moves'] == 3


def test_diverging_plays_are_refused(fns):
    class Divergent(FakeAgent):
        def select_move(self, game):
            super().select_move(game)
            moves = game.legal_moves()
            return moves[-1] if sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) else moves[0]

    task = perf.s400.measurement_tasks(1, {})[0]
    with pytest.raises(RuntimeError, match='differs from the baseline'):
        perf.profile_game(task, lambda seed: Divergent(fns, seed), codes_for(fns), max_plies=4)


def test_tree_route_without_value_calls_is_refused(fns):
    class NoValue(FakeAgent):
        def select_move(self, game):
            self.diagnostics.v8_route = 'tree'
            self.fns['policy']()
            return game.legal_moves()[0]

    task = perf.s400.measurement_tasks(1, {})[0]
    game = perf.profile_game(task, lambda seed: NoValue(fns, seed), codes_for(fns), max_plies=4)
    with pytest.raises(RuntimeError, match='tree.*h6_value_leaf'):
        perf.summarize([game])
