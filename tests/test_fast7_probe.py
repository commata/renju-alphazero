import ast
import cProfile
from pstats import Stats
import sys

import pytest

from analysis.puct_value_lazy import _search_lazy
from analysis.puct_value_v1 import PUCTValueStats
from renju import Game
from rt30 import fast6
from scripts import fast7_probe as probe
from search.mcts_v321 import _search_candidates_v321

pytestmark = pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='needs Python 3.12+ sys.monitoring')

SRC = probe.ROOT / 'src'


def relocated(func, module, name=None):
    """`func` whose code claims to live in src/<module> (and be called `name`), as the engine's would."""
    func.__code__ = func.__code__.replace(co_filename=str(SRC / module), co_name=name or func.__code__.co_name)
    return func


def fake_policy(game):
    legal = game.legal_moves()
    return {(r, c): 1.0 / (1 + abs(r - 7) + abs(c - 7)) for r, c in legal}


def fake_value(game):
    score = sum((r * 15 + c) * game.board[r][c] for r in range(15) for c in range(15))
    return ((score % 13) - 6) / 6.0


def fake_encode(game, legal_mask=None):
    if legal_mask is None:
        legal_mask = len(game.legal_moves())
    return legal_mask


VALUE_CACHE = {}


def fake_cached_value(game):
    """Like ValueLeaf: a cache keyed by position, encoding (and so building a legal mask) only on a miss."""
    key = probe.position_key(game)
    if key not in VALUE_CACHE:
        ENCODE(game)
        VALUE_CACHE[key] = 0.0
    return VALUE_CACHE[key]


def fake_recursive(n):
    return 0 if n == 0 else 1 + fake_recursive(n - 1)


POLICY = relocated(fake_policy, 'hybrid/h4_policy.py', '__call__')
VALUE = relocated(fake_value, 'hybrid/h6_value_leaf.py', '__call__')
ENCODE = relocated(fake_encode, 'model/encoding.py', 'encode_game')
CACHED_VALUE = relocated(fake_cached_value, 'hybrid/h6_value_leaf.py', '__call__')
RECURSIVE = relocated(fake_recursive, 'search/mcts_v5.py', '_forced_v5_move')
fake_recursive = RECURSIVE  # the recursive call looks the name up in this module


def our_codes():
    """The boundary codes that are the engine's real functions or this module's fakes (not other tests' fakes)."""
    fakes = {id(f.__code__) for f in (POLICY, VALUE, RECURSIVE, ENCODE, CACHED_VALUE)}
    faked = {'hybrid/h4_policy.py:__call__', 'hybrid/h6_value_leaf.py:__call__', 'search/mcts_v5.py:_forced_v5_move',
             'model/encoding.py:encode_game'}
    return {k: v for k, v in probe.boundary_codes().items() if k in fakes or v[1] not in faked}


def position(*moves):
    game = Game()
    for move in moves:
        game.play(*move)
    return game


def timed(body, codes=None):
    timer = probe.NestedTimer(codes if codes is not None else our_codes())
    with probe.perf.monitoring(timer):
        started = probe.perf_counter_ns()
        body()
        move_ns = probe.perf_counter_ns() - started
    return timer.finish(move_ns)


def test_every_boundary_names_a_function_in_its_file():
    for (path, name) in probe.BOUNDARIES:
        tree = ast.parse((SRC / path).read_text(encoding='utf-8'))
        names = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        assert name in names, f'{path}:{name}'


def test_fast6_loop_is_split_into_search_and_outside():
    if not fast6.available():
        pytest.skip('tree core not built')
    game = position((7, 7), (7, 8), (8, 8), (6, 6))

    def move():
        POLICY(game)  # the root policy, outside the loop
        roots = fast6.search_candidates(game, 8, 2)
        _search_lazy(game, roots, 60, c_puct=1.5, prior='policy', policy=POLICY, leaf_value=VALUE,
                     candidate_limit=8, neighborhood_radius=2, stats=PUCTValueStats(),
                     candidates=fast6.search_candidates)

    cost = timed(move)
    calls, self_s, incl = cost['calls'], cost['self_seconds'], cost['inclusive_seconds']
    loop = probe.CONTAINER_LABEL
    assert calls[loop] == {'in': 0, 'out': 1}
    assert calls['hybrid/h4_policy.py:__call__']['out'] == 1
    assert calls['hybrid/h4_policy.py:__call__']['in'] > 0
    assert calls['hybrid/h6_value_leaf.py:__call__']['out'] == 0
    assert calls['hybrid/h6_value_leaf.py:__call__']['in'] > 0
    assert calls['rt30/fast6.py:search_candidates']['out'] == 1
    assert calls['rt30/fast6.py:search_candidates']['in'] > 0
    assert calls['renju/game.py:legal_moves']['in'] > 0
    # Exclusive times and the rest partition the move.
    total = sum(sum(row.values()) for row in self_s.values()) + cost['rest_seconds']
    assert total == pytest.approx(cost['move_seconds'], rel=1e-6, abs=1e-6)
    # The loop's inclusive time is its own time plus everything timed inside it.
    inside = sum(row['in'] for row in self_s.values())
    assert incl[loop]['out'] == pytest.approx(self_s[loop]['out'] + inside, rel=1e-6, abs=1e-6)


def test_fallback_is_nested_inside_the_candidate_wrapper():
    game = Game()  # the initial position: the native generator declines, the frozen one answers
    cost = timed(lambda: fast6.search_candidates(game, 8, 2))
    wrapper, frozen = 'rt30/fast6.py:search_candidates', 'search/mcts_v321.py:_search_candidates_v321'
    assert cost['calls'][wrapper] == {'in': 0, 'out': 1}
    assert cost['calls'][frozen] == {'in': 0, 'out': 1}
    assert cost['inclusive_seconds'][wrapper]['out'] >= cost['inclusive_seconds'][frozen]['out']
    assert cost['self_seconds'][wrapper]['out'] == pytest.approx(
        cost['inclusive_seconds'][wrapper]['out'] - cost['inclusive_seconds'][frozen]['out'], abs=1e-6)
    assert fast6.search_candidates(game, 8, 2) == _search_candidates_v321(game, 8, 2)


def test_recursive_calls_count_inclusive_time_once():
    cost = timed(lambda: RECURSIVE(5))
    label = 'search/mcts_v5.py:_forced_v5_move'
    assert cost['calls'][label]['out'] == 6
    assert cost['inclusive_seconds'][label]['out'] == pytest.approx(cost['self_seconds'][label]['out'], abs=1e-6)


def test_broken_timing_is_reported_by_finish():
    codes = our_codes()
    timer = probe.NestedTimer(codes)
    code = POLICY.__code__
    timer.end(code, 0)  # an exit without its start
    with pytest.raises(RuntimeError, match='unbalanced'):
        timer.finish(10)
    timer = probe.NestedTimer(codes, clock=iter([0, 5000]).__next__, cpu_clock=iter([0, 5000]).__next__)
    timer.start(code, 0)
    timer.end(code, 0)
    with pytest.raises(RuntimeError, match='exceeded'):
        timer.finish(100)
    timer = probe.NestedTimer(codes)
    timer.start(code, 0)
    with pytest.raises(RuntimeError, match='still open'):
        timer.finish(10 ** 9)


def test_cprofile_rows_separate_native_functions():
    def work():
        return sorted(range(2000), key=lambda x: -x)

    profiler = cProfile.Profile()
    profiler.enable()
    work()
    profiler.disable()
    rows = probe.profile_rows(Stats(profiler))
    assert any(name.startswith('<native> ') for name in rows['functions'])
    assert rows['native_by_caller']
    summary = probe.profile_summary(probe.merge_profile({'functions': {}, 'native_by_caller': {}}, rows))
    assert summary['native_self_seconds'] + summary['python_self_seconds'] == pytest.approx(summary['self_seconds'])
    assert 0 < summary['native_share'] <= 1


def _row(mode, digest='d', index=0, routes=None, profiles=None):
    return {'game_index': index, 'mode': mode, 'digest': digest, 'routes': routes or {}, 'profiles': profiles or {}}


def test_merge_passes_refuses_differing_games():
    ok = {mode: [_row(mode)] for mode in probe.MODES}
    probe.merge_passes(ok)
    bad = {**ok, 'cprofile': [_row('cprofile', digest='other')]}
    with pytest.raises(RuntimeError, match='differs'):
        probe.merge_passes(bad)
    bad = {**ok, 'timed': [_row('timed', index=1)]}
    with pytest.raises(RuntimeError, match='same order'):
        probe.merge_passes(bad)
    with pytest.raises(RuntimeError, match='expected the passes'):
        probe.merge_passes({'baseline': ok['baseline']})


def _tree_routes(loop_calls):
    zero = {label: {'in': 0.0, 'out': 0.0} for label in probe.LABELS}
    self_s = {**zero, probe.CONTAINER_LABEL: {'in': 0.0, 'out': 1.0},
              'hybrid/h6_value_leaf.py:__call__': {'in': 2.0, 'out': 0.0},
              'analysis/e4v2_attack.py:decide': {'in': 0.0, 'out': 3.0}}
    incl = {**zero, probe.CONTAINER_LABEL: {'in': 0.0, 'out': 3.0}}
    calls = {label: {'in': 0, 'out': 0} for label in probe.LABELS}
    calls[probe.CONTAINER_LABEL]['out'] = loop_calls
    row = {'baseline_moves': 1, 'timed_moves': 1, 'cprofile_moves': 1, 'baseline_move_seconds': 6.0,
           'timed_move_seconds': 7.0, 'cprofile_move_seconds': 12.0, 'timed_v8_tree_seconds': 3.5,
           'rest_seconds': 1.0, 'self_seconds': self_s, 'inclusive_seconds': incl, 'calls': calls}
    return {'tree': row}


def test_summarize_splits_the_loop_from_the_rest():
    by_route, total = probe.summarize(_tree_routes(1), {})
    tree = by_route['tree']
    assert tree['moves'] == 1
    assert tree['puct_loop_seconds'] == 3.0
    assert tree['outside_loop_seconds'] == 4.0
    assert tree['groups']['solver'] == {'in': 0.0, 'out': 3.0}
    assert tree['groups']['value'] == {'in': 2.0, 'out': 0.0}
    assert tree['groups']['rest'] == {'in': 0.0, 'out': 1.0}
    assert tree['groups']['puct_loop'] == {'in': 1.0, 'out': 0.0}
    assert tree['overhead']['timed'] == pytest.approx(7.0 / 6.0 - 1.0)
    assert tree['puct_loop_within_v8_tree'] is True
    assert 'v8_tree_seconds' not in total
    with pytest.raises(RuntimeError, match='PUCT loop'):
        probe.summarize(_tree_routes(0), {})


def test_only_the_canonical_models_are_accepted(tmp_path):
    policy, value = tmp_path / 'policy.pt', tmp_path / 'best.pt'
    for path in (policy, value, policy.with_suffix('.json'), value.with_name('best.json')):
        path.write_text('not a model', encoding='utf-8')
    with pytest.raises(ValueError, match='canonical models only'):
        probe.check_canonical(str(policy), str(value))


def test_cpu_time_is_kept_apart_from_wall_time():
    codes = our_codes()
    code = POLICY.__code__
    wall = iter([0, 1000, 9000, 10000]).__next__
    cpu = iter([0, 1000, 2000, 3000]).__next__  # read inside each wall interval
    timer = probe.NestedTimer(codes, clock=wall, cpu_clock=cpu)
    rec = RECURSIVE.__code__
    timer.start(rec, 0)   # wall 0, cpu 0
    timer.start(code, 0)  # wall 1000, cpu 1000
    timer.end(code, 0)    # wall 9000, cpu 2000: the policy call waited 7000 ns
    timer.end(rec, 0)     # wall 10000, cpu 3000
    cost = timer.finish(10000)
    policy, outer = 'hybrid/h4_policy.py:__call__', 'search/mcts_v5.py:_forced_v5_move'
    assert cost['self_seconds'][policy]['out'] == pytest.approx(8e-6)
    assert cost['self_cpu_seconds'][policy]['out'] == pytest.approx(1e-6)
    assert cost['self_seconds'][outer]['out'] == pytest.approx(2e-6)
    assert cost['self_cpu_seconds'][outer]['out'] == pytest.approx(2e-6)
    assert cost['inclusive_cpu_seconds'][outer]['out'] == pytest.approx(3e-6)


def test_summary_reports_the_cpu_share_of_each_group():
    routes = _tree_routes(1)
    row = routes['tree']
    row['self_cpu_seconds'] = {label: dict(v) for label, v in row['self_seconds'].items()}
    row['self_cpu_seconds']['hybrid/h6_value_leaf.py:__call__'] = {'in': 0.5, 'out': 0.0}
    by_route, _ = probe.summarize(routes, {})
    tree = by_route['tree']
    assert tree['groups_cpu']['value'] == {'in': 0.5, 'out': 0.0}
    assert tree['cpu_share_of_wall']['value']['in'] == pytest.approx(0.25)
    assert tree['cpu_share_of_wall']['solver']['out'] == pytest.approx(1.0)


def lazy_search(game, roots, simulations, leaf_value=VALUE):
    _search_lazy(game, roots, simulations, c_puct=1.5, prior='policy', policy=POLICY, leaf_value=leaf_value,
                 candidate_limit=8, neighborhood_radius=2, stats=PUCTValueStats(), candidates=_search_candidates_v321)


QUIET = ((7, 7), (7, 8), (8, 8), (6, 6))


def test_p3_root_policy_alone_is_not_reusable():
    cost = timed(lambda: lazy_search(position(*QUIET), [(9, 9), (9, 8)], 0))
    assert cost['p3'] == {'root': 1, 'reusable': 0, 'value_cache_hit': 0, 'no_value': 0, 'p1_overlap': 0}


def test_p3_exact_leaf_before_deferred_expansion_is_not_reusable():
    # Black holds an open four: after the root move every leaf is exact, so no value call encodes anything.
    game = position((7, 7), (0, 0), (7, 4), (0, 2), (7, 5), (0, 4), (7, 6), (0, 6))
    cost = timed(lambda: lazy_search(game, [(14, 14)], 2, leaf_value=CACHED_VALUE))
    assert cost['calls'][VALUE_KEY]['in'] == 0
    assert cost['calls'][probe.EXPAND_LABEL]['in'] == 2  # the root and one deferred expansion
    assert cost['p3']['reusable'] == 0
    assert cost['p3']['no_value'] == 1


def test_p3_value_cache_hit_before_deferred_expansion_is_not_reusable():
    game = position(*QUIET)
    child = position(*QUIET, (9, 9))
    VALUE_CACHE.clear()
    VALUE_CACHE[probe.position_key(child)] = 0.0
    cost = timed(lambda: lazy_search(game, [(9, 9)], 2, leaf_value=CACHED_VALUE))
    assert cost['p3']['reusable'] == 0
    assert cost['p3']['value_cache_hit'] == 1


def test_p3_value_encoded_node_expanded_later_is_reusable():
    VALUE_CACHE.clear()
    cost = timed(lambda: lazy_search(position(*QUIET), [(9, 9)], 2, leaf_value=CACHED_VALUE))
    assert cost['p3'] == {'root': 1, 'reusable': 1, 'value_cache_hit': 0, 'no_value': 0, 'p1_overlap': 0}
    assert probe.expansions_of({'calls': cost['calls']}) == {'searches': 1, 'expansions': 2, 'deferred': 1,
                                                              'leaf_evaluations': 2}
    # Legal-move work split by its caller: the policy's own call and the value encoding's.
    owned = cost['owned_seconds']['renju/game.py:legal_moves']
    assert owned['policy'] > 0 and owned['value'] > 0


def test_p3_counts_p1_overlap_across_moves_of_a_game():
    VALUE_CACHE.clear()
    codes = our_codes()
    timer = probe.NestedTimer(codes)
    totals = {}
    with probe.perf.monitoring(timer):
        for _ in range(2):  # the same search twice in one game: the second reusable call repeats a policy position
            timer.reset()
            VALUE_CACHE.clear()
            lazy_search(position(*QUIET), [(9, 9)], 2, leaf_value=CACHED_VALUE)
            probe.merge(totals, timer.finish(10 ** 12)['p3'])
    assert totals['reusable'] == 2
    assert totals['p1_overlap'] == 1


VALUE_KEY = 'hybrid/h6_value_leaf.py:__call__'


def test_cpu_device_is_refused_before_anything_runs():
    with pytest.raises(ValueError, match="'cuda' only"):
        probe.check_device('cpu')
    with pytest.raises(ValueError, match="'cuda' only"):
        probe.check_certified_runtime('cpu', certified_hash='0' * 64)
    with pytest.raises(ValueError, match="'cuda' only"):
        probe.check_device('cuda:1')


def test_runtime_hash_other_than_the_certified_one_is_refused():
    if not fast6.available():
        pytest.skip('tree core not built')
    with pytest.raises(ValueError, match='not the certified'):
        probe.check_certified_runtime('cuda', certified_hash='0' * 64)
    from analysis import tb_v3_fast6

    assert probe.check_certified_runtime('cuda', tb_v3_fast6.runtime_hash('cuda')) == tb_v3_fast6.runtime_hash('cuda')


def test_cpu_clock_is_read_inside_the_wall_interval():
    order = []
    codes = our_codes()

    def wall():
        order.append('wall')
        return len(order)

    def cpu():
        order.append('cpu')
        return len(order)

    timer = probe.NestedTimer(codes, clock=wall, cpu_clock=cpu)
    timer.start(POLICY.__code__, 0)
    timer.end(POLICY.__code__, 0)
    assert order == ['wall', 'cpu', 'cpu', 'wall']


def test_calibration_reports_the_timer_floor():
    floor = probe.calibrate(200)
    assert floor['pairs'] == 200
    assert floor['wall_ns'] >= 0 and floor['cpu_ns'] >= 0


def fake_container(game, script):
    """Stands in for the PUCT loop: runs the scripted (adapter, game) calls inside the loop's scope."""
    for call, state in script:
        call(state)


FAKE_LOOP = relocated(fake_container, 'analysis/puct_value_lazy.py', '_search_lazy')


def test_p3_transposition_is_two_nodes():
    # Two move orders reach the same board with the same last move: one position, two tree nodes.
    order_a = position(*QUIET, (9, 9), (5, 5), (9, 8), (5, 6))
    order_b = position(*QUIET, (9, 8), (5, 5), (9, 9), (5, 6))
    assert probe.position_key(order_a) == probe.position_key(order_b)
    assert order_a.history != order_b.history
    codes = our_codes()
    codes[id(FAKE_LOOP.__code__)] = (FAKE_LOOP.__code__, probe.CONTAINER_LABEL, 'puct_loop')
    VALUE_CACHE.clear()
    root = position(*QUIET)
    script = [(POLICY, root),             # the root expansion
              (CACHED_VALUE, order_a),    # first visit of node A: encoded
              (CACHED_VALUE, order_b),    # first visit of node B: served by the value cache, no mask built
              (POLICY, order_a),          # deferred expansion of A: its mask exists
              (POLICY, order_b)]          # deferred expansion of B: no mask on this node
    cost = timed(lambda: FAKE_LOOP(root, script), codes)
    assert cost['p3'] == {'root': 1, 'reusable': 1, 'value_cache_hit': 1, 'no_value': 0, 'p1_overlap': 0}


def test_port_targets_are_timed_inside_a_real_solver_call():
    """v2: the S1 / P4 targets get their own exclusive time inside a real (frozen) threat-solver call."""
    from analysis.threats import ThreatSolver

    game = position((7, 7), (7, 8), (8, 8), (6, 6))
    solver = ThreatSolver(node_limit=2000)
    cost = timed(lambda: solver.decision(game, stop_at_safe=True))
    calls, self_s = cost['calls'], cost['self_seconds']
    for label in ('analysis/threats.py:decision', 'analysis/threats.py:ordered_moves',
                  'analysis/threats.py:_after_move', 'renju/game.py:play', 'renju/game.py:undo'):
        assert calls[label]['out'] > 0, label
    assert calls['renju/game.py:play']['out'] == calls['renju/game.py:undo']['out']
    total = sum(sum(row.values()) for row in self_s.values()) + cost['rest_seconds']
    assert total == pytest.approx(cost['move_seconds'], rel=1e-6, abs=1e-6)
    assert self_s['analysis/threats.py:ordered_moves']['out'] > 0


def test_black_stone_classifier_time_is_split_by_caller():
    """v2: `_classify_black_stone` is owned like the other legal-move labels, so the per-caller split stays whole."""
    game = position((7, 7), (0, 0), (7, 8), (0, 2), (7, 9), (0, 4))  # black to move with an open three: 4 classifications
    assert game.to_play == 1

    def move():
        POLICY(game)
        VALUE(game)
        game.legal_moves()

    cost = timed(move)
    label = 'renju/rules.py:_classify_black_stone'
    assert cost['calls'][label]['out'] > 0
    owned = cost['owned_seconds'][label]
    assert owned['policy'] > 0 and owned['other'] > 0
    assert sum(owned.values()) == pytest.approx(cost['self_seconds'][label]['out'], rel=1e-6, abs=1e-9)
