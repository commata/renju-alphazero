import sys

import pytest

from analysis.mcts_v8 import SearchDiagnostics
from analysis.puct_value_v1 import PUCTValueStats, search_tree_puct_value
from renju import Game
from scripts import selfplay_tree_probe as probe
from search.mcts_v321 import _search_candidates_v321

pytestmark = pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='needs Python 3.12+ sys.monitoring')

SRC = probe.ROOT / 'src'


def relocated(func, module, name=None):
    """`func` whose code claims to live in src/<module> (and be called `name`), as the engine's would."""
    func.__code__ = func.__code__.replace(co_filename=str(SRC / module), co_name=name or func.__code__.co_name)
    return func


def fake_mask(moves):
    return len(moves)


def fake_policy(game):
    """A deterministic prior over the legal moves that, like the H4 adapter, asks for them and builds a mask."""
    legal = game.legal_moves()
    MASK(legal)
    return {(r, c): 1.0 / (1 + abs(r - 7) + abs(c - 7)) for r, c in legal}


def fake_value(game):
    score = sum((r * 15 + c) * game.board[r][c] for r in range(15) for c in range(15))
    return ((score % 13) - 6) / 6.0


MASK = relocated(fake_mask, 'model/masking.py', 'legal_moves_to_mask')
POLICY = relocated(fake_policy, 'hybrid/h4_policy.py', '__call__')
VALUE = relocated(fake_value, 'hybrid/h6_value_leaf.py', '__call__')


def ours(codes):
    """The hooked codes that are the engine's real functions or this module's fakes (not other tests' fakes)."""
    fakes = {id(f.__code__) for f in (MASK, POLICY, VALUE)}
    return {k: v for k, v in codes.items()
            if k in fakes or not v[1].startswith(('hybrid/', 'model/'))}


def position(*moves):
    game = Game()
    for move in moves:
        game.play(*move)
    return game


def run_search(game, simulations=60):
    stats = PUCTValueStats()
    roots = _search_candidates_v321(game, 8, 2)
    move, children = search_tree_puct_value(
        game, roots, simulations, c_puct=1.5, prior='policy', policy=POLICY, leaf_value=VALUE,
        candidate_limit=8, neighborhood_radius=2, priority_top_k=8, stats=stats)
    return move, children, stats


def walk(children):
    for child in children:
        yield child
        yield from walk(child.children)


def probed_move(recorder, body, route='tree', nn_calls=None):
    recorder.begin_move(0)
    with probe.perf.monitoring(recorder):
        result = body()
    recorder.end_move(route, 1, nn_calls)
    return result


def test_hooks_resolve_to_the_engine_functions():
    codes = ours(probe.probe_codes())
    assert probe.missing(codes, probe.PROBE_KINDS) == []
    timed = probe.timed_codes()
    labels = {info[1]: info for info in timed.values()}
    cand = labels['search/mcts_v321.py:_search_candidates_v321']
    assert cand[2] == 'candidates' and cand[3] == (str(SRC / 'analysis/puct_value_v1.py'), 'search_tree_puct_value')
    assert labels['renju/game.py:legal_moves'][3] == (str(SRC / 'analysis/mcts_v8.py'), 'mcts_search_v8')


def test_probe_counts_match_the_returned_tree():
    game = position((7, 7), (7, 8), (8, 8), (6, 6))
    recorder = probe.TreeProbe(ours(probe.probe_codes()))
    _, children, stats = probed_move(recorder, lambda: run_search(game))
    assert len(recorder.searches) == 1
    search = recorder.searches[0]
    expansions = search['expansions']
    inner = [n for n in walk(children) if n.expanded]
    assert sum(e['root'] for e in expansions) == 1
    assert len(expansions) - 1 == len(inner)
    assert sum(e['removable'] for e in expansions) == sum(n.visits == 1 for n in inner) > 0
    assert sum(len(e['policy']) for e in expansions) == stats.nn_calls
    summary = recorder.summary()
    assert summary['checks'] == {'tree_moves_without_search': 0, 'nn_calls_mismatch': 0,
                                 'roots_not_one_per_search': 0, 'expansions_over_simulations': 0}
    calls = summary['all']
    assert calls['policy']['calls'] == stats.nn_calls
    assert calls['candidates']['by_context']['tree']['calls'] == len(inner)
    assert calls['candidates']['by_context']['other']['calls'] == 1  # the root list built by run_search
    assert calls['legal']['calls'] >= stats.nn_calls  # one per policy call, plus the engine's own
    assert calls['mask']['calls'] == stats.nn_calls
    assert calls['expansions']['removable'] == sum(n.visits == 1 for n in inner)
    # A cache is exact on this deterministic fake: no conflicts, and the search scope sees every repeated position.
    assert all(row['conflicts'] == 0 for row in calls['policy']['cache'].values())
    assert calls['policy']['lazy_removed']['calls'] == sum(len(e['policy']) for e in expansions if e['removable'])


def test_probe_does_not_change_the_search():
    game = position((7, 7), (8, 7), (8, 8), (6, 6), (9, 9))
    plain = run_search(game)
    recorder = probe.TreeProbe(ours(probe.probe_codes()))
    probed = probed_move(recorder, lambda: run_search(game))
    assert plain[0] == probed[0]
    assert [(c.move, c.visits, c.value_sum) for c in plain[1]] == [(c.move, c.visits, c.value_sum) for c in probed[1]]


def test_nn_calls_mismatch_is_reported():
    game = position((7, 7), (7, 8))
    recorder = probe.TreeProbe(ours(probe.probe_codes()))
    _, _, stats = probed_move(recorder, lambda: run_search(game, 20), nn_calls=None)
    assert recorder.summary()['checks']['nn_calls_mismatch'] == 0
    other = probe.TreeProbe(ours(probe.probe_codes()))
    probed_move(other, lambda: run_search(game, 20), nn_calls=stats.nn_calls + 1)
    assert other.summary()['checks']['nn_calls_mismatch'] == 1
    third = probe.TreeProbe(ours(probe.probe_codes()))
    probed_move(third, lambda: None)
    assert third.summary()['checks']['tree_moves_without_search'] == 1


class C:
    def __init__(self, key, digest=1, ns=10, search=0, move=0, agent=0, removable=None):
        self.key, self.digest, self.ns, self.search, self.move, self.agent = key, digest, ns, search, move, agent
        self.expansion = None if removable is None else {'removable': removable}


def test_cache_stats_scopes_conflicts_and_lazy_filter():
    calls = [C('a', search=0, move=0), C('a', search=0, move=0, removable=True), C('a', search=1, move=0),
             C('a', search=None, move=1, agent=1, digest=2), C('b', search=None, move=1, agent=1)]
    assert probe.cache_stats(calls, 'search') == {'calls': 3, 'hits': 1, 'ns': 30, 'hit_ns': 10, 'conflicts': 0}
    assert probe.cache_stats(calls, 'move')['hits'] == 2
    assert probe.cache_stats(calls, 'agent')['hits'] == 2
    assert probe.cache_stats(calls, 'game') == {'calls': 5, 'hits': 3, 'ns': 50, 'hit_ns': 30, 'conflicts': 1}
    lazy = probe.cache_stats(calls, 'search', probe._kept_after_lazy)
    assert lazy == {'calls': 2, 'hits': 0, 'ns': 20, 'hit_ns': 0, 'conflicts': 0}


def test_position_and_legal_keys():
    game = position((7, 7), (7, 8))
    other = position((7, 7), (7, 8))
    assert probe.position_key(game) == probe.position_key(other)
    moved = position((7, 7), (8, 8))
    assert probe.position_key(game) != probe.position_key(moved)
    # Same stones, other last move: different policy input, same legal moves.
    a = position((7, 7), (7, 8), (8, 8), (6, 6))
    b = position((7, 7), (6, 6), (8, 8), (7, 8))
    assert probe.position_key(a) != probe.position_key(b)
    assert probe.legal_key(a) == probe.legal_key(b)
    assert probe.legal_key(Game()) != probe.legal_key(position((7, 7)))


class FakeAgent:
    """Runs the real PUCT value tree with the fake adapters; every move is a tree move."""

    def __init__(self, seed):
        self.diagnostics = SearchDiagnostics()

    def select_move(self, game):
        self.diagnostics.v8_route = 'tree'
        move, _, stats = run_search(game, 24)
        self.diagnostics.v8_puct_nn_calls = stats.nn_calls
        return move


def test_three_passes_play_the_same_games_and_summarize():
    tasks = probe.s400.measurement_tasks(2, {})
    codes = {'timed': ours(probe.timed_codes()), 'probe': ours(probe.probe_codes())}
    games = probe.profile_passes(tasks, lambda: FakeAgent, codes, max_plies=8)
    routes, total, summary = probe.summarize(games)
    tree = routes['tree']
    n = tree['moves']
    assert n == tree['baseline_moves'] == tree['probe_moves'] >= 4
    assert sum(tree['shares'].values()) == pytest.approx(1.0)
    assert tree['shares']['candidates'] > 0
    calls = summary['tree_route']
    assert tree['boundary_calls']['search/mcts_v321.py:_search_candidates_v321'] == \
        calls['candidates']['by_context']['tree']['calls']
    assert calls['searches'] == n and calls['expansions']['root'] == n
    assert 0 < calls['expansions']['removable_share_of_inner'] <= 1
    assert summary['checks']['nn_calls_mismatch'] == 0
    assert summary['moves']['tree']['moves'] == n
    est = probe.estimates(routes, summary, total)
    tree_est = est['tree']
    assert 0 < tree_est['lazy_expansion'] <= tree_est['upper_bounds']['lazy_expansion'] < 1
    assert 0 < tree_est['lazy_expansion_by_calls'] < 1
    assert tree_est['lazy_plus_policy_cache_game'] >= tree_est['lazy_expansion']
    assert est['all'] is not None
    assert total['moves'] == n


def test_merge_refuses_differing_plays():
    row = {'game_index': 0, 'digest': 'a', 'routes': {}, 'probe': {}}
    passes = {'baseline': [{**row, 'mode': 'baseline'}], 'timed': [{**row, 'mode': 'timed'}],
              'probe': [{**row, 'mode': 'probe', 'digest': 'b'}]}
    with pytest.raises(RuntimeError, match='probe play differs'):
        probe.merge_passes(passes)
    passes['probe'] = [{**row, 'mode': 'probe', 'game_index': 1}]
    with pytest.raises(RuntimeError, match='same order'):
        probe.merge_passes(passes)
    with pytest.raises(RuntimeError, match='expected the passes'):
        probe.merge_passes({'baseline': [], 'timed': []})


def test_unbalanced_events_raise_after_the_move():
    recorder = probe.TreeProbe(ours(probe.probe_codes()))
    recorder.begin_move(0)
    code = POLICY.__code__
    recorder.end(code, 0, {})
    with pytest.raises(RuntimeError, match='unbalanced exit'):
        recorder.end_move('tree', 1)


def test_callback_failure_is_recorded_not_raised():
    def broken_clock():
        raise OSError('clock')

    recorder = probe.TreeProbe(ours(probe.probe_codes()), clock=broken_clock)
    game = position((7, 7), (7, 8))
    recorder.begin_move(0)
    with probe.perf.monitoring(recorder):
        run_search(game, 4)
    with pytest.raises(RuntimeError, match='callback failed'):
        recorder.end_move('tree', 1)


def test_merge_adds_numbers_recursively():
    out = probe.merge({'a': 1, 'b': {'c': 2.0}}, {'a': 2, 'b': {'c': 0.5, 'd': 1}, 'e': None})
    assert out == {'a': 3, 'b': {'c': 2.5, 'd': 1}, 'e': None}


# Codex T-008 review (407abd7): regression cases, adapted to the fixed interface.

def policy_call(key, ns, search, move):
    call = probe.Call('policy', key, search, move, 0, context='tree_root' if search is not None else 'other')
    call.ns, call.digest = ns, 1
    return call


def test_search_cache_savings_use_full_timed_policy_population():
    calls = [policy_call('a', 10, 0, 0), policy_call('a', 10, 0, 0), policy_call('b', 80, None, 0)]
    summary = probe._finish_calls(probe._call_summary(calls, [], None, 'tree', {0: 'tree'}))
    result = probe.estimates({'tree': {'shares': {'candidates': 0, 'h4_policy': 0.4}}}, {'tree_route': summary})
    tree = result['tree']
    assert tree['policy_cache_search'] == pytest.approx(0.4 * (10 / 100))
    assert tree['lazy_plus_policy_cache_search'] == pytest.approx(0.4 * (10 / 100))
    assert result['all'] is None


def test_game_cache_can_be_warmed_by_a_search_whose_move_is_overridden():
    calls = [policy_call('a', 10, 0, 0), policy_call('a', 10, 1, 1)]
    moves = {0: 'own_vct2', 1: 'tree'}
    summary = probe._call_summary(calls, [], None, 'tree', moves)
    assert summary['policy']['calls'] == 1
    assert summary['policy']['cache']['game'] == {'calls': 1, 'hits': 1, 'ns': 10, 'hit_ns': 10, 'conflicts': 0}
    assert summary['policy']['cache_after_lazy']['game']['hits'] == 1
    assert summary['policy']['cache']['move']['hits'] == 0


def test_upper_bounds_are_whole_timed_groups():
    shares = {'candidates': 0.5, 'h4_policy': 0.2}
    zeros = {'calls': 0, 'hits': 0, 'ns': 0, 'hit_ns': 0, 'conflicts': 0}
    calls = {
        'candidates': {'by_context': {'tree': {'calls': 2, 'ns': 200}},
                       'lazy_removed': {'calls': 1, 'share_of_tree_ns': 80 / 200}},
        'policy': {'calls': 0, 'ns': 0, 'lazy_removed': {'calls': 0, 'share_of_ns': None},
                   'cache': dict.fromkeys(probe.SCOPES, zeros), 'cache_after_lazy': dict.fromkeys(probe.SCOPES, zeros)},
    }
    result = probe.estimates_for(shares, calls)
    assert result['upper_bounds'] == {'lazy_expansion': 0.7, 'policy_cache': 0.2, 'candidates': 0.5}
    assert result['lazy_expansion'] == pytest.approx(0.5 * 0.4)
    assert result['lazy_expansion_by_calls'] == pytest.approx(0.5 * 0.5)
    assert result['upper_bounds']['lazy_expansion'] >= 0.5 * (80 / (80 + 20))


def nested_policy(game):
    return {move: 1.0 for move in game.legal_moves()}


NESTED = relocated(nested_policy, 'hybrid/h4_policy.py', '__call__')


def test_probe_callback_work_is_subtracted_from_enclosing_calls():
    """A clock that ticks 100 ns per read: every tick inside a callback is probe work, the rest is the call's own."""
    ticks = iter(range(0, 10_000, 100))
    legal = next(info for info in probe.probe_codes().values() if info[1] == 'renju/game.py:legal_moves')
    codes = {id(NESTED.__code__): (NESTED.__code__, 'hybrid/h4_policy.py:__call__', 'policy'),
             id(legal[0]): legal}
    recorder = probe.TreeProbe(codes, clock=lambda: next(ticks))
    probed_move(recorder, lambda: NESTED(position((7, 7))), route='stage2')
    policy, legal_call = recorder.calls
    assert (policy.kind, legal_call.kind) == ('policy', 'legal')
    # policy: left 100, legal start 200-300, legal end 400-500, policy end 600 -> 600 - 100 - 200 of probe work.
    assert legal_call.ns == 100
    assert policy.ns == 300
