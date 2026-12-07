from types import SimpleNamespace

import pytest

from analysis.mcts_v8 import SearchDiagnostics
from scripts import selfplay_cprofile as profile


def fake_adapter(module):
    def __call__():
        return None

    # Keep real cProfile events while using the engine adapter's function key.
    __call__.__code__ = __call__.__code__.replace(co_filename=str(profile.ROOT / 'src' / module))
    return __call__


class FakeAgent:
    def __init__(self, seed, *, missing=None):
        self.diagnostics = SearchDiagnostics()
        self.value = fake_adapter('hybrid/h6_value_leaf.py') if missing != 'h6_value_leaf' else None
        self.policy = fake_adapter('hybrid/h4_policy.py') if missing != 'h4_policy' else None

    def select_move(self, game):
        self.diagnostics.v8_route = 'tree' if len(game.history) % 2 == 0 else 'stage2'
        if self.diagnostics.v8_route == 'tree':
            if self.value is not None:
                self.value()
            if self.policy is not None:
                self.policy()
        return game.legal_moves()[0]


def test_profiles_full_select_move_grouped_by_final_route():
    task = profile.s400.measurement_tasks(1, {})[0]
    routes = profile.summarize([profile.profile_game(task, FakeAgent, max_plies=6)])
    assert routes['tree']['moves'] == 1
    assert routes['stage2']['moves'] == 2
    for adapter in ('h6_value_leaf', 'h4_policy'):
        boundary = f'hybrid/{adapter}.py:__call__'
        assert routes['tree']['boundary_calls'][boundary] == 1
        assert routes['stage2']['boundary_calls'][boundary] == 0
    for row in routes.values():
        assert row['total_seconds'] > 0
        assert set(row['seconds']) == set(profile.GROUPS)
        assert row['seconds']['rest'] > 0
        assert sum(row['shares'].values()) == pytest.approx(1.0)


def test_cumulative_family_cost_counts_descendants_once():
    src = profile.ROOT / 'src'
    wrapper = (str(src / 'analysis/mcts_v8.py'), 1, 'mcts_search_v8')
    value = (str(src / 'hybrid/h6_value_leaf.py'), 3, '__call__')
    policy = (str(src / 'hybrid/h4_policy.py'), 4, '__call__')
    helper = (str(src / 'renju/game.py'), 5, 'legal_moves')
    native = (str(src / 'rt30/fast5.py'), 6, 'find_vcf_with_stats')
    attack = (str(src / 'analysis/e4v2_attack.py'), 7, 'decide')
    stats = SimpleNamespace(total_tt=15.0, stats={
        value: (1, 1, 0.1, 6.0, {}),
        policy: (1, 1, 0.1, 2.0, {}),
        helper: (2, 2, 0.2, 1.5, {wrapper: (1, 1, 0.1, 0.5), policy: (1, 1, 0.1, 1.0)}),
        native: (2, 3, 0.2, 4.0, {wrapper: (2, 1, 0.1, 1.0), attack: (1, 1, 0.1, 3.0)}),
        attack: (1, 1, 0.1, 3.5, {}),
    })
    seconds, calls = profile.profile_cost(stats)
    assert seconds == {'h6_value_leaf': 6.0, 'h4_policy': 2.0, 'solver_safety': 5.0, 'rest': 2.0}
    assert calls['rt30/fast5.py:find_vcf_with_stats'] == 2
    assert calls['renju/game.py:legal_moves'] == 1
    two_games = [{'tree': {'moves': 1, 'seconds': seconds, 'boundary_calls': calls}}] * 2
    tree = profile.summarize(two_games)['tree']
    assert tree['moves'] == 2
    assert tree['total_seconds'] == 30.0
    assert tree['seconds'] == {group: 2 * time for group, time in seconds.items()}
    assert tree['shares'] == {group: time / 15.0 for group, time in seconds.items()}
    assert {label: count for label, count in tree['boundary_calls'].items() if count} == {
        label: 2 * count for label, count in calls.items()}


@pytest.mark.parametrize('missing', ['h6_value_leaf', 'h4_policy'])
def test_tree_route_rejects_missing_adapter_calls(missing):
    task = profile.s400.measurement_tasks(1, {})[0]
    game = profile.profile_game(task, lambda seed: FakeAgent(seed, missing=missing), max_plies=6)
    with pytest.raises(RuntimeError, match=f'tree.*{missing}'):
        profile.summarize([game])


def test_nested_boundaries_raise_even_when_their_sum_is_below_total_time():
    src = profile.ROOT / 'src'
    attack = (str(src / 'analysis/e4v2_attack.py'), 1, 'decide')
    value = (str(src / 'hybrid/h6_value_leaf.py'), 2, '__call__')
    stats = SimpleNamespace(total_tt=10.0, stats={
        attack: (1, 1, 1.0, 3.0, {}),
        value: (1, 1, 2.0, 2.0, {attack: (1, 1, 2.0, 2.0)}),
    })
    with pytest.raises(RuntimeError, match=r'overlapping cProfile boundaries.*decide.*__call__'):
        profile.profile_cost(stats)
