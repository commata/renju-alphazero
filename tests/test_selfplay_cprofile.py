from types import SimpleNamespace

import pytest

from analysis.mcts_v8 import SearchDiagnostics
from scripts import selfplay_cprofile as profile


class FakeAgent:
    def __init__(self, seed):
        self.diagnostics = SearchDiagnostics()

    def select_move(self, game):
        self.diagnostics.v8_route = 'tree' if len(game.history) % 2 == 0 else 'stage2'
        return game.legal_moves()[0]


def test_profiles_full_select_move_grouped_by_final_route():
    task = profile.s400.measurement_tasks(1, {})[0]
    routes = profile.summarize([profile.profile_game(task, FakeAgent, max_plies=6)])
    assert routes['tree']['moves'] == 1
    assert routes['stage2']['moves'] == 2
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
        native: (2, 2, 0.2, 4.0, {wrapper: (1, 1, 0.1, 1.0), attack: (1, 1, 0.1, 3.0)}),
        attack: (1, 1, 0.1, 3.5, {}),
    })
    seconds = profile.profile_cost(stats)
    assert seconds == {'h6_value_leaf': 6.0, 'h4_policy': 2.0, 'solver_safety': 5.0, 'rest': 2.0}
    two_games = [{'tree': {'moves': 1, 'seconds': seconds}}] * 2
    assert profile.summarize(two_games)['tree'] == {
        'moves': 2, 'total_seconds': 30.0, 'seconds': {group: 2 * time for group, time in seconds.items()},
        'shares': {group: time / 15.0 for group, time in seconds.items()},
    }
