"""V9-FAST6-1 G0-a: the lazy loop (part L) against the frozen PUCT value loop (docs/h7r/v9/V9-FAST6-1-draft.md, §5).

Fake, deterministic policy / value / candidate functions (functions of the position, like the real ones) drive the
real loops; the frozen loop gets its candidates by patching its module global, the lazy loop by argument.
"""
from random import Random
import unittest
from unittest import mock

from analysis import puct_value_lazy as lazy_mod
from analysis import puct_value_v1
from analysis.puct_value_lazy import PUCTLazyStats, _search_lazy, search_tree_puct_value_lazy
from analysis.puct_value_v1 import PUCTValueStats, search_tree_puct_value
from renju import EMPTY, SIZE, Game
from scripts import fast6_g0
from search.mcts import _is_legal_for_player
from search.mcts_v321 import _search_candidates_v321

ARGS = {'c_puct': 1.5, 'candidate_limit': 20, 'neighborhood_radius': 2, 'priority_top_k': 8}


def _key(state):
    return hash((tuple(v for row in state.board for v in row), state.to_play))


def fake_candidates(empty_every=0, width=6):
    """Up to ``width`` legal cells near the stones, in a position-dependent order; [] for some positions when
    ``empty_every`` (a non-terminal node without candidates)."""
    def candidates(state, limit, radius):
        key = _key(state)
        if empty_every and key % empty_every == 0:
            return []
        near = sorted({(r + dr, c + dc) for r in range(SIZE) for c in range(SIZE) if state.board[r][c] != EMPTY
                       for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                       if 0 <= r + dr < SIZE and 0 <= c + dc < SIZE and state.board[r + dr][c + dc] == EMPTY})
        legal = [m for m in near if _is_legal_for_player(state, state.to_play, m)]
        Random(key).shuffle(legal)
        return legal[:min(limit, width)]
    return candidates


def fake_policy(zero_every=0):
    """Scores for every empty cell; no mass at all for some positions when ``zero_every`` (prior fallback)."""
    def policy(state):
        key = _key(state)
        rng = Random(key)
        if zero_every and key % zero_every == 0:
            return {}
        return {(r, c): rng.random() for r in range(SIZE) for c in range(SIZE) if state.board[r][c] == EMPTY}
    return policy


def fake_value(state):
    return Random(_key(state) ^ 0x5F5F).uniform(-1.0, 1.0)


def random_game(rng, plies):
    game = Game()
    game.play(SIZE // 2, SIZE // 2)
    while len(game.history) < plies and not game.done:
        r0, c0 = game.history[-1]
        near = [(r0 + dr, c0 + dc) for dr in range(-2, 3) for dc in range(-2, 3)
                if 0 <= r0 + dr < SIZE and 0 <= c0 + dc < SIZE and game.board[r0 + dr][c0 + dc] == EMPTY]
        moves = [m for m in near if _is_legal_for_player(game, game.to_play, m)] or game.legal_moves()
        game.play(*rng.choice(moves))
    return game


def both(game, root_moves, simulations, prior, candidates, policy=None, value=fake_value):
    """(frozen result, frozen stats, lazy result, lazy stats) on the same input."""
    policy = policy if policy is not None or prior != 'policy' else fake_policy()
    fs, ls = PUCTValueStats(), PUCTLazyStats()
    with mock.patch.object(puct_value_v1, '_search_candidates_v321', candidates):
        frozen = search_tree_puct_value(game, root_moves, simulations, prior=prior, policy=policy, leaf_value=value,
                                        stats=fs, **ARGS)
    lazy = _search_lazy(game, root_moves, simulations, prior=prior, policy=policy, leaf_value=value, stats=ls,
                        candidates=candidates, c_puct=ARGS['c_puct'], candidate_limit=ARGS['candidate_limit'],
                        neighborhood_radius=ARGS['neighborhood_radius'])
    return frozen, fs, lazy, ls


class LazyLoopTest(unittest.TestCase):
    def check(self, game, root_moves, simulations, prior='policy', candidates=None, policy=None):
        candidates = candidates or fake_candidates()
        (fm, fc), fs, (lm, lc), ls = both(game, root_moves, simulations, prior, candidates, policy)
        self.assertEqual(fm, lm)
        tree = fast6_g0.compare_trees(fast6_g0.root_of(fc), fast6_g0.root_of(lc))
        self.assertEqual(tree['mismatches'], [])
        self.assertEqual(fast6_g0.compare_stats(fs, ls, tree, prior), [])
        self.assertEqual([(c.move, c.visits) for c in fc], [(c.move, c.visits) for c in lc])
        return tree, fs, ls

    def test_random_positions_and_budgets(self):
        rng, omitted = Random(1), 0
        for i in range(24):
            game = random_game(rng, rng.randint(4, 40))
            if game.done:
                continue
            roots = fake_candidates(width=8)(game, 20, 2)
            if not roots:
                continue
            for sims in (1, 2, 7, 64, 400):
                tree, fs, ls = self.check(game, roots, sims)
                omitted += tree['omitted']
                self.assertLessEqual(ls.nn_calls, fs.nn_calls)
        self.assertGreater(omitted, 1000)  # the lazy loop really skipped expansions

    def test_other_priors_make_no_policy_calls(self):
        rng = Random(2)
        for prior in ('uniform', 'heuristic'):
            for _ in range(6):
                game = random_game(rng, rng.randint(6, 30))
                roots = fake_candidates(width=8)(game, 20, 2)
                if game.done or not roots:
                    continue
                _, fs, ls = self.check(game, roots, 128, prior=prior)
                self.assertEqual((fs.nn_calls, ls.nn_calls), (0, 0))

    def test_nodes_without_candidates(self):
        rng, childless = Random(3), 0
        for _ in range(10):
            game = random_game(rng, rng.randint(6, 30))
            roots = fake_candidates(width=8)(game, 20, 2)
            if game.done or not roots:
                continue
            candidates = fake_candidates(empty_every=3)
            (_, fc), fs, (_, lc), ls = both(game, roots, 200, 'policy', candidates)
            tree = fast6_g0.compare_trees(fast6_g0.root_of(fc), fast6_g0.root_of(lc))
            self.assertEqual(tree['mismatches'], [])
            self.assertEqual(fast6_g0.compare_stats(fs, ls, tree, 'policy'), [])
            childless += tree['omitted'] - tree['omitted_policy_nodes']
        self.assertGreater(childless, 0)  # omitted expansions without a policy call were exercised

    def test_checksum_counts_policy_calls_not_nodes(self):
        # one simulation, the new leaf has no candidates: one omission, no policy call saved
        game = random_game(Random(4), 10)
        roots = fake_candidates(width=3)(game, 20, 2)
        (_, fc), fs, (_, lc), ls = both(game, roots, 1, 'policy', lambda s, limit, radius: [])
        tree = fast6_g0.compare_trees(fast6_g0.root_of(fc), fast6_g0.root_of(lc))
        self.assertEqual((tree['omitted'], tree['omitted_policy_nodes']), (1, 0))
        self.assertEqual(fs.nn_calls, ls.nn_calls)
        self.assertEqual(fast6_g0.compare_stats(fs, ls, tree, 'policy'), [])
        # a counter that counted nodes instead would be caught
        wrong = dict(tree, omitted_policy_nodes=tree['omitted'])
        self.assertIn('nn_calls', fast6_g0.compare_stats(fs, ls, wrong, 'policy'))

    def test_prior_fallbacks(self):
        rng = Random(5)
        for _ in range(8):
            game = random_game(rng, rng.randint(6, 30))
            roots = fake_candidates(width=8)(game, 20, 2)
            if game.done or not roots:
                continue
            _, fs, ls = self.check(game, roots, 200, policy=fake_policy(zero_every=4))
            self.assertLessEqual(ls.prior_fallbacks, fs.prior_fallbacks)

    def test_terminal_and_exact_leaves(self):
        # black has four in a row: the only root move wins at once (every simulation ends in a terminal leaf)
        game = Game()
        for move in ((7, 7), (0, 0), (7, 8), (0, 2), (7, 9), (0, 4), (7, 10), (0, 6)):
            game.play(*move)
        calls = []
        tree, fs, ls = self.check(game, [(7, 11)], 50,
                                  candidates=lambda s, limit, radius: calls.append(1) or fake_candidates()(s, limit,
                                                                                                           radius))
        self.assertEqual((fs.terminal_leaves, ls.terminal_leaves, len(calls)), (50, 50, 0))
        # other root moves: the leaves after a non-winning move see black's five (exact leaves)
        _, fs, ls = self.check(game, [(3, 3), (7, 11), (12, 12)], 64)
        self.assertGreater(fs.exact_leaves + fs.terminal_leaves, 0)

    def test_single_root_child(self):
        game = random_game(Random(6), 12)
        root = fake_candidates(width=1)(game, 20, 2)
        self.check(game, root, 64)

    def test_real_candidate_generator(self):
        rng = Random(7)
        for _ in range(3):
            game = random_game(rng, rng.randint(8, 30))
            if game.done:
                continue
            roots = _search_candidates_v321(game, 20, 2)
            self.check(game, roots, 48, candidates=_search_candidates_v321)

    def test_comparison_catches_differences(self):
        game = random_game(Random(8), 14)
        roots = fake_candidates(width=6)(game, 20, 2)
        (_, fc), _, (_, lc), _ = both(game, roots, 64, 'policy', fake_candidates())
        root = fast6_g0.root_of(lc)
        child = max(root.children, key=lambda c: c.visits)
        child.value_sum = -child.value_sum if child.value_sum else 1e-300
        tree = fast6_g0.compare_trees(fast6_g0.root_of(fc), root)
        self.assertTrue(tree['mismatches'])

    def test_public_function_uses_the_module_global(self):
        game = random_game(Random(9), 10)
        roots = fake_candidates(width=4)(game, 20, 2)
        calls = []

        def counted(state, limit, radius):
            calls.append((limit, radius))
            return fake_candidates()(state, limit, radius)
        with mock.patch.object(lazy_mod, '_search_candidates_v321', counted):
            search_tree_puct_value_lazy(game, roots, 32, prior='policy', policy=fake_policy(), leaf_value=fake_value,
                                        **ARGS)
        self.assertTrue(calls)
        self.assertEqual(set(calls), {(20, 2)})

    def test_injected_generator_bypasses_the_module_global(self):
        game = random_game(Random(10), 10)
        roots = fake_candidates(width=4)(game, 20, 2)
        injected = []

        def counted(state, limit, radius):
            injected.append(1)
            return fake_candidates()(state, limit, radius)

        def forbidden(*_):
            raise AssertionError('the module global must not be called')
        stats = PUCTLazyStats()
        with mock.patch.object(lazy_mod, '_search_candidates_v321', forbidden):
            _search_lazy(game, roots, 32, prior='policy', policy=fake_policy(), leaf_value=fake_value, stats=stats,
                         candidates=counted, c_puct=1.5, candidate_limit=20, neighborhood_radius=2)
        self.assertEqual(len(injected), stats.deferred_expansions)

    def test_same_checks_and_messages(self):
        game = random_game(Random(11), 6)
        cases = [dict(prior='nope', policy=fake_policy(), leaf_value=fake_value, root=[(0, 0)]),
                 dict(prior='policy', policy=None, leaf_value=fake_value, root=[(0, 0)]),
                 dict(prior='policy', policy=fake_policy(), leaf_value=None, root=[(0, 0)]),
                 dict(prior='policy', policy=fake_policy(), leaf_value=fake_value, root=[])]
        for case in cases:
            root = case.pop('root')
            with self.assertRaises(ValueError) as a:
                search_tree_puct_value(game, root, 4, **case, **ARGS)
            with self.assertRaises(ValueError) as b:
                search_tree_puct_value_lazy(game, root, 4, **case, **ARGS)
            self.assertEqual(str(a.exception), str(b.exception))

    def test_frozen_stats_object_is_accepted(self):
        # mcts_v8 passes a PUCTValueStats: the loop must run and leave the lazy counters out
        game = random_game(Random(12), 10)
        roots = fake_candidates(width=4)(game, 20, 2)
        stats = PUCTValueStats()
        with mock.patch.object(lazy_mod, '_search_candidates_v321', fake_candidates()):
            search_tree_puct_value_lazy(game, roots, 16, prior='policy', policy=fake_policy(), leaf_value=fake_value,
                                        stats=stats, **ARGS)
        self.assertEqual(stats.simulations, 16)
        self.assertFalse(hasattr(stats, 'deferred_expansions'))

    def test_input_game_is_not_changed(self):
        game = random_game(Random(13), 16)
        before = ([row[:] for row in game.board], list(game.history), game.to_play)
        roots = fake_candidates(width=5)(game, 20, 2)
        both(game, roots, 64, 'policy', fake_candidates())
        self.assertEqual(before, ([row[:] for row in game.board], list(game.history), game.to_play))


if __name__ == '__main__':
    unittest.main()
