"""V9-FAST6-1 G0-a (docs/h7r/v9/V9-FAST6-1-draft.md, section 5): CPU, no model.

L: fake, deterministic policy / value / candidate functions (functions of the position, like the real ones) drive
the real loops; the frozen loop gets its candidates by patching its module global, the lazy loop by argument.
C: the native candidate generator against the frozen Python one (fast modes off and fast4), its sort keys and
tables, fallbacks and unusual inputs. Runtime: install / uninstall, ``frozen_bindings``, the identity and the
fail-closed factory. This file never imports the generator by name (``rt30.fast6.install`` refuses a stray alias).
"""
from copy import deepcopy
from random import Random
import unittest
from unittest import mock

from analysis import puct_value_lazy as lazy_mod
from analysis import puct_value_v1
from analysis.puct_value_lazy import PUCTLazyStats, _search_lazy, search_tree_puct_value_lazy
from analysis.puct_value_v1 import PUCTValueStats, search_tree_puct_value
from renju import BLACK, EMPTY, SIZE, WHITE, Game
from scripts import fast6_g0
from search import mcts_v321
from search.mcts import _is_legal_for_player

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
            roots = mcts_v321._search_candidates_v321(game, 20, 2)
            self.check(game, roots, 48, candidates=mcts_v321._search_candidates_v321)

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



# ---- part C: the native candidate generator ----

def mixed_game(rng, plies, black_bias=0.0):
    """A game of up to ``plies`` legal moves, mostly near earlier stones; with ``black_bias`` white often plays a
    far edge cell so black builds crowded shapes (many forbidden points)."""
    game = Game()
    game.play(SIZE // 2, SIZE // 2)
    while len(game.history) < plies and not game.done and _one_move(rng, game, black_bias):
        pass
    return game


def positions(rng, count, black_bias=0.0, plies=(5, 150)):
    """``count`` unfinished positions taken along random games (each game gives up to 6, at random plies)."""
    out = []
    while len(out) < count:
        target = rng.randint(*plies)
        stops = set(rng.sample(range(1, target + 1), min(6, target)))
        game = Game()
        game.play(SIZE // 2, SIZE // 2)
        for ply in range(1, target + 1):
            if not _one_move(rng, game, black_bias) or game.done:
                break
            if ply in stops and len(out) < count:
                out.append(deepcopy(game))
    return out


def _one_move(rng, game, black_bias):
    player = game.to_play
    moves = []
    if player == WHITE and rng.random() < black_bias:
        moves = [(r, c) for r in (0, 1, 13, 14) for c in range(SIZE) if game.board[r][c] == EMPTY]
    elif rng.random() < 0.8:
        r0, c0 = rng.choice(game.history)
        near = [(r0 + dr, c0 + dc) for dr in range(-2, 3) for dc in range(-2, 3)
                if 0 <= r0 + dr < SIZE and 0 <= c0 + dc < SIZE and game.board[r0 + dr][c0 + dc] == EMPTY]
        moves = [m for m in near if _is_legal_for_player(game, player, m)]
    moves = moves or game.legal_moves()
    if not moves:
        return False
    game.play(*rng.choice(moves))
    return True


def python_candidates(game, limit, radius, mode):
    from hybrid.h6_fast import install, installed_mode
    previous = installed_mode()
    install(mode)
    try:
        return fast6.FROZEN_CANDIDATES(game, limit, radius)
    finally:
        install(previous)


try:
    from rt30 import fast6
    NATIVE = fast6.available()
except ImportError:  # pragma: no cover
    fast6, NATIVE = None, False


@unittest.skipUnless(NATIVE, 'the native tree core is not built (python -m rt30.treecore.build in src/)')
class NativeCandidatesTest(unittest.TestCase):
    def assert_same(self, game, limit, radius, modes=('off',)):
        native = fast6.candidates_native(game, limit, radius)
        wrapped = fast6.search_candidates(game, limit, radius)
        for mode in modes:
            want = python_candidates(game, limit, radius, mode)
            self.assertEqual(wrapped, want, (mode, limit, radius, game.history))
            if native is not None:
                self.assertEqual(native, want, (mode, limit, radius, game.history))
        return native is not None

    def test_tables(self):
        from search.mcts import _CENTER_DISTANCE, _LOCAL_SCORE_CELLS
        centre, local = fast6._native.tables()
        self.assertEqual(centre, tuple(d for row in _CENTER_DISTANCE for d in row))
        self.assertEqual(local, tuple(tuple((rr * SIZE + cc, d) for rr, cc, d in _LOCAL_SCORE_CELLS[r][c])
                                      for r in range(SIZE) for c in range(SIZE)))

    def test_random_positions_engine_values(self):
        rng, native = Random(21), 0
        games = positions(rng, 240) + positions(rng, 80, black_bias=0.6)
        for i, game in enumerate(games):
            native += self.assert_same(game, 20, 2, modes=('off', 'fast4') if i % 8 == 0 else ('off',))
        self.assertGreater(native, 250)

    def test_other_limits_and_radii(self):
        rng = Random(22)
        for _ in range(80):
            game = mixed_game(rng, rng.randint(5, 120))
            if game.done:
                continue
            self.assert_same(game, rng.randint(1, 40), rng.randint(0, 3))

    def test_sort_keys(self):
        from search.mcts import _move_score
        from search.mcts_v321 import _v321_move_key
        rng = Random(23)
        for i in range(60):
            game = mixed_game(rng, rng.randint(5, 150), black_bias=0.5 if i % 3 == 0 else 0.0)
            if game.done:
                continue
            empty = [(r, c) for r in range(SIZE) for c in range(SIZE) if game.board[r][c] == EMPTY]
            moves = rng.sample(empty, min(12, len(empty)))
            keys = fast6._native.move_keys(game.board, game.to_play, moves)
            self.assertEqual(keys, [(_move_score(game, m), _v321_move_key(game, m)) for m in moves])

    def test_black_forbidden_shapes(self):
        rng, black_turns = Random(24), 0
        for _ in range(60):
            game = mixed_game(rng, rng.randint(20, 90), black_bias=0.9)
            if game.done:
                continue
            black_turns += game.to_play == BLACK
            self.assert_same(game, 20, 2)
            self.assert_same(game, rng.randint(1, 12), rng.randint(1, 3))
        self.assertGreater(black_turns, 10)

    def test_fallbacks_go_to_the_frozen_function(self):
        rng, fallbacks = Random(25), 0
        for _ in range(12):  # fewer local legal moves than max(2 * limit, limit): the pool is too small
            game = mixed_game(rng, rng.randint(10, 60), black_bias=0.5)
            if game.done:
                continue
            for limit in (20, 40, 80):
                fallbacks += fast6.candidates_native(game, limit, 1) is None
                self.assert_same(game, limit, 1)
        self.assertGreater(fallbacks, 10)
        game = Game()
        game.play(7, 7)
        self.assertIsNone(fast6.candidates_native(game, 200, 2))  # 400 local legal moves do not exist
        self.assert_same(game, 200, 2)

    def test_unusual_inputs(self):
        native = fast6._native
        game = mixed_game(Random(26), 12)
        board = game.board
        self.assertIsNone(native.candidates(board[:14], 1, 20, 2))
        self.assertIsNone(native.candidates([row[:] for row in board[:14]] + [[0] * 14], 1, 20, 2))
        self.assertIsNone(native.candidates([[2] + row[1:] for row in board], 1, 20, 2))
        self.assertIsNone(native.candidates([tuple(row) for row in board], 1, 20, 2))
        self.assertIsNone(native.candidates(board, 0, 20, 2))
        self.assertIsNone(native.candidates(board, 1, 0, 2))
        self.assertIsNone(native.candidates(board, 1, 20, -1))
        self.assertIsNone(native.candidates(board, 1, 2 ** 80, 2))
        self.assertIsNone(native.candidates([[0] * SIZE for _ in range(SIZE)], 1, 20, 2))  # no stone
        self.assertIsNotNone(native.candidates(board, game.to_play, 20, 2 ** 40))  # a huge radius is clipped
        self.assert_same(game, 20, 10 ** 6)
        for limit, radius in ((0, 2), (-3, 2), (20, -1), (True, 2), (20, False), (5.0, 2)):
            self.assertIsNone(fast6.candidates_native(game, limit, radius))
        self.assertEqual(fast6.search_candidates(game, 0, 2), fast6.FROZEN_CANDIDATES(game, 0, 2))
        self.assertEqual(fast6.search_candidates(game, 20, -1), fast6.FROZEN_CANDIDATES(game, 20, -1))
        initial = Game()
        self.assertIsNone(fast6.candidates_native(initial, 20, 2))
        self.assertEqual(fast6.search_candidates(initial, 20, 2), fast6.FROZEN_CANDIDATES(initial, 20, 2))
        done = Game()
        for move in ((7, 7), (0, 0), (7, 8), (0, 2), (7, 9), (0, 4), (7, 10), (0, 6), (7, 11)):
            done.play(*move)
        self.assertTrue(done.done)
        self.assertIsNone(fast6.candidates_native(done, 20, 2))
        self.assertEqual(fast6.search_candidates(done, 20, 2), [])
        with self.assertRaises(TypeError):
            native.candidates(board, 1, 20)
        with self.assertRaises(ValueError):
            native.move_keys(board, 1, [game.history[0]])  # an occupied cell

    def test_board_is_not_changed(self):
        game = mixed_game(Random(27), 60, black_bias=0.5)
        before = [row[:] for row in game.board]
        fast6.search_candidates(game, 20, 2)
        fast6._native.move_keys(game.board, game.to_play, [(r, c) for r in range(SIZE) for c in range(SIZE)
                                                           if game.board[r][c] == EMPTY])
        self.assertEqual(game.board, before)

    def test_lazy_loop_with_native_candidates(self):
        rng = Random(28)
        for _ in range(3):
            game = mixed_game(rng, rng.randint(10, 40))
            if game.done:
                continue
            roots = fast6.search_candidates(game, 20, 2)
            fs, ls = PUCTValueStats(), PUCTLazyStats()
            policy = fake_policy()
            fm, fc = search_tree_puct_value(game, roots, 48, prior='policy', policy=policy, leaf_value=fake_value,
                                            stats=fs, **ARGS)  # the frozen loop with the frozen generator
            lm, lc = _search_lazy(game, roots, 48, prior='policy', policy=policy, leaf_value=fake_value, stats=ls,
                                  candidates=fast6.search_candidates, c_puct=1.5, candidate_limit=20,
                                  neighborhood_radius=2)
            self.assertEqual(fm, lm)
            tree = fast6_g0.compare_trees(fast6_g0.root_of(fc), fast6_g0.root_of(lc))
            self.assertEqual(tree['mismatches'], [])
            self.assertEqual(fast6_g0.compare_stats(fs, ls, tree, 'policy'), [])
            self.assertGreater(tree['omitted'], 0)


# ---- the runtime: install, bindings, identity ----

@unittest.skipUnless(NATIVE, 'the native tree core is not built (python -m rt30.treecore.build in src/)')
class Fast6RuntimeTest(unittest.TestCase):
    def tearDown(self):
        from hybrid.h6_fast import install
        from rt30 import fast5
        fast6.uninstall()
        fast5.uninstall()
        install('off')

    def sites(self):
        import sys
        return {f'{m}.{n}': getattr(sys.modules[m], n) for sites in fast6.PATCH_SITES.values() for m, n in sites}

    def test_install_and_uninstall(self):
        import analysis.tb_v3_fast6  # noqa: F401  (a defining module loaded: still clean)
        self.assertTrue(fast6.frozen_bindings())
        bound = fast6.install()
        self.assertEqual(fast6.installed_parts(), fast6.PARTS)
        self.assertTrue(fast6.installed())
        self.assertFalse(fast6.frozen_bindings())
        self.assertEqual(sum(len(v) for v in bound.values()), 7)
        for name, value in self.sites().items():
            self.assertIn(value, (fast6.LAZY_SEARCH, fast6.search_candidates), name)
        self.assertEqual(fast6.uninstall(), 7)
        self.assertTrue(fast6.frozen_bindings())
        self.assertEqual(fast6.installed_parts(), ())
        for name, value in self.sites().items():
            self.assertIn(value, (fast6.FROZEN_SEARCH, fast6.FROZEN_CANDIDATES), name)

    def test_one_part_alone(self):
        for part in fast6.PARTS:
            fast6.install((part,))
            self.assertEqual(fast6.installed_parts(), (part,))
            self.assertFalse(fast6.installed())
            self.assertFalse(fast6.frozen_bindings())
            fast6.uninstall()
            self.assertTrue(fast6.frozen_bindings())

    def test_one_site_left_by_hand(self):
        import sys
        for part, sites in fast6.PATCH_SITES.items():
            for module, name in sites:
                fast6._load_sites()
                setattr(sys.modules[module], name, fast6.FAST[part])
                self.assertFalse(fast6.frozen_bindings(), f'{module}.{name}')
                self.assertEqual(fast6.uninstall(), 1)
                self.assertTrue(fast6.frozen_bindings())

    def test_install_refuses(self):
        import sys
        import types
        for parts in ((), ('lazy', 'lazy'), ('other',)):
            with self.assertRaises(ValueError):
                fast6.install(parts)
        stray = types.ModuleType('analysis._fast6_stray_test')
        stray.__file__ = str(fast6._SRC / 'analysis' / '_fast6_stray_test.py')
        stray.alias = fast6.FROZEN_CANDIDATES
        sys.modules[stray.__name__] = stray
        try:
            self.assertEqual(fast6.stray_aliases(), ['analysis._fast6_stray_test.alias'])
            with self.assertRaises(RuntimeError):
                fast6.install()
        finally:
            del sys.modules[stray.__name__]
        self.assertTrue(fast6.frozen_bindings())
        with mock.patch.object(fast6, '_native', None), self.assertRaises(RuntimeError):
            fast6.install()
        fast6.install(('lazy',))  # part L alone needs no native build
        self.assertEqual(fast6.installed_parts(), ('lazy',))

    def test_uninstall_fails_on_a_foreign_binding(self):
        from analysis import mcts_v8
        with mock.patch.object(mcts_v8, 'search_tree_puct_value', lambda *a, **k: None):
            with self.assertRaises(RuntimeError):
                fast6.uninstall()

    def test_identity_and_factory(self):
        from analysis import tb_v3, tb_v3_fast5, tb_v3_fast6
        from tests.test_h7_timing import FACTORIES
        tb_v3_fast6.check_sources()
        self.assertNotEqual(tb_v3_fast6.runtime_hash('cuda'), tb_v3_fast5.runtime_hash('cuda'))
        self.assertNotEqual(tb_v3_fast6.runtime_hash('cuda'), tb_v3_fast6.runtime_hash('cpu'))
        self.assertFalse(hasattr(tb_v3_fast6, 'CERTIFICATION'))
        tb_v3.check_identity()  # fast6 changed none of the engine's files
        policy, leaf = FACTORIES['policy'], FACTORIES['leaf']
        with self.assertRaises(ValueError):
            tb_v3_fast6.make_tb_v3_fast6_agent(policy, leaf, 1, None, None)
        with self.assertRaises(RuntimeError):  # nothing installed
            tb_v3_fast6.check_bound()
        tb_v3_fast5.install()
        with self.assertRaises(RuntimeError):  # fast5 alone
            tb_v3_fast6.check_bound()
        for part in fast6.PARTS:
            tb_v3_fast6.install((part,))
            with self.assertRaises(RuntimeError):  # one part alone is not fast6
                tb_v3_fast6.check_bound()
            tb_v3_fast6.check_bound((part,))
            fast6.uninstall()
        tb_v3_fast6.install()
        tb_v3_fast6.check_bound()
        with self.assertRaises(RuntimeError):
            tb_v3_fast6.check_bound(('lazy',))
        with self.assertRaises(ValueError):
            tb_v3_fast6.check_diagnostic_parts(fast6.PARTS)
        prov = tb_v3_fast6.provenance('cuda')
        self.assertEqual((prov['runtime'], prov['runtime_hash'], prov['diagnostic'], prov['parts']),
                         (tb_v3_fast6.NAME, tb_v3_fast6.runtime_hash('cuda'), False, list(fast6.PARTS)))
        self.assertEqual(prov['fast5_runtime_hash'], tb_v3_fast5.runtime_hash('cuda'))
        self.assertNotIn('certified', prov)
        diag = tb_v3_fast6.provenance('cuda', ('candidates',))
        self.assertTrue(diag['diagnostic'])
        self.assertIn('diagnostic', diag['runtime'])

    def test_sources_and_build_fail_closed(self):
        from analysis import tb_v3_fast6
        from rt30.treecore import build
        tb_v3_fast6.install()
        for name in tb_v3_fast6.FAST6_SOURCES:
            wrong = dict(tb_v3_fast6.FAST6_SOURCES, **{name: '0' * 64})
            with mock.patch.object(tb_v3_fast6, 'FAST6_SOURCES', wrong), self.assertRaises(RuntimeError):
                tb_v3_fast6.check_sources()
        with mock.patch.object(build, 'stale', lambda: 'tree_core.c changed'), self.assertRaises(RuntimeError):
            tb_v3_fast6.check_bound()
        with mock.patch.object(build, 'build_info', lambda: {'sources': {'tree_core.c': 'x', 'forbidden.c': 'y'}}), \
                mock.patch.object(build, 'stale', lambda: None), self.assertRaises(RuntimeError):
            tb_v3_fast6.check_build()


if __name__ == '__main__':
    unittest.main()
