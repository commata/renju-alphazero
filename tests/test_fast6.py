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
        # the contract's G0-a: hundreds of random positions, each at 1, 2, 7, 64 and 400 simulations
        rng, omitted, searched = Random(1), 0, 0
        for game in positions(rng, 220, plies=(4, 60)):
            roots = fake_candidates(width=8)(game, 20, 2)
            if not roots:
                continue
            searched += 1
            for sims in (1, 2, 7, 64, 400):
                tree, fs, ls = self.check(game, roots, sims)
                omitted += tree['omitted']
                self.assertLessEqual(ls.nn_calls, fs.nn_calls)
        self.assertGreaterEqual(searched, 200)
        self.assertGreater(omitted, 10000)  # the lazy loop really skipped expansions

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
        # the contract's G0-a: thousands of random positions (black and white to play, 5-150 stones, crowded black)
        games = positions(rng, 1500) + positions(rng, 500, black_bias=0.6)
        for i, game in enumerate(games):
            native += self.assert_same(game, 20, 2, modes=('off', 'fast4') if i % 8 == 0 else ('off',))
        self.assertEqual(len(games), 2000)
        self.assertGreater(native, 1500)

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



# ---- the gate tools ----

@unittest.skipUnless(NATIVE, 'the native tree core is not built (python -m rt30.treecore.build in src/)')
class G0ToolTest(unittest.TestCase):
    def search(self, acc, game, roots, sims=64):
        search = fast6_g0.shadow_search(acc)
        return search(game, roots, sims, c_puct=1.5, prior='policy', policy=fake_policy(), leaf_value=fake_value,
                      candidate_limit=20, neighborhood_radius=2, priority_top_k=8)

    def test_shadow_search_agrees_and_records(self):
        rng = Random(41)
        acc = fast6_g0.new_shadow_stats()
        for game in positions(rng, 4, plies=(8, 40)):
            roots = fast6.search_candidates(game, 20, 2)
            chosen, children = self.search(acc, game, roots)
            frozen = search_tree_puct_value(game, roots, 64, prior='policy', policy=fake_policy(),
                                            leaf_value=fake_value, **ARGS)
            self.assertEqual((chosen, [(c.move, c.visits) for c in children]),
                             (frozen[0], [(c.move, c.visits) for c in frozen[1]]))  # the frozen loop answers
        self.assertEqual(acc['mismatch_count'], 0, acc['mismatches'])
        self.assertEqual(acc['searches'], 4)
        self.assertGreater(acc['lazy_native'], 0)
        self.assertEqual(acc['lazy_candidate_calls'], acc['lazy_native'] + acc['lazy_fallback'])
        self.assertEqual(acc['nn_calls_frozen'] - acc['nn_calls_lazy'], acc['omitted_policy_nodes'])
        self.assertEqual(len(acc['positions']), len({p for p in acc['positions']}))
        self.assertGreater(len(acc['positions']), 0)
        self.assertTrue(fast6.frozen_bindings())  # the frozen loop's generator was put back

    def test_shadow_search_finds_a_wrong_lazy_loop(self):
        game = positions(Random(42), 1, plies=(10, 30))[0]
        roots = fast6.search_candidates(game, 20, 2)
        real = lazy_mod._search_lazy

        def other_c(*args, **kw):
            return real(*args, **{**kw, 'c_puct': 2.5})

        def python_only(*args, **kw):  # the injected generator is ignored: the counter sees no call
            return real(*args, **{**kw, 'candidates': fast6.FROZEN_CANDIDATES})
        for wrong, field in ((other_c, 'tree_mismatch'), (python_only, 'counter_mismatch')):
            acc = fast6_g0.new_shadow_stats()
            with mock.patch.object(lazy_mod, '_search_lazy', wrong):
                self.search(acc, game, roots)
            self.assertGreater(acc[field], 0, field)
            self.assertEqual(fast6_g0.summarize_shadow([{**acc, 'positions': []}])['verdict'], 'G0B_FAIL')

    def test_shadow_verdicts(self):
        acc = {**fast6_g0.new_shadow_stats(), 'searches': 3, 'lazy_native': 5}
        self.assertEqual(fast6_g0.summarize_shadow([acc])['verdict'], 'G0B_PASS')
        self.assertEqual(fast6_g0.summarize_shadow([{**acc, 'lazy_native': 0}])['verdict'], 'G0B_FAIL')
        self.assertEqual(fast6_g0.summarize_shadow([{**acc, 'searches': 0}])['verdict'], 'G0B_FAIL')
        self.assertEqual(fast6_g0.summarize_shadow([{**acc, 'stats_mismatch': 1}])['verdict'], 'G0B_FAIL')

    def test_shadow_run_end_to_end(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        with TemporaryDirectory() as tmp:
            out, tree = Path(tmp) / 'shadow.json', Path(tmp) / 'tree.jsonl.gz'
            code = fast6_g0.main(['shadow', '--stand-in', '--device', 'cpu', '--allow-dirty', '--limit', '2',
                                  '--stride', '700', '--positions-out', str(tree), '--output', str(out)])
            record = json.loads(out.read_text())
            self.assertEqual(code, 1)  # NOT_OFFICIAL
            self.assertEqual(record['verdict'], 'NOT_OFFICIAL')
            self.assertEqual(record['mismatch_count'], 0)
            self.assertGreater(record['searches'], 0)
            self.assertEqual(record['tree_positions']['sha256'], fast6_g0.hashlib.sha256(tree.read_bytes()).hexdigest())
            items = fast6_g0.candidate_tasks(mock.Mock(random=1203, corpus=[]), [])
            self.assertEqual([(t['chunk'], t['count'], t['total']) for t in items], [(0, 500, 1203), (1, 500, 1203),
                                                                                    (2, 203, 1203)])
            self.assertIn('practice run: --stand-in models', ' '.join(record['reasons']))

    def test_candidate_differential(self):
        rng = Random(43)
        items = [{'kind': 'tree', 'm': fast6_g0.encode(g.history), 'limit': 20, 'radius': 2}
                 for g in positions(rng, 12)]
        out = fast6_g0.compare_items(items)
        self.assertEqual(out['mismatch_count'], 0, out['mismatches'])
        self.assertEqual(out['counts']['tree']['items'], 12)
        def reverse(g, limit, radius):
            return list(reversed(fast6._native.candidates(g.board, g.to_play, limit, radius)))
        with mock.patch.object(fast6, 'candidates_native', reverse):
            self.assertGreater(fast6_g0.compare_items(items)['mismatch_count'], 0)
        random_items = fast6_g0.random_items(0, 20, total=20)
        self.assertEqual(random_items, fast6_g0.random_items(0, 20, total=20))  # fixed by the seed
        self.assertEqual(sum(it['kind'] == 'random' for it in random_items), 20)
        self.assertEqual(sum(it['kind'] == 'random_other' for it in random_items), 2)
        self.assertEqual(fast6_g0.compare_items(random_items)['mismatch_count'], 0)
        rows = [fast6_g0.compare_items(random_items)]
        self.assertEqual(fast6_g0.summarize_candidates(rows, 20, 0, [])['verdict'], 'G0C_PASS')
        self.assertEqual(fast6_g0.summarize_candidates(rows, 21, 0, [])['verdict'], 'G0C_FAIL')
        self.assertEqual(fast6_g0.summarize_candidates(rows, 20, 0, ['shadow'])['verdict'], 'G0C_FAIL')

    def test_encoding(self):
        moves = [(7, 7), (0, 14), (14, 0), (3, 9)]
        self.assertEqual(fast6_g0.decode(fast6_g0.encode(moves)), moves)


class ResumeAndIsolationTest(unittest.TestCase):
    def test_resume_file_rules(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        fp = {'tool': 'v1'}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            for i in (1, 2):
                fast6_g0.append_jsonl(path, {'id': i, 'fingerprint': fp})
            path.write_text(path.read_text() + '{"id": 3, "finger')  # stopped mid-write
            self.assertEqual(set(fast6_g0.read_jsonl(path, fp, lambda r: r['id'])), {1, 2})
            fast6_g0.append_jsonl(path, {'id': 3, 'fingerprint': fp})
            self.assertEqual(set(fast6_g0.read_jsonl(path, fp, lambda r: r['id'])), {1, 2, 3})
            fast6_g0.append_jsonl(path, {'id': 3, 'fingerprint': fp})  # the same row again: kept once
            self.assertEqual(len(fast6_g0.read_jsonl(path, fp, lambda r: r['id'])), 3)
            fast6_g0.append_jsonl(path, {'id': 3, 'fingerprint': fp, 'x': 1})
            with self.assertRaises(ValueError):  # two different rows for one key
                fast6_g0.read_jsonl(path, fp, lambda r: r['id'])
            lines = path.read_text().splitlines()
            path.write_text('\n'.join([lines[0], '{"id": 9', lines[1]]) + '\n')
            with self.assertRaises(ValueError):  # damage before the last line
                fast6_g0.read_jsonl(path, fp, lambda r: r['id'])
            path.write_text(lines[0] + '\n')
            with self.assertRaises(ValueError):  # another run
                fast6_g0.read_jsonl(path, {'tool': 'v2'}, lambda r: r['id'])

    def test_journal_tail_and_void(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        fp = {'tool': 'v1'}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            path.write_text('{"id": 1, "fingerprint": {"tool": "v1"}}')  # a whole row, its newline lost
            fast6_g0.append_jsonl(path, {'id': 2, 'fingerprint': fp})
            self.assertEqual(set(fast6_g0.read_jsonl(path, fp, lambda r: r['id'])), {1, 2})
            fast6_g0.void_journal(path, fp, ['files changed during the run'])
            with self.assertRaisesRegex(ValueError, 'voided'):
                fast6_g0.read_jsonl(path, fp, lambda r: r['id'])
            path.write_text(path.read_text().splitlines()[-1] + '\n')  # the marker alone
            with self.assertRaisesRegex(ValueError, 'voided'):  # whatever fingerprint the next run has
                fast6_g0.read_jsonl(path, {'tool': 'v2'}, lambda r: r['id'])

    def test_rows_stop_when_the_run_state_changes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path, data = Path(tmp) / 'rows.jsonl', Path(tmp) / 'input.json'
            data.write_text('{}')
            fp = {'tool': 'v1'}
            with mock.patch.object(fast6_g0, 'git_state', lambda: {'git_commit': 'a' * 40, 'git_dirty': False}):
                before = fast6_g0.run_state([data])
                fast6_g0.check_unchanged(path, fp, before, [data])  # nothing changed: no row, no error
                self.assertFalse(path.exists())
                data.write_text('{ }')
                with self.assertRaises(fast6_g0.RunChanged):
                    fast6_g0.check_unchanged(path, fp, before, [data])
                data.write_text('{}')  # put back: the file stays void
                with self.assertRaisesRegex(ValueError, 'voided'):
                    fast6_g0.read_jsonl(path, fp, lambda r: r['id'])
                self.assertEqual(fast6_g0.finish_state(Path(tmp) / 'other.jsonl', fp, before, [data]), [])

    def test_void_mark_and_worker_identity(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path, data = Path(tmp) / 'rows.jsonl', Path(tmp) / 'input.json'
            data.write_text('{}')
            fp = {'tool': 'v1'}
            with mock.patch.object(fast6_g0, 'git_state', lambda: {'git_commit': 'a' * 40, 'git_dirty': False}):
                before = fast6_g0.run_state([data])
                good = {'id': 1, 'worker': {'models': 'm'}}
                fast6_g0.check_unchanged(path, fp, before, [data], rows=[good], worker={'models': 'm'})
                with self.assertRaises(fast6_g0.RunChanged):  # a row from a worker on other models
                    fast6_g0.check_unchanged(path, fp, before, [data], rows=[{'id': 2, 'worker': {'models': 'x'}}],
                                             worker={'models': 'm'})
            self.assertTrue(fast6_g0.void_mark(path).exists())
            path.write_text('')  # the marker row lost (a stop while writing it): the mark file still voids
            with self.assertRaisesRegex(ValueError, 'voided'):
                fast6_g0.read_jsonl(path, fp, lambda r: r['id'])

    def test_unreadable_run_state_voids_the_journal(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path, data = Path(tmp) / 'rows.jsonl', Path(tmp) / 'input.json'
            data.write_text('{}')
            fp = {'tool': 'v1'}
            with mock.patch.object(fast6_g0, 'git_state', lambda: {'git_commit': 'a' * 40, 'git_dirty': False}):
                before = fast6_g0.run_state([data])

                def gone(*args, **kwargs):
                    raise FileNotFoundError('src/analysis/tb_v3_fast6.py')

                with mock.patch.object(fast6_g0, 'run_state', gone):
                    with self.assertRaisesRegex(fast6_g0.RunChanged, 'could not be read'):
                        fast6_g0.check_unchanged(path, fp, before, [data])
                    self.assertEqual(fast6_g0.finish_state(None, fp, before, [data])[0][:31],
                                     'the run state could not be read')
            self.assertTrue(fast6_g0.void_mark(path).exists())

    def test_model_stats_follow_symbolic_links(self):
        # A link in a parent directory swapped and put back keeps the file's own stat; the link's status-change
        # time moves, so the stats differ.
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            real = Path(tmp) / 'real'
            for name in ('p', 'v'):
                (real / name).mkdir(parents=True)
                for file in ('best.pt', 'best.json'):
                    (real / name / file).write_bytes(b'x')
            (Path(tmp) / 'models').symlink_to(real)
            policy, value = Path(tmp) / 'models' / 'p' / 'best.pt', Path(tmp) / 'models' / 'v' / 'best.pt'
            before = fast6_g0._model_stats(policy, value)
            self.assertIn(str(Path(tmp) / 'models'), repr(before))
            self.assertEqual(fast6_g0._model_stats(policy, value), before)
            os.rename(Path(tmp) / 'models', Path(tmp) / 'kept')
            os.rename(Path(tmp) / 'kept', Path(tmp) / 'models')
            self.assertNotEqual(fast6_g0._model_stats(policy, value), before)

    def test_inputs_are_hashed_from_the_bytes_read(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / 'input.json'
            data.write_text('{"a": 1}')
            content, sha = fast6_g0.read_input(data)
            self.assertEqual((content, sha), (b'{"a": 1}', hashlib.sha256(b'{"a": 1}').hexdigest()))
            data.write_text('{"a": 2}')  # changed after the read: the state built from the read differs now
            with mock.patch.object(fast6_g0, 'git_state', lambda: {'git_commit': 'a' * 40, 'git_dirty': False}):
                before = fast6_g0.run_state([data], {data: sha})
                self.assertEqual(fast6_g0.changed_during(before, fast6_g0.run_state([data])),
                                 ['files changed during the run'])

    def test_model_files_are_the_four_of_the_identity(self):
        from pathlib import Path
        names = [p.name for p in fast6_g0.model_files('runs/p/best.pt', 'runs/v/best.pt')]
        self.assertEqual(names, ['best.pt', 'best.json', 'best.pt', 'best.json'])
        self.assertEqual(fast6_g0.model_files('a/x.pt', 'b/y.pt')[1:4:2], [Path('a/x.json'), Path('b/best.json')])

    def test_model_load_refuses_a_file_put_back_by_link(self):
        import hashlib
        from tempfile import TemporaryDirectory
        # A replacement put back by link and rename keeps the inode, size, mtime and bytes; its status-change time
        # moves, so the load is refused. A plain load of untouched files passes.
        import os
        from pathlib import Path
        from scripts import run_mcts_v8_benchmark as benchmark

        with TemporaryDirectory() as tmp:
            policy, value = Path(tmp) / 'p' / 'best.pt', Path(tmp) / 'v' / 'best.pt'
            for path in fast6_g0.model_files(policy, value):
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b'model ' + path.name.encode())

            def swap_and_put_back(checkpoint):
                checkpoint = Path(checkpoint)
                keep = checkpoint.with_suffix('.keep')
                os.link(checkpoint, keep)
                checkpoint.with_suffix('.new').write_bytes(b'other')
                checkpoint.with_suffix('.new').replace(checkpoint)
                data = checkpoint.read_bytes()
                keep.replace(checkpoint)
                return data

            with mock.patch.object(benchmark, 'load_value', lambda checkpoint, device: None):
                with mock.patch.object(benchmark, 'load_policy', lambda checkpoint: Path(checkpoint).read_bytes()):
                    loaded, _, identity = fast6_g0.load_models_checked(policy, value, 'cpu')
                self.assertEqual(identity['policy_checkpoint_sha256'], hashlib.sha256(loaded).hexdigest())
                with mock.patch.object(benchmark, 'load_policy', swap_and_put_back):
                    with self.assertRaisesRegex(RuntimeError, 'replaced'):
                        fast6_g0.load_models_checked(policy, value, 'cpu')

    def test_official_needs_no_practice_reason(self):
        self.assertEqual(fast6_g0.official('G0B_PASS', [], False), ('G0B_PASS', []))
        for dirty, practice in ((True, []), (None, []), (False, ['--stand-in models'])):
            self.assertEqual(fast6_g0.official('G0B_PASS', [], dirty, practice)[0], 'NOT_OFFICIAL')

    @unittest.skipUnless(NATIVE, 'the native tree core is not built')
    def test_v9_d1_refused_while_fast6_is_installed(self):
        import importlib
        import sys
        from types import SimpleNamespace
        from analysis import tb_v3_fast6
        from scripts.h7_timing import restore_fast_mode

        class Agent:
            def select_move(self, game):
                return 'moved'

        original = object()
        loaded = SimpleNamespace(install_runtime=original, make_v9_d1_agent=object(), assemble=object(),
                                 V9D1Agent=Agent)
        saved = sys.modules.pop('analysis.v9_d1', None)
        try:
            with restore_fast_mode():  # V9-D1 not loaded yet: importing it raises
                tb_v3_fast6.install()
                with self.assertRaises(RuntimeError):
                    importlib.import_module('analysis.v9_d1')
                self.assertNotIn('analysis.v9_d1', sys.modules)
            self.assertTrue(fast6.frozen_bindings())
            sys.modules['analysis.v9_d1'] = loaded
            with restore_fast_mode():  # V9-D1 loaded: its runtime entry raises
                tb_v3_fast6.install(('lazy',))
                self.assertFalse(fast6.frozen_bindings())
                with self.assertRaises(RuntimeError):
                    loaded.install_runtime()
            self.assertIs(loaded.install_runtime, original)
            self.assertTrue(fast6.frozen_bindings())
            del Agent.select_move  # a loaded V9-D1 without all four entries cannot be guarded
            with restore_fast_mode(), self.assertRaisesRegex(RuntimeError, 'V9-D1 lacks'):
                tb_v3_fast6.install()
            self.assertTrue(fast6.frozen_bindings())
            Agent.select_move = lambda self, game: 'moved'
            with restore_fast_mode():  # the module leaves sys.modules while guarded: still not a clean process
                tb_v3_fast6.install()
                sys.modules.pop('analysis.v9_d1')
                sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, fast6._RefuseV9D1)]
                self.assertFalse(fast6.frozen_bindings())
            self.assertTrue(fast6.frozen_bindings())
            self.assertIs(loaded.install_runtime, original)
        finally:
            sys.modules.pop('analysis.v9_d1', None)
            if saved is not None:
                sys.modules['analysis.v9_d1'] = saved

    @unittest.skipUnless(NATIVE, 'the native tree core is not built')
    def test_v9_d1_entries_and_agents_refused(self):
        import sys
        from types import SimpleNamespace
        from analysis import tb_v3_fast6
        from scripts.h7_timing import restore_fast_mode

        class Agent:
            def select_move(self, game):
                return 'moved'

        entries = {name: (lambda *a, _n=name, **k: _n) for name in fast6.V9_D1_ENTRIES}
        loaded = SimpleNamespace(V9D1Agent=Agent, **entries)
        existing = Agent()
        saved = sys.modules.pop('analysis.v9_d1', None)
        sys.modules['analysis.v9_d1'] = loaded
        try:
            with restore_fast_mode():
                tb_v3_fast6.install()
                self.assertTrue(fast6.v9_d1_guarded())
                for name in fast6.V9_D1_ENTRIES:
                    with self.assertRaisesRegex(RuntimeError, 'V9-D1'):
                        getattr(loaded, name)()
                with self.assertRaisesRegex(RuntimeError, 'V9-D1'):  # an agent built before the install
                    existing.select_move(None)
                Agent.select_move = lambda self, game: 'unguarded'  # one entry put back by hand
                self.assertFalse(fast6.v9_d1_guarded())
                with self.assertRaises(RuntimeError):
                    tb_v3_fast6.check_bound()
                fast6._guard_v9_d1()
            self.assertTrue(fast6.frozen_bindings())
            self.assertEqual(existing.select_move(None), 'unguarded')
            self.assertEqual([getattr(loaded, name)() for name in fast6.V9_D1_ENTRIES], list(fast6.V9_D1_ENTRIES))
        finally:
            sys.modules.pop('analysis.v9_d1', None)
            if saved is not None:
                sys.modules['analysis.v9_d1'] = saved

    @unittest.skipUnless(NATIVE, 'the native tree core is not built')
    def test_either_part_needs_a_fresh_build(self):
        from rt30.treecore import build
        from scripts.h7_timing import restore_fast_mode
        for parts in (('lazy',), ('candidates',), fast6.PARTS):
            with mock.patch.object(build, 'stale', lambda: 'test: stale'), restore_fast_mode(), \
                    self.assertRaisesRegex(RuntimeError, 'stale'):
                fast6.install(parts)
            self.assertTrue(fast6.frozen_bindings())

    def test_alternate_arguments_never_the_engine_pair(self):
        from random import Random
        seen = {tuple(fast6_g0.alternate_arguments(Random(i)).values()) for i in range(3000)}
        self.assertNotIn((fast6_g0.ENGINE_LIMIT, fast6_g0.ENGINE_RADIUS), seen)
        self.assertEqual(len(seen), 40 * 4 - 1)

    def test_stone_counts_are_uniform(self):
        from random import Random
        counts = {}
        for i in range(600):
            n = len(fast6_g0.random_position(Random(i)).history)
            counts[n] = counts.get(n, 0) + 1
        self.assertEqual(min(counts), 5)
        self.assertLess(counts.get(149, 0) + counts.get(150, 0), 25)  # no pile at the ends (about 8 expected)

    def test_over_long_radius_is_exceptional(self):
        from renju import Game
        game = Game()
        game.play(7, 7)
        game.play(7, 8)
        self.assertEqual(fast6_g0.native_declines(game, 20, fast6_g0.C_LONG_MAX + 1), 'exceptional')
        self.assertEqual(fast6_g0.native_declines(game, 20, 2), 'fallback')

    def test_random_sample_is_fixed_in_advance(self):
        self.assertEqual(len(fast6_g0.alternates()), fast6_g0.RANDOM_POSITIONS // 10)
        one = fast6_g0.random_items(3, 4)
        self.assertEqual([it['i'] for it in one if it['kind'] == 'random'], [1500, 1501, 1502, 1503])
        whole = fast6_g0.random_items(3, 6)
        self.assertEqual(one, [it for it in whole if it['i'] < 1504])  # an item does not depend on the chunk size
        games = [fast6_g0.replay(fast6_g0.decode(it['m'])) for it in whole if it['kind'] == 'random']
        self.assertTrue(all(not g.done and 5 <= len(g.history) <= 150 for g in games))


class G1ToolTest(unittest.TestCase):
    def record(self, **tree):
        base = {'ply': 9, 'seconds': 1.0, 'route': 'tree', 'changed': False, 'v7_move': None, 'played': [7, 8],
                'tree': {'simulations': 50, 'nn_calls': 40, 'prior_fallbacks': 1, 'root_q': 0.25, 'seconds': 0.5}}
        base['tree'] = {**base['tree'], **tree}
        return base

    def test_counters_may_only_go_down(self):
        from scripts import fast6_g1 as g1
        want = self.record()
        self.assertEqual(g1.compare(want, self.record(seconds=9.0))['record'], [])
        self.assertEqual(g1.compare(want, self.record(nn_calls=12, prior_fallbacks=0))['record'], [])
        self.assertEqual(g1.compare(want, self.record(nn_calls=41))['record'], ['tree.nn_calls'])
        self.assertEqual(g1.compare(want, self.record(prior_fallbacks=2))['record'], ['tree.prior_fallbacks'])
        missing = self.record()
        del missing['tree']['nn_calls']
        self.assertEqual(g1.compare(want, missing)['record'], ['tree.nn_calls'])
        self.assertEqual(g1.compare(want, self.record(root_q=0.5))['record'], ['tree.root_q'])
        self.assertEqual(g1.compare(want, {**self.record(), 'changed': True})['decision'], ['changed'])
        self.assertTrue(g1.compare(want, {**self.record(), 'played': [1, 1]})['move'])
        self.assertEqual(g1.compare({**want, 'tree': None}, {**self.record(), 'tree': None})['record'], [])

    @unittest.skipUnless(NATIVE, 'the native tree core is not built')
    def test_replay_on_fast6_matches(self):
        from analysis import tb_v2_runtime, tb_v3_fast6, tb_v3_runtime as v3rt
        from hybrid.h6_fast import install
        from rt30 import fast5
        from scripts import fast6_g1 as g1
        from tests.test_h7_timing import FACTORIES
        from tests.test_tb_v3 import recorded_game
        try:
            tb_v2_runtime.install()
            task = recorded_game(own=4)  # the candidate on fast4, as the arena recorded it
            tb_v3_fast6.install()
            row = g1.replay_game(task, lambda seed: v3rt._build(FACTORIES['policy'], FACTORIES['leaf'], seed))
        finally:
            fast6.uninstall()
            fast5.uninstall()
            install('off')
        self.assertEqual((row['moves'], row['move_mismatch'], row['decision_mismatch'], row['record_mismatch']),
                         (4, [], [], []))
        self.assertLessEqual(row['nn_calls'], row['nn_calls_recorded'])
        summary = g1.summarize([row])
        self.assertEqual(g1.verdict(summary, 1, 4)['verdict'], 'G1_PASS')
        self.assertEqual(g1.verdict(summary, 1, 5)['verdict'], 'G1_FAIL')
        self.assertEqual(g1.verdict({**summary, 'record_mismatch_moves': 1}, 1, 4)['verdict'], 'G1_FAIL')


class G2ToolTest(unittest.TestCase):
    def passes(self, seconds=None, change=None, worker=None):
        from scripts import fast6_g2 as g2
        seconds = seconds or {'fast5': 1.0, 'fast6': 0.4, 'lazy': 0.6, 'candidates': 0.7}
        identities = {m: {'runtime': m, 'runtime_hash': m * 3, 'g2_pass': m} for m in g2.PASSES}
        for m in ('lazy', 'candidates'):
            identities[m].update(runtime='fast6-diagnostic', diagnostic_parts=[m])
        out = {}
        for mode in g2.PASSES:
            rows = []
            for i in g2.INDICES:
                plies = [{'ply': 4, 'route': 'tree', 'seconds': seconds[mode], 'visits': [[7, 7, 3, 0.1]]},
                         {'ply': 5, 'route': 'stage2', 'seconds': 0.01, 'visits': []}]
                row = {**identities[mode], 'game_index': i, 'moves': [[7, 7]], 'truncated': False, 'plies': plies,
                       'game_seconds': 3.0}
                if change and change[0] == mode and i == 30:
                    row = change[1](row)
                rows.append(row)
            extra = {i: {'v8_tree_seconds': 0.5 * seconds[mode],
                         'worker_identity': g2.expected_worker(mode, identities[mode])} for i in g2.INDICES}
            if worker and worker[0] == mode:
                extra[30]['worker_identity'] = worker[1](dict(extra[30]['worker_identity']))
            out[mode] = (rows, 100.0 * seconds[mode], extra)
        return out, identities

    def test_verdicts(self):
        from scripts import fast6_g2 as g2
        passes, ids = self.passes()
        r = g2.analyze(passes, ids)
        self.assertEqual((r['verdict'], round(r['tree_ratio'], 6)), ('G2_PASS', 0.4))
        self.assertEqual(r['passes']['fast6']['tree_plies'], 60)
        self.assertAlmostEqual(r['ratios']['lazy']['tree'], 0.6)
        slow, ids = self.passes({'fast5': 1.0, 'fast6': 0.61, 'lazy': 0.8, 'candidates': 0.9})
        self.assertEqual((g2.analyze(slow, ids)['verdict'], g2.analyze(slow, ids)['failure']), ('G2_FAIL', 'speed'))
        moved, ids = self.passes(change=('lazy', lambda r: {**r, 'moves': [[7, 8]]}))
        r = g2.analyze(moved, ids)
        self.assertEqual((r['verdict'], r['failure']), ('G2_FAIL', 'equality'))
        self.assertEqual(r['passes']['lazy']['differences'], {'30': '.moves[0][1]'})
        wrong_id, ids = self.passes(change=('fast6', lambda r: {**r, 'runtime_hash': 'x'}))
        self.assertEqual(g2.analyze(wrong_id, ids)['failure'], 'identity')
        short, ids = self.passes(change=('fast5', lambda r: {**r, 'truncated': True}))
        self.assertEqual(g2.analyze(short, ids)['failure'], 'identity')
        timed, ids = self.passes(change=('fast6', lambda r: {**r, 'game_seconds': 99.0}))
        self.assertEqual(g2.analyze(timed, ids)['verdict'], 'G2_PASS')  # times are left out
        zero, ids = self.passes({'fast5': 1.0, 'fast6': 0.0, 'lazy': 0.8, 'candidates': 0.9})
        r = g2.analyze(zero, ids)  # no fast6 tree time is no measurement (check_fast6_evidence wants a ratio > 0)
        self.assertEqual((r['verdict'], r['failure']), ('G2_FAIL', 'identity'))

    def test_identity_and_completeness(self):
        from scripts import fast6_g2 as g2

        def fails(passes, ids, failure='identity'):
            r = g2.analyze(passes, ids)
            self.assertEqual((r['verdict'], r['failure']), ('G2_FAIL', failure), r['reasons'])

        passes, ids = self.passes()
        del passes['candidates']
        fails(passes, ids)  # a diagnostic pass missing
        stray, ids = self.passes(change=('fast5', lambda r: {**r, 'diagnostic_parts': ['candidates']}))
        fails(stray, ids)  # a key of another pass's identity
        nan, ids = self.passes(change=('fast6', lambda r: {**r, 'plies': [{**r['plies'][0], 'seconds': float('nan')},
                                                                          *r['plies'][1:]]}))
        fails(nan, ids)
        negative, ids = self.passes(change=('lazy', lambda r: {**r, 'plies': [{**r['plies'][0], 'seconds': -1.0},
                                                                              *r['plies'][1:]]}))
        fails(negative, ids)
        for change in (lambda w: {**w, 'fast6_parts': ['lazy']}, lambda w: {**w, 'budget': [50, 100]},
                       lambda w: {**w, 'runtime_hash': 'other'}, lambda w: {**w, 'fast6_parts': None}):
            wrong, ids = self.passes(worker=('fast6', change))
            fails(wrong, ids)
        missing, ids = self.passes()
        del missing['fast5'][2][30]['worker_identity']
        fails(missing, ids)
        zero, ids = self.passes({'fast5': 0.0, 'fast6': 0.0, 'lazy': 0.0, 'candidates': 0.0})
        fails(zero, ids)  # no denominator: no verdict
        no_wall, ids = self.passes()
        no_wall['fast6'] = (no_wall['fast6'][0], float('inf'), no_wall['fast6'][2])
        fails(no_wall, ids)

    def test_pass_identities(self):
        from analysis import tb_v3_fast6
        from scripts import fast6_g2 as g2
        base = {'runtime': 'fast5', 'runtime_hash': 'h5'}
        self.assertEqual(g2.pass_identity('fast5', base, 'cuda'), {**base, 'g2_pass': 'fast5'})
        six = g2.pass_identity('fast6', base, 'cuda')
        self.assertEqual((six['runtime'], six['runtime_hash']), ('fast6', tb_v3_fast6.runtime_hash('cuda')))
        diag = g2.pass_identity('lazy', base, 'cuda')
        self.assertEqual((diag['runtime'], diag['diagnostic_parts']), ('fast6-diagnostic', ['lazy']))
        tasks = g2.tasks_of({})
        self.assertEqual([t['game_index'] for t in tasks], list(range(10, 70)))
        import h7c_selfplay as selfplay
        self.assertEqual(tasks[0]['game_seed'], selfplay.game_seed(8800, 1, 10))


TOOL = 'b' * 64  # the stand-in SHA-256 of a gate tool at the record's commit


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        import shutil
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from analysis import tb_v3_fast6_evidence as ev
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        real = Path(__file__).resolve().parents[1]
        for rel in (*ev.CORPUS, ev.ARENA):
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(real / rel, self.root / rel)
        self.committed = True

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, records):
        import json
        from analysis import tb_v3_fast6_evidence as ev
        for name, record in records.items():
            path = self.root / ev.EVIDENCE[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))

    def records(self):
        import json
        from analysis import tb_v3, tb_v3_fast5, tb_v3_fast6, tb_v3_fast6_evidence as ev
        h = tb_v3_fast6.runtime_hash('cuda')
        src = tb_v3_fast6.FAST6_SOURCES
        git = {'git_dirty': False, 'git_commit': 'c' * 40, 'practice': []}
        common = {**git, 'runtime_hash': h, 'engine_hash': tb_v3.ENGINE_HASH, 'fast6_sources': src,
                  'tree_core_build': {'sources': {'tree_core.c': src['src/rt30/treecore/tree_core.c'],
                                                  'forbidden.c': src['src/rt30/native/forbidden.c']},
                                      'modules': {'_tree_core.so': 'a' * 64}, 'loaded': 'a' * 64}}
        tool = TOOL
        fp = {**common, 'tool_sha256': tool}  # what a resumable run's rows carry (runtime identity, git, tool)
        sha = ev._sha
        ids = [p['id'] for p in json.loads((self.root / ev.TIMING_POSITIONS).read_text())['positions']]
        timing = len(ids)
        per_position = [{'id': i, 'searches': 0, 'lazy_candidate_calls': 0, 'mismatch_count': 0} for i in ids]
        per_position[0].update(searches=10, lazy_candidate_calls=25)
        corpus = sum(len(json.loads((self.root / p).read_text())['positions']) for p in ev.CORPUS)
        shadow = {**common, 'format': ev.FORMATS['g0_shadow'], 'verdict': 'G0B_PASS',
                  'fingerprint': {**fp, 'stand_in': False, 'models': tb_v3.MODELS,
                                  'device': 'cuda', 'stride': 1, 'limit': None, 'budgets': ['arena', 's400'],
                                  'positions_sha256': sha(self.root / ev.TIMING_POSITIONS)},
                  'move_mismatch': 0, 'tree_mismatch': 0, 'stats_mismatch': 0, 'counter_mismatch': 0,
                  'candidate_mismatch': 0, 'mismatch_count': 0, 'searches': 10, 'lazy_native': 20,
                  'lazy_fallback': 5, 'lazy_candidate_calls': 25, 'per_position': per_position,
                  'positions': timing, 'positions_in_input': timing,
                  'tree_positions': {'sha256': 'f' * 64, 'count': 7}}
        records = {'g0_shadow': shadow}
        self.write(records)

        def kind(items, native):
            return {'items': items, 'native': native, 'fallback': items - native - 1, 'exceptional': 1,
                    'mismatches': 0}
        records['g0_candidates'] = {
            **common, 'format': ev.FORMATS['g0_candidates'], 'verdict': 'G0C_PASS',
            'fingerprint': {**fp, 'random': 200000, 'tree_positions_sha256': 'f' * 64,
                            'shadow_record_sha256': sha(self.root / ev.EVIDENCE['g0_shadow']),
                            'corpus_sha256': {f'/elsewhere/{p}': sha(self.root / p) for p in ev.CORPUS}},
            'mismatches': 0,
            'counts': {'random': kind(200000, 190000), 'random_other': kind(20000, 15000),
                       'corpus': kind(corpus, corpus - 10), 'tree': kind(7, 5)},
            'inputs': {'tree_positions_sha256': 'f' * 64, 'tree_positions': 7,
                       'shadow_record_sha256': sha(self.root / ev.EVIDENCE['g0_shadow']), 'random': 200000,
                       'random_alternates': 20000, 'corpus_positions': corpus,
                       'corpus_sha256': {f'/elsewhere/{p}': sha(self.root / p) for p in ev.CORPUS}}}
        arena = json.loads((self.root / ev.ARENA).read_text())
        e_runs = sorted(v for k, v in arena['runs'].items() if '/e_' in k)
        games = arena['arms'][ev.CANDIDATE_ARM]['games']
        rows = []
        for sha in e_runs:
            want = ev.G1_RUNS[sha]
            for i in range(want['games']):
                rows.append({'key': ev.G1_KEY.format(seed=ev.G1_SEEDS[sha], pair=i // 2,
                                                     colour=('black', 'white')[i % 2]), 'run_sha256': sha,
                             'moves': want['moves'] // want['games'] + (want['moves'] % want['games'] if i == 0 else 0),
                             'move_mismatch': [], 'decision_mismatch': [], 'record_mismatch': [], 'nn_calls': 5,
                             'nn_calls_recorded': 15, 'prior_fallbacks': 0, 'prior_fallbacks_recorded': 0})
        records['g1'] = {**common, 'format': ev.FORMATS['g1'], 'verdict': 'G1_PASS',
                         'fingerprint': {**fp, 'runs': e_runs, 'arena_sha256': tb_v3.ADOPTION['arena_sha256'],
                                         'models': tb_v3.MODELS, 'device': 'cuda'},
                         'run_counts': dict(ev.G1_RUNS),
                         'arena_sha256': tb_v3.ADOPTION['arena_sha256'],
                         'models': tb_v3.MODELS, 'device': 'cuda',
                         'runs': {f'/desktop/{k}': v for k, v in arena['runs'].items() if '/e_' in k},
                         'tb_v3_fast6': {'games': games, 'moves': 3201,
                                         'record_mismatch_moves': 0, 'move_mismatches': [], 'decision_mismatches': [],
                                         'moves_matched': 3201, 'nn_calls': 5 * games, 'nn_calls_recorded': 15 * games,
                                         'prior_fallbacks': 0, 'prior_fallbacks_recorded': 0},
                         'rows': rows}

        def g2_pass(tree):
            return {'complete': True, 'games': 60, 'same_as_fast5': 60, 'identity_mismatch_games': [],
                    'worker_mismatch_games': [], 'bad_time_games': [], 'differences': {}, 'tree_seconds': tree}
        records['g2'] = {**common, 'format': ev.FORMATS['g2'], 'verdict': 'G2_PASS', 'tool_sha256': tool,
                         'games': {'seed': 8800, 'cycle': 1, 'indices': [10, 69]}, 'workers': 6,
                         'models': tb_v3.MODELS, 'device': 'cuda', 'threshold': 0.6, 'tree_ratio': 0.41,
                         'failure': None,
                         'passes': {'fast5': g2_pass(100.0), 'fast6': g2_pass(41.0), 'lazy': g2_pass(60.0),
                                    'candidates': g2_pass(70.0)},
                         'identities': {'fast5': {'runtime': 'fast5', 'runtime_hash': tb_v3_fast5.runtime_hash('cuda')},
                                        'fast6': {'runtime': 'fast6', 'runtime_hash': h},
                                        'lazy': {'runtime': 'fast6-diagnostic', 'runtime_hash': h,
                                                 'diagnostic_parts': ['lazy']},
                                        'candidates': {'runtime': 'fast6-diagnostic', 'runtime_hash': h,
                                                       'diagnostic_parts': ['candidates']}}}
        return records

    def check(self, records, tool=None):
        tool = tool or TOOL
        from analysis import tb_v3_fast6_evidence as ev
        self.write(records)
        with mock.patch.object(ev, '_git_blob_sha256', lambda root, commit, path: tool), \
                mock.patch.object(ev, '_committed', lambda root, rel: self.committed):
            return ev.check_fast6_evidence(self.root)

    def test_passes_and_refuses(self):
        import copy
        good = self.records()
        self.assertEqual(self.check(good)['g2_tree_ratio'], 0.41)
        nan = float('nan')
        tampers = {
            'other runtime hash': ('g1', lambda r: r.update(runtime_hash='0' * 64)),
            'dirty tree': ('g0_candidates', lambda r: r.update(git_dirty=True)),
            'no commit': ('g2', lambda r: r.update(git_commit=None)),
            'a practice run': ('g1', lambda r: r.update(practice=['--allow-dirty'])),
            'no practice field': ('g2', lambda r: r.pop('practice')),
            'resumed rows of another run': ('g0_shadow', lambda r: r['fingerprint'].update(git_dirty=True)),
            'no module digest': ('g2', lambda r: r['tree_core_build'].update(modules={})),
            'stand-in models': ('g0_shadow', lambda r: r['fingerprint'].update(stand_in=True)),
            'a sample of the positions': ('g0_shadow', lambda r: r['fingerprint'].update(stride=2)),
            'fewer positions played': ('g0_shadow', lambda r: r.update(positions=3)),
            'a mismatch count of NaN': ('g0_shadow', lambda r: r.update(tree_mismatch=nan)),
            'no native call': ('g0_shadow', lambda r: r.update(lazy_native=0)),
            'other tree input': ('g0_candidates', lambda r: r['inputs'].update(tree_positions_sha256='e' * 64)),
            'fewer random positions': ('g0_candidates', lambda r: r['inputs'].update(random=1000)),
            'fewer random compared': ('g0_candidates', lambda r: r['counts']['random'].update(items=1)),
            'fewer alternates compared': ('g0_candidates', lambda r: r['counts'].pop('random_other')),
            'corpus not compared': ('g0_candidates', lambda r: r['counts']['corpus'].update(items=0)),
            'counts not adding up': ('g0_candidates', lambda r: r['counts']['tree'].update(native=7)),
            'runs not of the arena': ('g1', lambda r: r.update(runs={'x.json': '0' * 64})),
            'one run only': ('g1', lambda r: r.update(runs=dict(list(r['runs'].items())[:1]))),
            'fewer moves': ('g1', lambda r: r['tb_v3_fast6'].update(moves=3000, moves_matched=3000)),
            'no mismatch lists': ('g1', lambda r: r['tb_v3_fast6'].pop('move_mismatches')),
            'record mismatch': ('g1', lambda r: r['tb_v3_fast6'].update(record_mismatch_moves=1)),
            'too slow': ('g2', lambda r: r.update(tree_ratio=0.61)),
            'NaN ratio': ('g2', lambda r: r.update(tree_ratio=nan)),
            'ratio not its sums': ('g2', lambda r: r.update(tree_ratio=0.3)),
            'a pass missing': ('g2', lambda r: r['passes'].pop('candidates')),
            'a diagnostic identity missing': ('g2', lambda r: r['identities'].pop('lazy')),
            'fast5 on another runtime': ('g2', lambda r: r['identities']['fast5'].update(runtime_hash='0' * 64)),
            'a pass incomplete': ('g2', lambda r: r['passes']['lazy'].update(same_as_fast5=59)),
            'other games': ('g2', lambda r: r['games'].update(indices=[0, 59])),
            'fail verdict': ('g2', lambda r: r.update(verdict='G2_FAIL')),
            'other tree core sources': ('g1', lambda r: r['tree_core_build']['sources'].update({'tree_core.c': 'x'})),
            'no shadow fingerprint': ('g0_shadow', lambda r: r.pop('fingerprint')),
            'a fingerprint on another runtime': ('g1', lambda r: r['fingerprint'].update(runtime_hash='0' * 64)),
            'candidate rows of other inputs': ('g0_candidates', lambda r: r['fingerprint'].update(random=1000)),
            'g1 rows of other runs': ('g1', lambda r: r['fingerprint'].update(runs=['0' * 64])),
            'per-position rows missing': ('g0_shadow', lambda r: r['per_position'].pop()),
            'per-position rows not the totals': ('g0_shadow', lambda r: r['per_position'][0].update(searches=9)),
            'native and fallback not the calls': ('g0_shadow', lambda r: r.update(lazy_fallback=4)),
            'g1 rows empty': ('g1', lambda r: r.update(rows=[])),
            'a g1 row repeated': ('g1', lambda r: r['rows'].__setitem__(1, dict(r['rows'][0]))),
            'a g1 row mismatch': ('g1', lambda r: r['rows'][3].update(record_mismatch=[{'ply': 1}])),
            'g1 rows not the counters': ('g1', lambda r: r['rows'][3].update(nn_calls=6)),
            'g1 counter above recorded': ('g1', lambda r: r['rows'][3].update(nn_calls=16, nn_calls_recorded=16)),
            'a module digest of None': ('g2', lambda r: r['tree_core_build'].update(modules={'_tree_core.so': None})),
            'a module of another name': ('g2', lambda r: r['tree_core_build'].update(modules={'x.so': 'a' * 64})),
            'loaded another module': ('g0_candidates', lambda r: r['tree_core_build'].update(loaded='c' * 64)),
            'a fingerprint on g2': ('g2', lambda r: r.update(fingerprint={})),
            'g1 rows of stand-in models': ('g1', lambda r: r['fingerprint'].update(models='stand-in')),
            'g1 rows on the CPU': ('g1', lambda r: r['fingerprint'].update(device='cpu')),
            'g1 games split 1 / 199': ('g1', lambda r: [row.update(run_sha256=r['rows'][-1]['run_sha256'])
                                                         for row in r['rows'][1:]]),
            'g1 run counts other than the inputs': ('g1', lambda r: r.update(run_counts={})),
            'a g1 game key not in the run': ('g1', lambda r: r['rows'][0].update(
                key=r['rows'][0]['key'].replace('/0/black', '/50/black'))),
            'a tree module that is not native': ('g2', lambda r: r['tree_core_build'].update(
                modules={'_tree_core.txt': 'a' * 64})),
        }
        for why, (name, change) in tampers.items():
            records = copy.deepcopy(good)
            change(records[name])
            with self.assertRaises(RuntimeError, msg=why):
                self.check(records)
        from analysis import tb_v3_fast6_evidence as ev
        self.check(good)
        self.committed = False
        with self.assertRaises(RuntimeError):  # a record only on disk
            self.check(good)
        self.committed = True
        with self.assertRaises(RuntimeError):  # the tool at that commit is not the one recorded
            self.check(good, tool='other')
        (self.root / ev.EVIDENCE['g2']).unlink()
        with mock.patch.object(ev, '_git_blob_sha256', lambda root, commit, path: 'tool'), \
                mock.patch.object(ev, '_committed', lambda root, rel: True), \
                self.assertRaises(RuntimeError):  # a missing record
            ev.check_fast6_evidence(self.root)

if __name__ == '__main__':
    unittest.main()
