"""V9-FAST7-1 CPU tests (docs/h7r/v9/V9-FAST7-1-draft.md, sections 2 and 6): the six C wrappers of ``rt30.fast7``
against the frozen Python functions on random and edge positions (fast modes off and fast4), the counters, the
shadow mode, and install / uninstall / aliases. No model. The desktop G0-a (``scripts/fast7_gate.py diff``) runs
the same comparisons at scale; this file keeps them in the test suite.

Every frozen function is reached through ``rt30.fast7.frozen`` or its module attribute, never imported by name
into a module under ``src/`` (``install`` refuses a stray alias).
"""
from random import Random
import unittest

from renju import BLACK, EMPTY, SIZE, WHITE, Game
from renju import rules

try:
    from rt30 import fast7
    NATIVE = fast7.available()
except ImportError:  # pragma: no cover - the module itself needs no build
    NATIVE = False

try:
    import torch  # noqa: F401
    TORCH = True
except ImportError:
    TORCH = False


def random_game(rng: Random, plies: int) -> Game:
    """A game of up to ``plies`` moves, mostly near the stones (dense tactical shapes), stopped at the end."""
    game = Game()
    for _ in range(plies):
        if game.done:
            break
        legal = game.legal_moves()
        if not legal:
            break
        stones = [(r, c) for r in range(SIZE) for c in range(SIZE) if game.board[r][c] != EMPTY]
        near = [m for m in legal if any(max(abs(m[0] - r), abs(m[1] - c)) <= 2 for r, c in stones)]
        game.play(*rng.choice(near if near and rng.random() < 0.9 else legal))
    return game


def positions(seed: int, count: int):
    rng = Random(seed)
    for i in range(count):
        yield random_game(rng, rng.randrange(0, 70 if i % 3 else 25))


def double_three_game() -> Game:
    """Black to move; (5, 5) is a double three (forbidden)."""
    game = Game()
    for move in ((7, 7), (0, 0), (5, 4), (0, 2), (5, 6), (0, 4), (4, 5), (0, 6), (6, 5), (0, 8)):
        game.play(*move)
    assert game.to_play == BLACK and rules.forbidden_reason(game.board, 5, 5) is not None
    return game


def frozen_under(mode: str, call):
    from hybrid.h6_fast import install, installed_mode
    previous = installed_mode()
    install(mode)
    try:
        return call()
    finally:
        install(previous)


@unittest.skipUnless(NATIVE, 'the native solver core is not built (python -m rt30.solvercore.build in src/)')
class WrapperDiffTest(unittest.TestCase):
    """Each wrapper against its frozen function, compared strictly (type and repr)."""

    def setUp(self):
        fast7.reset_counts()

    def same(self, a, b, what):
        self.assertIs(type(a), type(b), what)
        self.assertEqual(repr(a), repr(b), what)

    def test_order(self):
        for game in positions(7101, 60):
            before = repr(game.board)
            self.same(fast7.ordered_moves(game), fast7.frozen('order')(game), repr(game.history))
            self.assertEqual(repr(game.board), before)
        self.assertEqual(fast7.counts()['order'], {'native': 60, 'handled': 0})

    def test_order_without_history_and_without_stones(self):
        game = Game()
        self.same(fast7.ordered_moves(game), fast7.frozen('order')(game), 'initial')
        game.board[3][4] = WHITE  # a stone but no history: ``last`` is the first stone
        game.board[9][9] = BLACK
        game.to_play = BLACK
        self.same(fast7.ordered_moves(game), fast7.frozen('order')(game), 'no history')
        done = random_game(Random(3), 40)
        done.done = True
        self.same(fast7.ordered_moves(done), fast7.frozen('order')(done), 'done')

    def test_patterns(self):
        checked = 0
        games = list(positions(7102, 8))

        def compare():
            nonlocal checked
            for game in games:
                for player in (BLACK, WHITE):
                    for assume_legal in (False, True):
                        for row in range(-1, SIZE + 1):
                            for col in range(SIZE):
                                move = (row, col)
                                want = fast7.frozen('patterns')(game, player, move, assume_legal=assume_legal)
                                got = fast7.pattern_features_for_move(game, player, move, assume_legal=assume_legal)
                                self.same(got, want, (game.history, player, move, assume_legal))
                                checked += 1

        for mode in ('off', 'fast4'):
            frozen_under(mode, compare)
        counts = fast7.counts()['patterns']
        self.assertEqual(counts['native'] + counts['handled'], checked)
        self.assertGreater(counts['native'], 0)
        self.assertGreater(counts['handled'], 0)

    def test_pattern_edges_return_the_original_object(self):
        from search import mcts_v321
        game = double_three_game()
        for mode in ('off', 'fast4'):
            for move in ((-1, 0), (0, 15), (15, 15), (5, 4), (5, 5)):  # off the board, taken, forbidden for black
                got = frozen_under(mode, lambda: fast7.pattern_features_for_move(game, BLACK, move))
                self.assertIs(got, mcts_v321._NO_PATTERN)
            want = fast7.frozen('patterns')(game, BLACK, (5, 5), assume_legal=True)
            self.same(fast7.pattern_features_for_move(game, BLACK, (5, 5), assume_legal=True), want, 'assumed')
            self.same(fast7.pattern_features_for_move(game, WHITE, (5, 5)), fast7.frozen('patterns')(
                game, WHITE, (5, 5)), 'white')

    def test_winning_points(self):
        found = 0
        for game in positions(7103, 120):
            for player in (BLACK, WHITE):
                want = fast7.frozen('winning_points')(game.board, player)
                self.same(fast7.winning_points(game.board, player), want, (game.history, player))
                found += len(want)
        self.assertGreater(found, 0)

    def test_winning_points_overline_and_exact_five(self):
        board = [[EMPTY] * SIZE for _ in range(SIZE)]
        for col in (0, 1, 2, 3, 5):  # black: (7, 4) makes six, not five
            board[7][col] = BLACK
        for col in (9, 10, 11, 12):  # black: (7, 13) and (7, 8) make five
            board[7][col] = BLACK
        for row in (1, 2, 3, 4, 6):  # white: (5, 0) makes six, still a win for white
            board[row][0] = WHITE
        for player in (BLACK, WHITE):
            self.same(fast7.winning_points(board, player), fast7.frozen('winning_points')(board, player), player)

    def test_board_key(self):
        for game in positions(7104, 20):
            self.same(fast7.board_key(game), fast7.frozen('board_key')(game), game.history)

    def test_legal_black(self):
        forbidden = 0
        for game in list(positions(7105, 80)) + [double_three_game()]:
            want = fast7.frozen('legal_black')(game.board)
            self.same(fast7.legal_black_points(game.board), want, game.history)
            empties = sum(row.count(EMPTY) for row in game.board)
            forbidden += empties - len(want)
        self.assertGreater(forbidden, 0)

    def test_board_is_not_changed(self):
        game = random_game(Random(11), 50)
        before = repr(game.board)
        fast7.ordered_moves(game)
        fast7.winning_points(game.board, BLACK)
        fast7.legal_black_points(game.board)
        fast7.board_key(game)
        for row in range(SIZE):
            for col in range(SIZE):
                fast7.pattern_features_for_move(game, game.to_play, (row, col))
        self.assertEqual(repr(game.board), before)

    def test_inputs_outside_the_domain_raise(self):
        game = random_game(Random(5), 20)
        bad = [row[:] for row in game.board]
        bad[0][0] = 2
        with self.assertRaises(ValueError):
            fast7.legal_black_points(bad)
        with self.assertRaises(ValueError):
            fast7.winning_points(game.board, 0)
        with self.assertRaises(TypeError):
            fast7.winning_points(tuple(game.board), BLACK)
        with self.assertRaises(ValueError):
            fast7.pattern_features_for_move(game, 2, (0, 1) if game.board[0][1] == EMPTY else (14, 14))
        # a rejected call is not a native answer
        self.assertEqual({part: c['native'] for part, c in fast7.counts().items()},
                         {part: 0 for part in fast7.PARTS})


@unittest.skipUnless(NATIVE and TORCH, 'needs the native solver core and torch')
class MaskDiffTest(unittest.TestCase):
    def same(self, moves, **kwargs):
        frozen = fast7.frozen('mask')
        try:
            want = frozen(moves() if callable(moves) else moves, **kwargs)
        except Exception as error:  # noqa: BLE001
            with self.assertRaises(type(error)) as caught:
                fast7.legal_moves_to_mask(moves() if callable(moves) else moves, **kwargs)
            self.assertEqual(str(caught.exception), str(error))
            return
        got = fast7.legal_moves_to_mask(moves() if callable(moves) else moves, **kwargs)
        self.assertEqual((got.dtype, got.device, tuple(got.shape)), (want.dtype, want.device, tuple(want.shape)))
        self.assertTrue(bool((got == want).all()))

    def test_positions(self):
        fast7.reset_counts()
        for game in positions(7106, 40):
            self.same(game.legal_moves())
        self.assertEqual(fast7.counts()['mask'], {'native': 40, 'handled': 0})

    def test_edges(self):
        fast7.reset_counts()
        self.same([])
        self.same(())
        self.same([(1, 2), (1, 2), (14, 14)])
        self.same(((0, 0), (7, 7)), device='cpu')
        self.same(lambda: iter([(3, 3), (4, 4)]))           # an iterator: handled in Python
        self.same([[3, 3], [4, 4]])                         # lists, not tuples: handled
        self.same([(15, 0)])                                # off the board: the original's ValueError
        self.same([(True, 0)])                              # a bool is not an int for coordinate_to_action
        self.same([(1, 2, 3)])                              # unpacking error
        self.same([(1.0, 2)])
        counts = fast7.counts()['mask']
        self.assertEqual(counts['native'], 4)
        self.assertGreater(counts['handled'], 0)


# ---- the runtime: install, shadow, aliases ----

@unittest.skipUnless(NATIVE and TORCH, 'needs the native solver core and torch (the sites import the policy)')
class Fast7RuntimeTest(unittest.TestCase):
    def tearDown(self):
        from hybrid.h6_fast import install
        from rt30 import fast5, fast6
        fast7.uninstall()
        fast6.uninstall()
        fast5.uninstall()
        install('off')
        fast7.reset_counts()

    def sites(self):
        import sys
        return {f'{m}.{n}': getattr(sys.modules[m], n) for sites in fast7.BINDINGS.values() for m, n in sites}

    def test_install_and_uninstall(self):
        from rt30 import fast6
        bound = fast7.install()
        self.assertEqual(set(bound), set(fast7.PARTS))
        self.assertTrue(fast7.installed())
        self.assertTrue(fast6.installed())
        self.assertFalse(fast7.frozen_bindings())
        for name, value in self.sites().items():
            self.assertIn(value, fast7.FAST.values(), name)
        count = sum(len(sites) for sites in fast7.BINDINGS.values())
        self.assertEqual(fast7.uninstall(), count)
        self.assertTrue(fast7.frozen_bindings())
        self.assertEqual(fast7.installed_parts(), ())

    def test_oracles_stay_frozen(self):
        import sys
        fast7.install()
        for part, (module, name) in fast7.ORACLES.items():
            value = getattr(sys.modules[module], name)
            self.assertNotIn(value, fast7.FAST.values(), part)
        self.assertIs(sys.modules['renju.rules'].legal_black_points, fast7.frozen('legal_black'))

    def test_engine_runs_on_the_wrappers(self):
        from analysis.threats import ThreatSolver
        fast7.install()
        fast7.reset_counts()
        rng = Random(17)
        for _ in range(6):
            game = random_game(rng, rng.randrange(10, 40))
            if game.done:
                continue
            ThreatSolver(node_limit=2_000).decision(game)
        counts = fast7.counts()
        for part in ('order', 'board_key', 'legal_black'):
            self.assertGreater(counts[part]['native'], 0, part)

    def test_shadow_mode_compares_and_returns_the_frozen_result(self):
        from analysis import threats
        from search import mcts_v321, tactics
        fast7.install(mode='shadow')
        self.assertTrue(fast7.installed('shadow'))
        self.assertFalse(fast7.installed('native'))
        for game in positions(7107, 15):
            threats.ordered_moves(game)
            threats._board_key(game)
            tactics.winning_points(game.board, BLACK)
            for move in ((7, 7), (0, 0), (-1, 3)):
                mcts_v321._fast_pattern_features_for_move(game, game.to_play, move)
            game.legal_moves()
        shadow = fast7.shadow_counts()
        for part in ('order', 'patterns', 'winning_points', 'board_key', 'legal_black'):
            self.assertGreater(shadow['parts'][part]['compared'], 0, part)
            self.assertEqual(shadow['parts'][part]['mismatched'], 0, part)
        self.assertEqual(shadow['examples'], [])
        self.assertGreater(fast7.counts()['order']['native'], 0)

    def test_shadow_mode_records_a_mismatch(self):
        from unittest import mock
        from analysis import threats
        fast7.install(mode='shadow')
        game = random_game(Random(9), 20)
        with mock.patch.object(fast7, '_native') as native:
            native.board_key.return_value = ('not', 'the', 'key')
            self.assertEqual(threats._board_key(game), fast7.frozen('board_key')(game))
        shadow = fast7.shadow_counts()
        self.assertEqual(shadow['parts']['board_key']['mismatched'], 1)
        self.assertEqual(shadow['examples'][0]['part'], 'board_key')

    def test_stray_alias_refuses_install(self):
        import sys
        import types
        stray = types.ModuleType('analysis._fast7_stray_test')
        stray.__file__ = str(fast7._SRC / 'analysis' / '_fast7_stray_test.py')
        stray.ordered_moves = fast7.frozen('order')
        sys.modules[stray.__name__] = stray
        try:
            self.assertIn('analysis._fast7_stray_test.ordered_moves', fast7.stray_aliases())
            with self.assertRaisesRegex(RuntimeError, 'outside BINDINGS'):
                fast7.install()
        finally:
            del sys.modules[stray.__name__]

    def test_spread_alias_breaks_installed(self):
        import sys
        import types
        fast7.install()
        spread = types.ModuleType('analysis._fast7_spread_test')
        spread.__file__ = str(fast7._SRC / 'analysis' / '_fast7_spread_test.py')
        spread.ordered_moves = fast7.ordered_moves
        sys.modules[spread.__name__] = spread
        try:
            self.assertEqual(fast7.spread_aliases(), ['analysis._fast7_spread_test.ordered_moves'])
            self.assertFalse(fast7.installed())
        finally:
            del sys.modules[spread.__name__]

    def test_unverified_loaded_core_refuses(self):
        from unittest import mock
        with mock.patch.object(fast7, 'LOADED_SHA256', None):
            with self.assertRaisesRegex(RuntimeError, 'fresh process'):
                fast7.install()
        with mock.patch.object(fast7, 'LOADED_SHA256', '0' * 64):
            with self.assertRaisesRegex(RuntimeError, 'fresh process'):
                fast7.install()
        self.assertTrue(fast7.frozen_bindings())

    def test_shadow_mask_with_a_generator(self):
        import sys
        fast7.install(mode='shadow')
        site = sys.modules['hybrid.h4_policy'].legal_moves_to_mask
        for mask in (site(iter([(3, 3), (4, 4)])), site(moves=iter([(3, 3), (4, 4)]))):
            self.assertTrue(bool(mask[3 * 15 + 3]) and bool(mask[4 * 15 + 4]))
        self.assertEqual(fast7.shadow_counts()['parts']['mask'], {'compared': 2, 'mismatched': 0})

    def test_bad_parts_and_mode(self):
        for parts in ((), ('order', 'order'), ('nope',)):
            with self.assertRaises(ValueError):
                fast7.install(parts)
        with self.assertRaises(ValueError):
            fast7.install(mode='other')

    def test_stale_build_refuses(self):
        from unittest import mock
        from rt30.solvercore import build
        with mock.patch.object(build, 'stale', return_value='sources changed'):
            with self.assertRaisesRegex(RuntimeError, 'stale'):
                fast7.install()


if __name__ == '__main__':
    unittest.main()
