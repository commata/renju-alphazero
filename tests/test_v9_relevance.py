"""Unit and property tests for Candidate D (``analysis.v9_relevance``).

Covers all four required test suites of ``docs/h7r/v9/V9-D0-1-draft.md`` §6 (unit):
  1. Every VCF line found by the frozen solver replays successfully on the same board.
  2. Fast verifier matches the whole-board reference verifier across sibling replies.
  3. Hand-crafted boundary positions: forbidden-point block (Black defender), counter-four
     block rejection, overline (Black 6-in-a-row vs exact 5), double-four win, defender
     immediate-five rejection, and full-board draw non-win.
  4. Small-board comparison of B0 (``SelectiveSolver``) vs D (``RelevanceSelectiveSolver``):
     same proof outcomes, fewer or equal VCF calls/nodes, zero soundness inversions, and
     board restoration.
"""
from __future__ import annotations

import unittest

from renju import BLACK, EMPTY, SIZE, WHITE, Game
from search.mcts_v7 import _find_vcf_with_stats

from analysis.selective_vct import SelectiveSolver
from analysis.threats import SAFE, UNKNOWN, UNSAFE, _board_key, ordered_moves
from analysis.v9_relevance import (
    RelevanceSelectiveSolver,
    can_replay_vcf,
    replay_vcf_line,
    replay_vcf_line_reference,
)


def _game_from_stones(blacks, whites, to_play=BLACK) -> Game:
    g = Game()
    for r, c in blacks:
        g.board[r][c] = BLACK
    for r, c in whites:
        g.board[r][c] = WHITE
    g.to_play = to_play
    return g


class TestV9Relevance(unittest.TestCase):
    def test_1_frozen_vcf_lines_always_replay_on_same_position(self):
        # Multiple tactical positions where the frozen VCF solver finds a 1-to-3-four VCF.
        positions = [
            # White open three -> straight four VCF (1 move).
            _game_from_stones([(0, 0), (0, 1), (1, 0)], [(7, 6), (7, 7), (7, 8)], to_play=WHITE),
            # Black open three -> straight four VCF (1 move).
            _game_from_stones([(7, 6), (7, 7), (7, 8)], [(0, 0), (0, 1), (1, 0)], to_play=BLACK),
            # Black 2-step VCF (four forcing block, then double-four / straight four).
            _game_from_stones(
                [(7, 5), (7, 6), (7, 7), (6, 8), (5, 8)],
                [(7, 4), (0, 0), (0, 1), (0, 2), (1, 0)],
                to_play=BLACK,
            ),
            # White 2-step VCF.
            _game_from_stones(
                [(7, 4), (0, 0), (0, 1), (0, 2), (1, 0), (1, 1)],
                [(7, 5), (7, 6), (7, 7), (6, 8), (5, 8)],
                to_play=WHITE,
            ),
        ]
        for g in positions:
            attacker = g.to_play
            before = _board_key(g)
            found, _, _ = _find_vcf_with_stats(g, attacker, max_fours=10, node_limit=20_000)
            self.assertIsNotNone(found, 'expected frozen VCF on tactical fixture')
            line = tuple(found.attack_moves)
            ok, steps = replay_vcf_line(g, attacker, line)
            self.assertTrue(ok, f'frozen VCF line {line} failed to replay')
            self.assertGreaterEqual(steps, 1)
            self.assertTrue(replay_vcf_line_reference(g, attacker, line))
            self.assertEqual(_board_key(g), before, 'board mutated during replay')

    def test_2_fast_verifier_matches_reference_across_sibling_replies(self):
        # After White plays an open three at (7, 8), test every legal Black reply against
        # several winning VCF lines (both valid and broken by Black's reply).
        g = _game_from_stones(
            [(6, 5), (8, 5), (5, 5), (9, 9)],
            [(7, 6), (7, 7), (7, 8), (6, 8), (5, 8)],
            to_play=WHITE,
        )
        found, _, _ = _find_vcf_with_stats(g, WHITE, max_fours=10, node_limit=20_000)
        self.assertIsNotNone(found)
        lines = [tuple(found.attack_moves), ((7, 9),), ((7, 5),), ((4, 8), (7, 9))]

        g.to_play = BLACK
        checked = 0
        for reply in ordered_moves(g):
            g.play(*reply)
            try:
                pre = can_replay_vcf(g, WHITE)
                for line in lines:
                    fast_ok, _ = replay_vcf_line(g, WHITE, line, check_precondition=True)
                    fast_pre_ok = pre and replay_vcf_line(g, WHITE, line, check_precondition=False)[0]
                    ref_ok = replay_vcf_line_reference(g, WHITE, line)
                    self.assertEqual(fast_ok, ref_ok, f'reply={reply} line={line}')
                    self.assertEqual(fast_pre_ok, ref_ok, f'pre-check mismatch reply={reply} line={line}')
                    checked += 1
            finally:
                g.undo()
        self.assertGreater(checked, 400)

    def test_3_boundary_forbidden_block_wins_for_white(self):
        # White makes a four at (7, 4) whose only block (7, 8) is a Black double-three (forbidden).
        # Build Black double-three centered at (7, 8):
        #   vertical open three: (6, 8), (5, 8) with (4, 8), (8, 8) empty
        #   diagonal open three: (6, 7), (5, 6) with (4, 5), (8, 9) empty
        # White four: (7, 5), (7, 6), (7, 7) blocked on left at (7, 3) by Black, so White plays (7, 4)
        # creating 4-in-a-row (7,4)-(7,7) whose ONLY completion is (7, 8), forbidden for Black!
        g = _game_from_stones(
            [(7, 3), (6, 8), (5, 8), (6, 7), (5, 6)],
            [(7, 5), (7, 6), (7, 7)],
            to_play=WHITE,
        )
        found, _, _ = _find_vcf_with_stats(g, WHITE, max_fours=4, node_limit=5_000)
        self.assertIsNotNone(found)
        self.assertEqual(found.attack_moves, ((7, 4),))
        ok, _ = replay_vcf_line(g, WHITE, ((7, 4),))
        self.assertTrue(ok)
        self.assertTrue(replay_vcf_line_reference(g, WHITE, ((7, 4),)))

    def test_3_boundary_counter_four_block_rejected_like_frozen_vcf(self):
        # White plays four at (7, 4) on (7, 5)-(7, 7) with (7, 3) blocked by Black;
        # Black's forced block (7, 8) ALSO creates a Black four along column 8: (6, 8), (5, 8), (4, 8)!
        # Frozen VCF rejects this line even if White had a follow-up four at (4, 7), so replay MUST reject it.
        g = _game_from_stones(
            [(7, 3), (6, 8), (5, 8), (4, 8)],
            [(7, 5), (7, 6), (7, 7), (2, 2), (2, 3), (2, 4)],
            to_play=WHITE,
        )
        ok, _ = replay_vcf_line(g, WHITE, ((7, 4), (2, 5)))
        self.assertFalse(ok)
        self.assertFalse(replay_vcf_line_reference(g, WHITE, ((7, 4), (2, 5))))

    def test_3_boundary_black_overline_not_a_win_exact_five_is(self):
        # Black stones at (7, 4), (7, 5), (7, 7), (7, 8), (7, 9): playing (7, 6) makes 6 (overline, forbidden!).
        g = _game_from_stones(
            [(7, 4), (7, 5), (7, 7), (7, 8), (7, 9)],
            [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)],
            to_play=BLACK,
        )
        ok, _ = replay_vcf_line(g, BLACK, ((7, 6),))
        self.assertFalse(ok)
        self.assertFalse(replay_vcf_line_reference(g, BLACK, ((7, 6),)))

        # Remove (7, 9) so (7, 6) makes exact 5 — note pre-existing 5-move fails precondition (handled by after_move),
        # while check_precondition=False (inside multi-step VCF) accepts exact 5!
        g2 = _game_from_stones(
            [(7, 4), (7, 5), (7, 7), (7, 8)],
            [(0, 0), (0, 1), (0, 2), (0, 3)],
            to_play=BLACK,
        )
        self.assertFalse(can_replay_vcf(g2, BLACK))
        ok2, _ = replay_vcf_line(g2, BLACK, ((7, 6),), check_precondition=False)
        self.assertTrue(ok2)

    def test_3_boundary_double_four_for_white_and_forbidden_double_four_for_black(self):
        # White double-four at (7, 7): horizontal (7,4)-(7,6) with (7,3) Black, vertical (4,7)-(6,7) with (3,7) Black.
        # Playing (7, 7) creates TWO completions (7, 8) and (8, 7) -> immediate win!
        gw = _game_from_stones(
            [(7, 3), (3, 7), (0, 0)],
            [(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)],
            to_play=WHITE,
        )
        okw, _ = replay_vcf_line(gw, WHITE, ((7, 7),))
        self.assertTrue(okw)
        self.assertTrue(replay_vcf_line_reference(gw, WHITE, ((7, 7),)))

        # Same shape for Black: (7, 7) is a 4-4 forbidden move -> MUST be rejected!
        gb = _game_from_stones(
            [(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)],
            [(7, 3), (3, 7), (0, 0), (0, 1), (0, 2), (1, 0)],
            to_play=BLACK,
        )
        okb, _ = replay_vcf_line(gb, BLACK, ((7, 7),))
        self.assertFalse(okb)
        self.assertFalse(replay_vcf_line_reference(gb, BLACK, ((7, 7),)))

    def test_3_boundary_defender_block_wins_and_full_board_draw(self):
        # White four at (7, 4) with unique completion (7, 8), which is ALSO Black's 5!
        # Precondition catches Black's existing winning move (7, 8) and rejects; even with
        # check_precondition=False, step 7 catches _wins_for_player(game, BLACK, (7, 8)).
        g = _game_from_stones(
            [(7, 3), (6, 8), (5, 8), (4, 8), (3, 8)],
            [(7, 5), (7, 6), (7, 7)],
            to_play=WHITE,
        )
        self.assertFalse(can_replay_vcf(g, WHITE))
        ok, _ = replay_vcf_line(g, WHITE, ((7, 4),), check_precondition=False)
        self.assertFalse(ok)

        # Full-board draw (game.done=True, winner=0): must never report replay success.
        gd = Game()
        gd.done = True
        gd.winner = 0
        self.assertFalse(can_replay_vcf(gd, BLACK))
        okd, _ = replay_vcf_line(gd, BLACK, ((7, 7),))
        self.assertFalse(okd)

    def test_4_b0_vs_d_agreement_and_vcf_call_reduction(self):
        # Position where Black plays an irrelevant move leaving White with a double open-three
        # VCT1 win at (5, 8): horizontal (5, 6)-(5, 7) and vertical (3, 8)-(4, 8) both become
        # open threes simultaneously, so EVERY legal Black reply (~200 moves!) loses to a
        # 1-move straight-four VCF on one of the two lines.
        base = Game()
        for mv in ((7, 7), (5, 6), (0, 1), (5, 7), (1, 0), (4, 8), (1, 1), (3, 8)):
            base.play(*mv)
        test_move = (14, 14)

        b0 = SelectiveSolver(node_limit=20_000, call_limit=20_000, node_budget=50_000)
        d = RelevanceSelectiveSolver(node_limit=20_000, call_limit=20_000, node_budget=50_000)

        before = _board_key(base)
        st_b0 = b0._bounded(base, test_move, None, None, lambda g: b0.after_move(g, 1)[0])
        st_d = d._bounded(base, test_move, None, None, lambda g: d.after_move(g, 1)[0])

        self.assertEqual(_board_key(base), before)
        self.assertEqual(st_b0, UNSAFE)
        self.assertEqual(st_d, UNSAFE)
        self.assertGreater(d.replay_hits, 150, 'expected >150 sibling VCF replays on ~200 legal replies')
        self.assertLess(d.vcf_calls, b0.vcf_calls // 5, 'expected large VCF call reduction from replay')
        self.assertLessEqual(d.nodes_used, b0.nodes_used)

    def test_4_b0_vs_d_safe_position_agreement(self):
        # Quiet opening position where White is SAFE at depth 1: both B0 and D must return SAFE.
        base = Game()
        for mv in ((7, 7), (7, 8), (8, 7), (6, 8), (6, 6)):
            base.play(*mv)
        test_move = (8, 8)
        b0 = SelectiveSolver(node_limit=20_000, call_limit=20_000, node_budget=50_000)
        d = RelevanceSelectiveSolver(node_limit=20_000, call_limit=20_000, node_budget=50_000)
        st_b0 = b0._bounded(base, test_move, None, None, lambda g: b0.after_move(g, 1)[0])
        st_d = d._bounded(base, test_move, None, None, lambda g: d.after_move(g, 1)[0])
        self.assertEqual(st_b0, SAFE)
        self.assertEqual(st_d, SAFE)
        self.assertLessEqual(d.nodes_used, b0.nodes_used)
        self.assertNotEqual(st_d, UNKNOWN)


if __name__ == '__main__':
    unittest.main()
