"""Unit tests for V9-TACTICS-1 T0/T1 (docs/h7r/v9/V9-TACTICS-1/concepts-v1.json and src/analysis/v9_concepts.py).

Every concept ID has >= 5 handcrafted positive and >= 5 handcrafted negative coordinate fixtures,
covering both Black and White, RIF forbidden boundaries (pseudothree, split-three 3-3, RIF 9.3
recursive exception, overline), and explicit UNRESOLVED handling on tight budgets.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from analysis import v9_concepts as vc
from renju import BLACK, WHITE, Game, rules

ROOT = Path(__file__).resolve().parents[1]
CONCEPTS_JSON = ROOT / 'docs/h7r/v9/V9-TACTICS-1/concepts-v1.json'


def make_game(blacks=(), whites=(), to_play=BLACK) -> Game:
    g = Game()
    for r, c in blacks:
        g.board[r][c] = BLACK
    for r, c in whites:
        g.board[r][c] = WHITE
    g.to_play = to_play
    return g


def shift(pts, dr: int, dc: int):
    return [(r + dr, c + dc) for r, c in pts]


class ConceptDictionaryTest(unittest.TestCase):
    def test_concepts_json_complete(self):
        body = json.loads(CONCEPTS_JSON.read_text(encoding='utf-8'))
        self.assertEqual(body['format'], 'v9-tactics-concepts-v1')
        self.assertEqual(body['status'], 'fixed')
        ids = tuple(item['id'] for item in body['concepts'])
        self.assertEqual(set(ids), set(vc.ALL_CONCEPT_IDS))
        self.assertEqual(len(ids), len(vc.ALL_CONCEPT_IDS))
        by_id = {item['id']: item for item in body['concepts']}
        for cid in ('AT-NOBI', 'FT-2', 'FT-3', 'FT-DEF', 'DF-END', 'DF-GAP', 'DF-CF', 'DF-FD'):
            self.assertEqual(by_id[cid]['evidence'], 'summary_only')
        name_only_ko = {item['names']['ko'] for item in body['name_only']}
        self.assertEqual(name_only_ko, {'기역자(ㄱ)', '니은자(ㄴ)', 'L자', '삿갓'})
        for item in body['name_only']:
            self.assertEqual(item['detector_status'], 'name_only')


class ShapeConceptsTest(unittest.TestCase):
    def _assert_shape_cases(self, cid: str, positives: list, negatives: list):
        self.assertGreaterEqual(len(positives), 5, f'{cid} needs >= 5 positives')
        self.assertGreaterEqual(len(negatives), 5, f'{cid} needs >= 5 negatives')
        for idx, (game, player, move) in enumerate(positives):
            st, _ = vc.detect_shapes(game, player, move)
            self.assertEqual(st[cid], 'DETECTED', f'{cid} pos #{idx} failed: move={move}, st={st}')
        for idx, (game, player, move) in enumerate(negatives):
            st, _ = vc.detect_shapes(game, player, move)
            self.assertEqual(st[cid], 'NOT_DETECTED', f'{cid} neg #{idx} failed: move={move}, st={st}')

    def test_sh5_five(self):
        pos = [
            (make_game([(7, 3), (7, 4), (7, 5), (7, 6)], [(0, 0)]), BLACK, (7, 7)),
            (make_game([(3, 7), (4, 7), (6, 7), (7, 7)], [(0, 0)]), BLACK, (5, 7)),
            (make_game([(3, 3), (4, 4), (5, 5), (6, 6)], [(0, 0)]), BLACK, (7, 7)),
            (make_game([(0, 0)], [(7, 3), (7, 4), (7, 5), (7, 6)], WHITE), WHITE, (7, 7)),
            # White 6-in-a-row still wins in RIF rules
            (make_game([(0, 0)], [(7, 3), (7, 4), (7, 5), (7, 7), (7, 8)], WHITE), WHITE, (7, 6)),
        ]
        neg = [
            # Black 6-in-a-row overline is NOT SH-5 (it is SH-FB)
            (make_game([(7, 3), (7, 4), (7, 5), (7, 7), (7, 8)], [(0, 0)]), BLACK, (7, 6)),
            (make_game([(7, 4), (7, 5), (7, 6)], [(0, 0)]), BLACK, (7, 7)),
            (make_game([(7, 4), (7, 5)], [(0, 0)]), BLACK, (7, 6)),
            (make_game([(0, 0)], [(7, 4), (7, 5), (7, 6)], WHITE), WHITE, (7, 7)),
            (make_game([(7, 3), (7, 4), (7, 5), (7, 6)], [(0, 0)]), BLACK, (8, 8)),
        ]
        self._assert_shape_cases('SH-5', pos, neg)

    def test_sh_of_straight_four(self):
        pos = [
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            (make_game([(5, 7), (6, 7), (8, 7)], [(0, 0)]), BLACK, (7, 7)),
            (make_game([(5, 5), (6, 6), (7, 7)], [(0, 0)]), BLACK, (8, 8)),
            (make_game([(0, 0)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            (make_game([(0, 0)], [(5, 9), (6, 8), (8, 6)], WHITE), WHITE, (7, 7)),
        ]
        neg = [
            # Blocked on one side -> SH-F only
            (make_game([(7, 5), (7, 6), (7, 7)], [(7, 4)]), BLACK, (7, 8)),
            # Edge blocked -> SH-F only
            (make_game([(0, 0), (0, 1), (0, 2)], [(14, 14)]), BLACK, (0, 3)),
            # Split four -> only 1 completion point
            (make_game([(7, 4), (7, 5), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # White blocked on one side
            (make_game([(7, 4)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            # Only makes an open three
            (make_game([(7, 5), (7, 6)], [(0, 0)]), BLACK, (7, 7)),
        ]
        self._assert_shape_cases('SH-OF', pos, neg)

    def test_sh_f_four(self):
        pos = [
            (make_game([(7, 5), (7, 6), (7, 7)], [(7, 4)]), BLACK, (7, 8)),
            (make_game([(7, 4), (7, 5), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            (make_game([(0, 0), (0, 1), (0, 2)], [(14, 14)]), BLACK, (0, 3)),
            (make_game([(7, 4)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            (make_game([(0, 0)], [(5, 5), (6, 6), (8, 8)], WHITE), WHITE, (9, 9)),
        ]
        neg = [
            # Straight four has 2 continuations, not 1
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # Blocked on both ends
            (make_game([(7, 5), (7, 6), (7, 7)], [(7, 4), (7, 9)]), BLACK, (7, 8)),
            # Only open three
            (make_game([(7, 5), (7, 6)], [(0, 0)]), BLACK, (7, 7)),
            # Immediate 5
            (make_game([(7, 4), (7, 5), (7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # White straight four
            (make_game([(0, 0)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
        ]
        self._assert_shape_cases('SH-F', pos, neg)

    def test_sh_o3_open_and_split_three(self):
        pos = [
            (make_game([(7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # Split three
            (make_game([(7, 5), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # Diagonal open three
            (make_game([(6, 6), (7, 7)], [(0, 0)]), BLACK, (8, 8)),
            # White open three
            (make_game([(0, 0)], [(7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            # White split three
            (make_game([(0, 0)], [(5, 9), (7, 7)], WHITE), WHITE, (8, 6)),
        ]
        neg = [
            # Blocked closed three
            (make_game([(7, 6), (7, 7)], [(7, 5)]), BLACK, (7, 8)),
            # Edge closed three
            (make_game([(0, 0), (0, 1)], [(14, 14)]), BLACK, (0, 2)),
            # Only 2 stones
            (make_game([(7, 6)], [(0, 0)]), BLACK, (7, 7)),
            # White blocked closed three
            (make_game([(7, 5)], [(7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            # Pseudothree blocked by overline stones two cells beyond both ends
            (make_game([(7, 3), (7, 6), (7, 7), (7, 11)], [(0, 0)]), BLACK, (7, 8)),
        ]
        self._assert_shape_cases('SH-O3', pos, neg)

    def test_sh_p3_pseudothree(self):
        # 5 distinct handcrafted Black pseudothree cases (extension blocked by overline or 4-4)
        pos = [
            # Extending at (7,5) or (7,9) makes 5-completion an overline with (7,3) and (7,11)
            (make_game([(7, 3), (7, 6), (7, 7), (7, 11)], [(0, 0)]), BLACK, (7, 8)),
            # Shifted vertically
            (make_game([(3, 7), (6, 7), (7, 7), (11, 7)], [(0, 0)]), BLACK, (8, 7)),
            # Shifted diagonally
            (make_game([(3, 3), (6, 6), (7, 7), (11, 11)], [(0, 0)]), BLACK, (8, 8)),
            # Anti-diagonal overline-blocked three
            (make_game([(3, 11), (6, 8), (7, 7), (11, 3)], [(0, 0)]), BLACK, (8, 6)),
            # Split three (7,6),(7,7),_,(7,9): only extension (7,8) makes vertical 4-4 forbidden
            (make_game([(7, 6), (7, 7), (5, 8), (6, 8), (8, 8)], [(0, 0)]), BLACK, (7, 9)),
        ]
        neg = [
            # Genuine open three (Black)
            (make_game([(7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # Genuine split three (Black)
            (make_game([(7, 5), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # Same overline geometry for White -> White has NO overline forbidden rule!
            (make_game([(0, 0)], [(7, 3), (7, 6), (7, 7), (7, 11)], WHITE), WHITE, (7, 8)),
            # Ordinary blocked closed three (not freestyle open three)
            (make_game([(7, 6), (7, 7)], [(7, 5)]), BLACK, (7, 8)),
            # Just two stones
            (make_game([(7, 6)], [(0, 0)]), BLACK, (7, 7)),
        ]
        self._assert_shape_cases('SH-P3', pos, neg)

    def test_sh_c3_closed_three(self):
        pos = [
            (make_game([(7, 6), (7, 7)], [(7, 5)]), BLACK, (7, 8)),
            (make_game([(0, 0), (0, 1)], [(14, 14)]), BLACK, (0, 2)),
            (make_game([(5, 5), (6, 6)], [(4, 4)]), BLACK, (7, 7)),
            (make_game([(7, 5)], [(7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            (make_game([(5, 7)], [(6, 7), (8, 7)], WHITE), WHITE, (7, 7)),
        ]
        neg = [
            # Open three (not closed)
            (make_game([(7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # Dead three blocked on both ends
            (make_game([(7, 6), (7, 7)], [(7, 5), (7, 9)]), BLACK, (7, 8)),
            # Only two stones
            (make_game([(7, 6)], [(7, 5)]), BLACK, (7, 7)),
            # Four (already a four)
            (make_game([(7, 5), (7, 6), (7, 7)], [(7, 4)]), BLACK, (7, 8)),
            # White open three
            (make_game([(0, 0)], [(7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
        ]
        self._assert_shape_cases('SH-C3', pos, neg)

    def test_sh_43_four_three(self):
        pos = [
            # Black horizontal four (blocked at (7,3)) + vertical open three
            (make_game([(7, 4), (7, 5), (7, 6), (5, 7), (6, 7)], [(7, 3)]), BLACK, (7, 7)),
            # Black split four + diagonal open three
            (make_game([(7, 4), (7, 5), (7, 8), (6, 6), (8, 8)], [(0, 0)]), BLACK, (7, 7)),
            # Black vertical four + horizontal split three
            (make_game([(4, 7), (5, 7), (6, 7), (7, 5), (7, 8)], [(3, 7)]), BLACK, (7, 7)),
            # White horizontal four + vertical open three
            (make_game([(7, 3)], [(7, 4), (7, 5), (7, 6), (5, 7), (6, 7)], WHITE), WHITE, (7, 7)),
            # White diagonal four + horizontal open three
            (make_game([(3, 3)], [(4, 4), (5, 5), (6, 6), (7, 5), (7, 6)], WHITE), WHITE, (7, 7)),
        ]
        neg = [
            # Only a four
            (make_game([(7, 4), (7, 5), (7, 6)], [(7, 3)]), BLACK, (7, 7)),
            # Only an open three
            (make_game([(5, 7), (6, 7)], [(0, 0)]), BLACK, (7, 7)),
            # Four + closed three (blocked at (4,7))
            (make_game([(7, 4), (7, 5), (7, 6), (5, 7), (6, 7)], [(7, 3), (4, 7)]), BLACK, (7, 7)),
            # White four + closed three
            (make_game([(7, 3), (4, 7)], [(7, 4), (7, 5), (7, 6), (5, 7), (6, 7)], WHITE), WHITE, (7, 7)),
            # Black 4-4 forbidden (illegal)
            (make_game([(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], [(7, 3), (3, 7)]), BLACK, (7, 7)),
        ]
        self._assert_shape_cases('SH-43', pos, neg)

    def test_sh_fb_forbidden_and_rif93_boundaries(self):
        # RIF 9.3 recursive exception: double-three where one 3's straight-four extension is 4-4 forbidden,
        # so the intersection itself is LEGAL (not SH-FB)!
        # Horizontal 3: (7,6),(7,7) + move (7,8) -> valid open three.
        # Vertical pseudo-3: (6,8),(5,8) + move (7,8) -> overline blockers at (2,8) and (10,8) -> NOT a valid 3!
        rif93_legal = make_game(
            [(7, 6), (7, 7), (5, 8), (6, 8), (2, 8), (10, 8)],
            [(0, 0)],
        )
        self.assertIsNone(rules.forbidden_reason(rif93_legal.board, 7, 8))

        pos = [
            # Overline (6 in a row)
            (make_game([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], [(0, 0)]), BLACK, (7, 7)),
            # 4-4 double four
            (make_game([(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], [(7, 3), (3, 7)]), BLACK, (7, 7)),
            # 3-3 consecutive double three
            (make_game([(7, 5), (7, 6), (5, 7), (6, 7)], [(0, 0)]), BLACK, (7, 7)),
            # 3-3 with split three
            (make_game([(7, 4), (7, 6), (5, 7), (6, 7)], [(0, 0)]), BLACK, (7, 7)),
            # 3-3 diagonal + horizontal
            (make_game([(5, 5), (6, 6), (7, 5), (7, 6)], [(0, 0)]), BLACK, (7, 7)),
        ]
        neg = [
            # RIF 9.3 exception (pseudo-3 + real 3 -> legal!)
            (rif93_legal, BLACK, (7, 8)),
            # Exact 5 overrides 3-3/4-4 in RIF 9.2
            (make_game([(7, 3), (7, 4), (7, 5), (7, 6), (5, 7), (6, 7)], [(0, 0)]), BLACK, (7, 7)),
            # Legal 4-3
            (make_game([(7, 4), (7, 5), (7, 6), (5, 7), (6, 7)], [(7, 3)]), BLACK, (7, 7)),
            # White 3-3 is legal (no forbidden moves for White)
            (make_game([(0, 0)], [(7, 5), (7, 6), (5, 7), (6, 7)], WHITE), WHITE, (7, 7)),
            # White overline is legal
            (make_game([(0, 0)], [(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], WHITE), WHITE, (7, 7)),
        ]
        self._assert_shape_cases('SH-FB', pos, neg)


class AttackConceptsTest(unittest.TestCase):
    def _assert_attack_cases(self, cid: str, positives: list, negatives: list):
        self.assertGreaterEqual(len(positives), 5, f'{cid} needs >= 5 positives')
        self.assertGreaterEqual(len(negatives), 5, f'{cid} needs >= 5 negatives')
        for idx, (game, player, move) in enumerate(positives):
            st, _ = vc.detect_attacks(game, player, move)
            self.assertEqual(st[cid], 'DETECTED', f'{cid} pos #{idx} failed: move={move}, st={st}')
        for idx, (game, player, move) in enumerate(negatives):
            st, _ = vc.detect_attacks(game, player, move)
            self.assertEqual(st[cid], 'NOT_DETECTED', f'{cid} neg #{idx} failed: move={move}, st={st}')

    def test_at_vcf(self):
        # 2-step VCF: first four forces block, second move creates straight four
        pos = [
            # Straight four in 1 move (Black)
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # 2-four VCF (Black): (7,7) forces (7,8), then (6,7) makes vertical straight four
            (make_game([(7, 4), (7, 5), (7, 6), (4, 7), (5, 7)], [(7, 3)]), BLACK, (7, 7)),
            # White straight four
            (make_game([(0, 0)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            # White 2-four VCF
            (make_game([(7, 3)], [(7, 4), (7, 5), (7, 6), (4, 7), (5, 7)], WHITE), WHITE, (7, 7)),
            # White four whose only block is Black overline forbidden!
            (make_game([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], [(4, 7), (5, 7), (6, 7)], WHITE), WHITE, (3, 7)),
        ]
        neg = [
            # Simple dead four with no follow-up
            (make_game([(7, 5), (7, 6), (7, 7)], [(7, 4)]), BLACK, (7, 8)),
            # Quiet move (not a four)
            (make_game([(7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # White dead four
            (make_game([(7, 4)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            # Black four refuted by White immediate five
            (make_game([(7, 5), (7, 6), (7, 7)], [(7, 4), (2, 2), (2, 3), (2, 4), (2, 5)]), BLACK, (7, 8)),
            # Empty far move
            (make_game([(7, 7)], [(0, 0)]), BLACK, (10, 10)),
        ]
        self._assert_attack_cases('AT-VCF', pos, neg)

    def test_at_vct1(self):
        # Quiet move creating an unstoppable open three (or 4-3 / white 3-3) where every reply loses to VCF.
        # For a plain open three, defender can block one side — so use a move creating an open 3 + second threat
        # (e.g., Black quiet move making two crossing 3-potential? No, 3-3 is forbidden for Black!
        #  For Black, a quiet move making an open 3 whose two blocks BOTH allow a crossing straight four!)
        def black_vct1_board(dr=0, dc=0):
            # Black plays (7,7): creates horizontal open three (7,6),(7,7),(7,8) with blocks (7,5),(7,9)
            # AND vertical 3-in-a-row threat? No, (7,7) is quiet:
            # Put Black stones at (7,5),(7,6) -> (7,7) makes open 3 (blocks (7,4),(7,8), far (7,3),(7,9)).
            # Simpler & 100% clean: after Black plays (7,7), Black threatens 4-3 at (6,7) AND straight-four at (7,8)?
            # Wait: easiest Black VCT1 is a quiet move that creates a live open-3 (only 2-4 replies stop straight-four)
            # AND a crossing setup so every reply to the open-3 loses to VCF:
            # Suppose Black has (7,5),(7,6) and plays (7,7) -> open 3 on row 7 (defenses: (7,4),(7,8),(7,3),(7,9)).
            # Wait: even simpler! Black has (6,5),(6,6),(6,7) already? No, if opponent doesn't block (6,4)/(6,8) it's already VCF.
            # Black quiet move (7,7) completes a second threat:
            # Place Black at (7,5),(7,6) and (5,7),(4,7) — wait that's 3-3 forbidden!
            # Instead, place Black at (5,7),(6,7) blocked at (4,7) (closed three -> NOT open three, so NOT 3-3!)
            # plus (7,5),(7,6) (open three) -> (7,7) is legal! Still White blocking (7,8) stops row 7,
            # while col 7 only has 3 stones (5,7),(6,7),(7,7) blocked at (4,7) -> (8,7) is only a closed four unless
            # (8,7) connects to another line! Add Black (8,5),(8,6) (blocked at (8,4))? No, add (8,5),(8,6) open:
            # Then after (7,7), White must block row 7 {(7,3),(7,4),(7,8),(7,9)}, none of which is (8,7),
            # so Black plays (8,7) -> vertical 4 (forces (9,7)) + horizontal open 3 (8,5),(8,6),(8,7) -> 4-3 -> VCF!
            blacks = shift([(7, 5), (7, 6), (5, 7), (6, 7), (8, 5), (8, 6)], dr, dc)
            whites = shift([(4, 7), (0, 0)], dr, dc)
            return make_game(blacks, whites, BLACK), BLACK, (7 + dr, 7 + dc)

        pos = [
            black_vct1_board(0, 0),
            black_vct1_board(1, 0),
            black_vct1_board(0, 1),
            # White 3-3 (legal for White, quiet, every Black reply loses to straight four VCF!)
            (make_game([(0, 0)], [(7, 5), (7, 6), (5, 7), (6, 7)], WHITE), WHITE, (7, 7)),
            (make_game([(0, 0)], [(6, 5), (6, 6), (4, 7), (5, 7)], WHITE), WHITE, (6, 7)),
        ]
        neg = [
            # Plain single open three (defender blocks safely)
            (make_game([(7, 5), (7, 6)], [(0, 0)]), BLACK, (7, 7)),
            # A four is NOT a quiet VCT1 move
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # White single open three
            (make_game([(0, 0)], [(7, 5), (7, 6)], WHITE), WHITE, (7, 7)),
            # White four
            (make_game([(0, 0)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            # Quiet move with no threat
            (make_game([(7, 7)], [(0, 0)]), BLACK, (9, 9)),
        ]
        self._assert_attack_cases('AT-VCT1', pos, neg)

    def test_at_mise(self):
        # Quiet move creating a new immediate 4-3 focal point on next turn
        def mise_case(player, dr=0, dc=0):
            # After placing at (7,5), (7,7) becomes a 4-3: horizontal (7,4),(7,5),(7,6)+(7,7) (blocked at (7,3))
            # + vertical (5,7),(6,7)+(7,7). Before (7,5), (7,7) had only 2 stones on row 7 so was NOT 4-3.
            mine = shift([(7, 4), (7, 6), (5, 7), (6, 7)], dr, dc)
            opp = shift([(7, 3), (0, 0)], dr, dc)
            if player == BLACK:
                return make_game(mine, opp, BLACK), BLACK, (7 + dr, 5 + dc)
            return make_game(opp, mine, WHITE), WHITE, (7 + dr, 5 + dc)

        pos = [
            mise_case(BLACK, 0, 0),
            mise_case(BLACK, 1, 0),
            mise_case(BLACK, 0, 1),
            mise_case(WHITE, 0, 0),
            mise_case(WHITE, 1, 1),
        ]
        neg = [
            # Plain 2-stone move creating no 4-3 focal point
            (make_game([(7, 4)], [(0, 0)]), BLACK, (7, 5)),
            # A four itself is NOT a quiet mise-te
            (make_game([(7, 4), (7, 5), (7, 6)], [(7, 3)]), BLACK, (7, 7)),
            # Distant non-threatening move
            (make_game([(7, 4), (7, 6), (5, 7), (6, 7)], [(7, 3)]), BLACK, (12, 12)),
            # White plain 2-stone move
            (make_game([(0, 0)], [(7, 4)], WHITE), WHITE, (7, 5)),
            # White four
            (make_game([(7, 3)], [(7, 4), (7, 5), (7, 6)], WHITE), WHITE, (7, 7)),
        ]
        self._assert_attack_cases('AT-MISE', pos, neg)

    def test_at_vct2(self):
        # White plays a quiet move creating an open 3 + distant second 3-3 fork setup,
        # so it is NOT a depth-1 VCT1 (Black can block the open 3 and survive VCF),
        # yet after ANY Black reply, White has a VCT1 (3-3) win!
        def white_vct2_case(dr=0, dc=0):
            # White plays (7,7): creates row-7 open three (7,5),(7,6),(7,7).
            # Separately, White already has (11,10),(11,11) and (9,12),(10,12) — so (11,12) is a White 3-3 VCT1!
            # Since (11,12) is far from row-7 blocks {(7,3),(7,4),(7,8),(7,9)}, Black blocking row 7
            # cannot stop (11,12) VCT1, and Black blocking (11,12) loses to row-7 straight-four VCF!
            # Meanwhile White does NOT win at depth 0 (after Black blocks (7,8), White has no immediate VCF,
            # only the VCT1 at (11,12))!
            whites = shift([(7, 5), (7, 6), (11, 10), (11, 11), (9, 12), (10, 12)], dr, dc)
            blacks = shift([(0, 0)], dr, dc)
            return make_game(blacks, whites, WHITE), WHITE, (7 + dr, 7 + dc)

        def black_vct2_case(dr=0, dc=0):
            # Black plays (3,5): creates open three (3,3),(3,4),(3,5).
            # Far away, Black has a VCT1 setup at (10,10): (10,8),(10,9), (8,10),(9,10) blocked at (7,10),
            # and (11,8),(11,9), with White (12,7) blocking the accidental anti-diagonal VCF.
            blacks = shift([(3, 3), (3, 4), (10, 8), (10, 9), (8, 10), (9, 10), (11, 8), (11, 9)], dr, dc)
            whites = shift([(7, 10), (12, 7), (0, 14)], dr, dc)
            return make_game(blacks, whites, BLACK), BLACK, (3 + dr, 5 + dc)

        pos = [
            white_vct2_case(0, 0),
            white_vct2_case(0, -1),
            white_vct2_case(-1, 0),
            black_vct2_case(0, 0),
            black_vct2_case(1, 0),
        ]
        neg = [
            # Already a VCT1 (White 3-3) -> AT-VCT1, NOT AT-VCT2
            (make_game([(0, 0)], [(7, 5), (7, 6), (5, 7), (6, 7)], WHITE), WHITE, (7, 7)),
            # Plain open three with no second threat
            (make_game([(7, 5), (7, 6)], [(0, 0)]), BLACK, (7, 7)),
            # White plain open three
            (make_game([(0, 0)], [(7, 5), (7, 6)], WHITE), WHITE, (7, 7)),
            # A four (not quiet)
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # Quiet non-threat
            (make_game([(7, 7)], [(0, 0)]), BLACK, (10, 10)),
        ]
        self._assert_attack_cases('AT-VCT2', pos, neg)

    def test_at_nobi(self):
        # Classic 四ノビ: Player has a straight four if they play the open end,
        # OR plays a premature blocked four on the other line that hands opponent a block killing the win!
        # Concrete 100% clean setup:
        # Player has (7,5),(7,6),(7,7) — playing (7,8) or (7,4) is an instant straight-four VCF win!
        # Also player has a blocked three (4,8),(5,8),(6,8) blocked at (3,8).
        # If player prematurely plays the four at (6,8)? Wait: (4,8),(5,8),(6,8) + playing (9,8) is not a four;
        # put (4,8),(5,8),(6,8) (3 stones) and (3,8) opp block -> playing (7,8) makes 4? No, (7,8) is the straight four!
        # Put (5,8),(6,8),(9,8) (3 stones) with (4,8) opp block -> playing (8,8) makes a jump-four (5,8)(6,8)_(8,8)(9,8)
        # whose ONLY forced block is (7,8)! Blocking (7,8) kills the horizontal (7,5)(7,6)(7,7) straight four!
        # Also block (7,3) with opponent stone so (7,4) is only a closed four, leaving NO win after (7,8) is taken!
        def nobi_case(player, dr=0, dc=0):
            # Before (8,9): player plays (7,8) -> legal straight four (7,5),(7,6),(7,7),(7,8) with wins at (7,4)&(7,9).
            # If player prematurely plays the jump-four (8,9) on col 9 ((8,9),(9,9),(10,9),(11,9) blocked at (12,9)),
            # opponent is forced to block at (7,9), killing the row-7 straight four and leaving NO <=depth-1 win!
            mine = shift([(7, 5), (7, 6), (7, 7), (9, 9), (10, 9), (11, 9)], dr, dc)
            opp = shift([(7, 3), (12, 9), (8, 8)], dr, dc)
            if player == BLACK:
                return make_game(mine, opp, BLACK), BLACK, (8 + dr, 9 + dc)
            return make_game(opp, mine, WHITE), WHITE, (8 + dr, 9 + dc)

        pos = [
            nobi_case(BLACK, 0, 0),
            nobi_case(BLACK, 1, 0),
            nobi_case(BLACK, 0, 1),
            nobi_case(WHITE, 0, 0),
            nobi_case(WHITE, 1, 1),
        ]
        neg = [
            # Winning four (straight four) does NOT erase win
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)]), BLACK, (7, 8)),
            # Dead four when there was NO win beforehand
            (make_game([(7, 5), (7, 6), (7, 7)], [(7, 4)]), BLACK, (7, 8)),
            # Quiet move (not a four)
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)]), BLACK, (12, 12)),
            # White winning four
            (make_game([(0, 0)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
            # White dead four with no prior win
            (make_game([(7, 4)], [(7, 5), (7, 6), (7, 7)], WHITE), WHITE, (7, 8)),
        ]
        self._assert_attack_cases('AT-NOBI', pos, neg)

    def test_unresolved_never_treated_as_safe(self):
        # Tight budget (node_budget=1) must return UNRESOLVED on non-trivial VCT1 check, never NOT_DETECTED!
        g = make_game([(7, 5), (7, 6), (5, 7), (6, 7), (8, 5), (8, 6)], [(4, 7), (0, 0)], BLACK)
        tight = {'node_limit': 1, 'call_limit': 1, 'node_budget': 1}
        res = vc.detect_concepts(g, BLACK, (7, 7), budget=tight)
        self.assertIn('AT-VCT1', res['unresolved'])
        self.assertEqual(res['status']['AT-VCT1'], 'UNRESOLVED')


class ForbiddenTacticsTest(unittest.TestCase):
    def _assert_ft_cases(self, cid: str, positives: list, negatives: list):
        self.assertGreaterEqual(len(positives), 5, f'{cid} needs >= 5 positives')
        self.assertGreaterEqual(len(negatives), 5, f'{cid} needs >= 5 negatives')
        for idx, (game, player, move) in enumerate(positives):
            st, _ = vc.detect_forbidden_tactics(game, player, move)
            self.assertEqual(st[cid], 'DETECTED', f'{cid} pos #{idx} failed: move={move}, st={st}')
        for idx, (game, player, move) in enumerate(negatives):
            st, _ = vc.detect_forbidden_tactics(game, player, move)
            self.assertEqual(st[cid], 'NOT_DETECTED', f'{cid} neg #{idx} failed: move={move}, st={st}')

    def test_ft1_basic_forbidden_trap(self):
        pos = [
            # White four forcing Black onto 6-in-a-row overline at (7,7)
            (make_game([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], [(4, 7), (5, 7), (6, 7)], WHITE), WHITE, (3, 7)),
            # White four forcing Black onto 3-3 at (7,7) (White diagonal four blocked at (12,12) does not touch col 7)
            (make_game([(7, 5), (7, 6), (5, 7), (6, 7), (12, 12)], [(8, 8), (9, 9), (10, 10)], WHITE), WHITE, (11, 11)),
            # White four forcing Black onto 4-4 at (7,7)
            (make_game([(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], [(7, 3), (3, 7), (8, 8), (9, 9), (10, 10)], WHITE), WHITE, (11, 11)),
            # White open three whose extension (7,7) is Black overline
            (make_game([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], [(5, 7), (6, 7)], WHITE), WHITE, (4, 7)),
            # White jump four forcing Black onto 3-3 at (7,7)
            (make_game([(7, 5), (7, 6), (5, 7), (6, 7)], [(8, 8), (9, 9), (6, 6)], WHITE), WHITE, (10, 10)),
        ]
        neg = [
            # White four with legal block
            (make_game([(0, 0)], [(4, 7), (5, 7), (6, 7)], WHITE), WHITE, (3, 7)),
            # Black moving (FT-* is White only)
            (make_game([(7, 4), (7, 5), (7, 6)], [(4, 7), (5, 7), (6, 7)], BLACK), BLACK, (3, 7)),
            # White non-forcing move
            (make_game([(7, 5), (7, 6), (5, 7), (6, 7)], [(0, 0)], WHITE), WHITE, (12, 12)),
            # White four where Black has counter-five win!
            (make_game([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9), (1, 1), (1, 2), (1, 3), (1, 4)], [(4, 7), (5, 7), (6, 7)], WHITE), WHITE, (3, 7)),
            # White open three with no forbidden extension
            (make_game([(0, 0)], [(5, 7), (6, 7)], WHITE), WHITE, (4, 7)),
        ]
        self._assert_ft_cases('FT-1', pos, neg)

    def test_ft2_double_forbidden_trap(self):
        # White creates straight four (or open three) whose BOTH ends are Black forbidden points!
        def ft2_case(dr=0, dc=0):
            # White plays (7,6) creating straight four (7,4),(7,5),(7,6),(7,7): completions (7,3) & (7,8).
            # Make (7,3) Black 3-3 and (7,8) Black 3-3!
            blacks = shift([
                (5, 3), (6, 3), (8, 2), (9, 1),  # 3-3 at (7,3)
                (5, 8), (6, 8), (8, 9), (9, 10),  # 3-3 at (7,8)
            ], dr, dc)
            whites = shift([(7, 4), (7, 5), (7, 7)], dr, dc)
            return make_game(blacks, whites, WHITE), WHITE, (7 + dr, 6 + dc)

        pos = [
            ft2_case(0, 0),
            ft2_case(1, 0),
            ft2_case(-1, 0),
            ft2_case(0, 1),
            ft2_case(0, 2),
        ]
        neg = [
            # Only 1 forbidden defense point (FT-1, not FT-2)
            (make_game([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], [(4, 7), (5, 7), (6, 7)], WHITE), WHITE, (3, 7)),
            # Zero forbidden defense points
            (make_game([(0, 0)], [(7, 4), (7, 5), (7, 7)], WHITE), WHITE, (7, 6)),
            # Black moving
            (make_game([(5, 3), (6, 3)], [(7, 4), (7, 5)], BLACK), BLACK, (7, 6)),
            # White quiet move with no threat
            (make_game([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], [(0, 0)], WHITE), WHITE, (12, 12)),
            # White four with Black immediate 5 refutation
            (make_game([(5, 3), (6, 3), (8, 2), (9, 1), (5, 8), (6, 8), (8, 9), (9, 10), (0, 0), (0, 1), (0, 2), (0, 3)],
                       [(7, 4), (7, 5), (7, 7)], WHITE), WHITE, (7, 6)),
        ]
        self._assert_ft_cases('FT-2', pos, neg)

    def test_ft3_kill_and_forbidden(self):
        # White plays (7,7): creates horizontal four (7,4),(7,5),(7,6),(7,7) with legal block (7,8)
        # AND vertical four (8,7),(9,7),(10,7),(7,7) whose block (11,7) is Black overline!
        def ft3_case(dr=0, dc=0):
            blacks = shift([
                (7, 3),  # blocks left of White horizontal four -> only legal block (7,8)
                (11, 4), (11, 5), (11, 6), (11, 8), (11, 9),  # makes (11,7) Black overline!
                (6, 7),  # blocks top of White vertical four -> only block is (11,7)
            ], dr, dc)
            whites = shift([(7, 4), (7, 5), (7, 6), (8, 7), (9, 7), (10, 7)], dr, dc)
            return make_game(blacks, whites, WHITE), WHITE, (7 + dr, 7 + dc)

        pos = [
            ft3_case(0, 0),
            ft3_case(1, 0),
            ft3_case(-1, 0),
            ft3_case(0, 1),
            ft3_case(0, -1),
        ]
        neg = [
            # Single forbidden four only (no second normal threat)
            (make_game([(7, 4), (7, 5), (7, 6), (7, 8), (7, 9)], [(4, 7), (5, 7), (6, 7)], WHITE), WHITE, (3, 7)),
            # Ordinary White 4-4 with NO forbidden blocks
            (make_game([(7, 3), (3, 7)], [(7, 4), (7, 5), (7, 6), (4, 7), (5, 7), (6, 7)], WHITE), WHITE, (7, 7)),
            # Black moving
            (make_game([(7, 4), (7, 5), (7, 6)], [(7, 3)], BLACK), BLACK, (7, 7)),
            # White non-forcing move
            (make_game([(11, 4), (11, 5), (11, 6), (11, 8), (11, 9)], [(0, 0)], WHITE), WHITE, (1, 1)),
            # White single open three
            (make_game([(0, 0)], [(7, 5), (7, 6)], WHITE), WHITE, (7, 7)),
        ]
        self._assert_ft_cases('FT-3', pos, neg)

    def test_ft_def_forbidden_defuse(self):
        # Black has an open three (7,5),(7,6),(7,7) with extension (7,8) and a crossing closed/broken line;
        # Actually, can White placing a White stone TURN an empty point into a Black forbidden point?!
        # YES!! Classic Renju RIF 9.3 geometry:
        # Before White moves: (7,8) was a Black 4-3 (so LEGAL!) OR had 1 blocked three? Wait:
        # Placing a WHITE stone can turn a Black 5-in-a-row override into non-5? No, even cleaner:
        # Suppose before White moves, Black has a 3-3 at (7,8) that was LEGAL under RIF 9.3? Wait: blocking an axis
        # removes a 3 rather than creating one. What turns a LEGAL Black move into a FORBIDDEN Black move?
        # CASE 1: Before White moves, (7,8) was a LEGAL Black 5-in-a-row? No, that's winning.
        # CASE 2: Before White moves, (7,8) would create a 3 on axis A (horizontal) AND a 3 on axis B (vertical),
        # EXCEPT axis B's extension (5,8) was forbidden by an OVERLINE stone at (1,8)? No, White stone removes overline!
        # WAIT A SECOND! YES!!
        # Before White moves at (1,8)? No, (1,8) has a Black stone already; White plays at (3,8) to BLOCK an overline?
        # No! Before White moves, Black's vertical extension (5,8) created a 3-3 (or 4-4) with another line, so axis B
        # was a PSEUDOTHREE -> (7,8) was a LEGAL fake-3-3! Then White blocks that third line -> (5,8) stops being
        # forbidden -> axis B BECOMES A REAL OPEN THREE -> (7,8) BECOMES A FORBIDDEN 3-3!!
        # Let's verify that! That is literally a famous Renju RIF 9.3 "해금/造禁" mechanism!
        def ft_def_case(dr=0, dc=0):
            # Black has a live horizontal open three (7,5),(7,6),(7,7) with extension p=(7,8).
            # Black also has vertical (4,8),(5,8) blocked at (3,8), so p=(7,8) is currently LEGAL (only horizontal 4).
            # White plays forcing four at (6,11) completing (6,9),(6,10),(6,11),(6,12) (blocked at (6,13)),
            # forcing Black to block at b=(6,8)! Once Black is forced to place at (6,8), Black now has vertical
            # (4,8),(5,8),(6,8), so p=(7,8) becomes a 4-4 FORBIDDEN point for Black!
            blacks = shift([(7, 5), (7, 6), (7, 7), (4, 8), (5, 8), (6, 13)], dr, dc)
            whites = shift([(3, 8), (6, 9), (6, 10), (6, 12)], dr, dc)
            return make_game(blacks, whites, WHITE), WHITE, (6 + dr, 11 + dc)

        pos = [
            ft_def_case(0, 0),
            ft_def_case(1, 0),
            ft_def_case(2, 0),
            ft_def_case(-1, 0),
            ft_def_case(0, -1),
        ]
        # Verify pre/post 4-4 defuse property explicitly on base case!
        g0, _, m0 = pos[0]
        self.assertIsNone(rules.forbidden_reason(g0.board, 7, 8))
        g0_after = vc._clone_game(g0, WHITE)
        g0_after.play(*m0)
        g0_after.play(6, 8)  # Black's forced reply to White's four
        self.assertIsNotNone(rules.forbidden_reason(g0_after.board, 7, 8))

        neg = [
            # White blocks directly at (7,8) (occupies target, not defusing by making it forbidden)
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 8)),
            # White plays an irrelevant distant move
            (g0, WHITE, (14, 14)),
            # Black moving
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], BLACK), BLACK, (14, 14)),
            # No Black open-3 or 4-3 present
            (make_game([(7, 5), (7, 6)], [(0, 0)], WHITE), WHITE, (10, 10)),
            # White ordinary block on row 7 at (7,4)
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 4)),
        ]
        self._assert_ft_cases('FT-DEF', pos, neg)


class DefenceConceptsTest(unittest.TestCase):
    def _assert_df_cases(self, cid: str, positives: list, negatives: list):
        self.assertGreaterEqual(len(positives), 5, f'{cid} needs >= 5 positives')
        self.assertGreaterEqual(len(negatives), 5, f'{cid} needs >= 5 negatives')
        for idx, (game, player, move) in enumerate(positives):
            st, _ = vc.detect_defenses(game, player, move)
            self.assertEqual(st[cid], 'DETECTED', f'{cid} pos #{idx} failed: move={move}, st={st}')
        for idx, (game, player, move) in enumerate(negatives):
            st, _ = vc.detect_defenses(game, player, move)
            self.assertEqual(st[cid], 'NOT_DETECTED', f'{cid} neg #{idx} failed: move={move}, st={st}')

    def test_df_end(self):
        pos = [
            # White blocks Black open three endpoint
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 8)),
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 4)),
            # White blocks Black four endpoint
            (make_game([(7, 5), (7, 6), (7, 7), (7, 8)], [(7, 4)], WHITE), WHITE, (7, 9)),
            # Black blocks White open three endpoint
            (make_game([(0, 0)], [(7, 5), (7, 6), (7, 7)], BLACK), BLACK, (7, 8)),
            # Black blocks White diagonal four endpoint
            (make_game([(4, 4)], [(5, 5), (6, 6), (7, 7), (8, 8)], BLACK), BLACK, (9, 9)),
        ]
        neg = [
            # Internal gap of split three (DF-GAP, not DF-END)
            (make_game([(7, 5), (7, 6), (7, 8)], [(0, 0)], WHITE), WHITE, (7, 7)),
            # Far stop (DF-FAR, not DF-END)
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 9)),
            # No opponent threat
            (make_game([(7, 5), (7, 6)], [(0, 0)], WHITE), WHITE, (7, 7)),
            # Irrelevant distant move
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (12, 12)),
            # Black blocks internal gap of White split four
            (make_game([(0, 0)], [(7, 4), (7, 5), (7, 7), (7, 8)], BLACK), BLACK, (7, 6)),
        ]
        self._assert_df_cases('DF-END', pos, neg)

    def test_df_gap(self):
        pos = [
            # White blocks Black split three gap
            (make_game([(7, 5), (7, 6), (7, 8)], [(0, 0)], WHITE), WHITE, (7, 7)),
            # White blocks Black jump four gap
            (make_game([(7, 4), (7, 5), (7, 7), (7, 8)], [(0, 0)], WHITE), WHITE, (7, 6)),
            # White blocks Black vertical split three gap
            (make_game([(5, 7), (7, 7), (8, 7)], [(0, 0)], WHITE), WHITE, (6, 7)),
            # Black blocks White split three gap
            (make_game([(0, 0)], [(7, 5), (7, 6), (7, 8)], BLACK), BLACK, (7, 7)),
            # Black blocks White diagonal jump four gap
            (make_game([(0, 0)], [(4, 4), (5, 5), (7, 7), (8, 8)], BLACK), BLACK, (6, 6)),
        ]
        neg = [
            # Outer endpoint of split three (DF-END, not DF-GAP)
            (make_game([(7, 5), (7, 6), (7, 8)], [(0, 0)], WHITE), WHITE, (7, 4)),
            (make_game([(7, 5), (7, 6), (7, 8)], [(0, 0)], WHITE), WHITE, (7, 9)),
            # Consecutive three endpoint
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 8)),
            # No opponent threat
            (make_game([(7, 5), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 6)),
            # Distant move
            (make_game([(0, 0)], [(7, 5), (7, 6), (7, 8)], BLACK), BLACK, (12, 12)),
        ]
        self._assert_df_cases('DF-GAP', pos, neg)

    def test_df_far_natsudome(self):
        pos = [
            # White far-stops Black horizontal consecutive open three
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 9)),
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 3)),
            # White far-stops Black vertical open three
            (make_game([(5, 7), (6, 7), (7, 7)], [(0, 0)], WHITE), WHITE, (9, 7)),
            # Black far-stops White diagonal open three
            (make_game([(0, 0)], [(5, 5), (6, 6), (7, 7)], BLACK), BLACK, (9, 9)),
            (make_game([(0, 0)], [(5, 5), (6, 6), (7, 7)], BLACK), BLACK, (3, 3)),
        ]
        neg = [
            # Immediate endpoint (DF-END, not DF-FAR)
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 8)),
            # Distance 3 away (too far)
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 10)),
            # Split three (not consecutive three)
            (make_game([(7, 5), (7, 6), (7, 8)], [(0, 0)], WHITE), WHITE, (7, 10)),
            # No opponent threat
            (make_game([(7, 5), (7, 6)], [(0, 0)], WHITE), WHITE, (7, 8)),
            # Off-axis move
            (make_game([(0, 0)], [(5, 5), (6, 6), (7, 7)], BLACK), BLACK, (5, 9)),
        ]
        self._assert_df_cases('DF-FAR', pos, neg)

    def test_df_cf_counter_four(self):
        pos = [
            # White plays counter-four against Black open three
            (make_game([(7, 5), (7, 6), (7, 7)], [(3, 4), (3, 5), (3, 6)], WHITE), WHITE, (3, 7)),
            (make_game([(7, 5), (7, 6), (7, 7)], [(3, 4), (3, 5), (3, 7)], WHITE), WHITE, (3, 8)),
            # Black plays counter-four against White open three
            (make_game([(3, 4), (3, 5), (3, 6)], [(7, 5), (7, 6), (7, 7)], BLACK), BLACK, (3, 7)),
            (make_game([(3, 4), (3, 5), (3, 7)], [(7, 5), (7, 6), (7, 7)], BLACK), BLACK, (3, 8)),
            # Black plays blocked counter-four against White open three
            (make_game([(3, 4), (3, 5), (3, 6)], [(3, 3), (7, 5), (7, 6), (7, 7)], BLACK), BLACK, (3, 7)),
        ]
        neg = [
            # Passive endpoint block (not a four)
            (make_game([(7, 5), (7, 6), (7, 7)], [(3, 4), (3, 5)], WHITE), WHITE, (7, 8)),
            # Opponent already has a four (immediate five beats our counter-four)
            (make_game([(7, 5), (7, 6), (7, 7), (7, 8)], [(7, 4), (3, 4), (3, 5), (3, 6)], WHITE), WHITE, (3, 7)),
            # No opponent threat
            (make_game([(7, 5), (7, 6)], [(3, 4), (3, 5), (3, 6)], WHITE), WHITE, (3, 7)),
            # Black passive block
            (make_game([(3, 4), (3, 5)], [(7, 5), (7, 6), (7, 7)], BLACK), BLACK, (7, 8)),
            # Black four against White immediate 5
            (make_game([(7, 4), (3, 4), (3, 5), (3, 6)], [(7, 5), (7, 6), (7, 7), (7, 8)], BLACK), BLACK, (3, 7)),
        ]
        self._assert_df_cases('DF-CF', pos, neg)

    def test_df_cvcf_counter_vcf(self):
        pos = [
            # White counter straight-four VCF against Black open three
            (make_game([(7, 5), (7, 6), (7, 7)], [(3, 4), (3, 5), (3, 6)], WHITE), WHITE, (3, 7)),
            # White 2-step counter-VCF against Black open three
            (make_game([(11, 5), (11, 6), (11, 7), (7, 3)], [(7, 4), (7, 5), (7, 6), (4, 7), (5, 7)], WHITE), WHITE, (7, 7)),
            # Black counter straight-four VCF against White open three
            (make_game([(3, 4), (3, 5), (3, 6)], [(7, 5), (7, 6), (7, 7)], BLACK), BLACK, (3, 7)),
            # Black 2-step counter-VCF against White open three
            (make_game([(7, 4), (7, 5), (7, 6), (4, 7), (5, 7)], [(11, 5), (11, 6), (11, 7), (7, 3)], BLACK), BLACK, (7, 7)),
            # White counter straight-four VCF against Black vertical open three
            (make_game([(5, 11), (6, 11), (7, 11)], [(3, 4), (3, 5), (3, 6)], WHITE), WHITE, (3, 7)),
        ]
        neg = [
            # Dead counter-four (no VCF win)
            (make_game([(7, 5), (7, 6), (7, 7), (3, 3)], [(3, 4), (3, 5), (3, 6)], WHITE), WHITE, (3, 7)),
            # Passive block
            (make_game([(7, 5), (7, 6), (7, 7)], [(3, 4), (3, 5)], WHITE), WHITE, (7, 8)),
            # No opponent threat
            (make_game([(7, 5), (7, 6)], [(3, 4), (3, 5), (3, 6)], WHITE), WHITE, (3, 7)),
            # Opponent has immediate five
            (make_game([(7, 5), (7, 6), (7, 7), (7, 8)], [(7, 4), (3, 4), (3, 5), (3, 6)], WHITE), WHITE, (3, 7)),
            # Black dead counter-four
            (make_game([(3, 4), (3, 5), (3, 6)], [(3, 3), (7, 5), (7, 6), (7, 7)], BLACK), BLACK, (3, 7)),
        ]
        self._assert_df_cases('DF-CVCF', pos, neg)

    def test_df_fd_forbidden_defuse_defence(self):
        def df_fd_case(dr=0, dc=0):
            blacks = shift([(7, 5), (7, 6), (7, 7), (4, 8), (5, 8), (6, 13)], dr, dc)
            whites = shift([(3, 8), (6, 9), (6, 10), (6, 12)], dr, dc)
            return make_game(blacks, whites, WHITE), WHITE, (6 + dr, 11 + dc)

        pos = [
            df_fd_case(0, 0),
            df_fd_case(1, 0),
            df_fd_case(2, 0),
            df_fd_case(-1, 0),
            df_fd_case(0, -1),
        ]
        g0, _, _ = pos[0]
        neg = [
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 8)),
            (g0, WHITE, (14, 14)),
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], BLACK), BLACK, (14, 14)),
            (make_game([(7, 5), (7, 6)], [(0, 0)], WHITE), WHITE, (10, 10)),
            (make_game([(7, 5), (7, 6), (7, 7)], [(0, 0)], WHITE), WHITE, (7, 4)),
        ]
        self._assert_df_cases('DF-FD', pos, neg)


class CriticalMistakeTaggingTest(unittest.TestCase):
    # Black to move; White has an open three on row 3 and wins by a straight four at (3, 8) after Black's mistake.
    MOVES = [(7, 7), (3, 5), (10, 10), (3, 6), (10, 12), (3, 7)]

    def test_parse_witness_truth_and_threats_forms(self):
        truth = vc.parse_witness(['vcf', [7, 8]], [[7, 8], [7, 4], [6, 8]])
        self.assertEqual((truth['kind'], truth['first_move'], truth['vcf_length']), ('vcf', (7, 8), 2))
        point_only = vc.parse_witness(['vcf', [7, 8]])
        self.assertEqual((point_only['first_move'], point_only['vcf_length']), ((7, 8), None))
        threats_form = vc.parse_witness(('vcf', [(7, 8), (7, 4)]))
        self.assertEqual((threats_form['first_move'], threats_form['vcf_length']), ((7, 8), 1))
        self.assertEqual(vc.parse_witness(['threat', [4, 7]])['first_move'], (4, 7))
        for bad in (None, [], ['vcf'], ['vcf', 7], ['vcf', [7]], [3, [7, 8]]):
            self.assertIsNone(vc.parse_witness(bad))

    def test_truth_vcf_witness_tags_the_refuting_move(self):
        # The truth solver gives only the first move; before the fix it was dropped for VCF witnesses.
        tags = vc.tag_critical_mistake(self.MOVES, BLACK, (0, 0), [(3, 8)], ['vcf', [3, 8]],
                                       witness_line=[[3, 8], [3, 4]])
        self.assertIn('AT-VCF', tags['refutation_concepts'])
        self.assertEqual(tags['refutation_from_truth'], [])  # the detector saw it at the refuting move
        self.assertEqual(tags['refutation_witness'], {'kind': 'vcf', 'first_move': [3, 8], 'vcf_length': 1})
        # The analysis.threats form gives the same refutation tags.
        legacy = vc.tag_critical_mistake(self.MOVES, BLACK, (0, 0), [(3, 8)], ('vcf', [(3, 8), (3, 4)]))
        self.assertEqual(legacy['refutation_concepts'], tags['refutation_concepts'])

    def test_truth_vcf_is_kept_when_the_detector_misses_it(self):
        # A proven truth VCF whose first move the detector does not see as a VCF is still tagged, and marked.
        tags = vc.tag_critical_mistake(self.MOVES, BLACK, (0, 0), [(3, 8)], ['vcf', [0, 2]])
        self.assertIn('AT-VCF', tags['refutation_concepts'])
        self.assertEqual(tags['refutation_from_truth'], ['AT-VCF'])
        self.assertNotIn('AT-VCF', tags['refutation_unresolved'])

    def test_position_level_witness_shortcut_length(self):
        game = make_game([(0, 0), (14, 14)], [(5, 5)], WHITE)
        st, ev = vc.detect_attacks(game, WHITE, None, witness=['vcf', [7, 8]])
        self.assertEqual(st['AT-VCF'], 'DETECTED')
        self.assertEqual(ev['AT-VCF'], {'source': 'witness', 'first_move': [7, 8], 'length': None})
        st2, ev2 = vc.detect_attacks(game, WHITE, None, witness=('vcf', [(7, 8), (7, 4), (6, 8)]))
        self.assertEqual(ev2['AT-VCF']['length'], 2)


if __name__ == '__main__':
    unittest.main()
