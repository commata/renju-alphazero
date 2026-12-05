"""CPU-only unit tests for scripts/v9_observe.py (V9-OBSERVE-1)."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h7r_p1 as p1
import v9_observe as vo


def _fake_loss(oid: str, idx: int, color: str = 'black', bundle: str = 'S400-A') -> dict:
    return {
        'bundle': bundle,
        'game_key': f'{bundle}::g{idx}_{oid}_{color}',
        'raw_key': f'g{idx}',
        'arm': 'arm',
        'cycle': 1 + (idx % 3),
        'suite': 'O1-dev-e',
        'pair': idx,
        'opening_id': oid,
        'seed': 1000 + idx,
        'tested_color': color,
        'loser_side': 'tested',
        'loser_color': color,
        'factor': 8 if '400' in bundle else 1,
        'model_name': 'V1',
        'policy_path': 'p.pt',
        'value_path': 'v.pt',
        'model_identity': {},
        'opening_len': 5,
        'moves': [[7, 7], [7, 8], [8, 7], [8, 8], [6, 7], [6, 8], [5, 7]],
        'winner': -1 if color == 'black' else 1,
    }


_TREE_DIAG = {
    'v8_route': 'tree', 'v8_root_visits': [[[5, 7], 400, 0.1]],
    'v8_vct_checked': [], 'v8_root_checked': [], 'v8_vct2_checked': [],
}


def _replay_row(item: dict, first_mismatch_ply=None, diag_at: dict | None = None) -> dict:
    """A replay row as ``replay_game_record`` writes it: every loser ply after the opening, matched before the first
    mismatch."""
    parity = 0 if item['loser_color'] == 'black' else 1
    plies = [i + 1 for i in range(item['opening_len'], len(item['moves'])) if i % 2 == parity]
    rows = {}
    for ply in plies:
        matched = first_mismatch_ply is None or ply < first_mismatch_ply
        rows[str(ply)] = {'matched': matched, 'diagnostics': (diag_at or {}).get(ply, _TREE_DIAG)}
    return {'game_key': item['game_key'], 'whole_game_reproduced': first_mismatch_ply is None,
            'first_mismatch_ply': first_mismatch_ply, 'first_loser_ply': plies[0], 'last_loser_ply': plies[-1],
            'plies': rows}


class SamplingAndPilotTest(unittest.TestCase):
    def test_unique_opening_dedup_and_color_balance(self):
        # 20 unique openings repeated 3 times each across cycles, both colors available
        losses = []
        k = 0
        for i in range(20):
            oid = f'open_{i:03d}'
            for _ in range(3):
                losses.append(_fake_loss(oid, k, 'black'))
                k += 1
                losses.append(_fake_loss(oid, k, 'white'))
                k += 1
        s1 = vo.sample_unique_opening_losses(losses, 16, seed=20261261)
        s2 = vo.sample_unique_opening_losses(losses, 16, seed=20261261)
        self.assertEqual(s1, s2)  # deterministic
        self.assertEqual(len(s1), 16)
        self.assertEqual(len({x['opening_id'] for x in s1}), 16)  # unique opening_id
        b_cnt = sum(1 for x in s1 if x['loser_color'] == 'black')
        w_cnt = sum(1 for x in s1 if x['loser_color'] == 'white')
        self.assertEqual((b_cnt, w_cnt), (8, 8))

    def test_pilot_reduction_rule(self):
        keep = vo.apply_pilot_reduction(pilot_cpu_seconds=100.0, pilot_gpu_seconds=100.0, pilot_n=20)
        self.assertFalse(keep['reduced'])
        self.assertEqual(keep['selected_count'], 300)

        red_cpu = vo.apply_pilot_reduction(pilot_cpu_seconds=15000.0, pilot_gpu_seconds=100.0, pilot_n=20)
        self.assertTrue(red_cpu['reduced'])
        self.assertEqual(red_cpu['selected_count'], 150)

        red_gpu = vo.apply_pilot_reduction(pilot_cpu_seconds=100.0, pilot_gpu_seconds=2500.0, pilot_n=20)
        self.assertTrue(red_gpu['reduced'])
        self.assertEqual(red_gpu['selected_count'], 150)


class TwoStageObservationAndNoBacktrackTest(unittest.TestCase):
    def _item(self):
        return _fake_loss('oid_1', 1, 'black')

    def test_two_stage_alternatives_unknown_and_classification(self):
        item = self._item()
        # Tail has ply 7 only (ply 5 is opening).
        # Stage 1: (5,8) SAFE, (5,9) SAFE, (5,6) UNKNOWN_D1, everything else LOST_D0.
        # Stage 2: (5,8) NOT_FOUND (-> A), (5,9) PROVEN_WIN (filtered out by depth-2 check!).
        def fake_truth(moves, budget):
            if len(moves) == 7 and tuple(moves[-1]) == (5, 7):
                return {'class': 'PROVEN_WIN', 'grade': 'WIN_VCT2_ONLY', 'witness': ['threat', [4, 7]], 'witness_line': None}
            if len(moves) == 7 and tuple(moves[-1]) == (5, 8):
                return {'class': 'NOT_FOUND', 'grade': None, 'witness': None, 'witness_line': None}
            if len(moves) == 7 and tuple(moves[-1]) == (5, 9):
                return {'class': 'PROVEN_WIN', 'grade': 'WIN_VCT2_ONLY', 'witness': ['threat', [4, 9]], 'witness_line': None}
            return {'class': 'NOT_FOUND', 'grade': None, 'witness': None, 'witness_line': None}

        def fake_d1(before, alt, budget):
            if alt in ((5, 8), (5, 9)):
                return 'SAFE'
            if alt == (5, 6):
                return 'UNKNOWN_D1'
            return 'LOST_D0'

        replay_row = _replay_row(item, diag_at={7: {
            'v8_route': 'tree',
            'v8_root_visits': [[[5, 7], 300, 0.2], [[5, 9], 100, 0.1]],  # (5,8) NOT in root -> C1!
            'v8_vct_checked': [],
            'v8_root_checked': [[[5, 7], 'SAFE']],
            'v8_vct2_checked': [[[5, 7], 'UNKNOWN']],  # C4-vct2!
        }})
        seen = {}

        def fake_tags(before, color, move, safe, witness, **kw):
            seen.update(move=move, safe=safe, witness=witness, **kw)
            return {'refutation_concepts': []}

        res = vo.observe_game(item, replay_row, truth_solve_fn=fake_truth, depth1_status_fn=fake_d1,
                              white_planner_fn=lambda *a: True, concept_tag_fn=fake_tags)
        # The tagger gets the truth witness and its VCF line (none for a threat witness).
        self.assertEqual(seen, {'move': (5, 7), 'safe': [(5, 8)], 'witness': ['threat', [4, 7]], 'witness_line': None})
        self.assertEqual(res['classification'], 'CRITICAL_MISTAKE')
        self.assertEqual(res['first_loss']['safe_alternatives'], [[5, 8]])
        self.assertEqual(res['first_loss']['unknown_alternatives'], [[5, 6]])
        self.assertIn('C1', res['categories'])
        self.assertIn('C4-vct2', res['categories'])
        self.assertIn('C4', res['categories'])
        self.assertIn('P', res['categories'])
        self.assertNotIn('C6', res['categories'])  # VCT2 was UNKNOWN, not all SAFE

    def test_H_U_Q_and_no_backtrack(self):
        item = self._item()
        # Q: no proven win on tail
        res_q = vo.observe_game(
            item, _replay_row(item),
            truth_solve_fn=lambda m, b: {'class': 'NOT_FOUND', 'grade': None, 'witness': None},
            depth1_status_fn=lambda b, a, bud: 'SAFE',
        )
        self.assertEqual(res_q['classification'], 'Q')

        # H: tail proven lost, ALL legal alternatives lost at depth <= 1 -> H, NO backtracking!
        calls = []

        def truth_h(moves, budget):
            calls.append(len(moves))
            return {'class': 'PROVEN_WIN', 'grade': 'WIN_VCF', 'witness': ['vcf', [4, 7]]}

        res_h = vo.observe_game(item, _replay_row(item), truth_solve_fn=truth_h, depth1_status_fn=lambda b, a, bud: 'LOST_D0')
        self.assertEqual(res_h['classification'], 'H')
        self.assertEqual(calls, [7])  # only ply 7 checked; did NOT backtrack!

        # U: empty A but non-empty A_unknown -> U (UNKNOWN never promoted to SAFE!)
        res_u = vo.observe_game(
            item, _replay_row(item),
            truth_solve_fn=lambda m, b: {'class': 'PROVEN_WIN', 'grade': 'WIN_VCF', 'witness': ['vcf', [4, 7]]},
            depth1_status_fn=lambda b, a, bud: 'UNKNOWN_D1' if a == (5, 8) else 'LOST_D0',
        )
        self.assertEqual(res_u['classification'], 'U')
        self.assertEqual(res_u['first_loss']['safe_alternatives'], [])
        self.assertEqual(res_u['first_loss']['unknown_alternatives'], [[5, 8]])

    def test_reproduction_is_judged_through_m_only(self):
        # Moves 0..8: the loser (black) moves at plies 7 and 9; m is ply 7 (ply 9 is not proven lost... reversed walk
        # stops at the first non-PROVEN_WIN ply from the end, so make ply 9 and 7 both proven -> m = 7).
        item = {**self._item(), 'moves': [[7, 7], [7, 8], [8, 7], [8, 8], [6, 7], [6, 8], [5, 7], [4, 8], [9, 9]]}
        proven = lambda m, b: {'class': 'PROVEN_WIN', 'grade': 'WIN_VCF', 'witness': ['vcf', [4, 7]]}  # noqa: E731
        lost_d0 = lambda b, a, bud: 'LOST_D0'  # noqa: E731
        # A mismatch after m (ply 9) keeps the game: classified (H here), not NOT_REPRODUCED.
        late = vo.observe_game(item, _replay_row(item, first_mismatch_ply=9), truth_solve_fn=proven,
                               depth1_status_fn=lost_d0)
        self.assertEqual(late['first_loss']['ply'], 7)
        self.assertEqual(late['classification'], 'H')
        self.assertEqual(late['reproduced_through_ply'], 7)
        # A mismatch at m excludes it, and no alternative is evaluated.
        calls = []

        def d1(b, a, bud):
            calls.append(a)
            return 'LOST_D0'

        at_m = vo.observe_game(item, _replay_row(item, first_mismatch_ply=7), truth_solve_fn=proven,
                               depth1_status_fn=d1)
        self.assertEqual(at_m['classification'], 'NOT_REPRODUCED')
        self.assertEqual(calls, [])
        # Q has no m: the whole game must be reproduced.
        quiet = lambda m, b: {'class': 'NOT_FOUND', 'grade': None, 'witness': None}  # noqa: E731
        q_late = vo.observe_game(item, _replay_row(item, first_mismatch_ply=9), truth_solve_fn=quiet,
                                 depth1_status_fn=lost_d0)
        self.assertEqual(q_late['classification'], 'NOT_REPRODUCED')
        # A replay row is required (no silent default).
        with self.assertRaisesRegex(ValueError, 'replay row missing'):
            vo.observe_game(item, None, truth_solve_fn=proven, depth1_status_fn=lost_d0)

    def test_summary_excludes_not_reproduced_and_replay_bounds(self):
        rows = [{'opening_id': f'o{i}', 'classification': c, 'categories': [], 'loser_color': 'black',
                 'model_name': 'V1', 'route': 'tree', 'first_loss': {'ply': 9}}
                for i, c in enumerate(['CRITICAL_MISTAKE', 'H', 'Q', 'NOT_REPRODUCED'])]
        summ = vo.summarize_bundle(rows, samples=50, seed=1)
        self.assertEqual((summ['sampled_games'], summ['not_reproduced'], summ['total_games']), (4, 1, 3))
        self.assertEqual(summ['counts'], {'CRITICAL_MISTAKE': 1, 'H': 1, 'U': 0, 'Q': 1})

        def row(first, first_loser=7):
            return {'whole_game_reproduced': first is None, 'first_mismatch_ply': first, 'first_loser_ply': first_loser}

        self.assertEqual(vo.replay_bounds([row(None)] * 20)['status'], 'REPRODUCED')
        # 2 of 20 mismatch late: whole-game 0.90 < 0.95 but the upper bound is 1.0 -> judged through m in observe.
        self.assertEqual(vo.replay_bounds([row(None)] * 18 + [row(15)] * 2)['status'], 'PREFIX_CHECK_REQUIRED')
        # 2 of 20 mismatch at the first loser move: fails every m -> upper bound 0.90 -> stop now.
        self.assertEqual(vo.replay_bounds([row(None)] * 18 + [row(7)] * 2)['status'], 'STOP_NOT_REPRODUCED')


class CauseLayersAndStage2GateTest(unittest.TestCase):
    def test_c4_layers_c5_c6_t_route(self):
        # C4-stage + T-route
        c_st = vo.classify_causes(
            'white', (5, 7), [(5, 8)],
            {'v8_route': 'stage4', 'v8_root_visits': [], 'v8_vct_checked': [[[5, 7], 'UNKNOWN']],
             'v8_root_checked': [], 'v8_vct2_checked': []},
            None, [], white_planner_fn=lambda *a: False,
        )
        self.assertIn('T-route', c_st['categories'])
        self.assertIn('T-route:stage4', c_st['categories'])
        self.assertIn('C4-stage', c_st['categories'])
        self.assertIn('C4', c_st['categories'])

        # C4-root + C2 (safe alt in root with 0 visits)
        c_rt = vo.classify_causes(
            'white', (5, 7), [(5, 8)],
            {'v8_route': 'tree', 'v8_root_visits': [[[5, 7], 200, 0.1], [[5, 8], 0, 0.0]],
             'v8_vct_checked': [], 'v8_root_checked': [[[5, 7], 'UNKNOWN']], 'v8_vct2_checked': []},
            None, [], white_planner_fn=lambda *a: False,
        )
        self.assertIn('C2', c_rt['categories'])
        self.assertIn('C4-root', c_rt['categories'])

        # C5 (unchecked) + C3 (safe alt visited, fewer visits than m)
        c_5 = vo.classify_causes(
            'white', (5, 7), [(5, 8)],
            {'v8_route': 'tree', 'v8_root_visits': [[[5, 7], 200, 0.1], [[5, 8], 50, 0.0]],
             'v8_vct_checked': [], 'v8_root_checked': [], 'v8_vct2_checked': []},
            None, [], white_planner_fn=lambda *a: False,
        )
        self.assertIn('C3', c_5['categories'])
        self.assertIn('C5', c_5['categories'])

        # C6 (checked SAFE in root and vct2, yet truth found loss)
        c_6 = vo.classify_causes(
            'white', (5, 7), [(5, 8)],
            {'v8_route': 'tree', 'v8_root_visits': [[[5, 7], 200, 0.1], [[5, 8], 50, 0.0]],
             'v8_vct_checked': [], 'v8_root_checked': [[[5, 7], 'SAFE']], 'v8_vct2_checked': [[[5, 7], 'SAFE']]},
            None, [], white_planner_fn=lambda *a: False,
        )
        self.assertIn('C6', c_6['categories'])

        # Missing or empty diagnostics are an error, never a default category (T-route / C1).
        full = {'v8_route': 'tree', 'v8_root_visits': [[[5, 7], 200, 0.1]],
                'v8_vct_checked': [], 'v8_root_checked': [], 'v8_vct2_checked': []}
        for broken, msg in (({}, 'miss v8_route'), ({**full, 'v8_route': ''}, 'empty v8_route'),
                            ({k: v for k, v in full.items() if k != 'v8_vct2_checked'}, 'miss v8_vct2_checked'),
                            ({**full, 'v8_root_visits': []}, 'without root children')):
            with self.assertRaisesRegex(ValueError, msg):
                vo.classify_causes('white', (5, 7), [(5, 8)], broken, None, [], white_planner_fn=lambda *a: False)

    def test_real_white_planner_check(self):
        # The frozen planner itself (no stub): future_setups returns {move: Setup}; prepare crashed unpacking it.
        after_m = [(7, 7), (7, 5), (12, 14), (7, 6), (9, 0), (6, 7), (13, 12), (9, 8), (13, 5)]  # White to move
        self.assertTrue(vo._is_white_planner_setup(after_m, (6, 5)))
        self.assertTrue(vo._is_white_planner_setup(after_m, [8, 5]))
        self.assertFalse(vo._is_white_planner_setup(after_m, (0, 0)))
        self.assertFalse(vo._is_white_planner_setup(after_m, None))
        diag = {'v8_route': 'tree', 'v8_root_visits': [[[13, 5], 300, 0.1], [[12, 5], 20, 0.0]],
                'v8_vct_checked': [], 'v8_root_checked': [], 'v8_vct2_checked': []}
        black = vo.classify_causes('black', (13, 5), [(12, 5)], diag, (6, 5), after_m)
        self.assertIn('P', black['categories'])
        not_setup = vo.classify_causes('black', (13, 5), [(12, 5)], diag, (0, 0), after_m)
        self.assertNotIn('P', not_setup['categories'])
        white = vo.classify_causes('white', (13, 5), [(12, 5)], diag, (6, 5), after_m)
        self.assertNotIn('P', white['categories'])  # P only when the AI (loser) is Black

    def test_stage2_gate_c3_excluded_tiebreak_and_aux_rule(self):
        # 1) Only C3 passes threshold -> DO NOT open Stage 2!
        s400_c3_only = {
            'critical_mistakes': 100,
            'categories': {
                'C3': {'hits': 60, 'n': 100, 'rate': 0.60, 'ci95_low': 0.50},
                'C1': {'hits': 10, 'n': 100, 'rate': 0.10, 'ci95_low': 0.04},
            },
        }
        g1 = vo.judge_stage2_gate(s400_c3_only)
        self.assertFalse(g1['open_stage2'])
        self.assertEqual(g1['verdict'], 'DO_NOT_OPEN_STAGE2_C3_LEARNING_ONLY')

        # 2) Tie-break: highest ci95_low wins; if tied, highest rate; if tied, V9-ENTRY-2 table order.
        s400_tie = {
            'critical_mistakes': 100,
            'categories': {
                'C6': {'hits': 35, 'n': 100, 'rate': 0.35, 'ci95_low': 0.25},
                'C4-vct2': {'hits': 35, 'n': 100, 'rate': 0.35, 'ci95_low': 0.25},
                'C1': {'hits': 30, 'n': 100, 'rate': 0.30, 'ci95_low': 0.20},
            },
        }
        g2 = vo.judge_stage2_gate(s400_tie)
        self.assertTrue(g2['open_stage2'])
        # C4-vct2 precedes C6 in V9-ENTRY-2 §2.2 table order!
        self.assertEqual(g2['selected']['category'], 'C4-vct2')
        self.assertEqual(g2['selected']['candidate'], 'B1-vct2')

        # 3) < 50 critical mistakes in S400-A: uses S50-A only if S400-A trend is NOT opposite.
        s400_small_same = {
            'critical_mistakes': 20,
            'categories': {'C1': {'hits': 3, 'n': 20, 'rate': 0.15, 'ci95_low': 0.05}},
        }
        s50_strong = {
            'critical_mistakes': 100,
            'categories': {'C1': {'hits': 30, 'n': 100, 'rate': 0.30, 'ci95_low': 0.21}},
        }
        g3 = vo.judge_stage2_gate(s400_small_same, s50_strong)
        self.assertTrue(g3['open_stage2'])
        self.assertEqual(g3['selected']['source'], 'S50-A_auxiliary')

        s400_small_opposite = {
            'critical_mistakes': 20,
            'categories': {'C1': {'hits': 0, 'n': 20, 'rate': 0.0, 'ci95_low': 0.0}},
        }
        g4 = vo.judge_stage2_gate(s400_small_opposite, s50_strong)
        self.assertFalse(g4['open_stage2'])

        # Below half the threshold on S400-A (0.05 < 0.10) is opposite too.
        s400_small_low = {
            'critical_mistakes': 20,
            'categories': {'C1': {'hits': 1, 'n': 20, 'rate': 0.05, 'ci95_low': 0.0}},
        }
        self.assertFalse(vo.judge_stage2_gate(s400_small_low, s50_strong)['open_stage2'])

        # 0 S400-A critical mistakes: there is no S400 trend to agree with -> S50-A never opens alone.
        s400_empty = {'critical_mistakes': 0, 'categories': {'C1': {'hits': 0, 'n': 0, 'rate': None,
                                                                    'ci95_low': None}}}
        g5 = vo.judge_stage2_gate(s400_empty, s50_strong)
        self.assertFalse(g5['open_stage2'])
        self.assertTrue(g5['used_s50_auxiliary'])

    def test_bootstrap_determinism_and_publish_no_overwrite(self):
        rows = [
            {'opening_id': f'o{i}', 'classification': 'CRITICAL_MISTAKE', 'categories': ['C1'] if i % 3 == 0 else []}
            for i in range(30)
        ]
        b1 = vo.bootstrap_rate_ci(rows, lambda r: 'C1' in r['categories'], 500, 20261262)
        b2 = vo.bootstrap_rate_ci(rows, lambda r: 'C1' in r['categories'], 500, 20261262)
        self.assertEqual(b1, b2)
        self.assertAlmostEqual(b1['rate'], 10 / 30, places=5)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'out.json'
            p1.publish(p, {'ok': True})
            with self.assertRaisesRegex(ValueError, 'never overwritten'):
                p1.publish(p, {'ok': False})

    def test_replay_game_record_from_opening_and_mismatch(self):
        item = _fake_loss('oid_rep', 1, 'black')
        # Moves: 0..4 opening (5 plies), ply 6 (idx 5) white, ply 7 (idx 6) black [5, 7].
        class _FakeDiag:
            v8_route = 'tree'
            v8_root_visits = [((5, 7), 400, 0.1)]
            v8_vct_checked = ()
            v8_root_checked = (((5, 7), 'SAFE'),)
            v8_vct2_checked = (((5, 7), 'UNKNOWN'),)
            v8_vct_budget_exhausted = False
            v8_root_budget_exhausted = False
            v8_vct2_nodes = 0
            v8_vct2_switched = False
            planner_structural_candidates = 0
            planner_examined_setups = 0
            planner_setup_cap_hits = 0
            planner_legal_responses = 0

        class _FakeAgent:
            def __init__(self, reply):
                self.reply = reply
                self.calls = 0
                self.diagnostics = _FakeDiag()

            def select_move(self, game):
                self.calls += 1
                return self.reply

        ok_agent = _FakeAgent((5, 7))
        rec_ok = vo.replay_game_record(item, lambda _: ok_agent)
        self.assertTrue(rec_ok['whole_game_reproduced'])
        self.assertEqual((rec_ok['first_loser_ply'], rec_ok['last_loser_ply']), (7, 7))
        self.assertTrue(vo.reproduced_through(rec_ok, 7))
        self.assertEqual(ok_agent.calls, 1)
        self.assertIn('7', rec_ok['plies'])
        self.assertEqual(rec_ok['plies']['7']['diagnostics']['v8_vct2_checked'], [[[5, 7], 'UNKNOWN']])

        bad_agent = _FakeAgent((5, 8))
        rec_bad = vo.replay_game_record(item, lambda _: bad_agent)
        self.assertFalse(rec_bad['whole_game_reproduced'])
        self.assertEqual(rec_bad['first_mismatch_ply'], 7)
        self.assertFalse(vo.reproduced_through(rec_bad, 7))

        # A diagnostics object missing a field fails the replay instead of defaulting.
        class _ThinDiag:
            v8_route = 'tree'

        thin = _FakeAgent((5, 7))
        thin.diagnostics = _ThinDiag()
        with self.assertRaises(AttributeError):
            vo.replay_game_record(item, lambda _: thin)

    def test_fixed_contract_loads_and_approval_invariance(self):
        c, _, eid = vo.load_contract(None, vo.ROOT)
        self.assertEqual(c['status'], 'fixed')
        self.assertEqual(eid, '502539351b4b1bc8278686f1a944f7b89549555bce58cfa1f8aa5852fac29bc1')
        self.assertEqual(c['approved'], {s: True for s in vo.STAGES})
        # Guard expects c['sources'] to be a list of {'path', 'sha256'} dicts
        self.assertIsInstance(c['sources'], list)
        self.assertEqual([r['path'] for r in c['sources']], list(vo.SOURCES))
        # Flipping approved must NEVER change experiment_sha256
        c2 = {**c, 'approved': {s: False for s in vo.STAGES}}
        self.assertEqual(vo.experiment_sha256(c2), eid)
        for st in vo.STAGES:
            _, _, eid_s = vo.load_contract(None, vo.ROOT, stage=st)
            self.assertEqual(eid_s, eid)
        draft_path = vo.ROOT / vo.D / 'observe-contract.draft.json'
        for st in vo.STAGES:
            with self.assertRaisesRegex(ValueError, 'is not approved'):
                vo.load_contract(draft_path, vo.ROOT, stage=st)

    def test_guard_accepts_the_fixed_contract(self):
        # Regression (49d1120): a dict-shaped ``sources`` made h7r_p1.Guard fail before any stage could run.
        c, _, _ = vo.load_contract(None, vo.ROOT)
        saved = p1.git_state
        p1.git_state = lambda root: {'commit': 'test', 'dirty': False}
        try:
            guard = p1.Guard(vo.ROOT, vo.contract_path(None, vo.ROOT), c, [])
            self.assertEqual(sorted(guard.start['sources']), sorted(r['path'] for r in c['sources']))
            self.assertEqual(guard.check(), {'commit': 'test', 'dirty': False})
        finally:
            p1.git_state = saved

if __name__ == '__main__':
    unittest.main()
