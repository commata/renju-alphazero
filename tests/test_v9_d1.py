"""V9-D1 (analysis.v9_d1): the D package on TB-V3 (docs/h7r/v9/V9-D-ARENA-1-draft.md §2, §9 unit items 1-8)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analysis import v9_d1  # noqa: E402
from analysis.mcts_v8 import SearchDiagnostics, _root_order, _vct2_veto  # noqa: E402
from analysis.selective_vct import SelectiveSolver  # noqa: E402
from analysis.tb_v2_value import ENGINE_OPTIONS, TB_V2_VALUE  # noqa: E402
from analysis.threats import UNSAFE  # noqa: E402
from renju import Game  # noqa: E402

RESULTS = ROOT / 'docs' / 'mcts-v8-results'
VCT2_FIELDS = ('v8_vct2_checked', 'v8_vct2_check_nodes', 'v8_vct2_switched', 'v8_vct2_nodes')


def position(manifest, key):
    entry = next(p for p in json.loads((RESULTS / manifest).read_text(encoding='utf-8'))['positions']
                 if p['key'] == key)
    game = Game()
    for move in entry['history']:
        game.play(*move)
    return entry, game


def tree_case():
    """E1 tree position: (8, 7) is a depth-2 loss inside 50k (V8-C called it SAFE)."""
    entry, game = position('e1/e1_manifest.json', '8401-p4-white/11')
    children = [[tuple(m), int(v), float(q)] for m, v, q in entry['runs'][0]['children']]
    played = tuple(entry['played'])
    if played not in {m for m, _, _ in children}:
        children.append([played, 1, 0.0])
    children = [[m, (99 if m == played else v), q] for m, v, q in children]
    return entry, game, played, children


class Child:
    def __init__(self, move, visits, mean_value):
        self.move, self.visits, self.mean_value = move, visits, mean_value


class FakeBase:
    candidate_limit, neighborhood_radius, name, root_vct2_check = 20, 2, 'fake', False

    def __init__(self, move, route, **diag):
        self.move, self.route, self.extra, self.diagnostics = move, route, diag, SearchDiagnostics()

    def select_move(self, game):
        self.diagnostics.__dict__.update(vars(SearchDiagnostics()))
        self.diagnostics.v8_route = self.route
        for k, v in self.extra.items():
            setattr(self.diagnostics, k, v)
        return self.move


class TreeVetoTest(unittest.TestCase):
    def test_1_tree_veto_equals_frozen_vct2_veto_with_selective_solver(self):
        _, game, played, children = tree_case()
        root_checked = ((played, 'SAFE'),)
        frozen = SearchDiagnostics()
        frozen.v8_root_checked = root_checked
        budget = v9_d1.CHECK_BUDGET
        want = _vct2_veto(game, played, [Child(*c) for c in children], frozen, budget=budget, max_children=4)
        mine = SearchDiagnostics()
        got, info = v9_d1.tree_d_veto(game, played, children, root_checked, mine, solver_cls=SelectiveSolver,
                                      replay_k=None)
        self.assertEqual(got, want)
        self.assertEqual(frozen.v8_vct2_checked[0], (played, UNSAFE))
        for field in VCT2_FIELDS:
            self.assertEqual(getattr(mine, field), getattr(frozen, field), field)
        self.assertEqual([tuple(c['move']) for c in info['checked']], [m for m, _ in frozen.v8_vct2_checked])
        self.assertEqual(v9_d1.root_order(played, children), _root_order(played, [Child(*c) for c in children]))

    def test_1b_d_solver_reaches_the_same_proof_on_the_chosen_move(self):
        _, game, played, children = tree_case()
        d = SearchDiagnostics()
        final, info = v9_d1.tree_d_veto(game, played, children, (), d)
        self.assertEqual(d.v8_vct2_checked[0], (played, UNSAFE))
        self.assertEqual(info['checked'][0]['tier'], 'chosen')
        self.assertEqual(info['switched'], final != played)

    def test_2_full_agent_without_frozen_veto_plus_wrapper_is_tb_v3_shape(self):
        """With SelectiveSolver the wrapper on a root_vct2_check=False base IS the frozen engine: same move, same
        tree, same veto record, same v8_changed (S50, a policy that prefers the losing move, a zero leaf)."""
        entry, game, played, _ = tree_case()

        def policy(g):
            legal = g.legal_moves()
            return {m: (0.5 if m == played else 0.5 / (len(legal) - 1)) for m in legal}

        leaf = lambda g: 0.0  # noqa: E731
        from analysis.mcts_v8_agent import MCTSV8Agent

        frozen = MCTSV8Agent(seed=7, root_policy=policy, leaf_value=leaf, **TB_V2_VALUE, **ENGINE_OPTIONS)
        base = MCTSV8Agent(seed=7, root_policy=policy, leaf_value=leaf, **{**TB_V2_VALUE, 'root_vct2_check': False},
                           **ENGINE_OPTIONS)
        wrapped = v9_d1.V9D1Agent(base, solver_cls=SelectiveSolver, replay_k=None)
        self.assertEqual(wrapped.select_move(game), frozen.select_move(game))
        a, b = frozen.diagnostics, wrapped.diagnostics
        self.assertEqual(a.v8_route, 'tree')
        for field in (*VCT2_FIELDS, 'v8_changed', 'v8_v7_move', 'v8_root_visits', 'v8_root_checked'):
            self.assertEqual(getattr(b, field), getattr(a, field), field)
        self.assertIsInstance(b.v8_vct2_seconds, float)
        self.assertEqual(wrapped.d1_info['kind'], 'tree')
        self.assertEqual(wrapped.d1_info['base']['move'], list(a.v8_vct2_checked[0][0]))
        with self.assertRaises(ValueError):
            v9_d1.V9D1Agent(frozen)


class StageTest(unittest.TestCase):
    def test_3_stage_check_equals_v9_d0_evaluate_stage_package(self):
        import v9_d0

        from analysis.v9_relevance import RelevanceSelectiveSolver

        entry, game = position('e1s/e1s_manifest.json', '8412-p2-black/12')
        played, checked = tuple(entry['played']), entry['v8a_checked']
        want = v9_d0.evaluate_stage_package(game, 'stage4', played, checked, solver_cls=RelevanceSelectiveSolver,
                                            budget=v9_d1.CHECK_BUDGET, replay_k=v9_d1.REPLAY_K)
        final, got = v9_d1.stage_d_check(game, 'stage4', played, tuple(checked[0][0]), checked,
                                         candidate_limit=20, neighborhood_radius=2)
        strip = lambda d: {k: v for k, v in d.items() if 'seconds' not in k}  # noqa: E731
        self.assertEqual(final, tuple(want['final']))
        self.assertEqual({**strip(got), 'checked': [strip(c) for c in got['checked']]},
                         {**strip(want), 'checked': [strip(c) for c in want['checked']]})
        self.assertEqual(got['checked'][0]['status'], UNSAFE)

    def test_6_stage_processing_leaves_vct2_fields_and_records_d1_info(self):
        entry, game = position('e1s/e1s_manifest.json', '8412-p2-black/12')
        played = tuple(entry['played'])
        base = FakeBase(played, 'stage4', v8_v7_move=tuple(entry['v7_move']),
                        v8_vct_checked=tuple((tuple(m), s) for m, s in entry['v8a_checked']))
        agent = v9_d1.V9D1Agent(base)
        final = agent.select_move(game)
        d, blank = agent.diagnostics, SearchDiagnostics()
        for field in (*VCT2_FIELDS, 'v8_vct2_seconds'):
            self.assertEqual(getattr(d, field), getattr(blank, field), field)
        info = agent.d1_info
        self.assertEqual((info['kind'], info['route'], info['base']['move']), ('stage', 'stage4', list(played)))
        self.assertEqual(info['final'], list(final))
        self.assertEqual(d.v8_changed, info['check']['switched'])
        self.assertTrue(info['check']['switched'])

    def test_other_routes_pass_through(self):
        game = Game()
        game.play(7, 7)
        for route in ('stage1', 'stage2', 'stage3', 'own_vcf', 'own_vct'):
            agent = v9_d1.V9D1Agent(FakeBase((6, 6), route))
            self.assertEqual(agent.select_move(game), (6, 6))
            self.assertEqual((agent.d1_info['kind'], agent.d1_info['check']), (None, None))

    def test_stage_order_error_is_recorded(self):
        entry, game = position('e1s/e1s_manifest.json', '8412-p2-black/12')
        final, info = v9_d1.stage_d_check(game, 'stage5', tuple(entry['played']), tuple(entry['v7_move']),
                                          entry['v8a_checked'], candidate_limit=20, neighborhood_radius=2)
        self.assertEqual(final, tuple(entry['played']))
        self.assertIn('position gives stage', info['order_error'])
        self.assertEqual(len(info['checked']), 1)


class AssemblyTest(unittest.TestCase):
    def test_4_e4_wraps_d1_wraps_base_without_its_veto(self):
        from analysis import tb_v3
        from analysis.tb_v2_value_e4v2 import E4v2AttackAgent

        agent = v9_d1.assemble(lambda g: {}, lambda g: 0.0, 3, 8)
        self.assertIsInstance(agent, E4v2AttackAgent)
        self.assertIsInstance(agent.base, v9_d1.V9D1Agent)
        base = agent.base.base
        self.assertFalse(base.root_vct2_check)
        self.assertEqual((base.simulations, base.tactical_simulations), (400, 800))
        self.assertEqual(agent.config, tb_v3.ATTACK)
        self.assertTrue(agent.attack)
        self.assertIs(agent.diagnostics, base.diagnostics)
        self.assertEqual((agent.name, agent.engine_id), ('V9-D1 S400', 'V9-D1'))
        import h7c_budget as hb
        self.assertEqual(v9_d1.budget(8), hb.budget(8))
        for k, v in TB_V2_VALUE.items():
            if k not in ('simulations', 'tactical_simulations', 'root_vct2_check'):
                self.assertEqual(getattr(base, k), v, k)

    def test_5_engine_identity(self):
        from analysis import tb_v3

        self.assertEqual((v9_d1.ENGINE_ID, v9_d1.CANONICAL), ('V9-D1', False))
        ident = v9_d1.identity()
        self.assertEqual(ident['engine_hash'], v9_d1.engine_hash())
        self.assertEqual(ident['tb_v3_engine_hash'], tb_v3.ENGINE_HASH)
        self.assertEqual(set(ident['sources']), set(v9_d1.SOURCES))
        self.assertNotEqual(ident['engine_hash'], tb_v3.ENGINE_HASH)
        with mock.patch.dict(v9_d1.D_CONFIG, {'replay_k': 5}):
            self.assertNotEqual(v9_d1.engine_hash(), ident['engine_hash'])
        v9_d1.check_config()
        self.assertEqual(v9_d1.CHECK_BUDGET, {'node_limit': TB_V2_VALUE['vct2_node_limit'],
                                              'call_limit': TB_V2_VALUE['vct2_call_limit'],
                                              'node_budget': TB_V2_VALUE['vct2_node_budget']})

    def test_7_canonical_models_are_required_when_asked(self):
        from analysis import tb_v3

        other = {**tb_v3.MODELS, 'value_checkpoint_sha256': '0' * 64}
        patches = [mock.patch.object(v9_d1, 'install_runtime'),
                   mock.patch.object(v9_d1, '_loaded', return_value=(object(), object())),
                   mock.patch('analysis.tb_v3.check_identity'),
                   mock.patch('analysis.track_b_guard.check_runtime_sources'),
                   mock.patch('analysis.tb_v3_fast5.check_sources'),
                   mock.patch('analysis.tb_v3_fast5.check_bound'),
                   mock.patch.object(v9_d1, 'assemble', side_effect=lambda *a: mock.Mock())]
        for p in patches:
            p.start()
        try:
            with mock.patch('analysis.tb_v3_net.check_models', return_value=other):
                with self.assertRaisesRegex(ValueError, 'canonical'):
                    v9_d1.make_v9_d1_agent(8, 'p.pt', 'v.pt', 1, 'cpu', require_canonical_models=True)
                agent = v9_d1.make_v9_d1_agent(8, 'p.pt', 'v.pt', 1, 'cpu', require_canonical_models=False)
                self.assertEqual(agent.models, other)
            with mock.patch('analysis.tb_v3_net.check_models', return_value=dict(tb_v3.MODELS)):
                agent = v9_d1.make_v9_d1_agent(8, 'p.pt', 'v.pt', 1, 'cpu', require_canonical_models=True)
                self.assertEqual(agent.models, tb_v3.MODELS)
            with self.assertRaises(TypeError):
                v9_d1.make_v9_d1_agent(8, 'p.pt', 'v.pt', 1, 'cpu', require_canonical_models=None)
        finally:
            for p in patches:
                p.stop()


class TimesTest(unittest.TestCase):
    """Item 8: the both-S400 time record check and summary of the arena tool."""

    def _game(self, tested_color='black', n=6, fast=0.1):
        from renju import BLACK

        task = {'key': 'k', 'tested_color': BLACK if tested_color == 'black' else -BLACK, 'opening': [[7, 7]] * 5}
        parity = 0 if tested_color == 'black' else 1
        times = [{'ply': p, 'side': 'tested' if p % 2 == parity else 'opponent', 'factor': 8,
                  'engine': 'V9-D1' if p % 2 == parity else 'TB-V3', 'route': 'tree',
                  'seconds': fast * (2 if p % 2 == parity else 1)} for p in range(5, 5 + n)]
        return task, {'key': 'k', 'length': 5 + n, 'illegal': None, 'move_times': times}

    def test_8_time_record_check_and_summary(self):
        import v9_d_arena as va

        task, game = self._game()
        va.check_times(game, task)
        for index, bad in ((0, {'factor': 1}), (1, {'engine': 'TB-V3'}), (0, {'engine': 'V9-D1'}),
                           (1, {'side': 'opponent'}), (0, {'seconds': -1}), (1, {'factor': 1})):
            t2, g2 = self._game()
            self.assertEqual(g2['move_times'][1]['side'], 'tested')
            g2['move_times'][index].update(bad)
            with self.assertRaises(ValueError):
                va.check_times(g2, t2)
        t3, g3 = self._game()
        del g3['move_times'][-1]
        with self.assertRaises(ValueError):
            va.check_times(g3, t3)
        summary = va.times_summary([game, self._game('white')[1]])
        self.assertEqual(set(summary) >= {'tested_v9_d1', 'opponent_tb_v3_s400', 'ratio_exact', 'by_route'}, True)
        self.assertAlmostEqual(summary['ratio_exact']['mean'], 2.0)
        self.assertAlmostEqual(summary['ratio_exact']['p95'], 2.0)
        self.assertFalse(va.within_time_cap(summary))
        self.assertTrue(va.within_time_cap({'ratio_exact': {'mean': 1.5, 'p95': 1.5}}))
        self.assertFalse(va.within_time_cap({'ratio_exact': {'mean': 1.5000001, 'p95': 1.0}}))


if __name__ == '__main__':
    unittest.main()
