"""Unit tests for ``scripts/v9_d0.py`` (V9-D0-1 offline screen contract, metrics, and gates)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_p1 as p1  # noqa: E402
import v9_d0 as d0  # noqa: E402
from analysis.mcts_v8 import _root_order  # noqa: E402
from analysis.threats import SAFE, UNKNOWN, UNSAFE  # noqa: E402


def _repro(ok: bool) -> dict:
    return {'reproduced': ok, 'final_ok': ok, 'checks_ok': True,
            'recorded': [[[7, 7], SAFE]], 'measured': [[[7, 7], SAFE if ok else UNKNOWN]]}


def _make_m_row(gk: str, bundle: str, route: str, b0_out: str, d_out: str, *,
                gr_misses=None, gs_checks=None, d_final_status=SAFE, ref_m_status=UNSAFE) -> dict:
    return {
        'game_key': gk, 'bundle': bundle, 'route': route, 'ply': 15, 'cause': 'C6', 'm_move': [7, 7],
        'b0': {'checked': [{'move': [7, 7], 'status': UNKNOWN}], 'final': [7, 7], 'final_tier': 'played',
               'final_status': UNKNOWN, 'switched': False, 'nodes': 50000, 'calls': 1000, 'seconds': 0.05,
               'replay_attempts': 0, 'replay_hits': 0, 'replay_moves': 0, 'replay_seconds': 0.0},
        'd': {'checked': [{'move': [7, 7], 'status': UNSAFE}], 'final': [7, 8], 'final_tier': 'forced',
              'final_status': d_final_status, 'switched': True, 'nodes': 10000, 'calls': 100, 'seconds': 0.03,
              'replay_attempts': 200, 'replay_hits': 180, 'replay_moves': 250, 'replay_seconds': 0.01},
        'ref_2m': {'checked': [{'move': [7, 7], 'status': ref_m_status}], 'final': [7, 8], 'final_tier': 'forced',
                   'final_status': SAFE, 'switched': True, 'nodes': 100000, 'calls': 2000, 'seconds': 0.1,
                   'replay_attempts': 0, 'replay_hits': 0, 'replay_moves': 0, 'replay_seconds': 0.0},
        'b0_outcome': b0_out, 'd_outcome': d_out, 'ref_2m_outcome': 'rescued',
        'ref_m_status': ref_m_status,
        'b0_tree_reproduction': None if route != 'tree' else _repro(True),
        'gr_misses': gr_misses or [], 'gs_checks': gs_checks or [],
    }


def _make_n_row(row_id: str, bundle: str, route: str, t_base: float, b0_sec: float, d_sec: float, *,
                gr_misses=None, gs_checks=None, is_pre_m=True) -> dict:
    return {
        'row_id': row_id, 'game_key': row_id.split('@')[0], 'bundle': bundle, 'ply': 7, 'route': route,
        'is_pre_m': is_pre_m, 't_base': t_base,
        'b0': {'checked': [{'move': [7, 7], 'status': SAFE}], 'final': [7, 7], 'final_tier': 'played',
               'final_status': SAFE, 'switched': False, 'nodes': 1000, 'calls': 50, 'seconds': b0_sec,
               'replay_attempts': 0, 'replay_hits': 0, 'replay_moves': 0, 'replay_seconds': 0.0},
        'd': {'checked': [{'move': [7, 7], 'status': SAFE}], 'final': [7, 7], 'final_tier': 'played',
              'final_status': SAFE, 'switched': False, 'nodes': 200, 'calls': 10, 'seconds': d_sec,
              'replay_attempts': 50, 'replay_hits': 45, 'replay_moves': 60, 'replay_seconds': 0.002},
        'b0_tree_reproduction': None if route != 'tree' else _repro(True),
        'gr_misses': gr_misses or [], 'gs_checks': gs_checks or [], 'pre_m_veto_truth': None,
    }


class TestV9D0(unittest.TestCase):
    def test_contract_schema_sources_list_and_experiment_sha_invariance(self):
        c_app = d0.contract_body(ROOT, approved_all=True)
        c_unapp = d0.contract_body(ROOT, approved_all=False)
        self.assertEqual(set(c_app), d0.KEYS)
        self.assertEqual(d0.experiment_sha256(c_app), d0.experiment_sha256(c_unapp))
        self.assertIsInstance(c_app['sources'], list)
        self.assertTrue(all(isinstance(e, dict) and 'path' in e and 'sha256' in e for e in c_app['sources']))
        self.assertEqual(c_app['budgets']['vct2_50k']['node_budget'], 50_000)
        self.assertEqual(c_app['candidate']['replay_k'], 4)

    def test_tree_root_order_matches_mcts_v8(self):
        chosen = (5, 7)
        visits = [((8, 6), 92, -0.57), ((10, 4), 68, -0.56), ((5, 7), 12, -0.50), ((6, 8), 68, -0.40)]
        children = [SimpleNamespace(move=m, visits=v, mean_value=q) for m, v, q in visits]
        expected = _root_order(chosen, children)
        actual = d0.tree_root_order(chosen, [[[m[0], m[1]], v, q] for m, v, q in visits])
        self.assertEqual(actual, expected)
        self.assertEqual(actual, [(5, 7), (8, 6), (6, 8), (10, 4)])

    def test_classify_mistake_outcome_including_switched_tree_m(self):
        # Case 1: normal stage m not proven lost -> not_detected
        pkg1 = {'checked': [{'move': [7, 7], 'status': UNKNOWN}], 'final': [7, 7]}
        self.assertEqual(d0.classify_mistake_outcome(pkg1, (7, 7), {(7, 8)}, set()), 'not_detected')
        # Case 2: m proven lost, switched to safe alternative -> rescued
        pkg2 = {'checked': [{'move': [7, 7], 'status': UNSAFE}, {'move': [7, 8], 'status': SAFE}], 'final': [7, 8]}
        self.assertEqual(d0.classify_mistake_outcome(pkg2, (7, 7), {(7, 8)}, set()), 'rescued')
        # Case 3: m proven lost, no replacement -> kept_m
        pkg3 = {'checked': [{'move': [7, 7], 'status': UNSAFE}, {'move': [7, 8], 'status': UNSAFE}], 'final': [7, 7]}
        self.assertEqual(d0.classify_mistake_outcome(pkg3, (7, 7), {(7, 9)}, set()), 'kept_m')
        # Case 4: tree mistake where v8_vct2_switched=True (chosen=[5,5] was UNSAFE, m=[7,7] was UNKNOWN)
        pkg4 = {'checked': [{'move': [5, 5], 'status': UNSAFE}, {'move': [7, 7], 'status': UNKNOWN}], 'final': [7, 7]}
        self.assertEqual(d0.classify_mistake_outcome(pkg4, (7, 7), {(7, 8)}, set()), 'not_detected')
        # Case 5: D proves both chosen=[5,5] and m=[7,7] UNSAFE, switches to [7,9] not in A -> lost
        pkg5 = {'checked': [{'move': [5, 5], 'status': UNSAFE}, {'move': [7, 7], 'status': UNSAFE},
                            {'move': [7, 9], 'status': UNKNOWN}], 'final': [7, 9]}
        self.assertEqual(d0.classify_mistake_outcome(pkg5, (7, 7), {(7, 8)}, set()), 'lost')
        # Case 6: switches to unknown alternative -> unresolved
        self.assertEqual(d0.classify_mistake_outcome(pkg5, (7, 7), {(7, 8)}, {(7, 9)}), 'unresolved')

    def test_find_gr_misses(self):
        b0 = {'checked': [{'move': [7, 7], 'status': UNSAFE}, {'move': [7, 8], 'status': SAFE}]}
        d_ok = {'checked': [{'move': [7, 7], 'status': UNSAFE}, {'move': [7, 8], 'status': UNSAFE}]}
        d_bad = {'checked': [{'move': [7, 7], 'status': UNKNOWN}]}
        self.assertEqual(d0.find_gr_misses(b0, d_ok), [])
        self.assertEqual(len(d0.find_gr_misses(b0, d_bad)), 1)

    def test_judge_d0_verdicts_and_s400_mean_p95_time_formula(self):
        gates_cfg = d0.contract_body(ROOT)['gates']

        # Build passing dataset: +6 rescued on S400-A, +5 on S50-A (total +11 >= 10), 0 regression,
        # plus 4 tree not_detected -> lost (NOT a regression!).
        m_rows = (
            [_make_m_row(f's4_{i}', 'S400-A', 'stage4', 'not_detected', 'rescued') for i in range(6)]
            + [_make_m_row(f's5_{i}', 'S50-A', 'stage4', 'not_detected', 'rescued') for i in range(5)]
            + [_make_m_row(f'tr_{i}', 'S400-A', 'tree', 'not_detected', 'lost') for i in range(4)]
            + [_make_m_row('keep_0', 'S400-A', 'stage4', 'rescued', 'rescued')]
        )
        # S400 normal moves: short stage4 (0.05s + 0.08s = 0.13s -> per-move ratio 2.6x!) mixed with tree (4.0s)
        # and passthrough stage2 (0.01s). Aggregate mean ratio ~1.02 <= 1.3 and p95 ratio = 1.00 <= 1.5 -> PASS!
        # Also include huge S50 slowdown to confirm S50 does NOT affect G-C!
        n_rows = (
            [_make_n_row(f'g{i}@5', 'S400-A', 'stage4', 0.05, 0.08, 0.08) for i in range(10)]
            + [_make_n_row(f'g{i}@7', 'S400-A', 'tree', 4.00, 0.20, 0.20) for i in range(10)]
            + [_make_n_row(f's50_{i}@5', 'S50-A', 'stage4', 0.05, 0.50, 5.00) for i in range(5)]
        )
        passthrough = [{'row_id': f'p{i}@3', 'game_key': f'p{i}', 'bundle': 'S400-A', 'ply': 3,
                        'route': 'stage2', 'is_pre_m': True, 't_base': 0.01} for i in range(5)]

        res = d0.judge_d0(m_rows, n_rows, passthrough, gates_cfg)
        self.assertEqual(res['verdict'], 'D0_PASS')
        self.assertTrue(res['gates']['G_C']['passed'])
        self.assertLess(res['gates']['G_C']['s400']['d']['ratio_exact']['mean'], 1.1)
        self.assertAlmostEqual(res['gates']['G_C']['s400']['d']['ratio_exact']['p95'], 1.0, places=4)
        self.assertGreater(res['descriptive']['s50_time']['d']['ratio_exact']['mean'], 10.0)

        # 1) G-S failure overrides everything -> D0_UNSOUND
        m_unsound = [*m_rows, _make_m_row('bad_gs', 'S400-A', 'stage4', 'not_detected', 'rescued',
                                          gs_checks=[{'move': [7, 7], 'unsound_truth': False, 'unsound_ref_2m': True}])]
        self.assertEqual(d0.judge_d0(m_unsound, n_rows, passthrough, gates_cfg)['verdict'], 'D0_UNSOUND')

        # 2) G-R miss -> D0_REJECT
        n_gr = [*n_rows, _make_n_row('bad_gr@9', 'S400-A', 'stage4', 0.10, 0.05, 0.05,
                                     gr_misses=[{'move': [7, 7], 'b0_status': UNSAFE, 'd_status': UNKNOWN}])]
        self.assertEqual(d0.judge_d0(m_rows, n_gr, passthrough, gates_cfg)['verdict'], 'D0_REJECT')

        # 3) B0 rescued regression -> D0_REJECT
        m_reg = [*m_rows, _make_m_row('reg', 'S400-A', 'stage4', 'rescued', 'lost')]
        self.assertEqual(d0.judge_d0(m_reg, n_rows, passthrough, gates_cfg)['verdict'], 'D0_REJECT')

        # 4) S400-A delta < 5 -> D0_REJECT
        m_low = (
            [_make_m_row(f's4_{i}', 'S400-A', 'stage4', 'not_detected', 'rescued') for i in range(4)]
            + [_make_m_row(f's5_{i}', 'S50-A', 'stage4', 'not_detected', 'rescued') for i in range(8)]
        )
        self.assertEqual(d0.judge_d0(m_low, n_rows, passthrough, gates_cfg)['verdict'], 'D0_REJECT')

        # 5) G-C cost fail (S400 mean ratio > 1.3) -> D0_COST
        n_slow = (
            [_make_n_row(f'g{i}@5', 'S400-A', 'stage4', 0.05, 0.08, 2.00) for i in range(10)]
            + [_make_n_row(f'g{i}@7', 'S400-A', 'tree', 4.00, 0.20, 0.20) for i in range(10)]
        )
        self.assertEqual(d0.judge_d0(m_rows, n_slow, passthrough, gates_cfg)['verdict'], 'D0_COST')

    def test_stage_order_error_is_recorded_not_raised(self):
        from renju import Game

        def unsafe_check(solver_cls, game, move, budget, *, replay_k=None):
            return {'move': [int(move[0]), int(move[1])], 'status': UNSAFE, 'nodes': 1, 'calls': 1,
                    'seconds': 0.0, 'replay_attempts': 0, 'replay_hits': 0, 'replay_moves': 0,
                    'replay_seconds': 0.0}

        g = Game()
        g.play(7, 7)
        with mock.patch.object(d0, '_run_single_check', unsafe_check), \
                mock.patch('analysis.e3_arms.stage_defense_order', side_effect=ValueError('route mismatch')):
            pkg = d0.evaluate_stage_package(g, 'stage4', (7, 8), [[[7, 8], SAFE]], solver_cls=object,
                                            budget=d0.VCT2_50K_BUDGET)
        self.assertEqual(pkg['order_error'], 'route mismatch')
        self.assertEqual(pkg['final'], [7, 8])
        self.assertFalse(pkg['switched'])
        self.assertEqual(len(pkg['checked']), 1)

    def test_tree_reproduction_and_g_v_verdict(self):
        b0 = {'checked': [{'move': [5, 5], 'status': UNSAFE}, {'move': [7, 7], 'status': UNKNOWN}],
              'final': [7, 7]}
        ok = d0.tree_reproduction(b0, (7, 7), [[[5, 5], UNSAFE], [[7, 7], UNKNOWN]])
        self.assertTrue(ok['reproduced'])
        bad_status = d0.tree_reproduction(b0, (7, 7), [[[5, 5], UNSAFE], [[7, 7], SAFE]])
        self.assertFalse(bad_status['reproduced'])
        self.assertTrue(bad_status['final_ok'])
        self.assertFalse(bad_status['checks_ok'])
        bad_final = d0.tree_reproduction(b0, (5, 5), [[[5, 5], UNSAFE], [[7, 7], UNKNOWN]])
        self.assertFalse(bad_final['reproduced'])

        gates_cfg = d0.contract_body(ROOT)['gates']
        m_rows = [_make_m_row(f's4_{i}', 'S400-A', 'stage4', 'not_detected', 'rescued') for i in range(11)]
        n_rows = [_make_n_row('g@7', 'S400-A', 'tree', 4.0, 0.2, 0.2)]
        self.assertEqual(d0.judge_d0(m_rows, n_rows, [], gates_cfg)['verdict'], 'D0_PASS')
        n_bad = [dict(n_rows[0], b0_tree_reproduction=_repro(False))]
        # G-V comes first: even a G-S failure reads as D0_INVALID when B0 does not reproduce.
        m_unsound = [*m_rows, _make_m_row('bad_gs', 'S400-A', 'stage4', 'not_detected', 'rescued',
                                          gs_checks=[{'move': [7, 7], 'unsound_truth': True,
                                                      'unsound_ref_2m': False}])]
        res = d0.judge_d0(m_unsound, n_bad, [], gates_cfg)
        self.assertEqual(res['verdict'], 'D0_INVALID')
        self.assertEqual(res['gates']['G_V']['mismatch_total'], 1)
        with self.assertRaises(ValueError):
            d0.judge_d0(m_rows, [dict(n_rows[0], b0_tree_reproduction=None)], [], gates_cfg)

    def test_resume_rows_torn_line_and_foreign_experiment(self):
        eid, msha = 'e' * 64, 'm' * 64
        keys = {'a', 'b', 'c'}

        def line(k, e=eid):
            return json.dumps({'row_id': k, 'experiment_sha256': e, 'manifest_sha256': msha}) + '\n'

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'normal.partial.jsonl'
            self.assertEqual(d0.load_partial_rows(path, 'row_id', keys, eid, msha), {})
            path.write_text(line('a') + line('b') + '{"row_id": "c", "exper', encoding='utf-8')
            done = d0.load_partial_rows(path, 'row_id', keys, eid, msha)
            self.assertEqual(sorted(done), ['a', 'b'])
            self.assertEqual(path.read_text(encoding='utf-8'), line('a') + line('b'))  # torn tail cut off
            path.write_text(line('a') + '{bad\n' + line('b'), encoding='utf-8')
            with self.assertRaises(ValueError):
                d0.load_partial_rows(path, 'row_id', keys, eid, msha)
            path.write_text(line('a') + line('b', e='f' * 64), encoding='utf-8')
            with self.assertRaises(ValueError):
                d0.load_partial_rows(path, 'row_id', keys, eid, msha)
            path.write_text(line('z'), encoding='utf-8')
            with self.assertRaises(ValueError):
                d0.load_partial_rows(path, 'row_id', keys, eid, msha)

            final = Path(td) / 'normal.jsonl'
            rows = [json.loads(line(k)) for k in ('a', 'b')]
            d0.write_final_rows(final, rows)
            tasks = [{'row_id': 'a'}, {'row_id': 'b'}]
            self.assertEqual(d0.read_final_rows(final, 'row_id', tasks, eid, msha), rows)
            with self.assertRaises(ValueError):
                d0.read_final_rows(final, 'row_id', tasks[:1], eid, msha)
            with self.assertRaises(ValueError):
                d0.read_final_rows(final, 'row_id', tasks, 'f' * 64, msha)

    def test_guard_and_prepare_unit_verify_in_temp_git_repo(self):
        # Verify h7r_p1.Guard accepts the contract sources list and prepare + verify work cleanly.
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            subprocess.run(['git', 'init', '-q'], cwd=tr, check=True)
            subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=tr, check=True)
            subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=tr, check=True)

            # Create minimal V9-OBSERVE-1 raw + committed records in temp repo.
            obs_doc = tr / d0.OBS_DOC
            obs_runs = tr / d0.OBS_RUNS
            obs_doc.mkdir(parents=True)
            obs_runs.mkdir(parents=True)
            (tr / 'docs/h7r/v9').mkdir(parents=True, exist_ok=True)
            (tr / 'docs/h7r/v9/V9-ENTRY-2.md').write_text('entry\n', encoding='utf-8')

            moves = [[7, 7], [7, 8], [8, 7], [6, 8], [6, 6], [8, 8]]
            gk = 'S400-A::arm/g0/white'
            samples = {'bundles': {
                'S400-A': [{'game_key': gk, 'bundle': 'S400-A', 'moves': moves}],
                'S50-A': [], 'S400-B': [], 'S50-B': [],
            }}
            (obs_runs / 'samples.json').write_text(json.dumps(samples), encoding='utf-8')
            rep_row = {'game_key': gk, 'plies': {
                '2': {'matched': True, 'seconds': 0.5, 'replayed_move': [7, 8],
                      'diagnostics': {'v8_route': 'stage2'}},
                '6': {'matched': True, 'seconds': 4.0, 'replayed_move': [8, 8],
                      'diagnostics': {'v8_route': 'tree', 'v8_root_visits': [[[8, 8], 50, 0.1], [[9, 9], 10, 0.0]],
                                      'v8_root_checked': [[[8, 8], 'SAFE']], 'v8_vct2_checked': [[[8, 8], 'SAFE']]}},
            }}
            (obs_runs / 'replay.jsonl').write_text(json.dumps(rep_row) + '\n', encoding='utf-8')
            obs_row = {'game_key': gk, 'bundle': 'S400-A', 'classification': 'CRITICAL_MISTAKE', 'route': 'tree',
                       'categories': ['C4-vct2'],
                       'first_loss': {'ply': 6, 'move': [8, 8], 'safe_alternatives': [[9, 9]],
                                      'unknown_alternatives': []}}
            (obs_runs / 'observe-S400.jsonl').write_text(json.dumps(obs_row) + '\n', encoding='utf-8')
            (obs_runs / 'observe-S50.jsonl').write_text('', encoding='utf-8')

            (obs_doc / 'prepare.json').write_text(json.dumps({
                'experiment_sha256': 'e' * 64,
                'samples_path': f'{d0.OBS_RUNS}/samples.json',
                'samples_sha256': p1.file_sha256(obs_runs / 'samples.json'),
            }), encoding='utf-8')
            (obs_doc / 'replay.json').write_text(json.dumps({
                'replay_jsonl': f'{d0.OBS_RUNS}/replay.jsonl',
                'replay_jsonl_sha256': p1.file_sha256(obs_runs / 'replay.jsonl'),
            }), encoding='utf-8')
            (obs_doc / 'observe-S400.json').write_text(json.dumps({
                'jsonl': f'{d0.OBS_RUNS}/observe-S400.jsonl',
                'jsonl_sha256': p1.file_sha256(obs_runs / 'observe-S400.jsonl'),
            }), encoding='utf-8')
            (obs_doc / 'observe-S50.json').write_text(json.dumps({
                'jsonl': f'{d0.OBS_RUNS}/observe-S50.jsonl',
                'jsonl_sha256': p1.file_sha256(obs_runs / 'observe-S50.jsonl'),
            }), encoding='utf-8')
            (obs_doc / 'report.json').write_text(json.dumps({'verdict': 'OPEN_STAGE2'}), encoding='utf-8')

            # Build contract pointing sources to a single dummy file in temp repo.
            (tr / 'dummy.py').write_text('x = 1\n', encoding='utf-8')
            c = d0.contract_body(ROOT, approved_all=True)
            c['basis']['v9_entry']['sha256'] = p1.file_sha256(tr / 'docs/h7r/v9/V9-ENTRY-2.md')
            c['basis']['observe_report']['sha256'] = p1.file_sha256(obs_doc / 'report.json')
            c['inputs'] = d0._observe_input_manifest(tr)
            c['sources'] = [{'path': 'dummy.py', 'sha256': p1.file_sha256(tr / 'dummy.py')}]
            c['budgets']['vct2_50k'] = {'node_limit': 500, 'call_limit': 500, 'node_budget': 1000}
            c['budgets']['ref_2m'] = {'node_limit': 500, 'call_limit': 500, 'node_budget': 1000}
            c['budgets']['truth'] = {'node_limit': 500, 'call_limit': 500, 'node_budget': 1000}
            p1.publish(tr / d0.CONTRACT, c)

            # Ignore runs/ like the real repo and commit everything cleanly.
            (tr / '.gitignore').write_text('runs/\n', encoding='utf-8')
            subprocess.run(['git', 'add', '-A'], cwd=tr, check=True)
            subprocess.run(['git', 'commit', '-q', '-m', 'init'], cwd=tr, check=True)

            args = SimpleNamespace(contract=None, workers=1, log_name=None,
                                   skip_runtime_for_tests=True, threads_for_tests=True)
            prep = d0.prepare(args, root=tr)
            self.assertEqual(prep['summary']['m_total'], 1)
            self.assertEqual(prep['summary']['n_total_matched'], 2)
            self.assertEqual(prep['summary']['n_checked'], 1)
            self.assertEqual(prep['summary']['n_passthrough'], 1)
            self.assertEqual(d0.verify(SimpleNamespace(contract=None, stage='prepare'), root=tr)['exit_code'], 0)

            u = d0.unit_stage(args, root=tr)
            self.assertTrue(u['passed'])
            self.assertGreaterEqual(u['tests_run'], 9)

            m = d0.mistakes_stage(args, root=tr)
            self.assertEqual(m['positions'], 1)
            self.assertEqual(m['gr_misses'], 0)

            n = d0.normal_stage(args, root=tr)
            self.assertEqual(n['checked_moves'], 1)
            self.assertEqual(n['passthrough_moves'], 1)

            rep = d0.report_stage(args, root=tr)
            self.assertIn(rep['verdict'], ('D0_PASS', 'D0_REJECT', 'D0_COST', 'D0_UNSOUND', 'D0_INVALID'))
            self.assertIn('G_V', rep['gates'])
            final_rows = (tr / d0.RUNS / 'mistakes.jsonl').read_text(encoding='utf-8').splitlines()
            self.assertEqual(json.loads(final_rows[0])['experiment_sha256'], prep['experiment_sha256'])
            self.assertEqual(d0.verify(SimpleNamespace(contract=None, stage='report'), root=tr)['exit_code'], 0)


if __name__ == '__main__':
    unittest.main()
