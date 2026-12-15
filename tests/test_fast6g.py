"""CPU unit tests of V9-LITEV-1 (fast6g): the graph leaf's checks and shadow counting, the runtime module's fail-closed
checks, the evidence and adoption rules, and the gate tool's verdict functions. CUDA, the models and the desktop
gates themselves are not exercised here."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch  # noqa: E402

from rt30 import value_graph  # noqa: E402
from rt30.value_graph import PINNED_ENVIRONMENT, GraphValueLeaf  # noqa: E402


def bare_leaf(**attrs):
    """A GraphValueLeaf without loading or capturing (its methods under test only)."""
    leaf = GraphValueLeaf.__new__(GraphValueLeaf)
    leaf.calls = leaf.cache_hits = leaf.graph_replays = 0
    leaf.shadow_comparisons = leaf.shadow_mismatches = leaf.shadow_invalid = 0
    leaf.shadow_max_abs_diff, leaf.shadow_examples = 0.0, []
    leaf.shadow, leaf.device, leaf.environment = False, 'cuda', dict(PINNED_ENVIRONMENT)
    for k, v in attrs.items():
        setattr(leaf, k, v)
    return leaf


class ValueGraphTest(unittest.TestCase):
    def test_pinned_keys_are_the_read_keys(self):
        self.assertEqual(set(PINNED_ENVIRONMENT), set(value_graph.read_environment(torch, 'cpu')))

    def test_cpu_device_refused_before_loading(self):
        with self.assertRaises(ValueError):
            GraphValueLeaf('missing.pt', device='cpu')

    def test_check_environment(self):
        env = dict(PINNED_ENVIRONMENT)
        with mock.patch.object(value_graph, 'read_environment', return_value=env):
            self.assertEqual(value_graph.check_environment(torch), env)
        cublas = {'CUBLAS_WORKSPACE_CONFIG': ':8', 'NVIDIA_TF32_OVERRIDE': None}
        for key, value in (('matmul.allow_tf32', True), ('driver', '600.00'), ('env', cublas)):
            with self.subTest(key=key), mock.patch.object(value_graph, 'read_environment',
                                                          return_value={**env, key: value}):
                with self.assertRaises(RuntimeError):
                    value_graph.check_environment(torch)

    def test_bits_equal_and_valid(self):
        f = torch.tensor
        self.assertTrue(value_graph.bits_equal(torch, f([0.25]), f([0.25])))
        self.assertFalse(value_graph.bits_equal(torch, f([0.0]), f([-0.0])))
        self.assertFalse(value_graph.bits_equal(torch, f([0.25]), f([0.25], dtype=torch.float64)))
        nan = f([float('nan')])
        self.assertTrue(value_graph.bits_equal(torch, nan, nan.clone()))   # equal bits: validity is checked apart
        self.assertTrue(value_graph.valid_value(torch, f([1.0])))
        for bad in (nan, f([1.5]), f([0.1, 0.2]), f([0.5], dtype=torch.float64), f([float('inf')])):
            self.assertFalse(value_graph.valid_value(torch, bad))

    def test_shadow_counts_and_returns_eager(self):
        outputs = iter([torch.tensor([0.5]), torch.tensor([0.25])])

        def replay(planes):
            leaf.graph_replays += 1
            return next(outputs)

        leaf = bare_leaf(shadow=True)
        leaf.replay = replay
        leaf._eager = lambda planes: torch.tensor([0.5])
        self.assertEqual(float(leaf._shadow_fn(None)[0]), 0.5)
        self.assertEqual((leaf.shadow_comparisons, leaf.shadow_mismatches), (1, 0))
        self.assertEqual(float(leaf._shadow_fn(None)[0]), 0.5)   # eager returned even when the graph differs
        self.assertEqual((leaf.shadow_comparisons, leaf.shadow_mismatches, leaf.graph_replays), (2, 1, 2))
        self.assertAlmostEqual(leaf.shadow_max_abs_diff, 0.25)
        leaf.replay = lambda planes: torch.tensor([float('nan')])
        leaf._eager = lambda planes: torch.tensor([float('nan')])
        leaf._shadow_fn(None)
        self.assertEqual((leaf.shadow_invalid, leaf.shadow_mismatches), (1, 1))

    def test_shadow_never_falls_back(self):
        leaf = bare_leaf(shadow=True)
        leaf.replay = mock.Mock(side_effect=RuntimeError('graph failed'))
        leaf._eager = mock.Mock(return_value=torch.tensor([0.5]))
        with self.assertRaises(RuntimeError):
            leaf._shadow_fn(None)
        leaf._eager.assert_not_called()


class RuntimeTest(unittest.TestCase):
    def test_sources_and_hash(self):
        from analysis import tb_v3_fast6g

        tb_v3_fast6g.check_sources()
        first = tb_v3_fast6g.runtime_hash('cuda')
        self.assertEqual(first, tb_v3_fast6g.runtime_hash('cuda'))
        self.assertNotEqual(first, tb_v3_fast6g.runtime_hash('cpu'))
        with mock.patch.dict(tb_v3_fast6g.FAST6G_SOURCES, {'src/rt30/value_graph.py': '0' * 64}):
            with self.assertRaises(RuntimeError):
                tb_v3_fast6g.check_sources()

    def test_budget_check(self):
        from analysis import tb_v3_fast6g

        agent = mock.Mock(base=mock.Mock(simulations=400, tactical_simulations=800))
        tb_v3_fast6g.check_budget(agent, (400, 800))
        with self.assertRaises(RuntimeError):
            tb_v3_fast6g.check_budget(agent, tb_v3_fast6g.ARENA_BUDGET)

    def test_leaf_checks_fail_closed(self):
        from analysis import tb_v3_fast6g
        from hybrid.h6_value_leaf import ValueLeaf

        with self.assertRaises(TypeError):
            tb_v3_fast6g.check_leaf(ValueLeaf.__new__(ValueLeaf), shadow_allowed=False)
        with self.assertRaises(ValueError):
            tb_v3_fast6g.check_leaf(bare_leaf(shadow=True), shadow_allowed=False)
        with self.assertRaises(ValueError):
            tb_v3_fast6g.check_leaf(bare_leaf(device='cpu'), shadow_allowed=False)
        with self.assertRaises(RuntimeError):
            tb_v3_fast6g.check_leaf(bare_leaf(environment={**PINNED_ENVIRONMENT, 'cudnn.benchmark': True}),
                                    shadow_allowed=False)
        with mock.patch.object(value_graph, 'read_environment',
                               return_value={**PINNED_ENVIRONMENT, 'matmul.allow_tf32': True}):
            with self.assertRaises(RuntimeError):   # the environment now, not only at capture
                tb_v3_fast6g.check_leaf(bare_leaf(), shadow_allowed=False)
        with mock.patch.object(value_graph, 'read_environment', return_value=dict(PINNED_ENVIRONMENT)):
            self.assertEqual(tb_v3_fast6g.check_leaf(bare_leaf(shadow=True), shadow_allowed=True), PINNED_ENVIRONMENT)

    def test_gate_entry_refuses_unknown_budget(self):
        from analysis import tb_v3_fast6g

        with self.assertRaises(ValueError):
            tb_v3_fast6g.make_gate_agent('s50', None, None, 1, 'p', 'v')

    def test_production_entry_needs_fast6g_records(self):
        from analysis import tb_v3_fast6g

        with mock.patch('analysis.tb_v3_fast6_evidence.check_fast6_evidence', return_value={}), \
                mock.patch('analysis.tb_v3_fast6g_evidence.check_fast6g_evidence',
                           side_effect=RuntimeError('no records')), \
                mock.patch.object(tb_v3_fast6g, 'load_models') as load:
            with self.assertRaises(RuntimeError):
                tb_v3_fast6g.make_agent('p', 'v', 1)
            load.assert_not_called()


def git(root: Path, *args):
    subprocess.run(['git', *args], cwd=root, check=True, capture_output=True)


class EvidenceTest(unittest.TestCase):
    def test_speed_verdict(self):
        from analysis.tb_v3_fast6g_evidence import speed_verdict

        self.assertEqual([speed_verdict(x) for x in (2.0, 1.15, 1.149, 1.05, 1.0499, 0.5)],
                         ['SPEED_PASS', 'SPEED_PASS', 'SPEED_MARGINAL', 'SPEED_MARGINAL', 'SPEED_LOW', 'SPEED_LOW'])
        for bad in (0, -1.0, float('nan'), float('inf'), None, True):
            with self.assertRaises(ValueError):
                speed_verdict(bad)

    def g0(self, **counts):
        base = {'games': 20, 'comparisons': 12000, 'graph_replays': 12000, 'calls': 30000, 'cache_hits': 18000,
                'mismatches': 0, 'invalid': 0}
        return {'games': {'seed': 8800, 'cycle': 1, 'indices': [70, 89], 'count': 20}, 'counts': {**base, **counts},
                'bad_games': []}

    def test_check_g0(self):
        from analysis.tb_v3_fast6g_evidence import _check_g0

        _check_g0(self.g0())
        for bad in ({'mismatches': 1}, {'invalid': 1}, {'graph_replays': 11999}, {'comparisons': 9000,
                                                                                    'graph_replays': 9000,
                                                                                    'cache_hits': 21000},
                    {'games': 19}, {'calls': None}):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                _check_g0(self.g0(**bad))

    def g2(self, **over):
        p = {'complete': True, 'games': 60, 'identity_mismatch_games': [], 'worker_mismatch_games': [],
             'bad_time_games': [], 'differences': {}, 'counter_differences': {}}
        out = {'games': {'seed': 8800, 'cycle': 1, 'indices': [10, 69]}, 'workers': 8, 'failure': None,
               'passes': {'fast6': {**p, 'wall_seconds': 600.0},
                          'fast6g': {**p, 'wall_seconds': 480.0, 'graph_replays': 5, 'workers_without_replays': []}},
               'speedup': 1.25, 'speed_verdict': 'SPEED_PASS'}
        out.update(over)
        return out

    def test_check_g2(self):
        from analysis.tb_v3_fast6g_evidence import _check_g2

        _check_g2(self.g2())
        _check_g2(self.g2(speedup=600 / 560, speed_verdict='SPEED_MARGINAL',
                          passes={**self.g2()['passes'], 'fast6g': {**self.g2()['passes']['fast6g'],
                                                                    'wall_seconds': 560.0}}))
        for bad in ({'workers': 6}, {'speedup': 1.3}, {'speed_verdict': 'SPEED_MARGINAL'}, {'failure': 'equality'}):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                _check_g2(self.g2(**bad))
        g = self.g2()
        g['passes']['fast6g']['counter_differences'] = {'12': '[3].nn_calls'}
        with self.assertRaises(RuntimeError):
            _check_g2(g)

    def adoption_repo(self, tmp: Path, adoption: dict, commit_adoption=True):
        from analysis import tb_v3_fast6g_evidence as ev

        git(tmp, 'init', '-q')
        git(tmp, 'config', 'user.email', 'test@example.invalid')
        git(tmp, 'config', 'user.name', 'test')
        g2_path = tmp / ev.EVIDENCE['g2']
        g2_path.parent.mkdir(parents=True)
        g2_path.write_text(json.dumps({'speed_verdict': adoption.get('speed_verdict'),
                                       'speedup': adoption.get('speedup')}), encoding='utf-8')
        sha = ev._sha(g2_path)
        (tmp / ev.ADOPTION).write_text(json.dumps({'format': ev.ADOPTION_FORMAT, 'g2_sha256': sha, **adoption}),
                                       encoding='utf-8')
        git(tmp, 'add', ev.EVIDENCE['g2'], *([ev.ADOPTION] if commit_adoption else []))
        git(tmp, 'commit', '-q', '-m', 'records')
        return ev

    def test_adoption_rules(self):
        cases = [({'speed_verdict': 'SPEED_PASS', 'speedup': 1.3, 'decision': 'adopt', 'decided_by': 'rule'}, True),
                 ({'speed_verdict': 'SPEED_MARGINAL', 'speedup': 1.1, 'decision': 'adopt', 'decided_by': 'rule'},
                  False),
                 ({'speed_verdict': 'SPEED_MARGINAL', 'speedup': 1.1, 'decision': 'adopt', 'decided_by': 'user',
                   'user_decision': 'card 2026-12-20: adopt'}, True),
                 ({'speed_verdict': 'SPEED_LOW', 'speedup': 1.01, 'decision': 'adopt', 'decided_by': 'user',
                   'user_decision': 'adopt anyway'}, False),
                 ({'speed_verdict': 'SPEED_PASS', 'speedup': 1.3, 'decision': 'reject', 'decided_by': 'user'}, False)]
        for adoption, ok in cases:
            with self.subTest(adoption=adoption), tempfile.TemporaryDirectory() as tmp:
                ev = self.adoption_repo(Path(tmp), adoption)
                if ok:
                    self.assertEqual(ev.check_fast6g_adoption(Path(tmp))['speed_verdict'], adoption['speed_verdict'])
                else:
                    with self.assertRaises(RuntimeError):
                        ev.check_fast6g_adoption(Path(tmp))

    def test_adoption_must_be_committed_and_match_g2(self):
        adoption = {'speed_verdict': 'SPEED_PASS', 'speedup': 1.3, 'decision': 'adopt', 'decided_by': 'rule'}
        with tempfile.TemporaryDirectory() as tmp:
            ev = self.adoption_repo(Path(tmp), adoption, commit_adoption=False)
            with self.assertRaises(RuntimeError):
                ev.check_fast6g_adoption(Path(tmp))
        with tempfile.TemporaryDirectory() as tmp:
            ev = self.adoption_repo(Path(tmp), adoption)
            path = Path(tmp) / ev.ADOPTION
            path.write_text(json.dumps({**json.loads(path.read_text()), 'speedup': 1.4}), encoding='utf-8')
            git(Path(tmp), 'commit', '-q', '-am', 'edit')
            with self.assertRaises(RuntimeError):
                ev.check_fast6g_adoption(Path(tmp))


class GateVerdictTest(unittest.TestCase):
    WORKER = {'w': 1}

    def g0_rows(self, n=20, **counts):
        base = {'shadow_comparisons': 600, 'graph_replays': 600, 'calls': 1500, 'cache_hits': 900,
                'shadow_mismatches': 0, 'shadow_invalid': 0, 'shadow_max_abs_diff': 0.0}
        return [{'game_index': 70 + i, 'truncated': False, 'plies': 40, 'counts': {**base, **counts},
                 'worker': self.WORKER} for i in range(n)]

    def test_g0_verdict(self):
        import fast6g_gate as gate

        self.assertEqual(gate.g0_verdict(self.g0_rows(), self.WORKER)['verdict'], 'G0_PASS')
        for rows in (self.g0_rows(shadow_mismatches=1), self.g0_rows(shadow_invalid=1),
                     self.g0_rows(graph_replays=599), self.g0_rows(cache_hits=901), self.g0_rows(n=19),
                     self.g0_rows(shadow_comparisons=400, graph_replays=400, cache_hits=1100)):
            with self.subTest(counts=rows[0]['counts'], n=len(rows)):
                self.assertEqual(gate.g0_verdict(rows, self.WORKER)['verdict'], 'G0_FAIL')
        rows = self.g0_rows()
        rows[3] = {**rows[3], 'worker': {'w': 2}}
        self.assertEqual(gate.g0_verdict(rows, self.WORKER)['verdict'], 'G0_FAIL')

    @staticmethod
    def g1_row(key, records, replays=0, pid=1, worker=None):
        return {'key': key, 'run_sha256': 'r', 'moves': len(records), 'records': records,
                'vs_arena': {'move': [], 'decision': [], 'record': []}, 'counts': {'graph_replays': replays},
                'pid': pid, 'worker': worker or {'w': 1}}

    def test_g1_compare(self):
        import fast6g_gate as gate

        rec = [{'ply': 3, 'route': 'tree', 'played': [7, 7], 'tree': {'nn_calls': 10, 'prior_fallbacks': 0}},
               {'ply': 5, 'route': 'vcf', 'played': [7, 8]}]
        workers = {'fast6': {'w': 1}, 'fast6g': {'w': 1}}
        ok = {'fast6': [self.g1_row('a', rec)], 'fast6g': [self.g1_row('a', rec, replays=4)]}
        self.assertEqual(gate.g1_compare(ok, workers, 1, 2)['verdict'], 'G1_PASS')
        changed = json.loads(json.dumps(rec))
        changed[0]['tree']['nn_calls'] = 9
        missing = json.loads(json.dumps(rec))
        del missing[0]['tree']['prior_fallbacks']
        for name, passes in (
                ('counter differs', {'fast6': [self.g1_row('a', rec)], 'fast6g': [self.g1_row('a', changed, 4)]}),
                ('counter missing on both', {'fast6': [self.g1_row('a', missing)],
                                             'fast6g': [self.g1_row('a', missing, 4)]}),
                ('no replay', {'fast6': [self.g1_row('a', rec)], 'fast6g': [self.g1_row('a', rec, 0)]}),
                ('wrong size', ok)):
            with self.subTest(name=name):
                size = (1, 3) if name == 'wrong size' else (1, 2)
                self.assertEqual(gate.g1_compare(passes, workers, *size)['verdict'], 'G1_FAIL')

    def test_counted_keeps_counters(self):
        import fast6g_gate as gate

        diag = mock.Mock(v8_route='tree', v8_puct_nn_calls=12, v8_puct_prior_fallbacks=0)
        agent = mock.Mock(diagnostics=diag)
        agent.select_move.return_value = (7, 7)
        sink = []
        wrapped = gate.Counted(agent, sink)
        game = mock.Mock(history=[(1, 1)])
        self.assertEqual(wrapped.select_move(game), (7, 7))
        self.assertEqual(sink, [{'ply': 1, 'route': 'tree', 'nn_calls': 12, 'prior_fallbacks': 0}])
        self.assertIs(wrapped.diagnostics, diag)

    def g2_passes(self, counters6=None, counters6g=None, wall6=600.0, wall6g=480.0, replays=3):
        def ply():
            return {'ply': 4, 'route': 'tree', 'seconds': 0.5, 'played': [7, 7]}

        def records(mode):
            return [{'game_index': i, 'truncated': False, 'plies': [ply()], 'moves': [[7, 7]], 'runtime': mode,
                     'litev_pass': mode, 'game_seconds': 1.0} for i in range(10, 70)]

        def extra(counters, n, mode):
            c = counters or [{'ply': 4, 'route': 'tree', 'nn_calls': 5, 'prior_fallbacks': 0}]
            return {i: {'counters': c, 'counts': {'graph_replays': n}, 'pid': i % 8,
                        'worker_identity': {'pass': mode}} for i in range(10, 70)}

        passes = {'fast6': (records('fast6'), wall6, extra(counters6, 0, 'fast6')),
                  'fast6g': (records('fast6g'), wall6g, extra(counters6g, replays, 'fast6g'))}
        identities = {m: {'runtime': m, 'litev_pass': m} for m in passes}
        workers = {m: {'pass': m} for m in passes}
        return passes, identities, workers

    def test_g2_analyze(self):
        import fast6g_gate as gate

        out = gate.g2_analyze(*self.g2_passes())
        self.assertEqual((out['verdict'], out['speed_verdict']), ('G2_PASS', 'SPEED_PASS'))
        self.assertAlmostEqual(out['speedup'], 1.25)
        self.assertEqual(gate.g2_analyze(*self.g2_passes(wall6g=590.0))['speed_verdict'], 'SPEED_LOW')
        bad = [{'ply': 4, 'route': 'tree', 'nn_calls': 6, 'prior_fallbacks': 0}]
        none = [{'ply': 4, 'route': 'tree', 'nn_calls': None, 'prior_fallbacks': 0}]
        for name, args in (('counter differs', self.g2_passes(counters6g=bad)),
                           ('counter missing on both', self.g2_passes(counters6=none, counters6g=none)),
                           ('no replays', self.g2_passes(replays=0))):
            with self.subTest(name=name):
                out = gate.g2_analyze(*args)
                self.assertEqual(out['verdict'], 'G2_FAIL')
                self.assertNotIn('speedup', out)
        passes, identities, workers = self.g2_passes()
        passes['fast6g'][0][5]['moves'] = [[8, 8]]
        self.assertEqual(gate.g2_analyze(passes, identities, workers)['failure'], 'equality')


if __name__ == '__main__':
    unittest.main()
