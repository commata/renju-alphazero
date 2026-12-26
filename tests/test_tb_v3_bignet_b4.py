"""BIGNET-B4-1 factory (analysis.tb_v3_bignet_b4): gate rows, the role table, certification, side info and the
runtime bindings a worker holds. The agent construction is stubbed (``_build``) and the role table runs on stand-in
models (no checkpoint); the runtime bindings are installed for real in a subprocess per runtime (CPU)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analysis import tb_v3_bignet as bn  # noqa: E402
from analysis import tb_v3_bignet_b4 as b4f  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

N3, B1B, V, PV = 'n' * 64, 'b' * 64, 'v' * 64, 'p' * 64
IDENT = {'policy_checkpoint_sha256': N3, 'policy_metadata_sha256': 'm' * 64, 'value_checkpoint_sha256': B1B,
         'value_metadata_sha256': 'w' * 64}
LINEAGE = {'n3_policy': '/runs/n3.pt', 'n3_policy_checkpoint_sha256': N3, 'b1b_value_checkpoint_sha256': B1B}


class FakeBase:
    def __init__(self, sims=400, tactical=800):
        self.simulations, self.tactical_simulations = sims, tactical


class FakeAgent:
    def __init__(self):
        self.base = FakeBase()


class GateTest(unittest.TestCase):
    def test_gate_table_is_the_draft(self):
        R = ('fast5', 'fast6', 'fast7g')
        self.assertEqual(b4f.GATE, {
            'prepare': {'champion': ('fast6',)}, 'g0': {'champion': ('fast6',)}, 'g7': {'champion': ('fast7g',)},
            'selfplay': {'champion': ('fast6', 'fast7g')}, 'r1': {'v': R, 'pv': R},
            'arena': {'champion': R, 'v': R, 'pv': R}})
        self.assertEqual(b4f.CERT_STAGES, ('prepare', 'g0', 'selfplay', 'arena'))
        self.assertEqual((b4f.FACTOR, b4f.budget()['simulations'], b4f.budget()['tactical_simulations']),
                         (8, 400, 800))
        self.assertFalse(b4f.CANONICAL)

    def test_check_gate(self):
        b4f.check_gate('g7', 'champion', 'fast7g')
        for stage, role, rt in (('g7', 'champion', 'fast6'), ('selfplay', 'champion', 'fast5'),
                                ('r1', 'champion', 'fast6'), ('prepare', 'v', 'fast6')):
            with self.subTest(stage=stage, role=role, runtime=rt):
                with self.assertRaisesRegex(ValueError, 'not allowed'):
                    b4f.check_gate(stage, role, rt)
        with self.assertRaisesRegex(ValueError, 'stage'):
            b4f.check_gate('arena-v', 'v', 'fast6')


class MakeAgentTest(unittest.TestCase):
    def make(self, stage, role, runtime, certified=frozenset()):
        with mock.patch.object(b4f, '_build', return_value=(FakeAgent(), dict(IDENT))), \
                mock.patch.object(b4f, 'runtime_hash', return_value='h' * 64):
            return b4f.make_agent(stage, role, runtime, 'p', 'v', 1, 'cpu', expected=IDENT, lineage=LINEAGE,
                                  certified=certified)

    def key(self, runtime):
        return bn.cert_key(IDENT, runtime, 'h' * 64, 8)

    def test_every_gate_row(self):
        for stage, rows in b4f.GATE.items():
            for role in b4f.ROLES:
                for rt in b4f.RUNTIMES:
                    allowed = rt in rows.get(role, ())
                    with self.subTest(stage=stage, role=role, runtime=rt):
                        if not allowed:
                            with self.assertRaises(ValueError):
                                self.make(stage, role, rt, frozenset([self.key(rt)]))
                            continue
                        a = self.make(stage, role, rt, frozenset([self.key(rt)]))
                        self.assertFalse(a.uncertified)
                        self.assertEqual((a.bignet['stage'], a.bignet['role'], a.bignet['budget']),
                                         (stage, role, [400, 800]))

    def test_certification(self):
        with self.assertRaisesRegex(ValueError, 'not certified'):
            self.make('selfplay', 'champion', 'fast7g')
        with self.assertRaisesRegex(ValueError, 'not certified'):        # the fast6 key does not cover fast7g
            self.make('selfplay', 'champion', 'fast7g', frozenset([self.key('fast6')]))
        with self.assertRaisesRegex(ValueError, 'not certified'):
            self.make('arena', 'v', 'fast6')
        self.assertFalse(self.make('arena', 'v', 'fast5').uncertified)   # fast5 needs no key
        g7 = self.make('g7', 'champion', 'fast7g')                        # the certification run itself: marked
        self.assertTrue(g7.uncertified and g7.bignet['uncertified'])
        self.assertTrue(self.make('r1', 'pv', 'fast6').uncertified)

    def test_key_is_b2s(self):
        a = self.make('g0', 'champion', 'fast6', frozenset([self.key('fast6')]))
        self.assertEqual(a.bignet['cert_key'], bn.cert_key(IDENT, 'fast6', 'h' * 64, 8))
        self.assertEqual(b4f.cert_key(IDENT, 'fast6', 'h' * 64), a.bignet['cert_key'])

    def test_side_info(self):
        info = b4f.side_info(self.make('arena', 'pv', 'fast5'))
        self.assertEqual(set(info), {'role', 'models', 'budget', 'runtime', 'runtime_hash', 'factor', 'cert_key',
                                     'model_hash'})
        self.assertEqual((info['role'], info['budget'], info['runtime'], info['factor']),
                         ('pv', [400, 800], 'fast5', 8))
        self.assertEqual(info['model_hash'], bn.model_hash(IDENT))

    def test_runtime_hash_of_fast7g_is_fast7gs(self):
        from analysis import tb_v3_fast7g

        with mock.patch.object(tb_v3_fast7g, 'runtime_hash', return_value='7' * 64) as rh:
            self.assertEqual(b4f.runtime_hash('fast7g', 'cuda'), '7' * 64)
            rh.assert_called_once_with('cuda')
        with self.assertRaisesRegex(ValueError, 'runtime'):
            b4f.runtime_hash('fast7', 'cuda')


@unittest.skipUnless(HAS_TORCH, 'torch')
class RoleTableTest(unittest.TestCase):
    """Draft 6.1 role table on stand-in models: the file identities, the trunk check and N3 are patched."""

    def models(self, role, policy_meta=None, value_meta=None, value_head=(8, 128), channels=128):
        from hybrid.h4_policy import RootPolicy
        from hybrid.h6_value_leaf import ValueLeaf
        from model.config import ModelConfig

        policy, leaf = object.__new__(RootPolicy), object.__new__(ValueLeaf)
        policy.checkpoint, leaf.checkpoint = '/runs/p.pt', '/runs/v.pt'
        policy.model = mock.Mock(config=ModelConfig(channels=channels, blocks=10))
        leaf.model = mock.Mock(config=ModelConfig(channels=channels, blocks=10, value_channels=value_head[0],
                                                  value_hidden=value_head[1]))
        policy.meta = policy_meta or {}
        meta = {'trunk_frozen': True, 'policy_head_frozen': True, 'parent_h3_checkpoint_sha256': N3}
        if role in ('v', 'pv'):
            meta['parent_value_checkpoint_sha256'] = B1B
        leaf.meta = {**meta, **(value_meta or {})}
        return policy, leaf

    def check(self, role, policy, leaf, identity):
        leaf.sha256 = identity['value_checkpoint_sha256']
        n3 = mock.Mock(model='n3-model')
        with mock.patch.object(bn, 'model_identity', side_effect=lambda p, v: identity if p == '/runs/p.pt'
                               else {**identity, 'policy_checkpoint_sha256': N3}), \
                mock.patch.object(bn, 'check_trunk') as trunk, mock.patch.object(b4f, 'n3_policy', return_value=n3):
            b4f._N3.clear()
            out = b4f.check_models(role, policy, leaf, '/runs/p.pt', '/runs/v.pt', LINEAGE)
        return out, trunk

    def test_champion(self):
        out, trunk = self.check('champion', *self.models('champion'), IDENT)
        self.assertEqual((out['policy_arch'], out['value_head']), ([128, 10], [8, 128]))
        self.assertIsNot(trunk.call_args[0][0], 'n3-model')               # champion: its own policy (N3)
        with self.assertRaisesRegex(ValueError, 'champion value is not B1 b'):
            self.check('champion', *self.models('champion'), {**IDENT, 'value_checkpoint_sha256': V})

    def test_v(self):
        self.check('v', *self.models('v'), {**IDENT, 'value_checkpoint_sha256': V})
        with self.assertRaisesRegex(ValueError, 'warm-started from B1 b'):
            self.check('v', *self.models('v', value_meta={'parent_value_checkpoint_sha256': V}),
                       {**IDENT, 'value_checkpoint_sha256': V})
        with self.assertRaisesRegex(ValueError, 'policy is not N3'):
            self.check('v', *self.models('v'), {**IDENT, 'policy_checkpoint_sha256': PV})

    def test_pv(self):
        good = {'parent_checkpoint_sha256': N3, 'teacher_checkpoint_sha256': N3}
        ident = {**IDENT, 'policy_checkpoint_sha256': PV, 'value_checkpoint_sha256': V}
        out, trunk = self.check('pv', *self.models('pv', policy_meta=good), ident)
        self.assertEqual(trunk.call_args[0][0], 'n3-model')               # the value trunk is N3's, not PV's
        with self.assertRaisesRegex(ValueError, 'parent and teacher N3'):
            self.check('pv', *self.models('pv', policy_meta={**good, 'teacher_checkpoint_sha256': PV}), ident)
        with self.assertRaisesRegex(ValueError, 'PV value is neither B1 b'):
            self.check('pv', *self.models('pv', policy_meta=good, value_meta={'parent_value_checkpoint_sha256': V}),
                       ident)
        no_parent = self.models('pv', policy_meta=good)
        no_parent[1].meta.pop('parent_value_checkpoint_sha256')
        self.check('pv', *no_parent, {**ident, 'value_checkpoint_sha256': B1B})   # V absent: PV keeps B1 b

    def test_every_role_needs_the_shapes_and_the_n3_trunk_parent(self):
        for role in b4f.ROLES:
            with self.subTest(role=role):
                with self.assertRaisesRegex(ValueError, 'value head'):
                    self.check(role, *self.models(role, value_head=(1, 64)), IDENT)
                with self.assertRaisesRegex(ValueError, 'trunk parent'):
                    self.check(role, *self.models(role, value_meta={'parent_h3_checkpoint_sha256': PV}), IDENT)
                with self.assertRaisesRegex(ValueError, 'frozen trunk'):
                    self.check(role, *self.models(role, value_meta={'trunk_frozen': False}), IDENT)


@unittest.skipUnless(HAS_TORCH, 'torch')
class WorkerBindingTest(unittest.TestCase):
    """Each runtime installed for real in a fresh process: the worker identity read from the bindings is the one the
    stage tool expects (fast5 / fast6 hold no fast7 part; fast7g holds fast5, fast6 and every fast7 part)."""

    def test_install_each_runtime(self):
        code = ('import json, sys; import bignet_b4 as b; rt = sys.argv[1]; b._init_worker(rt); '
                'print(json.dumps([b.worker_identity("cpu"), b.runtime_worker(rt, "cpu")]))')
        env = {'PYTHONPATH': f'{ROOT / "src"}:{ROOT / "scripts"}', 'PATH': '/usr/bin:/bin'}
        for rt in b4f.RUNTIMES:
            with self.subTest(runtime=rt):
                out = subprocess.run([sys.executable, '-c', code, rt], cwd=ROOT, env=env, capture_output=True,
                                     text=True, timeout=600)
                if out.returncode != 0 and 'build' in out.stderr and 'native' in out.stderr:
                    self.skipTest(f'native cores not built: {out.stderr[-200:]}')
                self.assertEqual(out.returncode, 0, out.stderr[-2000:])
                import json
                got, want = json.loads(out.stdout.strip().splitlines()[-1])
                self.assertEqual(got, want)
                self.assertEqual(got['fast7_parts'] != [], rt == 'fast7g')


if __name__ == '__main__':
    unittest.main()
