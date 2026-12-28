"""BIGNET-VR-1 factory (analysis.tb_v3_bignet_vr): gate rows, the role mapping onto the B4 role table (``vw`` as
B4's ``v``), certification and side info. The agent construction is stubbed (``tb_v3_bignet_b4._build``); the role
table itself is the B4 factory's (tested there)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analysis import tb_v3_bignet as bn  # noqa: E402
from analysis import tb_v3_bignet_b4 as b4f  # noqa: E402
from analysis import tb_v3_bignet_vr as vrf  # noqa: E402

N3, B1B, VW = 'n' * 64, 'b' * 64, 'v' * 64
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
        R = ('fast5', 'fast7g')
        self.assertEqual(vrf.GATE, {'prepare': {'champion': ('fast7g',)}, 'g0': {'champion': ('fast7g',)},
                                    'r1': {'vw': R}, 'arena': {'champion': R, 'vw': R}})
        self.assertEqual(vrf.CERT_STAGES, ('prepare', 'g0', 'arena'))
        self.assertEqual(vrf.ROLES, ('champion', 'vw'))
        self.assertEqual(vrf.B4_ROLE, {'champion': 'champion', 'vw': 'v'})
        self.assertEqual((vrf.FACTOR, vrf.budget()['simulations'], vrf.budget()['tactical_simulations']),
                         (8, 400, 800))
        self.assertFalse(vrf.CANONICAL)
        self.assertNotIn('fast6', vrf.RUNTIMES)

    def test_check_gate(self):
        vrf.check_gate('g0', 'champion', 'fast7g')
        for stage, role, rt in (('g0', 'champion', 'fast5'), ('r1', 'champion', 'fast7g'), ('prepare', 'vw', 'fast7g'),
                                ('arena', 'vw', 'fast6'), ('arena', 'v', 'fast7g')):
            with self.subTest(stage=stage, role=role, runtime=rt):
                with self.assertRaisesRegex(ValueError, 'not allowed'):
                    vrf.check_gate(stage, role, rt)
        for stage in ('g7', 'selfplay', 'arena-dev'):
            with self.assertRaisesRegex(ValueError, 'stage'):
                vrf.check_gate(stage, 'champion', 'fast7g')

    def test_runtimes_refused(self):
        for fn in (lambda: vrf.runtime_hash('fast6', 'cuda'), lambda: vrf.install('fast6'),
                   lambda: vrf.check_runtime('fast6')):
            with self.assertRaisesRegex(ValueError, 'runtime'):
                fn()


class MakeAgentTest(unittest.TestCase):
    def make(self, stage, role, runtime, certified=frozenset()):
        with mock.patch.object(b4f, '_build', return_value=(FakeAgent(), dict(IDENT))) as build, \
                mock.patch.object(b4f, 'check_runtime'), \
                mock.patch.object(b4f, 'runtime_hash', return_value='h' * 64):
            agent = vrf.make_agent(stage, role, runtime, 'p', 'v', 1, 'cpu', expected=IDENT, lineage=LINEAGE,
                                   certified=certified)
        self.last_build = build
        return agent

    def key(self, runtime):
        return bn.cert_key(IDENT, runtime, 'h' * 64, 8)

    def test_every_gate_row(self):
        for stage, rows in vrf.GATE.items():
            for role in vrf.ROLES:
                for rt in vrf.RUNTIMES:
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
                        self.assertEqual(self.last_build.call_args[0][0], vrf.B4_ROLE[role])  # vw built as B4's v

    def test_certification(self):
        with self.assertRaisesRegex(ValueError, 'not certified'):
            self.make('g0', 'champion', 'fast7g')
        with self.assertRaisesRegex(ValueError, 'not certified'):
            self.make('prepare', 'champion', 'fast7g', frozenset([self.key('fast5')]))
        with self.assertRaisesRegex(ValueError, 'not certified'):
            self.make('arena', 'vw', 'fast7g')
        self.assertFalse(self.make('arena', 'vw', 'fast5').uncertified)    # fast5 needs no key
        r1 = self.make('r1', 'vw', 'fast7g')                                # the runtime under test: marked
        self.assertTrue(r1.uncertified and r1.bignet['uncertified'])
        self.assertFalse(self.make('r1', 'vw', 'fast5').uncertified)

    def test_key_is_b4s(self):
        a = self.make('g0', 'champion', 'fast7g', frozenset([self.key('fast7g')]))
        self.assertEqual(a.bignet['cert_key'], b4f.cert_key(IDENT, 'fast7g', 'h' * 64))
        self.assertEqual(vrf.cert_key(IDENT, 'fast7g', 'h' * 64), a.bignet['cert_key'])

    def test_side_info_records_vw(self):
        info = vrf.side_info(self.make('arena', 'vw', 'fast5'))
        self.assertEqual((info['role'], info['budget'], info['runtime'], info['factor']),
                         ('vw', [400, 800], 'fast5', 8))
        self.assertEqual(info['model_hash'], bn.model_hash(IDENT))

    def test_check_models_maps_vw(self):
        with mock.patch.object(b4f, 'check_models', return_value={'ok': 1}) as cm:
            self.assertEqual(vrf.check_models('vw', 'p', 'l', 'pp', 'vp', LINEAGE), {'ok': 1})
            self.assertEqual(cm.call_args[0][0], 'v')
            vrf.check_models('champion', 'p', 'l', 'pp', 'vp', LINEAGE)
            self.assertEqual(cm.call_args[0][0], 'champion')
        with self.assertRaisesRegex(ValueError, 'role'):
            vrf.check_models('pv', 'p', 'l', 'pp', 'vp', LINEAGE)


if __name__ == '__main__':
    unittest.main()
