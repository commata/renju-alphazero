"""BIGNET-B3-1 factory (analysis.tb_v3_bignet_b3): budget table, gate rows, pair check, certification and side info.
The agent construction is stubbed (``_build``); building a real agent needs the frozen runtimes (desktop)."""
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
from analysis import tb_v3_bignet_b3 as b3f  # noqa: E402

IDENT = {k: c * 64 for k, c in zip(bn.MODEL_KEYS, 'abcd')}


class FakeBase:
    def __init__(self, sims, tactical):
        self.simulations, self.tactical_simulations = sims, tactical


class FakeAgent:
    def __init__(self, factor):
        b = b3f.budget(factor)
        self.base = FakeBase(b['simulations'], b['tactical_simulations'])


def models(pair='big'):
    return {**IDENT, **b3f.PAIRS[pair]}


class BudgetTest(unittest.TestCase):
    def test_factors(self):
        self.assertEqual(b3f.FACTORS, (8, 24, 28, 32, 36))
        self.assertEqual([b3f.budget(k)['simulations'] for k in b3f.FACTORS], [400, 1200, 1400, 1600, 1800])
        self.assertEqual(b3f.budget(36)['tactical_simulations'], 3600)
        for k in (1, 12, 16, 40):
            with self.assertRaisesRegex(ValueError, 'factor'):
                b3f.budget(k)

    def test_agent_config_merges_the_budget_once(self):
        cfg = b3f.agent_config(32)
        self.assertEqual((cfg['simulations'], cfg['tactical_simulations']), (1600, 3200))
        self.assertEqual({k: v for k, v in b3f.agent_config(8).items()}, bn.agent_config(8))  # k = 8 is B2's agent

    def test_check_budget(self):
        b3f.check_budget(FakeAgent(28), 28)
        with self.assertRaisesRegex(RuntimeError, 'simulations'):
            b3f.check_budget(FakeAgent(8), 28)


class GateTest(unittest.TestCase):
    def test_gate_table_is_the_draft(self):
        H = (24, 28, 32, 36)
        self.assertEqual(b3f.GATE, {
            'prepare': {'big': {'fast6': (8,)}},
            'g0': {'big': {'fast6': (8,)}, 'h3c5': {'fast6': (8,)}},
            'calibrate': {'big': {'fast6': (8,)}, 'h3c5': {'fast6': H}},
            'r1': {'h3c5': {'fast5': H, 'fast6': H}},
            'arena-s': {'big': {'fast5': (8,), 'fast6': (8,)}, 'h3c5': {'fast5': (8,), 'fast6': (8,)}},
            'arena-t': {'big': {'fast5': (8,), 'fast6': (8,)}, 'h3c5': {'fast5': H, 'fast6': H}}})

    def test_check_pair(self):
        b3f.check_pair('big', models('big'))
        b3f.check_pair('h3c5', models('h3c5'))
        with self.assertRaisesRegex(ValueError, 'pair big'):
            b3f.check_pair('big', models('h3c5'))
        with self.assertRaisesRegex(ValueError, 'pair h3c5'):
            b3f.check_pair('h3c5', {**models('h3c5'), 'value_head': [8, 128]})   # H3 + B1 a is not in B3


class MakeAgentTest(unittest.TestCase):
    def make(self, stage, pair, runtime, factor, certified=frozenset()):
        with mock.patch.object(b3f, '_build', return_value=(FakeAgent(factor), models(pair))), \
                mock.patch.object(bn, 'runtime_hash', return_value='h' * 64):
            return b3f.make_agent(stage, pair, runtime, factor, 'p', 'v', 1, 'cpu', expected=IDENT,
                                  certified=certified)

    def key(self, pair, runtime, factor):
        return bn.cert_key(models(pair), runtime, 'h' * 64, factor)

    def test_every_gate_row(self):
        for stage, rows in b3f.GATE.items():
            for pair in b3f.PAIRS:
                for runtime in b3f.RUNTIMES:
                    for k in b3f.FACTORS:
                        allowed = k in rows.get(pair, {}).get(runtime, ())
                        cert = frozenset([self.key(pair, runtime, k)])
                        with self.subTest(stage=stage, pair=pair, runtime=runtime, k=k):
                            if not allowed:
                                with self.assertRaisesRegex(ValueError, 'not allowed'):
                                    self.make(stage, pair, runtime, k, cert)
                                continue
                            a = self.make(stage, pair, runtime, k, cert)
                            self.assertFalse(a.uncertified)
                            self.assertEqual((a.bignet['stage'], a.bignet['pair'], a.bignet['budget']),
                                             (stage, pair, [50 * k, 100 * k]))
        with self.assertRaisesRegex(ValueError, 'stage'):
            self.make('measure', 'big', 'fast6', 8)

    def test_arena_fast6_needs_its_key(self):
        with self.assertRaisesRegex(ValueError, 'not certified'):
            self.make('arena-t', 'h3c5', 'fast6', 32)
        with self.assertRaisesRegex(ValueError, 'not certified'):        # a key of another budget does not count
            self.make('arena-t', 'h3c5', 'fast6', 32, frozenset([self.key('h3c5', 'fast6', 28)]))
        self.assertFalse(self.make('arena-t', 'h3c5', 'fast5', 32).uncertified)
        a = self.make('calibrate', 'h3c5', 'fast6', 32)                  # timing only: marked, not refused
        self.assertTrue(a.uncertified and a.bignet['uncertified'])
        self.assertTrue(self.make('r1', 'h3c5', 'fast6', 32).uncertified)

    def test_key_is_b2s_at_factor_8(self):
        a = self.make('g0', 'big', 'fast6', 8)
        self.assertEqual(a.bignet['cert_key'], bn.cert_key(IDENT, 'fast6', 'h' * 64, 8))

    def test_side_info(self):
        a = self.make('arena-s', 'big', 'fast5', 8)
        info = b3f.side_info(a)
        self.assertEqual(set(info), {'models', 'budget', 'runtime', 'runtime_hash', 'factor', 'cert_key',
                                     'model_hash'})
        self.assertEqual(info['models'], IDENT)
        self.assertEqual((info['budget'], info['runtime'], info['factor']), ([400, 800], 'fast5', 8))
        self.assertEqual(info['model_hash'], bn.model_hash(IDENT))

    def test_not_canonical(self):
        self.assertFalse(b3f.CANONICAL)
        self.assertFalse(self.make('arena-s', 'big', 'fast5', 8).bignet['canonical'])


if __name__ == '__main__':
    unittest.main()
