"""BIGNET-B2-1 factory (analysis.tb_v3_bignet): budget, model checks, certification key and the entry points. Tiny
CPU checkpoints only; building a real agent needs the frozen runtimes (desktop, AGENTS.md 2.10)."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analysis import tb_v3_bignet as bn  # noqa: E402

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

IDENT = {k: c * 64 for k, c in zip(bn.MODEL_KEYS, 'abcd')}


def write_pair(root: Path, *, channels=64, blocks=4, head=(8, 128), parent='policy', frozen=True, change_trunk=False,
               value_channels=None, value_blocks=None):
    """A policy checkpoint (RootPolicy layout) and a value checkpoint on its trunk (ValueLeaf layout)."""
    from model.checkpoint import save_checkpoint
    from model.config import ModelConfig
    from model.network import PolicyValueNet

    torch.manual_seed(1)
    policy = PolicyValueNet(ModelConfig(channels=channels, blocks=blocks)).eval()
    pdir, vdir = root / 'p', root / 'v'
    pdir.mkdir(parents=True, exist_ok=True)
    vdir.mkdir(parents=True, exist_ok=True)
    ppath = pdir / 'best.pt'
    save_checkpoint(ppath, policy)
    (pdir / 'best.json').write_text(json.dumps({'policy_trained': True, 'value_trained': False,
                                                'config': {'channels': channels, 'blocks': blocks}}), encoding='utf-8')
    vc = ModelConfig(channels=value_channels or channels, blocks=value_blocks or blocks, value_channels=head[0],
                     value_hidden=head[1])
    torch.manual_seed(2)
    value = PolicyValueNet(vc).eval()
    if vc.channels == channels and vc.blocks == blocks:
        state = value.state_dict()
        for k, v in policy.state_dict().items():
            if k.startswith(bn.FROZEN_PREFIXES):
                state[k] = v.clone()
        if change_trunk:
            k = next(k for k in state if k.startswith('trunk.') and state[k].is_floating_point())
            state[k] = state[k] + 1e-6
        value.load_state_dict(state)
    vpath = vdir / 'best.pt'
    save_checkpoint(vpath, value)
    from analysis import tb_v3_net
    psha = tb_v3_net.model_identity(ppath, ppath)['policy_checkpoint_sha256']
    meta = {'stage': 'H6-2a', 'value_trained': True, 'trunk_frozen': frozen, 'policy_head_frozen': True,
            'model_config': asdict(vc), 'parent_h3_checkpoint_sha256': psha if parent == 'policy' else 'e' * 64}
    (vdir / 'best.json').write_text(json.dumps(meta), encoding='utf-8')
    return str(ppath), str(vpath)


class BudgetTest(unittest.TestCase):
    def test_factors(self):
        self.assertEqual(bn.budget(1), {'simulations': 50, 'tactical_simulations': 100})
        self.assertEqual(bn.budget(24), {'simulations': 1200, 'tactical_simulations': 2400})
        for k in (0, 2, 7, 32, '8'):
            with self.assertRaisesRegex(ValueError, 'budget factor'):
                bn.budget(k)

    def test_agent_config_merges_the_budget_once(self):
        from analysis import tb_v2_value

        for k in bn.FACTORS:
            config = bn.agent_config(k)
            self.assertEqual((config['simulations'], config['tactical_simulations']), (50 * k, 100 * k))
            for key, value in tb_v2_value.TB_V2_VALUE.items():
                if key not in bn.BASE:
                    self.assertEqual(config[key], value)

    def test_check_budget(self):
        agent = mock.Mock(spec=['base'])
        agent.base = mock.Mock(simulations=400, tactical_simulations=800)
        bn.check_budget(agent, 8)
        with self.assertRaisesRegex(RuntimeError, 'simulations'):
            bn.check_budget(agent, 12)

    def test_gate_table_is_the_draft(self):
        self.assertEqual(bn.GATE, {'prepare': {'fast5': (8,), 'fast6': (8,)},
                                   'g0': {'fast5': (1, 8), 'fast6': (8,)},
                                   'r1': {'fast5': (8,), 'fast6': (8,)},
                                   'measure': {'fast5': (8, 12, 16, 24), 'fast6': (8, 12, 16, 24)}})
        self.assertFalse(bn.CANONICAL)


class CertKeyTest(unittest.TestCase):
    def test_every_field_changes_the_key(self):
        base = bn.cert_key(IDENT, 'fast6', 'h' * 64, 8)
        self.assertEqual(base, bn.cert_key(dict(reversed(list(IDENT.items()))), 'fast6', 'h' * 64, 8))
        for k in bn.MODEL_KEYS:
            self.assertNotEqual(base, bn.cert_key({**IDENT, k: 'f' * 64}, 'fast6', 'h' * 64, 8))
        self.assertNotEqual(base, bn.cert_key(IDENT, 'fast5', 'h' * 64, 8))
        self.assertNotEqual(base, bn.cert_key(IDENT, 'fast6', 'i' * 64, 8))
        self.assertNotEqual(base, bn.cert_key(IDENT, 'fast6', 'h' * 64, 12))
        self.assertEqual(base, bn.cert_key({**IDENT, 'extra': 1}, 'fast6', 'h' * 64, 8))

    def test_check_expected(self):
        bn.check_expected(dict(IDENT, policy_arch=[64, 4]), IDENT)
        with self.assertRaisesRegex(ValueError, 'differ'):
            bn.check_expected({**IDENT, 'value_checkpoint_sha256': 'f' * 64}, IDENT)
        with self.assertRaisesRegex(ValueError, 'exactly'):
            bn.check_expected(IDENT, {k: IDENT[k] for k in bn.MODEL_KEYS[:3]})


@unittest.skipUnless(HAS_TORCH, 'torch')
class ModelCheckTest(unittest.TestCase):
    def setUp(self):
        bn._TRUNK.clear()
        bn._MODELS.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()
        bn._TRUNK.clear()
        bn._MODELS.clear()

    def check(self, sub, **kw):
        p, v = write_pair(self.root / sub, **kw)
        policy, leaf = bn.loaded(p, v, 'cpu')
        return bn.check_models(policy, leaf, p, v)

    def test_good_pair(self):
        got = self.check('ok')
        self.assertEqual((got['policy_arch'], got['value_head']), ([64, 4], [8, 128]))
        self.assertEqual(set(got) - {'policy_arch', 'value_head'}, set(bn.MODEL_KEYS))
        got = self.check('h1', head=(1, 64))
        self.assertEqual(got['value_head'], [1, 64])

    def test_refusals(self):
        cases = (('head', {'head': (16, 128)}, 'value head'),
                 ('arch', {'channels': 32, 'blocks': 2}, 'policy network'),
                 ('pair', {'value_channels': 32, 'value_blocks': 2}, 'differ in'),
                 ('parent', {'parent': 'other'}, 'parent policy'),
                 ('frozen', {'frozen': False}, 'frozen trunk'),
                 ('trunk', {'change_trunk': True}, "not its policy's tensor"))
        for sub, kw, msg in cases:
            with self.subTest(sub), self.assertRaisesRegex(ValueError, msg):
                self.check(sub, **kw)

    def test_paths_must_be_the_loaded_files(self):
        p, v = write_pair(self.root / 'a')
        p2, v2 = write_pair(self.root / 'b')
        policy, leaf = bn.loaded(p, v, 'cpu')
        with self.assertRaisesRegex(ValueError, 'not loaded from'):
            bn.check_models(policy, leaf, p2, v)
        with self.assertRaisesRegex(ValueError, 'both checkpoint paths'):
            bn.check_models(policy, leaf, None, v)
        with self.assertRaisesRegex(TypeError, 'RootPolicy'):
            bn.check_models(object(), leaf, p, v)


class EntryPointTest(unittest.TestCase):
    def agent(self, runtime, factor, key='k'):
        a = mock.Mock()
        a.bignet = {'runtime': runtime, 'factor': factor, 'cert_key': key, 'model_hash': 'm'}
        return a

    def test_gate_stage_table(self):
        for stage, table in bn.GATE.items():
            for runtime in bn.RUNTIMES:
                for k in bn.FACTORS:
                    with mock.patch.object(bn, '_build', return_value=self.agent(runtime, k)):
                        if k in table.get(runtime, ()):
                            a = bn.make_gate_agent(stage, runtime, k, 'p', 'v', 1, 'cpu', expected=IDENT)
                            self.assertEqual(a.uncertified, runtime == 'fast6')
                            self.assertEqual(a.bignet['stage'], stage)
                        else:
                            with self.assertRaisesRegex(ValueError, 'not allowed'):
                                bn.make_gate_agent(stage, runtime, k, 'p', 'v', 1, 'cpu', expected=IDENT)
        with self.assertRaisesRegex(ValueError, 'stage'):
            bn.make_gate_agent('agent', 'fast5', 8, 'p', 'v', 1, 'cpu', expected=IDENT)

    def test_gate_certified_fast6(self):
        with mock.patch.object(bn, '_build', return_value=self.agent('fast6', 8, 'key')):
            a = bn.make_gate_agent('measure', 'fast6', 8, 'p', 'v', 1, 'cpu', expected=IDENT,
                                   certified=frozenset(['key']))
        self.assertFalse(a.uncertified)

    def test_make_agent(self):
        kw = dict(expected=IDENT, allowed_models=frozenset(['m']), passed=frozenset(['key']), g0_passed=True)
        with mock.patch.object(bn, '_build', return_value=self.agent('fast6', 8, 'key')):
            self.assertFalse(bn.make_agent('fast6', 8, 'p', 'v', 1, 'cpu', **kw).uncertified)
            with self.assertRaisesRegex(ValueError, 'allowed model'):    # review m2: fast6 checks the model too
                bn.make_agent('fast6', 8, 'p', 'v', 1, 'cpu', **{**kw, 'allowed_models': frozenset()})
        with mock.patch.object(bn, '_build', return_value=self.agent('fast6', 12, 'other')):
            with self.assertRaisesRegex(ValueError, 'not certified'):
                bn.make_agent('fast6', 12, 'p', 'v', 1, 'cpu', **kw)
        with mock.patch.object(bn, '_build', return_value=self.agent('fast5', 8)):
            bn.make_agent('fast5', 8, 'p', 'v', 1, 'cpu', **kw)
            with self.assertRaisesRegex(ValueError, 'allowed model'):
                bn.make_agent('fast5', 8, 'p', 'v', 1, 'cpu', **{**kw, 'allowed_models': frozenset()})
            with self.assertRaisesRegex(ValueError, 'G0'):
                bn.make_agent('fast5', 8, 'p', 'v', 1, 'cpu', **{**kw, 'g0_passed': False})
            with self.assertRaisesRegex(ValueError, 'factor'):
                bn.make_agent('fast5', 1, 'p', 'v', 1, 'cpu', **kw)

    def test_runtime_names(self):
        with self.assertRaisesRegex(ValueError, 'runtime'):
            bn.check_runtime('fast4')
        with self.assertRaisesRegex(ValueError, 'runtime'):
            bn.runtime_hash('fast6g', 'cpu')


if __name__ == '__main__':
    unittest.main()
