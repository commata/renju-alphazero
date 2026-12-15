"""VALUE-HEAD-1 tools (scripts/value_head.py, analysis.tb_v3_head_net, hybrid.value_head_seeds): the parts that run
without the real models or a GPU. The engine stages run only on the desktop (AGENTS.md 2.10)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import value_head as vh  # noqa: E402
from analysis import tb_v3_head_net as net  # noqa: E402
from hybrid import value_head_seeds as seeds  # noqa: E402

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

C5 = '4e28a62a4a31e462ea116a28d625a80bf2833fdcb30dccbd308b7271c2803024'
H8 = 'c' * 64


class SeedsTest(unittest.TestCase):
    def test_registry_has_no_conflict_in_this_checkout(self):
        self.assertEqual({k: v for k, v in seeds.conflicts(ROOT).items() if v}, {})

    def test_seed_values(self):
        self.assertEqual(seeds.RECERT_SEED, 8800)
        self.assertEqual(seeds.RECERT_INDICES, range(10, 70))
        self.assertEqual(seeds.arena_seeds(), {9141, 9142, 9143, 9144})
        self.assertEqual([lb for lb, _ in seeds.SUITE_ORDER], ['vh-a', 'vh-b'])

    def test_seeds_differ_from_learn_scale(self):
        from hybrid import learn_scale_seeds as lss

        self.assertFalse(seeds.arena_seeds() & lss.arena_seeds())
        self.assertNotEqual(seeds.BOOTSTRAP_SEED, lss.BOOTSTRAP_SEED)


class ContractTest(unittest.TestCase):
    def test_contract_body(self):
        body = vh.contract_body(ROOT)
        self.assertEqual(set(body), vh.KEYS)
        self.assertEqual(body['approved'], {s: False for s in vh.APPROVALS})
        self.assertEqual(body['start']['value']['value_checkpoint_sha256'], C5)
        self.assertEqual(body['stages'], vh.APPROVAL)
        self.assertEqual(body['rules']['holm_levels'], [0.0125, 0.025])
        paths = [r['path'] for r in body['sources']]
        for rel in ('scripts/value_head.py', 'src/analysis/tb_v3_head_net.py', 'src/hybrid/value_head_seeds.py',
                    'scripts/learn_scale.py', 'scripts/value_diag.py'):
            self.assertIn(rel, paths)
        excluded = [r['path'] for r in body['suites']['exclude']['sources']]
        self.assertIn('docs/h7r/suites/O1-ls-a.json', excluded)
        self.assertIn('docs/h7r/suites/O1-ls-b.json', excluded)
        self.assertIn(vh.ls.CONTRACT, excluded)

    def _write(self, tmp: Path, approved: dict, **change) -> Path:
        body = vh.contract_body(ROOT)
        body['approved'] = approved
        for k, v in change.items():
            body[k] = v
        path = tmp / 'c.json'
        path.write_text(json.dumps(body), encoding='utf-8')
        return path

    def test_load_contract_approval_order_and_stage_map(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(vh, 'committed', return_value=True):
            ok = {s: s in ('prepare', 'suites', 'train') for s in vh.APPROVALS}
            c, _, _ = vh.load_contract(self._write(Path(tmp), ok), ROOT, 'recert')
            self.assertTrue(c['approved']['train'])
            for stage in ('arena-h8', 'arena-h16', 'judge'):
                with self.assertRaisesRegex(ValueError, 'arena .*not approved'):
                    vh.load_contract(self._write(Path(tmp), ok), ROOT, stage)
            with self.assertRaisesRegex(ValueError, 'approved before'):
                vh.load_contract(self._write(Path(tmp), {s: s == 'arena' for s in vh.APPROVALS}), ROOT)

    def _refused(self, msg: str, **change):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(vh, 'committed', return_value=True):
            with self.assertRaisesRegex(ValueError, msg):
                vh.load_contract(self._write(Path(tmp), {s: False for s in vh.APPROVALS}, **change), ROOT)

    def test_load_contract_refuses_any_changed_field(self):
        """Codex review of 44c6ce7 (M1): sources emptied, 2 bootstrap draws, R1 seed 123 each passed before."""
        body = vh.contract_body(ROOT)
        self._refused('source list', sources=[])
        arena = json.loads(json.dumps(body['arena']))
        arena['stats']['bootstrap']['samples'] = 2
        self._refused(r"differs from this checkout in \['arena'\]", arena=arena)
        recert = json.loads(json.dumps(body['recertification']))
        recert['games']['seed'] = 123
        self._refused(r"differs from this checkout in \['recertification'\]", recertification=recert)
        self._refused(r"\['seeds'\]", seeds={**body['seeds'], 'recert': 123})
        self._refused(r"\['rules'\]", rules={**body['rules'], 'holm_levels': [0.025, 0.025]})
        cands = {**body['candidates'], 'h8': {'name': 'h8x128', 'value_channels': 8, 'value_hidden': 64}}
        self._refused(r"\['candidates'\]", candidates=cands)
        self._refused(r"\['draft'\]", draft={**body['draft'], 'sha256': '0' * 64})
        basis = json.loads(json.dumps(body['basis']))
        basis['learn_scale_contract']['sha256'] = '0' * 64
        self._refused(r"\['basis'\]", basis=basis)

    def test_load_contract_refuses_changed_sources_and_basis(self):
        body = vh.contract_body(ROOT)
        sources = [dict(r) for r in body['sources']]
        sources[0]['sha256'] = '0' * 64
        self._refused('pinned sources', sources=sources)
        self._refused('source list', sources=body['sources'] + body['sources'][:1])        # duplicate
        self._refused('source list', sources=body['sources'][1:])                          # missing
        self._refused('source list', sources=body['sources'] + [{'path': 'AGENTS.md', 'sha256': '0' * 64}])
        basis = json.loads(json.dumps(body['basis']))
        basis['learn_scale_records']['train']['sha256'] = '0' * 64
        self._refused('LEARN-SCALE-1 records changed', basis=basis)

    def test_suite_exclusions(self):
        body = vh.contract_body(ROOT)
        refs = body['suites']['exclude']['sources']
        with mock.patch.object(vh, 'committed', return_value=True):
            vh.check_exclusions(ROOT, refs)
            with self.assertRaisesRegex(ValueError, 'twice'):
                vh.check_exclusions(ROOT, refs + refs[:1])
            with self.assertRaisesRegex(ValueError, 'miss'):
                vh.check_exclusions(ROOT, [r for r in refs if 'O1-ls-a' not in r['path']])
            with self.assertRaisesRegex(ValueError, 'not a suite exclusion file'):
                vh.check_exclusions(ROOT, refs + [{'path': 'AGENTS.md', 'sha256': '0' * 64}])
            bad = [dict(r) for r in refs]
            bad[0]['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'not the committed exclusion file'):
                vh.check_exclusions(ROOT, bad)


class _Model:
    def __init__(self, state):
        self._state = state

    def state_dict(self):
        return self._state


@unittest.skipUnless(HAS_TORCH, 'torch')
class FactoryTest(unittest.TestCase):
    def setUp(self):
        net._TRUNK.clear()

    def test_budget_merged_first(self):
        config = net.agent_config()
        self.assertEqual((config['simulations'], config['tactical_simulations']), (400, 800))

    def test_architecture_allows_only_the_registered_heads(self):
        from analysis import tb_v3_net

        base = dict(tb_v3_net.ARCHITECTURE)
        for ch, h in ((1, 64), (8, 128), (16, 128)):
            self.assertEqual(net.check_architecture({**base, 'value_channels': ch, 'value_hidden': h}, 'v'), (ch, h))
        for ch, h in ((4, 128), (8, 64), (16, 256), (2, 64)):
            with self.assertRaisesRegex(ValueError, 'not an allowed architecture'):
                net.check_architecture({**base, 'value_channels': ch, 'value_hidden': h}, 'v')
        other = next(k for k in base if k not in ('value_channels', 'value_hidden'))
        bad = {**base, other: base[other] + 1 if isinstance(base[other], int) else 'x'}
        with self.assertRaisesRegex(ValueError, 'not an allowed architecture'):
            net.check_architecture(bad, 'v')

    def test_tb_v3_net_architecture_lock_is_unchanged(self):
        from analysis import tb_v3_net

        self.assertEqual((tb_v3_net.ARCHITECTURE['value_channels'], tb_v3_net.ARCHITECTURE['value_hidden']), (1, 64))

    def test_trunk_compare(self):
        trunk = {'trunk.w': torch.ones(3), 'policy_head.b': torch.zeros(2)}
        policy = _Model({**trunk, 'value_head.0.weight': torch.ones(1)})
        same = _Model({k: v.clone() for k, v in trunk.items()} | {'value_head.0.weight': torch.ones(8)})
        net.check_trunk(policy, same, 'a')
        changed = _Model({'trunk.w': torch.tensor([1.0, 1.0, 1.0 + 1e-7]), 'policy_head.b': torch.zeros(2)})
        with self.assertRaisesRegex(ValueError, 'trunk.w .*not the H3 tensor'):
            net.check_trunk(policy, changed, 'b')
        missing = _Model({'trunk.w': torch.ones(3)})
        with self.assertRaisesRegex(ValueError, 'other trunk'):
            net.check_trunk(policy, missing, 'c')
        extra = _Model({**trunk, 'trunk.extra': torch.ones(1)})
        with self.assertRaisesRegex(ValueError, 'other trunk'):
            net.check_trunk(policy, extra, 'd')
        shape = _Model({'trunk.w': torch.ones(4), 'policy_head.b': torch.zeros(2)})
        with self.assertRaisesRegex(ValueError, 'not the H3 tensor'):
            net.check_trunk(policy, shape, 'e')
        with self.assertRaisesRegex(ValueError, 'other trunk'):
            net.check_trunk(_Model({'value_head.0.weight': torch.ones(1)}), _Model({}), 'f')

    def test_trunk_compare_is_bit_for_bit(self):
        """Codex review of 44c6ce7 (m1): torch.equal let +0.0 / -0.0 and FP32 / FP64 through."""
        base = {'trunk.w': torch.zeros(3), 'trunk.bn.num_batches_tracked': torch.tensor(7),
                'policy_head.s': torch.tensor(0.5)}
        policy = _Model(base)
        net.check_trunk(policy, _Model({k: v.clone() for k, v in base.items()}), 'ok')
        for i, (k, v) in enumerate((('trunk.w', torch.tensor([0.0, -0.0, 0.0])),
                                    ('trunk.w', torch.zeros(3, dtype=torch.float64)),
                                    ('trunk.bn.num_batches_tracked', torch.tensor(7, dtype=torch.int32)),
                                    ('trunk.bn.num_batches_tracked', torch.tensor(8)),
                                    ('policy_head.s', torch.tensor([0.5])))):
            with self.assertRaisesRegex(ValueError, 'not the H3 tensor'):
                net.check_trunk(policy, _Model({**base, k: v}), f'bad{i}')

    def test_widened_candidate_loads_as_an_h6_2a_leaf_on_the_parent_trunk(self):
        """What the train stage writes (H6-2a metadata, widened head) is what ValueLeaf and the factory accept."""
        from dataclasses import asdict

        from analysis import tb_v3_net
        from hybrid import h7c_train as tr
        from hybrid.h6_value_leaf import ValueLeaf
        from model.checkpoint import save_checkpoint
        from model.config import ModelConfig
        from model.network import PolicyValueNet
        import value_diag as vd

        self.assertEqual(tr.VALUE_LOADER_STAGE, 'H6-2a')
        torch.manual_seed(1)
        parent = PolicyValueNet(ModelConfig(**tb_v3_net.ARCHITECTURE)).eval()
        for ch, h in ((8, 128), (16, 128)):
            model = vd.widen_value_head(parent, ch, h)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'best.pt'
                save_checkpoint(path, model)
                meta = {'stage': tr.VALUE_LOADER_STAGE, 'value_trained': True, 'trunk_frozen': True,
                        'policy_head_frozen': True, 'model_config': asdict(model.config), 'value_head': [ch, h]}
                (Path(tmp) / 'best.json').write_text(json.dumps(meta), encoding='utf-8')
                leaf = ValueLeaf(path, device='cpu', threads=1, expected_sha256=None)
                self.assertEqual(net.check_architecture(asdict(leaf.model.config), 'value'), (ch, h))
                net.check_trunk(parent, leaf.model, ('p', ch))

    def test_check_allowed(self):
        net.check_allowed({'value_checkpoint_sha256': C5}, frozenset([C5, H8]))
        for allowed in (frozenset(), frozenset(['short'])):
            with self.assertRaisesRegex(ValueError, 'no allowed'):
                net.check_allowed({'value_checkpoint_sha256': C5}, allowed)
        with self.assertRaisesRegex(ValueError, 'not an allowed model'):
            net.check_allowed({'value_checkpoint_sha256': H8}, frozenset([C5]))

    def test_entry_points(self):
        with mock.patch.object(net, '_build', return_value='agent') as build:
            net.make_recert_agent('fast6', 'r1', 'p', 'v', 1, 'cuda', value_sha256=H8)
            self.assertEqual(build.call_args.args[5], frozenset([H8]))
            net.make_agent('fast5', 'p', 'v', 1, 'cuda', passed=frozenset([C5, H8]))
            self.assertEqual(build.call_args.args[5], frozenset([C5, H8]))
            for stage in ('r2', 'r3', 'agent', ''):
                with self.assertRaisesRegex(ValueError, 'entry point'):
                    net.make_recert_agent('fast6', stage, 'p', 'v', 1, 'cuda', value_sha256=H8)
        with self.assertRaisesRegex(ValueError, 'runtime'):
            net.check_runtime('fast4')


def _arena(p_value=None, upper=0.0, verdict='PLAYED'):
    if verdict != 'PLAYED':
        return {'verdict': verdict, 'block': None}
    return {'verdict': verdict, 'block': {'P': {'p_value': p_value, 'upper_holm': upper}}}


def _p(k):
    """The bootstrap p value with ``k`` draws at or below zero (20,000 draws)."""
    return (1 + k) / (1 + vh.BOOT['samples'])


class HolmTest(unittest.TestCase):
    def test_boundaries_249_and_499(self):
        self.assertLessEqual(_p(249), 0.0125)
        self.assertGreater(_p(250), 0.0125)
        self.assertLessEqual(_p(499), 0.025)
        self.assertGreater(_p(500), 0.025)
        r = vh.holm({'h8': _arena(_p(249)), 'h16': _arena(_p(499))})
        self.assertEqual(r['candidates'], {'h8': 'STRONGER', 'h16': 'STRONGER'})
        self.assertEqual(r['next'], 'h8x128')
        r = vh.holm({'h8': _arena(_p(250)), 'h16': _arena(_p(499))})        # first step fails: nothing rejected
        self.assertEqual(r['order'], ['h8', 'h16'])
        self.assertEqual(r['candidates'], {'h8': 'NOT_ESTABLISHED', 'h16': 'NOT_ESTABLISHED'})
        self.assertEqual(r['next'], 'VALUE-TARGET-1')
        r = vh.holm({'h8': _arena(_p(500)), 'h16': _arena(_p(249))})        # second step fails
        self.assertEqual(r['order'], ['h16', 'h8'])
        self.assertEqual(r['candidates'], {'h8': 'NOT_ESTABLISHED', 'h16': 'STRONGER'})
        self.assertEqual(r['next'], 'h16x128')

    def test_tie_orders_h8_first(self):
        r = vh.holm({'h8': _arena(_p(300)), 'h16': _arena(_p(300))})
        self.assertEqual(r['order'], ['h8', 'h16'])
        r = vh.holm({'h8': _arena(_p(100)), 'h16': _arena(_p(100))})
        self.assertEqual(r['candidates'], {'h8': 'STRONGER', 'h16': 'STRONGER'})
        self.assertEqual(r['next'], 'h8x128')

    def test_no_candidate_counts_as_p_one(self):
        r = vh.holm({'h8': _arena(verdict='END_NO_CANDIDATE'), 'h16': _arena(_p(249))})
        self.assertEqual(r['p_values'], {'h8': 1.0, 'h16': _p(249)})
        self.assertEqual(r['candidates'], {'h8': 'NO_CANDIDATE', 'h16': 'STRONGER'})
        r = vh.holm({'h8': _arena(verdict='END_NO_CANDIDATE'), 'h16': _arena(_p(250))})   # family stays 2
        self.assertEqual(r['candidates'], {'h8': 'NO_CANDIDATE', 'h16': 'NOT_ESTABLISHED'})
        r = vh.holm({'h8': _arena(verdict='END_NO_CANDIDATE'), 'h16': _arena(verdict='END_NO_CANDIDATE')})
        self.assertEqual(r['verdict'], 'END_NO_CANDIDATE')
        self.assertIsNone(r['next'])

    def test_a_stop_in_either_arena_stops_the_judge(self):
        for a, b in (('STOP_RUNTIME', 'PLAYED'), ('PLAYED', 'STOP_ILLEGAL'), ('STOP_RUNTIME', 'END_NO_CANDIDATE')):
            arenas = {'h8': _arena(_p(0), verdict=a) if a == 'PLAYED' else _arena(verdict=a),
                      'h16': _arena(_p(0), verdict=b) if b == 'PLAYED' else _arena(verdict=b)}
            r = vh.holm(arenas)
            self.assertTrue(r['verdict'].startswith('STOP_'))
            self.assertEqual(r['candidates'], {'h8': None, 'h16': None})
            self.assertIsNone(r['next'])

    def test_weaker_uses_the_holm_upper_bound(self):
        r = vh.holm({'h8': _arena(_p(19_000), upper=-0.021), 'h16': _arena(_p(19_000), upper=-0.02)})
        self.assertEqual(r['candidates'], {'h8': 'WEAKER', 'h16': 'NOT_ESTABLISHED'})

    def test_unknown_arena_verdict_is_refused(self):
        with self.assertRaises(ValueError):
            vh.holm({'h8': _arena(verdict='PASS'), 'h16': _arena(_p(1))})


def _tables(a_scores, b_scores):
    return {'vh-a': {'pairs': [{'pair_score': s} for s in a_scores]},
            'vh-b': {'pairs': [{'pair_score': s} for s in b_scores]}}


class BootstrapTest(unittest.TestCase):
    BOOT = {**vh.BOOT, 'samples': 2000}

    def test_p_value_formula(self):
        r = vh.bootstrap(_tables([1.0] * 5, [1.0] * 5), self.BOOT)
        self.assertEqual((r['at_or_below_zero'], r['p_value']), (0, 1 / 2001))
        r = vh.bootstrap(_tables([0.5] * 5, [0.5] * 5), self.BOOT)      # P* = 0 counts against the candidate
        self.assertEqual((r['at_or_below_zero'], r['p_value']), (2000, 1.0))
        r = vh.bootstrap(_tables([1.0, 0.0, 0.5, 0.5, 1.0, 0.0], [0.5, 1.0, 0.0, 0.5]), self.BOOT)
        self.assertEqual(r['p_value'], (1 + r['at_or_below_zero']) / 2001)
        self.assertLessEqual(r['lower_one_sided'], r['estimate'])
        self.assertLessEqual(r['upper_one_sided'], r['upper_holm'])

    def test_same_draws_as_the_p1_bootstrap(self):
        import random

        import h7r_p1 as p1

        rng = random.Random(7)
        a = [rng.choice((0.0, 0.5, 1.0)) for _ in range(40)]
        b = [rng.choice((0.0, 0.5, 1.0)) for _ in range(40)]
        mine = vh.bootstrap(_tables(a, b), self.BOOT)
        ref = p1.stratified_bounds({'vh-a': [(s, 0.5, i) for i, s in enumerate(a)],
                                    'vh-b': [(s, 0.5, i) for i, s in enumerate(b)]},
                                   self.BOOT['samples'], self.BOOT['seed'], vh.ALPHA)['P']
        for k in ('estimate', 'lower_one_sided', 'upper_one_sided'):
            self.assertAlmostEqual(mine[k], ref[k], places=5)


class ArenaVerdictTest(unittest.TestCase):
    def test_order_of_stops(self):
        self.assertEqual(vh.arena_verdict({'illegal': True}, False), 'STOP_RUNTIME')
        self.assertEqual(vh.arena_verdict({'illegal': True}, True), 'STOP_ILLEGAL')
        self.assertEqual(vh.arena_verdict({'illegal': False}, True), 'PLAYED')


class RecertPlanTest(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(vh.recert_plan('C5'), {'fast5': 8, 'fast6': 8, 'fast6_w6': 6})
        self.assertEqual(vh.recert_plan('h8x128'), {'fast5': 8, 'fast6': 8})
        self.assertEqual(vh.recert_plan('h16x128'), {'fast5': 8, 'fast6': 8})

    def test_r1_ok(self):
        self.assertTrue(vh.r1_ok({'verdict': 'PASS', 'worker_check': None}))
        self.assertTrue(vh.r1_ok({'verdict': 'PASS', 'worker_check': {'verdict': 'PASS'}}))
        self.assertFalse(vh.r1_ok({'verdict': 'PASS', 'worker_check': {'verdict': 'FAIL'}}))
        self.assertFalse(vh.r1_ok({'verdict': 'FAIL', 'worker_check': None}))


class ResumeTest(unittest.TestCase):
    def _want(self):
        return {'format': vh.record_format('train-candidate'), 'name': 'h8x128', 'value_head': [8, 128],
                'config': {'lr': 1}, 'inputs': {'x': 'y'}, 'experiment_sha256': 'e'}

    def _rec(self, d: Path, verdict='CANDIDATE', dropped=None, meta=None):
        want = self._want()
        rec = {**want, 'verdict': verdict,
               'record': {'verdict': verdict, 'union_masking': dropped if dropped is not None
                          else {'cycle_val_dropped': 0, 'replay_val_dropped': 0}}, 'candidate': None}
        if verdict == 'CANDIDATE':
            (d / 'best.pt').write_bytes(b'weights')
            body = meta or {'value_head': [8, 128], 'value_head_candidate': 'h8x128',
                            'model_config': {'value_channels': 8, 'value_hidden': 128}}
            (d / 'best.json').write_text(json.dumps(body), encoding='utf-8')
            rec['candidate'] = {'checkpoint_sha256': vh.file_sha256(d / 'best.pt'),
                                'metadata_sha256': vh.file_sha256(d / 'best.json')}
        return rec

    def test_reuse_only_the_same_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            vh.check_resumed(d, self._rec(d), self._want())
            for k, v in (('config', {'lr': 2}), ('inputs', {}), ('experiment_sha256', 'other'), ('name', 'h16x128'),
                         ('value_head', [16, 128])):
                with self.assertRaisesRegex(ValueError, f'another {k}'):
                    vh.check_resumed(d, self._rec(d), {**self._want(), k: v})

    def test_dropped_val_rows_and_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for dropped in ({'cycle_val_dropped': 1, 'replay_val_dropped': 0}, {'cycle_val_dropped': 0}, {}):
                with self.assertRaisesRegex(ValueError, 'dropped val rows'):
                    vh.check_resumed(d, self._rec(d, dropped=dropped), self._want())
            rec = self._rec(d)
            rec['record']['verdict'] = 'NO_CANDIDATE'
            with self.assertRaisesRegex(ValueError, 'verdict'):
                vh.check_resumed(d, rec, self._want())

    def test_candidate_files_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rec = self._rec(d)
            (d / 'best.pt').write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, 'best.pt'):
                vh.check_resumed(d, rec, self._want())
            meta = {'value_head': [16, 128], 'value_head_candidate': 'h8x128',
                    'model_config': {'value_channels': 16, 'value_hidden': 128}}
            with self.assertRaisesRegex(ValueError, 'not this candidate'):
                vh.check_resumed(d, self._rec(d, meta=meta), self._want())

    def test_no_candidate_without_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            vh.check_resumed(d, self._rec(d, verdict='NO_CANDIDATE'), self._want())
            (d / 'best.pt').write_bytes(b'stale')
            with self.assertRaisesRegex(ValueError, 'candidate files without'):
                vh.check_resumed(d, self._rec(d, verdict='NO_CANDIDATE'), self._want())


IDENT = {'policy_checkpoint_sha256': 'p' * 64, 'policy_metadata_sha256': 'q' * 64,
         'value_checkpoint_sha256': C5, 'value_metadata_sha256': 'm' * 64}
CAND = {**IDENT, 'value_checkpoint_sha256': H8, 'value_metadata_sha256': 'n' * 64}


class _Agent:
    def __init__(self, models):
        self.value_head_models = {**models, 'value_head': [1, 64]}


class LoadedModelsTest(unittest.TestCase):
    """Codex review of 44c6ce7 (M2): every R1 / R3 / arena game records both sides' loaded models."""

    def test_check_loaded(self):
        want = {'tested_loaded_models': CAND, 'opponent_loaded_models': IDENT}
        row = {'key': 'k', 'tested_loaded_models': [CAND], 'opponent_loaded_models': [IDENT]}
        vh.check_loaded([row], want, 'x')
        for bad in ({**row, 'tested_loaded_models': [IDENT], 'opponent_loaded_models': [CAND]},       # swapped
                    {**row, 'tested_loaded_models': [{**CAND, 'value_metadata_sha256': 'z' * 64}]},     # one SHA
                    {**row, 'opponent_loaded_models': []},
                    {k: v for k, v in row.items() if k != 'tested_loaded_models'},
                    {**row, 'tested_loaded_models': [CAND, IDENT]}):
            with self.assertRaisesRegex(ValueError, 'expected loaded models'):
                vh.check_loaded([row, bad], want, 'x')

    def test_arena_chunk_records_each_side(self):
        import h7c_arena as ar

        tested, opponent = {'models': CAND, 'name': 't'}, {'models': IDENT, 'name': 'o'}

        def play(task, make_tested, make_opponent, max_plies=None):
            make_tested('side', 1)
            make_opponent(2)
            make_opponent(3)                       # a rebuilt side keeps one entry
            return {'key': task['key']}
        task = {'key': 'k1', 'opening_id': 'o1',
                'context': {'sides': {'tested': tested, 'opponent': opponent}, 'device': 'cpu', 'arm': 'a'}}
        with mock.patch.object(ar, 'play_game', side_effect=play), \
                mock.patch.object(vh, 'make_side', side_effect=lambda side, seed, device: _Agent(side['models'])), \
                mock.patch.object(vh.ls, 'worker_identity', return_value={'runtime': 'fast6'}):
            rows = vh._arena_chunk([task])
        self.assertEqual(rows[0]['tested_loaded_models'], [CAND])
        self.assertEqual(rows[0]['opponent_loaded_models'], [IDENT])
        vh.check_loaded(rows, {'tested_loaded_models': CAND, 'opponent_loaded_models': IDENT}, 'arena')

    def test_selfplay_chunk_records_the_model(self):
        import h7c_selfplay as sp

        def play(task, make_agent, max_plies=None):
            make_agent(1)
            make_agent(2)
            return {'game_index': task['game_index']}
        task = {'game_index': 10, 'side': {'models': CAND}, 'device': 'cpu'}
        with mock.patch.object(sp, 'play_game', side_effect=play), \
                mock.patch.object(vh, 'make_side', side_effect=lambda side, seed, device: _Agent(side['models'])), \
                mock.patch.object(vh.ls, 'worker_identity', return_value={'runtime': 'fast5'}):
            rows = vh._selfplay_chunk([task])
        self.assertEqual(rows[0]['loaded_models'], [CAND])
        with self.assertRaisesRegex(ValueError, 'expected loaded models'):
            vh.check_loaded(rows, {'loaded_models': IDENT}, 'R1')


class VerifyTrainTest(unittest.TestCase):
    """Codex review of 44c6ce7 (m2): the train summary must be the candidate run record, field for field."""

    def _setup(self, root: Path):
        cfg = json.loads((ROOT / vh.VALUE_CONFIG_PATH).read_text(encoding='utf-8'))
        (root / vh.VALUE_CONFIG_PATH).parent.mkdir(parents=True)
        (root / vh.VALUE_CONFIG_PATH).write_text(json.dumps(cfg), encoding='utf-8')
        inputs = {'x': 1}
        cands = {}
        for arena in vh.CANDIDATES:
            body = {**vh.candidate_want({}, arena, inputs, cfg), 'experiment_sha256': 'e', 'verdict': 'NO_CANDIDATE',
                    'record': {'verdict': 'NO_CANDIDATE', 'best': None, 'parent_val': {'replay': 0.5},
                               'total_steps': 100,
                               'union_masking': {'cycle_val_dropped': 0, 'replay_val_dropped': 0}},
                    'candidate': None, 'seconds': 1.0, 'params': 10}
            d = root / vh.cand_dir(arena)
            d.mkdir(parents=True)
            (d / 'record.json').write_text(json.dumps(body), encoding='utf-8')
            cands[arena] = vh.train_summary(body, vh.file_sha256(d / 'record.json'))
        return {'inputs': inputs, 'candidates': cands, 'verdict': 'PASS'}

    def test_summary_fields_recompute(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(vh, 'check_ls_inputs', return_value={'x': 1}):
            root = Path(tmp)
            rec = self._setup(root)
            vh.verify_train(root, {}, 'e', rec)
            for k, v in (('total_steps', 99), ('parent_val', {'replay': 0.4}), ('offline', {'a': 1}),
                         ('params', 11)):
                bad = json.loads(json.dumps(rec))
                bad['candidates']['h8'][k] = v
                with self.assertRaisesRegex(ValueError, 'summary'):
                    vh.verify_train(root, {}, 'e', bad)


class VerifyPrepareTest(unittest.TestCase):
    def test_device_evidence_and_reference_recompute(self):
        from analysis import tb_v3_fast6_evidence

        lsp = json.loads((ROOT / vh.LS_RECORDS['prepare']).read_text(encoding='utf-8'))
        rec = {'verdict': 'PASS', 'device': 'cuda', 'inputs': {'x': 1}, 'fast6_evidence': {'ok': True},
               'learn_scale_r1_reference': {'verdict': lsp['r1']['verdict'], 'workers': lsp['workers']}}
        with mock.patch.object(vh, 'check_ls_inputs', return_value={'x': 1}), \
                mock.patch.object(tb_v3_fast6_evidence, 'check_fast6_evidence', return_value={'ok': True}):
            vh.verify_prepare(ROOT, {}, rec)
            for k, v, msg in (('device', 'cpu', 'device'), ('fast6_evidence', {'ok': False}, 'evidence'),
                              ('inputs', {'x': 2}, 'inputs'),
                              ('learn_scale_r1_reference', {'verdict': 'FAIL', 'workers': 8}, 'reference')):
                with self.assertRaisesRegex(ValueError, msg):
                    vh.verify_prepare(ROOT, {}, {**rec, k: v})


class StopTest(unittest.TestCase):
    def test_tool_refuses_a_stage_after_a_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / vh.D).mkdir(parents=True)
            (root / vh.record_path('train')).write_text(json.dumps({'verdict': 'STOP_SPLIT'}), encoding='utf-8')
            vh.check_not_stopped(root, 'train')
            with self.assertRaisesRegex(ValueError, 'STOP_SPLIT'):
                vh.check_not_stopped(root, 'recert')


RUNNER = ROOT / 'scripts' / 'value_head_run.sh'


class RunnerTest(unittest.TestCase):
    def test_runner_stages_match_the_tool_and_parse(self):
        text = RUNNER.read_text(encoding='utf-8')
        self.assertIn('STAGES=(' + ' '.join(vh.STAGES) + ')', text)
        self.assertIn('TOOL=scripts/value_head.py', text)
        self.assertIn(f'DOCS={vh.D}', text)
        self.assertNotIn('learn_scale.py', text)
        subprocess.run(['bash', '-n', str(RUNNER)], check=True)

    def _run_all(self, verdicts: dict, last='judge') -> str:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / vh.D
            docs.mkdir(parents=True)
            for s, v in verdicts.items():
                (docs / f'{s}.json').write_text(json.dumps({'verdict': v}), encoding='utf-8')
            script = (f'set -euo pipefail; VALUE_HEAD_SOURCE_ONLY=1 source {RUNNER}; '
                      'run_stage() { [ -f "$DOCS/$1.json" ] || exit 7; echo "ran $1"; }; report() { true; }; '
                      f'run_all {last}')
            out = subprocess.run(['bash', '-c', script], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr + out.stdout)
            return out.stdout

    def test_runs_through_an_end_no_candidate_arena(self):
        out = self._run_all({'prepare': 'PASS', 'suites': '', 'train': 'PASS', 'recert': 'PASS',
                             'arena-h8': 'END_NO_CANDIDATE', 'arena-h16': 'PLAYED', 'judge': 'JUDGED'})
        self.assertIn('ran judge', out)
        self.assertIn('done', out)

    def test_stops_on_stop_or_non_pass(self):
        out = self._run_all({'prepare': 'PASS', 'suites': '', 'train': 'STOP_SPLIT'})
        self.assertNotIn('ran recert', out)
        out = self._run_all({'prepare': 'PASS', 'suites': '', 'train': 'PASS', 'recert': 'STOP_RUNTIME'})
        self.assertNotIn('ran arena-h8', out)
        out = self._run_all({'prepare': 'PASS', 'suites': '', 'train': 'PASS', 'recert': 'PASS',
                             'arena-h8': 'STOP_RUNTIME'})
        self.assertNotIn('ran arena-h16', out)
        out = self._run_all({'prepare': 'FAIL'})
        self.assertNotIn('ran suites', out)

    def test_last_stage(self):
        out = self._run_all({'prepare': 'PASS', 'suites': '', 'train': 'PASS', 'recert': 'PASS'}, last='recert')
        self.assertIn('ran recert', out)
        self.assertNotIn('ran arena-h8', out)


if __name__ == '__main__':
    unittest.main()
