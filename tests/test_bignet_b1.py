"""BIGNET-B1-1 tools (scripts/bignet_b1.py): the contract body, the value head init across arms, the stage-1 trainer
subclass (8x128 head, frozen trunk, CPU-mapped resume and cleanup), the sealed test split, the stage-2 trainer on
an 8x128 parent, the stage-2 record checks, the judge rules and the runner. No GPU: tiny caches and trunks."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'src', ROOT / 'scripts', ROOT / 'tests', ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None

import bignet_b1 as b  # noqa: E402

if torch is not None:
    from hybrid.h6_value_cache import build_value_cache, load_value_cache
    from hybrid.h6_value_train import H6ValueConfig, frozen_state, state_sha256
    from model.config import ModelConfig
    from model.network import PolicyValueNet
    from test_h6_value import h3_model, label_rows, random_games, write_h3, write_report, write_rows


@unittest.skipIf(torch is None, 'requires torch')
class ContractTest(unittest.TestCase):
    def test_contract_body(self):
        body = b.contract_body(ROOT)
        self.assertEqual(set(body), b.KEYS)
        self.assertEqual(list(body['approved']), list(b.APPROVALS))
        self.assertFalse(any(body['approved'].values()))
        self.assertEqual([r['path'] for r in body['sources']], list(b.SOURCES))
        self.assertEqual(body['trunks']['n3']['checkpoint_sha256'][:12], 'dc3aea8b7c15')
        self.assertEqual(body['trunks']['h3']['checkpoint_sha256'][:8], 'efee4832')
        self.assertEqual({k: v['checkpoint_sha256'][:8] for k, v in body['references'].items()},
                         {'H6v3': 'a0fcccc4', 'C5': '4e28a62a', 'LS10000': '849ec47c', 'h8x128': 'ae31c4b3'})
        self.assertEqual(body['data']['h6']['report_sha256'][:8], 'fc81b8ff')
        self.assertEqual(body['data']['sets'], {'h6_val': 106274, 'replay_val': 106059, 'cycle_val': 8491})
        self.assertEqual(set(body['stages']), set(b.STAGES))

    def test_h6v3_reference_is_the_canonical_value(self):
        from analysis import tb_v3
        self.assertEqual(b.H6V3['checkpoint_sha256'], tb_v3.MODELS['value_checkpoint_sha256'])
        self.assertEqual(b.H6V3['metadata_sha256'], tb_v3.MODELS['value_metadata_sha256'])
        self.assertEqual(b.TRUNKS['h3']['checkpoint_sha256'], tb_v3.MODELS['policy_checkpoint_sha256'])
        self.assertEqual(b.TRUNKS['h3']['metadata_sha256'], tb_v3.MODELS['policy_metadata_sha256'])


@unittest.skipIf(torch is None, 'requires torch')
class HeadInitTest(unittest.TestCase):
    def test_common_layers_match_across_arms(self):
        torch.manual_seed(1)
        a = b.with_head(PolicyValueNet(ModelConfig(channels=64, blocks=4)), 64, 4)
        torch.manual_seed(2)          # another global RNG state: the head must not depend on it
        n = b.with_head(PolicyValueNet(ModelConfig(channels=128, blocks=10)), 128, 10)
        da, dn = b.head_digests(a), b.head_digests(n)
        self.assertEqual(da['common'], dn['common'])
        self.assertNotEqual(da['conv'], dn['conv'])
        self.assertEqual((da['params'], dn['params']), (231185, 231697))
        bn = a.value_head[1]
        self.assertTrue(torch.equal(bn.weight, torch.ones(8)) and torch.equal(bn.bias, torch.zeros(8)))
        self.assertEqual(b.head_digests(b.with_head(PolicyValueNet(ModelConfig(channels=64, blocks=4)), 64, 4)), da)
        std = float(a.value_head[0].weight.detach().std())
        self.assertAlmostEqual(std, 0.5, delta=0.05)            # sqrt(2 / 8)

    def test_trunk_and_policy_are_copied(self):
        base = h3_model()
        model = b.with_head(base, 64, 4)
        self.assertEqual(state_sha256(frozen_state(model)), state_sha256(frozen_state(base)))
        self.assertEqual((model.config.value_channels, model.config.value_hidden), (8, 128))


def _cache(root: Path, name: str, seed: int, count: int = 40) -> Path:
    rows = label_rows(random_games(count=count, seed=seed))
    write_rows(root / f'{name}.jsonl.gz', rows)
    write_report(root / f'{name}.report.json', rows)
    build_value_cache(root / f'{name}.jsonl.gz', root / name, report=root / f'{name}.report.json')
    return root / name


@unittest.skipIf(torch is None, 'requires torch')
class TinyH6Test(unittest.TestCase):
    """The stage-1 subclass on a tiny cache and a 64x4 stand-in trunk."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.cache = _cache(root, 'cache', 5)
        (cls.cache / 'test.pt').unlink()   # stage 1 never reads the test split
        cls.base = h3_model()
        cls.h3 = write_h3(root / 'h3', cls.base)
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cfg(self, name, **kw):
        base = dict(h3_checkpoint=str(self.h3), cache_dir=str(self.cache),
                    h6_report=str(self.root / 'cache.report.json'),
                    out_dir=str(self.root / name), device='cpu', torch_threads=1, batch_size=16, epochs=1,
                    max_steps=6, learning_rate=0.01, warmup_steps=1, eval_every=3, checkpoint_every=3, log_every=1,
                    require_clean_git=False)
        return H6ValueConfig(**{**base, **kw})

    def trainer(self, name, **kw):
        return b.trainer_class()(self.cfg(name, **kw), log=lambda *a, **k: None, extra_meta={'arm': 'a'})

    def test_head_frozen_trunk_and_summary(self):
        t = self.trainer('run_s')
        self.assertEqual(t.model.config.value_hidden, 128)
        self.assertEqual(t.head_init, b.head_digests(b.with_head(self.base, 64, 4)))
        self.assertEqual({id(p) for g in t.optimizer.param_groups for p in g['params']},
                         {id(p) for p in t.model.value_head.parameters()})
        result = t.train()
        self.assertEqual(state_sha256(frozen_state(t.model)), state_sha256(frozen_state(self.base)))
        out = Path(t.cfg.out_dir)
        self.assertEqual(sorted(p.name for p in (out / 'evals').iterdir()), ['step-3.pt', 'step-6.pt'])
        s = b.h6_summary(out, t.total_steps, 3)
        self.assertEqual(s['best']['step'], result['best']['step'])
        meta = json.loads((out / 'best.json').read_text(encoding='utf-8'))
        self.assertEqual((meta['value_head'], meta['arm']), ([8, 128], 'a'))
        self.assertEqual(meta['model_config']['value_channels'], 8)
        model = b.load_value(out / 'best.pt', 'cpu')
        x = torch.zeros(2, 6, 15, 15)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x)[0], self.base(x)[0]))       # policy logits unchanged

    def test_resume_on_cpu_reproduces_and_cleans(self):
        straight = self.trainer('run_a')
        straight.train()
        first = self.trainer('run_b')
        first.total_steps = 3                       # stopped at the step-3 snapshot (the schedule keeps 6 steps)
        first.train()
        out = Path(first.cfg.out_dir)
        # what a crash after the snapshot leaves: a step-4 log line and eval model, a cut-off line, a stale best
        shutil.copyfile(out / 'evals' / 'step-3.pt', out / 'evals' / 'step-4.pt')
        shutil.copyfile(out / 'evals' / 'step-3.pt', out / 'evals' / 'step-4.pt.tmp')
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps({'step': 4, 'val': {'weighted_mse': 0.0}}) + '\n')
        with (out / 'train.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps({'step': 4, 'loss': 1.0}) + '\n' + '{"step": 5, "lo')
        (out / 'best.json').write_text('{}', encoding='utf-8')
        resumed = self.trainer('run_b')
        info = resumed.resume(out / 'snapshot.pt')
        self.assertEqual((info['snapshot_step'], resumed.step), (3, 3))
        self.assertEqual(info['removed_evals'], ['step-4.pt', 'step-4.pt.tmp'])
        self.assertEqual(info['dropped_lines'], {'train.jsonl': 2, 'metrics.jsonl': 1})
        self.assertEqual(json.loads((out / 'best.json').read_text(encoding='utf-8'))['step'], info['best_step'])
        self.assertTrue(b.same_state(out / 'best.pt', out / 'evals' / f"step-{info['best_step']}.pt"))
        resumed.train()
        for k, v in straight.model.value_head.state_dict().items():
            self.assertTrue(torch.equal(v, resumed.model.value_head.state_dict()[k]), k)
        sa = b.h6_summary(Path(straight.cfg.out_dir), 6, 3)
        sb = b.h6_summary(out, 6, 3)
        self.assertEqual(sa['evaluations'], sb['evaluations'])
        self.assertEqual(sa['best'], sb['best'])

    def test_summary_refuses_a_wrong_best(self):
        t = self.trainer('run_w')
        t.train()
        out = Path(t.cfg.out_dir)
        best = b.h6_summary(out, 6, 3)['best']['step']
        other = 3 if best == 6 else 6
        shutil.copyfile(out / 'evals' / f'step-{other}.pt', out / 'best.pt')
        with self.assertRaises(ValueError):
            b.h6_summary(out, 6, 3)

    def test_resume_refuses_another_experiment_or_arm(self):
        """Codex M2: a snapshot of another experiment SHA-256 (or arm, or head init) is refused before any change."""
        def make(eid, arm='a'):
            return b.trainer_class()(self.cfg('run_x'), log=lambda *a, **k: None,
                                     extra_meta={'bignet_b1_experiment_sha256': eid, 'arm': arm})
        first = make('a' * 64)
        first.total_steps = 3
        first.train()
        out = Path(first.cfg.out_dir)
        before = {p.name: p.read_bytes() for p in out.rglob('*') if p.is_file()}
        for other in (make('b' * 64), make('a' * 64, arm='b')):
            with self.assertRaisesRegex(ValueError, 'bignet_b1'):
                other.resume(out / 'snapshot.pt')
        self.assertEqual(before, {p.name: p.read_bytes() for p in out.rglob('*') if p.is_file()})
        snap = torch.load(out / 'snapshot.pt', map_location='cpu', weights_only=False)
        del snap['identity']['bignet_b1']                    # an H6-2a snapshot without the B1 identity
        torch.save(snap, out / 'old.pt')
        with self.assertRaisesRegex(ValueError, 'bignet_b1'):
            make('a' * 64).resume(out / 'old.pt')
        info = make('a' * 64).resume(out / 'snapshot.pt')   # the same experiment and arm resume
        self.assertEqual(info['snapshot_step'], 3)
        shutil.rmtree(out)


    def test_h6_stage_record_recomputes(self):
        import yaml

        root = self.root
        recipe = yaml.safe_load((ROOT / b.H6_RECIPE).read_text(encoding='utf-8'))
        recipe.update(batch_size=16, epochs=1, max_steps=0, learning_rate=0.01, warmup_steps=1, eval_every=3,
                      checkpoint_every=3, log_every=1, require_clean_git=False)
        (root / b.H6_RECIPE).parent.mkdir(parents=True, exist_ok=True)
        (root / b.H6_RECIPE).write_text(yaml.safe_dump(recipe), encoding='utf-8')
        man = json.loads((self.cache / 'manifest.json').read_text(encoding='utf-8'))
        c = {'trunks': {'h3': {'path': 'h3/best.pt', 'channels': 64, 'blocks': 4}},
             'data': {'h6': {'labels_sha256': man['labels_sha256'],
                             'splits': {x: man['splits'][x]['sha256'] for x in ('train', 'val')}}},
             'recipes': {'h6': {'total_steps': 17}}}               # 1 epoch of the tiny cache at batch 16
        model = b.with_head(self.base, 64, 4)
        prep = {'checked': {'arms': {'a': {'frozen_state_sha256': state_sha256(frozen_state(self.base)),
                                           'head': b.head_digests(model), **b.trunk_files(root, c, 'a')}},
                            'sets': {}, 'cross_eval': {'status': 'SKIPPED', 'val_games_sha256': {}}}}
        published = {}
        g = mock.Mock()
        g.check.return_value = {'commit': 'x', 'dirty': False}
        with mock.patch.object(b, 'H6_CACHE', 'cache'), mock.patch.object(b, 'H6_REPORT', 'cache.report.json'), \
                mock.patch.object(b, 'DEVICES', ('cpu',)), \
                mock.patch.object(b, 'begin', return_value=(c, 'sha', 'eid')), \
                mock.patch.object(b, 'committed_record', return_value=prep), \
                mock.patch.object(b, 'guard', return_value=g), mock.patch.object(b, 'ls_sets', return_value={}), \
                mock.patch.object(b, 'metrics_of', return_value={'m': 1}), \
                mock.patch.object(b.p1, 'publish', side_effect=lambda path, rec: published.update(rec=rec)):
            rec = b.h6_stage(mock.Mock(device='cpu', log_name=None), root, log=lambda *a, **k: None, arm='a')
            self.assertEqual(rec, published['rec'])
            self.assertEqual((rec['verdict'], rec['config']['out_dir']), ('TRAINED', f'{b.RUNS}/a/h6'))
            self.assertEqual(rec['descriptive']['cross_eval_val'], 'SKIPPED')
            b.verify_h6(root, c, rec, 'a', True, prep)
            bad = json.loads(json.dumps(rec))
            bad['best']['step'] = 3 if rec['best']['step'] == 6 else 6
            with self.assertRaises(ValueError):
                b.verify_h6(root, c, bad, 'a', False, prep)
            bad = json.loads(json.dumps(rec))
            bad['files']['last.pt'] = '0' * 64
            with self.assertRaises(ValueError):
                b.verify_h6(root, c, bad, 'a', True, prep)
            bad = json.loads(json.dumps(rec))
            bad['config']['seed'] += 1
            with self.assertRaises(ValueError):
                b.verify_h6(root, c, bad, 'a', False, prep)
            bad = json.loads(json.dumps(rec))              # Codex M4: a shorter run with matching evaluations
            bad['total_steps'], bad['evaluations'] = 3, bad['evaluations'][:1]
            bad['best'] = {**bad['best'], 'step': 3, 'weighted_mse': bad['evaluations'][0]['weighted_mse']}
            with self.assertRaisesRegex(ValueError, 'steps'):
                b.verify_h6(root, c, bad, 'a', False, prep)
            with self.assertRaisesRegex(ValueError, 'device'):
                b.verify_h6(root, c, {**rec, 'device': 'cuda:1'}, 'a', False, prep)
            with self.assertRaisesRegex(ValueError, 'trunk files'):
                b.verify_h6(root, c, {**rec, 'trunk_files': {**rec['trunk_files'], 'metadata_sha256': '0' * 64}},
                            'a', False, prep)
            other = {**c, 'recipes': {'h6': {'total_steps': 5}}}
            with self.assertRaisesRegex(ValueError, 'steps'):  # a contract schedule the record does not have
                b.verify_h6(root, other, rec, 'a', False, prep)
        shutil.rmtree(root / b.RUNS)

        def oom(*a, **k):
            raise torch.OutOfMemoryError('CUDA out of memory in the descriptive metrics')
        with mock.patch.object(b, 'H6_CACHE', 'cache'), mock.patch.object(b, 'H6_REPORT', 'cache.report.json'), \
                mock.patch.object(b, 'DEVICES', ('cpu',)), \
                mock.patch.object(b, 'begin', return_value=(c, 'sha', 'eid')), \
                mock.patch.object(b, 'committed_record', return_value=prep), \
                mock.patch.object(b, 'guard', return_value=g), mock.patch.object(b, 'ls_sets', return_value={}), \
                mock.patch.object(b, 'metrics_of', side_effect=oom), \
                mock.patch.object(b.p1, 'publish', side_effect=lambda path, rec: published.update(rec=rec)):
            rec = b.h6_stage(mock.Mock(device='cpu', log_name=None), root, log=lambda *a, **k: None, arm='a')
            self.assertEqual(rec['verdict'], 'TRAINED')               # descriptive only: written down, no stop
            self.assertIn('OutOfMemoryError', rec['descriptive']['ls_sets']['error'])
            b.verify_h6(root, c, rec, 'a', True, prep)
        shutil.rmtree(root / b.RUNS)


@unittest.skipIf(torch is None, 'requires torch')
class CrossEvalSealTest(unittest.TestCase):
    def test_val_only_and_skipped_without_v2(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'data/tactical/h6').mkdir(parents=True)
            _cache(root / 'data/tactical/h6', 'value_cache_v3', 5)
            c = {'data': {'v2_val': {}}}
            self.assertIsNone(b.cross_eval_sets(root, c))                 # SKIPPED without the v2 cache
            v2 = _cache(root / 'data/tactical/h6', 'value_cache_v2', 5)
            man = json.loads((v2 / 'manifest.json').read_text(encoding='utf-8'))
            c = {'data': {'v2_val': {'labels_sha256': man['labels_sha256']}}}
            calls = []
            real = load_value_cache

            def spy(cache, split, **kw):
                calls.append(split)
                if split == 'test':
                    raise AssertionError('the test split was opened')
                return real(cache, split, **kw)

            import h6_cross_eval as ce
            with mock.patch.object(ce, 'load_value_cache', side_effect=spy):
                v3, masks = b.cross_eval_sets(root, c)
            self.assertEqual(set(calls), {'val'})
            self.assertEqual(set(masks), {'new_loss', 'old_loss', 'proof_win', 'outcome_win', 'outcome_loss', 'all'})
            model = b.with_head(h3_model(), 64, 4)
            out = b.cross_eval(model, (v3, masks), 'cpu')
            self.assertEqual(set(out), {'raw', 'd4'})
            from h7r_p1 import file_sha256
            games = {'v3': file_sha256(root / b.H6_CACHE / 'val_games.json'),
                     'v2': file_sha256(v2 / 'val_games.json')}
            self.assertIsNotNone(b.cross_eval_sets(root, c, games))
            with self.assertRaisesRegex(ValueError, 'val_games'):     # Codex M4: changed since prepare
                b.cross_eval_sets(root, c, {**games, 'v2': '0' * 64})
            c['data']['v2_val']['labels_sha256'] = 'x'
            with self.assertRaises(ValueError):
                b.cross_eval_sets(root, c)


@unittest.skipIf(torch is None, 'requires torch')
class StageTwoTest(unittest.TestCase):
    """sp_stage on tiny caches with an 8x128 parent: the record, its checks, the offline source file and the stops
    (Codex M1, M3)."""

    @classmethod
    def setUpClass(cls):
        from hybrid import h7c_train as tr
        from model.checkpoint import save_checkpoint
        from h7r_p1 import file_sha256

        cls.tmp = TemporaryDirectory()
        root = Path(cls.tmp.name)
        cyc = _cache(root, 'cycle', 21, count=20)
        rep = _cache(root, 'replay', 22, count=60)
        cls.cycle = {s: load_value_cache(cyc, s)[0] for s in ('train', 'val')}
        cls.replay = {s: load_value_cache(rep, s)[0] for s in ('train', 'val')}
        cls.cfg = tr.ValueConfig.from_dict({**json.loads((ROOT / b.SP_RECIPE).read_text(encoding='utf-8')),
                                            'batch_size': 16, 'epochs': 1.0, 'evaluations': 2, 'device': 'cpu',
                                            'h6_guard_ratio': 100.0})
        cls.parent = b.with_head(h3_model(), 64, 4)
        cls.sets = {'cycle_train': cls.cycle['train'], 'cycle_val': cls.cycle['val'], 'replay_val': cls.replay['val']}
        cls.prep = {'checked': {'arms': {'a': {'frozen_state_sha256': state_sha256(frozen_state(cls.parent))}},
                                'sets': b.set_digests(cls.sets)}}
        h6 = b.run_dir(root, 'a', 'h6')
        h6.mkdir(parents=True)
        save_checkpoint(h6 / 'best.pt', cls.parent)
        (h6 / 'best.json').write_text(json.dumps({'model_config': {
            **json.loads(json.dumps(cls.parent.config.__dict__))}}), encoding='utf-8')
        cls.h6rec = {'verdict': 'TRAINED', 'files': {'best.pt': file_sha256(h6 / 'best.pt')},
                     'descriptive': {'ls_sets': {}}}
        cls.c = {'trunks': {'h3': {'checkpoint_sha256': 'x'}},
                 'data': {'ls': {'cycle_labels_sha256': 'c', 'replay_labels_sha256': 'r'}}}
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_stage(self, *, inputs=None, train=None, metrics=None, metrics_fn=None):
        root = self.root
        (root / b.record_path('sp-a')).unlink(missing_ok=True)
        shutil.rmtree(b.run_dir(root, 'a', 'sp'), ignore_errors=True)
        g = mock.Mock()
        g.check.return_value = {'commit': 'x', 'dirty': False}
        g.start = {'git': {'commit': 'x'}}
        data = inputs or (dict(self.cycle), dict(self.replay), self.sets)
        patches = [mock.patch.object(b, 'DEVICES', ('cpu',)),
                   mock.patch.object(b, 'begin', return_value=(self.c, 'sha', 'eid')),
                   mock.patch.object(b, 'committed_record',
                                     side_effect=lambda r, stage, e: self.prep if stage == 'prepare' else self.h6rec),
                   mock.patch.object(b, 'guard', return_value=g), mock.patch.object(b, 'sp_inputs', return_value=data),
                   mock.patch.object(b, 'sp_config', return_value=self.cfg)]
        if train is not None:
            from hybrid import h7c_train as tr
            patches.append(mock.patch.object(tr, 'train_value', side_effect=train))
        if metrics is not None:
            patches.append(mock.patch.object(b, 'metrics_of', return_value=metrics))
        if metrics_fn is not None:
            patches.append(mock.patch.object(b, 'metrics_of', side_effect=metrics_fn))
        for x in patches:
            x.start()
        try:
            b.sp_stage(mock.Mock(device='cpu', log_name=None), root, log=lambda *a, **k: None, arm='a')
        finally:
            for x in patches:
                x.stop()
        text = (root / b.record_path('sp-a')).read_text(encoding='utf-8')
        return json.loads(text, parse_constant=lambda x: self.fail(f'{x} in the record'))

    def verify(self, rec, files=True):
        with mock.patch.object(b, 'DEVICES', ('cpu',)), mock.patch.object(b, 'sp_config', return_value=self.cfg):
            b.verify_sp(self.root, self.c, rec, 'a', files, self.h6rec, self.prep)

    def test_candidate_record_and_its_offline_source(self):
        rec = self.run_stage()
        self.assertEqual(rec['verdict'], 'CANDIDATE')
        self.assertEqual(rec['parent'], {'checkpoint_sha256': self.h6rec['files']['best.pt']})
        self.assertEqual(rec['offline_source']['sets'], self.prep['checked']['sets'])
        self.verify(rec)
        bad = json.loads(json.dumps(rec))                     # Codex M1: a better score than measured
        bad['offline']['cycle_val']['raw']['all']['weighted_mse'] /= 4
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.verify(bad, files=False)                     # the record alone recomputes offline.json's SHA
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.verify(bad)
        bad = json.loads(json.dumps(rec))
        bad['offline']['replay_val']['calibrated']['all']['states'] = 1
        with self.assertRaisesRegex(ValueError, 'too few rows'):
            self.verify(bad, files=False)
        for edit, why in ((lambda r: r['training'].update(union_masking={}), 'masking'),
                          (lambda r: r['training'].update(evaluations=r['training']['evaluations'][-1:]),
                           'evaluation steps'),
                          (lambda r: r['training']['evaluations'][0].update(objective=0.0), 'objective'),
                          (lambda r: r.update(device='cuda'), 'device'),
                          (lambda r: r['config'].update(seed=1), 'config'),
                          (lambda r: r['offline_source'].update(model_sha256='0' * 64), 'linked')):
            bad = json.loads(json.dumps(rec))
            edit(bad)
            with self.assertRaisesRegex(ValueError, why):
                self.verify(bad, files=False)
        with self.assertRaisesRegex(ValueError, 'stage 1 stopped'):
            b.verify_sp(self.root, self.c, rec, 'a', False, {'verdict': 'STOP_RUNTIME'}, self.prep)

    def test_partial_offline_reading_is_a_stop(self):
        real = b.metrics_of

        def partial(model, sets, device):            # an evaluation that scored one row of each val set
            return real(model, {**sets, 'cycle_val': {k: v[:1] for k, v in sets['cycle_val'].items()},
                                'replay_val': {k: v[:1] for k, v in sets['replay_val'].items()}}, device)
        rec = self.run_stage(metrics_fn=partial)
        self.assertEqual(rec['verdict'], 'STOP_RUNTIME')
        self.assertIn('too few rows', rec['reason'])
        self.verify(rec)

    def test_oom_after_training_is_a_verifiable_stop(self):
        def oom(*a, **k):
            raise torch.OutOfMemoryError('CUDA out of memory in the offline metrics')
        rec = self.run_stage(metrics_fn=oom)
        self.assertEqual(rec['verdict'], 'STOP_RUNTIME')
        self.assertIn('offline evaluation: OutOfMemoryError', rec['reason'])
        self.assertIsNone(rec['candidate'])
        self.assertTrue(rec['training']['evaluations'])          # the training run is kept in the record
        self.verify(rec)

    def test_cuda_oom_is_a_verifiable_stop(self):
        def oom(*a, **k):
            raise torch.OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB')
        rec = self.run_stage(train=oom)
        self.assertEqual(rec['verdict'], 'STOP_RUNTIME')
        self.assertIn('OutOfMemoryError', rec['reason'])
        self.assertEqual(rec['parent'], {'checkpoint_sha256': self.h6rec['files']['best.pt']})
        self.verify(rec)
        with self.assertRaisesRegex(ValueError, 'parent'):
            self.verify({**rec, 'parent': None})
        self.assertEqual(b.judge_verdict({'a': rec, 'b': {'verdict': 'CANDIDATE'}})['verdict'], 'STOP_RUNTIME')

    def test_nonfinite_metrics_are_a_stop_not_a_crash(self):
        nan = {'raw': {'all': {'weighted_mse': float('nan')}}}
        rec = self.run_stage(metrics={'calibration': {'a': 1.0, 'b': 0.0}, 'cycle_val': nan,
                                      'replay_val': {'raw': {'all': {'weighted_mse': 0.5}}}})
        self.assertEqual(rec['verdict'], 'STOP_RUNTIME')
        self.assertIn('non-finite', rec['reason'])
        self.assertEqual(rec['offline']['cycle_val']['raw']['all']['weighted_mse'], 'NaN')
        self.verify(rec)
        self.assertEqual(b.judge_verdict({'a': {'verdict': 'CANDIDATE'}, 'b': rec})['verdict'], 'STOP_RUNTIME')

    def test_val_rows_in_a_train_split_stop(self):
        overlap = {k: torch.cat([self.cycle['train'][k][:3], self.replay['val'][k]]) for k in self.replay['val']}
        rec = self.run_stage(inputs=(dict(self.cycle), {**self.replay, 'val': overlap}, self.sets))
        self.assertEqual(rec['verdict'], 'STOP_RUNTIME')
        self.assertIn('union masking', rec['reason'])
        self.assertIsNone(rec['candidate'])
        self.verify(rec)
        rec = self.run_stage(inputs=(dict(self.cycle), {**self.replay, 'val': self.cycle['train']}, self.sets))
        self.assertEqual(rec['verdict'], 'STOP_RUNTIME')         # nothing left to guard with: a data error
        self.assertIn('ValueError', rec['reason'])
        self.verify(rec)


def sp(verdict, cycle=None, replay=None):
    rec = {'verdict': verdict}
    if cycle is not None:
        rec['offline'] = {'cycle_val': {'raw': {'all': {'weighted_mse': cycle}}},
                          'replay_val': {'raw': {'all': {'weighted_mse': replay}}}}
    return rec


class JudgeTest(unittest.TestCase):
    def v(self, a, bb):
        return b.judge_verdict({'a': a, 'b': bb})

    def test_bands_are_exact(self):
        self.assertEqual(self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', 0.4, 0.5))['verdict'], 'PASS')
        self.assertEqual(self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', 0.39, 0.49))['verdict'], 'PASS')
        r = self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', 0.39, 0.52))
        self.assertEqual(r['verdict'], 'MIXED')
        # exact: 0.525 as a float is a hair above 1.05 x 0.5, so it is not within the guard
        self.assertEqual(self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', 0.39, 0.525))['verdict'], 'FAIL')
        self.assertEqual(self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', 0.39, 0.5249))['verdict'], 'MIXED')
        self.assertEqual(self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', 0.39, 0.53))['verdict'], 'FAIL')
        self.assertEqual(self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', 0.41, 0.51))['verdict'], 'FAIL')
        r = self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', 0.4002, 0.4999))
        self.assertEqual(r['verdict'], 'MIXED')
        self.assertEqual(r['near_one'], {'cycle_val': True, 'replay_val': True})

    def test_other_verdicts(self):
        self.assertEqual(self.v(sp('CANDIDATE', 0.4, 0.5), sp('NO_CANDIDATE'))['verdict'], 'FAIL')
        self.assertEqual(self.v(sp('NO_CANDIDATE'), sp('CANDIDATE', 0.4, 0.5))['verdict'], 'PASS_NO_CONTROL')
        self.assertEqual(self.v(sp('STOP_RUNTIME'), sp('CANDIDATE', 0.4, 0.5))['verdict'], 'STOP_RUNTIME')
        self.assertEqual(self.v(sp('CANDIDATE', 0.4, 0.5), sp('CANDIDATE', float('nan'), 0.5))['verdict'],
                         'STOP_RUNTIME')
        self.assertEqual(self.v(sp('CANDIDATE', 0.0, 0.5), sp('CANDIDATE', 0.4, 0.5))['verdict'], 'STOP_RUNTIME')
        for v in b.VERDICTS:
            self.assertIn(v, b.contract_body(ROOT)['rules']['next']) if torch is not None else None


class RunnerTest(unittest.TestCase):
    STUBS = '''
run_stage() { echo "RUN $1"; }
report() { :; }
field() { echo PASS; }
'''

    def drive(self, last, field_body='echo PASS'):
        script = (f'BIGNET_B1_SOURCE_ONLY=1 source scripts/bignet_b1_run.sh\n{self.STUBS}\n'
                  f'field() {{ {field_body} ; }}\nrun_all {last}\n')
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def test_runner_order_and_stops(self):
        if shutil.which('bash') is None:
            self.skipTest('requires bash')
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/bignet_b1_run.sh')], check=True)
        r = self.drive('judge')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual([x for x in r.stdout.split('\n') if x.startswith('RUN')],
                         [f'RUN {s}' for s in b.STAGES])
        r = self.drive('h6-b')
        self.assertEqual([x for x in r.stdout.split('\n') if x.startswith('RUN')], ['RUN prepare', 'RUN h6-a',
                                                                                     'RUN h6-b'])
        r = self.drive('judge', 'echo STOP_RUNTIME')
        self.assertEqual([x for x in r.stdout.split('\n') if x.startswith('RUN')], ['RUN prepare'])
        text = (ROOT / 'scripts/bignet_b1_run.sh').read_text(encoding='utf-8')
        self.assertIn('export OMP_NUM_THREADS=4', text)
        self.assertIn('STAGES=(' + ' '.join(b.STAGES) + ')', text)


if __name__ == '__main__':
    unittest.main()
