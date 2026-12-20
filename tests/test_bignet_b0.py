"""BIGNET-B0-1 tools (scripts/bignet_b0.py): recipe table, bands, finalists, choose, test demotion, judge, the
CPU-mapped resume with its cleanup, the resume A / A2 / B comparison, run summaries. No GPU: a tiny cache."""
from argparse import Namespace
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'src', ROOT / 'scripts', ROOT / 'tests'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None

import bignet_b0 as b  # noqa: E402


class RecipeTableTest(unittest.TestCase):
    def test_batch_rows_windows_and_eval_counts(self):
        self.assertEqual(b.steps_per_epoch(1024), 3103)
        self.assertEqual(b.steps_per_epoch(512), 6207)
        self.assertEqual((b.total_steps(1024, 15), b.total_steps(512, 15)), (46545, 93105))
        self.assertEqual((b.total_steps(1024, 10), b.total_steps(512, 10)), (31030, 62070))
        self.assertEqual(b.window(1024), (27000, 31030))
        self.assertEqual(b.window(512), (54000, 62070))
        for batch in b.BATCH:
            self.assertEqual(len(b.eval_steps(batch, 10)), 11)
            self.assertEqual(len(b.eval_steps(batch, 15)), 16)
            self.assertEqual(b.eval_count(batch, 10), 11)
            self.assertEqual(b.eval_count(batch, 15), 16)
            self.assertIn(b.window(batch)[0], b.eval_steps(batch, 10))
        self.assertEqual(b.BATCH[512]['learning_rate'] * 2, b.BATCH[1024]['learning_rate'])
        self.assertEqual(b.compute('n1'), b.Fraction(27, 8))
        self.assertEqual([b.compute(x) for x in ('n0b', 'n2', 'n3')], [1, 6, 10])

    def test_reference_seeds_and_contract_body(self):
        ref = b.h3_reference(ROOT)
        self.assertEqual((ref['val']['hits'], ref['val']['states']), (66728, 127316))
        self.assertEqual({k: v['hits'] for k, v in ref['probes'].items()},
                         {'must_block': 40, 'immediate_win': 38, 'vcf': 28})
        self.assertAlmostEqual(ref['window']['delta_pp'], 0.0613, places=4)
        self.assertEqual({k: v for k, v in b.seed_conflicts(ROOT).items() if v}, {})
        body = b.contract_body(ROOT)
        self.assertEqual(set(body), b.KEYS)
        self.assertEqual(list(body['approved']), list(b.APPROVALS))
        self.assertFalse(any(body['approved'].values()))
        self.assertEqual([r['path'] for r in body['sources']], list(b.SOURCES))


def ctx(val=(5000, 10000), test=(5000, 10000)):
    return {'reference': {'val': {'hits': val[0], 'states': val[1]}, 'test': {'hits': test[0], 'states': test[1]}},
            'rules': {'tactical_min': {'must_block': 40, 'immediate_win': 38, 'vcf': 28}}}


def entry(band, hits_, dev=None, verdict='TRAINED'):
    return {'verdict': verdict, 'band': band, 'hits': hits_, 'states': 10000, 'recipe_deviation': dev}


def sel_of(entries, extend=()):
    full = {'n0b': {'verdict': 'TRAINED'}, **entries}
    return {'candidates': full, 'auto_finalists': b.auto_finalists(full), 'extend': list(extend),
            'deviated_finalists': [x for x in b.auto_finalists(full) if full[x]['recipe_deviation']]}


def ext(band):
    return {'verdict': 'TRAINED', 'ext_band': band, 'delta_pp': 0.0}


class BandAndFinalistTest(unittest.TestCase):
    def test_band_boundaries_are_exact(self):
        c = ctx()
        for h, want in ((5200, 'GO'), (5199, 'MARGINAL'), (5100, 'MARGINAL'), (5099, 'STOP')):
            self.assertEqual(b.band(c, {'hits': h, 'states': 10000}, True)[0], want, h)
        self.assertEqual(b.band(c, {'hits': 6000, 'states': 10000}, False)[0], 'STOP')

    def test_auto_finalists(self):
        e = {'n1': entry('GO', 5200), 'n2': entry('GO', 5299), 'n3': entry('GO', 5300)}
        self.assertEqual(b.auto_finalists(e), ['n1', 'n3'])           # n3 is exactly 1.0pp above n1
        e['n3'] = entry('GO', 5299)
        self.assertEqual(b.auto_finalists(e), ['n1'])                 # best below 1.0pp above the smallest
        e = {'n1': entry('MARGINAL', 5150), 'n2': entry('GO', 5250), 'n3': entry('STOP', 5000)}
        self.assertEqual(b.auto_finalists(e), ['n2'])
        self.assertEqual(b.auto_finalists(e, exclude=('n2',)), [])


class ChooseTest(unittest.TestCase):
    def test_extension_takes_only_the_free_seat(self):
        sel = sel_of({'n1': entry('GO', 5200), 'n2': entry('MARGINAL', 5150), 'n3': entry('MARGINAL', 5160)},
                     extend=('n2', 'n3'))
        exts = {'n2': ext('EXT_GO'), 'n3': ext('EXT_GO')}
        self.assertTrue(b.choose_needed(sel, exts))
        with self.assertRaises(ValueError):                         # Codex PR 38 v2 M2: n1 must keep its seat
            b.choose_body(sel, exts, [], ['n2', 'n3'], False)
        out = b.choose_body(sel, exts, [], ['n3'], False)
        self.assertEqual((out['finalists'], out['primary']), (['n1', 'n3-e15'], 'SELECTED'))
        self.assertEqual(b.choose_body(sel, exts, [], [], False)['finalists'], ['n1'])

    def test_replace_second_and_upgrade_rules(self):
        sel = sel_of({'n1': entry('GO', 5200), 'n2': entry('STOP', 5050), 'n3': entry('GO', 5400)}, extend=('n2',))
        exts = {'n2': ext('EXT_MARGINAL')}                            # STOP -> EXT_MARGINAL is a band rise
        self.assertEqual(sel['auto_finalists'], ['n1', 'n3'])
        with self.assertRaises(ValueError):
            b.choose_body(sel, exts, [], ['n2'], False)
        self.assertEqual(b.choose_body(sel, exts, [], ['n2'], True)['finalists'], ['n1', 'n2-e15'])
        with self.assertRaises(ValueError):                         # not a band rise
            b.choose_body(sel, {'n2': ext('EXT_STOP')}, [], ['n2'], False)

    def test_batch_512_seat_and_no_primary(self):
        sel = sel_of({'n1': entry('GO', 5200, dev='batch_512'), 'n2': entry('GO', 5250), 'n3': entry('STOP', 5000)})
        self.assertEqual(sel['auto_finalists'], ['n1'])
        self.assertTrue(b.choose_needed(sel, {}))
        self.assertEqual(b.choose_body(sel, {}, [], [], False)['confirmed_deviation'], ['n1'])
        self.assertEqual(b.choose_body(sel, {}, ['n1'], [], False)['finalists'], ['n2'])   # the seat passes on
        with self.assertRaises(ValueError):                         # only a 512 GO candidate can be removed
            b.choose_body(sel, {}, ['n2'], [], False)
        sel = sel_of({'n1': entry('GO', 5200, dev='batch_512'), 'n2': entry('MARGINAL', 5150),
                      'n3': entry('MARGINAL', 5160)}, extend=('n2',))
        out = b.choose_body(sel, {'n2': ext('EXT_GO')}, ['n1'], ['n2'], False)
        self.assertEqual((out['finalists'], out['primary']), (['n2-e15'], 'NO_PRIMARY_SELECTION'))

    def test_removed_512_seat_passes_to_the_next_go(self):
        # Codex review of ed2be14, M3: n3 (512) removed -> its seat goes to n2, the 1.0pp rule is not re-applied
        sel = sel_of({'n1': entry('GO', 5500), 'n2': entry('GO', 5530), 'n3': entry('GO', 5700, dev='batch_512')})
        self.assertEqual(sel['auto_finalists'], ['n1', 'n3'])
        self.assertEqual(b.choose_body(sel, {}, ['n3'], [], False)['finalists'], ['n1', 'n2'])
        self.assertEqual(b.choose_body(sel, {}, [], [], False)['finalists'], ['n1', 'n3'])

    def test_choose_refused_when_not_needed(self):
        sel = sel_of({'n1': entry('GO', 5200), 'n2': entry('STOP', 5000), 'n3': entry('STOP', 5000)})
        with self.assertRaises(ValueError):
            b.choose_body(sel, {}, [], [], False)


class TestAndJudgeTest(unittest.TestCase):
    def run_judge(self, entries, test_results, exts=None, ch=None):
        sel = sel_of(entries)
        test = {'finalists': list(test_results), 'results': test_results}
        return b.judge(sel, exts or {}, ch, test)

    def test_demotion_and_the_unadvanced_go(self):
        c = ctx(test=(5000, 10000))
        r = b.test_result(c, 'n1', 'GO', {'top1': 0.5099, 'states': 10000})
        self.assertEqual((r['passed'], r['band_after']), (False, 'MARGINAL'))
        self.assertEqual(b.test_result(c, 'n1', 'GO', {'top1': 0.51, 'states': 10000})['band_after'], 'GO')
        self.assertEqual(b.test_result(c, 'n2-e15', 'EXT_MARGINAL', {'top1': 0.5, 'states': 10000})['band_after'],
                         'EXT_STOP')
        # Codex PR 38 v3 minor: n1 and n2 GO, only n1 advanced and lowered by test -> MARGINAL, not GO
        e = {'n1': entry('GO', 5200), 'n2': entry('GO', 5250), 'n3': entry('STOP', 5000)}
        out = self.run_judge(e, {'n1': {'band_after': 'MARGINAL'}})
        self.assertEqual(out['verdict'], 'MARGINAL')
        self.assertEqual(self.run_judge(e, {'n1': {'band_after': 'GO'}})['verdict'], 'GO')

    def test_other_verdicts(self):
        stop = {'n1': entry('STOP', 5000), 'n2': entry('STOP', 5010), 'n3': entry('STOP', 5020)}
        out = self.run_judge(stop, {}, exts={'n3': ext('EXT_GO')})
        self.assertEqual(out['verdict'], 'STOP')
        self.assertEqual(out['next'], 'user decision on the extension results')
        oom = {x: {'verdict': 'NOT_MEASURED'} for x in b.JUDGED}
        self.assertEqual(self.run_judge(oom, {})['verdict'], 'NOT_MEASURED')
        oom['n2'] = {'verdict': 'STOP_RUNTIME'}
        self.assertEqual(self.run_judge(oom, {})['verdict'], 'STOP_RUNTIME')
        e = {'n1': entry('GO', 5200, dev='batch_512'), 'n2': entry('MARGINAL', 5150), 'n3': entry('STOP', 5000)}
        out = self.run_judge(e, {'n2-e15': {'band_after': 'EXT_GO'}}, exts={'n2': ext('EXT_GO')},
                             ch={'primary': 'NO_PRIMARY_SELECTION'})
        self.assertEqual(out['verdict'], 'NO_PRIMARY_SELECTION')
        self.assertEqual(out['extensions']['n2']['ext_band_after'], 'EXT_GO')
        part = {'n1': {'verdict': 'NOT_MEASURED'}, 'n2': entry('MARGINAL', 5150), 'n3': entry('STOP', 5000)}
        out = self.run_judge(part, {})
        self.assertEqual((out['verdict'], out['not_measured']), ('MARGINAL', ['n1']))


@unittest.skipIf(torch is None, 'requires torch')
class TinyRunTest(unittest.TestCase):
    """A tiny cache and recipe under a temporary root; module constants scaled down for the CPU."""

    @classmethod
    def setUpClass(cls):
        from hybrid.h3_cache import build_cache
        from test_h3 import random_games, write_games

        cls.tmp = TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        write_games(cls.root / 'games.jsonl.gz', random_games(count=60, seed=7))
        cls.manifest = build_cache(cls.root / 'games.jsonl.gz', cls.root / 'cache')
        (cls.root / 'configs/hybrid').mkdir(parents=True)
        text = (ROOT / b.RECIPE).read_text(encoding='utf-8')
        text = text.replace('cache_dir: data/external/renjunet/h3_cache', 'cache_dir: cache')
        text = text.replace('device: cuda', 'device: cpu').replace('torch_threads: 4', 'torch_threads: 1')
        (cls.root / b.RECIPE).write_text(text, encoding='utf-8')
        cls.n = cls.manifest['splits']['train']['states']

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        small = {x: {'channels': 8, 'blocks': 1, 'seed': 5 + i} for i, x in enumerate(b.CANDIDATES)}
        spe = self.n // 16
        self.total = 2 * spe
        ws = (self.total // 3 - 1) * 3
        batch = {1024: {'batch_size': 16, 'learning_rate': 3e-3, 'warmup_steps': 2, 'eval_every': 3,
                        'checkpoint_every': 3, 'log_every': 1, 'window_start': ws},
                 512: {'batch_size': 8, 'learning_rate': 1.5e-3, 'warmup_steps': 4, 'eval_every': 6,
                       'checkpoint_every': 6, 'log_every': 2, 'window_start': 2 * ws}}
        resume = {**b.RESUME, 'steps': 12, 'restart': 6, 'log_every': 3, 'eval_every': 6, 'checkpoint_every': 6,
                  'outputs': 8}
        self.patches = [mock.patch.object(b, 'CANDIDATES', small), mock.patch.object(b, 'TRAIN_STATES', self.n),
                        mock.patch.object(b, 'BATCH', batch), mock.patch.object(b, 'EPOCHS', {'e10': 2, 'e15': 3}),
                        mock.patch.object(b, 'RESUME', resume), mock.patch.object(b, 'DEVICES', ('cpu',))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        torch.use_deterministic_algorithms(False)

    def test_run_summary_of_a_finished_run(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp, 'n1', 'e10')
            cfg = b.make_config(self.root, 'n1', 1024, 2, out, 'cpu')
            t = b.make_trainer(cfg, log=lambda *a, **k: None)
            self.assertEqual(t.total_steps, self.total)
            t.train()
            s = b.run_summary(ctx(), out, 'n1', 1024, 'e10')
            self.assertEqual([e['step'] for e in s['evals']], b.eval_steps(1024, 2))
            self.assertEqual(s['window']['end'], self.total)
            self.assertEqual(set(s['probes']['counts']), {'must_block', 'immediate_win', 'vcf', 'avoid'})
            self.assertIn(s['best']['step'], b.eval_steps(1024, 2))
            (out / 'evals' / f"step-{b.eval_steps(1024, 2)[0]}.pt").unlink()
            with self.assertRaises(ValueError):
                b.run_summary(ctx(), out, 'n1', 1024, 'e10', probes=False)

    def test_clean_after_snapshot_and_best_restore(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp, 'run')
            cfg = b.make_config(self.root, 'n1', 1024, 2, out, 'cpu')
            t = b.make_trainer(cfg, log=lambda *a, **k: None)
            t.total_steps = 6
            t.train()
            snap = torch.load(out / 'snapshot.pt', map_location='cpu', weights_only=False)
            shutil.copyfile(out / 'snapshot.pt', Path(tmp, 'snap6.pt'))
            t.total_steps = 9                     # steps an interrupted process wrote after the snapshot at 6
            t.train()
            meta = json.loads((out / 'best.json').read_text(encoding='utf-8'))
            meta['step'] = 9                      # as if step 9 had become best after that snapshot
            (out / 'best.json').write_text(json.dumps(meta), encoding='utf-8')
            shutil.copyfile(Path(tmp, 'snap6.pt'), out / 'snapshot.pt')
            with (out / 'train.jsonl').open('a', encoding='utf-8') as f:
                f.write('{"step": 1')               # m1: a line cut off by the interruption
            fresh = b.make_trainer(cfg, log=lambda *a, **k: None)
            info = fresh.resume(out / 'snapshot.pt')
            self.assertEqual(info['snapshot_step'], 6)
            self.assertEqual(info['lines']['metrics.jsonl'], 1)
            self.assertEqual(info['lines']['train.jsonl'], 4)  # steps 7, 8, 9 and the cut-off line
            self.assertEqual(info['evals'], [9])
            self.assertTrue(info['best_restored'])
            self.assertTrue(all(r['step'] <= 6 for r in b.read_jsonl(out / 'train.jsonl')))
            self.assertEqual(json.loads((out / 'best.json').read_text(encoding='utf-8'))['step'], snap['best']['step'])
            a = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)['model_state']
            e = torch.load(out / 'evals' / f"step-{snap['best']['step']}.pt", map_location='cpu',
                           weights_only=True)['model_state']
            self.assertTrue(all(torch.equal(a[k], e[k]) for k in a))
            fresh.total_steps = 12
            fresh.train()
            self.assertEqual([m['step'] for m in b.read_jsonl(out / 'metrics.jsonl')], [3, 6, 9, 12])

    def test_resume_test_passes_and_detects_a_difference(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name, phases in (('A', ['A']), ('A2', ['A']), ('B', ['B1', 'B2'])):
                for ph in phases:
                    b.resume_part(Namespace(cand='n0b', batch='1024', out=str(base / name), phase=ph, device='cpu'),
                                  root=self.root)
            got = b.compare_resume(base)
            self.assertTrue(got['pass'], got['equal'])
            self.assertEqual(got['lr_steps'], 12)
            self.assertEqual(got['max_abs_diff']['B_A'], {'weights': 0.0, 'outputs': 0.0})
            schedule = b.make_config(self.root, 'n0b', 1024, 2, base, 'cpu')
            self.assertEqual(schedule.eval_every, 3)              # the training recipe keeps its own intervals
            part = json.loads((base / 'B' / 'B2.json').read_text(encoding='utf-8'))
            part['lr_trace'][-1] *= 1.0000001
            (base / 'B' / 'B2.json').write_text(json.dumps(part), encoding='utf-8')
            self.assertFalse(b.compare_resume(base)['pass'])

    def test_smoke_part_keeps_the_schedule(self):
        with TemporaryDirectory() as tmp, mock.patch.object(b, 'SMOKE_STEPS', 6):
            res = b.smoke_part(Namespace(cand='n2', batch='1024', out=str(Path(tmp, 's')), device='cpu'),
                               root=self.root)
            self.assertFalse(res['oom'])
            self.assertEqual(len(res['window_rates']), 5)
            est = b.estimate_hours(res)
            self.assertGreater(est['e15'], est['e10'])

    def test_train_stage_record_recomputes(self):
        c = {**ctx(val=(1, 10), test=(1, 10)),
             'data': {'cache_dir': 'cache', 'splits': {'val': {'states': self.manifest['splits']['val']['states']}}}}
        c['rules']['tactical_min'] = {'must_block': 0, 'immediate_win': 0, 'vcf': 0}
        smoke = {'candidates': {'n1': {'batch': 1024, 'recipe_deviation': None}}, 'resume_allowed': True}
        published = {}
        g = mock.Mock()
        g.check.return_value = {'commit': 'x', 'dirty': False}
        with mock.patch.object(b, 'begin', return_value=(c, 'sha', 'eid')), \
                mock.patch.object(b, 'committed_record', return_value=smoke), \
                mock.patch.object(b, 'guard', return_value=g), mock.patch.object(b, 'check_cache'), \
                mock.patch.object(b.p1, 'publish', side_effect=lambda path, rec: published.update(rec=rec)):
            rec = b.train_stage(Namespace(device='cpu'), self.root, log=lambda *a, **k: None, cand='n1', ep='e10')
        self.assertEqual(rec, published['rec'])
        self.assertEqual((rec['verdict'], rec['config']['out_dir']), ('TRAINED', f'{b.RUNS}/n1/e10'))
        self.assertIn(rec['band'], b.BANDS)
        b.verify_train(self.root, c, rec, 'n1', 'e10', True, smoke)
        bad = json.loads(json.dumps(rec))
        bad['best']['hits'] += 1
        with self.assertRaises(ValueError):
            b.verify_train(self.root, c, bad, 'n1', 'e10', True, smoke)
        dev = {'candidates': {'n1': {'batch': 1024, 'recipe_deviation': 'batch_512'}}}
        with self.assertRaises(ValueError):                         # M2: the deviation comes from smoke
            b.verify_train(self.root, c, rec, 'n1', 'e10', False, dev)
        with self.assertRaises(ValueError):
            b.verify_train(self.root, c, rec, 'n1', 'e10', False, {'candidates': {'n1': {'batch': None}}})
        shutil.rmtree(self.root / b.RUNS)

    def test_prepare_run_dir(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp, 'n1', 'e10')
            self.assertIsNone(b.prepare_run_dir(out, True))
            out.mkdir(parents=True)
            (out / 'train.jsonl').write_text('{"step": 1}\n', encoding='utf-8')
            self.assertIsNone(b.prepare_run_dir(out, True))          # no snapshot: moved aside
            self.assertFalse(out.exists())
            out.mkdir()
            (out / 'snapshot.pt').write_bytes(b'x')
            self.assertEqual(b.prepare_run_dir(out, True), out / 'snapshot.pt')
            self.assertIsNone(b.prepare_run_dir(out, False))         # resume not allowed: moved aside
            events = b.read_jsonl(Path(tmp, 'n1', 'events.jsonl'))
            self.assertEqual([e['had_snapshot'] for e in events], [False, True])
            self.assertEqual(len([p for p in Path(tmp, 'n1').iterdir() if p.name.startswith('aborted-')]), 2)


def attempt(batch, oom=False):
    return ({'batch': batch, 'oom': True, 'error': 'oom'} if oom else
            {'batch': batch, 'oom': False, 'steps': b.SMOKE_STEPS, 'samples_per_second': 1000.0, 'eval_seconds': 5.0,
             'train_seconds': 60.0, 'window_rates': [1000.0], 'peak_memory_bytes': 1})


def smoke_rec(n3_oom=False):
    cands = {x: b.smoke_candidate([attempt(1024)]) for x in b.CANDIDATES}
    if n3_oom:
        cands['n3'] = b.smoke_candidate([attempt(1024, True), attempt(512, True)])
    runs = [{'candidate': x, 'batch': 1024, 'pass': True, 'lr_steps': b.RESUME['steps'],
             'equal': {k: dict.fromkeys(b.RESUME_ITEMS, True) for k in ('A_A2', 'B_A')}}
            for x in b.RESUME['candidates'] if cands[x]['batch']]
    ok = b.resume_allowed(runs)
    return {'candidates': cands, 'measured': [x for x in b.JUDGED if cands[x]['batch']], 'device': 'cuda',
            'resume_test': {'runs': runs, 'verdict': 'PASS' if ok else 'FAIL'}, 'resume_allowed': ok,
            'estimate_hours_total': b.total_hours(cands), 'verdict': 'PASS'}


class SmokeRecordTest(unittest.TestCase):
    def test_a_sound_record_verifies(self):
        b.verify_smoke(ROOT, smoke_rec(), files=False)
        rec = smoke_rec(n3_oom=True)
        self.assertFalse(rec['resume_allowed'])                    # M5: no n3 test, no resume
        b.verify_smoke(ROOT, rec, files=False)

    def test_broken_records_are_refused(self):
        # Codex review of ed2be14, M2: missing candidates, attempts or resume runs must not verify
        for breaker in (lambda r: r['candidates'].pop('n2'),
                        lambda r: r['candidates']['n1'].update(attempts=[]),
                        lambda r: r['candidates']['n1'].update(attempts=[attempt(512)], batch=512,
                                                               recipe_deviation='batch_512'),
                        lambda r: r['candidates']['n1'].update(attempts=[attempt(1024), attempt(512)]),
                        lambda r: r['resume_test'].update(runs=[]),
                        lambda r: r['resume_test']['runs'][1].update(lr_steps=299),
                        lambda r: r.update(resume_allowed=False),
                        lambda r: r['candidates']['n2'].update(recipe_deviation='batch_512'),
                        lambda r: r['resume_test']['runs'][0].update(equal={}),       # re-review minor
                        lambda r: r['resume_test']['runs'][1]['equal']['B_A'].pop('state')):
            rec = smoke_rec()
            breaker(rec)
            with self.assertRaises((ValueError, KeyError, IndexError)):
                b.verify_smoke(ROOT, rec, files=False)

    def test_attempts_are_checked_against_result_files(self):
        # Codex re-review of a18b9b1, M1: n3 worked at 1,024 on disk but the record says OOM at both batches
        def write(root, cand, res):
            d = b.smoke_dir(root, cand, res['batch'])
            d.mkdir(parents=True, exist_ok=True)
            (d / 'result.json').write_text(json.dumps(res), encoding='utf-8')

        def check(root, rec):
            with mock.patch.object(b, 'compare_resume', side_effect=lambda base: {
                    k: next(t for t in rec['resume_test']['runs'] if t['candidate'] == base.name)[k]
                    for k in ('equal', 'lr_steps', 'pass')}):
                b.verify_smoke(root, rec, files=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for x in b.CANDIDATES:
                write(root, x, attempt(1024))
            check(root, smoke_rec())
            lied = smoke_rec(n3_oom=True)
            with self.assertRaises(ValueError):                    # success on disk, OOM in the record
                check(root, lied)
            write(root, 'n3', attempt(1024, True))
            with self.assertRaises(ValueError):                    # a 512 attempt with no result file
                check(root, lied)
            write(root, 'n3', attempt(512, True))
            check(root, lied)
            write(root, 'n2', attempt(512))
            with self.assertRaises(ValueError):                    # a 512 folder after a working 1,024
                check(root, smoke_rec(n3_oom=True))
            shutil.rmtree(b.smoke_dir(root, 'n2', 512))
            (b.smoke_dir(root, 'n1', 1024) / 'result.json').unlink()
            with self.assertRaises(ValueError):                    # a missing result file
                check(root, smoke_rec(n3_oom=True))

    def test_resume_allowed_needs_n0b_and_n3(self):
        good = [{'candidate': 'n0b', 'pass': True}, {'candidate': 'n3', 'pass': True}]
        self.assertTrue(b.resume_allowed(good))
        self.assertFalse(b.resume_allowed(good[:1]))
        self.assertFalse(b.resume_allowed([good[0], {'candidate': 'n2', 'pass': True}]))
        self.assertFalse(b.resume_allowed([good[0], {'candidate': 'n3', 'pass': False}]))


class TestRecordTest(unittest.TestCase):
    def test_test_record_is_checked_against_the_contract(self):
        # Codex review of ed2be14, M1: a 1-state, 100% CPU result with no data identity must not verify
        c = {**ctx(test=(5000, 10000)), 'data': {'splits': {'test': {'states': 10000, 'sha256': 'f' * 64}}}}
        sel = sel_of({'n1': entry('GO', 5200), 'n2': entry('STOP', 5000), 'n3': entry('STOP', 5000)})
        src = {'band': 'GO', 'files': {'best.pt': 'm' * 64}}
        good = {'finalists': ['n1'], 'device': 'cuda', 'verdict': 'TESTED',
                'data': {'test': {'states': 10000, 'sha256': 'f' * 64}},
                'results': {'n1': {**b.test_result(c, 'n1', 'GO', {'top1': 0.52, 'states': 10000}),
                                   'model_sha256': 'm' * 64}}}
        bad = json.loads(json.dumps(good))
        bad.update(device='cpu', data=None)
        bad['results']['n1'] = {**b.test_result(c, 'n1', 'GO', {'top1': 1.0, 'states': 1}), 'model_sha256': 'm' * 64}
        with TemporaryDirectory() as tmp, mock.patch.object(b, 'check_stamp'), \
                mock.patch.object(b, 'committed', return_value=True), \
                mock.patch.object(b, 'record_if_committed', return_value=None), \
                mock.patch.object(b, 'committed_record', side_effect=lambda root, s, eid: sel if s == 'select'
                                  else src):
            path = Path(tmp) / b.record_path('test')
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(good), encoding='utf-8')
            b.verify_stage(Path(tmp), c, 'e', 'test')
            path.write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaises(ValueError):
                b.verify_stage(Path(tmp), c, 'e', 'test')


class StageListTest(unittest.TestCase):
    def test_applicable_follows_the_select_record(self):
        recs = {'select': {'extend': ['n3']}, 'choose': None}
        with mock.patch.object(b, 'record_if_committed', side_effect=lambda root, s, eid: recs.get(s)):
            self.assertEqual(b.applicable(ROOT, 'e', 'test'),
                             ['prepare', 'smoke', 'train-n0b', 'train-n1', 'train-n2', 'train-n3', 'select',
                              'extend-n3'])
            recs['choose'] = {'finalists': []}
            self.assertEqual(b.applicable(ROOT, 'e', 'judge')[-2:], ['choose', 'test'])

    def test_finalists_need_choose_when_required(self):
        sel = sel_of({'n1': entry('GO', 5200, dev='batch_512'), 'n2': entry('STOP', 5000), 'n3': entry('STOP', 5000)})
        with mock.patch.object(b, 'record_if_committed', return_value=None), self.assertRaises(ValueError):
            b.finalists_of(ROOT, 'e', sel, {})
        plain = sel_of({'n1': entry('GO', 5200), 'n2': entry('STOP', 5000), 'n3': entry('STOP', 5000)})
        with mock.patch.object(b, 'record_if_committed', return_value=None):
            self.assertEqual(b.finalists_of(ROOT, 'e', plain, {}), (['n1'], None))
        with mock.patch.object(b, 'record_if_committed', return_value={'finalists': ['n1']}), \
                self.assertRaises(ValueError):                      # a choose record where none was needed
            b.finalists_of(ROOT, 'e', plain, {})


class RunnerTest(unittest.TestCase):
    STUBS = '''
run_stage() { echo "RUN $1"; }
report() { :; }
field() { echo PASS; }
tracked() { return 1; }
'''

    def drive(self, needs_body, last, *extra):
        script = (f'BIGNET_B0_SOURCE_ONLY=1 source scripts/bignet_b0_run.sh\n{self.STUBS}\n'
                  f'needs() {{ {needs_body} ; }}\nrun_all {last} {" ".join(extra)}\n')
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def test_runner_parses_and_stops_where_asked(self):
        if shutil.which('bash') is None:
            self.skipTest('requires bash')
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/bignet_b0_run.sh')], check=True)
        no_ext = 'case "$1" in *extend*) echo "" ;; *) echo False ;; esac'
        r = self.drive(no_ext, 'judge')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('RUN test', r.stdout)
        # Codex review of ed2be14, M4: an unlisted extension as LAST stops before test
        r = self.drive(no_ext, 'extend-n3')
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn('RUN test', r.stdout)
        self.assertIn('extend-n3 is not needed', r.stdout)
        r = self.drive('return 3', 'judge')                        # a failing needs helper stops the run
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn('RUN test', r.stdout)
        need = 'case "$1" in *extend*) echo "n3" ;; *) echo True ;; esac'
        r = self.drive(need, 'judge')                              # choose required: stop before test
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('RUN extend-n3', r.stdout)
        self.assertNotIn('RUN test', r.stdout)
        r = self.drive(need, 'choose', '--extension', 'n3')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('RUN choose', r.stdout)
        self.assertIn('RUN judge', r.stdout)


if __name__ == '__main__':
    unittest.main()
