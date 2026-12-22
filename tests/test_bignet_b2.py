"""BIGNET-B2-1 tools (scripts/bignet_b2.py, hybrid.bignet_b2_seeds): the contract body, the seeds, the comparison
verdicts, the measure plan and pool (stand-in workers, no engine), the timing summary and its bootstrap, the
equal-time and B3 rules, the record recomputation and the runner. The engine stages run only on the desktop."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'src', ROOT / 'scripts', ROOT / 'tests', ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bignet_b2 as b  # noqa: E402
from hybrid import bignet_b2_seeds as seeds  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# --- stand-in measure workers (module level: the spawn pool imports this module) ------------------------------------
_FAKE: dict = {}


def fake_init(mode, side, device, warm, counter, ready, start, stop):
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    _FAKE.update(stop=stop, warm=warm[i]['game_index'])
    ready.put(os.getpid())
    start.wait()


def fake_game(task):
    if task.get('filler'):
        for _ in range(400):
            if _FAKE['stop'].is_set():
                return {'filler': True, 'stopped': True, 'game_index': task['game_index']}
            time.sleep(0.01)
        return {'filler': True, 'stopped': False, 'game_index': task['game_index']}
    rng = random.Random(task['game_seed'])
    plies = [{'seconds': round(0.001 + rng.random() * 0.004, 4), 'route': 'tree' if j % 3 else 'tactical'}
             for j in range(5 + task['game_index'] % 4)]
    time.sleep(math.fsum(p['seconds'] for p in plies))
    return {**task['identity'], 'game_index': task['game_index'], 'game_seed': task['game_seed'],
            'opening_seed': task['opening_seed'], 'plies': plies, 'truncated': False,
            'game_seconds': round(math.fsum(p['seconds'] for p in plies), 2), 'worker_identity': {'w': 1},
            'worker_pid': os.getpid(), 'ended': time.perf_counter(), 'warm': _FAKE['warm'],
            'calls': {'policy': 3, 'value': 5, 'value_cache_hits': 1}, 'peak_vram_bytes': None}


def per_game(values):
    return [{'game_index': i, 'seconds': s, 'moves': m, 'game_seconds': g} for i, (s, m, g) in enumerate(values)]


@unittest.skipUnless(HAS_TORCH, 'torch')
class ContractTest(unittest.TestCase):
    def test_body(self):
        from analysis import tb_v3

        body = b.contract_body(ROOT)
        self.assertEqual(set(body), b.KEYS)
        self.assertEqual(list(body['approved']), list(b.APPROVALS))
        self.assertFalse(any(body['approved'].values()))
        self.assertEqual([r['path'] for r in body['sources']], list(b.SOURCES))
        pairs = body['models']['pairs']
        self.assertEqual(set(pairs), set(b.PAIR_FILES))
        self.assertEqual({k: v['identity']['value_checkpoint_sha256'][:8] for k, v in pairs.items()},
                         {'big': 'd2d784cb', 'h3c5': '4e28a62a', 'h3b1a': '61c9563c', 'h3h6': 'a0fcccc4'})
        self.assertEqual(pairs['big']['identity']['policy_checkpoint_sha256'][:12], 'dc3aea8b7c15')
        self.assertEqual(pairs['h3h6']['identity'], {k: tb_v3.MODELS[k] for k in b.MODEL_KEYS})
        for name in ('h3c5', 'h3b1a'):
            self.assertEqual({k: pairs[name]['identity'][k] for k in b.POLICY_KEYS},
                             {k: tb_v3.MODELS[k] for k in b.POLICY_KEYS})
        self.assertEqual(body['models']['ls_r1']['raw_sha256'][:8], 'bcea53b9')
        self.assertEqual(body['stages'], {'prepare': 'prepare', 'g0': 'run', 'r1': 'run', 'measure': 'run',
                                          'judge': 'run'})
        self.assertEqual([c['name'] for c in body['configs']], [c['name'] for c in b.CONFIGS])

    def test_sources_exist(self):
        for rel in b.SOURCES:
            self.assertTrue((ROOT / rel).is_file(), rel)


class SeedTest(unittest.TestCase):
    def test_blocks(self):
        blocks = [seeds.MEASURED, seeds.WARMUP, seeds.SMOKE, seeds.FILLER]
        idx = [i for r in blocks for i in r]
        self.assertEqual(len(idx), len(set(idx)))
        self.assertEqual((len(seeds.MEASURED), len(seeds.WARMUP)), (40, b.WORKERS))
        self.assertEqual((seeds.G0_INDICES, seeds.R1_INDICES), (range(10, 30), range(10, 70)))

    @unittest.skipUnless(HAS_TORCH, 'torch')
    def test_no_conflicts(self):
        self.assertEqual({k: v for k, v in seeds.conflicts(ROOT).items() if v}, {})
        self.assertEqual(seeds.derived_collisions(), [])


class VerdictTest(unittest.TestCase):
    def test_comparison_verdict(self):
        ok = {'verdict': 'PASS', 'failure': None}
        ident = {'verdict': 'FAIL', 'failure': 'identity'}
        eq = {'verdict': 'FAIL', 'failure': 'equality'}
        self.assertEqual(b.comparison_verdict([ok, ok]), 'PASS')
        self.assertEqual(b.comparison_verdict([ok, eq]), 'FAIL')
        self.assertEqual(b.comparison_verdict([eq, ident]), 'STOP_RUNTIME')

    def test_stop_kind(self):
        self.assertEqual(b.stop_kind(RuntimeError('ply 9: engine move [3, 4] is not legal')), 'STOP_ILLEGAL')
        self.assertEqual(b.stop_kind(ValueError('CUDA error')), 'STOP_RUNTIME')

    def test_r1_results(self):
        ident = {'r1-fast5': {'run_seed': 8800, 'runtime': 'fast5'}, 'r1-fast6': {'run_seed': 8800, 'runtime': 'fast6'}}
        workers = {'r1-fast5': {'cert_key': 'k5'}, 'r1-fast6': {'cert_key': 'k6'}}

        def rows(name, moves):
            return [{**ident[name], 'game_index': i, 'moves': moves(i), 'truncated': False, 'game_seconds': 1.0,
                     'worker_identity': workers[name]} for i in seeds.R1_INDICES]
        same = {'r1-fast5': rows('r1-fast5', lambda i: [i]), 'r1-fast6': rows('r1-fast6', lambda i: [i])}
        got = b.r1_results(same, ident, workers)
        self.assertEqual((got['verdict'], got['certified_keys']), ('R1_PASS', ['k6']))
        diff = {**same, 'r1-fast6': rows('r1-fast6', lambda i: [i + (i == 33)])}
        got = b.r1_results(diff, ident, workers)
        self.assertEqual((got['verdict'], got['certified_keys']), ('R1_FAIL', []))
        self.assertIn('differ', got['reason'])
        self.assertFalse(b.check_stop(got, 'r1'))
        short = {**same, 'r1-fast6': same['r1-fast6'][:-1]}
        bad_worker = {**same, 'r1-fast6': [{**r, 'worker_identity': {'cert_key': 'x'}} for r in same['r1-fast6']]}
        for passes in (short, bad_worker):
            got = b.r1_results(passes, ident, workers)
            self.assertEqual(got['verdict'], 'STOP_RUNTIME')
            self.assertTrue(b.check_stop(got, 'r1'))       # review M2: an identity stop carries its reason
            self.assertNotIn('reason', b.r1_results(same, ident, workers))

    def test_strip_pass(self):
        self.assertEqual(b.strip_pass([{'pass': 'fast5', 'game_index': 1}]), [{'game_index': 1}])


@unittest.skipUnless(HAS_TORCH, 'torch')
class ContractRebuildTest(unittest.TestCase):
    """Review M1 / M4: verify rebuilds identities, workers and certification from the contract."""

    @classmethod
    def setUpClass(cls):
        cls.c = b.contract_body(ROOT)
        cls.eid = b.p1.experiment_sha256(cls.c)

    def r1_rec(self, verdict='R1_PASS'):
        _, idents, workers = b.r1_plan(ROOT, self.c, self.eid, 'cuda')
        comparison = {'verdict': 'PASS' if verdict == 'R1_PASS' else 'FAIL',
                      'failure': None if verdict == 'R1_PASS' else 'equality', 'reasons': ['x']}
        return {'device': 'cuda', 'verdict': verdict, 'comparison': comparison, 'identities': idents,
                'workers': workers, 'certified_keys': [workers['r1-fast6']['cert_key']] if verdict == 'R1_PASS' else [],
                'reason': None if verdict == 'R1_PASS' else 'x'}

    def test_verify_r1_rebuilds_from_the_contract(self):
        b.verify_r1(ROOT, self.c, self.eid, self.r1_rec(), files=False)
        b.verify_r1(ROOT, self.c, self.eid, self.r1_rec('R1_FAIL'), files=False)
        rec = self.r1_rec()
        rec['certified_keys'] = ['f' * 64]
        with self.assertRaisesRegex(ValueError, 'certification keys'):
            b.verify_r1(ROOT, self.c, self.eid, rec, files=False)
        for field, value in (('budget_factor', 1), ('run_seed', 9211), ('experiment_sha256', 'e' * 64)):
            rec = self.r1_rec()
            rec['identities']['r1-fast6'][field] = value
            with self.subTest(field), self.assertRaisesRegex(ValueError, "not the contract's"):
                b.verify_r1(ROOT, self.c, self.eid, rec, files=False)
        rec = self.r1_rec()
        rec['workers']['r1-fast6'] = {**rec['workers']['r1-fast6'], 'budget': [50, 100]}
        with self.assertRaisesRegex(ValueError, "not the contract's"):
            b.verify_r1(ROOT, self.c, self.eid, rec, files=False)
        rec = self.r1_rec()
        rec['identities']['r1-fast6']['models'] = self.c['models']['pairs']['h3c5']['identity']
        with self.assertRaisesRegex(ValueError, "not the contract's"):
            b.verify_r1(ROOT, self.c, self.eid, rec, files=False)

    def test_ls_r1_certifies_h3c5_fast6_s400_only(self):
        keys = b.certified_keys(self.c, {'certified_keys': []})
        got = {}
        for cfg in b.measure_plan('R1_PASS'):
            _, _, expected = b.measure_side(ROOT, self.c, self.eid, cfg, keys, 'cuda')
            got[cfg['name']] = expected['uncertified']
        self.assertEqual(got, {'big-fast5': False, 'big-fast6': True, 'h3c5-s400': False, 'h3c5-s600': True,
                               'h3c5-s800': True, 'h3c5-s1200': True, 'h3b1a-s400': True})
        keys = b.certified_keys(self.c, self.r1_rec())
        cfg = next(x for x in b.measure_plan('R1_PASS') if x['name'] == 'big-fast6')
        self.assertFalse(b.measure_side(ROOT, self.c, self.eid, cfg, keys, 'cuda')[2]['uncertified'])

    def test_config_result_checks_identity_and_seeds(self):
        import h7c_selfplay as sp

        cfg = b.measure_plan('R1_FAIL')[0]
        _, ident, expected = b.measure_side(ROOT, self.c, self.eid, cfg, set(), 'cuda')
        rows = [{**ident, 'game_index': i, 'game_seed': sp.game_seed(seeds.MEASURE_RUN_SEED, 1, i),
                 'opening_seed': sp.opening_seed(seeds.MEASURE_RUN_SEED, 1, i), 'truncated': False,
                 'plies': [{'seconds': 0.5, 'route': 'tree'}], 'game_seconds': 0.6, 'worker_identity': expected,
                 'worker_pid': 1, 'calls': {'policy': 1, 'value': 1, 'value_cache_hits': 0}, 'peak_vram_bytes': 1}
                for i in seeds.MEASURED]
        res = b.config_result(cfg, rows, 3.0, expected, 'sha', ident)
        self.assertEqual(res['identity'], ident)
        bad = [dict(r) for r in rows]
        bad[3]['experiment_sha256'] = 'e' * 64
        with self.assertRaisesRegex(ValueError, 'pass identity'):
            b.config_result(cfg, bad, 3.0, expected, 'sha', ident)
        bad = [dict(r) for r in rows]
        bad[5]['game_seed'] += 1
        with self.assertRaisesRegex(ValueError, 'other seeds'):
            b.config_result(cfg, bad, 3.0, expected, 'sha', ident)
        with self.assertRaisesRegex(ValueError, 'wall'):
            b.config_result(cfg, rows, float('nan'), expected, 'sha', ident)

    def test_kept_result_falls_back_to_measuring_again(self):
        import tempfile

        cfg = b.measure_plan('R1_FAIL')[0]
        with tempfile.TemporaryDirectory() as tmp:
            raw, summ = Path(tmp) / 'x.jsonl.gz', Path(tmp) / 'x.json'
            self.assertIsNone(b.kept_result(cfg, raw, summ, self.eid, 'cuda', {}, {}))
            raw.write_bytes(b'not gzip')
            summ.write_text('{broken', encoding='utf-8')
            self.assertIsNone(b.kept_result(cfg, raw, summ, self.eid, 'cuda', {}, {}))
            summ.write_text(json.dumps({'experiment_sha256': self.eid, 'device': 'cuda', 'config': cfg, 'wall': 1.0,
                                        'raw_sha256': b.file_sha256(raw)}), encoding='utf-8')
            self.assertIsNone(b.kept_result(cfg, raw, summ, self.eid, 'cuda', {}, {}))   # unreadable raw file
            self.assertIsNone(b.kept_result(cfg, raw, summ, self.eid, 'cpu', {}, {}))    # another device


class VerifyPriorTest(unittest.TestCase):
    def test_a_stop_before_ends_every_later_stage(self):
        from unittest import mock

        recs = {'prepare': {'verdict': 'PASS'}, 'g0': {'verdict': 'G0_FAIL'}, 'r1': {'verdict': 'R1_PASS'},
                'measure': {'verdict': 'MEASURED'}}
        with mock.patch.object(b, 'verify_stage', side_effect=lambda root, c, eid, s, crel, files: recs[s]):
            b.verify_prior(ROOT, {}, 'e', 'g0')
            for stage in ('r1', 'measure', 'judge'):
                with self.subTest(stage), self.assertRaisesRegex(ValueError, 'G0_FAIL'):
                    b.verify_prior(ROOT, {}, 'e', stage)
            recs['g0'] = {'verdict': 'G0_PASS'}
            recs['r1'] = {'verdict': 'R1_FAIL'}
            b.verify_prior(ROOT, {}, 'e', 'judge')


class MeasurePlanTest(unittest.TestCase):
    def test_plan_follows_r1(self):
        p = b.measure_plan('R1_PASS')
        self.assertEqual([c['name'] for c in p], [c['name'] for c in b.CONFIGS])
        self.assertEqual({c['runtime'] for c in p if c['pair'] != 'big'}, {'fast6'})
        p = b.measure_plan('R1_FAIL')
        self.assertNotIn('big-fast6', [c['name'] for c in p])
        self.assertEqual({c['runtime'] for c in p}, {'fast5'})
        self.assertEqual(len(p), len(b.CONFIGS) - 1)
        for v in ('STOP_RUNTIME', 'STOP_ILLEGAL', 'G0_PASS'):
            with self.assertRaisesRegex(ValueError, 'no measurement'):
                b.measure_plan(v)

    def test_h_factors_have_configs(self):
        names = {c['name'] for c in b.CONFIGS}
        for k in b.H_FACTORS:
            self.assertIn(f'h3c5-s{50 * k}', names)


class SummaryTest(unittest.TestCase):
    def test_ratio_of_sums_and_bootstrap(self):
        games = per_game([(10.0, 10, 30.0), (30.0, 10, 50.0), (2.0, 4, 9.0)] + [(5.0, 5, 12.0)] * 37)
        s = b.summary_of(games)
        self.assertAlmostEqual(s['T'], (42.0 + 37 * 5.0) / (24 + 37 * 5))
        self.assertAlmostEqual(s['G'], (89.0 + 37 * 12.0) / 40)
        self.assertEqual((s['moves'], s['games']), (24 + 185, 40))
        bs = s['bootstrap']
        self.assertEqual((bs['resamples'], bs['seed']), (seeds.BOOTSTRAP_RESAMPLES, seeds.BOOTSTRAP_SEED))
        self.assertLess(bs['lower'], s['T'])
        self.assertGreater(bs['upper'], s['T'])
        self.assertEqual(b.bootstrap(games), bs)          # fixed seed: the same interval again

    def test_per_game_of(self):
        rows = [{'game_index': i, 'plies': [{'seconds': 0.5}] * 2, 'game_seconds': 1.5, 'truncated': False}
                for i in reversed(seeds.MEASURED)]
        got = b.per_game_of(rows)
        self.assertEqual([g['game_index'] for g in got], list(seeds.MEASURED))
        self.assertEqual(got[0], {'game_index': 0, 'seconds': 1.0, 'moves': 2, 'game_seconds': 1.5})
        with self.assertRaisesRegex(ValueError, 'games 0-39'):
            b.per_game_of(rows[1:])
        with self.assertRaisesRegex(ValueError, 'truncated'):
            b.per_game_of([{**rows[0], 'truncated': True}] + rows[1:])
        for bad in ({'plies': []}, {'plies': [{'seconds': float('nan')}]}, {'plies': [{'seconds': -0.1}]},
                    {'game_seconds': 0.0}, {'game_seconds': float('inf')}):
            with self.subTest(bad), self.assertRaises(ValueError):    # review M3: fail closed
                b.per_game_of([{**rows[0], **bad}] + rows[1:])


class MeasurePoolTest(unittest.TestCase):
    def test_all_measured_games_warmup_and_filler_stop(self):
        side = {'kind': 'gate'}
        ident = {'bignet_pass': 'fake'}
        cfg = {'name': 'fake', 'runtime': 'fast5'}
        logs = []
        rows, wall = b.run_measure_config(cfg, side, ident, 'cpu', 4, lambda *a, **k: logs.append(a), init=fake_init,
                                          game=fake_game)
        self.assertEqual(sorted(r['game_index'] for r in rows), list(seeds.MEASURED))
        self.assertTrue(all(not r.get('filler') for r in rows))
        self.assertEqual(len({r['worker_pid'] for r in rows}), 4)
        self.assertEqual({r['warm'] for r in rows}, set(list(seeds.WARMUP)[:4]))
        self.assertGreater(wall, 0)
        res = b.config_result(cfg, rows, wall, {'w': 1}, 'sha', ident)
        self.assertEqual(res['summary'], b.summary_of(res['per_game']))
        self.assertEqual(res['descriptive']['workers_seen'], 4)
        self.assertEqual(set(res['descriptive']['route_moves']), {'tree', 'tactical'})
        with self.assertRaisesRegex(ValueError, 'expected runtime'):
            b.config_result(cfg, rows, wall, {'w': 2}, 'sha', ident)


def measure_rec(T_B, G_B, T_H, G_H, runtime='fast6'):
    configs = {('big-fast6' if runtime == 'fast6' else 'big-fast5'): {'summary': {'T': T_B, 'G': G_B}}}
    for k in b.H_FACTORS:
        configs[f'h3c5-s{50 * k}'] = {'summary': {'T': T_H[k], 'G': G_H[k]}}
    return {'runtime': runtime, 'configs': configs}


class JudgeTest(unittest.TestCase):
    T = {8: 1.0, 12: 1.5, 16: 2.0, 24: 3.0}

    def test_matched_and_ties(self):
        et = b.equal_time(1.55, self.T)
        self.assertEqual((et['verdict'], et['k']), ('MATCHED', 12))
        et = b.equal_time(1.0 * 1.1, self.T)             # d(8) = 1/11 <= 1/10 exactly in fractions
        self.assertEqual((et['verdict'], et['k']), ('MATCHED', 8))
        et = b.equal_time(1.8, {8: 1.0, 12: 1.65, 16: 1.85, 24: 3.0})
        self.assertEqual((et['verdict'], et['k']), ('MATCHED', 16))    # the smallest d, not the smallest k
        et = b.equal_time(2.0, {8: 1.0, 12: 1.875, 16: 2.125, 24: 3.0})    # d(12) = d(16) = 1/16: the smaller k
        self.assertEqual((et['verdict'], et['k']), ('MATCHED', 12))
        self.assertEqual(et['warnings'], [])

    def test_order_of_the_other_verdicts(self):
        self.assertEqual(b.equal_time(0.5, self.T)['verdict'], 'FASTER')
        self.assertEqual(b.equal_time(4.0, self.T)['verdict'], 'OUT_OF_GRID_HIGH')
        et = b.equal_time(1.25, self.T)
        self.assertEqual((et['verdict'], et['between']), ('BETWEEN', [8, 12]))
        bumpy = {8: 1.0, 12: 0.9, 16: 2.0, 24: 3.0}
        self.assertEqual(b.equal_time(0.5, bumpy)['verdict'], 'NON_MONOTONIC_REVIEW')
        et = b.equal_time(2.05, bumpy)
        self.assertEqual((et['verdict'], et['k'], et['warnings']), ('MATCHED', 16, ['NON_MONOTONIC']))
        for bad in (float('nan'), 0.0, -1.0, float('inf')):
            self.assertEqual(b.equal_time(bad, self.T)['verdict'], 'STOP_RUNTIME')
            self.assertEqual(b.equal_time(1.0, {**self.T, 16: bad})['verdict'], 'STOP_RUNTIME')

    def test_b3_hours(self):
        G_H = {8: 100.0, 12: 150.0, 16: 200.0, 24: 300.0}
        et = {'verdict': 'MATCHED', 'k': 16}
        got = b.b3_estimate(400.0, G_H, et)
        want = (2400 * (400 + 100) / 2 + 2400 * (400 + 200) / 2) / (8 * 3600)
        self.assertAlmostEqual(got['hours'], want)
        self.assertEqual((got['G_eq'], got['verdict']), (200.0, 'CPU_POLICY_OK'))
        self.assertEqual(b.b3_estimate(400.0, G_H, {'verdict': 'FASTER', 'k': None})['G_eq'], 100.0)
        for v in ('BETWEEN', 'OUT_OF_GRID_HIGH', 'NON_MONOTONIC_REVIEW'):
            self.assertEqual(b.b3_estimate(400.0, G_H, {'verdict': v, 'k': None})['G_eq'], 400.0)
        # 48 h exactly is still CPU_POLICY_OK: G_B = G_H(8) = G_eq = g with 2 x 2400 g / (8 x 3600) = 48
        g = 48 * 8 * 3600 / (2 * 2400)
        self.assertEqual(b.b3_estimate(g, {**G_H, 8: g}, {'verdict': 'FASTER', 'k': None})['verdict'],
                         'CPU_POLICY_OK')
        self.assertEqual(b.b3_estimate(g + 1, {**G_H, 8: g}, {'verdict': 'FASTER', 'k': None})['verdict'],
                         'GPU_POLICY_FIRST')

    def test_judge_body(self):
        G_H = {8: 100.0, 12: 150.0, 16: 200.0, 24: 300.0}
        body = b.judge_body({'verdict': 'G0_PASS'}, {'verdict': 'R1_PASS', 'certified_keys': ['k']},
                            measure_rec(1.55, 250.0, self.T, G_H))
        self.assertEqual((body['equal_time']['verdict'], body['equal_time']['k'], body['runtime']),
                         ('MATCHED', 12, 'fast6'))
        self.assertEqual(body['verdict'], 'CPU_POLICY_OK')
        self.assertEqual(body['certified_keys'], ['k'])
        body = b.judge_body({'verdict': 'G0_PASS'}, {'verdict': 'R1_FAIL'},
                            measure_rec(float('nan'), 250.0, self.T, G_H, runtime='fast5'))
        self.assertEqual((body['verdict'], body['b3']), ('STOP_RUNTIME', None))
        json.dumps(body, allow_nan=False)                 # review M3: a stop record still publishes
        for G_B in (-100.0, 0.0, float('nan'), float('inf')):
            body = b.judge_body({'verdict': 'G0_PASS'}, {'verdict': 'R1_PASS'}, measure_rec(1.55, G_B, self.T, G_H))
            self.assertEqual((body['verdict'], body['b3']), ('STOP_RUNTIME', None), G_B)
            self.assertTrue(body['reason'])
            json.dumps(body, allow_nan=False)
        body = b.judge_body({'verdict': 'G0_PASS'}, {'verdict': 'R1_PASS'},
                            measure_rec(1.55, 250.0, self.T, {**G_H, 24: -1.0}))
        self.assertEqual(body['verdict'], 'STOP_RUNTIME')


class RunnerTest(unittest.TestCase):
    STUBS = '''
run_stage() { echo "RUN $1"; }
report() { :; }
'''

    def drive(self, last, verdicts):
        cases = ' '.join(f'{s}) echo {v} ;;' for s, v in verdicts.items())
        script = (f'BIGNET_B2_SOURCE_ONLY=1 source scripts/bignet_b2_run.sh\n{self.STUBS}\n'
                  f'field() {{ s=$(basename "$1" .json); case "$s" in {cases} *) echo PASS ;; esac ; }}\n'
                  f'run_all {last}\n')
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def runs(self, r):
        return [x[4:] for x in r.stdout.split('\n') if x.startswith('RUN ')]

    def test_order_and_stops(self):
        if shutil.which('bash') is None:
            self.skipTest('requires bash')
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/bignet_b2_run.sh')], check=True)
        good = {'prepare': 'PASS', 'g0': 'G0_PASS', 'r1': 'R1_PASS', 'measure': 'MEASURED', 'judge': 'CPU_POLICY_OK'}
        r = self.drive('judge', good)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.runs(r), list(b.STAGES))
        self.assertEqual(self.runs(self.drive('judge', {**good, 'r1': 'R1_FAIL'})), list(b.STAGES))
        self.assertEqual(self.runs(self.drive('r1', good)), ['prepare', 'g0', 'r1'])
        for stage, verdict, ran in (('prepare', 'STOP_RUNTIME', 1), ('g0', 'G0_FAIL', 2), ('g0', 'STOP_ILLEGAL', 2),
                                    ('r1', 'STOP_RUNTIME', 3), ('measure', 'STOP_RUNTIME', 4)):
            self.assertEqual(self.runs(self.drive('judge', {**good, stage: verdict})), list(b.STAGES[:ran]),
                             (stage, verdict))
        text = (ROOT / 'scripts/bignet_b2_run.sh').read_text(encoding='utf-8')
        self.assertIn('STAGES=(' + ' '.join(b.STAGES) + ')', text)
        self.assertIn('check_track_b_frozen.py', text)

    def test_runner_continues_exactly_on_the_tool_passes(self):
        text = (ROOT / 'scripts/bignet_b2_run.sh').read_text(encoding='utf-8')
        allowed = {f'{s}:{v}' for s, vs in b.PASSED.items() for v in vs}
        line = next(x for x in text.splitlines() if 'prepare:PASS' in x)
        self.assertEqual({x.strip() for x in line.split(')')[0].split('|')} - {'judge:*'}, allowed)


class VerifyStopTest(unittest.TestCase):
    def test_stop_records_need_a_reason(self):
        self.assertTrue(b.check_stop({'verdict': 'STOP_RUNTIME', 'reason': 'x'}, 'r1'))
        self.assertFalse(b.check_stop({'verdict': 'R1_FAIL'}, 'r1'))
        with self.assertRaisesRegex(ValueError, 'reason'):
            b.check_stop({'verdict': 'STOP_ILLEGAL'}, 'g0')
        with self.assertRaisesRegex(ValueError, 'verdict'):
            b.check_stop({'verdict': 'R1_PASS'}, 'g0')

    def test_measure_summary_recomputes(self):
        rec_games = per_game([(5.0, 5, 12.0)] * 40)
        summary = b.summary_of(rec_games)
        self.assertEqual(json.loads(json.dumps(summary)), b.as_json(b.summary_of(rec_games)))


if __name__ == '__main__':
    unittest.main()
