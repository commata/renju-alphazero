"""BIGNET-B3-1 tools (scripts/bignet_b3.py, hybrid.bignet_b3_seeds): the contract body, the seeds, the stage plan
after earlier verdicts, the equal-time selection (exact fractions), the arena side records and R3, the calibrate
pool (stand-in workers, no engine), the judge rows and the runner. The engine stages run only on the desktop."""
from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'src', ROOT / 'scripts', ROOT / 'tests', ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bignet_b3 as b  # noqa: E402
from hybrid import bignet_b3_seeds as seeds  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

IDENT = {k: c * 64 for k, c in zip(b.MODEL_KEYS, 'abcd')}
IDENT_H = {k: c * 64 for k, c in zip(b.MODEL_KEYS, 'efgh')}


# --- stand-in calibrate workers (module level: the spawn pool imports this module) ----------------------------------
_FAKE: dict = {}


def fake_init(mode, side, device, warm, counter, ready, start, stop):
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    _FAKE.update(stop=stop, warm=warm[i % len(warm)]['game_index'])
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
    plies = [{'seconds': round(0.001 + rng.random() * 0.004, 4), 'route': 'tree'} for _ in range(5)]
    time.sleep(math.fsum(p['seconds'] for p in plies))
    return {**task['identity'], 'game_index': task['game_index'], 'game_seed': task['game_seed'],
            'opening_seed': task['opening_seed'], 'plies': plies, 'truncated': False,
            'game_seconds': round(math.fsum(p['seconds'] for p in plies), 2), 'worker_identity': {'w': 1},
            'worker_pid': os.getpid(), 'ended': time.perf_counter(),
            'calls': {'policy': 3, 'value': 5, 'value_cache_hits': 1}, 'peak_vram_bytes': None}


def fake_game_late_filler_error(task):
    """A filler that fails after the last measured game ended (review m1)."""
    if task.get('filler'):
        for _ in range(400):
            if _FAKE['stop'].is_set():
                raise RuntimeError('CUDA error in a filler game')
            time.sleep(0.01)
        return {'filler': True, 'stopped': False, 'game_index': task['game_index']}
    return fake_game(task)


def contract():
    """The pieces of a contract the plan and side functions read."""
    return {'models': {'pairs': {'big': {'policy': 'p/big.pt', 'value': 'v/big.pt', 'identity': IDENT},
                                 'h3c5': {'policy': 'p/h3.pt', 'value': 'v/h3.pt', 'identity': IDENT_H}},
                       'b2_r1': {'verdict': 'R1_PASS', 'identity': {'runtime_hash': 'r' * 64}},
                       'ls_r1': {'verdict': 'PASS', 'identity': {'runtime_hash': 'r' * 64}}}}


def P(est, lo, hi):
    return {'estimate': est, 'lower_one_sided': lo, 'upper_one_sided': hi}


@unittest.skipUnless(HAS_TORCH, 'torch')
class ContractTest(unittest.TestCase):
    def test_body(self):
        body = b.contract_body(ROOT)
        self.assertEqual(set(body), b.KEYS)
        self.assertEqual(list(body['approved']), list(b.APPROVALS))
        self.assertFalse(any(body['approved'].values()))
        self.assertEqual([r['path'] for r in body['sources']], list(b.SOURCES))
        pairs = body['models']['pairs']
        self.assertEqual(set(pairs), {'big', 'h3c5'})
        self.assertEqual({k: v['identity']['value_checkpoint_sha256'][:8] for k, v in pairs.items()},
                         {'big': 'd2d784cb', 'h3c5': '4e28a62a'})
        self.assertEqual(body['models']['b2_r1']['raw_sha256'][:8], '55f86171')
        self.assertEqual(body['stages'], {s: b.APPROVAL[s] for s in b.STAGES})
        self.assertEqual(body['gate']['factors'], [8, 24, 28, 32, 36])

    def test_base_keys_are_the_recorded_certifications(self):
        body = b.contract_body(ROOT, exclude=False)
        keys = b.base_keys(body)
        self.assertEqual(keys['big'], body['models']['b2_r1']['certified_keys'][0])
        self.assertEqual(keys['big'][:8], '2df2af66')

    def test_exclusions_hold_every_earlier_suite(self):
        commit = b.vhc.git_out(ROOT, 'rev-parse', 'HEAD').strip()
        paths = {r['path'] for r in b.exclusion_sources_at(ROOT, commit)}
        self.assertTrue(set(b.FIXED_SUITES) <= paths)
        self.assertIn('docs/h7r/suites/O1-vhc-a.json', paths)
        self.assertFalse(paths & set(seeds.OWN_FILES))
        self.assertIn('docs/h7r/v9/VALUE-HEAD-CONFIRM-1/value-head-confirm-contract.json', paths)


class SeedTest(unittest.TestCase):
    def test_sources_exist(self):
        missing = [p for p in b.SOURCES if not (ROOT / p).is_file()]
        self.assertEqual(missing, [])

    def test_blocks(self):
        blocks = [set(seeds.MEASURED), set(seeds.WARMUP), set(seeds.SMOKE), set(seeds.FILLER)]
        self.assertEqual(sum(map(len, blocks)), len(set().union(*blocks)))
        self.assertEqual((seeds.MEASURED.start, seeds.MEASURED.stop, seeds.SMOKE.start), (0, 40, 48))
        self.assertEqual(seeds.ARENA_GAME_SEEDS, {'s': {'b3-a': 9221, 'b3-b': 9222},
                                                  't': {'b3-a': 9223, 'b3-b': 9224}})
        self.assertEqual(seeds.derived_collisions(), [])

    def test_no_conflicts(self):
        self.assertEqual({k: v for k, v in seeds.conflicts(ROOT).items() if v}, {})


class SelectBudgetTest(unittest.TestCase):
    """Draft 4.3 and the v2 re-review minor m1: exact fractions at the 10 % and 20 % edges, ties to the larger k."""

    def T(self, *v):
        return dict(zip((24, 28, 32, 36), v))

    def test_edges_are_exact(self):
        self.assertGreater(abs(110 / 100 - 1), 0.1)                          # why floats are not used
        sel = b.select_budget(10.0, self.T(5.0, 6.0, 7.0, 11.0))
        self.assertEqual((sel['verdict'], sel['k_eq'], sel['d_exact']['36']), ('MATCHED', 36, '1/10'))
        sel = b.select_budget(10.0, self.T(5.0, 6.0, 7.0, 12.0))
        self.assertEqual((sel['verdict'], sel['k_eq'], sel['d_exact']['36']), ('APPROX', 36, '1/5'))
        sel = b.select_budget(10.0, self.T(5.0, 6.0, 7.0, 12.5))
        self.assertEqual((sel['verdict'], sel['k_eq'], sel['k_nearest']), ('NOT_MATCHED', None, 36))

    def test_ties_go_to_the_larger_k(self):
        sel = b.select_budget(10.0, self.T(7.0, 9.0, 11.0, 13.0))
        self.assertEqual((sel['verdict'], sel['k_eq']), ('MATCHED', 32))

    def test_bad_values_stop(self):
        for bad in (float('nan'), float('inf'), 0.0, -1.0):
            self.assertEqual(b.select_budget(bad, self.T(9.0, 10.0, 11.0, 12.0))['verdict'], 'STOP_RUNTIME')
            self.assertEqual(b.select_budget(10.0, self.T(9.0, bad, 11.0, 12.0))['verdict'], 'STOP_RUNTIME')
            json.dumps(b.select_budget(10.0, self.T(9.0, bad, 11.0, 12.0)), allow_nan=False)

    def test_non_monotonic_is_a_warning(self):
        sel = b.select_budget(10.0, self.T(9.0, 8.0, 11.0, 12.0))
        self.assertEqual((sel['verdict'], sel['warnings']), ('MATCHED', ['NON_MONOTONIC']))

    def test_calibrate_body(self):
        def res(T):
            return {'summary': {'T': T}}
        results = {'big-s400': res(3.4), 'h3c5-s1200': res(2.8), 'h3c5-s1400': res(3.2), 'h3c5-s1600': res(3.6),
                   'h3c5-s1800': res(4.1)}
        body = b.calibrate_body(results)
        self.assertEqual((body['verdict'], body['k_eq']), ('MATCHED', 28))
        results['big-s400'] = res(float('nan'))
        body = b.calibrate_body(results)
        self.assertEqual((body['verdict'], body['k_eq']), ('STOP_RUNTIME', None))
        self.assertTrue(body['reason'])
        json.dumps(body, allow_nan=False)


class PlanTest(unittest.TestCase):
    """Draft 4.0: what each later stage does after the earlier verdicts (records stubbed)."""

    def with_records(self, recs):
        return mock.patch.object(b, 'committed_record', side_effect=lambda root, s, eid: recs[s])

    def test_arena_t_plan(self):
        c = contract()
        with mock.patch.object(b, 'base_keys', return_value={'big': 'kb', 'h3c5': 'kh'}):
            self.assertEqual(b.arena_plan(ROOT, c, 'e', 's'), {'factor': 8, 'certified': ['kb', 'kh']})
            with self.with_records({'r1': {'verdict': 'R1_FAIL'}}):
                self.assertEqual(b.arena_plan(ROOT, c, 'e', 't'), 'r1 recorded R1_FAIL')
            with self.with_records({'r1': {'verdict': 'SKIPPED'}}):
                self.assertEqual(b.arena_plan(ROOT, c, 'e', 't'), 'r1 recorded SKIPPED')
            with self.with_records({'r1': {'verdict': 'R1_PASS', 'certified_keys': ['k32']},
                                    'calibrate': {'k_eq': 32}}):
                self.assertEqual(b.arena_plan(ROOT, c, 'e', 't'), {'factor': 32, 'certified': ['k32', 'kb']})

    def test_r1_runs_only_after_a_match(self):
        for v, runs in (('MATCHED', True), ('APPROX', True), ('NOT_MATCHED', False), ('SKIPPED', False),
                        ('STOP_RUNTIME', False)):
            with self.with_records({'calibrate': {'verdict': v}}):
                self.assertEqual(b.r1_skip_reason(ROOT, 'e') is None, runs, v)

    def test_base_keys_need_a_passed_run(self):
        c = contract()
        keys = b.base_keys(c)
        self.assertEqual(set(keys), {'big', 'h3c5'})
        c['models']['b2_r1']['verdict'] = 'R1_FAIL'
        self.assertEqual(set(b.base_keys(c)), {'h3c5'})


class ArenaRowsTest(unittest.TestCase):
    """Draft 4.5 and the v1 review M2: each game names both sides' models and budgets, checked per side."""

    def sides(self, factor=32, runtime='fast6'):
        c = contract()
        return b.arena_sides(c, Path('/x'), 't', factor, ['k'], runtime)

    def row(self, sides, key='g0', runtime='fast6'):
        return {'key': key, 'sides': b.expected_sides(sides, 'cpu'),
                'worker_identity': b.arena_worker(runtime, 'cpu')}

    def test_good_rows(self):
        s = self.sides()
        b.check_arena_rows([self.row(s)], s, 'fast6', 'cpu', 'arm')
        self.assertEqual(b.expected_sides(s, 'cpu')['opponent'][0]['budget'], [1600, 3200])
        self.assertEqual(b.expected_sides(s, 'cpu')['tested'][0]['budget'], [400, 800])

    def test_wrong_budget_or_swap_refused(self):
        s = self.sides()
        r = self.row(self.sides(factor=24))                                   # H3 built at S1200, S1600 planned
        with self.assertRaisesRegex(ValueError, 'sides'):
            b.check_arena_rows([r], s, 'fast6', 'cpu', 'arm')
        r = self.row(s)
        r['sides'] = {'tested': r['sides']['opponent'], 'opponent': r['sides']['tested']}
        with self.assertRaisesRegex(ValueError, 'sides'):
            b.check_arena_rows([r], s, 'fast6', 'cpu', 'arm')
        r = self.row(s)
        r['sides']['opponent'].append(dict(r['sides']['opponent'][0], factor=8))  # two agents on one side
        with self.assertRaisesRegex(ValueError, 'sides'):
            b.check_arena_rows([r], s, 'fast6', 'cpu', 'arm')
        with self.assertRaisesRegex(ValueError, 'worker'):
            b.check_arena_rows([self.row(s, runtime='fast5')], s, 'fast6', 'cpu', 'arm')

    def test_r3_compare(self):
        s6, s5 = self.sides(runtime='fast6'), self.sides(runtime='fast5')
        keys = ['g0', 'g1']

        def game(k, s, rt, moves):
            return {**self.row(s, k, rt), 'moves': moves, 'seconds': 1.0, 'truncated': False}
        f6 = [game(k, s6, 'fast6', [1, 2]) for k in keys]
        got = b.r3_compare(f6, [game(k, s5, 'fast5', [1, 2]) for k in keys], keys, s6, s5, 'cpu')
        self.assertEqual(got['verdict'], 'PASS')
        got = b.r3_compare(f6, [game('g0', s5, 'fast5', [1, 2]), game('g1', s5, 'fast5', [1, 3])], keys, s6, s5,
                           'cpu')
        self.assertEqual((got['verdict'], got['failure']), ('FAIL', 'equality'))
        bad = game('g1', self.sides(factor=24, runtime='fast5'), 'fast5', [1, 2])
        got = b.r3_compare(f6, [game('g0', s5, 'fast5', [1, 2]), bad], keys, s6, s5, 'cpu')
        self.assertEqual((got['verdict'], got['failure']), ('FAIL', 'identity'))

    def test_arena_verdict(self):
        self.assertEqual(b.arena_verdict({'illegal': False}, True), 'PLAYED')
        self.assertEqual(b.arena_verdict({'illegal': True}, True), 'STOP_ILLEGAL')
        self.assertEqual(b.arena_verdict({'illegal': False}, False), 'STOP_RUNTIME')


class ArenaBlockTest(unittest.TestCase):
    def openings(self, label, n=b.ARENA_PAIRS):
        return [{'history_id': f'{label}-h{i:04d}', 'class_id': f'{label}-c{i:04d}'} for i in range(n)]

    def table(self, results, openings=None):
        from hybrid import h7r_eval as ev

        openings = openings or self.openings('x', len(results))
        pairs = []
        for o, (bl, wh) in zip(openings, results):
            s = (ev.SCORE[bl] + ev.SCORE[wh]) / 2
            pairs.append({'opening_id': o['history_id'], 'class_id': o['class_id'], 'black': bl, 'white': wh,
                          'pair_score': s, 'move_split': True, 'score_split': s != 0.5})
        return {'pairs': pairs, 'opponent_illegal_pairs': [], 'valid': True, 'tested_illegal': 0}

    def full(self):
        res = ('win', 'draw', 'loss')
        rng = random.Random(2)
        picked = {lb: self.openings(lb) for lb in b.BOOT['labels']}
        tables = {lb: self.table([(rng.choice(res), rng.choice(res)) for _ in range(b.ARENA_PAIRS)], picked[lb])
                  for lb in b.BOOT['labels']}
        return tables, picked

    def test_recorded_tables(self):                               # code review M2 and its re-review
        full, picked = self.full()
        b.check_tables(full, picked, 'arena-s')
        with self.assertRaisesRegex(ValueError, 'tables of'):
            b.check_tables({}, picked, 'arena-s')

        def broken(edit):
            t = json.loads(json.dumps(full))
            edit(t['b3-a'])
            return t
        cases = (
            ('short', lambda t: t['pairs'].pop(), 'picked openings'),
            ('loss-loss scored 1', lambda t: t['pairs'][0].update(black='loss', white='loss', pair_score=1.0,
                                                                  score_split=True), 'two game results'),
            ('win-loss scored 0.75', lambda t: t['pairs'][1].update(black='win', white='loss', pair_score=0.75,
                                                                    score_split=True), 'two game results'),
            ('split', lambda t: t['pairs'][2].update(black='win', white='loss', pair_score=0.5, score_split=True),
             'split'),
            ('unknown opening', lambda t: t['pairs'][3].update(opening_id='other'), 'picked openings'),
            ('class', lambda t: t['pairs'][4].update(class_id='other'), 'class'),
            ('order', lambda t: t['pairs'].insert(0, t['pairs'].pop(5)), 'picked openings'),
            ('result', lambda t: t['pairs'][6].update(black='truncated'), 'results'),
            ('foreign set-aside', lambda t: t.update(opponent_illegal_pairs=['other'], valid=False), 'set-aside'),
        )
        for name, edit, msg in cases:
            with self.subTest(name), self.assertRaisesRegex(ValueError, msg):
                b.check_tables(broken(edit), picked, 'arena-s')

        def set_aside(t):
            first = t['pairs'].pop(0)
            t.update(opponent_illegal_pairs=[first['opening_id']], valid=False)
        b.check_tables(broken(set_aside), picked, 'arena-s')    # an opponent's illegal move sets one pair aside

    def test_block(self):
        rng = random.Random(1)
        res = ('win', 'win', 'draw', 'loss')
        tables = {lb: self.table([(rng.choice(res), rng.choice(res)) for _ in range(60)]) for lb in b.BOOT['labels']}
        with mock.patch.dict(b.BOOT, samples=2000):
            block = b.arena_block(tables)
        self.assertFalse(block['illegal'])
        self.assertLess(block['P']['lower_one_sided'], block['P']['estimate'])
        bad = dict(tables)
        bad['b3-a'] = {**tables['b3-a'], 'tested_illegal': 1}
        self.assertEqual(b.arena_block(bad), {'P': None, 'per_suite': None, 'illegal': True})


class JudgeTest(unittest.TestCase):
    def recs(self, js, cal='MATCHED', r1='R1_PASS', at='PLAYED', T=None, k=28):
        return {'judge-s': js,
                'calibrate': {'verdict': cal, 'k_eq': k if cal in ('MATCHED', 'APPROX') else None,
                              'reason': 'x' if cal.startswith('STOP') else None},
                'r1': {'verdict': r1, 'reason': 'y' if r1.startswith('STOP') else None},
                'arena-t': {'verdict': at, 'block': {'P': T or P(0.04, 0.02, 0.06)},
                            'reason': 'z' if at.startswith('STOP') else None}}

    def js(self, v='S_PASS'):
        if v == 'S_STOP':
            return {'verdict': 'S_STOP', 'arena_s': 'STOP_ILLEGAL', 'P': None, 'marks': [], 'reason': 'r'}
        return {'verdict': v, 'arena_s': 'PLAYED', 'P': P(0.03, 0.01, 0.05), 'marks': []}

    def test_judge_s(self):
        self.assertEqual(b.judge_s_body({'verdict': 'PLAYED', 'block': {'P': P(0.03, 0.001, 0.05)}})['verdict'],
                         'S_PASS')
        self.assertEqual(b.judge_s_body({'verdict': 'PLAYED', 'block': {'P': P(0.01, 0.0, 0.02)}})['verdict'],
                         'S_FAIL')
        weak = b.judge_s_body({'verdict': 'PLAYED', 'block': {'P': P(-0.05, -0.07, -0.03)}})
        self.assertEqual((weak['verdict'], weak['marks']), ('S_FAIL', ['WEAKER']))
        stop = b.judge_s_body({'verdict': 'STOP_RUNTIME', 'block': {'P': None}})
        self.assertEqual((stop['verdict'], stop['P']), ('S_STOP', None))

    def test_rows_in_order(self):
        J = b.judge_body
        got = J(self.recs(self.js('S_STOP'), cal='SKIPPED', r1='SKIPPED', at='SKIPPED'))
        self.assertEqual((got['verdict'], got['arena_t']), ('STOP_ILLEGAL', 'NOT_TESTED'))
        got = J(self.recs(self.js('S_FAIL'), cal='SKIPPED', r1='SKIPPED', at='SKIPPED'))
        self.assertEqual((got['verdict'], got['arena_t'], got['reason']), ('NOT_STRONGER', 'NOT_TESTED', None))
        rows = ((dict(cal='STOP_RUNTIME', r1='SKIPPED', at='SKIPPED'), 'NET_BETTER_SLOW', 'T_STOPPED'),
                (dict(cal='NOT_MATCHED', r1='SKIPPED', at='SKIPPED'), 'NET_BETTER_SLOW', 'T_NOT_MATCHED'),
                (dict(r1='STOP_ILLEGAL', at='SKIPPED'), 'NET_BETTER_SLOW', 'T_STOPPED'),
                (dict(r1='R1_FAIL', at='SKIPPED'), 'NET_BETTER_SLOW', 'T_R1_FAILED'),
                (dict(at='STOP_RUNTIME'), 'NET_BETTER_SLOW', 'T_STOPPED'),
                (dict(T=P(0.01, -0.005, 0.025)), 'NET_BETTER_SLOW', 'T_NOT_SIGNIFICANT'),
                (dict(cal='APPROX'), 'BIGNET_APPROX_STRONGER', None),
                (dict(), 'BIGNET_STRONGER', None))
        for kw, verdict, reason in rows:
            got = J(self.recs(self.js(), **kw))
            self.assertEqual((got['verdict'], got['reason']), (verdict, reason), kw)
            self.assertIn(got['reason'], (None, *b.REASONS))
            json.dumps(got, allow_nan=False)
        got = J(self.recs(self.js(), T=P(-0.05, -0.07, -0.03)))
        self.assertEqual((got['verdict'], got['T_marks'], got['arena_t']),
                         ('NET_BETTER_SLOW', ['WEAKER'], 'TESTED'))

    def test_inconsistent_records_refused(self):
        with self.assertRaisesRegex(ValueError, 'SKIPPED'):
            b.judge_body(self.recs(self.js(), cal='SKIPPED'))
        with self.assertRaisesRegex(ValueError, 'arena-t'):
            b.judge_body(self.recs(self.js(), at='SKIPPED'))


class R1Test(unittest.TestCase):
    def setUp(self):
        self.idents = {n: {'run_seed': 8800, 'bignet_b3_pass': n} for n in ('r1-fast5', 'r1-fast6')}
        self.workers = {'r1-fast5': {'cert_key': 'k5'}, 'r1-fast6': {'cert_key': 'k6'}}

    def rows(self, name, moves=lambda i: [i], seed=None):
        import h7c_selfplay as sp

        return [{**self.idents[name], 'game_index': i, 'moves': moves(i), 'truncated': False, 'game_seconds': 1.0,
                 'game_seed': sp.game_seed(seeds.G2_SEED, 1, i) if seed is None else seed,
                 'opening_seed': sp.opening_seed(seeds.G2_SEED, 1, i) if seed is None else seed,
                 'worker_identity': self.workers[name]} for i in seeds.R1_INDICES]

    def test_wrong_seeds_on_both_sides_stop(self):                 # code review M1
        bad = {n: self.rows(n, seed=-1) for n in self.idents}
        got = b.r1_results(bad, self.idents, self.workers)
        self.assertEqual((got['verdict'], got['certified_keys']), ('STOP_RUNTIME', []))
        self.assertIn('seeds', got['reason'])
        self.assertTrue(b.check_stop(got, 'r1'))
        self.assertEqual(b.r1_verdict(got['comparison'], got['seed_problems']), 'STOP_RUNTIME')
        with self.assertRaisesRegex(ValueError, 'passes'):
            b.r1_results({**bad, 'r1-fast6-extra': bad['r1-fast6']}, self.idents, self.workers)
        with self.assertRaisesRegex(ValueError, 'passes'):
            b.g0_results(ROOT, {}, {'g0-big': []}, {}, {}, 'cpu')

    def test_recorded_comparison_shape(self):                     # code review M2 (records-only)
        ok = {n: self.rows(n) for n in self.idents}
        comp = b.r1_results(ok, self.idents, self.workers)['comparison']
        b.check_comparison(comp, b.R1_PASSES, 60, 'r1')
        with self.assertRaisesRegex(ValueError, 'passes'):
            b.check_comparison({**comp, 'passes': {}}, b.R1_PASSES, 60, 'r1')
        with self.assertRaisesRegex(ValueError, '61 complete'):
            b.check_comparison(comp, b.R1_PASSES, 61, 'r1')
        forged = json.loads(json.dumps(comp))
        forged['passes']['r1-fast6']['same'] = 59
        with self.assertRaisesRegex(ValueError, 'equal count'):
            b.check_comparison(forged, b.R1_PASSES, 60, 'r1')
        self.assertEqual(b.comparison_verdict([]), 'PASS')       # why the pass set is checked first

    def test_outcomes(self):
        ok = {n: self.rows(n) for n in self.idents}
        got = b.r1_results(ok, self.idents, self.workers)
        self.assertEqual((got['verdict'], got['certified_keys']), ('R1_PASS', ['k6']))
        diff = {**ok, 'r1-fast6': self.rows('r1-fast6', lambda i: [i, 1] if i == 20 else [i])}
        got = b.r1_results(diff, self.idents, self.workers)
        self.assertEqual((got['verdict'], got['certified_keys']), ('R1_FAIL', []))
        self.assertTrue(got['reason'])
        short = {**ok, 'r1-fast6': self.rows('r1-fast6')[:-1]}
        got = b.r1_results(short, self.idents, self.workers)
        self.assertEqual(got['verdict'], 'STOP_RUNTIME')
        self.assertTrue(b.check_stop(got, 'r1'))                           # a stop record carries its reason


class TimingTest(unittest.TestCase):
    def per_game(self, values):
        return [{'game_index': i, 'seconds': s, 'moves': m, 'game_seconds': g} for i, (s, m, g) in enumerate(values)]

    def test_per_game_refuses_bad_values(self):
        def row(i, **kw):
            return {'game_index': i, 'plies': [{'seconds': 0.5}], 'game_seconds': 1.0, 'truncated': False, **kw}
        good = [row(i) for i in seeds.MEASURED]
        self.assertEqual(len(b.per_game_of(good)), 40)
        for bad in ({'plies': []}, {'plies': [{'seconds': float('nan')}]}, {'plies': [{'seconds': -1.0}]},
                    {'game_seconds': 0.0}, {'truncated': True}):
            with self.subTest(bad), self.assertRaises(ValueError):
                b.per_game_of([row(0, **bad)] + good[1:])
        with self.assertRaisesRegex(ValueError, '0-39'):
            b.per_game_of(good[:-1])

    def test_summary_is_a_ratio_of_sums(self):
        s = b.summary_of(self.per_game([(10.0, 5, 20.0), (2.0, 5, 4.0)]))
        self.assertEqual((s['T'], s['G'], s['moves']), (1.2, 12.0, 10))
        self.assertLessEqual(s['bootstrap']['lower'], s['bootstrap']['upper'])

    def test_kept_result_falls_back_to_measuring_again(self):
        cfg = b.CAL_CONFIGS[1]
        with tempfile.TemporaryDirectory() as tmp:
            raw, summ = Path(tmp) / 'x.jsonl.gz', Path(tmp) / 'x.json'
            self.assertIsNone(b.kept_result(cfg, raw, summ, 'e', 'cuda', {}, {}))
            data = bytearray(gzip.compress(b'{"a":1}\n' * 100))
            data[len(data) // 2] ^= 0xFF
            raw.write_bytes(bytes(data))
            summ.write_text(json.dumps({'experiment_sha256': 'e', 'device': 'cuda', 'config': cfg, 'wall': 1.0,
                                        'raw_sha256': b.file_sha256(raw)}), encoding='utf-8')
            self.assertIsNone(b.kept_result(cfg, raw, summ, 'e', 'cuda', {}, {}))
            summ.write_text('{not json', encoding='utf-8')
            self.assertIsNone(b.kept_result(cfg, raw, summ, 'e', 'cuda', {}, {}))


class CalibratePoolTest(unittest.TestCase):
    def test_all_measured_games_warmup_and_filler_stop(self):
        cfg = b.CAL_CONFIGS[0]
        ident = {'bignet_b3_pass': cfg['name'], 'run_seed': seeds.CALIBRATE_RUN_SEED}
        side = {'runtime': 'fast6'}
        rows, wall = b.run_measure_config(cfg, side, ident, 'cpu', 3, log=lambda *a, **k: None, init=fake_init,
                                          game=fake_game)
        self.assertEqual(sorted(r['game_index'] for r in rows), list(seeds.MEASURED))
        self.assertGreater(wall, 0)
        self.assertTrue(all(r['bignet_b3_pass'] == cfg['name'] for r in rows))

    def test_a_late_filler_error_is_not_lost(self):               # review m1
        cfg = b.CAL_CONFIGS[0]
        ident = {'bignet_b3_pass': cfg['name'], 'run_seed': seeds.CALIBRATE_RUN_SEED}
        with self.assertRaisesRegex(RuntimeError, 'CUDA error'):
            b.run_measure_config(cfg, {'runtime': 'fast6'}, ident, 'cpu', 3, log=lambda *a, **k: None,
                                 init=fake_init, game=fake_game_late_filler_error)


class FinishToolTest(unittest.TestCase):
    def test_playing_stages_refuse_in_finish(self):
        import argparse
        import inspect

        with self.assertRaisesRegex(ValueError, 'finish'):
            b.no_play_in_finish(argparse.Namespace(finish=True), 'calibrate')
        b.no_play_in_finish(argparse.Namespace(finish=False), 'calibrate')
        for fn in (b.arena_stage, b.calibrate_stage, b.r1_stage):
            src = inspect.getsource(fn)
            self.assertLess(src.index('no_play_in_finish'), src.index('check_device(args)'), fn.__name__)


class VerifyStopTest(unittest.TestCase):
    def test_stop_records_need_a_reason(self):
        self.assertTrue(b.check_stop({'verdict': 'STOP_RUNTIME', 'reason': 'x'}, 'calibrate'))
        self.assertFalse(b.check_stop({'verdict': 'R1_FAIL'}, 'r1'))
        with self.assertRaisesRegex(ValueError, 'reason'):
            b.check_stop({'verdict': 'STOP_ILLEGAL'}, 'arena-t')
        with self.assertRaisesRegex(ValueError, 'verdict'):
            b.check_stop({'verdict': 'R1_PASS'}, 'g0')

    def test_verdict_tables(self):
        self.assertEqual(list(b.VERDICTS), list(b.STAGES))
        self.assertEqual(set(b.PASSED), set(b.CHAIN))
        for s in b.T_CHAIN:
            self.assertIn('SKIPPED', b.VERDICTS[s])


class RunnerTest(unittest.TestCase):
    STUBS = '''
run_stage() { echo "RUN $1"; }
report() { :; }
finish_ready() { :; }
'''

    def drive(self, last, verdicts, finish=False):
        cases = ' '.join(f'{s}) echo {v} ;;' for s, v in verdicts.items())
        script = (f'BIGNET_B3_SOURCE_ONLY=1 source scripts/bignet_b3_run.sh\n{self.STUBS}\n'
                  f'field() {{ s=$(basename "$1" .json); case "$s" in {cases} *) echo PASS ;; esac ; }}\n'
                  + ('FINISH=1\n' if finish else '') + f'run_all {last}\n')
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def runs(self, r):
        return [x[4:] for x in r.stdout.split('\n') if x.startswith('RUN ')]

    GOOD = {'prepare': 'PASS', 'g0': 'G0_PASS', 'suites': 'PASS', 'arena-s': 'PLAYED', 'judge-s': 'S_PASS',
            'calibrate': 'MATCHED', 'r1': 'R1_PASS', 'arena-t': 'PLAYED', 'judge': 'BIGNET_STRONGER'}

    def test_order_and_stops(self):
        if shutil.which('bash') is None:
            self.skipTest('requires bash')
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/bignet_b3_run.sh')], check=True)
        r = self.drive('judge', self.GOOD)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.runs(r), list(b.STAGES))
        for kw in ({'judge-s': 'S_FAIL', 'calibrate': 'SKIPPED', 'r1': 'SKIPPED', 'arena-t': 'SKIPPED'},
                   {'calibrate': 'NOT_MATCHED', 'r1': 'SKIPPED', 'arena-t': 'SKIPPED'},
                   {'r1': 'R1_FAIL', 'arena-t': 'SKIPPED'}):
            self.assertEqual(self.runs(self.drive('judge', {**self.GOOD, **kw})), list(b.STAGES), kw)
        self.assertEqual(self.runs(self.drive('judge-s', self.GOOD)), list(b.STAGES[:5]))
        for stage, verdict in (('prepare', 'STOP_RUNTIME'), ('g0', 'STOP_RUNTIME'), ('g0', 'STOP_ILLEGAL')):
            ran = b.STAGES.index(stage) + 1
            for finish in (False, True):                                   # finish never passes the chain
                self.assertEqual(self.runs(self.drive('judge', {**self.GOOD, stage: verdict}, finish)),
                                 list(b.STAGES[:ran]), (stage, verdict, finish))
        for stage in ('arena-s', 'calibrate', 'r1', 'arena-t'):
            ran = b.STAGES.index(stage) + 1
            stopped = {**self.GOOD, stage: 'STOP_RUNTIME'}
            self.assertEqual(self.runs(self.drive('judge', stopped)), list(b.STAGES[:ran]), stage)
            self.assertEqual(self.runs(self.drive('judge', stopped, finish=True)), list(b.STAGES), stage)
        text = (ROOT / 'scripts/bignet_b3_run.sh').read_text(encoding='utf-8')
        self.assertIn('STAGES=(' + ' '.join(b.STAGES) + ')', text)
        self.assertIn('check_track_b_frozen.py', text)
        self.assertIn(' '.join(b.suite_path(lb) for lb, _ in seeds.SUITE_ORDER), text)

    def finish_check(self, body):
        script = f'BIGNET_B3_SOURCE_ONLY=1 source scripts/bignet_b3_run.sh\n{body}\nfinish_ready\necho READY\n'
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def test_finish_needs_a_committed_late_stop(self):          # code review M3
        if shutil.which('bash') is None:
            self.skipTest('requires bash')
        r = self.finish_check('tracked() { return 1; }')
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn('READY', r.stdout)
        ok = 'tracked() { [ "$1" = "$DOCS/calibrate.json" ]; }\ngit() { echo \'{"verdict": "%s"}\'; }'
        self.assertNotIn('READY', self.finish_check(ok % 'MATCHED').stdout)
        r = self.finish_check(ok % 'STOP_RUNTIME')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('READY', r.stdout)
        early = 'tracked() { [ "$1" = "$DOCS/g0.json" ]; }\ngit() { echo \'{"verdict": "STOP_RUNTIME"}\'; }'
        r = self.finish_check(early)
        self.assertNotIn('READY', r.stdout)                       # an early stop is not finished, it ended the run

    def test_finish_passes_the_no_play_flag(self):
        cases = ' '.join(f'{s}) echo {v} ;;' for s, v in self.GOOD.items())
        script = ('BIGNET_B3_SOURCE_ONLY=1 source scripts/bignet_b3_run.sh\n'
                  'run_stage() { echo "RUN $*"; }\nreport() { :; }\nfinish_ready() { :; }\n'
                  f'field() {{ s=$(basename "$1" .json); case "$s" in {cases} esac ; }}\nFINISH=1\nrun_all judge\n')
        r = subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)
        runs = [x[4:] for x in r.stdout.split('\n') if x.startswith('RUN ')]
        self.assertEqual(runs, [f'{s} -- --finish' for s in b.STAGES])

    def test_runner_chain_passes_are_the_tools(self):
        text = (ROOT / 'scripts/bignet_b3_run.sh').read_text(encoding='utf-8')
        allowed = {f'{s}:{v}' for s, vs in b.PASSED.items() for v in vs}
        line = next(x for x in text.splitlines() if 'prepare:PASS' in x)
        self.assertEqual({x.strip() for x in line.split(')')[0].split('|')} - {'judge:*'}, allowed)


if __name__ == '__main__':
    unittest.main()
