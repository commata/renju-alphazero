"""BIGNET-VR-1 tools (scripts/bignet_vr.py, hybrid.bignet_vr_seeds): the contract body, the seeds, the g0 and r1
verdicts, the arena plan, block and tables (200 and 600 pairs), judge-dev and the judge, the verdict tables and the
runner. The engine stages run only on the desktop."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'src', ROOT / 'scripts', ROOT / 'tests', ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bignet_vr as b  # noqa: E402
from hybrid import bignet_vr_seeds as seeds  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

N3, B1B, VW = 'n' * 64, 'b' * 64, 'v' * 64
CHAMP = {'policy_checkpoint_sha256': N3, 'policy_metadata_sha256': 'm' * 64, 'value_checkpoint_sha256': B1B,
         'value_metadata_sha256': 'w' * 64}
VWID = {**CHAMP, 'value_checkpoint_sha256': VW, 'value_metadata_sha256': 'x' * 64}


def contract():
    return {'models': {'champion': {'policy': 'p/n3.pt', 'value': 'v/b1b.pt', 'identity': CHAMP},
                       'vw': {'policy': 'p/n3.pt', 'value': 'runs/vw.pt', 'identity': VWID},
                       'lineage': {'n3_policy': 'p/n3.pt', 'n3_policy_checkpoint_sha256': N3,
                                   'b1b_value_checkpoint_sha256': B1B},
                       'b4_g7': {'certified_keys': ['k7'], 'runtime_hash': 'r' * 64}}}


def P(est, lo, hi, p):
    return {'estimate': est, 'lower_one_sided': lo, 'upper_one_sided': hi, 'p_value': p}


@unittest.skipUnless(HAS_TORCH, 'torch')
class ContractTest(unittest.TestCase):
    def test_body(self):
        body = b.contract_body(ROOT)
        self.assertEqual(set(body), b.KEYS)
        self.assertEqual(list(body['approved']), list(b.APPROVALS))
        self.assertFalse(any(body['approved'].values()))
        self.assertEqual([r['path'] for r in body['sources']], list(b.SOURCES))
        m = body['models']
        self.assertEqual((m['champion']['identity']['policy_checkpoint_sha256'][:8],
                          m['champion']['identity']['value_checkpoint_sha256'][:8]), ('dc3aea8b', 'd2d784cb'))
        self.assertEqual((m['vw']['identity']['value_checkpoint_sha256'][:8],
                          m['vw']['identity']['value_metadata_sha256'][:8]), ('778251e4', '62ee114c'))
        self.assertEqual({k: m['vw']['identity'][k] for k in b.POLICY_KEYS},
                         {k: m['champion']['identity'][k] for k in b.POLICY_KEYS})       # VW plays N3
        self.assertEqual(m['vw']['value'], 'runs/h7r/BIGNET-DIAG-1/train/vw/best.pt')
        self.assertEqual((m['b4_g7']['runtime_hash'][:8], b.champion_key(body)[:8]), ('f09a8fdf', '663f63d4'))
        self.assertEqual(m['b4_g7']['raw']['path'], 'runs/h7r/BIGNET-B4-1/g7/g7.jsonl.gz')
        self.assertEqual(body['stages'], {s: b.APPROVAL[s] for s in b.STAGES})
        self.assertEqual(body['gate']['runtimes'], ['fast5', 'fast7g'])
        self.assertEqual(body['suites']['counts'], {'vr-d': 200, 'vr-a': 600, 'vr-b': 600})
        arenas = body['arena']['arenas']
        self.assertEqual((arenas['dev']['pairs_per_suite'], arenas['confirm']['pairs_per_suite']), (200, 600))
        self.assertEqual((arenas['dev']['bootstrap']['labels'], arenas['confirm']['bootstrap']['labels']),
                         (['vr-d'], ['vr-a', 'vr-b']))
        self.assertEqual(body['stability'], {**body['stability'], 'memory_floor_kib': 18 * 1024 * 1024,
                                             'stall_seconds': 1800,
                                             'exit_codes': {'memory': 2, 'stall_or_broken_pool': 3}})
        self.assertEqual(body['rules']['alpha_one_sided'], 0.025)
        json.dumps(body, allow_nan=False)

    def test_exclusions_hold_b4s_list(self):
        import bignet_b4 as b4

        commit = b.vhc.git_out(ROOT, 'rev-parse', 'HEAD').strip()
        paths = {r['path'] for r in b.exclusion_sources_at(ROOT, commit)}
        self.assertTrue(set(b.FIXED_SUITES) <= paths)
        self.assertTrue({b4.suite_path(lb) for lb, _ in b4.seeds.SUITE_ORDER} <= paths)   # O1-b4-a, O1-b4-b
        # all of B4's list (at a commit after this run, B4's list also holds this contract's own suites)
        self.assertTrue({r['path'] for r in b4.exclusion_sources_at(ROOT, commit)}
                        - set(b4.seeds.OWN_FILES) - set(seeds.OWN_FILES) <= paths)
        self.assertFalse(paths & set(seeds.OWN_FILES))
        self.assertIn('docs/h7r/v9/BIGNET-B4-1/bignet-b4-contract.json', paths)


class SeedTest(unittest.TestCase):
    def test_sources_exist(self):
        self.assertEqual([p for p in b.SOURCES if not (ROOT / p).is_file()], [])
        self.assertEqual(len(b.SOURCES), len(set(b.SOURCES)))
        import bignet_b4 as b4

        self.assertTrue(set(b4.SOURCES) <= set(b.SOURCES))

    def test_blocks(self):
        self.assertEqual((seeds.G0_INDICES.start, seeds.G0_INDICES.stop), (10, 30))
        self.assertEqual((seeds.R1_INDICES.start, seeds.R1_INDICES.stop), (10, 70))
        self.assertNotIn(seeds.SMOKE_INDEX, seeds.R1_INDICES)
        self.assertEqual(seeds.ARENA_GAME_SEEDS, {'dev': {'vr-d': 9251}, 'confirm': {'vr-a': 9252, 'vr-b': 9253}})
        self.assertEqual([lb for lb, _ in seeds.SUITE_ORDER], ['vr-d', 'vr-a', 'vr-b'])
        self.assertEqual(seeds.OWN_FILES, tuple(b.suite_path(lb) for lb, _ in seeds.SUITE_ORDER))

    def test_g0_replays_b4_g7(self):
        import bignet_b4 as b4

        self.assertEqual((seeds.G2_SEED, seeds.CYCLE), (b4.seeds.G2_SEED, b4.seeds.CYCLE))
        self.assertTrue(set(seeds.G0_INDICES) <= set(b4.seeds.G7_INDICES))

    def test_seed_plan(self):
        b.check_seed_plan()

    def test_no_conflicts(self):
        self.assertEqual({k: v for k, v in seeds.conflicts(ROOT).items() if v}, {})


class G0Test(unittest.TestCase):
    def comp(self, verdict, failure=None):
        return {'verdict': verdict, 'failure': failure, 'reasons': ['x'] if failure else []}

    def test_verdict(self):
        self.assertEqual(b.g0_verdict(self.comp('PASS'), []), 'G0_PASS')
        self.assertEqual(b.g0_verdict(self.comp('FAIL', 'equality'), []), 'STOP_RUNTIME')
        self.assertEqual(b.g0_verdict(self.comp('FAIL', 'identity'), []), 'STOP_RUNTIME')
        self.assertEqual(b.g0_verdict(self.comp('PASS'), ['seed']), 'STOP_RUNTIME')

    def rows(self, name, key, ident):
        import h7c_selfplay as sp

        return [{key: name, **ident, 'game_index': i, 'game_seed': sp.game_seed(seeds.G2_SEED, 1, i),
                 'opening_seed': sp.opening_seed(seeds.G2_SEED, 1, i), 'moves': [1, 2], 'truncated': False,
                 'worker_identity': {'w': name}} for i in seeds.G0_INDICES]

    def test_against_b4_rows(self):
        """The B4 rows carry B4's pass identity and worker (uncertified fast7g); the new rows this contract's: the
        comparison checks each against its own, then the moves."""
        ref_ident = {'bignet_b4_pass': b.G7_PASS_NAME, 'experiment_sha256': 'b4'}
        ident = {'bignet_vr_pass': b.G0_NAME, 'experiment_sha256': 'vr'}
        ref = self.rows(b.G7_PASS_NAME, 'bignet_b4_pass', {'experiment_sha256': 'b4'})
        c = {'models': {'b4_g7': {'identity': ref_ident, 'worker': {'w': b.G7_PASS_NAME}}}}
        with mock.patch.object(b, 'reference_rows', return_value=ref):
            out = b.g0_results(ROOT, c, self.rows(b.G0_NAME, 'bignet_vr_pass', {'experiment_sha256': 'vr'}), ident,
                               {'w': b.G0_NAME})
            self.assertEqual(out['verdict'], 'G0_PASS', out)
            bad = self.rows(b.G0_NAME, 'bignet_vr_pass', {'experiment_sha256': 'vr'})
            bad[3]['moves'] = [1, 3]
            out = b.g0_results(ROOT, c, bad, ident, {'w': b.G0_NAME})
            self.assertEqual(out['verdict'], 'STOP_RUNTIME')
            self.assertTrue(out['reason'])


class R1Test(unittest.TestCase):
    def entry(self):
        names = list(b.R1_PASSES)
        return {'passes': names, 'identities': {n: {'bignet_vr_pass': n} for n in names},
                'workers': {n: {'w': n, 'cert_key': f'key-{n}'} for n in names}}

    def rows(self, name, seed_fn=None, moves=(1, 2)):
        import h7c_selfplay as sp

        out = []
        for i in seeds.R1_INDICES:
            gs, os_ = (seed_fn(i) if seed_fn else (sp.game_seed(seeds.G2_SEED, 1, i),
                                                     sp.opening_seed(seeds.G2_SEED, 1, i)))
            out.append({'bignet_vr_pass': name, 'game_index': i, 'game_seed': gs, 'opening_seed': os_,
                        'moves': list(moves), 'truncated': False, 'worker_identity': {'w': name,
                                                                                      'cert_key': f'key-{name}'}})
        return out

    def test_outcomes(self):
        e = self.entry()
        out = b.r1_outcome(e, {n: self.rows(n) for n in e['passes']})
        self.assertEqual((out['verdict'], out['certified_keys']), ('R1_PASS', ['key-r1-vw-fast7g']))
        out = b.r1_outcome(e, {'r1-vw-fast5': self.rows('r1-vw-fast5'),
                               'r1-vw-fast7g': self.rows('r1-vw-fast7g', moves=(1, 3))})
        self.assertEqual((out['verdict'], out['certified_keys']), ('R1_FAIL', []))
        self.assertTrue(out['reason'])
        out = b.r1_outcome(e, {'r1-vw-fast5': self.rows('r1-vw-fast5'), 'r1-vw-fast7g': self.rows('r1-vw-fast7g')[1:]})
        self.assertEqual(out['verdict'], 'STOP_RUNTIME')                               # a game missing: identity

    def test_wrong_seeds_stop(self):
        e = self.entry()
        out = b.r1_outcome(e, {n: self.rows(n, seed_fn=lambda i: (-1, -1)) for n in e['passes']})
        self.assertEqual((out['verdict'], out['certified_keys']), ('STOP_RUNTIME', []))


class ArenaTest(unittest.TestCase):
    def with_records(self, recs):
        return mock.patch.object(b, 'committed_record', side_effect=lambda root, s, eid: recs[s])

    def test_plan(self):
        c = contract()
        recs = {'r1': {'verdict': 'R1_PASS', 'certified_keys': ['kv']}, 'judge-dev': {'verdict': 'DEV_PASS'}}
        with self.with_records(recs):
            for arena in ('dev', 'confirm'):
                plan = b.arena_plan(ROOT, c, 'e', arena)
                self.assertEqual((plan['runtime'], plan['r3'], plan['certified']),
                                 ('fast7g', True, {'tested': ['kv'], 'opponent': ['k7']}))
        recs['r1'] = {'verdict': 'R1_FAIL', 'certified_keys': []}
        with self.with_records(recs):
            plan = b.arena_plan(ROOT, c, 'e', 'dev')
            self.assertEqual((plan['runtime'], plan['r3'], plan['certified']),
                             ('fast5', False, {'tested': [], 'opponent': []}))         # both sides on fast5
        recs['judge-dev'] = {'verdict': 'DEV_FAIL'}
        with self.with_records(recs):
            self.assertEqual(b.arena_plan(ROOT, c, 'e', 'confirm'), 'DEV_FAIL')
            self.assertIsInstance(b.arena_plan(ROOT, c, 'e', 'dev'), dict)
        recs['r1'] = {'verdict': 'STOP_RUNTIME'}
        with self.with_records({**recs, 'judge-dev': {'verdict': 'DEV_PASS'}}):
            with self.assertRaisesRegex(ValueError, 'r1'):
                b.arena_plan(ROOT, c, 'e', 'dev')

    @unittest.skipUnless(HAS_TORCH, 'torch')
    def test_sides(self):
        plan = {'certified': {'tested': ['kv'], 'opponent': ['k7']}}
        sides = b.arena_sides(Path('/x'), contract(), plan, 'fast5')
        self.assertEqual((sides['tested']['role'], sides['opponent']['role']), ('vw', 'champion'))
        self.assertEqual(sides['tested']['expected'], VWID)
        self.assertEqual((sides['tested']['certified'], sides['opponent']['certified']), (['kv'], ['k7']))
        info = b.expected_sides(sides, 'cpu')
        self.assertEqual((info['tested'][0]['role'], info['tested'][0]['runtime']), ('vw', 'fast5'))

    def table(self, n, rng):
        from hybrid import h7r_eval as ev

        res = ('win', 'win', 'draw', 'loss')
        pairs = []
        for i in range(n):
            bl, wh = rng.choice(res), rng.choice(res)
            s = (ev.SCORE[bl] + ev.SCORE[wh]) / 2
            pairs.append({'opening_id': f'h{i}', 'class_id': f'c{i}', 'black': bl, 'white': wh,
                          'pair_score': s, 'move_split': True, 'score_split': s != 0.5})
        return {'pairs': pairs, 'opponent_illegal_pairs': [], 'valid': True, 'tested_illegal': 0}

    def test_block(self):
        rng = random.Random(1)
        with mock.patch.dict(b.BOOT_BASE, samples=2000):
            dev = b.arena_block({'vr-d': self.table(200, rng)}, 'dev')
            conf = b.arena_block({lb: self.table(60, rng) for lb in ('vr-a', 'vr-b')}, 'confirm')
        for block, units in ((dev, {'vr-d': 200}), (conf, {'vr-a': 60, 'vr-b': 60})):
            P_ = block['P']
            self.assertEqual(P_['units'], units)
            self.assertEqual(P_['p_value'], (1 + P_['at_or_below_zero']) / 2001)
            self.assertLess(P_['lower_one_sided'], P_['upper_one_sided'])
        bad = self.table(10, rng)
        bad['tested_illegal'] = 1
        self.assertEqual(b.arena_block({'vr-d': bad}, 'dev'), {'P': None, 'per_suite': None, 'illegal': True})
        self.assertEqual(b.arena_verdict({'illegal': True}, True), 'STOP_ILLEGAL')
        self.assertEqual(b.arena_verdict({'illegal': False}, False), 'STOP_RUNTIME')

    def test_tables_with_200_pairs(self):
        rng = random.Random(2)
        t = self.table(200, rng)
        picked = {'vr-d': [{'history_id': p['opening_id'], 'class_id': p['class_id']} for p in t['pairs']]}
        b.check_tables({'vr-d': t}, picked, 200, 'arena-dev')
        with self.assertRaisesRegex(ValueError, 'not 600'):
            b.check_tables({'vr-d': t}, picked, 600, 'arena-dev')
        t['pairs'][5]['pair_score'] = 2.0
        with self.assertRaisesRegex(ValueError, 'score'):
            b.check_tables({'vr-d': t}, picked, 200, 'arena-dev')


class JudgeTest(unittest.TestCase):
    def test_dev(self):
        for est, want in ((0.004, 'DEV_PASS'), (0.0, 'DEV_FAIL'), (-0.01, 'DEV_FAIL')):
            body = b.judge_dev_body({'verdict': 'PLAYED', 'block': {'P': P(est, -0.02, 0.03, 0.4)}})
            self.assertEqual(body['verdict'], want, est)
        with self.assertRaisesRegex(ValueError, 'arena-dev'):
            b.judge_dev_body({'verdict': 'STOP_RUNTIME'})

    def test_rows(self):
        dp = {'verdict': 'DEV_PASS', 'P': P(0.01, -0.01, 0.03, 0.2)}
        df = {'verdict': 'DEV_FAIL', 'P': P(-0.01, -0.03, 0.01, 0.8)}
        played = lambda *x: {'verdict': 'PLAYED', 'block': {'P': P(*x)}}  # noqa: E731
        self.assertEqual(b.judge_body({'verdict': 'SKIPPED', 'reason': 'DEV_FAIL'}, df)['verdict'], 'NOT_STRONGER_DEV')
        self.assertEqual(b.judge_body(played(0.03, 0.01, 0.05, 0.001), dp)['verdict'], 'STRONGER')
        self.assertEqual(b.judge_body(played(0.02, 0.0, 0.04, 0.025), dp)['verdict'], 'STRONGER')     # edge kept
        self.assertEqual(b.judge_body(played(0.01, -0.01, 0.03, 0.026), dp)['verdict'], 'NOT_ESTABLISHED')
        self.assertEqual(b.judge_body(played(-0.03, -0.05, -0.01, 1.0), dp)['verdict'], 'WEAKER')
        body = b.judge_body(played(0.03, 0.01, 0.05, 0.001), dp)
        self.assertEqual(body['development'], dp)                                     # descriptive only
        json.dumps(body, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'DEV_FAIL'):
            b.judge_body({'verdict': 'SKIPPED', 'reason': 'DEV_FAIL'}, dp)
        with self.assertRaisesRegex(ValueError, 'arena-confirm'):
            b.judge_body({'verdict': 'STOP_ILLEGAL'}, dp)


class VerifyTablesTest(unittest.TestCase):
    def test_verdict_tables(self):
        self.assertEqual(list(b.VERDICTS), list(b.STAGES))
        self.assertEqual(set(b.PASSED), set(b.CHAIN))
        for s, vs in b.PASSED.items():
            self.assertTrue(set(vs) <= set(b.VERDICTS[s]), s)
        self.assertEqual(b.STAGES, ('prepare', 'g0', 'r1', 'suites', 'arena-dev', 'judge-dev', 'arena-confirm',
                                    'judge'))

    def test_stop_records_need_a_reason(self):
        self.assertTrue(b.check_stop({'verdict': 'STOP_RUNTIME', 'reason': 'x'}, 'g0'))
        self.assertFalse(b.check_stop({'verdict': 'R1_FAIL'}, 'r1'))
        with self.assertRaisesRegex(ValueError, 'reason'):
            b.check_stop({'verdict': 'STOP_ILLEGAL'}, 'arena-dev')
        with self.assertRaisesRegex(ValueError, 'verdict'):
            b.check_stop({'verdict': 'G7_PASS'}, 'g0')

    def test_memory_floor(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        p = Path(d) / 'meminfo'
        p.write_text('MemTotal: 20971520 kB\nMemAvailable: 10000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n',
                     encoding='utf-8')
        snap = b.memory_preflight(path=str(p))
        b.check_memory({'memory': snap, 'device': b.DEVICE}, 'arena-dev')
        with self.assertRaisesRegex(ValueError, 'memory floor'):
            b.check_memory({'memory': {**snap, 'floor_kib': 1024}, 'device': b.DEVICE}, 'arena-confirm')

    def test_playing_stages_check_memory_after_the_device(self):
        for fn in (b.arena_stage, b.g0_stage, b.r1_stage, b.prepare):
            src = inspect.getsource(fn)
            self.assertLess(src.index('check_device(args)'), src.index('preflight(args)'), fn.__name__)

    def test_confirm_skip_comes_before_playing(self):
        src = inspect.getsource(b.arena_stage)
        self.assertLess(src.index('return skipped('), src.index('check_device(args)'))


class MainExitTest(unittest.TestCase):
    def run_main(self, exc):
        def boom(args, root):
            raise exc
        with mock.patch.dict(b.STAGE_FUNCS, {'g0': boom}), mock.patch('builtins.print'):
            return b.main(['g0'])

    @unittest.skipUnless(HAS_TORCH, 'torch')
    def test_exit_codes(self):
        self.assertEqual(self.run_main(b.MemoryShort('STOP_MEMORY: x')), 2)
        self.assertEqual(self.run_main(b.WorkerStall('stalled')), 3)
        with self.assertRaises(ValueError):
            self.run_main(ValueError('a check failed'))


class RunnerTest(unittest.TestCase):
    STUBS = '''
run_stage() { echo "RUN $1"; }
report() { :; }
'''
    GOOD = {'prepare': 'PASS', 'g0': 'G0_PASS', 'r1': 'R1_PASS', 'suites': 'PASS', 'arena-dev': 'PLAYED',
            'judge-dev': 'DEV_PASS', 'arena-confirm': 'PLAYED', 'judge': 'STRONGER'}

    def setUp(self):
        if shutil.which('bash') is None:
            self.skipTest('requires bash')

    def drive(self, last, verdicts):
        cases = ' '.join(f'{s}) echo {v} ;;' for s, v in verdicts.items())
        script = (f'BIGNET_VR_SOURCE_ONLY=1 source scripts/bignet_vr_run.sh\n{self.STUBS}\n'
                  f'field() {{ s=$(basename "$1" .json); case "$s" in {cases} *) echo PASS ;; esac ; }}\n'
                  f'run_all {last}\n')
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def runs(self, r):
        return [x[4:] for x in r.stdout.split('\n') if x.startswith('RUN ')]

    def test_order_and_stops(self):
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/bignet_vr_run.sh')], check=True)
        r = self.drive('judge', self.GOOD)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.runs(r), list(b.STAGES))
        for kw in ({'r1': 'R1_FAIL'}, {'judge-dev': 'DEV_FAIL', 'arena-confirm': 'SKIPPED',
                                       'judge': 'NOT_STRONGER_DEV'}):
            self.assertEqual(self.runs(self.drive('judge', {**self.GOOD, **kw})), list(b.STAGES), kw)
        self.assertEqual(self.runs(self.drive('arena-dev', self.GOOD)), list(b.STAGES[:5]))
        for stage, verdict in (('prepare', 'STOP_RUNTIME'), ('g0', 'STOP_RUNTIME'), ('r1', 'STOP_ILLEGAL'),
                               ('arena-dev', 'STOP_RUNTIME'), ('arena-confirm', 'STOP_ILLEGAL')):
            ran = b.STAGES.index(stage) + 1
            self.assertEqual(self.runs(self.drive('judge', {**self.GOOD, stage: verdict})), list(b.STAGES[:ran]),
                             (stage, verdict))
        text = (ROOT / 'scripts/bignet_vr_run.sh').read_text(encoding='utf-8')
        self.assertIn('STAGES=(' + ' '.join(b.STAGES) + ')', text)
        self.assertIn('check_track_b_frozen.py', text)
        self.assertIn('rt30.solvercore.build --if-stale', text)
        self.assertIn(' '.join(b.suite_path(lb) for lb, _ in seeds.SUITE_ORDER), text)

    def test_chain_passes_are_the_tools(self):
        text = (ROOT / 'scripts/bignet_vr_run.sh').read_text(encoding='utf-8')
        body = text[text.index('go_on() {'):text.index('# run_and_check STAGE')]
        allowed = {f'{s}:{v}' for s, vs in b.PASSED.items() for v in vs}
        got = set()
        for line in body.splitlines():
            if 'return 0 ;;' in line and 'judge:*' not in line:
                got |= {x.strip() for x in line.split(')')[0].split('|')}
        self.assertEqual(got, allowed)

    def test_exit_codes_stop_the_run(self):
        script = ('BIGNET_VR_SOURCE_ONLY=1 source scripts/bignet_vr_run.sh\n'
                  'tracked() { return 1; }\nEXPECTED_HEAD=x\n'
                  'git() { case "$1" in rev-parse) echo x ;; *) return 0 ;; esac; }\n'
                  'python() { return %d; }\ntee() { cat >/dev/null; }\nmktemp() { echo "%s/g0-x.log"; }\n'
                  'RUNS=%s\nDOCS="$RUNS/docs"\nrun_stage g0\n')
        for rc, word in ((2, 'STOP_MEMORY'), (3, 'STOP_STALL'), (1, 'without a record')):
            with tempfile.TemporaryDirectory() as d, self.subTest(rc=rc):
                r = subprocess.run(['bash', '-c', script % (rc, d, d)], cwd=ROOT, capture_output=True, text=True,
                                   check=False)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(word, r.stdout)


if __name__ == '__main__':
    unittest.main()
