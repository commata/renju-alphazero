"""BIGNET-B4-1 tools (scripts/bignet_b4.py, hybrid.bignet_b4_seeds): the contract body, the seeds, the long-run
stability guards (memory pre-flight, stall watch, worker kill, exit codes), the gate and R1 verdicts, the run split
and the val masks, the arena plan and side records, the judge (Holm) and the runner. The engine stages run only on
the desktop."""
from __future__ import annotations

import argparse
import hashlib
import json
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

import bignet_b4 as b  # noqa: E402
from hybrid import bignet_b4_seeds as seeds  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

N3, B1B = 'n' * 64, 'b' * 64
CHAMP = {'policy_checkpoint_sha256': N3, 'policy_metadata_sha256': 'm' * 64, 'value_checkpoint_sha256': B1B,
         'value_metadata_sha256': 'w' * 64}


# --- stand-in pool workers (module level: the spawn pool imports this module) ---------------------------------------
def no_init(runtime):
    b._W['runtime'] = runtime


def quick_chunk(tasks):
    return [{'game_index': t['i']} for t in tasks]


def sleepy_chunk(tasks):
    time.sleep(tasks[0].get('sleep', 0))
    return [{'game_index': tasks[0]['i']}]


def failing_chunk(tasks):
    if tasks[0]['i'] == 0:
        raise KeyError('a check in the worker')      # an ordinary error: the other workers must not outlive it
    time.sleep(tasks[0].get('sleep', 0))
    return [{'game_index': tasks[0]['i']}]


def dying_chunk(tasks):
    if tasks[0]['i'] == 1:
        os._exit(9)                       # a worker killed from outside (the OOM killer, a page allocation failure)
    time.sleep(tasks[0].get('sleep', 0))
    return [{'game_index': tasks[0]['i']}]


def contract():
    return {'models': {'champion': {'policy': 'p/n3.pt', 'value': 'v/b1b.pt', 'identity': CHAMP},
                       'lineage': {'n3_policy': 'p/n3.pt', 'n3_policy_checkpoint_sha256': N3,
                                   'b1b_value_checkpoint_sha256': B1B},
                       'b2_r1': {'verdict': 'R1_PASS', 'identity': {'runtime_hash': 'r' * 64},
                                 'certified_keys': ['k6']},
                       'candidates': {'v': {'value': f'{b.RUNS}/train-v/best.pt'},
                                      'pv': {'policy': f'{b.RUNS}/train-pv/best.pt'}}}}


def P(est, lo, hi, p):
    return {'estimate': est, 'lower_one_sided': lo, 'upper_one_sided': hi, 'p_value': p}


def played(est, lo, hi, p):
    return {'verdict': 'PLAYED', 'block': {'P': P(est, lo, hi, p)}}


@unittest.skipUnless(HAS_TORCH, 'torch')
class ContractTest(unittest.TestCase):
    def test_body(self):
        body = b.contract_body(ROOT)
        self.assertEqual(set(body), b.KEYS)
        self.assertEqual(list(body['approved']), list(b.APPROVALS))
        self.assertFalse(any(body['approved'].values()))
        self.assertEqual([r['path'] for r in body['sources']], list(b.SOURCES))
        champ = body['models']['champion']['identity']
        self.assertEqual((champ['policy_checkpoint_sha256'][:8], champ['value_checkpoint_sha256'][:8]),
                         ('dc3aea8b', 'd2d784cb'))
        self.assertEqual(body['models']['b2_r1']['raw_sha256'][:8], '55f86171')
        self.assertEqual(b.champion_key_fast6(body)[:8], '2df2af66')
        self.assertEqual(body['stages'], {s: b.APPROVAL[s] for s in b.STAGES})
        self.assertEqual(body['gate']['runtimes'], ['fast5', 'fast6', 'fast7g'])
        self.assertEqual(body['data']['renjunet_cache']['expected']['train']['states'], 3178091)
        self.assertEqual(body['stability'], {**body['stability'], 'memory_floor_kib': 18 * 1024 * 1024,
                                             'stall_seconds': 1800,
                                             'exit_codes': {'memory': 2, 'stall_or_broken_pool': 3}})
        self.assertEqual(body['rules']['holm'], [0.0125, 0.025])

    def test_exclusions_hold_every_earlier_suite(self):
        commit = b.vhc.git_out(ROOT, 'rev-parse', 'HEAD').strip()
        paths = {r['path'] for r in b.exclusion_sources_at(ROOT, commit)}
        self.assertTrue(set(b.FIXED_SUITES) <= paths)
        self.assertIn('docs/h7r/suites/O1-b3-a.json', paths)
        self.assertFalse(paths & set(seeds.OWN_FILES))
        self.assertIn('docs/h7r/v9/BIGNET-B3-1/bignet-b3-contract.json', paths)


class SeedTest(unittest.TestCase):
    def test_sources_exist(self):
        self.assertEqual([p for p in b.SOURCES if not (ROOT / p).is_file()], [])
        self.assertEqual(len(b.SOURCES), len(set(b.SOURCES)))

    def test_blocks(self):
        self.assertEqual((seeds.G0_INDICES.start, seeds.G0_INDICES.stop), (10, 30))
        self.assertEqual((seeds.G7_INDICES.start, seeds.G7_INDICES.stop), (10, 70))
        self.assertEqual(seeds.R1_INDICES, seeds.G7_INDICES)
        self.assertNotIn(seeds.SMOKE_INDEX, seeds.G7_INDICES)
        self.assertEqual((seeds.TRAIN_RUN_SEED, seeds.TRAIN_GAMES, seeds.VAL_RUN_SEED, seeds.VAL_GAMES),
                         (8841, 3000, 8842, 300))
        self.assertEqual(seeds.ARENA_GAME_SEEDS, {'v': {'b4-a': 9241, 'b4-b': 9242},
                                                  'pv': {'b4-a': 9243, 'b4-b': 9244}})
        self.assertEqual(seeds.derived_collisions(), [])

    def test_run_seeds_are_training_seeds(self):
        import h7c_selfplay as sp

        b.check_seed_plan()
        self.assertTrue({seeds.TRAIN_RUN_SEED, seeds.VAL_RUN_SEED} <= set(sp.RUN_SEEDS))

    def test_no_conflicts(self):
        self.assertEqual({k: v for k, v in seeds.conflicts(ROOT).items() if v}, {})


class MemoryTest(unittest.TestCase):
    def meminfo(self, total_kib):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        p = Path(d) / 'meminfo'
        p.write_text(f'MemTotal:       {total_kib} kB\nMemFree:  1 kB\nMemAvailable:   {total_kib // 2} kB\n'
                     'SwapTotal:      4194304 kB\nSwapFree:       4194000 kB\n', encoding='utf-8')
        return str(p)

    def test_floor(self):
        self.assertEqual(b.MEM_MIN_KIB, 18 * 1024 * 1024)
        snap = b.memory_preflight(path=self.meminfo(20 * 1024 * 1024))
        self.assertEqual(set(snap), {'MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree', 'floor_kib'})
        with self.assertRaisesRegex(b.MemoryShort, 'STOP_MEMORY'):
            b.memory_preflight(path=self.meminfo(16 * 1024 * 1024))   # WSL's 8 GB default and 16 GB are refused
        self.assertFalse(issubclass(b.MemoryShort, Exception))        # no stage records it as a STOP
        self.assertFalse(issubclass(b.WorkerStall, Exception))

    def test_record_snapshot_check(self):
        snap = b.memory_preflight(path=self.meminfo(20 * 1024 * 1024))
        b.check_memory({'memory': snap, 'device': b.DEVICE}, 'g7')
        with self.assertRaisesRegex(ValueError, 'memory floor'):  # review m3: every playing stage
            low = b.memory_preflight(floor_kib=1024, path=self.meminfo(20 * 1024 * 1024))
            b.check_memory({'memory': low, 'device': b.DEVICE}, 'arena-v')
        with self.assertRaisesRegex(ValueError, 'memory'):
            b.check_memory({'memory': {**snap, 'MemTotal': 1}}, 'g7')
        with self.assertRaisesRegex(ValueError, 'memory'):
            b.check_memory({}, 'g7')


class PoolTest(unittest.TestCase):
    """Draft 8.1 items 4-5: games collected as they finish, a stall or a broken pool raises WorkerStall after the
    workers are terminated / killed; the finished games reached ``on_result`` first."""

    def run_pool(self, chunk, tasks, **kw):
        kept = []
        lines = []
        rows = b.run_pool('fast5', 2, chunk, tasks, 'test', on_result=kept.extend, log=lambda *a, **k: lines.append(a),
                          initializer=no_init, **kw)
        return rows, kept, lines

    def test_collects_every_game(self):
        rows, kept, _ = self.run_pool(quick_chunk, [{'i': i} for i in range(5)])
        self.assertEqual(sorted(r['game_index'] for r in rows), list(range(5)))
        self.assertEqual(sorted(r['game_index'] for r in kept), list(range(5)))

    def test_stall_kills_the_workers(self):
        kept = []
        with mock.patch.object(b, 'kill_workers', wraps=b.kill_workers) as kill:
            with self.assertRaisesRegex(b.WorkerStall, 'no game finished'):
                b.run_pool('fast5', 2, sleepy_chunk, [{'i': 0}, {'i': 1, 'sleep': 60}, {'i': 2, 'sleep': 60}],
                           'test', on_result=kept.extend, log=lambda *a, **k: None, stall_seconds=2,
                           every_seconds=0.5, initializer=no_init)
        self.assertEqual([r['game_index'] for r in kept], [0])
        self.assertEqual(kill.call_count, 1)

    def test_broken_pool_is_a_stall(self):
        kept = []
        with self.assertRaisesRegex(b.WorkerStall, 'broke'):
            b.run_pool('fast5', 2, dying_chunk, [{'i': 0}, {'i': 1}, {'i': 2, 'sleep': 30}], 'test',
                       on_result=kept.extend, log=lambda *a, **k: None, stall_seconds=120, every_seconds=0.5,
                       initializer=no_init)

    def test_any_error_kills_the_workers(self):
        """Review M1: an ordinary worker error (a CUDA error, a failed check) leaves no busy worker behind."""
        t0 = time.monotonic()
        with mock.patch.object(b, 'kill_workers', wraps=b.kill_workers) as kill:
            with self.assertRaises(KeyError):
                b.run_pool('fast5', 2, failing_chunk, [{'i': 0, 'sleep': 2}, {'i': 1, 'sleep': 120}], 'test',
                           log=lambda *a, **k: None, stall_seconds=300, every_seconds=0.5, initializer=no_init)
        self.assertEqual(kill.call_count, 1)
        self.assertLess(time.monotonic() - t0, 60)

    def test_kill_workers_terminates_stuck_processes(self):
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        pool = ProcessPoolExecutor(max_workers=2, mp_context=get_context('spawn'), initializer=no_init,
                                   initargs=('fast5',))
        futs = [pool.submit(sleepy_chunk, [{'i': i, 'sleep': 120}]) for i in range(2)]
        time.sleep(3)
        procs = list(pool._processes.values())
        self.assertTrue(all(p.is_alive() for p in procs))
        b.kill_workers(pool, grace=1.0)
        self.assertFalse(any(p.is_alive() for p in procs))
        for f in futs:
            f.cancel()
        pool.shutdown(wait=False, cancel_futures=True)


class CandidateEntryTest(unittest.TestCase):
    def test_paths_from_another_directory(self):
        """Review M2: the tool run from outside the checkout still hashes the files it just wrote."""
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as elsewhere:
            out = Path(root) / b.RUNS / 'train-v'
            out.mkdir(parents=True)
            (out / 'best.pt').write_bytes(b'pt')
            (out / 'best.json').write_bytes(b'{}')
            cwd = os.getcwd()
            os.chdir(elsewhere)
            try:
                got = b.candidate_entry(Path(root), out)
            finally:
                os.chdir(cwd)
        self.assertEqual(got['checkpoint'], f'{b.RUNS}/train-v/best.pt')
        self.assertEqual(got['checkpoint_sha256'], hashlib.sha256(b'pt').hexdigest())


class MainExitTest(unittest.TestCase):
    def run_main(self, exc):
        def boom(args, root):
            raise exc
        with mock.patch.dict(b.STAGE_FUNCS, {'g7': boom}), mock.patch('builtins.print'):
            return b.main(['g7'])

    @unittest.skipUnless(HAS_TORCH, 'torch')
    def test_exit_codes(self):
        self.assertEqual(self.run_main(b.MemoryShort('STOP_MEMORY: x')), 2)
        self.assertEqual(self.run_main(b.WorkerStall('stalled')), 3)
        with self.assertRaises(ValueError):
            self.run_main(ValueError('a check failed'))


class GateVerdictTest(unittest.TestCase):
    def comp(self, verdict, failure=None):
        return {'verdict': verdict, 'failure': failure, 'reasons': ['x'] if failure else []}

    def test_table(self):
        self.assertEqual(b.gate_verdict('g0', self.comp('PASS'), []), 'G0_PASS')
        self.assertEqual(b.gate_verdict('g0', self.comp('FAIL', 'equality'), []), 'STOP_RUNTIME')
        self.assertEqual(b.gate_verdict('g0', self.comp('PASS'), ['seed']), 'STOP_RUNTIME')
        self.assertEqual(b.gate_verdict('g7', self.comp('PASS'), []), 'G7_PASS')
        self.assertEqual(b.gate_verdict('g7', self.comp('FAIL', 'equality'), []), 'G7_FAIL')
        self.assertEqual(b.gate_verdict('g7', self.comp('FAIL', 'identity'), []), 'STOP_RUNTIME')
        self.assertEqual(b.gate_verdict('g7', self.comp('PASS'), ['seed']), 'STOP_RUNTIME')

    def test_runtime_r(self):
        for v, rt in (('G7_PASS', 'fast7g'), ('G7_FAIL', 'fast6')):
            with mock.patch.object(b, 'committed_record', return_value={'verdict': v}):
                self.assertEqual(b.runtime_r(ROOT, 'e'), rt)
        with mock.patch.object(b, 'committed_record', return_value={'verdict': 'STOP_RUNTIME'}):
            with self.assertRaisesRegex(ValueError, 'g7'):
                b.runtime_r(ROOT, 'e')


class R1Test(unittest.TestCase):
    def entry(self):
        names = ['r1-v-fast5', 'r1-v-fast7g']
        return {'passes': names, 'identities': {n: {'bignet_b4_pass': n} for n in names},
                'workers': {n: {'w': n, 'cert_key': f'key-{n}'} for n in names}}

    def rows(self, name, seed_fn=None, moves=(1, 2)):
        import h7c_selfplay as sp

        out = []
        for i in seeds.R1_INDICES:
            gs, os_ = (seed_fn(i) if seed_fn else (sp.game_seed(seeds.G2_SEED, 1, i),
                                                     sp.opening_seed(seeds.G2_SEED, 1, i)))
            out.append({'bignet_b4_pass': name, 'game_index': i, 'game_seed': gs, 'opening_seed': os_,
                        'moves': list(moves), 'truncated': False, 'worker_identity': {'w': name,
                                                                                      'cert_key': f'key-{name}'}})
        return out

    def test_outcomes(self):
        e = self.entry()
        out = b.r1_outcome('v', e, {n: self.rows(n) for n in e['passes']})
        self.assertEqual((out['verdict'], out['certified_keys']), ('R1_PASS', ['key-r1-v-fast7g']))
        out = b.r1_outcome('v', e, {'r1-v-fast5': self.rows('r1-v-fast5'),
                                    'r1-v-fast7g': self.rows('r1-v-fast7g', moves=(1, 3))})
        self.assertEqual((out['verdict'], out['certified_keys']), ('R1_FAIL', []))
        self.assertTrue(out['reason'])

    def test_wrong_seeds_on_both_sides_stop(self):
        e = self.entry()
        out = b.r1_outcome('v', e, {n: self.rows(n, seed_fn=lambda i: (-1, -1)) for n in e['passes']})
        self.assertEqual((out['verdict'], out['certified_keys']), ('STOP_RUNTIME', []))

    def test_stage_verdict(self):
        self.assertEqual(b.r1_stage_verdict({'v': {'verdict': 'R1_PASS'}, 'pv': {'verdict': 'R1_FAIL'}}), 'DONE')
        self.assertEqual(b.r1_stage_verdict({'v': {'verdict': 'R1_PASS'}, 'pv': {'verdict': 'STOP_ILLEGAL'}}),
                         'STOP_ILLEGAL')


class SplitTest(unittest.TestCase):
    def vrow(self, seed, idx, ply, flags=(), kind='outcome', mask=False):
        return {'game_id': f'h7c:c1:{seed}:{idx}', 'ply': ply, 'split': 'train', 'flags': list(flags),
                'label_kind': kind, 'value_mask': mask, 'weight': 0.0 if mask else 0.1, 'value_target': 1.0,
                'canonical_hash': f'h{seed}{idx}{ply}'}

    def test_value_resplit(self):
        rows = [self.vrow(8841, 0, 5), self.vrow(8842, 0, 5, ['cross_split_duplicate'], mask=True),
                self.vrow(8842, 1, 6, ['cross_split_duplicate', 'probe_position'], mask=True),
                self.vrow(8841, 2, 7, ['cross_split_duplicate'], kind='proof_win', mask=True)]
        out = b.resplit_value(rows)
        self.assertEqual([r['split'] for r in out['rows']], ['train', 'val', 'val', 'train'])
        self.assertEqual((out['restored'], out['cross_split_with_other_flags']), ({'proof': 1, 'outcome': 1}, 1))
        self.assertFalse(out['rows'][1]['value_mask'])
        self.assertEqual(out['rows'][3]['weight'], b.LABELS_SETTINGS['proof_weight'])
        with self.assertRaisesRegex(ValueError, 'not a BIGNET-B4-1 run'):
            b.resplit_value([self.vrow(8821, 0, 5)])

    def test_value_val_mask(self):
        rows = b.resplit_value([self.vrow(8841, 0, 5), self.vrow(8842, 0, 5)])['rows']
        rows[1]['canonical_hash'] = rows[0]['canonical_hash']
        self.assertEqual(b.mask_value_val(rows, b.ls.train_hashes(rows)), 1)
        self.assertEqual((rows[1]['value_mask'], rows[1]['flags']), (True, [b.VALUE_VAL_FLAG]))

    def prow(self, seed, idx, moves, flags=(), mask=False, kind='visits'):
        return {'game_id': f'h7c:c1:{seed}:{idx}', 'split': 'train', 'moves': moves, 'canonical_hash': str(moves),
                'kind': kind, 'mask': mask, 'flags': list(flags)}

    def test_policy_resplit_and_masks(self):
        rows = [self.prow(8841, 0, [[7, 7]]), self.prow(8842, 0, [[7, 7]], ['cross_split_duplicate'], True),
                self.prow(8842, 1, [[0, 0], [1, 1]], ['probe_position'], True), self.prow(8842, 2, [[3, 4], [5, 5]])]
        out = b.resplit_policy(rows)
        self.assertEqual((out['restored'], out['cross_split_with_other_flags']), (1, 0))
        prow = out['rows']
        self.assertEqual([r['mask'] for r in prow], [False, False, True, False])
        renjunet = set(b.d4_keys([[3, 4], [5, 5]])[3:4]) if HAS_TORCH else set()
        if not HAS_TORCH:
            self.skipTest('torch')
        counts = b.mask_policy_val(prow, {r['canonical_hash'] for r in prow if r['split'] == 'train'
                                          and not r['mask']}, renjunet)
        self.assertEqual(counts, {'b4_train': 1, 'renjunet_train': 1})
        self.assertEqual(prow[1]['flags'], [b.POLICY_TRAIN_FLAG])
        self.assertEqual(prow[3]['flags'], [b.POLICY_RENJUNET_FLAG])
        self.assertEqual(b.policy_counts(prow), {'train:visits': 1})

    @unittest.skipUnless(HAS_TORCH, 'torch')
    def test_d4_keys_match_the_cache_packing(self):
        """A RenjuNet cache row built by ``h3_cache``'s packing is found from every symmetric image of its moves."""
        import torch

        from hybrid.h3_cache import pack
        from model.symmetry import transform_action

        moves = [[7, 7], [7, 8], [8, 8], [6, 6], [9, 9]]
        acts = [r * 15 + c for r, c in moves]
        rows = []
        for s in (0, 5):
            t = [transform_action(a, s) for a in acts]
            rows.append((pack(t[0::2]), pack(t[1::2]), len(t)))
        data = {'black': torch.tensor([list(r[0]) for r in rows], dtype=torch.uint8),
                'white': torch.tensor([list(r[1]) for r in rows], dtype=torch.uint8),
                'ply': torch.tensor([r[2] for r in rows], dtype=torch.int16)}
        keys = b.renjunet_train_keys(data)
        self.assertEqual(len(keys), 2)
        for s in range(8):
            image = [[transform_action(a, s) // 15, transform_action(a, s) % 15] for a in acts]
            self.assertTrue(any(k in keys for k in b.d4_keys(image)), s)
        self.assertFalse(any(k in keys for k in b.d4_keys(moves[:4])))   # another ply / position


class ArenaTest(unittest.TestCase):
    def with_records(self, recs):
        return mock.patch.object(b, 'committed_record', side_effect=lambda root, s, eid: recs[s])

    def cand(self):
        return {'policy': 'p/n3.pt', 'value': 'runs/v.pt', 'identity': {**CHAMP, 'value_checkpoint_sha256': 'v' * 64}}

    def test_plan(self):
        c = contract()
        with mock.patch.object(b, 'candidates', return_value={'v': self.cand()}), \
                mock.patch.object(b, 'champion_keys', return_value={'fast6': 'k6', 'fast7g': 'k7'}):
            recs = {'r1': {'runtime': 'fast7g', 'candidates': {'v': {'verdict': 'R1_PASS', 'certified_keys': ['kv']}}},
                    'train-pv': {'verdict': 'NO_CANDIDATE'}}
            with self.with_records(recs):
                plan = b.arena_plan(ROOT, c, 'e', 'v')
                self.assertEqual((plan['runtime'], plan['r3'], plan['certified']),
                                 ('fast7g', True, {'tested': ['kv'], 'opponent': ['k7']}))
                self.assertEqual(b.arena_plan(ROOT, c, 'e', 'pv'), 'train-pv recorded NO_CANDIDATE')
            recs['r1']['candidates']['v'] = {'verdict': 'R1_FAIL', 'certified_keys': []}
            with self.with_records(recs):
                plan = b.arena_plan(ROOT, c, 'e', 'v')
                self.assertEqual((plan['runtime'], plan['r3'], plan['certified']),
                                 ('fast5', False, {'tested': [], 'opponent': []}))   # both sides on fast5
        with mock.patch.object(b, 'candidates', return_value={'pv': self.cand()}):
            with self.with_records({'arena-v': {'verdict': 'STOP_RUNTIME'}}):
                self.assertEqual(b.arena_plan(ROOT, c, 'e', 'pv'), 'arena-v recorded STOP_RUNTIME')

    def sides(self, runtime='fast6', cert=('k',)):
        plan = {'model': self.cand(), 'certified': {'tested': list(cert), 'opponent': list(cert)}}
        return b.arena_sides(Path('/x'), contract(), 'v', plan, runtime)

    def row(self, sides, key='g0', runtime='fast6'):
        return {'key': key, 'sides': b.expected_sides(sides, 'cpu'), 'worker_identity': b.runtime_worker(runtime,
                                                                                                         'cpu')}

    def test_rows(self):
        s = self.sides()
        b.check_arena_rows([self.row(s)], s, 'fast6', 'cpu', 'arm')
        info = b.expected_sides(s, 'cpu')
        self.assertEqual((info['tested'][0]['role'], info['opponent'][0]['role']), ('v', 'champion'))
        r = self.row(s)
        r['sides'] = {'tested': r['sides']['opponent'], 'opponent': r['sides']['tested']}
        with self.assertRaisesRegex(ValueError, 'sides'):
            b.check_arena_rows([r], s, 'fast6', 'cpu', 'arm')
        with self.assertRaisesRegex(ValueError, 'sides'):                  # built on another runtime
            b.check_arena_rows([self.row(self.sides('fast5'), runtime='fast6')], s, 'fast6', 'cpu', 'arm')
        with self.assertRaisesRegex(ValueError, 'worker'):
            b.check_arena_rows([self.row(s, runtime='fast5')], s, 'fast6', 'cpu', 'arm')

    def test_r3_compare(self):
        s6, s5 = self.sides('fast6'), self.sides('fast5', ())
        keys = ['g0', 'g1']

        def game(k, s, rt, moves):
            return {**self.row(s, k, rt), 'moves': moves, 'seconds': 1.0, 'truncated': False}
        f6 = [game(k, s6, 'fast6', [1, 2]) for k in keys]
        got = b.r3_compare(f6, [game(k, s5, 'fast5', [1, 2]) for k in keys], keys, s6, s5, 'fast6', 'cpu')
        self.assertEqual(got['verdict'], 'PASS')
        got = b.r3_compare(f6, [game('g0', s5, 'fast5', [1, 2]), game('g1', s5, 'fast5', [1, 3])], keys, s6, s5,
                           'fast6', 'cpu')
        self.assertEqual((got['verdict'], got['failure']), ('FAIL', 'equality'))

    def test_arena_verdict(self):
        self.assertEqual(b.arena_verdict({'illegal': False}, True), 'PLAYED')
        self.assertEqual(b.arena_verdict({'illegal': True}, True), 'STOP_ILLEGAL')
        self.assertEqual(b.arena_verdict({'illegal': False}, False), 'STOP_RUNTIME')

    @unittest.skipUnless(HAS_TORCH, 'torch')
    def test_block(self):
        from hybrid import h7r_eval as ev

        rng = random.Random(1)
        res = ('win', 'win', 'draw', 'loss')

        def table():
            pairs = []
            for i in range(60):
                bl, wh = rng.choice(res), rng.choice(res)
                s = (ev.SCORE[bl] + ev.SCORE[wh]) / 2
                pairs.append({'opening_id': f'h{i}', 'class_id': f'c{i}', 'black': bl, 'white': wh,
                              'pair_score': s, 'move_split': True, 'score_split': s != 0.5})
            return {'pairs': pairs, 'opponent_illegal_pairs': [], 'valid': True, 'tested_illegal': 0}
        with mock.patch.dict(b.BOOT, samples=2000):
            block = b.arena_block({lb: table() for lb in b.BOOT['labels']})
        P_ = block['P']
        self.assertEqual(P_['p_value'], (1 + P_['at_or_below_zero']) / 2001)
        self.assertLess(P_['lower_one_sided'], P_['upper_one_sided'])


class JudgeTest(unittest.TestCase):
    SKIP = {'verdict': 'SKIPPED'}

    def test_stop_first(self):
        body = b.judge_body({'v': {'verdict': 'STOP_ILLEGAL', 'reason': 'x'}, 'pv': played(0.05, 0.03, 0.07, 1e-4)})
        self.assertEqual((body['verdict'], body['next_actor']), ('STOP_ILLEGAL', None))
        body = b.judge_body({'v': played(0.05, 0.03, 0.07, 1e-4), 'pv': {'verdict': 'STOP_RUNTIME', 'reason': 'r3'}})
        self.assertEqual(body['verdict'], 'STOP_RUNTIME')

    def test_holm(self):
        self.assertEqual(b.holm({'v': 0.01, 'pv': 0.02}), {'v': True, 'pv': True})
        self.assertEqual(b.holm({'v': 0.02, 'pv': 0.02}), {'v': False, 'pv': False})
        self.assertEqual(b.holm({'v': 0.0125, 'pv': 0.025}), {'v': True, 'pv': True})     # edges included
        self.assertEqual(b.holm({'v': 0.03, 'pv': 0.001}), {'v': False, 'pv': True})
        self.assertEqual(b.holm({'v': 0.02, 'pv': 1.0}), {'v': False, 'pv': False})      # family of 2 kept

    def test_rows(self):
        body = b.judge_body({'v': played(0.03, 0.01, 0.05, 0.001), 'pv': played(0.05, 0.02, 0.08, 0.001)})
        self.assertEqual((body['verdict'], body['next_actor']), ('GEN_STRONGER', 'pv'))   # larger estimate
        self.assertEqual(body['holm']['order'], ['v', 'pv'])                               # equal p: V first
        body = b.judge_body({'v': played(0.04, 0.01, 0.07, 0.001), 'pv': played(0.04, 0.01, 0.07, 0.001)})
        self.assertEqual(body['next_actor'], 'v')                                          # equal estimate: V
        body = b.judge_body({'v': played(0.02, 0.0, 0.04, 0.02), 'pv': self.SKIP})
        self.assertEqual((body['verdict'], body['candidates']['v']['class'], body['candidates']['pv']['class']),
                         ('GEN_NOT_STRONGER', 'NOT_ESTABLISHED', 'NOT_AVAILABLE'))
        self.assertEqual(body['candidates']['pv']['p_value'], 1.0)
        body = b.judge_body({'v': played(-0.04, -0.06, -0.02, 1.0), 'pv': played(-0.03, -0.05, -0.01, 1.0)})
        self.assertEqual((body['verdict'], body['marks']), ('GEN_NOT_STRONGER', ['GEN_WEAKER']))
        body = b.judge_body({'v': played(-0.04, -0.06, -0.02, 1.0), 'pv': self.SKIP})
        self.assertEqual((body['candidates']['v']['class'], body['marks']), ('WEAKER', []))
        json.dumps(body, allow_nan=False)


class FinishToolTest(unittest.TestCase):
    def test_playing_stages_refuse_in_finish(self):
        import inspect

        with self.assertRaisesRegex(ValueError, 'finish'):
            b.no_play_in_finish(argparse.Namespace(finish=True), 'arena-pv')
        b.no_play_in_finish(argparse.Namespace(finish=False), 'arena-pv')
        for fn in (b.arena_stage, b.gate_stage, b.r1_stage, b.selfplay_stage):
            src = inspect.getsource(fn)
            self.assertLess(src.index('no_play_in_finish'), src.index('check_device(args)'), fn.__name__)
            self.assertLess(src.index('check_device(args)'), src.index('preflight(args)'), fn.__name__)


class VerifyStopTest(unittest.TestCase):
    def test_stop_records_need_a_reason(self):
        self.assertTrue(b.check_stop({'verdict': 'STOP_RUNTIME', 'reason': 'x'}, 'g7'))
        self.assertFalse(b.check_stop({'verdict': 'G7_FAIL'}, 'g7'))
        with self.assertRaisesRegex(ValueError, 'reason'):
            b.check_stop({'verdict': 'STOP_ILLEGAL'}, 'arena-v')
        with self.assertRaisesRegex(ValueError, 'verdict'):
            b.check_stop({'verdict': 'G7_PASS'}, 'g0')

    def test_verdict_tables(self):
        self.assertEqual(list(b.VERDICTS), list(b.STAGES))
        self.assertEqual(set(b.PASSED), set(b.CHAIN))
        for s, vs in b.PASSED.items():
            self.assertTrue(set(vs) <= set(b.VERDICTS[s]), s)


class RunnerTest(unittest.TestCase):
    STUBS = '''
run_stage() { echo "RUN $1"; }
report() { :; }
finish_ready() { :; }
'''
    GOOD = {'prepare': 'PASS', 'g0': 'G0_PASS', 'g7': 'G7_PASS', 'suites': 'PASS', 'selfplay': 'PLAYED',
            'labels': 'PASS', 'split': 'PASS', 'train-v': 'CANDIDATE', 'train-pv': 'CANDIDATE', 'r1': 'DONE',
            'arena-v': 'PLAYED', 'arena-pv': 'PLAYED', 'judge': 'GEN_STRONGER'}

    def setUp(self):
        if shutil.which('bash') is None:
            self.skipTest('requires bash')

    def drive(self, last, verdicts, finish=False):
        cases = ' '.join(f'{s}) echo {v} ;;' for s, v in verdicts.items())
        script = (f'BIGNET_B4_SOURCE_ONLY=1 source scripts/bignet_b4_run.sh\n{self.STUBS}\n'
                  f'field() {{ s=$(basename "$1" .json); case "$s" in {cases} *) echo PASS ;; esac ; }}\n'
                  + ('FINISH=1\n' if finish else '') + f'run_all {last}\n')
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def runs(self, r):
        return [x[4:] for x in r.stdout.split('\n') if x.startswith('RUN ')]

    def test_order_and_stops(self):
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/bignet_b4_run.sh')], check=True)
        r = self.drive('judge', self.GOOD)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.runs(r), list(b.STAGES))
        for kw in ({'g7': 'G7_FAIL'}, {'train-v': 'NO_CANDIDATE'}, {'train-pv': 'NO_CANDIDATE', 'arena-pv': 'SKIPPED'},
                   {'train-v': 'NO_CANDIDATE', 'train-pv': 'NO_CANDIDATE', 'r1': 'SKIPPED', 'arena-v': 'SKIPPED',
                    'arena-pv': 'SKIPPED'}):
            self.assertEqual(self.runs(self.drive('judge', {**self.GOOD, **kw})), list(b.STAGES), kw)
        self.assertEqual(self.runs(self.drive('selfplay', self.GOOD)), list(b.STAGES[:5]))
        for stage, verdict in (('prepare', 'STOP_RUNTIME'), ('g0', 'STOP_RUNTIME'), ('g7', 'STOP_ILLEGAL'),
                               ('train-v', 'STOP_SPLIT'), ('train-pv', 'STOP_RUNTIME'), ('r1', 'STOP_RUNTIME')):
            ran = b.STAGES.index(stage) + 1
            for finish in (False, True):                                   # finish never passes the chain
                self.assertEqual(self.runs(self.drive('judge', {**self.GOOD, stage: verdict}, finish)),
                                 list(b.STAGES[:ran]), (stage, verdict, finish))
        for stage in ('arena-v', 'arena-pv'):
            ran = b.STAGES.index(stage) + 1
            stopped = {**self.GOOD, stage: 'STOP_RUNTIME'}
            self.assertEqual(self.runs(self.drive('judge', stopped)), list(b.STAGES[:ran]), stage)
            self.assertEqual(self.runs(self.drive('judge', stopped, finish=True)), list(b.STAGES), stage)
        text = (ROOT / 'scripts/bignet_b4_run.sh').read_text(encoding='utf-8')
        self.assertIn('STAGES=(' + ' '.join(b.STAGES) + ')', text)
        self.assertIn('check_track_b_frozen.py', text)
        self.assertIn('rt30.solvercore.build --if-stale', text)
        self.assertIn(' '.join(b.suite_path(lb) for lb, _ in seeds.SUITE_ORDER), text)

    def test_chain_passes_are_the_tools(self):
        text = (ROOT / 'scripts/bignet_b4_run.sh').read_text(encoding='utf-8')
        body = text[text.index('go_on() {'):text.index('# run_and_check STAGE')]
        allowed = {f'{s}:{v}' for s, vs in b.PASSED.items() for v in vs}
        got = set()
        for line in body.splitlines():
            if 'return 0 ;;' in line and 'arena' not in line and 'judge' not in line:
                got |= {x.strip() for x in line.split(')')[0].split('|')}
        self.assertEqual(got, allowed)

    def finish_check(self, body):
        script = f'BIGNET_B4_SOURCE_ONLY=1 source scripts/bignet_b4_run.sh\n{body}\nfinish_ready\necho READY\n'
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def test_finish_needs_a_committed_arena_stop(self):
        r = self.finish_check('tracked() { return 1; }')
        self.assertNotIn('READY', r.stdout)
        ok = 'tracked() { [ "$1" = "$DOCS/arena-v.json" ]; }\ngit() { echo \'{"verdict": "%s"}\'; }'
        self.assertNotIn('READY', self.finish_check(ok % 'PLAYED').stdout)
        r = self.finish_check(ok % 'STOP_RUNTIME')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('READY', r.stdout)
        early = 'tracked() { [ "$1" = "$DOCS/r1.json" ]; }\ngit() { echo \'{"verdict": "STOP_RUNTIME"}\'; }'
        self.assertNotIn('READY', self.finish_check(early).stdout)   # an r1 stop ended the run

    def test_exit_codes_stop_the_run(self):
        script = ('BIGNET_B4_SOURCE_ONLY=1 source scripts/bignet_b4_run.sh\n'
                  'tracked() { return 1; }\ngit() { return 0; }\nEXPECTED_HEAD=x\n'
                  'git() { case "$1" in rev-parse) echo x ;; *) return 0 ;; esac; }\n'
                  'python() { return %d; }\ntee() { cat >/dev/null; }\nmktemp() { echo "%s/g7-x.log"; }\n'
                  'RUNS=%s\nDOCS="$RUNS/docs"\nrun_stage g7\n')
        for rc, word in ((2, 'STOP_MEMORY'), (3, 'STOP_STALL'), (1, 'without a record')):
            with tempfile.TemporaryDirectory() as d, self.subTest(rc=rc):
                r = subprocess.run(['bash', '-c', script % (rc, d, d)], cwd=ROOT, capture_output=True, text=True,
                                   check=False)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(word, r.stdout)


if __name__ == '__main__':
    unittest.main()
