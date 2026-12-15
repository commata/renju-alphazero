"""T-014: smoke tests of the fast8 pre-benchmarks on the CPU with random-weight models (no GPU, no files)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


@unittest.skipIf(torch is None, 'requires torch')
class BenchSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # fast8_bench sets CUBLAS_WORKSPACE_CONFIG when it is first imported (its tests check that); put the
        # variable back once this class is done
        cls._cublas = os.environ.get('CUBLAS_WORKSPACE_CONFIG')

    @classmethod
    def tearDownClass(cls):
        if cls._cublas is None:
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
        else:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = cls._cublas

    def setUp(self):
        # fast8_bench sets process-wide determinism and TF32 flags (it runs as its own process); put them back so
        # later tests in the same process (the lite bench reads these flags) see the defaults
        saved = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
                 torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32,
                 torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision())

        def restore():
            torch.use_deterministic_algorithms(saved[0])
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[1], saved[2]
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[3], saved[4]
            torch.set_float32_matmul_precision(saved[5])
        self.addCleanup(restore)

    def run_bench(self, *argv) -> dict:
        import fast8_bench

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'r.json'
            self.assertEqual(fast8_bench.main([*argv, '--out', str(out)]), 0)
            return json.loads(out.read_text(encoding='utf-8'))

    def test_slot(self):
        r = self.run_bench('slot', '--random-models', '--device', 'cpu', '--positions', '2', '--trials', '2',
                           '--batch', '4', '--value-batch', '2')
        self.assertEqual(r['evidence'], 'smoke')
        self.assertEqual(r['modes'], ['eager'])
        for key, rows, size in (('policy/eager', 4, 4), ('value/eager', 16, 2)):
            got = r['result'][key]
            self.assertEqual(got['batch_rows'], rows)
            self.assertEqual(got['comparisons'], {'run_to_run': 2, 'other_rows': 4, 'slot_position': 2 * size})
            self.assertTrue(got['gates']['run_to_run'])
        self.assertEqual(r['flags']['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
        self.assertEqual(r['environment']['device'], 'cpu')
        self.assertTrue(r['models']['random_models'])

    def test_slot_refuses_empty_or_unmeasurable_runs(self):
        import fast8_bench

        base = ['slot', '--random-models', '--device', 'cpu', '--out', '/dev/null']
        for extra in (['--positions', '0'], ['--trials', '0'], ['--batch', '1'], ['--value-batch', '1'],
                      ['--graphs']):
            with self.assertRaises(SystemExit, msg=extra):
                fast8_bench.main(base + extra)

    def test_throughput(self):
        r = self.run_bench('throughput', '--random-models', '--device', 'cpu', '--sizes', '1,4', '--iters', '2')
        self.assertEqual(r['evidence'], 'smoke')
        got = {(x['level'], x['head'], x['batch_rows'], x['mode']) for x in r['rows']}
        levels = ('compute', 'forward_transfer')
        want = {(lvl, h, b, 'eager') for lvl in levels for h in ('policy', 'value') for b in (1, 4)}
        want |= {('request', 'policy', b, 'eager') for b in (1, 4)}
        want |= {('request', 'value', 8 * b, 'eager') for b in (1, 4)}
        self.assertEqual(got, want)

    def test_ipc_thread_and_process_server(self):
        r = self.run_bench('ipc', '--threads', '1,3', '--requests', '20', '--smoke')
        self.assertEqual([(x['server'], x['requests']) for x in r['rows']],
                         [('thread', 20), ('thread', 60), ('process', 20), ('process', 60)])
        for row in r['rows']:  # warm-up and connection set-up are outside the timed part
            self.assertGreater(row['init_seconds'], 0)
            self.assertEqual(row['warmup_requests_per_thread'], 2)
        self.assertEqual(r['evidence'], 'smoke')

    def test_ipc_failed_thread_fails_the_bench(self):
        # seq 1 fails during the warm-up (before the barrier), seq 3 inside the timed part
        for first_bad in (1, 3):
            with self.subTest(first_bad=first_bad):
                self._ipc_fails(first_bad)

    def _ipc_fails(self, first_bad):
        import fast8_bench
        from infer import proxy

        real = proxy.Channel.request
        calls = {'n': 0}
        lock = __import__('threading').Lock()

        def flaky(self, kind, *payload):
            with lock:
                calls['n'] += 1
                fail = self.game_id == 'g1' and self.seq >= first_bad
            if fail:
                raise proxy.ServerLost('injected')
            return real(self, kind, *payload)

        proxy.Channel.request = flaky
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / 'r.json'
                with self.assertRaises(fast8_bench.BenchError):
                    fast8_bench.main(['ipc', '--threads', '2', '--requests', '3', '--server', 'thread',
                                      '--out', str(out)])
                self.assertFalse(out.exists())
        finally:
            proxy.Channel.request = real

    def test_models_required(self):
        import fast8_bench

        with self.assertRaises(SystemExit):
            fast8_bench.main(['slot', '--device', 'cpu', '--out', '/dev/null'])


if __name__ == '__main__':
    unittest.main()
