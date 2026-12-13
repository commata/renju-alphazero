"""T-014: smoke tests of the fast8 pre-benchmarks on the CPU with random-weight models (no GPU, no files)."""
from __future__ import annotations

import json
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


@unittest.skipIf(torch is None, 'needs torch')
class BenchSmokeTest(unittest.TestCase):
    def run_bench(self, *argv) -> dict:
        import fast8_bench

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'r.json'
            self.assertEqual(fast8_bench.main([*argv, '--out', str(out)]), 0)
            return json.loads(out.read_text(encoding='utf-8'))

    def test_slot(self):
        r = self.run_bench('slot', '--random-models', '--device', 'cpu', '--positions', '2', '--trials', '2',
                           '--batch', '4', '--value-batch', '2')
        for kind, rows in (('policy', 4), ('value', 16)):
            got = r['result'][kind]
            self.assertEqual(got['batch_rows'], rows)
            self.assertEqual(set(got['gates']), {'run_to_run', 'other_rows', 'slot_position'})
            self.assertTrue(got['gates']['run_to_run'])
        self.assertEqual(r['flags']['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
        self.assertEqual(r['environment']['device'], 'cpu')
        self.assertTrue(r['models']['random_models'])

    def test_throughput(self):
        r = self.run_bench('throughput', '--random-models', '--device', 'cpu', '--sizes', '1,4', '--iters', '2')
        self.assertEqual({(x['head'], x['batch_rows'], x['mode']) for x in r['rows']},
                         {(h, b, 'eager') for h in ('policy', 'value') for b in (1, 4)})

    def test_ipc(self):
        r = self.run_bench('ipc', '--threads', '1,3', '--requests', '20')
        self.assertEqual([x['requests'] for x in r['rows']], [20, 60])

    def test_models_required(self):
        import fast8_bench

        with self.assertRaises(SystemExit):
            fast8_bench.main(['slot', '--device', 'cpu', '--out', '/dev/null'])


if __name__ == '__main__':
    unittest.main()
