"""CPU smoke tests of scripts/fast8_lite_bench.py (T-015): the code paths run and the checks refuse bad runs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]


class LiteBenchTest(unittest.TestCase):
    def run_bench(self, *argv):
        import fast8_lite_bench

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'r.json'
            self.assertEqual(fast8_lite_bench.main([*argv, '--out', str(out)]), 0)
            return json.loads(out.read_text())

    def test_equiv_smoke(self):
        r = self.run_bench('equiv', '--random-models', '--device', 'cpu', '--positions', '6', '--calls', '5')
        self.assertEqual(r['evidence'], 'smoke')
        self.assertFalse(r['graphs'])
        # on the CPU the "graph" path is the eager path: everything must agree bit for bit
        self.assertTrue(r['value']['all_identical'])
        self.assertEqual(r['value']['run_to_run_identical'], 6)
        self.assertEqual(r['policy']['gpu_graph_vs_gpu_eager_identical'], 6)
        self.assertEqual(r['policy']['argmax_changes_vs_cpu'], 0)
        self.assertEqual(set(r['latency']), {'policy_cpu_today', 'policy_gpu_lite', 'value_eager_today',
                                             'value_graph_lite'})
        self.assertFalse(r['environment']['flags']['cudnn.deterministic'])

    def test_contention_smoke(self):
        r = self.run_bench('contention', '--random-models', '--device', 'cpu', '--procs', '1,2', '--calls', '20')
        self.assertEqual([row['procs'] for row in r['rows']], [1, 2])
        for row in r['rows']:
            for phase in ('today', 'lite'):
                self.assertEqual(row[phase]['policy']['n'] + row[phase]['value']['n'], 20 * row['procs'])

    def test_refusals(self):
        import fast8_lite_bench

        for argv in (['equiv', '--device', 'cpu'], ['equiv', '--random-models', '--positions', '0'],
                     ['contention', '--random-models', '--procs', '0']):
            with self.assertRaises(SystemExit, msg=argv):
                fast8_lite_bench.main([*argv, '--out', '/dev/null'])

    def test_failed_worker_fails_the_bench(self):
        import fast8_lite_bench

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'r.json'
            with self.assertRaises(fast8_lite_bench.BenchError):
                fast8_lite_bench.main(['contention', '--policy', '/nonexistent.pt', '--value', '/nonexistent.pt',
                                       '--device', 'cpu', '--procs', '2', '--calls', '5', '--out', str(out)])
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
