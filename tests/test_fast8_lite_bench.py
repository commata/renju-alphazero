"""CPU smoke tests of scripts/fast8_lite_bench.py (T-015): the code paths run and the checks refuse bad runs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:  # the torch-free CI job: the bench runs real (tiny) models
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, 'requires torch')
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
        self.assertEqual(set(r['latency']), {'policy_cpu_today', 'policy_gpu_lite', 'policy_gpu_fp32_lite',
                                             'policy_logits_only', 'value_eager_today', 'value_graph_lite'})
        self.assertEqual(r['policy']['tf32_off']['gpu_graph_vs_gpu_eager_identical'], 6)
        self.assertFalse(r['environment']['flags']['cudnn.deterministic'])
        self.assertIn('float32_matmul_precision', r['environment']['flags'])
        self.assertIn('NVIDIA_TF32_OVERRIDE', r['environment'])
        self.assertIsNone(r['tf32_guard'])   # CPU: no graphs, nothing captured with TF32 off

    def test_contention_smoke(self):
        r = self.run_bench('contention', '--random-models', '--device', 'cpu', '--procs', '1,2', '--calls', '20')
        self.assertEqual([row['procs'] for row in r['rows']], [1, 2])
        for row in r['rows']:
            self.assertTrue(row['phases_separated'])
            self.assertEqual(row['workers']['threads'], 1)
            self.assertIn('CUBLAS_WORKSPACE_CONFIG', row['workers'])
            self.assertEqual(set(row['speedup_per_call']), {'lite_v', 'lite_vp', 'lite_vp_fp32'})
            for phase in ('today', 'lite_v', 'lite_vp', 'lite_vp_fp32'):
                self.assertEqual(row[phase]['policy']['n'] + row[phase]['value']['n'], 20 * row['procs'])
        self.assertIn('interpretation', r)

    def test_slow_worker_keeps_phases_apart(self):
        # worker 0 is held 0.5 s at the end of 'today'; nobody may start the lite warm-up before it is done
        r = self.run_bench('contention', '--random-models', '--device', 'cpu', '--procs', '2', '--calls', '10',
                           '--test-delay', '0.5')
        row = r['rows'][0]
        self.assertTrue(row['phases_separated'])
        self.assertGreaterEqual(row['today']['span_s'], 0.5)

    def _equiv_with(self, **patches):
        import fast8_lite_bench

        saved = {name: getattr(fast8_lite_bench.Models, name) for name in patches}
        try:
            for name, factory in patches.items():
                setattr(fast8_lite_bench.Models, name, factory(saved[name]))
            return self.run_bench('equiv', '--random-models', '--device', 'cpu', '--positions', '4', '--calls', '2')
        finally:
            for name, fn in saved.items():
                setattr(fast8_lite_bench.Models, name, fn)

    def test_nan_on_both_paths_is_not_identical(self):
        import fast8_lite_bench
        import torch

        nan = lambda real: lambda self, planes: torch.full((1,), float('nan'))  # noqa: E731
        with self.assertRaises(fast8_lite_bench.BenchError):
            self._equiv_with(value_eager=nan, value_graph=nan)

    def test_invalid_policy_fails(self):
        import fast8_lite_bench

        def uniform(real):
            return lambda self, planes, mask, graph=True: real(self, planes, mask, graph) * 0 + 1 / mask.numel()
        with self.assertRaises(fast8_lite_bench.BenchError):   # mass on illegal moves
            self._equiv_with(policy_gpu=uniform)

    def test_nan_only_in_timed_equiv_calls_fails(self):
        import fast8_lite_bench
        import torch

        calls = {'n': 0}

        def late_nan(real):
            def fn(self, planes):
                calls['n'] += 1   # 8 comparison calls (4 positions x 2) and 10 warm-up calls stay valid
                return real(self, planes) if calls['n'] <= 18 else torch.full((1,), float('nan'))
            return fn
        with self.assertRaises(fast8_lite_bench.BenchError):
            self._equiv_with(value_graph=late_nan)

    def test_nan_only_in_timed_contention_calls_fails(self):
        import fast8_lite_bench

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'r.json'
            with self.assertRaises(fast8_lite_bench.BenchError):
                fast8_lite_bench.main(['contention', '--random-models', '--device', 'cpu', '--procs', '1',
                                       '--calls', '20', '--test-nan-after', '2', '--out', str(out)])
            self.assertFalse(out.exists())

    def test_rounds_must_share_models(self):
        import fast8_lite_bench

        real = fast8_lite_bench.contention_round

        def fake(procs, conf):
            return {'procs': procs, 'workers': {'record': {'value_checkpoint_sha256': str(procs)}}}
        fast8_lite_bench.contention_round = fake
        try:
            with self.assertRaises(fast8_lite_bench.BenchError):
                fast8_lite_bench.main(['contention', '--random-models', '--device', 'cpu', '--procs', '1,2',
                                       '--out', '/dev/null'])
        finally:
            fast8_lite_bench.contention_round = real

    def test_fp32_block_restores_flags_and_precision(self):
        import fast8_lite_bench
        import torch

        m = fast8_lite_bench.Models(torch, random_models=True, device='cpu')
        saved = torch.get_float32_matmul_precision()
        try:
            for precision in ('highest', 'high', 'medium'):
                torch.set_float32_matmul_precision(precision)
                before = fast8_lite_bench.flags(torch)
                with m._fp32():
                    self.assertFalse(torch.backends.cudnn.allow_tf32)
                    self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                self.assertEqual(fast8_lite_bench.flags(torch), before, precision)
            bench = torch.backends.cudnn.benchmark
            try:
                with self.assertRaises(fast8_lite_bench.BenchError):   # a flag changed inside is not restored
                    with m._fp32():
                        torch.backends.cudnn.benchmark = not bench
            finally:
                torch.backends.cudnn.benchmark = bench
        finally:
            torch.set_float32_matmul_precision(saved)

    def test_run_to_run_mismatch_clears_all_identical(self):
        calls = {'n': 0}

        def flaky(real):
            def fn(self, planes):
                calls['n'] += 1
                v = real(self, planes)
                return v if calls['n'] % 2 else (v * 0.5)   # every repeat differs, still a valid value
            return fn
        r = self._equiv_with(value_graph=flaky)
        self.assertEqual(r['value']['graph_vs_eager_identical'], 4)
        self.assertEqual(r['value']['run_to_run_identical'], 0)
        self.assertFalse(r['value']['all_identical'])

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
