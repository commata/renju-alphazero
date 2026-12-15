"""CPU tests of the V9-LITEV-1 environment reader and the gate tool's ``env`` sub-command (T-016)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]

KEYS = {'device', 'gpu_name', 'compute_capability', 'driver', 'torch', 'cuda', 'cudnn', 'cudnn.allow_tf32',
        'matmul.allow_tf32', 'float32_matmul_precision', 'cudnn.benchmark', 'cudnn.deterministic',
        'deterministic_algorithms', 'env'}


class EnvironmentTest(unittest.TestCase):
    def test_reads_every_section_1_value_and_sets_nothing(self):
        import torch

        from rt30.value_graph import read_environment

        before = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32,
                  torch.get_float32_matmul_precision(), torch.backends.cudnn.benchmark,
                  torch.backends.cudnn.deterministic, torch.are_deterministic_algorithms_enabled(), dict(os.environ))
        with mock.patch.dict(os.environ, {'NVIDIA_TF32_OVERRIDE': '0'}):
            env = read_environment(torch, 'cpu')
            self.assertEqual(env['env'], {'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                                          'NVIDIA_TF32_OVERRIDE': '0'})
        self.assertEqual(set(env), KEYS)
        self.assertIsNone(env['gpu_name'])
        after = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32,
                 torch.get_float32_matmul_precision(), torch.backends.cudnn.benchmark,
                 torch.backends.cudnn.deterministic, torch.are_deterministic_algorithms_enabled(), dict(os.environ))
        self.assertEqual(before, after)

    def test_cuda_requested_without_cuda_fails(self):
        import torch

        from rt30.value_graph import read_environment

        if torch.cuda.is_available():
            self.skipTest('CUDA present')
        with self.assertRaises(RuntimeError):
            read_environment(torch, 'cuda')

    def test_mismatches(self):
        from rt30.value_graph import environment_mismatches

        pinned = {'torch': '2.14.0', 'cudnn.allow_tf32': True, 'env': {'NVIDIA_TF32_OVERRIDE': None}}
        self.assertEqual(environment_mismatches(pinned, dict(pinned)), [])
        self.assertEqual(environment_mismatches(pinned, {**pinned, 'cudnn.allow_tf32': False}), ['cudnn.allow_tf32'])
        self.assertEqual(environment_mismatches(pinned, {**pinned, 'env': {'NVIDIA_TF32_OVERRIDE': '0'}}), ['env'])
        partial = {k: v for k, v in pinned.items() if k != 'torch'}
        self.assertEqual(environment_mismatches(pinned, partial), ['torch'])

    def test_driver_version_without_nvidia_smi(self):
        from rt30 import value_graph

        with mock.patch.object(value_graph.subprocess, 'run', side_effect=OSError):
            self.assertIsNone(value_graph.driver_version())


class EnvCommandTest(unittest.TestCase):
    def test_cpu_smoke(self):
        import fast6g_gate

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'env.json'
            self.assertEqual(fast6g_gate.main(['env', '--device', 'cpu', '--allow-cpu', '--out', str(out)]), 0)
            r = json.loads(out.read_text())
        self.assertEqual(r['format'], 'fast6g-env-v1')
        self.assertEqual(r['evidence'], 'smoke')
        self.assertEqual(set(r['environment']), KEYS)

    def test_cpu_refused_without_flag(self):
        import fast6g_gate

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'env.json'
            with self.assertRaises(SystemExit):
                fast6g_gate.main(['env', '--device', 'cpu', '--out', str(out)])
            self.assertFalse(out.exists())

    def test_cuda_without_driver_refused(self):
        import fast6g_gate

        fake = {k: None for k in KEYS} | {'device': 'cuda', 'driver': None}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('rt30.value_graph.read_environment', return_value=fake):
            out = Path(tmp) / 'env.json'
            with self.assertRaises(SystemExit):
                fast6g_gate.main(['env', '--device', 'cuda', '--out', str(out)])
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
