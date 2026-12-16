"""fast6g value graph (V9-LITEV-1; docs/h7r/v9/V9-LITEV-1-draft.md, sections 1 and 2.1).

``GraphValueLeaf`` is the frozen ``hybrid.h6_value_leaf.ValueLeaf`` with one change: after loading, its ``_fn`` (the
D4 average of the value network: eight symmetries, the network and the mean) is captured once as a CUDA Graph on a
static [1, 6, 15, 15] input buffer and ``_fn`` is replaced by the replay. ``__call__`` (the position cache, its limit,
``calls`` / ``cache_hits`` and the ``float`` it returns) is the frozen one, untouched. No torch flag is set: the
capture runs on the production defaults, and the environment that the bit identity depends on (section 1 table:
``read_environment``) must equal ``PINNED_ENVIRONMENT`` right before the capture, or the leaf is not built.

``shadow=True`` (gate G0 only): every replay is also computed eagerly by the frozen function on the same input, the
two outputs are checked (shape [1], float32, finite, in [-1, 1]) and compared bit for bit, and the leaf returns the
eager value (so the search is fast6's). The graph side is the production replay itself; a failing replay raises, it
never falls back to eager. The production entry refuses a shadow leaf.

``PINNED_ENVIRONMENT`` was read on the desktop by ``scripts/fast6g_gate.py env`` (2026-12-15) and pinned in the
draft (section 3) before any official gate ran. This file is in the fast6g runtime hash, so the pin cannot change
without a new runtime identity.
"""
from __future__ import annotations

import os
import re
import subprocess

from hybrid.h6_value_leaf import ValueLeaf

ENV_VARS = ('CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE')
NVIDIA_SMI = ('nvidia-smi', '/usr/lib/wsl/lib/nvidia-smi')   # WSL puts it outside PATH on some installs


DRIVER_RE = re.compile(r'\d+(?:\.\d+)+')   # e.g. 591.44 or 535.104.05


def is_driver_version(value) -> bool:
    """True only for a numeric dotted version; nvidia-smi also prints 'N/A', '[Not Supported]' or error text."""
    return isinstance(value, str) and DRIVER_RE.fullmatch(value) is not None


def driver_version() -> str | None:
    """The NVIDIA driver version from ``nvidia-smi``, or ``None`` when no tool gives a valid one.

    Each path in ``NVIDIA_SMI`` is tried in turn; an answer that is not a dotted numeric version (on any GPU line)
    counts as no answer, so the next path is tried. Several GPUs must report the same version.
    """
    for exe in NVIDIA_SMI:
        try:
            out = subprocess.run([exe, '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True,
                                 text=True, timeout=30, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        if lines and all(is_driver_version(v) for v in lines) and len(set(lines)) == 1:
            return lines[0]
    return None


def read_environment(torch, device: str = 'cuda', driver: str | None = None) -> dict:
    """Section 1 table: hardware, versions, math-mode settings and the two variables, read, never set. ``driver``:
    the version this process already read (a loaded driver does not change under a running process), so a check
    before each agent does not start ``nvidia-smi`` again."""
    cuda = device.startswith('cuda')
    if cuda and not torch.cuda.is_available():
        raise RuntimeError('fast6g: CUDA was asked for but is not available')
    index = (torch.device(device).index or 0) if cuda else None
    return {
        'device': device,
        'gpu_name': torch.cuda.get_device_name(index) if cuda else None,
        'compute_capability': list(torch.cuda.get_device_capability(index)) if cuda else None,
        'driver': (driver if driver is not None else driver_version()) if cuda else None,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version() if cuda else None,
        'cudnn.allow_tf32': torch.backends.cudnn.allow_tf32,
        'matmul.allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'cudnn.benchmark': torch.backends.cudnn.benchmark,
        'cudnn.deterministic': torch.backends.cudnn.deterministic,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'env': {name: os.environ.get(name) for name in ENV_VARS},
    }


def environment_mismatches(pinned: dict, current: dict) -> list[str]:
    """Keys whose values differ (a key missing on either side counts): empty means the environment matches."""
    keys = sorted(set(pinned) | set(current))
    return [k for k in keys if k not in pinned or k not in current or pinned[k] != current[k]]


# Read on the desktop (RTX 5070) with ``fast6g_gate.py env`` at 2d8a5b6 on 2026-12-15; draft section 3.
PINNED_ENVIRONMENT = {
    'device': 'cuda',
    'gpu_name': 'NVIDIA GeForce RTX 5070',
    'compute_capability': [12, 0],
    'driver': '621.24',
    'torch': '2.14.0+cu130',
    'cuda': '13.0',
    'cudnn': 92400,
    'cudnn.allow_tf32': True,
    'matmul.allow_tf32': False,
    'float32_matmul_precision': 'highest',
    'cudnn.benchmark': False,
    'cudnn.deterministic': False,
    'deterministic_algorithms': False,
    'env': {'CUBLAS_WORKSPACE_CONFIG': None, 'NVIDIA_TF32_OVERRIDE': None},
}
WARMUP = 3   # eager runs on a side stream before the capture (draft section 2.1)


def check_environment(torch, device: str = 'cuda', pinned: dict | None = None, driver: str | None = None) -> dict:
    """The environment read now (``read_environment``); RuntimeError unless it equals the pinned one."""
    pinned = PINNED_ENVIRONMENT if pinned is None else pinned
    env = read_environment(torch, device, driver)
    bad = environment_mismatches(pinned, env)
    if bad:
        raise RuntimeError('fast6g: the environment is not the pinned one: '
                           + ', '.join(f'{k}={env.get(k)!r} (pinned {pinned.get(k)!r})' for k in bad))
    return env


def bits_equal(torch, a, b) -> bool:
    """Same dtype, shape and float32 bit patterns (so -0.0 differs from +0.0 and a NaN only from itself)."""
    return (a.dtype == b.dtype == torch.float32 and tuple(a.shape) == tuple(b.shape)
            and torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))


def valid_value(torch, v) -> bool:
    """One finite float32 in [-1, 1] (shape [1]), as ``ValueLeaf`` returns per position."""
    return (v.dtype == torch.float32 and tuple(v.shape) == (1,) and bool(torch.isfinite(v).all())
            and -1.0 <= float(v[0]) <= 1.0)


class GraphValueLeaf(ValueLeaf):
    """``ValueLeaf`` whose ``_fn`` replays a CUDA Graph of the frozen ``_fn`` (the module doc)."""

    def __init__(self, checkpoint, *, device: str = 'cuda', threads: int | None = 1, expected_sha256=None,
                 shadow: bool = False, pinned: dict | None = None):
        import torch

        if not str(device).startswith('cuda'):
            raise ValueError(f'GraphValueLeaf runs on CUDA only, not {device!r}')
        kwargs = {} if expected_sha256 is None else {'expected_sha256': expected_sha256}
        super().__init__(checkpoint, device=device, threads=threads, **kwargs)
        self.environment = check_environment(torch, device, pinned)   # right before the capture
        self.shadow = bool(shadow)
        self._eager = self._fn
        self._static_in = torch.zeros((1, 6, 15, 15), dtype=torch.float32, device=device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(WARMUP):
                self._eager(self._static_in)
        torch.cuda.current_stream().wait_stream(stream)
        self._graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self._graph):
            self._static_out = self._eager(self._static_in)
        torch.cuda.synchronize()
        self.graph_replays = 0
        self.shadow_comparisons = 0
        self.shadow_mismatches = 0
        self.shadow_invalid = 0
        self.shadow_max_abs_diff = 0.0
        self.shadow_examples: list = []
        self._fn = self._shadow_fn if self.shadow else self.replay

    def replay(self, planes):
        """The production ``_fn``: copy the input into the static buffer, replay, return a copy of the output."""
        if tuple(planes.shape) != tuple(self._static_in.shape) or planes.dtype != self._static_in.dtype:
            raise ValueError(f'GraphValueLeaf: input {tuple(planes.shape)} {planes.dtype}, the graph takes '
                             f'{tuple(self._static_in.shape)} {self._static_in.dtype}')
        self._static_in.copy_(planes)
        self._graph.replay()
        self.graph_replays += 1
        return self._static_out.clone()

    def _shadow_fn(self, planes):
        import torch

        graph = self.replay(planes)
        eager = self._eager(planes)
        self.shadow_comparisons += 1
        if not (valid_value(torch, graph) and valid_value(torch, eager)):
            self.shadow_invalid += 1
            self._example('invalid', graph, eager)
        elif not bits_equal(torch, graph, eager):
            self.shadow_mismatches += 1
            self.shadow_max_abs_diff = max(self.shadow_max_abs_diff, abs(float(graph[0]) - float(eager[0])))
            self._example('mismatch', graph, eager)
        return eager

    def _example(self, kind, graph, eager) -> None:
        if len(self.shadow_examples) < 20:
            self.shadow_examples.append({'kind': kind, 'graph': graph.detach().cpu().tolist(),
                                         'eager': eager.detach().cpu().tolist()})

    def counters(self) -> dict:
        return {'calls': self.calls, 'cache_hits': self.cache_hits, 'graph_replays': self.graph_replays,
                'shadow_comparisons': self.shadow_comparisons, 'shadow_mismatches': self.shadow_mismatches,
                'shadow_invalid': self.shadow_invalid, 'shadow_max_abs_diff': self.shadow_max_abs_diff}

    def describe(self) -> dict:
        return {**super().describe(), 'graph': True, 'shadow': self.shadow, 'environment': self.environment}
