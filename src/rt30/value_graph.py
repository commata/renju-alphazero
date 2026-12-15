"""fast6g value graph (V9-LITEV-1; docs/h7r/v9/V9-LITEV-1-draft.md).

This first part holds only what the draft orders to be built first (section 7 step 3): ``read_environment``, the
read-only snapshot of everything the bit identity of a CUDA Graph value depends on (section 1 table). The gate
tool's ``env`` sub-command records it on the desktop so that the values can be pinned before any official gate
runs; later the gate workers and the production factory compare the same snapshot, taken right before the graph
capture, with the pinned one. Nothing here sets a flag or a variable: production settings stay as they are.

``GraphValueLeaf`` (the graph replay itself) is added in the implementation step that follows the pinning.
"""
from __future__ import annotations

import os
import re
import subprocess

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


def read_environment(torch, device: str = 'cuda') -> dict:
    """Section 1 table: hardware, versions, math-mode settings and the two variables, read, never set."""
    cuda = device.startswith('cuda')
    if cuda and not torch.cuda.is_available():
        raise RuntimeError('fast6g: CUDA was asked for but is not available')
    index = (torch.device(device).index or 0) if cuda else None
    return {
        'device': device,
        'gpu_name': torch.cuda.get_device_name(index) if cuda else None,
        'compute_capability': list(torch.cuda.get_device_capability(index)) if cuda else None,
        'driver': driver_version() if cuda else None,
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
