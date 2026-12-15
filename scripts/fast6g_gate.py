"""V9-LITEV-1 gate tool (docs/h7r/v9/V9-LITEV-1-draft.md). Run only on an idle desktop (AGENTS.md 2.2).

This first version has only the sub-command the draft orders to be built first (section 7 step 3):

    env     read the section 1 environment in a fresh process, exactly as the gate workers will see it before the
            graph capture (nothing imported that sets a flag), and write it as JSON. Claude copies the values into
            the draft's section 3 as the pinned environment before any official gate runs. A missing driver
            version on CUDA, or a CPU device without ``--allow-cpu`` (tests), is refused: no file is written.

G0 / G1 / G2 are added in the implementation step, after the pinning.

    python -u scripts/fast6g_gate.py env --out runs/agents/claude/litev/env.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))


def git_state() -> dict:
    def run(*cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {'commit': run('git', 'rev-parse', 'HEAD'), 'dirty': bool(run('git', 'status', '--porcelain'))}
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'dirty': None}


def cmd_env(args) -> dict:
    import torch

    from rt30.value_graph import is_driver_version, read_environment

    env = read_environment(torch, args.device)
    if args.device.startswith('cuda'):
        if not is_driver_version(env['driver']):
            raise SystemExit(f"fast6g env: no valid NVIDIA driver version from nvidia-smi (got {env['driver']!r})")
    elif not args.allow_cpu:
        raise SystemExit('fast6g env: the pinned environment is a CUDA one; --allow-cpu is for tests only')
    return {'format': 'fast6g-env-v1', 'purpose': 'V9-LITEV-1 section 3 pinned environment (read only)',
            'evidence': 'desktop' if args.device.startswith('cuda') else 'smoke', 'environment': env,
            'python': sys.version.split()[0], 'git': git_state()}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    env = sub.add_parser('env')
    env.add_argument('--device', default='cuda')
    env.add_argument('--allow-cpu', action='store_true', help=argparse.SUPPRESS)
    env.add_argument('--out', required=True)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    report = {'env': cmd_env}[args.cmd](args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(report['environment'], sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
