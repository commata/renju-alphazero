"""Is a file pinned? One check every coding agent runs before editing (AGENTS.md section 2.5).

A path is PINNED when any of these lists it:

- a frozen manifest ``tests/*.sha256`` (``<sha256>  <path>`` lines);
- an experiment contract: any JSON under ``docs/`` whose name contains ``contract`` and that lists
  ``{"path": ..., "sha256": ...}`` entries (its ``sources`` and other SHA tables);
- a SHA table in the engine / runtime modules (``FAST5_SOURCES``, ``ATTACK_SOURCES``, ... in ``src/analysis/*.py``:
  ``'<path>': '<sha256>'`` entries);
- the frozen-file rules of AGENTS.md (frozen engine files, ``src/rt30/native/*.c``, ``src/rt30/fast*.py``,
  the fast5 VCF core, ``src/analysis/tb_v3*.py``, ``src/analysis/canonical.py``).

Contracts of finished experiments count too: changing their sources breaks the re-verification of their records.
A PINNED file is edited only when the task file says so with the user's approval (an engine-version step or a
recorded contract re-approval).

    python scripts/agents_pinned.py scripts/v9_d_arena.py docs/agents/README.md
    python scripts/agents_pinned.py --changed feat/v9      # files changed since the merge base, plus the work tree

Exit status: 0 when every path is free, 1 when any is pinned, 2 on usage errors.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA = re.compile(r'^[0-9a-f]{64}$')
TABLE_ENTRY = re.compile(r"""['"]((?:src|scripts|tests|docs)/[^'"]+)['"]\s*:\s*['"]([0-9a-f]{64})['"]""")
RULE_PATTERNS = (
    ('src/analysis/tb_engine_v1.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/tb_engine_v2.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/tb_v2_value.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/vcf_tt_v1.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/mcts_v8.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/e3_arms.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/s3_vct2_v1.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/puct_v8.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/puct_value_v1.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/threats.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/hybrid/h6_value_leaf.py', 'frozen engine file (AGENTS.md 1)'),
    ('src/analysis/tb_v2_runtime.py', 'frozen runtime profile (AGENTS.md 1)'),
    ('src/rt30/native/*.c', 'locked by the frozen runtime (AGENTS.md 1)'),
    ('src/rt30/fast*.py', 'locked by the frozen runtime (AGENTS.md 1)'),
    ('src/rt30/vcfcore/*', 'fast5 VCF core (AGENTS.md 1)'),
    ('src/analysis/tb_v3*.py', 'TB-V3 / fast5 identity (AGENTS.md 1)'),
    ('src/analysis/tb_v2_value_e4*.py', 'H7-E4 candidates, frozen (AGENTS.md 1)'),
    ('src/analysis/v9_d1*.py', 'V9-D1 frozen engine version and identity (AGENTS.md 1)'),
    ('src/analysis/v9_relevance.py', 'V9-D1 frozen engine version (AGENTS.md 1)'),
    ('src/analysis/canonical.py', 'the canonical engine switch: user approval only (AGENTS.md 1)'),
    ('tests/*.sha256', 'frozen manifest (AGENTS.md 1)'),
)


def _rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _walk_entries(obj, out: list[str]) -> None:
    if isinstance(obj, dict):
        p, s = obj.get('path'), obj.get('sha256')
        if isinstance(p, str) and isinstance(s, str) and SHA.match(s):
            out.append(p)
        for v in obj.values():
            _walk_entries(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_entries(v, out)


def pin_index(root: Path = ROOT) -> dict[str, list[str]]:
    """{path: [where it is pinned]} from manifests, contracts and engine SHA tables."""
    root = Path(root)
    index: dict[str, list[str]] = {}

    def add(path: str, where: str) -> None:
        index.setdefault(path.lstrip('./'), []).append(where)

    for manifest in sorted((root / 'tests').glob('*.sha256')):
        for line in manifest.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if len(parts) == 2 and SHA.match(parts[0]):
                add(parts[1], _rel(manifest, root))
    for contract in sorted((root / 'docs').rglob('*contract*.json')):
        try:
            data = json.loads(contract.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        found: list[str] = []
        _walk_entries(data, found)
        for p in found:
            add(p, _rel(contract, root))
    for module in sorted((root / 'src' / 'analysis').glob('*.py')):
        text = module.read_text(encoding='utf-8')
        for m in TABLE_ENTRY.finditer(text):
            add(m.group(1), f'{_rel(module, root)} (SHA table)')
    return index


def check(paths: list[str], root: Path = ROOT, index: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """{path: reasons}; an empty list means free."""
    index = pin_index(root) if index is None else index
    result = {}
    for raw in paths:
        p = Path(raw)
        rel = _rel(p if p.is_absolute() else Path(root) / p, root)
        reasons = sorted(set(index.get(rel, [])))
        reasons += [why for pattern, why in RULE_PATTERNS if fnmatch.fnmatch(rel, pattern)]
        result[rel] = reasons
    return result


def changed_files(base: str, root: Path = ROOT) -> list[str]:
    def run(*cmd):
        return subprocess.run(['git', *cmd], cwd=root, check=True, capture_output=True, text=True).stdout.split()
    merge_base = run('merge-base', base, 'HEAD')[0]
    names = set(run('diff', '--name-only', merge_base)) | set(run('ls-files', '--others', '--exclude-standard'))
    return sorted(names)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('paths', nargs='*')
    parser.add_argument('--changed', metavar='BASE', help='check the files changed since the merge base with BASE')
    args = parser.parse_args(argv)
    paths = list(args.paths) + (changed_files(args.changed) if args.changed else [])
    if not paths:
        parser.print_usage()
        return 2
    result = check(paths)
    for path, reasons in result.items():
        if reasons:
            print(f'PINNED  {path}', flush=True)
            for why in reasons:
                print(f'        - {why}', flush=True)
        else:
            print(f'free    {path}', flush=True)
    return 1 if any(result.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
