import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import agents_pinned as ap  # noqa: E402

SHA = 'a' * 64


def _tree(tmp: Path) -> Path:
    (tmp / 'tests').mkdir()
    (tmp / 'tests' / 'x_frozen.sha256').write_text(f'# header\n{SHA}  src/pkg/locked.py\n', encoding='utf-8')
    (tmp / 'docs' / 'exp').mkdir(parents=True)
    (tmp / 'docs' / 'exp' / 'arena-contract.json').write_text(
        json.dumps({'sources': [{'path': 'scripts/tool.py', 'sha256': SHA}], 'basis': {'d': {'path': 'docs/a.md',
                                                                                          'sha256': SHA}}}),
        encoding='utf-8')
    (tmp / 'docs' / 'exp' / 'notes.json').write_text(json.dumps({'path': 'scripts/free.py', 'sha256': SHA}),
                                                     encoding='utf-8')
    (tmp / 'src' / 'analysis').mkdir(parents=True)
    (tmp / 'src' / 'analysis' / 'eng.py').write_text(f"SOURCES = {{\n    'src/pkg/table.py': '{SHA}',\n}}\n",
                                                     encoding='utf-8')
    return tmp


def test_index_and_check(tmp_path):
    root = _tree(tmp_path)
    r = ap.check(['src/pkg/locked.py', 'scripts/tool.py', 'docs/a.md', 'src/pkg/table.py', 'scripts/free.py',
                  'src/rt30/fast5.py', 'src/analysis/mcts_v8.py', 'docs/agents/README.md'], root=root)
    assert r['src/pkg/locked.py'] == ['tests/x_frozen.sha256']
    assert r['scripts/tool.py'] == ['docs/exp/arena-contract.json']
    assert r['docs/a.md'] == ['docs/exp/arena-contract.json']
    assert r['src/pkg/table.py'] == ['src/analysis/eng.py (SHA table)']
    assert r['scripts/free.py'] == []  # not a contract file
    assert r['src/rt30/fast5.py'] and r['src/analysis/mcts_v8.py']
    assert r['docs/agents/README.md'] == []


def test_repository_pins_known_files():
    r = ap.check(['scripts/v9_d_arena.py', 'src/rt30/vcfcore/vcf_core.c', 'docs/agents/README.md'])
    assert any('V9-D-ARENA-1' in w for w in r['scripts/v9_d_arena.py'])
    assert r['src/rt30/vcfcore/vcf_core.c']
    assert r['docs/agents/README.md'] == []


def test_cli_exit_codes(capsys):
    assert ap.main(['docs/agents/README.md']) == 0
    assert ap.main(['scripts/v9_d_arena.py']) == 1
    assert 'PINNED  scripts/v9_d_arena.py' in capsys.readouterr().out
    assert ap.main([]) == 2
