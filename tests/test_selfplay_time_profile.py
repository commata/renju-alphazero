import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import selfplay_time_profile as stp  # noqa: E402


def _game(routes_seconds, truncated=False):
    return {'truncated': truncated,
            'plies': [{'route': r, 'seconds': s} for r, s in routes_seconds]}


def test_routes_and_adjudication():
    games = [
        _game([('tree', 3.0), ('tree', 2.0), ('stage4', 1.0), ('own_vct', 0.5), ('stage2', 0.2),
               ('own_vcf', 0.1), ('stage2', 0.1), ('stage1', 0.1)]),
        _game([('tree', 4.0), ('stage2', 0.5)]),
    ]
    r = stp.profile(games)
    assert r['games'] == 2 and r['engine_moves'] == 10
    assert r['move_seconds'] == 11.5
    assert r['routes']['tree']['seconds'] == 9.0 and r['routes']['tree']['moves'] == 3
    assert next(iter(r['routes'])) == 'tree'
    pw = r['adjudication']['proven_win']
    assert pw['games_with_proof'] == 1 and pw['plies_after'] == 5
    assert abs(pw['seconds_after'] - 1.0) < 1e-9
    vcf = r['adjudication']['own_vcf']
    assert vcf['plies_after'] == 3 and abs(vcf['seconds_after'] - 0.3) < 1e-9


def test_cli_skips_truncated_and_bad_lines(tmp_path, capsys):
    path = tmp_path / 'sp.jsonl'
    rows = [json.dumps(_game([('tree', 2.0)])), json.dumps(_game([('tree', 9.0)], truncated=True)), '{"broken']
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    summary = tmp_path / 'sp.json'
    summary.write_text(json.dumps({'wall_seconds': 1.0, 'workers': 4}), encoding='utf-8')
    out = tmp_path / 'out' / 'p.json'
    assert stp.main([str(path), '--summary', str(summary), '--output', str(out)]) == 0
    result = json.loads(out.read_text(encoding='utf-8'))
    assert result['games'] == 1 and result['move_seconds'] == 2.0
    assert result['utilisation'] == {'wall_seconds': 1.0, 'workers': 4, 'busy_fraction': 0.5}
    assert '"format": "selfplay-time-profile-v1"' in capsys.readouterr().out
