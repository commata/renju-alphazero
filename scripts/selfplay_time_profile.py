"""Where self-play time goes: a read-only profile of an h7c-format self-play JSONL (docs/h7r/v9/V9-POST-LEARN-PLAN.md).

Reads the per-move ``route`` and ``seconds`` that ``scripts/h7c_selfplay.play_game`` records (also the R3 S400 actor's
games) and reports, with no engine or model:

- move seconds by route (count, total, share, mean, p99), and the tree route's share;
- what stopping a game at its first proven win would have saved: the seconds of every ply from the first ply played
  on a proven-win route (``hybrid.h7c_targets.PROVEN_WIN_ROUTES``) to the end, and the same from the first ``own_vcf``
  ply only (a fours-only proof, the strictest rule);
- worker utilisation when the run's summary JSON is given: move seconds / (wall seconds x workers).

    python scripts/selfplay_time_profile.py runs/h7r/R3-S400-ACTOR-1/c1/selfplay.jsonl \\
        --summary docs/h7r/r3/R3-S400-ACTOR-1/c1/selfplay.json --workers 6 --output runs/profile/actor_c1.json

The JSONL stays under runs/ (self-play data); the output is a small JSON of totals only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from hybrid.h7c_targets import PROVEN_WIN_ROUTES  # noqa: E402

FORMAT = 'selfplay-time-profile-v1'
STRICT_ROUTES = frozenset({'own_vcf'})


def _p99(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))]


def _tail_seconds(plies: list[dict], routes: frozenset) -> tuple[float, int]:
    """Seconds and plies from the first ply on one of ``routes`` to the end of the game (0, 0 if none)."""
    for i, ply in enumerate(plies):
        if ply.get('route') in routes:
            tail = plies[i:]
            return sum(float(p.get('seconds', 0.0)) for p in tail), len(tail)
    return 0.0, 0


def profile(games: list[dict]) -> dict:
    by_route: dict[str, list[float]] = {}
    total = 0.0
    tails = {'proven_win': [0.0, 0, 0], 'own_vcf': [0.0, 0, 0]}  # seconds, plies, games
    lengths = []
    for game in games:
        plies = game.get('plies') or []
        lengths.append(len(plies))
        for ply in plies:
            sec = float(ply.get('seconds', 0.0))
            by_route.setdefault(str(ply.get('route')), []).append(sec)
            total += sec
        for name, routes in (('proven_win', PROVEN_WIN_ROUTES), ('own_vcf', STRICT_ROUTES)):
            sec, n = _tail_seconds(plies, routes)
            tails[name][0] += sec
            tails[name][1] += n
            tails[name][2] += 1 if n else 0
    moves = sum(lengths)
    routes = {
        route: {'moves': len(v), 'seconds': round(sum(v), 1),
                'share_seconds': round(sum(v) / total, 4) if total else 0.0,
                'share_moves': round(len(v) / moves, 4) if moves else 0.0,
                'mean': round(sum(v) / len(v), 4), 'p99': round(_p99(v), 4)}
        for route, v in sorted(by_route.items(), key=lambda kv: -sum(kv[1]))}
    return {
        'games': len(games), 'engine_moves': moves, 'move_seconds': round(total, 1),
        'mean_move_seconds': round(total / moves, 4) if moves else 0.0,
        'routes': routes,
        'adjudication': {
            name: {'games_with_proof': g, 'plies_after': n, 'seconds_after': round(s, 1),
                   'share_seconds': round(s / total, 4) if total else 0.0}
            for name, (s, n, g) in tails.items()},
    }


def load_games(path: Path) -> list[dict]:
    games = []
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # an incomplete last line of an interrupted run
            if row.get('truncated'):
                continue
            games.append(row)
    return games


def utilisation(result: dict, summary: dict, workers: int) -> dict:
    wall = float(summary['wall_seconds'])
    return {'wall_seconds': wall, 'workers': workers,
            'busy_fraction': round(result['move_seconds'] / (wall * workers), 4) if wall and workers else None}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('jsonl', type=Path)
    parser.add_argument('--summary', type=Path, help="the run's summary JSON (wall_seconds)")
    parser.add_argument('--workers', type=int, help='worker processes of the run (with --summary)')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    result = {'format': FORMAT, 'source': str(args.jsonl), **profile(load_games(args.jsonl))}
    if args.summary:
        summary = json.loads(args.summary.read_text(encoding='utf-8'))
        workers = args.workers or summary.get('workers')
        if workers:
            result['utilisation'] = utilisation(result, summary, int(workers))
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
