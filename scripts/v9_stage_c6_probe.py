"""V9-OBSERVE-1 follow-up (descriptive, not a contract stage): what would a depth-2 check on the stage route rescue?

The observation put 53 of the 57 S400-A C6 mistakes on stage4 / stage5. In every one, the stage VCT1 check said SAFE
and the truth refutation was WIN_VCT2_ONLY. E3-S (a stage VCT2 check, docs/mcts-v8-teacher.md §12.33) was rejected
because its vetoes came where the stage defense set held no saving move. This probe asks the question that decides
the candidate-D contract: at each stage-route critical mistake m (S400-A and S50-A),

  1. tier: is a truth-safe alternative in V8-A's forced defenses, in the widened root (E3-S's fallback), or outside
     both (``e3_arms.stage_defense_order``, v7 move = the first move V8-A checked);
  2. detection: at which selective depth-2 budget (``e3_arms.selective_status``) is m proven lost:
     L1 = STAGE_VCT2_BUDGET (E3-A, 50k), L2 = 500k, L3 = 2M;
  3. rescue: with E3-S's replacement rule at the first budget that proves m lost (walk the defense order, skip m,
     V8-A UNSAFE moves and moves lost at once, play the first move not proven lost), is the move played one of the
     truth-safe alternatives.

Reads the observe / replay JSONL and samples under runs/h7r/V9-OBSERVE-1/ (desktop only), imports frozen modules only
and writes ``runs/h7r/V9-OBSERVE-1/stage_c6_probe.json`` (never committed: aggregate is printed). CPU, fast5 runtime.

    python scripts/v9_stage_c6_probe.py --workers 8
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

RUNS = ROOT / 'runs/h7r/V9-OBSERVE-1'
LADDER = (
    ('L1', None),  # e3_arms.STAGE_VCT2_BUDGET (filled in the worker)
    ('L2', {'node_limit': 20_000, 'call_limit': 100_000, 'node_budget': 500_000}),
    ('L3', {'node_limit': 100_000, 'call_limit': 100_000, 'node_budget': 2_000_000}),
)


def load_tasks(runs: Path) -> list[dict]:
    samples = json.loads((runs / 'samples.json').read_text(encoding='utf-8'))['bundles']
    items = {it['game_key']: it for b in ('S400-A', 'S50-A') for it in samples[b]}
    cms = {}
    for name in ('observe-S400.jsonl', 'observe-S50.jsonl'):
        for line in (runs / name).read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if (r.get('classification') == 'CRITICAL_MISTAKE' and r['bundle'] in ('S400-A', 'S50-A')
                    and r['route'].startswith('stage')):
                cms[r['game_key']] = r
    tasks = []
    for line in (runs / 'replay.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rep = json.loads(line)
        r = cms.get(rep['game_key'])
        if r is None:
            continue
        ply = int(r['first_loss']['ply'])
        entry = rep['plies'][str(ply)]
        if not entry.get('matched'):
            raise SystemExit(f"{r['game_key']}: m at ply {ply} is not reproduced")
        tasks.append({
            'game_key': r['game_key'], 'bundle': r['bundle'], 'route': r['route'],
            'cause': 'C6' if 'C6' in r['categories'] else ('C4-stage' if 'C4-stage' in r['categories'] else 'other'),
            'moves': items[r['game_key']]['moves'], 'ply': ply,
            'safe_alternatives': r['first_loss']['safe_alternatives'],
            'v8_vct_checked': entry['diagnostics']['v8_vct_checked'],
        })
    missing = set(cms) - {t['game_key'] for t in tasks}
    if missing:
        raise SystemExit(f'{len(missing)} critical mistakes have no replay row')
    return sorted(tasks, key=lambda t: t['game_key'])


def probe(task: dict, *, fast5: bool = True, ladder=LADDER) -> dict:
    from renju import Game
    from analysis.e3_arms import STAGE_VCT2_BUDGET, selective_status, stage_defense_order
    from analysis.mcts_v8 import _not_immediately_lost
    from analysis.s3_vct2_v1 import S3_VCT2_V1
    from analysis.threats import UNSAFE

    if fast5:
        import h7r_budget2 as b2
        b2.install_and_verify_fast5()
    ladder = [(n, b or STAGE_VCT2_BUDGET) for n, b in ladder]
    moves = [tuple(m) for m in task['moves']]
    ply = task['ply']
    game = Game()
    for mv in moves[:ply - 1]:
        game.play(*mv)
    m = moves[ply - 1]
    checked = {tuple(mv): st for mv, st in task['v8_vct_checked']}
    v7 = tuple(task['v8_vct_checked'][0][0]) if task['v8_vct_checked'] else m
    alts = {tuple(a) for a in task['safe_alternatives']}
    out = {'game_key': task['game_key'], 'bundle': task['bundle'], 'route': task['route'], 'cause': task['cause'],
           'n_safe_alternatives': len(alts)}
    try:
        order = stage_defense_order(game, task['route'], v7, S3_VCT2_V1['candidate_limit'],
                                    S3_VCT2_V1['neighborhood_radius'])
    except ValueError as exc:
        out['order_error'] = str(exc)
        order = []
    tier_of = {mv: tier for mv, tier in order}
    out['m_tier'] = tier_of.get(m, 'outside')
    alt_tiers = sorted({tier_of.get(a, 'outside') for a in alts})
    out['alt_tiers'] = alt_tiers
    out['best_alt_tier'] = next((t for t in ('forced', 'widened', 'outside') if t in alt_tiers), 'none')
    out['order_sizes'] = dict(Counter(t for _, t in order))

    detect, budget = [], None
    for name, b in ladder:
        status, nodes = selective_status(game, m, b)
        detect.append([name, status, nodes])
        if status == UNSAFE:
            budget = (name, b)
            break
    out['detection'] = detect
    out['detected_at'] = budget[0] if budget else None
    if budget is None:
        out['rescue'] = 'not_detected'
        return out
    picked, checks = None, []
    for mv, tier in order:
        if mv == m or checked.get(mv) == UNSAFE or not _not_immediately_lost(game, mv):
            continue
        status, nodes = selective_status(game, mv, budget[1])
        checks.append([list(mv), tier, status, nodes])
        if status != UNSAFE:
            picked = (mv, tier)
            break
    out['replacement_checks'] = checks
    if picked is None:
        out['rescue'] = 'kept_m'
    else:
        out['picked_tier'] = picked[1]
        out['rescue'] = 'picked_safe' if picked[0] in alts else 'picked_not_safe'
    return out


def summarize(rows: list[dict]) -> dict:
    groups: dict[str, dict] = {}
    for r in rows:
        for key in (f"{r['bundle']} {r['route']} {r['cause']}", f"{r['bundle']} all"):
            g = groups.setdefault(key, {'n': 0, 'best_alt_tier': Counter(), 'detected_at': Counter(),
                                        'rescue': Counter(), 'order_error': 0})
            g['n'] += 1
            g['best_alt_tier'][r['best_alt_tier']] += 1
            g['detected_at'][r['detected_at'] or 'none'] += 1
            g['rescue'][r['rescue'] + (f"({r['picked_tier']})" if 'picked_tier' in r else '')] += 1
            g['order_error'] += 'order_error' in r
    return {k: {f: dict(v) if isinstance(v, Counter) else v for f, v in g.items()} for k, g in sorted(groups.items())}


def main(argv=None) -> int:
    from hybrid.progress import Progress, run_chunks

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--runs', default=str(RUNS))
    args = ap.parse_args(argv)
    runs = Path(args.runs)
    tasks = load_tasks(runs)
    print(f'[c6-probe] {len(tasks)} stage-route critical mistakes', flush=True)
    progress = Progress('c6-probe', len(tasks), 'positions')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
        rows = run_chunks(pool, probe, tasks, progress, lambda _t: 1, unit_name='positions')
    summary = summarize(rows)
    out = runs / 'stage_c6_probe.json'
    out.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1), flush=True)
    print(f'[c6-probe] rows written to {out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
