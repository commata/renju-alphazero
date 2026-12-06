"""V9-OBSERVE-1 follow-up (descriptive, not a contract stage): what would a depth-2 check on the stage route rescue?

The observation put 53 of the 57 S400-A C6 mistakes on stage4 / stage5. In every one, the stage VCT1 check said SAFE
and the truth refutation was WIN_VCT2_ONLY. E3-S (a stage VCT2 check, docs/mcts-v8-teacher.md §12.33) was rejected
because its vetoes came where the stage defense set held no saving move. This probe asks the question that decides
the candidate-D contract: at each stage-route critical mistake m (S400-A and S50-A),

  1. tier: is a truth-safe alternative in V8-A's forced defenses, in the widened root (E3-S's fallback), or outside
     both (``e3_arms.stage_defense_order``, v7 move = the first move V8-A checked);
  2. detection: at which selective depth-2 budget (the check of ``e3_arms.selective_status``) is m proven lost:
     L0 = ``e3_arms.STAGE_VCT2_BUDGET`` (the S3 / E3-S default, node_budget 10k), L1 = TB-V3's own VCT2 veto
     budget (``tb_v2_value.TB_V2_VALUE`` vct2_*, E3-A, node_budget 50k), L2 = 500k, L3 = 2M. Nodes and VCF calls of
     every check are recorded;
  3. rescue: for each budget as a whole policy (prove m lost at it, then E3-S's replacement rule at the same
     budget: walk the defense order, skip m,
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
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

RUNS = ROOT / 'runs/h7r/V9-OBSERVE-1'
LADDER = (
    ('L0', 'stage_vct2'),  # e3_arms.STAGE_VCT2_BUDGET: S3 / E3-S, node_budget 10k
    ('L1', 'tb_v3_vct2'),  # TB-V3's root VCT2 veto budget (TB_V2_VALUE vct2_*): E3-A, node_budget 50k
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


def _selective(game, move, budget: dict) -> tuple[str, int, int]:
    """``e3_arms.selective_status``'s check (the same solver and call), plus the VCF call count it used."""
    from analysis.selective_vct import SelectiveSolver

    solver = SelectiveSolver(node_limit=budget['node_limit'], call_limit=budget['call_limit'],
                             node_budget=budget['node_budget'])
    status = solver._bounded(game, tuple(move), None, None, lambda g: solver.after_move(g, 2)[0])
    return status, solver.nodes_used, solver.vcf_calls


def probe(task: dict, *, fast5: bool = True, ladder=LADDER) -> dict:
    from renju import Game
    from analysis.e3_arms import STAGE_VCT2_BUDGET, stage_defense_order
    from analysis.mcts_v8 import _not_immediately_lost
    from analysis.s3_vct2_v1 import S3_VCT2_V1
    from analysis.tb_v2_value import TB_V2_VALUE
    from analysis.threats import UNSAFE

    if fast5:
        import h7r_budget2 as b2
        b2.install_and_verify_fast5()
    named = {'stage_vct2': dict(STAGE_VCT2_BUDGET),
             'tb_v3_vct2': {'node_limit': TB_V2_VALUE['vct2_node_limit'], 'call_limit': TB_V2_VALUE['vct2_call_limit'],
                            'node_budget': TB_V2_VALUE['vct2_node_budget']}}
    ladder = [(n, named[b] if isinstance(b, str) else b) for n, b in ladder]

    def check(move, budget):
        return _selective(game, move, budget)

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

    # Each budget is a whole policy: prove m lost at that budget, then E3-S's replacement walk at the same budget.
    out['detection'], out['rescue_by_budget'], out['replacement_checks'] = [], {}, {}
    out['detected_at'] = None
    for name, b in ladder:
        status, nodes, calls = check(m, b)
        out['detection'].append([name, status, nodes, calls])
        if status != UNSAFE:
            out['rescue_by_budget'][name] = 'not_detected'
            continue
        if out['detected_at'] is None:
            out['detected_at'] = name
        picked, checks = None, []
        for mv, tier in order:
            if mv == m or checked.get(mv) == UNSAFE or not _not_immediately_lost(game, mv):
                continue
            st, n, c = check(mv, b)
            checks.append([list(mv), tier, st, n, c])
            if st != UNSAFE:
                picked = (mv, tier, st)
                break
        out['replacement_checks'][name] = checks
        if picked is None:
            out['rescue_by_budget'][name] = 'kept_m'
        else:
            safe = 'picked_safe' if picked[0] in alts else 'picked_not_safe'
            out['rescue_by_budget'][name] = f'{safe}({picked[1]},{picked[2]})'
    return out


def _median(values):
    return median(values) if values else None


def summarize(rows: list[dict]) -> dict:
    groups: dict[str, dict] = {}
    for r in rows:
        for key in (f"{r['bundle']} {r['route']} {r['cause']}", f"{r['bundle']} all"):
            g = groups.setdefault(key, {'n': 0, 'best_alt_tier': Counter(), 'detected_at': Counter(),
                                        'final_statuses': Counter(), 'rescue_by_budget': {}, 'order_error': 0,
                                        '_nodes': [], '_calls': []})
            g['n'] += 1
            g['best_alt_tier'][r['best_alt_tier']] += 1
            g['detected_at'][r['detected_at'] or 'none'] += 1
            g['order_error'] += 'order_error' in r
            if r['detected_at'] is None:
                g['final_statuses']['/'.join(d[1] for d in r['detection'])] += 1
            else:
                first = next(d for d in r['detection'] if d[0] == r['detected_at'])
                g['_nodes'].append(first[2])
                g['_calls'].append(first[3])
            for name, outcome in r['rescue_by_budget'].items():
                g['rescue_by_budget'].setdefault(name, Counter())[outcome] += 1
    out = {}
    for key, g in sorted(groups.items()):
        out[key] = {
            'n': g['n'], 'best_alt_tier': dict(g['best_alt_tier']), 'detected_at': dict(g['detected_at']),
            'undetected_statuses': dict(g['final_statuses']),
            'rescue_by_budget': {k: dict(v) for k, v in g['rescue_by_budget'].items()},
            'proof_nodes_median': _median(g['_nodes']), 'proof_calls_median': _median([c for c in g['_calls'] if c is not None]),
            'order_error': g['order_error'],
        }
    return out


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
