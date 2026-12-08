"""V9-D1-FREEZE F1: replay V9-D-CONFIRM-1 arena games on the frozen V9-D1 factory (V9-D1-FREEZE-draft.md §4).

Hash checks cannot see a wiring mistake (model paths, budget, runtime install order, seed). F1 replays real moves:

    input     runs/h7r/V9-D-CONFIRM-1/arena-{a,b}.jsonl, each equal (SHA-256) to its committed stage record's
              ``games.sha256`` (docs/h7r/v9/V9-D-CONFIRM-1/arena-{a,b}.json)
    sample    fixed in advance: in each suite the 5 smallest pair numbers, both colours (10 games), 20 games in all
    replay    one frozen agent per game, ``make_v9_d1_frozen_agent(..., seed=derive_seed(game seed, 'tested'))`` (the
              arena's seed rule). The recorded moves are played in order; at every V9-D1 turn ``select_move`` is
              called and compared with the record, the opponent's recorded move is played as it is. The agent's
              state (random stream, E4 cooldown) changes only through its own calls, as in the arena.
    verdict   F1_PASS when every V9-D1 move and its route equal the record (no mismatch), else F1_FAIL. Differences
              in the D record (check statuses, nodes, final tier) are counted and reported, not judged.

Runs on the desktop, in the main checkout (clean, committed), on CUDA, one worker, with no other run active:

    python scripts/v9_d1_freeze_replay.py

It writes ``docs/h7r/v9/V9-D1-FREEZE/replay.json`` (aggregates only, never overwritten); ``check_track_b_frozen.py``
then reports ``v9-d1 replay`` from it.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FORMAT = 'v9-d1-freeze-replay-v1'
CONFIRM = 'docs/h7r/v9/V9-D-CONFIRM-1'
STAGES = ('arena-a', 'arena-b')
PAIRS_PER_SUITE = 5
OUT = 'docs/h7r/v9/V9-D1-FREEZE/replay.json'
SHOWN = 5  # mismatches kept in the record


def require(ok, message: str) -> None:
    if not ok:
        raise SystemExit(f'[v9-d1-f1] {message}')


def file_sha256(path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_state(root: Path) -> dict:
    def run(*cmd):
        return subprocess.run(['git', *cmd], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    return {'commit': run('rev-parse', 'HEAD'), 'dirty': bool(run('status', '--porcelain', '--untracked-files=no'))}


# --- inputs and sample --------------------------------------------------------------------------------------------

def load_stage(root: Path, stage: str) -> tuple[dict, list[dict]]:
    """The committed stage record and its games, refused unless the JSONL is the one the record names."""
    rec_path = root / CONFIRM / f'{stage}.json'
    require(rec_path.is_file(), f'{rec_path}: the V9-D-CONFIRM-1 stage record is missing')
    rec = json.loads(rec_path.read_text(encoding='utf-8'))
    games = rec.get('games') or {}
    jsonl = root / str(games.get('jsonl', ''))
    require(jsonl.is_file(), f'{jsonl}: the arena games are missing')
    found = file_sha256(jsonl)
    require(found == games.get('sha256'), f'{stage}: {jsonl.name} SHA-256 {found[:12]} != record '
                                          f'{str(games.get("sha256"))[:12]}: not the games the record counted')
    rows = [json.loads(line) for line in jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
    require(len(rows) == games.get('games') and len({r['key'] for r in rows}) == len(rows),
            f'{stage}: {len(rows)} rows, not the {games.get("games")} distinct games of the record')
    inputs = {'record': rec_path.relative_to(root).as_posix(), 'record_sha256': file_sha256(rec_path),
              'jsonl': jsonl.relative_to(root).as_posix(), 'jsonl_sha256': found, 'games': len(rows)}
    return inputs, rows


def select_sample(rows: list[dict], pairs: int = PAIRS_PER_SUITE) -> list[dict]:
    """The games of the ``pairs`` smallest pair numbers, ordered by pair then colour (black first)."""
    chosen = sorted({int(r['pair']) for r in rows})[:pairs]
    require(len(chosen) == pairs, f'only {len(chosen)} pairs, {pairs} needed')
    sample = sorted((r for r in rows if int(r['pair']) in chosen),
                    key=lambda r: (int(r['pair']), 0 if r['tested_color'] == 'black' else 1))
    colours = Counter((int(r['pair']), r['tested_color']) for r in sample)
    require(len(sample) == 2 * pairs and set(colours.values()) == {1}
            and {c for _, c in colours} == {'black', 'white'}, 'each sampled pair needs one game per colour')
    return sample


# --- replay -------------------------------------------------------------------------------------------------------

def _d1_fields(d1) -> dict | None:
    """The recorded D information without its times (seconds are the only field allowed to differ)."""
    if not d1:
        return None
    out = {k: v for k, v in d1.items() if k != 'checks'}
    if 'checks' in d1:
        out['checks'] = [[c[0], c[1], c[2], c[3], c[5], c[6]] for c in d1['checks']]
    return out


def replay_game(row: dict, make_agent) -> dict:
    """One game: V9-D1's ``select_move`` at each of its recorded turns against the record (``make_agent(seed)``)."""
    from renju import Game
    from run_mcts_v8_benchmark import derive_seed

    from analysis import v9_d1

    require(not row.get('illegal') and not row.get('truncated'), f"{row['key']}: a game with an illegal move or cut")
    times = row['move_times']
    moves = [tuple(m) for m in row['moves']]
    first = times[0]['ply']
    require([t['ply'] for t in times] == list(range(first, len(moves))), f"{row['key']}: plies without their record")
    agent = make_agent(derive_seed(int(row['seed']), 'tested'))
    game = Game()
    for move in moves[:first]:
        game.play(*move)
    tested, mismatches, d1_diffs, routes = 0, [], 0, Counter()
    for t in times:
        ply = t['ply']
        if t['side'] == 'tested':
            tested += 1
            move = tuple(int(x) for x in agent.select_move(game))
            route = getattr(getattr(agent, 'diagnostics', None), 'v8_route', '') or ''
            routes[route] += 1
            if move != moves[ply] or route != t['route']:
                mismatches.append({'key': row['key'], 'ply': ply, 'recorded': list(moves[ply]), 'replayed': list(move),
                                   'recorded_route': t['route'], 'replayed_route': route})
            elif _d1_fields(t.get('d1')) != _d1_fields(v9_d1.compact_info(agent) if hasattr(agent, 'base') else None):
                d1_diffs += 1
        game.play(*moves[ply])
    return {'key': row['key'], 'pair': int(row['pair']), 'tested_color': row['tested_color'],
            'tested_moves': tested, 'mismatches': mismatches, 'd1_diffs': d1_diffs, 'routes': dict(routes),
            'runtime_hash': getattr(agent, 'runtime_hash', None),
            'certification': getattr(agent, 'certification', None)}


def _frozen_maker(ctx: dict):
    from analysis import v9_d1_runtime

    return lambda seed: v9_d1_runtime.make_v9_d1_frozen_agent(ctx['policy'], ctx['value'], seed, device=ctx['device'])


def _task(item) -> dict:
    """Worker: one game on the frozen factory, with the worker's environment checked before any model is loaded."""
    row, ctx = item
    import v9_d_confirm as dc

    env = dc.digest(dc.environment(ROOT))
    require(env == ctx['env_digest'], f'worker environment {env[:12]} != parent {ctx["env_digest"][:12]}')
    started = perf_counter()
    out = replay_game(row, _frozen_maker(ctx))
    return {**out, 'seconds': round(perf_counter() - started, 1)}


def judge(results: list[dict], expected_games: int) -> dict:
    mismatches = [m for r in results for m in r['mismatches']]
    tested = sum(r['tested_moves'] for r in results)
    runtimes = {r['runtime_hash'] for r in results}
    ok = (len(results) == expected_games and tested > 0 and not mismatches and len(runtimes) == 1
          and all((r.get('certification') or {}).get('certified') is True for r in results))
    return {'games': len(results), 'tested_moves': tested, 'mismatch_count': len(mismatches),
            'mismatches': mismatches[:SHOWN], 'd1_diffs': sum(r['d1_diffs'] for r in results),
            'routes': dict(sum((Counter(r['routes']) for r in results), Counter())),
            'runtime_hashes': sorted(str(h) for h in runtimes), 'verdict': 'F1_PASS' if ok else 'F1_FAIL'}


def run(args) -> dict:
    from hybrid.progress import Progress, run_chunks

    from analysis import v9_d1_frozen, v9_d1_runtime
    from analysis.tb_v2_runtime import device_kind

    root = Path(args.root)
    out = root / args.out
    require(not out.exists(), f'{out} exists: never overwritten')
    require(device_kind(args.device) == 'cuda' or args.for_tests, 'F1 runs on the certified CUDA value device')
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None,
            'CUBLAS_WORKSPACE_CONFIG is set: the replay keeps the conditions of the arena runs')
    git = git_state(root)
    require(not git['dirty'] or args.for_tests, 'the checkout has uncommitted changes: F1 runs on a committed tree')
    v9_d1_frozen.check_identity(root)
    inputs, sample = {}, []
    for stage in STAGES:
        inputs[stage], rows = load_stage(root, stage)
        sample += [(stage, r) for r in select_sample(rows)]
    if args.for_tests:
        env = 'tests'
    else:
        import v9_d_confirm as dc
        env = dc.digest(dc.environment(root))
    ctx = {'policy': str(root / args.policy), 'value': str(root / args.value), 'device': args.device,
           'env_digest': env}
    print(f'[v9-d1-f1] {len(sample)} games ({", ".join(STAGES)}), device {args.device}, freeze '
          f'{v9_d1_frozen.FREEZE_HASH[:12]}', flush=True)
    started = perf_counter()
    task = args.task_for_tests or _task
    pool = (ThreadPoolExecutor(max_workers=1) if args.for_tests
            else ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')))
    with pool:
        results = run_chunks(pool, task, [(r, ctx) for _, r in sample], Progress('v9-d1-f1', len(sample), 'games'),
                             lambda _: 1, unit_name='games')
    body = judge(results, 2 * PAIRS_PER_SUITE * len(STAGES))
    confirm_env = {s: json.loads((root / inputs[s]['record']).read_text(encoding='utf-8')).get('env_digest')
                   for s in STAGES}
    rec = {'format': FORMAT, 'engine_id': v9_d1_frozen.ENGINE_ID, 'engine_hash': v9_d1_frozen.ENGINE_HASH,
           'freeze_hash': v9_d1_frozen.FREEZE_HASH, 'code_manifest_sha256': v9_d1_frozen.CODE_MANIFEST_SHA256,
           'identity_sha256': v9_d1_runtime.identity_sha256(), 'runtime_hash': v9_d1_runtime.runtime_hash(args.device),
           'device': device_kind(args.device), 'factor': v9_d1_frozen.CERTIFIED['factor'], 'inputs': inputs,
           'sample': {'rule': f'{PAIRS_PER_SUITE} smallest pairs per suite, both colours',
                      'keys': [r['key'] for _, r in sample]},
           'git': git, 'env_digest': env, 'env_equal_to_arena': {s: confirm_env[s] == env for s in STAGES},
           **body, 'wall_seconds': round(perf_counter() - started, 1)}
    if rec['runtime_hashes'] != [rec['runtime_hash']]:
        rec['verdict'] = 'F1_FAIL'
    from hybrid.h7r_ledger import publish_json
    out.parent.mkdir(parents=True, exist_ok=True)
    publish_json(out, rec)
    print(f"[v9-d1-f1] {rec['verdict']}: {rec['games']} games, {rec['tested_moves']} V9-D1 moves, "
          f"{rec['mismatch_count']} mismatches, {rec['d1_diffs']} D-record differences -> {out}", flush=True)
    return rec


def main(argv=None) -> int:
    import v9_d_arena as da

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', default=str(ROOT))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--policy', default=da.MODELS['policy'])
    parser.add_argument('--value', default=da.MODELS['value'])
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args(argv)
    args.for_tests, args.task_for_tests = False, None
    rec = run(args)
    return 0 if rec['verdict'] == 'F1_PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
