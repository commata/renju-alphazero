"""V9-D1-FREEZE F1: replay V9-D-CONFIRM-1 arena games on the frozen V9-D1 factory (V9-D1-FREEZE-draft.md §4).

Hash checks cannot see a wiring mistake (model paths, budget, runtime install order, seed). F1 replays real moves:

    input     runs/h7r/V9-D-CONFIRM-1/arena-{a,b}.jsonl and their stage records docs/h7r/v9/V9-D-CONFIRM-1/
              arena-{a,b}.json, all four pinned by SHA-256 below (``INPUTS``): the confirm judge does not hold them,
              so a replaced record and JSONL pair must not pass. Each record must be of the adopted contract.
    sample    fixed in advance: in each suite the 5 smallest pair numbers, both colours (10 games), 20 games in all
    replay    one frozen agent per game, ``make_v9_d1_frozen_agent(..., seed=derive_seed(game seed, 'tested'))`` (the
              arena's seed rule). The recorded moves are played in order; at every V9-D1 turn ``select_move`` is
              called and compared with the record, the opponent's recorded move is played as it is. The agent's
              state (random stream, E4 cooldown) changes only through its own calls, as in the arena.
    verdict   F1_PASS when all 20 games were replayed, every V9-D1 move and its route equal the record (no
              mismatch), every agent is certified and on one runtime, else F1_FAIL. Differences in the D record
              (check statuses, nodes, final tier) are counted and reported, not judged. ``check_record`` re-checks a
              written record against all of this (``check_track_b_frozen.py`` uses it).

Runs on the desktop, in the main checkout (clean, committed), on CUDA, one worker, with no other run active:

    python scripts/v9_d1_freeze_replay.py

It writes ``docs/h7r/v9/V9-D1-FREEZE/replay.json`` (aggregates only, never overwritten); ``check_track_b_frozen.py``
then reports ``v9-d1 replay`` from it.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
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
GAMES = 2 * PAIRS_PER_SUITE * len(STAGES)
INPUTS = {  # the V9-D-CONFIRM-1 arena records the freeze rests on, and the games they counted
    'arena-a': {'record': f'{CONFIRM}/arena-a.json',
                'record_sha256': '8d2e191507585ff5cfc8869266a279d744df0cc0ba9686c581fa80855f3a0b19',
                'jsonl': 'runs/h7r/V9-D-CONFIRM-1/arena-a.jsonl',
                'jsonl_sha256': '83eaff202132113883d0a1b6ccc27839db649293279bfcd8dc1008634987f0db'},
    'arena-b': {'record': f'{CONFIRM}/arena-b.json',
                'record_sha256': '6bfc4726055d5190a901a1ec1752813f12a6342fc7327adbf69e4b59f2b8da64',
                'jsonl': 'runs/h7r/V9-D-CONFIRM-1/arena-b.jsonl',
                'jsonl_sha256': '43605a7763e2409e84de4dff52b230b8ff1d885ac2df23e6b016ae7a20ab117b'},
}
SAMPLE = {  # 5 smallest pairs per suite (black then white) from the pinned JSONLs: (key, V9-D1 moves), 361 total
    'arena-a': (
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/2542708ce33732a3ee44/black', 42),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/2542708ce33732a3ee44/white', 17),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/92e90fe942d51768e152/black', 36),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/92e90fe942d51768e152/white', 37),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/40bbf75735863714a5f0/black', 10),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/40bbf75735863714a5f0/white', 11),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/f15494aab1cde5b4551f/black', 26),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/f15494aab1cde5b4551f/white', 26),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/696e6dabf339ab9b92c2/black', 14),
        ('arena-a_V9-D1_vs_TB-V3_S400_confirm/696e6dabf339ab9b92c2/white', 14),
    ),
    'arena-b': (
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/8142039c4f806cc32549/black', 16),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/8142039c4f806cc32549/white', 16),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/42f429f0c7c803f3a3a8/black', 10),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/42f429f0c7c803f3a3a8/white', 16),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/81dfe1acba5deefd76ba/black', 10),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/81dfe1acba5deefd76ba/white', 11),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/29064564537f8bb7410b/black', 9),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/29064564537f8bb7410b/white', 13),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/3972fdb28823fad6e784/black', 13),
        ('arena-b_V9-D1_vs_TB-V3_S400_confirm/3972fdb28823fad6e784/white', 14),
    ),
}


def require(ok, message: str) -> None:
    if not ok:
        raise SystemExit(f'[v9-d1-f1] {message}')


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def git_state(root: Path) -> dict:
    def run(*cmd):
        return subprocess.run(['git', *cmd], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    return {'commit': run('rev-parse', 'HEAD'), 'dirty': bool(run('status', '--porcelain', '--untracked-files=no'))}


# --- inputs and sample --------------------------------------------------------------------------------------------

def load_stage(root: Path, stage: str, pinned: dict | None = None) -> tuple[dict, list[dict]]:
    """The pinned stage record of the adopted contract and the pinned games it counted (``INPUTS``).

    Each file is read once into bytes, hashed, verified against ``INPUTS``, and parsed from those same bytes.
    """
    from analysis import v9_d1_frozen

    pin = (INPUTS if pinned is None else pinned)[stage]
    rec_path = root / pin['record']
    require(rec_path.is_file(), f'{rec_path}: the V9-D-CONFIRM-1 stage record is missing')
    rec_bytes = rec_path.read_bytes()
    require(_sha256_bytes(rec_bytes) == pin['record_sha256'],
            f'{stage}: {rec_path.name} is not the pinned stage record')
    rec = json.loads(rec_bytes.decode('utf-8'))
    adopted = v9_d1_frozen.ADOPTION['V9-D-CONFIRM-1']['contract_sha256']
    require(rec.get('contract_id') == 'V9-D-CONFIRM-1' and rec.get('contract_file_sha256') == adopted,
            f'{stage}: the stage record is not of the adopted V9-D-CONFIRM-1 contract')
    games = rec.get('games') or {}
    require(games.get('jsonl') == pin['jsonl'] and games.get('sha256') == pin['jsonl_sha256'],
            f'{stage}: the stage record names other games than the pinned ones')
    jsonl = root / pin['jsonl']
    require(jsonl.is_file(), f'{jsonl}: the arena games are missing')
    jsonl_bytes = jsonl.read_bytes()
    found = _sha256_bytes(jsonl_bytes)
    require(found == pin['jsonl_sha256'], f'{stage}: {jsonl.name} SHA-256 {found[:12]} != pinned '
                                          f'{pin["jsonl_sha256"][:12]}: not the games the record counted')
    rows = [json.loads(line) for line in jsonl_bytes.decode('utf-8').splitlines() if line.strip()]
    require(len(rows) == games.get('games') and len({r['key'] for r in rows}) == len(rows),
            f'{stage}: {len(rows)} rows, not the {games.get("games")} distinct games of the record')
    inputs = {'record': pin['record'], 'record_sha256': pin['record_sha256'], 'jsonl': pin['jsonl'],
              'jsonl_sha256': found, 'games': len(rows), 'env_digest': rec.get('env_digest')}
    return inputs, rows


def _tested_moves(row: dict) -> int:
    return sum(1 for t in row['move_times'] if t.get('side') == 'tested')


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
          and all(r['tested_moves'] > 0 for r in results)
          and all((r.get('certification') or {}).get('certified') is True for r in results))
    per_game = [{'key': r['key'], 'tested_moves': r['tested_moves'], 'mismatches': len(r['mismatches']),
                 'd1_diffs': r['d1_diffs'], 'certified': (r.get('certification') or {}).get('certified') is True}
                for r in results]
    return {'games': len(results), 'tested_moves': tested, 'mismatch_count': len(mismatches),
            'mismatches': mismatches[:SHOWN], 'd1_diffs': sum(r['d1_diffs'] for r in results),
            'routes': dict(sum((Counter(r['routes']) for r in results), Counter())),
            'runtime_hashes': sorted(str(h) for h in runtimes), 'per_game': per_game,
            'verdict': 'F1_PASS' if ok else 'F1_FAIL'}


def tool_sha256() -> str:
    return file_sha256(Path(__file__).resolve())


def check_record(rec: dict, *, runtime_hash: str, pinned: dict | None = None, sample: dict | None = None) -> None:
    """Raise unless ``rec`` is an F1_PASS of this freeze by this tool on the pinned inputs and sample: every
    condition of ``judge`` re-checked from the record itself, not only its verdict."""
    from analysis import v9_d1_frozen

    def need(ok, what):
        if not ok:
            raise RuntimeError(f'not an F1_PASS of this V9-D1: {what}')

    pin = INPUTS if pinned is None else pinned
    expected_sample = SAMPLE if sample is None else sample
    expected_pairs = [(k, n) for s in STAGES for k, n in expected_sample.get(s, ())]
    expected_keys = [k for k, _ in expected_pairs]
    expected_moves = sum(n for _, n in expected_pairs)
    need(set(expected_sample) == set(STAGES) and len(expected_pairs) == GAMES
         and len(set(expected_keys)) == GAMES
         and all(type(n) is int and n > 0 for _, n in expected_pairs),
         f'pinned sample must name {GAMES} distinct games with positive move counts')
    need(rec.get('format') == FORMAT and rec.get('verdict') == 'F1_PASS', 'format or verdict')
    need(rec.get('engine_hash') == v9_d1_frozen.ENGINE_HASH and rec.get('freeze_hash') == v9_d1_frozen.FREEZE_HASH
         and rec.get('code_manifest_sha256') == v9_d1_frozen.CODE_MANIFEST_SHA256, 'engine, freeze or manifest')
    need(rec.get('runtime_hash') == runtime_hash and rec.get('runtime_hashes') == [runtime_hash]
         and rec.get('device') == 'cuda' and rec.get('factor') == v9_d1_frozen.CERTIFIED['factor'], 'runtime')
    need(rec.get('tool_sha256') == tool_sha256(), 'written by another version of the F1 tool')
    need((rec.get('git') or {}).get('dirty') is False, 'run on an uncommitted tree')
    inputs = rec.get('inputs') or {}
    need(set(inputs) == set(pin) and all(inputs[s].get(k) == pin[s][k] for s in pin for k in pin[s]),
         'inputs other than the pinned arena records and games')
    keys = (rec.get('sample') or {}).get('keys') or []
    per_game = rec.get('per_game') or []
    need(type(rec.get('games')) is int and rec.get('games') == GAMES and keys == expected_keys
         and isinstance(per_game, list) and len(per_game) == GAMES
         and all(isinstance(g, dict) for g in per_game), f'not the {GAMES} pinned sample games')
    need(type(rec.get('mismatch_count')) is int and rec.get('mismatch_count') == 0 and rec.get('mismatches') == []
         and all(type(g.get('mismatches')) is int and g.get('mismatches') == 0 for g in per_game), 'a mismatch')
    need(all(type(g.get('tested_moves')) is int and g['tested_moves'] > 0 and g.get('certified') is True
             for g in per_game)
         and [(g.get('key'), g.get('tested_moves')) for g in per_game] == expected_pairs
         and type(rec.get('tested_moves')) is int and rec.get('tested_moves') == expected_moves,
         'V9-D1 move counts or certification')
    routes = rec.get('routes')
    need(isinstance(routes, dict) and all(type(v) is int and v >= 0 for v in routes.values())
         and sum(routes.values()) == expected_moves, 'route totals')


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
    expected_sample = SAMPLE if getattr(args, 'sample', None) is None else args.sample
    inputs, confirm_env, sample = {}, {}, []
    for stage in STAGES:
        stage_inputs, rows = load_stage(root, stage, args.inputs)
        confirm_env[stage] = stage_inputs.pop('env_digest', None)
        inputs[stage] = stage_inputs
        selected = select_sample(rows)
        got = [(r['key'], _tested_moves(r)) for r in selected]
        want = [(k, n) for k, n in expected_sample.get(stage, ())]
        require(got == want, f'{stage}: selected sample does not match the pinned sample')
        sample += [(stage, r) for r in selected]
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
    body = judge(results, GAMES)
    rec = {'format': FORMAT, 'engine_id': v9_d1_frozen.ENGINE_ID, 'engine_hash': v9_d1_frozen.ENGINE_HASH,
           'freeze_hash': v9_d1_frozen.FREEZE_HASH, 'code_manifest_sha256': v9_d1_frozen.CODE_MANIFEST_SHA256,
           'identity_sha256': v9_d1_runtime.identity_sha256(), 'runtime_hash': v9_d1_runtime.runtime_hash(args.device),
           'device': device_kind(args.device), 'factor': v9_d1_frozen.CERTIFIED['factor'], 'inputs': inputs,
           'tool_sha256': tool_sha256(),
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
    args.for_tests, args.task_for_tests, args.inputs, args.sample = False, None, None, None
    rec = run(args)
    return 0 if rec['verdict'] == 'F1_PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
