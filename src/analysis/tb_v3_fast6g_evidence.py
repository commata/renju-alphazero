"""The certification and the adoption of TB-V3 / fast6g by its gate records (V9-LITEV-1; draft sections 5 and 6).

``check_fast6g_evidence`` (correctness) raises unless the G0 / G1 / G2 records are committed (the file equals the one
at HEAD), are official (clean tree, a commit, no practice reason), pass their correctness verdict, were made by
``scripts/fast6g_gate.py`` as it was at the record's commit, on exactly this checkout's fast6g and fast6 runtime hashes,
with the canonical models on CUDA, and in the pinned environment (the record's and every worker's). It also checks
the work done against the pre-registered sizes (G0: 20 games, at least 10,000 bit comparisons, every one a graph
replay and a cache miss, 0 mismatches; G1: 200 games and 3,201 moves paired with 0 differences; G2: 60 games on 8
workers in both passes, equal, graph replays in every fast6g worker). The speed verdict is not read here.

``check_fast6g_adoption`` (production use) raises unless ``adoption.json`` is committed, names the committed G2
record by SHA-256 and its speed verdict and speed-up as that record has them, and adopts fast6g as section 6 allows:
``SPEED_PASS`` by the rule, ``SPEED_MARGINAL`` only by the user's recorded decision, ``SPEED_LOW`` never.

Outside the runtime hash (the records name that hash; this file reads them).
"""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = 'docs/h7r/v9/V9-LITEV-1'
EVIDENCE = {'g0': f'{DIRECTORY}/g0.json', 'g1': f'{DIRECTORY}/g1.json', 'g2': f'{DIRECTORY}/g2.json'}
ADOPTION = f'{DIRECTORY}/adoption.json'
TOOL = 'scripts/fast6g_gate.py'
FORMATS = {'g0': 'v9-litev-g0-v1', 'g1': 'v9-litev-g1-v1', 'g2': 'v9-litev-g2-v1'}
VERDICTS = {'g0': 'G0_PASS', 'g1': 'G1_PASS', 'g2': 'G2_PASS'}
ADOPTION_FORMAT = 'v9-litev-adoption-v1'
G0_GAMES = {'seed': 8800, 'cycle': 1, 'indices': [70, 89]}
G0_GAME_COUNT = 20
G0_MIN_COMPARISONS = 10_000
G1_GAMES, G1_MOVES = 200, 3201
G2_GAMES = {'seed': 8800, 'cycle': 1, 'indices': [10, 69]}
G2_GAME_COUNT = 60
G2_WORKERS = 8
G2_PASSES = ('fast6', 'fast6g')
SPEED_PASS, SPEED_MARGINAL = 1.15, 1.05


def speed_verdict(speedup) -> str:
    """Section 5 G2 table (pre-registered): the whole-pass wall time fast6 / fast6g."""
    if not _finite(speedup) or not speedup > 0:
        raise ValueError(f'no speed-up measured: {speedup!r}')
    if speedup >= SPEED_PASS:
        return 'SPEED_PASS'
    if speedup >= SPEED_MARGINAL:
        return 'SPEED_MARGINAL'
    return 'SPEED_LOW'


def _sha(path: Path) -> str | None:
    import hashlib

    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _git_blob_sha256(root: Path, commit: str, path: str) -> str | None:
    import hashlib
    import subprocess

    try:
        data = subprocess.run(['git', 'show', f'{commit}:{path}'], cwd=root, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return hashlib.sha256(data).hexdigest()


def _committed(root: Path, rel: str) -> bool:
    """The file in the work tree is the one at HEAD (a record only on disk does not certify)."""
    return _sha(root / rel) is not None and _git_blob_sha256(root, 'HEAD', rel) == _sha(root / rel)


def _fail(name: str, why: str):
    raise RuntimeError(f'fast6g evidence: {name}: {why}')


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _positive(value) -> bool:
    return type(value) is int and value > 0


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _hex64(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in '0123456789abcdef' for ch in value)


def _load(root: Path, name: str, rel: str) -> dict:
    import json

    if not (root / rel).is_file():
        _fail(name, f'{rel} is missing')
    if not _committed(root, rel):
        _fail(name, f'{rel} is not the committed record (git show HEAD:{rel})')
    try:
        data = json.loads((root / rel).read_text(encoding='utf-8'))
    except ValueError:
        _fail(name, f'{rel} is not JSON')
    if not isinstance(data, dict):
        _fail(name, f'{rel} is not a record')
    return data


def _common(name: str, r: dict, root: Path, hashes: dict) -> None:
    from rt30.value_graph import PINNED_ENVIRONMENT

    from . import tb_v3, tb_v3_fast6g

    if r.get('format') != FORMATS[name] or r.get('verdict') != VERDICTS[name]:
        _fail(name, f"not a {VERDICTS[name]} record ({r.get('format')}, {r.get('verdict')})")
    if r.get('git_dirty') is not False or not isinstance(r.get('git_commit'), str) or not r['git_commit']:
        _fail(name, 'not an official run (clean tree, a commit)')
    if r.get('practice') != []:
        _fail(name, f"a practice run ({r.get('practice')})")
    if r.get('fast6g_runtime_hash') != hashes['fast6g'] or r.get('fast6_runtime_hash') != hashes['fast6']:
        _fail(name, 'made on another fast6g or fast6 runtime hash')
    if r.get('fast6g_sources') != tb_v3_fast6g.FAST6G_SOURCES or r.get('engine_hash') != tb_v3.ENGINE_HASH:
        _fail(name, 'made on another engine or other fast6g sources')
    if r.get('models') != tb_v3.MODELS or r.get('device') != 'cuda':
        _fail(name, 'not the canonical models on CUDA')
    if r.get('environment') != PINNED_ENVIRONMENT:
        _fail(name, 'the run environment is not the pinned one')
    workers = r.get('worker_environments')
    if not isinstance(workers, list) or not workers or any(w != PINNED_ENVIRONMENT for w in workers):
        _fail(name, 'a worker ran (or captured its graph) in another environment, or none is recorded')
    from . import tb_v3_fast6

    want = {'tree_core.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/treecore/tree_core.c'],
            'forbidden.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/native/forbidden.c']}
    build = r.get('tree_core_build') or {}
    modules = build.get('modules')
    if build.get('sources') != want or not isinstance(modules, dict) or len(modules) != 1 \
            or build.get('loaded') not in modules.values() or not _hex64(build.get('loaded')):
        _fail(name, 'the tree core was built from other sources, or the run loaded another module')
    tool = r.get('tool_sha256')
    if not _hex64(tool) or tool != _git_blob_sha256(root, r['git_commit'], TOOL):
        _fail(name, f"the tool SHA-256 is not {TOOL} at {r['git_commit'][:7]}")


def _derive_seed(seed: int, *parts) -> int:
    """``run_mcts_v8_benchmark.derive_seed`` (the same formula; a test keeps them equal)."""
    import hashlib
    import json

    payload = json.dumps([seed, *parts], separators=(',', ':'), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode('utf-8')).digest()[:8], 'big')


def derived_seeds(indices, seed: int = 8800, cycle: int = 1) -> list[dict]:
    """The pre-registered seeds of measurement games (``h7c_selfplay.game_seed`` / ``opening_seed``)."""
    return [{'index': i, 'game_seed': _derive_seed(seed, 'h7c', cycle, i),
             'opening_seed': _derive_seed(seed, 'h7c-opening', cycle, i)} for i in indices]


def g2_identity(mode: str, git: dict, hashes: dict) -> dict:
    """The run identity every game of a G2 pass carries: ``h7c_selfplay.run_identity`` for the canonical models on
    CUDA (cycle 1, seed 8800), the S400 measurement budget, and the pass's runtime. The gate tool writes it and this
    module rebuilds it, so a pass carrying anything else fails."""
    import sys

    from . import tb_v3

    for path in (ROOT, ROOT / 'scripts'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import h7c_selfplay as selfplay

    if mode not in G2_PASSES:
        raise ValueError(f'pass {mode!r}')
    base = selfplay.run_identity(G2_GAMES['cycle'], G2_GAMES['seed'], dict(tb_v3.MODELS), 'cuda')
    return {**base, 'purpose': 'measurement', 'generator_git': {'git_commit': git['git_commit'],
                                                                'git_dirty': git['git_dirty']},
            'actor_budget_factor': 8, 'actor_budget_name': 'S400',
            'budget': {'simulations': 400, 'tactical_simulations': 800}, 'runtime': mode, 'runtime_hash': hashes[mode],
            'litev_pass': mode}


def _g0_game_ok(c: dict) -> bool:
    keys = ('shadow_comparisons', 'graph_replays', 'calls', 'cache_hits', 'shadow_mismatches', 'shadow_invalid')
    return (isinstance(c, dict) and all(_count(c.get(k)) for k in keys)
            and c['shadow_comparisons'] == c['graph_replays'] == c['calls'] - c['cache_hits']
            and c['shadow_mismatches'] == 0 and c['shadow_invalid'] == 0)


def _check_g0(g0: dict) -> None:
    """The summary re-derived from the per-game counts: the 20 games, each game's own balance, the sums."""
    c = g0.get('counts') or {}
    if (g0.get('games') or {}) != {**G0_GAMES, 'count': G0_GAME_COUNT} or c.get('games') != G0_GAME_COUNT:
        _fail('g0', 'not the 20 pre-registered games')
    if g0.get('bad_games') != []:
        _fail('g0', f"games failed their checks: {g0.get('bad_games')}")
    rows = g0.get('per_game')
    lo, hi = G0_GAMES['indices']
    if (not isinstance(rows, list) or sorted(r.get('game_index') for r in rows if isinstance(r, dict))
            != list(range(lo, hi + 1)) or len(rows) != G0_GAME_COUNT):
        _fail('g0', 'the per-game rows are not games 70-89, each once')
    seeds = {d['index']: (d['game_seed'], d['opening_seed']) for d in derived_seeds(range(lo, hi + 1))}
    if any((r.get('game_seed'), r.get('opening_seed')) != seeds[r['game_index']] for r in rows):
        _fail('g0', 'a game was not played from its pre-registered game and opening seeds')
    if not all(_positive(r.get('plies')) and _g0_game_ok(r.get('counts')) for r in rows):
        _fail('g0', 'a game is empty, or its comparisons, graph replays and cache misses do not agree, or it has a '
                    'mismatch or an invalid output')
    sums = {'comparisons': 'shadow_comparisons', 'graph_replays': 'graph_replays', 'calls': 'calls',
            'cache_hits': 'cache_hits', 'mismatches': 'shadow_mismatches', 'invalid': 'shadow_invalid'}
    if any(c.get(k) != sum(r['counts'][v] for r in rows) for k, v in sums.items()):
        _fail('g0', 'the counts are not the sums of the per-game counts')
    if c['comparisons'] < G0_MIN_COMPARISONS or c['mismatches'] != 0 or c['invalid'] != 0:
        _fail('g0', f"{c['comparisons']} comparisons (at least {G0_MIN_COMPARISONS}), {c['mismatches']} mismatches, "
                    f"{c['invalid']} invalid")


def _check_g1(g1: dict, root: Path) -> None:
    """The arena and its two E runs by content, then the summary re-derived from the per-game rows."""
    import json

    from . import tb_v3
    from .tb_v3_fast6_evidence import ARENA, CANDIDATE_ARM, G1_RUNS, g1_keys

    arena_path = root / ARENA
    if _sha(arena_path) != tb_v3.ADOPTION['arena_sha256'] or g1.get('arena_sha256') != tb_v3.ADOPTION['arena_sha256']:
        _fail('g1', f'{ARENA} (or the arena the record names) is not the adopting arena')
    arena = json.loads(arena_path.read_text(encoding='utf-8'))
    e_runs = sorted(sha for path, sha in arena['runs'].items() if Path(path).name.startswith('e_'))
    runs = g1.get('runs')
    if not isinstance(runs, dict) or sorted(runs.values()) != e_runs or e_runs != sorted(G1_RUNS):
        _fail('g1', 'the replayed runs are not the two E runs of the arena')
    if g1.get('run_counts') != G1_RUNS:
        _fail('g1', f"the games and moves per run are not {G1_RUNS}")
    games, moves = arena['arms'][CANDIDATE_ARM]['games'], arena['report']['e4v2_steps']['moves']
    s = g1.get('summary') or {}
    if (games, moves) != (G1_GAMES, G1_MOVES) or (s.get('games'), s.get('moves')) != (G1_GAMES, G1_MOVES):
        _fail('g1', f"{s.get('games')} games / {s.get('moves')} moves, wanted {G1_GAMES} / {G1_MOVES}")
    for name in ('paired_move_mismatches', 'paired_record_mismatches', 'counter_problems', 'worker_mismatch_games',
                 'workers_without_replays'):
        if s.get(name) != []:
            _fail('g1', f'{name}: {s.get(name)}')
    rows = s.get('rows')
    if (not isinstance(rows, list) or len(rows) != G1_GAMES or not all(isinstance(r, dict) for r in rows)
            or len({(r.get('key'), r.get('run_sha256')) for r in rows}) != G1_GAMES
            or any({r.get('key') for r in rows if r.get('run_sha256') == sha} != g1_keys(sha) for sha in G1_RUNS)
            or any(sum(r.get('moves') or 0 for r in rows if r.get('run_sha256') == sha) != want['moves']
                   for sha, want in G1_RUNS.items())
            or not all(_positive(r.get('moves')) and _count(r.get('graph_replays')) and isinstance(r.get('fast6g_pid'),
                                                                                                    str)
                       for r in rows)):
        _fail('g1', 'the per-game rows are not every game key of both runs with their moves and graph replays')
    by_worker: dict = {}
    for r in rows:
        by_worker[r['fast6g_pid']] = by_worker.get(r['fast6g_pid'], 0) + r['graph_replays']
    if (s.get('replays_by_worker') != by_worker or not all(n > 0 for n in by_worker.values())
            or not _positive(s.get('graph_replays')) or s['graph_replays'] != sum(by_worker.values())):
        _fail('g1', 'the graph replays per worker are not those of the rows, or a fast6g worker made none')


def _check_g2(g2: dict, hashes: dict) -> None:
    """Games and their derived seeds, the pass identities, every pass complete and equal, 8 workers with games in
    each pass and graph replays in each fast6g worker, the speed-up and its verdict as the wall times give them."""
    games = g2.get('games') or {}
    if {k: games.get(k) for k in G2_GAMES} != G2_GAMES or g2.get('workers') != G2_WORKERS:
        _fail('g2', 'not the pre-registered games or workers')
    lo, hi = G2_GAMES['indices']
    if games.get('derived') != derived_seeds(range(lo, hi + 1)):
        _fail('g2', 'the derived game and opening seeds are not those of seed 8800, cycle 1, games 10-69')
    if g2.get('failure') is not None:
        _fail('g2', f"correctness failure {g2.get('failure')}")
    identities = g2.get('identities') or {}
    git = {'git_commit': g2.get('git_commit'), 'git_dirty': g2.get('git_dirty')}
    if set(identities) != set(G2_PASSES) or any(identities[m] != g2_identity(m, git, hashes) for m in G2_PASSES):
        _fail('g2', 'a pass identity is not the pre-registered one (models, engine, device, budget, cycle, seed, '
                    'runtime)')
    passes = g2.get('passes') or {}
    if set(passes) != set(G2_PASSES):
        _fail('g2', f'passes {sorted(passes)}, wanted {list(G2_PASSES)}')
    for mode in G2_PASSES:
        p = passes[mode]
        by_worker = p.get('games_by_worker')
        if (p.get('complete') is not True or p.get('games') != G2_GAME_COUNT or p.get('identity_mismatch_games') != []
                or p.get('worker_mismatch_games') != [] or p.get('bad_time_games') != []
                or p.get('differences') != {} or p.get('counter_differences') != {}
                or p.get('same_as_fast6') != G2_GAME_COUNT or p.get('seed_mismatch_games') != []
                or not _finite(p.get('wall_seconds')) or not p['wall_seconds'] > 0):
            _fail('g2', f'{mode}: not 60 complete games equal to fast6 on its own runtime with finite times')
        if (not isinstance(by_worker, dict) or len(by_worker) != G2_WORKERS
                or not all(_positive(n) for n in by_worker.values()) or sum(by_worker.values()) != G2_GAME_COUNT):
            _fail('g2', f'{mode}: not 8 workers each with games ({by_worker})')
    replays = passes['fast6g'].get('replays_by_worker')
    if (not isinstance(replays, dict) or set(replays) != set(passes['fast6g']['games_by_worker'])
            or not all(_positive(n) for n in replays.values()) or passes['fast6g'].get('graph_replays')
            != sum(replays.values()) or passes['fast6g'].get('workers_without_replays') != []):
        _fail('g2', 'a fast6g worker made no graph replay, or the replays are not the per-worker sums')
    speedup = g2.get('speedup')
    if not _finite(speedup) or abs(passes['fast6']['wall_seconds'] / passes['fast6g']['wall_seconds'] - speedup) \
            > 1e-9 * max(1.0, speedup):
        _fail('g2', 'the speed-up is not the one the pass wall times give')
    if g2.get('speed_verdict') != speed_verdict(speedup):
        _fail('g2', 'the speed verdict is not the pre-registered one of its speed-up')


PRIOR = {'g0': (), 'g1': ('g0',), 'g2': ('g0', 'g1')}


def verify_record(name: str, record: dict, root: Path, hashes: dict, prior_of) -> None:
    """One gate record on its own (official, passing, on these runtimes, models and environment, its work
    re-derived) and its links to the earlier gates: ``prior_of(earlier)`` gives the ``{'sha256': ...}`` that the
    record must name (the gate tool before the next gate; ``check_fast6g_evidence`` from the committed files)."""
    if not isinstance(record, dict):
        _fail(name, 'not a record')
    _common(name, record, root, hashes)
    {'g0': lambda: _check_g0(record), 'g1': lambda: _check_g1(record, root),
     'g2': lambda: _check_g2(record, hashes)}[name]()
    prior = record.get('prior')
    if not isinstance(prior, dict) or set(prior) != set(PRIOR[name]):
        _fail(name, f'the record does not name exactly the earlier gates {PRIOR[name]}')
    for earlier in PRIOR[name]:
        want = prior_of(earlier)
        if not isinstance(want, dict) or not _hex64(want.get('sha256')) \
                or (prior[earlier] or {}).get('sha256') != want['sha256']:
            _fail(name, f'it ran after another {earlier.upper()} record than the one it is checked with')


def runtime_hashes() -> dict:
    from . import tb_v3_fast6, tb_v3_fast6g

    tb_v3_fast6g.check_sources()
    return {'fast6g': tb_v3_fast6g.runtime_hash('cuda'), 'fast6': tb_v3_fast6.runtime_hash('cuda')}


def check_fast6g_evidence(root: Path | None = None) -> dict:
    """Raise unless the committed G0 / G1 / G2 records pass on exactly this fast6g runtime (CUDA)."""
    root = Path(root) if root is not None else ROOT
    hashes = runtime_hashes()
    load = {name: _load(root, name, rel) for name, rel in EVIDENCE.items()}
    for name, record in load.items():
        verify_record(name, record, root, hashes, lambda earlier: {'sha256': _sha(root / EVIDENCE[earlier])})
    return {'fast6g_runtime_hash': hashes['fast6g'], 'g0_comparisons': load['g0']['counts']['comparisons'],
            'g1_moves': load['g1']['summary']['moves'], 'g2_speedup': load['g2']['speedup'],
            'g2_speed_verdict': load['g2']['speed_verdict'], 'commits': {k: v['git_commit'] for k, v in load.items()}}


def check_fast6g_adoption(root: Path | None = None) -> dict:
    """Raise unless ``adoption.json`` adopts fast6g for the committed G2 record (module doc)."""
    root = Path(root) if root is not None else ROOT
    g2 = _load(root, 'g2', EVIDENCE['g2'])
    a = _load(root, 'adoption', ADOPTION)
    if a.get('format') != ADOPTION_FORMAT or a.get('g2_sha256') != _sha(root / EVIDENCE['g2']):
        _fail('adoption', 'not an adoption record of the committed G2 record')
    if a.get('speed_verdict') != g2.get('speed_verdict') or a.get('speedup') != g2.get('speedup'):
        _fail('adoption', 'the speed verdict or speed-up is not the G2 record\'s')
    verdict, decision, by = a.get('speed_verdict'), a.get('decision'), a.get('decided_by')
    if decision != 'adopt':
        _fail('adoption', f'fast6g is not adopted ({decision!r})')
    if verdict == 'SPEED_PASS':
        if by not in ('rule', 'user'):
            _fail('adoption', f'decided by {by!r}')
    elif verdict == 'SPEED_MARGINAL':
        if by != 'user' or not isinstance(a.get('user_decision'), str) or not a['user_decision']:
            _fail('adoption', 'SPEED_MARGINAL is adopted only by the user\'s recorded decision')
    else:
        _fail('adoption', f'{verdict} is never adopted')
    return {'speed_verdict': verdict, 'speedup': a['speedup'], 'decided_by': by}
