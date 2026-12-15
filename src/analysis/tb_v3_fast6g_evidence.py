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


def _check_g0(g0: dict) -> None:
    c = g0.get('counts') or {}
    if (g0.get('games') or {}) != {**G0_GAMES, 'count': G0_GAME_COUNT} or c.get('games') != G0_GAME_COUNT:
        _fail('g0', 'not the 20 pre-registered games')
    keys = ('comparisons', 'graph_replays', 'calls', 'cache_hits', 'mismatches', 'invalid')
    if not all(_count(c.get(k)) for k in keys):
        _fail('g0', f'counts missing or not counts: {c}')
    if not (c['comparisons'] == c['graph_replays'] == c['calls'] - c['cache_hits']):
        _fail('g0', 'comparisons, graph replays and cache misses do not agree')
    if c['comparisons'] < G0_MIN_COMPARISONS or c['mismatches'] != 0 or c['invalid'] != 0:
        _fail('g0', f"{c['comparisons']} comparisons (at least {G0_MIN_COMPARISONS}), {c['mismatches']} mismatches, "
                    f"{c['invalid']} invalid")
    if g0.get('bad_games') != []:
        _fail('g0', f"games failed their checks: {g0.get('bad_games')}")


def _check_g1(g1: dict) -> None:
    s = g1.get('summary') or {}
    if (s.get('games'), s.get('moves')) != (G1_GAMES, G1_MOVES):
        _fail('g1', f"{s.get('games')} games / {s.get('moves')} moves, wanted {G1_GAMES} / {G1_MOVES}")
    if s.get('paired_move_mismatches') != [] or s.get('paired_record_mismatches') != [] \
            or s.get('counter_problems') != []:
        _fail('g1', 'the fast6 and fast6g passes differ')
    if not _positive(s.get('graph_replays')) or s.get('workers_without_replays') != []:
        _fail('g1', 'a fast6g worker made no graph replay')


def _check_g2(g2: dict) -> None:
    games = g2.get('games') or {}
    if {k: games.get(k) for k in G2_GAMES} != G2_GAMES or g2.get('workers') != G2_WORKERS:
        _fail('g2', 'not the pre-registered games or workers')
    if g2.get('failure') is not None:
        _fail('g2', f"correctness failure {g2.get('failure')}")
    passes = g2.get('passes') or {}
    if set(passes) != set(G2_PASSES):
        _fail('g2', f'passes {sorted(passes)}, wanted {list(G2_PASSES)}')
    for mode in G2_PASSES:
        p = passes[mode]
        if (p.get('complete') is not True or p.get('games') != G2_GAME_COUNT or p.get('identity_mismatch_games') != []
                or p.get('worker_mismatch_games') != [] or p.get('bad_time_games') != []
                or p.get('differences') != {} or p.get('counter_differences') != {}
                or not _finite(p.get('wall_seconds')) or not p['wall_seconds'] > 0):
            _fail('g2', f'{mode}: not 60 complete games equal to fast6 on its own runtime with finite times')
    if not _positive(passes['fast6g'].get('graph_replays')) or passes['fast6g'].get('workers_without_replays') != []:
        _fail('g2', 'a fast6g worker made no graph replay')
    speedup = g2.get('speedup')
    if not _finite(speedup) or abs(passes['fast6']['wall_seconds'] / passes['fast6g']['wall_seconds'] - speedup) \
            > 1e-9 * max(1.0, speedup):
        _fail('g2', 'the speed-up is not the one the pass wall times give')
    if g2.get('speed_verdict') != speed_verdict(speedup):
        _fail('g2', 'the speed verdict is not the pre-registered one of its speed-up')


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
        _common(name, record, root, hashes)
    _check_g0(load['g0'])
    _check_g1(load['g1'])
    _check_g2(load['g2'])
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
