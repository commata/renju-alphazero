"""The certification and the adoption of TB-V3 / fast7g by its gate records (V9-FAST7-1; draft sections 6 and 7).

Every check re-derives the verdict from the record's own detail (the draft's section 7, Codex M3): it never trusts a
stored PASS. A record is accepted when it is committed (the file equals the one at HEAD), official (clean tree, a
commit, no practice reason), made by ``scripts/fast7_gate.py`` as it was at the record's commit, on exactly this
checkout's runtime hashes (fast6, fast6g, fast7 native and shadow, fast7g native and shadow), with the fast7 / fast7g
sources and the solver core built from them, the canonical models on CUDA and the pinned environment (the CUDA
gates), and when its own work re-derives to its verdict:

    diff  G0-a: per part at least 10,000 comparisons, ``native`` >= 1, 0 mismatches, 0 changed boards; the real games
          are fast6 G2's raw games 10-19 (the raw file named by ``docs/h7r/v9/V9-FAST6-1/g2.json``, by SHA-256)
    g0    G0-b fast7 shadow: games 90-109 complete from their seeds, per part ``compared`` >= 1, ``native`` >= 1,
          0 mismatches, the totals the sums of the per-game counts
    g0g   G0-b fast7g: the same, and per game and per worker comparisons = graph replays = calls - cache hits,
          0 graph mismatches and invalid outputs
    g0c   G0-c: games 110-119, the fast6 and fast7 (native) passes equal (records and tree counters), every fast7
          part ``native`` >= 1
    g1    G1: the E4-v2 arena (200 games, 3,201 moves) fast6 vs fast7g with 0 differences; every fast7g worker with
          graph replays and every part ``native`` >= 1
    g2    G2: games 10-69, 8 workers, passes fast6 / fast6g / fast7g complete and equal; graph replays in every
          worker of the graph passes, every part ``native`` >= 1 in every fast7g worker; speed-up = wall fast6g /
          wall fast7g and its verdict (>= 1.15 SPEED_PASS, >= 1.05 SPEED_MARGINAL, else SPEED_LOW)

The records link by SHA-256 (``PRIOR``): G0-b to G0-a, G0-c to G0-b (fast7), G1 to G0-b (fast7g) and G0-c, G2 to G1.

The paired gates (G0-c, G1, G2) keep one entry per game and pass (``game_entry`` / ``g1_entry``): the SHA-256 of the
game's untimed content, of its tree counters and of the worker identity it ran in, with its seeds, worker, counts and
(G2) runtime checks. The checks here re-derive the equality of the passes from these entries; ``verify_raw`` opens the
raw file a record names, checks its SHA-256 and rebuilds every entry from it (the gate tool does that for each earlier
record before a gate, ``fast7_gate.py verify --raw`` on demand, and ``fast7_gate.py adopt`` for all three before it
writes the adoption record, which names each raw file's SHA-256). The expected pass and game sets come from this
contract, never from the file. Every worker identity is rebuilt from the contract and the record's own build and
code identity (``expected_worker``).

``check_fast7_evidence`` (the base module): diff, g0, g0c. ``check_fast7g_evidence`` (correctness of fast7g): all
six. ``check_fast7g_adoption`` (production use): ``adoption.json`` names the committed G2 record by SHA-256, its speed
verdict and speed-up, and adopts as section 7 allows (SPEED_PASS by the rule, SPEED_MARGINAL by the user's recorded
decision only, SPEED_LOW never). Outside the runtime hash (the records name that hash; this file reads them).
"""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = 'docs/h7r/v9/V9-FAST7-1'
GATES = ('diff', 'g0', 'g0g', 'g0c', 'g1', 'g2')
EVIDENCE = {name: f'{DIRECTORY}/{name}.json' for name in GATES}
ADOPTION = f'{DIRECTORY}/adoption.json'
TOOL = 'scripts/fast7_gate.py'
FORMATS = {name: f'v9-fast7-{name}-v1' for name in GATES}
VERDICTS = {'diff': 'DIFF_PASS', 'g0': 'G0_PASS', 'g0g': 'G0_PASS', 'g0c': 'G0C_PASS', 'g1': 'G1_PASS',
            'g2': 'G2_PASS'}
ADOPTION_FORMAT = 'v9-fast7-adoption-v1'
PRIOR = {'diff': (), 'g0': ('diff',), 'g0g': ('diff',), 'g0c': ('g0',), 'g1': ('g0g', 'g0c'), 'g2': ('g1',)}
CUDA_GATES = ('g0', 'g0g', 'g0c', 'g1', 'g2')
PARTS = ('order', 'patterns', 'winning_points', 'board_key', 'legal_black', 'mask')
DIFF_MIN_COMPARISONS = 10_000
DIFF_GAMES = {'source': 'docs/h7r/v9/V9-FAST6-1/g2.json', 'seed': 8800, 'cycle': 1, 'indices': [10, 19]}
G0_GAMES = {'seed': 8800, 'cycle': 1, 'indices': [90, 109]}
G0C_GAMES = {'seed': 8800, 'cycle': 1, 'indices': [110, 119]}
G1_GAMES, G1_MOVES = 200, 3201
G2_GAMES = {'seed': 8800, 'cycle': 1, 'indices': [10, 69]}
G2_WORKERS = 8
G0C_PASSES = ('fast6', 'fast7')
G1_PASSES = ('fast6', 'fast7g')
G2_PASSES = ('fast6', 'fast6g', 'fast7g')
GRAPH_PASSES = ('fast6g', 'fast7g')
SPEED_PASS, SPEED_MARGINAL = 1.15, 1.05
COUNTERS = ('nn_calls', 'prior_fallbacks')
RAW_GATES = ('g0c', 'g1', 'g2')


def prior_closure(name: str) -> tuple:
    """Every gate ``name`` depends on, directly or through another, in gate order."""
    seen, stack = set(), list(PRIOR[name])
    while stack:
        earlier = stack.pop()
        if earlier not in seen:
            seen.add(earlier)
            stack += PRIOR[earlier]
    return tuple(g for g in GATES if g in seen)


def canonical_sha256(value) -> str:
    """SHA-256 of the canonical JSON of ``value`` (sorted keys; tuples as lists, as a record stores them)."""
    import hashlib
    import json

    text = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _scripts() -> None:
    import sys

    for path in (ROOT, ROOT / 'scripts'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def counters_valid(counters, plies) -> bool:
    """One counter entry per ply, each with both tree counters as counts (``fast7_gate.compare_passes``'s rule)."""
    return (isinstance(counters, list) and len(counters) == plies
            and all(isinstance(m, dict) and all(_count(m.get(k)) for k in COUNTERS) for m in counters))


ABSENT = '<absent>'


def identity_sha256(row: dict, keys) -> str:
    """SHA-256 of a game's run identity fields (``keys``: every identity key of the record's passes; a missing one
    stands as ``<absent>``, as ``fast7_gate.compare_passes`` compares them)."""
    return canonical_sha256({k: row.get(k, ABSENT) for k in sorted(keys)})


def game_entry(game: dict, identity_keys) -> dict:
    """One self-play game of a paired pass as G0-c and G2 keep it. ``game``: the gate's result for the game (``row``,
    ``counters``, ``worker``, ``pid``, ``fast7_counts``, ``graph_replays``, and in G2 ``checks`` and ``agents``),
    which is also a raw file line without its ``pass``."""
    _scripts()
    from scripts.fast6_g2 import content

    row = game['row']
    keys = sorted(identity_keys)
    plies = len(row['plies']) if isinstance(row.get('plies'), list) else None
    entry = {'game_index': row.get('game_index'), 'game_seed': row.get('game_seed'),
             'opening_seed': row.get('opening_seed'), 'plies': plies, 'truncated': row.get('truncated'),
             'identity_sha256': identity_sha256(row, keys),
             'content_sha256': canonical_sha256(content(row, set(keys))),
             'counters_sha256': canonical_sha256(game['counters']),
             'counters_valid': counters_valid(game['counters'], plies), 'pid': game['pid'],
             'worker_sha256': canonical_sha256(game['worker']), 'fast7_counts': game['fast7_counts'],
             'graph_replays': game['graph_replays']}
    for key in ('checks', 'agents'):
        if key in game:
            entry[key] = game[key]
    return entry


def g1_entry(result: dict) -> dict:
    """One replayed arena game of a G1 pass: its records' SHA-256 (all, and the played moves), the tree moves
    without both counters, its worker."""
    _scripts()
    from scripts.fast6g_gate import counter_problems

    records = result['records']
    return {'records_sha256': canonical_sha256(records),
            'played_sha256': canonical_sha256([x.get('played') for x in records]),
            'counter_problems': counter_problems(records), 'moves': result['moves'], 'pid': result['pid'],
            'worker_sha256': canonical_sha256(result['worker']), 'graph_replays': result['graph_replays'],
            'fast7_counts': result['fast7_counts']}


def speed_verdict(speedup) -> str:
    """Section 6 G2 table (pre-registered): the whole-pass wall time fast6g / fast7g."""
    if not _finite(speedup) or not speedup > 0:
        raise ValueError(f'no speed-up measured: {speedup!r}')
    if speedup >= SPEED_PASS:
        return 'SPEED_PASS'
    if speedup >= SPEED_MARGINAL:
        return 'SPEED_MARGINAL'
    return 'SPEED_LOW'


# ---- small checks ------------------------------------------------------------------------------------------------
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
    return _sha(root / rel) is not None and _git_blob_sha256(root, 'HEAD', rel) == _sha(root / rel)


def _fail(name: str, why: str):
    raise RuntimeError(f'fast7 evidence: {name}: {why}')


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


def runtime_hashes() -> dict:
    """Every runtime hash a fast7 record names, from this checkout (CUDA)."""
    from . import tb_v3_fast6, tb_v3_fast6g, tb_v3_fast7, tb_v3_fast7g

    tb_v3_fast7.check_sources()
    tb_v3_fast7g.check_sources()
    return {'fast6': tb_v3_fast6.runtime_hash('cuda'), 'fast6g': tb_v3_fast6g.runtime_hash('cuda'),
            'fast7': tb_v3_fast7.runtime_hash('cuda', 'native'),
            'fast7_shadow': tb_v3_fast7.runtime_hash('cuda', 'shadow'),
            'fast7g': tb_v3_fast7g.runtime_hash('cuda', 'native'),
            'fast7g_shadow': tb_v3_fast7g.runtime_hash('cuda', 'shadow')}


def solver_core_sources() -> dict:
    from . import tb_v3_fast7

    return {'solver_core.c': tb_v3_fast7.FAST7_SOURCES['src/rt30/solvercore/solver_core.c'],
            'forbidden.c': tb_v3_fast7.FAST7_SOURCES['src/rt30/native/forbidden.c']}


def runtime_code_sources(root: Path) -> dict:
    """``fast6_g0.code_identity()['sources']`` of this checkout: what every worker identity names as its code."""
    from . import tb_v3_fast5, tb_v3_fast6

    paths = sorted({*tb_v3_fast5.FAST5_SOURCES, *tb_v3_fast6.FAST6_SOURCES, 'src/analysis/tb_v3_fast5.py',
                    'src/analysis/tb_v3_fast6.py'})
    return {p: _sha(root / p) for p in paths}


def _tree_core(name: str, r: dict) -> None:
    """``tb_v3_fast6_evidence``'s rule: the fast6 tree core built from its sources, one module, the one loaded."""
    from . import tb_v3_fast6

    want = {'tree_core.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/treecore/tree_core.c'],
            'forbidden.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/native/forbidden.c']}
    build = r.get('tree_core_build') or {}
    modules = build.get('modules')
    if build.get('sources') != want or not isinstance(modules, dict) or len(modules) != 1:
        _fail(name, 'the tree core was built from other sources (or no module digest)')
    (module, digest), = modules.items()
    if (not isinstance(module, str) or not module.startswith('_tree_core.') or not module.endswith(('.so', '.pyd'))
            or '/' in module or '\\' in module or not _hex64(digest) or build.get('loaded') != digest):
        _fail(name, 'the run loaded no tree core module of the build record')


def expected_worker(r: dict, mode: str, hashes: dict, root: Path, *, fast7_mode: str = 'native',
                    shadow_leaf: bool = False) -> dict:
    """The worker identity a pass must have run in, rebuilt from the contract (pass, runtime hashes, canonical models,
    pinned environment, fast7 mode, leaf) and the record's checked build and code identity
    (``fast7_gate.expected_worker``'s fields)."""
    from rt30.value_graph import PINNED_ENVIRONMENT

    from . import tb_v3

    fast = mode in ('fast7', 'fast7g')
    return {'runtime_hash': hashes['fast6'], 'loaded': r['tree_core_build']['loaded'], 'code': r['worker_code'],
            'tool_sha256': _git_blob_sha256(root, r['git_commit'], 'scripts/fast6_g0.py'),
            'models': dict(tb_v3.MODELS), 'pass': mode, 'fast7_mode': fast7_mode if fast else None,
            'shadow_leaf': shadow_leaf, 'runtime_hashes': hashes,
            'solver_core_loaded': r['solver_core_build']['loaded'] if fast else None,
            'gate_tool_sha256': r['tool_sha256'], 'environment': PINNED_ENVIRONMENT}


def _common(name: str, r: dict, root: Path, hashes: dict) -> None:
    from rt30.value_graph import PINNED_ENVIRONMENT

    from . import tb_v3, tb_v3_fast7, tb_v3_fast7g

    if r.get('format') != FORMATS[name] or r.get('verdict') != VERDICTS[name]:
        _fail(name, f"not a {VERDICTS[name]} record ({r.get('format')}, {r.get('verdict')})")
    if r.get('git_dirty') is not False or not isinstance(r.get('git_commit'), str) or not r['git_commit']:
        _fail(name, 'not an official run (clean tree, a commit)')
    if r.get('practice') != []:
        _fail(name, f"a practice run ({r.get('practice')})")
    if r.get('runtime_hashes') != hashes:
        _fail(name, 'made on other runtime hashes than this checkout\'s')
    if (r.get('engine_hash') != tb_v3.ENGINE_HASH or r.get('fast7_sources') != tb_v3_fast7.FAST7_SOURCES
            or r.get('fast7g_sources') != tb_v3_fast7g.FAST7G_SOURCES):
        _fail(name, 'made on another engine or other fast7 / fast7g sources')
    build = r.get('solver_core_build') or {}
    modules = build.get('modules')
    if (build.get('sources') != solver_core_sources() or not isinstance(modules, dict) or len(modules) != 1
            or build.get('loaded') not in modules.values() or not _hex64(build.get('loaded'))):
        _fail(name, 'the solver core was built from other sources, or the run loaded another module')
    _tree_core(name, r)
    code = r.get('worker_code')
    if (not isinstance(code, dict) or code.get('sources') != runtime_code_sources(root)
            or not _hex64(code.get('vcf_core_file'))):
        _fail(name, 'the runtime code the workers ran is not this checkout\'s (or no VCF core file digest)')
    tool = r.get('tool_sha256')
    if not _hex64(tool) or tool != _git_blob_sha256(root, r['git_commit'], TOOL):
        _fail(name, f"the tool SHA-256 is not {TOOL} at {r['git_commit'][:7]}")
    if name in CUDA_GATES:
        if r.get('models') != tb_v3.MODELS or r.get('device') != 'cuda':
            _fail(name, 'not the canonical models on CUDA')
        if r.get('environment') != PINNED_ENVIRONMENT:
            _fail(name, 'the run environment is not the pinned one')
        workers = r.get('worker_environments')
        if not isinstance(workers, list) or not workers or any(w != PINNED_ENVIRONMENT for w in workers):
            _fail(name, 'a worker ran (or captured its graph) in another environment, or none is recorded')


def _derive_seed(seed: int, *parts) -> int:
    """``run_mcts_v8_benchmark.derive_seed`` (the same formula)."""
    import hashlib
    import json

    payload = json.dumps([seed, *parts], separators=(',', ':'), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode('utf-8')).digest()[:8], 'big')


def derived_seeds(indices, seed: int = 8800, cycle: int = 1) -> list[dict]:
    return [{'index': i, 'game_seed': _derive_seed(seed, 'h7c', cycle, i),
             'opening_seed': _derive_seed(seed, 'h7c-opening', cycle, i)} for i in indices]


def run_identity(gate: str, mode: str, git: dict, hashes: dict) -> dict:
    """The identity every self-play game of a gate pass carries (``h7c_selfplay.run_identity`` for the canonical
    models on CUDA, cycle 1, seed 8800, S400, the pass's runtime hash). The gate tool writes it; this module rebuilds
    it."""
    import sys

    from . import tb_v3

    for path in (ROOT, ROOT / 'scripts'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import h7c_selfplay as selfplay

    key = {'fast6': 'fast6', 'fast6g': 'fast6g', 'fast7': 'fast7', 'fast7g': 'fast7g'}[mode]
    if gate in ('g0', 'g0g'):
        key = f'{key}_shadow'
    base = selfplay.run_identity(1, 8800, dict(tb_v3.MODELS), 'cuda')
    return {**base, 'purpose': 'measurement', 'generator_git': {'git_commit': git['git_commit'],
                                                                'git_dirty': git['git_dirty']},
            'actor_budget_factor': 8, 'actor_budget_name': 'S400',
            'budget': {'simulations': 400, 'tactical_simulations': 800}, 'runtime': mode,
            'runtime_hash': hashes[key], 'fast7_gate': gate}


def _parts_ok(counts, *, need_native: bool = True) -> bool:
    return (isinstance(counts, dict) and set(counts) == set(PARTS)
            and all(isinstance(counts[p], dict) and _count(counts[p].get('native')) and _count(counts[p].get('handled'))
                    and (not need_native or counts[p]['native'] > 0) for p in PARTS))


def _sum_parts(rows, key='fast7_counts') -> dict:
    return {p: {k: sum(r[key][p][k] for r in rows) for k in ('native', 'handled')} for p in PARTS}


def _games(name: str, rows, want: dict) -> None:
    lo, hi = want['indices']
    if (not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows) or len(rows) != hi - lo + 1
            or sorted(r.get('game_index') for r in rows) != list(range(lo, hi + 1))):
        _fail(name, f'the per-game rows are not games {lo}-{hi}, each once')
    seeds = {d['index']: (d['game_seed'], d['opening_seed']) for d in derived_seeds(range(lo, hi + 1))}
    if any((r.get('game_seed'), r.get('opening_seed')) != seeds[r['game_index']] for r in rows):
        _fail(name, 'a game was not played from its pre-registered game and opening seeds')
    if not all(_positive(r.get('plies')) for r in rows):
        _fail(name, 'a game is empty')


# ---- per gate ----------------------------------------------------------------------------------------------------
def _check_diff(r: dict, root: Path) -> None:
    import json

    games = r.get('games') or {}
    if {k: games.get(k) for k in DIFF_GAMES} != DIFF_GAMES:
        _fail('diff', 'not the pre-registered real games')
    source = json.loads((root / DIFF_GAMES['source']).read_text(encoding='utf-8'))
    raw = (source.get('raw') or {}).get('sha256')
    if not _hex64(raw) or games.get('raw_sha256') != raw:
        _fail('diff', 'the real games are not the raw file fast6 G2 names')
    parts = r.get('parts')
    if not isinstance(parts, dict) or set(parts) != set(PARTS):
        _fail('diff', 'not every part compared')
    for part in PARTS:
        p = parts[part]
        if (not isinstance(p, dict) or not _count(p.get('comparisons')) or p['comparisons'] < DIFF_MIN_COMPARISONS
                or not _positive(p.get('native')) or not _count(p.get('handled'))
                or p.get('mismatches') != 0 or p.get('board_changed') != 0):
            _fail('diff', f'{part}: fewer than {DIFF_MIN_COMPARISONS} comparisons, no native answer, a mismatch or a '
                          f'changed board ({p})')
    edges = r.get('edges')
    if not isinstance(edges, dict) or not edges or any(v != 'ok' for v in edges.values()):
        _fail('diff', f'an edge input failed ({edges})')


def _check_g0(name: str, r: dict, hashes: dict, root: Path) -> None:
    graph = name == 'g0g'
    mode = 'fast7g' if graph else 'fast7'
    games = r.get('games') or {}
    if {k: games.get(k) for k in G0_GAMES} != G0_GAMES:
        _fail(name, 'not the pre-registered games 90-109')
    rows = r.get('per_game')
    _games(name, rows, G0_GAMES)
    git = {'git_commit': r.get('git_commit'), 'git_dirty': r.get('git_dirty')}
    if r.get('identity') != run_identity(name, mode, git, hashes):
        _fail(name, 'the games carry another run identity')
    worker_sha = canonical_sha256(expected_worker(r, mode, hashes, root, fast7_mode='shadow', shadow_leaf=graph))
    for row in rows:
        shadow = row.get('shadow')
        if (not _parts_ok(row.get('fast7_counts'), need_native=False) or not isinstance(shadow, dict)
                or set(shadow) != set(PARTS)
                or not all(_count((shadow[p] or {}).get('compared')) and (shadow[p] or {}).get('mismatched') == 0
                           for p in PARTS)):
            _fail(name, f"game {row.get('game_index')}: counts missing or a shadow mismatch")
        if graph:
            c = row.get('graph') or {}
            keys = ('shadow_comparisons', 'graph_replays', 'calls', 'cache_hits', 'shadow_mismatches', 'shadow_invalid')
            if (not all(_count(c.get(k)) for k in keys)
                    or not c['shadow_comparisons'] == c['graph_replays'] == c['calls'] - c['cache_hits']
                    or c['shadow_mismatches'] or c['shadow_invalid']):
                _fail(name, f"game {row.get('game_index')}: graph comparisons, replays and cache misses disagree, or a "
                            'graph mismatch or invalid output')
        if not isinstance(row.get('pid'), str) or row.get('worker_sha256') != worker_sha:
            _fail(name, f"game {row.get('game_index')}: no worker, or a worker of another identity than the contract's")
    totals = _sum_parts(rows)
    compared = {p: sum(row['shadow'][p]['compared'] for row in rows) for p in PARTS}
    if r.get('fast7_counts') != totals or r.get('compared') != compared:
        _fail(name, 'the totals are not the sums of the per-game counts')
    if not all(totals[p]['native'] > 0 and compared[p] > 0 for p in PARTS):
        _fail(name, f'a part had no native answer or no comparison: {totals}, {compared}')
    if graph:
        by_worker: dict = {}
        for row in rows:
            w = by_worker.setdefault(row['pid'], {'shadow_comparisons': 0, 'graph_replays': 0, 'misses': 0})
            w['shadow_comparisons'] += row['graph']['shadow_comparisons']
            w['graph_replays'] += row['graph']['graph_replays']
            w['misses'] += row['graph']['calls'] - row['graph']['cache_hits']
        if (r.get('graph_by_worker') != by_worker
                or not all(w['shadow_comparisons'] == w['graph_replays'] == w['misses'] > 0
                           for w in by_worker.values())):
            _fail(name, 'per worker, the graph comparisons, replays and cache misses do not agree (or are zero)')


def _worker_identities(name: str, r: dict, passes, hashes: dict, root: Path) -> dict:
    """The worker identity of each pass rebuilt from the contract (``expected_worker``); the record's
    ``worker_identities`` must be exactly these. Returns their SHA-256, which every game entry must carry."""
    want = {mode: expected_worker(r, mode, hashes, root) for mode in passes}
    if r.get('worker_identities') != want:
        _fail(name, 'the worker identities are not the contract\'s (pass, runtimes, models, build, code, tool, '
                    'pinned environment, native, no shadow leaf)')
    return {mode: canonical_sha256(want[mode]) for mode in passes}


def _paired(name: str, r: dict, passes, games_spec: dict, hashes: dict, root: Path) -> dict:
    """Re-derive a paired self-play gate from its per-game entries: every pass has each pre-registered game once,
    from its seeds, complete, with valid counters, in a worker of the expected identity; every pass's content and
    counters equal fast6's. Returns mode -> game index -> entry."""
    s = r.get('passes')
    if not isinstance(s, dict) or set(s) != set(passes):
        _fail(name, f'passes {sorted(s or {})}, wanted {list(passes)}')
    worker_sha = _worker_identities(name, r, passes, hashes, root)
    ids = r.get('identities') or {}
    keys = sorted(set().union(*(set(i) for i in ids.values())))
    identity_sha = {mode: identity_sha256(ids.get(mode) or {}, keys) for mode in passes}
    lo, hi = games_spec['indices']
    want = list(range(lo, hi + 1))
    seeds = {d['index']: (d['game_seed'], d['opening_seed']) for d in derived_seeds(want)}
    by: dict = {}
    for mode in passes:
        games = (s[mode] or {}).get('games')
        if (not isinstance(games, list) or not all(isinstance(e, dict) for e in games)
                or sorted(e.get('game_index') for e in games) != want):
            _fail(name, f'{mode}: the per-game entries are not games {lo}-{hi}, each once')
        for e in games:
            i = e['game_index']
            if ((e.get('game_seed'), e.get('opening_seed')) != seeds[i] or not _positive(e.get('plies'))
                    or e.get('truncated') is not False or e.get('counters_valid') is not True
                    or not all(_hex64(e.get(k)) for k in ('content_sha256', 'counters_sha256', 'worker_sha256'))
                    or not isinstance(e.get('pid'), str) or not _count(e.get('graph_replays'))
                    or not _parts_ok(e.get('fast7_counts'), need_native=False)):
                _fail(name, f'{mode}: game {i} is not from its seeds, complete, with valid counters and counts')
            if e['worker_sha256'] != worker_sha[mode]:
                _fail(name, f'{mode}: game {i} ran in a worker of another identity')
            if e.get('identity_sha256') != identity_sha[mode]:
                _fail(name, f'{mode}: game {i} carries another run identity than its pass\'s')
        by[mode] = {e['game_index']: e for e in games}
    for mode in passes:
        differ = [i for i in want if (by[mode][i]['content_sha256'], by[mode][i]['counters_sha256'])
                  != (by['fast6'][i]['content_sha256'], by['fast6'][i]['counters_sha256'])]
        if differ:
            _fail(name, f'{mode}: games {differ} differ from fast6 (content or tree counters)')
        if s[mode].get('same_as_fast6') != len(want):
            _fail(name, f'{mode}: the stored count of games equal to fast6 is not {len(want)}')
    return by


def _check_g0c(r: dict, hashes: dict, root: Path) -> None:
    games = r.get('games') or {}
    if {k: games.get(k) for k in G0C_GAMES} != G0C_GAMES:
        _fail('g0c', 'not the pre-registered games 110-119')
    git = {'git_commit': r.get('git_commit'), 'git_dirty': r.get('git_dirty')}
    if r.get('identities') != {m: run_identity('g0c', m, git, hashes) for m in G0C_PASSES}:
        _fail('g0c', 'a pass identity is not the pre-registered one')
    by = _paired('g0c', r, G0C_PASSES, G0C_GAMES, hashes, root)
    totals = _sum_parts(by['fast7'].values())
    if r.get('fast7_counts') != totals or not all(totals[p]['native'] > 0 for p in PARTS):
        _fail('g0c', f'the fast7 counts are not the per-game sums or a part had no native answer: {totals}')


def _workers_ok(name: str, mode: str, rows, pid_of) -> dict:
    """Per worker of a pass: graph replays > 0 and (fast7g) every part native > 0; returns the per-worker sums."""
    by: dict = {}
    for row in rows:
        w = by.setdefault(pid_of(row), {'graph_replays': 0, 'native': {p: 0 for p in PARTS}})
        if not _count(row.get('graph_replays')):
            _fail(name, f'{mode}: a game without its graph replay count')
        w['graph_replays'] += row['graph_replays']
        if mode == 'fast7g':
            if not _parts_ok(row.get('fast7_counts'), need_native=False):
                _fail(name, f'{mode}: a game without its fast7 counts')
            for p in PARTS:
                w['native'][p] += row['fast7_counts'][p]['native']
    for pid, w in by.items():
        if w['graph_replays'] <= 0 or (mode == 'fast7g' and not all(n > 0 for n in w['native'].values())):
            _fail(name, f'{mode}: worker {pid} made no graph replay or had a part without a native answer ({w})')
    return by


def _check_g1(r: dict, root: Path, hashes: dict) -> None:
    import json

    from . import tb_v3
    from .tb_v3_fast6_evidence import ARENA, CANDIDATE_ARM, G1_RUNS, g1_keys

    if _sha(root / ARENA) != tb_v3.ADOPTION['arena_sha256'] or r.get('arena_sha256') != tb_v3.ADOPTION['arena_sha256']:
        _fail('g1', f'{ARENA} (or the arena the record names) is not the adopting arena')
    arena = json.loads((root / ARENA).read_text(encoding='utf-8'))
    e_runs = sorted(sha for path, sha in arena['runs'].items() if Path(path).name.startswith('e_'))
    runs = r.get('runs')
    if not isinstance(runs, dict) or sorted(runs.values()) != e_runs or e_runs != sorted(G1_RUNS):
        _fail('g1', 'the replayed runs are not the two E runs of the arena')
    games, moves = arena['arms'][CANDIDATE_ARM]['games'], arena['report']['e4v2_steps']['moves']
    s = r.get('summary') or {}
    if (games, moves) != (G1_GAMES, G1_MOVES) or (s.get('games'), s.get('moves')) != (G1_GAMES, G1_MOVES):
        _fail('g1', f"{s.get('games')} games / {s.get('moves')} moves, wanted {G1_GAMES} / {G1_MOVES}")
    for key in ('paired_move_mismatches', 'paired_record_mismatches', 'counter_problems', 'worker_mismatch_games'):
        if s.get(key) != []:
            _fail('g1', f'{key}: {s.get(key)}')
    rows = s.get('rows')
    if (not isinstance(rows, list) or len(rows) != G1_GAMES or not all(isinstance(x, dict) for x in rows)
            or len({(x.get('key'), x.get('run_sha256')) for x in rows}) != G1_GAMES
            or any({x.get('key') for x in rows if x.get('run_sha256') == sha} != g1_keys(sha) for sha in G1_RUNS)
            or any(sum(x.get('moves') or 0 for x in rows if x.get('run_sha256') == sha) != want['moves']
                   for sha, want in G1_RUNS.items())
            or not all(_positive(x.get('moves')) and all(isinstance(x.get(m), dict) for m in G1_PASSES)
                       for x in rows)):
        _fail('g1', 'the per-game rows are not every game key of both runs with their moves and both passes')
    worker_sha = _worker_identities('g1', r, G1_PASSES, hashes, root)
    for x in rows:
        a, b = x['fast6'], x['fast7g']
        for mode, e in (('fast6', a), ('fast7g', b)):
            if (e.get('moves') != x['moves'] or e.get('counter_problems') != [] or not isinstance(e.get('pid'), str)
                    or not all(_hex64(e.get(k)) for k in ('records_sha256', 'played_sha256', 'worker_sha256'))):
                _fail('g1', f"{mode}: game {x['key']} lacks a counter, its moves or its record SHA-256")
            if e['worker_sha256'] != worker_sha[mode]:
                _fail('g1', f"{mode}: game {x['key']} ran in a worker of another identity")
        if a['played_sha256'] != b['played_sha256'] or a['records_sha256'] != b['records_sha256']:
            _fail('g1', f"game {x['key']}: fast7g differs from fast6 (moves or records)")
        if (x.get('graph_replays'), x.get('fast7_counts')) != (b.get('graph_replays'), b.get('fast7_counts')):
            _fail('g1', f"game {x['key']}: the row's graph replays or fast7 counts are not its fast7g entry's")
    by = _workers_ok('g1', 'fast7g', [x['fast7g'] for x in rows], lambda e: e['pid'])
    if s.get('fast7g_workers') != by:
        _fail('g1', 'the per-worker sums are not those of the rows')


def _check_g2(r: dict, hashes: dict, root: Path) -> None:
    games = r.get('games') or {}
    if {k: games.get(k) for k in G2_GAMES} != G2_GAMES or r.get('workers') != G2_WORKERS:
        _fail('g2', 'not the pre-registered games or workers')
    lo, hi = G2_GAMES['indices']
    if games.get('derived') != derived_seeds(range(lo, hi + 1)):
        _fail('g2', 'the derived seeds are not those of seed 8800, cycle 1, games 10-69')
    if r.get('failure') is not None:
        _fail('g2', f"correctness failure {r.get('failure')}")
    git = {'git_commit': r.get('git_commit'), 'git_dirty': r.get('git_dirty')}
    if r.get('identities') != {m: run_identity('g2', m, git, hashes) for m in G2_PASSES}:
        _fail('g2', 'a pass identity is not the pre-registered one')
    by = _paired('g2', r, G2_PASSES, G2_GAMES, hashes, root)
    passes = r['passes']
    n = hi - lo + 1
    for mode in G2_PASSES:
        p = passes[mode]
        entries = list(by[mode].values())
        games_by: dict = {}
        for e in entries:
            games_by[e['pid']] = games_by.get(e['pid'], 0) + 1
        if (p.get('game_count') != n or p.get('bad_time_games') != [] or not _finite(p.get('wall_seconds'))
                or not p['wall_seconds'] > 0):
            _fail('g2', f'{mode}: not 60 games with finite times')
        if len(games_by) != G2_WORKERS or p.get('games_by_worker') != dict(sorted(games_by.items())):
            _fail('g2', f'{mode}: not 8 workers each with games, as the per-game entries give ({games_by})')
        if not all(e.get('checks') == 1 and e.get('agents') == 2 for e in entries):
            _fail('g2', f'{mode}: a game without exactly one runtime check and two agents inside the timing')
        checks = p.get('runtime_checks')
        if (not isinstance(checks, dict) or checks.get('per_game') != 1 or checks.get('agents_per_game') != 2
                or checks.get('games') != n):
            _fail('g2', f'{mode}: the stored runtime checks are not one check and two agents per game')
    for mode in GRAPH_PASSES:
        got = _workers_ok('g2', mode, by[mode].values(), lambda e: e['pid'])
        if passes[mode].get('workers') != got:
            _fail('g2', f'{mode}: the per-worker sums are not those of the per-game entries')
    speedup = r.get('speedup')
    wall = {m: passes[m]['wall_seconds'] for m in G2_PASSES}
    if not _finite(speedup) or abs(wall['fast6g'] / wall['fast7g'] - speedup) > 1e-9 * max(1.0, speedup):
        _fail('g2', 'the speed-up is not wall fast6g / wall fast7g')
    if r.get('speed_verdict') != speed_verdict(speedup):
        _fail('g2', 'the speed verdict is not the pre-registered one of its speed-up')
    vs6 = r.get('speedup_vs_fast6')
    if not _finite(vs6) or abs(wall['fast6'] / wall['fast7g'] - vs6) > 1e-9 * max(1.0, vs6):
        _fail('g2', 'the reported speed-up over fast6 is not wall fast6 / wall fast7g')


def _raw_lines(name: str, record: dict, path) -> list:
    import gzip
    import hashlib
    import json

    raw = record.get('raw')
    data = Path(path).read_bytes() if Path(path).is_file() else None
    if data is None:
        _fail(name, f'the raw file {path} is missing')
    if not isinstance(raw, dict) or hashlib.sha256(data).hexdigest() != raw.get('sha256'):
        _fail(name, f'{path} is not the raw file the record names (SHA-256)')
    try:
        return [json.loads(line) for line in gzip.decompress(data).decode('utf-8').splitlines()]
    except (OSError, ValueError):
        _fail(name, f'{path} is not a gzip file of JSON lines')


def raw_expected(name: str) -> dict:
    """The passes and games a raw file must hold, from this contract: pass -> the game identifiers."""
    if name == 'g1':
        from .tb_v3_fast6_evidence import G1_RUNS, g1_keys

        keys = sorted((key, sha) for sha in G1_RUNS for key in g1_keys(sha))
        return {mode: keys for mode in G1_PASSES}
    spec, passes = {'g0c': (G0C_GAMES, G0C_PASSES), 'g2': (G2_GAMES, G2_PASSES)}[name]
    lo, hi = spec['indices']
    return {mode: list(range(lo, hi + 1)) for mode in passes}


def verify_raw(name: str, record: dict, path) -> None:
    """Rebuild every per-game entry of a paired gate record from its raw file (the SHA-256 the record names): the file
    holds exactly the contract's passes and games, each once, and the rebuilt entries are the record's."""
    if name not in RAW_GATES:
        raise ValueError(f'gate {name!r} keeps no raw file')
    lines = _raw_lines(name, record, path)
    want = raw_expected(name)
    if not all(isinstance(x, dict) and x.get('pass') in want for x in lines):
        _fail(name, f'a raw line without a pass of the contract ({sorted(want)})')
    try:
        ident = (lambda x: (x['key'], x['run_sha256'])) if name == 'g1' else (lambda x: x['row']['game_index'])
        by: dict = {mode: {} for mode in want}
        for x in lines:
            i = ident(x)
            if i in by[x['pass']]:
                _fail(name, f"the raw file holds {x['pass']} game {i} twice")
            by[x['pass']][i] = {k: v for k, v in x.items() if k != 'pass'}
        for mode, ids in want.items():
            if sorted(by[mode]) != ids:
                _fail(name, f'the raw file does not hold exactly the {len(ids)} games of {mode}')
        if name == 'g1':
            rows = (record.get('summary') or {}).get('rows') or []
            stored = {(x['key'], x['run_sha256']): x for x in rows}
            if sorted(stored) != want['fast6'] or len(stored) != len(rows):
                _fail(name, 'the record\'s rows are not the contract\'s games, each once')
            for mode, ids in want.items():
                if any(g1_entry(by[mode][i]) != stored[i][mode] for i in ids):
                    _fail(name, f'{mode}: an entry rebuilt from the raw file is not the record\'s')
        else:
            keys = sorted(set().union(*(set(i) for i in (record.get('identities') or {}).values())))
            passes = record.get('passes') or {}
            for mode, ids in want.items():
                got = [game_entry(by[mode][i], keys) for i in ids]
                if got != (passes.get(mode) or {}).get('games'):
                    _fail(name, f'{mode}: the entries rebuilt from the raw file are not the record\'s')
    except (KeyError, TypeError, AttributeError):
        _fail(name, 'a raw line or a record entry lacks a field of its game')


def verify_record(name: str, record: dict, root: Path, hashes: dict, prior_of) -> None:
    """One gate record re-derived on its own and linked to the earlier gates: ``prior_of(earlier)`` gives the
    ``{'sha256': ...}`` the record must name (the gate tool before the next gate; the checks from committed files)."""
    if name not in GATES:
        raise ValueError(f'gate {name!r}')
    if not isinstance(record, dict):
        _fail(name, 'not a record')
    _common(name, record, root, hashes)
    {'diff': lambda: _check_diff(record, root), 'g0': lambda: _check_g0('g0', record, hashes, root),
     'g0g': lambda: _check_g0('g0g', record, hashes, root), 'g0c': lambda: _check_g0c(record, hashes, root),
     'g1': lambda: _check_g1(record, root, hashes), 'g2': lambda: _check_g2(record, hashes, root)}[name]()
    prior = record.get('prior')
    if not isinstance(prior, dict) or set(prior) != set(PRIOR[name]):
        _fail(name, f'the record does not name exactly the earlier gates {PRIOR[name]}')
    for earlier in PRIOR[name]:
        want = prior_of(earlier)
        if (not isinstance(want, dict) or not _hex64(want.get('sha256'))
                or (prior[earlier] or {}).get('sha256') != want['sha256']):
            _fail(name, f'it ran after another {earlier} record than the one it is checked with')


def _check(names, root: Path | None) -> dict:
    root = Path(root) if root is not None else ROOT
    hashes = runtime_hashes()
    load = {name: _load(root, name, EVIDENCE[name]) for name in names}
    for name, record in load.items():
        verify_record(name, record, root, hashes, lambda earlier: {'sha256': _sha(root / EVIDENCE[earlier])})
    return {'runtime_hashes': hashes, 'commits': {k: v['git_commit'] for k, v in load.items()}, 'records': load}


def check_fast7_evidence(root: Path | None = None) -> dict:
    """Raise unless the committed G0-a / G0-b (fast7) / G0-c records pass on this checkout."""
    out = _check(('diff', 'g0', 'g0c'), root)
    return {'runtime_hashes': out['runtime_hashes'], 'commits': out['commits']}


def check_fast7g_evidence(root: Path | None = None) -> dict:
    """Raise unless all six committed records pass on this checkout (the correctness of fast7g)."""
    out = _check(GATES, root)
    g2 = out['records']['g2']
    return {'runtime_hashes': out['runtime_hashes'], 'commits': out['commits'], 'g2_speedup': g2['speedup'],
            'g2_speed_verdict': g2['speed_verdict'], 'g2_speedup_vs_fast6': g2['speedup_vs_fast6']}


def check_fast7g_adoption(root: Path | None = None) -> dict:
    """Raise unless ``adoption.json`` adopts fast7g for the committed G2 record (module doc)."""
    root = Path(root) if root is not None else ROOT
    g2 = _load(root, 'g2', EVIDENCE['g2'])
    a = _load(root, 'adoption', ADOPTION)
    if a.get('format') != ADOPTION_FORMAT or a.get('g2_sha256') != _sha(root / EVIDENCE['g2']):
        _fail('adoption', 'not an adoption record of the committed G2 record')
    if a.get('speed_verdict') != g2.get('speed_verdict') or a.get('speedup') != g2.get('speedup'):
        _fail('adoption', "the speed verdict or speed-up is not the G2 record's")
    if not _finite(g2.get('speedup')) or g2.get('speed_verdict') != speed_verdict(g2['speedup']):
        _fail('adoption', 'the G2 speed verdict is not the one of its speed-up')
    records = {name: _load(root, name, EVIDENCE[name]) for name in RAW_GATES}
    want_raw = {name: (records[name].get('raw') or {}).get('sha256') for name in RAW_GATES}
    if not all(_hex64(v) for v in want_raw.values()) or a.get('raw_verified') != want_raw:
        _fail('adoption', 'the adoption does not name the raw files of G0-c, G1 and G2 it verified (fast7_gate.py '
                          'adopt)')
    verdict, decision, by = a.get('speed_verdict'), a.get('decision'), a.get('decided_by')
    if decision != 'adopt':
        _fail('adoption', f'fast7g is not adopted ({decision!r})')
    if verdict == 'SPEED_PASS':
        if by not in ('rule', 'user'):
            _fail('adoption', f'decided by {by!r}')
    elif verdict == 'SPEED_MARGINAL':
        if by != 'user' or not isinstance(a.get('user_decision'), str) or not a['user_decision']:
            _fail('adoption', "SPEED_MARGINAL is adopted only by the user's recorded decision")
    else:
        _fail('adoption', f'{verdict} is never adopted')
    return {'speed_verdict': verdict, 'speedup': a['speedup'], 'decided_by': by}
