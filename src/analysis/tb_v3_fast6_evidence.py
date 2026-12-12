"""The certification of TB-V3 / fast6 on CUDA by its gate records (V9-FAST6-1; docs/h7r/v9/V9-FAST6-1-draft.md, §6).

``check_fast6_evidence`` raises unless the four records (G0-b shadow run, G0-c candidate differential, G1 arena
replay, G2 paired timing) are committed (the file equals the one at HEAD), all passes, all official (clean tree, a
commit, no practice reason) and all made on exactly this checkout's ``tb_v3_fast6.runtime_hash('cuda')`` with the
fast6 sources and a tree core built from them. Per record it also checks the tool (its SHA-256 equals the tool file at
the record's commit), the inputs by content (the timing positions, the corpus, the arena and its E runs, the
canonical models, the G0-b tree positions and record) and the work actually done (positions, comparisons, games and
moves counted against the inputs; every pass of G2 complete, equal and on its own runtime; a finite ratio that is
the one its sums give). A tool that uses fast6 calls it first and stops when it raises.

Not in the runtime hash (the records name that hash; this file reads them): it is locked by AGENTS.md section 1.
``tb_v3_fast6`` keeps no certification constant.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = 'docs/h7r/v9/V9-FAST6-1'
EVIDENCE = {'g0_shadow': f'{DIRECTORY}/g0_shadow.json', 'g0_candidates': f'{DIRECTORY}/g0_candidates.json',
            'g1': f'{DIRECTORY}/g1.json', 'g2': f'{DIRECTORY}/g2.json'}
TOOLS = {'g0_shadow': 'scripts/fast6_g0.py', 'g0_candidates': 'scripts/fast6_g0.py', 'g1': 'scripts/fast6_g1.py',
         'g2': 'scripts/fast6_g2.py'}
FORMATS = {'g0_shadow': 'v9-fast6-g0-shadow-v1', 'g0_candidates': 'v9-fast6-g0-candidates-v1',
           'g1': 'v9-fast6-g1-v1', 'g2': 'v9-fast6-g2-v1'}
VERDICTS = {'g0_shadow': 'G0B_PASS', 'g0_candidates': 'G0C_PASS', 'g1': 'G1_PASS', 'g2': 'G2_PASS'}
TIMING_POSITIONS = 'docs/h7/h7_timing_positions.json'
CORPUS = ('docs/h7/h7_timing_positions.json', 'docs/h7/h7_e4v2_costtest_positions.json')
ARENA = 'docs/h7/h7_e4v2_arena.json'
CANDIDATE_ARM = 'puct_value_vct2_50k_tt_e4v2'
RANDOM_POSITIONS = 200_000
G2_PASSES = ('fast5', 'fast6', 'lazy', 'candidates')
G2_GAME_COUNT = 60
G2_GAMES = {'seed': 8800, 'cycle': 1, 'indices': [10, 69]}
G2_WORKERS = 6
G2_THRESHOLD = 0.60
# The E runs of the arena by SHA-256 (the names in tb_v3.ADOPTION's arena): games and own (V8) moves of each. The
# arena records 200 games / 3,201 moves in all (report.e4v2_steps); the split by seed was read from the two run files
# in the code review (T-010) and G1 records it from its inputs again (run_counts), so a wrong constant fails closed.
G1_RUNS = {'aa8366761d49dac4c5b1406749103c1c502bb724e448a0c0a768f8e2744d00a7': {'games': 100, 'moves': 1708},
           '9c1b3db7ea775e2a8e0d2dbd61493588a36e9c2089d400b62065f5173303e148': {'games': 100, 'moves': 1493}}
G1_SEEDS = {'aa8366761d49dac4c5b1406749103c1c502bb724e448a0c0a768f8e2744d00a7': 8441,
            '9c1b3db7ea775e2a8e0d2dbd61493588a36e9c2089d400b62065f5173303e148': 8442}
# The game keys of an E run: 50 pairs, both colours (the same keys as docs/h7/tb_v3_fast5_g1.json).
G1_KEY = 'puct_value_vct2_50k_tt_e4v2[puct_c=1.5]@v8:full/{seed}/{pair}/{colour}'


def g1_keys(sha: str) -> set:
    return {G1_KEY.format(seed=G1_SEEDS[sha], pair=pair, colour=colour)
            for pair in range(50) for colour in ('black', 'white')}
TREE_MODULE_SUFFIXES = ('.so', '.pyd')  # a native extension module
JOURNALED = ('g0_shadow', 'g0_candidates', 'g1')  # the records of a resumable run carry its fingerprint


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
    raise RuntimeError(f'fast6 evidence: {name}: {why}')


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _zero(value) -> bool:
    return type(value) is int and value == 0


def _positive(value) -> bool:
    return type(value) is int and value > 0


def _finite(value) -> bool:
    import math

    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _hex64(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in '0123456789abcdef' for ch in value)


def _positions(path: Path) -> int:
    import json

    return len(json.loads(path.read_text(encoding='utf-8'))['positions'])


def _position_ids(path: Path) -> list:
    import json

    return [p['id'] for p in json.loads(path.read_text(encoding='utf-8'))['positions']]


def _common(name: str, r: dict, root: Path, runtime_hash: str) -> None:
    from . import tb_v3, tb_v3_fast6

    if r.get('format') != FORMATS[name] or r.get('verdict') != VERDICTS[name]:
        _fail(name, f"not a {VERDICTS[name]} record ({r.get('format')}, {r.get('verdict')})")
    if r.get('git_dirty') is not False or not isinstance(r.get('git_commit'), str) or not r['git_commit']:
        _fail(name, 'not an official run (clean tree, a commit)')
    if r.get('practice') != []:
        _fail(name, f"a practice run ({r.get('practice')})")
    fp = r.get('fingerprint')
    if name in JOURNALED:
        if not isinstance(fp, dict):
            _fail(name, 'no fingerprint (the identity of the rows it was summed from)')
        if ({k: fp.get(k) for k in ('git_commit', 'git_dirty', 'practice', 'runtime_hash', 'engine_hash',
                                    'fast6_sources', 'tree_core_build')}
                != {'git_commit': r['git_commit'], 'git_dirty': False, 'practice': [], 'runtime_hash': runtime_hash,
                    'engine_hash': r.get('engine_hash'), 'fast6_sources': r.get('fast6_sources'),
                    'tree_core_build': r.get('tree_core_build')}):
            _fail(name, 'rows of another run (the fingerprint names another git state, practice or runtime)')
    elif fp is not None:
        _fail(name, 'a fingerprint on a record that has no resume rows')
    if r.get('runtime_hash') != runtime_hash:
        _fail(name, 'made on another fast6 runtime hash')
    if r.get('engine_hash') != tb_v3.ENGINE_HASH or r.get('fast6_sources') != tb_v3_fast6.FAST6_SOURCES:
        _fail(name, 'made on another engine or other fast6 sources')
    want = {'tree_core.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/treecore/tree_core.c'],
            'forbidden.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/native/forbidden.c']}
    build = r.get('tree_core_build') or {}
    modules = build.get('modules')
    if build.get('sources') != want or not isinstance(modules, dict) or len(modules) != 1:
        _fail(name, 'the tree core was built from other sources (or no module digest)')
    (module, digest), = modules.items()
    if (not isinstance(module, str) or not module.startswith('_tree_core.') or not module.endswith(TREE_MODULE_SUFFIXES)
            or '/' in module or '\\' in module or not _hex64(digest)):
        _fail(name, f'the build names no tree core module digest ({module!r}: {digest!r})')
    if build.get('loaded') != digest:
        _fail(name, 'the tree core the run loaded is not the module of the build record')
    tool = (fp or {}).get('tool_sha256') if name in JOURNALED else r.get('tool_sha256')
    if name in JOURNALED and r.get('tool_sha256') not in (None, tool):
        _fail(name, 'two tool SHA-256 in one record')
    if not _hex64(tool) or tool != _git_blob_sha256(root, r['git_commit'], TOOLS[name]):
        _fail(name, f"the tool SHA-256 is not {TOOLS[name]} at {r['git_commit'][:7]}")


def _check_shadow(s: dict, root: Path) -> None:
    from . import tb_v3

    fp = s.get('fingerprint') or {}
    timing = _sha(root / TIMING_POSITIONS)
    if (timing is None or fp.get('stand_in') is not False or fp.get('models') != tb_v3.MODELS
            or fp.get('device') != 'cuda' or fp.get('stride') != 1 or fp.get('limit') is not None
            or fp.get('budgets') != ['arena', 's400'] or fp.get('positions_sha256') != timing):
        _fail('g0_shadow', 'not every timing position at both budgets with the canonical models on CUDA')
    counts = ('move_mismatch', 'tree_mismatch', 'stats_mismatch', 'counter_mismatch', 'candidate_mismatch',
              'mismatch_count')
    if not all(_zero(s.get(k)) for k in counts) or not _positive(s.get('searches')) \
            or not _positive(s.get('lazy_native')):
        _fail('g0_shadow', 'mismatches, no tree search or no native candidate call')
    ids = _position_ids(root / TIMING_POSITIONS)
    total = len(ids)
    if s.get('positions') != total or s.get('positions_in_input') != total:
        _fail('g0_shadow', f"{s.get('positions')} positions played, the timing file has {total}")
    rows = s.get('per_position')
    if (not isinstance(rows, list) or [r.get('id') if isinstance(r, dict) else None for r in rows] != ids
            or not all(_count(r.get('searches')) and _count(r.get('lazy_candidate_calls'))
                       and _zero(r.get('mismatch_count')) for r in rows)
            or sum(r['searches'] for r in rows) != s['searches']
            or sum(r['lazy_candidate_calls'] for r in rows) != s.get('lazy_candidate_calls')
            or not _count(s.get('lazy_fallback'))
            or s['lazy_native'] + s['lazy_fallback'] != s['lazy_candidate_calls']):
        _fail('g0_shadow', 'the per-position rows are not every timing position, or do not give the totals')
    tree = s.get('tree_positions') or {}
    if not _positive(tree.get('count')) or not isinstance(tree.get('sha256'), str) or len(tree['sha256']) != 64:
        _fail('g0_shadow', 'no tree positions written for G0-c')


def _check_candidates(c: dict, s: dict, root: Path) -> None:
    inputs = c.get('inputs') or {}
    corpus = [root / p for p in CORPUS]
    if any(_sha(p) is None for p in corpus):
        _fail('g0_candidates', 'a corpus file is missing in this checkout')
    corpus_count = sum(_positions(p) for p in corpus)
    alternates = RANDOM_POSITIONS // 10
    fp = c['fingerprint']
    if (fp.get('random') != RANDOM_POSITIONS or fp.get('tree_positions_sha256') != s['tree_positions']['sha256']
            or fp.get('shadow_record_sha256') != _sha(root / EVIDENCE['g0_shadow'])
            or fp.get('corpus_sha256') != inputs.get('corpus_sha256')):
        _fail('g0_candidates', 'the fingerprint of its rows names other inputs than the record')
    if (inputs.get('tree_positions_sha256') != s['tree_positions']['sha256']
            or inputs.get('tree_positions') != s['tree_positions']['count']
            or inputs.get('shadow_record_sha256') != _sha(root / EVIDENCE['g0_shadow'])
            or inputs.get('random') != RANDOM_POSITIONS or inputs.get('random_alternates') != alternates
            or inputs.get('corpus_positions') != corpus_count  # the corpus by content (the paths are the runner's)
            or sorted((inputs.get('corpus_sha256') or {}).values()) != sorted(_sha(p) for p in corpus)):
        _fail('g0_candidates', "not G0-b's tree positions, 200,000 random positions and the corpus")
    counts = c.get('counts') or {}
    wanted = {'random': RANDOM_POSITIONS, 'random_other': alternates, 'corpus': corpus_count,
              'tree': s['tree_positions']['count']}
    for kind, number in wanted.items():
        got = counts.get(kind) or {}
        if got.get('items') != number or not _zero(got.get('mismatches')):
            _fail('g0_candidates', f"{kind}: {got.get('items')} positions compared ({number} wanted) or mismatches")
        if not all(_count(got.get(k)) for k in ('native', 'fallback', 'exceptional')) \
                or got['native'] + got['fallback'] + got['exceptional'] != number:
            _fail('g0_candidates', f'{kind}: the native / fallback / exceptional counts do not add up')
    if set(counts) != set(wanted) or not _zero(c.get('mismatches')) \
            or not sum(counts[k]['native'] for k in wanted):
        _fail('g0_candidates', 'positions differ, other kinds, or no native answer')


def _check_g1(g1: dict, root: Path) -> None:
    import json
    from pathlib import Path as _Path

    from . import tb_v3

    arena_path = root / ARENA
    if _sha(arena_path) != tb_v3.ADOPTION['arena_sha256']:
        _fail('g1', f'{ARENA} is not the adopting arena')
    arena = json.loads(arena_path.read_text(encoding='utf-8'))
    e_runs = sorted(sha for path, sha in arena['runs'].items() if _Path(path).name.startswith('e_'))
    runs = g1.get('runs')
    if not isinstance(runs, dict) or sorted(runs.values()) != e_runs or len(e_runs) != 2:
        _fail('g1', 'the replayed runs are not the E runs of the arena')
    fp = g1['fingerprint']
    if (fp.get('runs') != e_runs or fp.get('arena_sha256') != g1.get('arena_sha256')
            or fp.get('models') != g1.get('models') or fp.get('device') != g1.get('device')):
        _fail('g1', 'the fingerprint of its rows names other runs, another arena, other models or another device')
    if sorted(G1_RUNS) != e_runs or g1.get('run_counts') != G1_RUNS:
        _fail('g1', f"the games and moves per run are not {G1_RUNS} ({g1.get('run_counts')})")
    summary = g1.get('tb_v3_fast6') or {}
    games, moves = arena['arms'][CANDIDATE_ARM]['games'], arena['report']['e4v2_steps']['moves']
    if (g1.get('arena_sha256') != tb_v3.ADOPTION['arena_sha256'] or g1.get('models') != tb_v3.MODELS
            or g1.get('device') != 'cuda' or summary.get('games') != games or summary.get('moves') != moves
            or summary.get('moves_matched') != moves or not _zero(summary.get('record_mismatch_moves'))
            or summary.get('move_mismatches') != [] or summary.get('decision_mismatches') != []):
        _fail('g1', 'not every move of the adopting arena with the canonical models on CUDA, or mismatches')
    rows = g1.get('rows')
    counters = ('nn_calls', 'nn_calls_recorded', 'prior_fallbacks', 'prior_fallbacks_recorded')
    if (not isinstance(rows, list) or len(rows) != games or not all(isinstance(r, dict) for r in rows)
            or len({(r.get('key'), r.get('run_sha256')) for r in rows}) != games
            or {r.get('run_sha256') for r in rows} != set(e_runs)
            or not all(_positive(r.get('moves')) and r.get('move_mismatch') == [] and r.get('decision_mismatch') == []
                       and r.get('record_mismatch') == [] and all(_count(r.get(k)) for k in counters)
                       and r['nn_calls'] <= r['nn_calls_recorded']
                       and r['prior_fallbacks'] <= r['prior_fallbacks_recorded']
                       for r in rows)
            or sum(r['moves'] for r in rows) != moves
            or any({r['key'] for r in rows if r['run_sha256'] == sha} != g1_keys(sha) for sha in G1_RUNS)
            or any(sum(1 for r in rows if r['run_sha256'] == sha) != want['games']
                   or sum(r['moves'] for r in rows if r['run_sha256'] == sha) != want['moves']
                   for sha, want in G1_RUNS.items())
            or any(sum(r[k] for r in rows) != summary.get(k) for k in counters)):
        _fail('g1', 'the per-game rows are not every game key of both runs, or do not give the summary')


def _check_g2(g2: dict, runtime_hash: str) -> None:
    from . import tb_v3, tb_v3_fast5

    games = g2.get('games') or {}
    ratio = g2.get('tree_ratio')
    if ({k: games.get(k) for k in G2_GAMES} != G2_GAMES or g2.get('workers') != G2_WORKERS
            or g2.get('models') != tb_v3.MODELS or g2.get('device') != 'cuda' or g2.get('threshold') != G2_THRESHOLD
            or not _finite(ratio) or not 0 < ratio <= G2_THRESHOLD or g2.get('failure') is not None):
        _fail('g2', 'not the pre-registered games, workers, models or threshold, or the ratio is not within it')
    identities = g2.get('identities') or {}
    wanted = {'fast5': ('fast5', tb_v3_fast5.runtime_hash('cuda'), None),
              'fast6': ('fast6', runtime_hash, None),
              'lazy': ('fast6-diagnostic', runtime_hash, ['lazy']),
              'candidates': ('fast6-diagnostic', runtime_hash, ['candidates'])}
    if set(identities) != set(G2_PASSES) or any(
            (identities[m].get('runtime'), identities[m].get('runtime_hash'), identities[m].get('diagnostic_parts'))
            != want for m, want in wanted.items()):
        _fail('g2', 'the passes did not carry fast5, fast6 and its two diagnostics on these runtimes')
    passes = g2.get('passes') or {}
    if set(passes) != set(G2_PASSES):
        _fail('g2', f'passes {sorted(passes)}, wanted {list(G2_PASSES)}')
    for mode in G2_PASSES:
        p = passes[mode]
        if (p.get('complete') is not True or p.get('games') != G2_GAME_COUNT or p.get('same_as_fast5') != G2_GAME_COUNT
                or p.get('identity_mismatch_games') != [] or p.get('worker_mismatch_games') != []
                or p.get('bad_time_games') != [] or p.get('differences') != {}
                or not _finite(p.get('tree_seconds')) or not p['tree_seconds'] > 0):
            _fail('g2', f'{mode}: not 60 complete games equal to fast5 on its own runtime with finite times')
    if abs(passes['fast6']['tree_seconds'] / passes['fast5']['tree_seconds'] - ratio) > 1e-9 * max(1.0, ratio):
        _fail('g2', 'the ratio is not the one the tree move sums give')


def check_fast6_evidence(root: Path | None = None) -> dict:
    """Raise unless the committed G0-b / G0-c / G1 / G2 records pass on exactly this fast6 runtime (CUDA)."""
    import json

    from . import tb_v3_fast6

    root = Path(root) if root is not None else ROOT
    tb_v3_fast6.check_sources()
    runtime_hash = tb_v3_fast6.runtime_hash('cuda')
    load = {}
    for name, rel in EVIDENCE.items():
        if not (root / rel).is_file():
            _fail(name, f'{rel} is missing')
        if not _committed(root, rel):
            _fail(name, f'{rel} is not the committed record (git show HEAD:{rel})')
        try:
            load[name] = json.loads((root / rel).read_text(encoding='utf-8'))
        except ValueError:
            _fail(name, f'{rel} is not JSON')
        if not isinstance(load[name], dict):
            _fail(name, f'{rel} is not a record')
        _common(name, load[name], root, runtime_hash)
    s, c, g1, g2 = load['g0_shadow'], load['g0_candidates'], load['g1'], load['g2']
    _check_shadow(s, root)
    _check_candidates(c, s, root)
    _check_g1(g1, root)
    _check_g2(g2, runtime_hash)
    return {'runtime_hash_cuda': runtime_hash, 'g0_searches': s['searches'],
            'g0_native_calls': s['lazy_native'], 'g0c_positions': sum(v['items'] for v in c['counts'].values()),
            'g1_moves': g1['tb_v3_fast6']['moves_matched'], 'g2_tree_ratio': g2['tree_ratio'],
            'commits': {k: v['git_commit'] for k, v in load.items()}}
