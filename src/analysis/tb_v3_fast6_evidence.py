"""The certification of TB-V3 / fast6 on CUDA by its gate records (V9-FAST6-1; docs/h7r/v9/V9-FAST6-1-draft.md, §6).

``check_fast6_evidence`` raises unless the four committed records (G0-b shadow run, G0-c candidate differential,
G1 arena replay, G2 paired timing) are all passes, all official (clean tree, a commit) and all made on exactly this
checkout's ``tb_v3_fast6.runtime_hash('cuda')`` with the fast6 sources and a tree core built from them. Per record it
also checks the tool (its SHA-256 equals the tool file at the record's commit) and the inputs (the timing positions,
the arena, the canonical models, the G0-b tree positions and record). A tool that uses fast6 calls it first and stops
when it raises.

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
RANDOM_POSITIONS = 200_000
G2_GAMES = {'seed': 8800, 'cycle': 1, 'indices': [10, 69]}
G2_WORKERS = 6
G2_THRESHOLD = 0.60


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


def _fail(name: str, why: str):
    raise RuntimeError(f'fast6 evidence: {name}: {why}')


def _common(name: str, r: dict, root: Path, runtime_hash: str) -> None:
    from . import tb_v3, tb_v3_fast6

    if r.get('format') != FORMATS[name] or r.get('verdict') != VERDICTS[name]:
        _fail(name, f"not a {VERDICTS[name]} record ({r.get('format')}, {r.get('verdict')})")
    if r.get('git_dirty') is not False or not r.get('git_commit'):
        _fail(name, 'not an official run (clean tree, a commit)')
    if r.get('runtime_hash') != runtime_hash:
        _fail(name, 'made on another fast6 runtime hash')
    if r.get('engine_hash') != tb_v3.ENGINE_HASH or r.get('fast6_sources') != tb_v3_fast6.FAST6_SOURCES:
        _fail(name, 'made on another engine or other fast6 sources')
    want = {'tree_core.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/treecore/tree_core.c'],
            'forbidden.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/native/forbidden.c']}
    if (r.get('tree_core_build') or {}).get('sources') != want:
        _fail(name, 'the tree core was built from other sources')
    tool = r.get('tool_sha256') or (r.get('fingerprint') or {}).get('tool_sha256')
    if not tool or tool != _git_blob_sha256(root, r['git_commit'], TOOLS[name]):
        _fail(name, f"the tool SHA-256 is not {TOOLS[name]} at {r['git_commit'][:7]}")


def check_fast6_evidence(root: Path | None = None) -> dict:
    """Raise unless the committed G0-b / G0-c / G1 / G2 records pass on exactly this fast6 runtime (CUDA)."""
    import json

    from . import tb_v3, tb_v3_fast6

    root = Path(root) if root is not None else ROOT
    tb_v3_fast6.check_sources()
    runtime_hash = tb_v3_fast6.runtime_hash('cuda')
    load = {}
    for name, rel in EVIDENCE.items():
        path = root / rel
        if not path.is_file():
            _fail(name, f'{rel} is missing')
        load[name] = json.loads(path.read_text(encoding='utf-8'))
        _common(name, load[name], root, runtime_hash)

    s = load['g0_shadow']
    fp = s.get('fingerprint') or {}
    if (fp.get('stand_in') is not False or fp.get('models') != tb_v3.MODELS or fp.get('device') != 'cuda'
            or fp.get('stride') != 1 or fp.get('limit') is not None or fp.get('budgets') != ['arena', 's400']
            or fp.get('positions_sha256') != _sha(root / TIMING_POSITIONS)):
        _fail('g0_shadow', 'not every timing position at both budgets with the canonical models on CUDA')
    counts = ('move_mismatch', 'tree_mismatch', 'stats_mismatch', 'counter_mismatch', 'candidate_mismatch')
    if any(s.get(k) != 0 for k in counts) or not s.get('searches') or not s.get('lazy_native'):
        _fail('g0_shadow', 'mismatches, no tree search or no native candidate call')

    c = load['g0_candidates']
    inputs = c.get('inputs') or {}
    if (inputs.get('tree_positions_sha256') != s['tree_positions']['sha256']
            or inputs.get('tree_positions') != s['tree_positions']['count']
            or inputs.get('shadow_record_sha256') != _sha(root / EVIDENCE['g0_shadow'])
            or inputs.get('random') != RANDOM_POSITIONS  # the corpus by content (the paths are the runner's)
            or sorted((inputs.get('corpus_sha256') or {}).values()) != sorted(_sha(root / p) for p in CORPUS)):
        _fail('g0_candidates', "not G0-b's tree positions, 200,000 random positions and the corpus")
    if c.get('mismatches') != 0:
        _fail('g0_candidates', 'positions differ')

    g1 = load['g1']
    summary = g1.get('tb_v3_fast6') or {}
    if (g1.get('arena_sha256') != tb_v3.ADOPTION['arena_sha256'] or g1.get('models') != tb_v3.MODELS
            or g1.get('device') != 'cuda' or summary.get('record_mismatch_moves') != 0
            or summary.get('move_mismatches') or summary.get('decision_mismatches')):
        _fail('g1', 'not the adopting arena with the canonical models on CUDA, or mismatches')

    g2 = load['g2']
    games = g2.get('games') or {}
    ratio = g2.get('tree_ratio')
    if ({k: games.get(k) for k in G2_GAMES} != G2_GAMES or g2.get('workers') != G2_WORKERS
            or g2.get('models') != tb_v3.MODELS or g2.get('device') != 'cuda' or g2.get('threshold') != G2_THRESHOLD
            or not isinstance(ratio, (int, float)) or ratio > G2_THRESHOLD or g2.get('failure') is not None):
        _fail('g2', 'not the pre-registered games, workers, models or threshold, or the ratio is above it')
    identities = g2.get('identities') or {}
    if (identities.get('fast6', {}).get('runtime_hash') != runtime_hash
            or identities.get('fast6', {}).get('runtime') != 'fast6'):
        _fail('g2', 'the fast6 pass did not carry this runtime')
    return {'runtime_hash_cuda': runtime_hash, 'g0_searches': s['searches'],
            'g0_native_calls': s['lazy_native'], 'g0c_positions': sum(v['items'] for v in c['counts'].values()),
            'g1_moves': summary.get('moves_matched'), 'g2_tree_ratio': ratio,
            'commits': {k: v['git_commit'] for k, v in load.items()}}
