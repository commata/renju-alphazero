"""V9-FAST7-1 gate tool (docs/h7r/v9/V9-FAST7-1-draft.md, section 6). Run only on an idle desktop (AGENTS.md 2.2).

    diff  G0-a (CPU): every part of ``rt30.fast7`` against its frozen function, compared strictly (type and repr; the
          mask by dtype, device, shape and values) and the board checked unchanged, on (1) every position of fast6
          G2's raw games 10-19 (the raw file ``docs/h7r/v9/V9-FAST6-1/g2.json`` names, by SHA-256) and up to 24
          children of each, (2) seeded random games, (3) hand-picked edges. Patterns: every cell, both players, both
          ``assume_legal``. Runs on fast4 (the frozen native forbidden classifier bound, as in production).
          DIFF_PASS: per part at least 10,000 comparisons, ``native`` >= 1, 0 mismatches, 0 changed boards, every edge
          ok.
    g0    G0-b fast7: S400 self-play, seed 8800 cycle 1 games 90-109, fast7 installed in shadow mode (every call of a
          part computes the frozen function and the C wrapper, compares them, and returns the frozen value).
    g0g   G0-b fast7g: the same games on fast7 shadow with a shadow ``GraphValueLeaf`` (graph vs eager, bit for bit):
          per game and per worker, graph comparisons = graph replays = calls - cache hits.
          G0_PASS (both): 20 complete games from their seeds, per part ``compared`` >= 1, ``native`` >= 1, 0
          mismatches (and the graph balance for g0g), every worker on the expected identity.
    g0c   G0-c: games 110-119 played twice, each pass in a fresh spawn pool: fast6, then fast7 installed natively (the
          C values used). Records (times and identity left out) and the two tree counters of every move equal;
          every part ``native`` >= 1. G0C_PASS.
    g1    G1: the E4-v2 arena (200 games, 3,201 moves) replayed at the arena budget, fast6 then fast7g (native), as
          ``scripts/fast6g_gate.py g1``; every fast7g worker with graph replays and every part ``native`` >= 1.
    g2    G2: games 10-69, 8 workers, three timed passes in fresh spawn pools (fast6, fast6g, fast7g), each timed from
          the release of all warmed workers to the last game; one runtime check per game in every pass (the gate
          builders). G2_PASS when all three are complete and equal to fast6; then speed-up = wall fast6g / wall
          fast7g (>= 1.15 SPEED_PASS, >= 1.05 SPEED_MARGINAL, else SPEED_LOW; fast6 / fast7g reported).
    verify  ``check_fast7_evidence`` and ``check_fast7g_evidence`` on the committed records.

Official runs: a clean tree, the canonical models on CUDA (not for diff), fast6 certified, the fast6 / fast6g / fast7
/ fast7g sources and fresh native cores, the pinned environment, the earlier gate records (``PRIOR``), and nothing of
the run state changed by its end; otherwise NOT_OFFICIAL (exit code 1). Records go to ``docs/h7r/v9/V9-FAST7-1/``
and are checked by ``analysis.tb_v3_fast7_evidence`` (which re-derives every verdict).
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

TOOL_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this file as the process imported it
CYCLE = 1
WORKERS = 8
G0_INDICES = range(90, 110)
G0C_INDICES = range(110, 120)
G2_INDICES = range(10, 70)
DIFF_INDICES = range(10, 20)
DIFF_CHILDREN = 24
DIFF_RANDOM_GAMES = 1000
DIFF_SEED = 20261217
COUNTERS = ('nn_calls', 'prior_fallbacks')
POLICY = 'runs/h3_policy_64x4/best.pt'
VALUE = 'runs/h6_value_head_v3/best.pt'
_W: dict = {}


def _ev():
    from analysis import tb_v3_fast7_evidence as ev

    return ev


def record_path(name: str) -> Path:
    return ROOT / _ev().EVIDENCE[name]


# --- shared: identity, models, workers ------------------------------------------------------------------------------

def runtime_identity() -> dict:
    """What every record carries: the runtime hashes of this checkout, the sources and the solver core build as this
    process loaded it."""
    from analysis import tb_v3, tb_v3_fast6, tb_v3_fast7, tb_v3_fast7g
    from rt30 import fast6, fast7
    from rt30.solvercore import build
    from rt30.treecore import build as tree_build

    info = build.build_info() or {}
    tree = tree_build.build_info() or {}
    tree_sources = {'tree_core.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/treecore/tree_core.c'],
                    'forbidden.c': tb_v3_fast6.FAST6_SOURCES['src/rt30/native/forbidden.c']}
    return {'engine_hash': tb_v3.ENGINE_HASH, 'runtime_hashes': _ev().runtime_hashes(),
            'fast7_sources': tb_v3_fast7.FAST7_SOURCES, 'fast7g_sources': tb_v3_fast7g.FAST7G_SOURCES,
            'solver_core_build': {'sources': info.get('sources'), 'modules': info.get('modules'),
                                  'loaded': fast7.LOADED_SHA256, 'python': info.get('python'),
                                  'compiler': info.get('compiler_version')},
            'tree_core_build': {'sources': tree_sources if tree.get('sources') == tree_sources else tree.get('sources'),
                                'modules': tree.get('modules'), 'loaded': fast6.LOADED_SHA256}}


def code_files() -> list[Path]:
    """The code a run depends on beyond fast6's run state."""
    from scripts import fast6_g0, fast6_g1, fast6_g2, fast6g_gate

    return [Path(__file__), Path(fast6_g0.__file__), Path(fast6_g1.__file__), Path(fast6_g2.__file__),
            Path(fast6g_gate.__file__), *(ROOT / 'src/analysis' / f for f in (
                'tb_v3_fast6g.py', 'tb_v3_fast7.py', 'tb_v3_fast7g.py', 'tb_v3_fast7_evidence.py')),
            ROOT / 'src/rt30/value_graph.py', ROOT / 'src/rt30/fast7.py', ROOT / 'src/rt30/solvercore/solver_core.c',
            ROOT / 'src/rt30/solvercore/build.py']


def _checked_load(load, policy_checkpoint, value_checkpoint):
    """``fast6_g0.load_models_checked``'s rule for another loader: the four files' SHA-256 and stat before and after."""
    from analysis import tb_v3_net
    from scripts import fast6_g0 as g0

    stats = g0._model_stats(policy_checkpoint, value_checkpoint)
    before = tb_v3_net.model_identity(policy_checkpoint, value_checkpoint)
    policy, leaf = load()
    if (tb_v3_net.model_identity(policy_checkpoint, value_checkpoint) != before
            or g0._model_stats(policy_checkpoint, value_checkpoint) != stats):
        raise RuntimeError('a model file was written or replaced while the worker loaded it')
    return policy, leaf, before


PASSES = ('fast6', 'fast6g', 'fast7', 'fast7g')
GRAPH = ('fast6g', 'fast7g')


def worker_identity(mode: str) -> dict:
    """What a worker runs on, read in the worker."""
    import torch

    from rt30 import fast7
    from rt30.value_graph import read_environment
    from scripts import fast6_g0 as g0

    leaf = _W['leaf']
    env = leaf.environment if mode in GRAPH else read_environment(torch, _W['device'])
    fast = mode in ('fast7', 'fast7g')
    return {**g0.worker_identity(_W['models']), 'pass': mode, 'fast7_mode': _W['fast7_mode'] if fast else None,
            'shadow_leaf': bool(getattr(leaf, 'shadow', False)), 'runtime_hashes': _ev().runtime_hashes(),
            'solver_core_loaded': fast7.LOADED_SHA256 if fast else None, 'gate_tool_sha256': TOOL_SHA256,
            'environment': env}


def expected_worker(mode: str, ident: dict, models, code: dict, fast7_mode: str = 'native',
                    shadow_leaf: bool = False) -> dict:
    from rt30.value_graph import PINNED_ENVIRONMENT
    from scripts import fast6_g0 as g0

    fast = mode in ('fast7', 'fast7g')
    return {'runtime_hash': ident['runtime_hashes']['fast6'], 'loaded': ident['tree_core_loaded'], 'code': code,
            'tool_sha256': g0.TOOL_SHA256, 'models': models, 'pass': mode, 'fast7_mode': fast7_mode if fast else None,
            'shadow_leaf': shadow_leaf, 'runtime_hashes': ident['runtime_hashes'],
            'solver_core_loaded': ident['solver_core_build']['loaded'] if fast else None,
            'gate_tool_sha256': TOOL_SHA256, 'environment': PINNED_ENVIRONMENT}


def init_worker(mode: str, policy_checkpoint, value_checkpoint, device, fast7_mode='native', shadow_leaf=False):
    """A fresh process on the pass's runtime and models."""
    from analysis import tb_v2_runtime, tb_v3_fast6, tb_v3_fast6g, tb_v3_fast7, tb_v3_fast7g
    from analysis.tb_v3_fast6_evidence import check_fast6_evidence
    from rt30 import fast7
    from scripts import fast6_g0 as g0

    if mode not in PASSES:
        raise ValueError(f'pass {mode!r}')
    tb_v2_runtime.install()   # fast4, then fast5 / fast6 / fast7 below
    if mode == 'fast6':
        tb_v3_fast6.install()
        policy, leaf, models = g0.load_models_checked(policy_checkpoint, value_checkpoint, device)
    elif mode == 'fast6g':
        tb_v3_fast6g.install()
        policy, leaf, models = _checked_load(
            lambda: tb_v3_fast6g.load_models(policy_checkpoint, value_checkpoint, device, shadow=False),
            policy_checkpoint, value_checkpoint)
    elif mode == 'fast7':
        tb_v3_fast7.install(fast7_mode)
        policy, leaf, models = _checked_load(
            lambda: tb_v3_fast7.load_models(policy_checkpoint, value_checkpoint, device),
            policy_checkpoint, value_checkpoint)
    else:
        tb_v3_fast7g.install(fast7_mode)
        policy, leaf, models = _checked_load(
            lambda: tb_v3_fast7g.load_models(policy_checkpoint, value_checkpoint, device, shadow=shadow_leaf),
            policy_checkpoint, value_checkpoint)
    if mode in ('fast6', 'fast6g') and not fast7.frozen_bindings():
        raise RuntimeError(f'{mode}: a fast7 part is bound in this process')
    check_fast6_evidence()
    _W.clear()
    _W.update(mode=mode, policy=policy, leaf=leaf, models=models, device=device, fast7_mode=fast7_mode,
              shadow_leaf=shadow_leaf, policy_checkpoint=policy_checkpoint, value_checkpoint=value_checkpoint,
              agents=0, checks=0)
    _W['identity'] = worker_identity(mode)


RUNTIME_CHECKS = {   # G2: once per game, at its start, inside the timing (draft section 6, "checks inside the timing")
    'fast6': "fast6_g2.make_fast6_budget_agent's checks (TB-V3 identity, models, runtime sources, fast5 / fast6 "
             'sources, fast6 bound, frozen configuration) and no fast7 part bound',
    'fast6g': 'tb_v3_fast6g._check_all (the fast6 checks, fast6g sources, arena budget, graph leaf and its '
              'environment) and no fast7 part bound',
    'fast7g': 'tb_v3_fast7g._check_all (the fast6 checks, fast7 sources, fast7 bound and its aliases, arena budget, '
              'fast7g sources, graph leaf and its environment)',
}


def runtime_check() -> None:
    """The pass's own runtime checks, once (G2 runs this at the start of every game; the agents of the game are then
    built without repeating them, ``build_s400``)."""
    from analysis import tb_v2_runtime, tb_v2_value, tb_v3, tb_v3_fast5, tb_v3_fast6, tb_v3_net, track_b_guard
    from analysis import tb_v3_fast6g, tb_v3_fast7g
    from rt30 import fast7

    w = _W
    policy, leaf, p, v = w['policy'], w['leaf'], w['policy_checkpoint'], w['value_checkpoint']
    if w['mode'] == 'fast6':
        tb_v3.check_identity()
        tb_v3_net.check_models(policy, leaf, p, v)
        track_b_guard.check_runtime_sources()
        tb_v3_fast5.check_sources()
        tb_v3_fast6.check_sources()
        tb_v3_fast6.check_bound(tb_v3_fast6.PARTS)
        if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
            raise RuntimeError('analysis.tb_v2_value is not the frozen configuration')
    elif w['mode'] == 'fast6g':
        tb_v3_fast6g._check_all(policy, leaf, p, v, shadow_allowed=False)
    elif w['mode'] == 'fast7g':
        tb_v3_fast7g._check_all(policy, leaf, p, v, w['fast7_mode'], w['shadow_leaf'])
    else:
        raise ValueError(f"G2 has no pass {w['mode']!r}")
    if w['mode'] in ('fast6', 'fast6g') and not fast7.frozen_bindings():
        raise RuntimeError(f"{w['mode']}: a fast7 part is bound in this process")
    w['checks'] += 1


def build_s400(seed: int):
    """An S400 agent on the worker's checked models, built the same way in every G2 pass
    (``tb_v3_fast7.build_s400_agent``: ``fast6_g2.make_fast6_budget_agent``'s configuration, its budget checked)."""
    from analysis import tb_v3_fast7

    w = _W
    agent = tb_v3_fast7.build_s400_agent(w['policy'], w['leaf'], seed)
    if agent.base.root_policy is not w['policy'] or agent.base.leaf_value is not w['leaf']:
        raise RuntimeError('the S400 agent does not run on the models the worker checked')
    w['agents'] += 1
    return agent


def make_agent(budget: str, seed: int):
    """The pass's agent on the worker's models, through its gate builder (its runtime checks run every time)."""
    from analysis import tb_v3_fast6, tb_v3_fast6g, tb_v3_fast7, tb_v3_fast7g

    w = _W
    w['agents'] += 1
    p, v = w['policy_checkpoint'], w['value_checkpoint']
    if w['mode'] == 'fast7g':
        return tb_v3_fast7g.make_gate_agent(budget, w['policy'], w['leaf'], seed, p, v, mode=w['fast7_mode'],
                                            shadow_allowed=w['shadow_leaf'])
    if w['mode'] == 'fast7':
        return tb_v3_fast7.make_gate_agent(budget, w['policy'], w['leaf'], seed, p, v, mode=w['fast7_mode'])
    if w['mode'] == 'fast6g':
        return tb_v3_fast6g.make_gate_agent(budget, w['policy'], w['leaf'], seed, p, v)
    if budget == 'arena':
        agent = tb_v3_fast6.make_tb_v3_fast6_agent(w['policy'], w['leaf'], seed, p, v)
        tb_v3_fast7.check_budget(agent, tb_v3_fast7.ARENA_BUDGET)
        return agent
    import h7c_arena as ar
    from scripts.fast6_g2 import make_fast6_budget_agent

    ar._MODELS[('p', p)] = w['policy']
    ar._MODELS[('v', v, w['device'])] = w['leaf']
    agent = make_fast6_budget_agent(tb_v3_fast6.PARTS, p, v, seed, w['device'])
    if agent.base.root_policy is not w['policy'] or agent.base.leaf_value is not w['leaf']:
        raise RuntimeError('the fast6 S400 agent does not run on the models the worker checked')
    tb_v3_fast7.check_budget(agent, tb_v3_fast7.S400_BUDGET)
    return agent


def snapshot() -> dict:
    """The counters of this worker now: fast7 parts (native / handled), shadow comparisons, the value leaf."""
    from rt30 import fast7

    leaf = _W['leaf']
    graph = leaf.counters() if hasattr(leaf, 'counters') else {'calls': leaf.calls, 'cache_hits': leaf.cache_hits,
                                                                'graph_replays': 0}
    shadow = fast7.shadow_counts()
    return {'fast7': fast7.counts(), 'shadow': shadow['parts'], 'examples': len(shadow['examples']), 'graph': graph}


def since(before: dict) -> dict:
    from rt30 import fast7

    now = snapshot()
    parts = {k: {p: {c: now[k][p][c] - before[k][p][c] for c in now[k][p]} for p in fast7.PARTS}
             for k in ('fast7', 'shadow')}
    graph = {k: now['graph'][k] - before['graph'][k] if isinstance(now['graph'][k], int) else now['graph'][k]
             for k in now['graph']}
    examples = fast7.shadow_counts()['examples'][before['examples']:]
    return {'fast7_counts': parts['fast7'], 'shadow': parts['shadow'], 'graph': graph,
            'graph_replays': graph.get('graph_replays', 0), 'examples': examples}


def check_common(parser, args, *, cuda: bool = True, workers: int | None = None) -> dict:
    """The preconditions of an official gate; returns git state, models, identity and code at the start."""
    from analysis import tb_v3_fast6g, tb_v3_fast7, tb_v3_fast7g, tb_v3_runtime
    from analysis.tb_v3_fast6_evidence import check_fast6_evidence
    from rt30 import fast6, fast7
    from scripts import fast6_g0 as g0

    for path in (args.output, getattr(args, 'raw_out', None)):
        if path is not None and Path(path).exists():
            parser.error(f'{path} exists')
    if cuda and (args.device != 'cuda' or tb_v3_runtime.device_kind(args.device) != 'cuda'):
        parser.error("the fast7 gates run on --device cuda (the pinned environment's device)")
    if workers is not None and args.workers != workers:
        parser.error(f'this gate runs {workers} workers')
    g0.check_runtime_files(parser)
    try:
        tb_v3_fast6g.check_sources()
        tb_v3_fast7.check_sources()
        tb_v3_fast7g.check_sources()
        tb_v3_fast7.check_build()
        check_fast6_evidence()
    except RuntimeError as exc:
        parser.error(str(exc))
    if fast7.LOADED_SHA256 is None:
        parser.error('the solver core was loaded before rt30.fast7: start a fresh process')
    git = g0.git_state()
    if git['git_dirty'] is not False and not args.allow_dirty:
        parser.error('the tree has uncommitted changes (or git is unavailable): an official gate needs a clean tree')
    out = {'git': git, 'ident': {**runtime_identity(), 'tree_core_loaded': fast6.LOADED_SHA256},
           'code': g0.code_identity(), 'practice': ['--allow-dirty'] if args.allow_dirty else []}
    inputs = list(code_files())
    if cuda:
        policy, value = str(Path(args.policy_checkpoint).resolve()), str(Path(args.value_checkpoint).resolve())
        try:
            out['models'] = g0.canonical_models(policy, value)
        except ValueError as exc:
            parser.error(str(exc))
        out.update(policy=policy, value=value)
        inputs += g0.model_files(policy, value)
    out.update(inputs=inputs, before=g0.run_state(inputs))
    return out


def _raw_path(record: dict, given) -> Path:
    if given is not None:
        return Path(given)
    path = Path((record.get('raw') or {}).get('file') or '')
    return path if path.is_absolute() else ROOT / path


def check_prior(parser, args, c: dict, name: str) -> None:
    """The gates run in order (``PRIOR``): every earlier official record this gate depends on, directly or through
    another (``prior_closure``), is re-derived by ``tb_v3_fast7_evidence.verify_record`` in gate order, each linked to
    the ones before it, and the raw file of each paired record is rebuilt (``verify_raw``) before any work starts.
    The new record names the SHA-256 of its direct predecessors."""
    from scripts.fast6_g0 import read_input

    ev = _ev()
    seen: dict = {}
    for earlier in ev.prior_closure(name):
        path = Path(getattr(args, f'{earlier}_record'))
        data, sha = read_input(path) if path.is_file() else (None, None)
        if data is None:
            parser.error(f'the {earlier} record {path} is missing: the gates run in order ({ev.PRIOR})')
        try:
            record = json.loads(data.decode('utf-8'))
            ev.verify_record(earlier, record, ROOT, c['ident']['runtime_hashes'], seen.get)
            if earlier in ev.RAW_GATES:
                raw = _raw_path(record, getattr(args, f'{earlier}_raw', None))
                ev.verify_raw(earlier, record, raw)
                c['inputs'].append(raw)
        except (ValueError, RuntimeError) as exc:
            parser.error(f'the {earlier} record {path} does not allow the {name} gate: {exc}')
        seen[earlier] = {'file': str(path), 'sha256': sha}
        c['inputs'].append(path)
    c['prior'] = {e: seen[e] for e in ev.PRIOR[name]}


def raw_self_check(name: str, body: dict, verdict: str, reasons: list) -> tuple[str, list]:
    """Read the raw file just written back from disk and rebuild the record's entries from it (``verify_raw``), so
    a record never names a raw file that does not reproduce it."""
    try:
        _ev().verify_raw(name, json.loads(json.dumps(body)), Path(body['raw']['file']))
    except (RuntimeError, ValueError) as exc:
        return f'{name.upper()}_FAIL', [*reasons, f'raw self-check: {exc}']
    return verdict, reasons


def finish(parser, args, c: dict, name: str, verdict: str, reasons: list, body: dict) -> int:
    from rt30.value_graph import PINNED_ENVIRONMENT
    from scripts import fast6_g0 as g0

    ev = _ev()
    changed = g0._changed_now(c['before'], c['inputs'])
    verdict, reasons = g0.official(verdict, reasons, c['git']['git_dirty'], c['practice'] + changed)
    ident = {k: v for k, v in c['ident'].items() if k != 'tree_core_loaded'}
    payload = {'format': ev.FORMATS[name], **c['git'], 'tool_sha256': TOOL_SHA256, **ident, 'worker_code': c['code'],
               'prior': c.get('prior', {}), **body, 'verdict': verdict, 'reasons': reasons,
               'practice': c['practice'] + changed}
    if name in ev.CUDA_GATES:
        payload.update(models=c['models'], device='cuda', environment=PINNED_ENVIRONMENT)
    print(json.dumps({k: payload.get(k) for k in ('verdict', 'reasons', 'speedup', 'speed_verdict')}, indent=1),
          flush=True)
    g0.write_record(args.output, payload)
    return 0 if verdict == ev.VERDICTS[name] else 1


def selfplay_tasks(indices, identity: dict) -> list[dict]:
    import h7c_selfplay as selfplay

    selfplay.check_seeds(selfplay.MEASURE_SEED, CYCLE, indices, measurement=True)
    return [{'identity': identity, 'game_index': i, 'game_seed': selfplay.game_seed(selfplay.MEASURE_SEED, CYCLE, i),
             'opening_seed': selfplay.opening_seed(selfplay.MEASURE_SEED, CYCLE, i)} for i in indices]


def worker_envs(rows, key='worker') -> list:
    envs = sorted({json.dumps(r[key]['environment'], sort_keys=True) for r in rows})
    return [json.loads(e) for e in envs]


def write_raw(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as handle:
        for row in rows:
            handle.write((json.dumps(row, sort_keys=True) + '\n').encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


RAW_FIELDS = ('row', 'counters', 'worker', 'pid', 'fast7_counts', 'graph_replays', 'checks', 'agents')


def raw_lines(passes: dict) -> list[dict]:
    """The raw file of a paired self-play gate: one line per pass and game, everything ``game_entry`` reads."""
    return [{'pass': m, **{k: g[k] for k in RAW_FIELDS if k in g}}
            for m in passes for g in sorted(passes[m], key=lambda g: g['row']['game_index'])]


def _sum_parts(rows) -> dict:
    from rt30.fast7 import PARTS

    return {p: {k: sum(r['fast7_counts'][p][k] for r in rows) for k in ('native', 'handled')} for p in PARTS}


# --- G0-a: function differential ------------------------------------------------------------------------------------

def _diff_games(path: Path, raw_sha: str) -> list[list]:
    """The move lists of games 10-19 from fast6 G2's raw file (all passes of a game must agree)."""
    from scripts.fast6_g0 import read_input

    data, sha = read_input(path)
    if sha != raw_sha:
        raise ValueError(f'{path} is not the raw file of fast6 G2 (SHA-256 {sha}, wanted {raw_sha})')
    seeds = {d['index']: (d['game_seed'], d['opening_seed']) for d in _ev().derived_seeds(DIFF_INDICES)}
    moves: dict = {}
    for line in gzip.decompress(data).decode('utf-8').splitlines():
        row = json.loads(line)
        i = row.get('game_index')
        if i not in seeds:
            continue
        if (row.get('game_seed'), row.get('opening_seed')) != seeds[i]:
            raise ValueError(f'game {i} of {path} was not played from its pre-registered seeds')
        if moves.setdefault(i, row['moves']) != row['moves']:
            raise ValueError(f'the passes of game {i} in {path} disagree')
    if sorted(moves) != list(DIFF_INDICES):
        raise ValueError(f'{path} lacks games {sorted(set(DIFF_INDICES) - set(moves))}')
    return [moves[i] for i in DIFF_INDICES]


class Differ:
    """Strict comparisons of one part at a time; counts per part."""

    def __init__(self):
        from rt30 import fast7

        self.fast7 = fast7
        self.parts = {p: {'comparisons': 0, 'mismatches': 0, 'board_changed': 0} for p in fast7.PARTS}
        self.examples: list = []

    def compare(self, part: str, board, frozen_call, fast_call, where) -> None:
        before = repr(board)
        try:
            want = ('ok', frozen_call())
        except Exception as error:  # noqa: BLE001
            want = ('error', type(error).__name__, str(error))
        after_frozen = repr(board)
        try:
            got = ('ok', fast_call())
        except Exception as error:  # noqa: BLE001
            got = ('error', type(error).__name__, str(error))
        c = self.parts[part]
        c['comparisons'] += 1
        if repr(board) != before or after_frozen != before:
            c['board_changed'] += 1
        if part == 'mask' and want[0] == got[0] == 'ok':
            a, b = want[1], got[1]
            same = (a.dtype == b.dtype and a.device == b.device and tuple(a.shape) == tuple(b.shape)
                    and bool((a == b).all()))
        elif want[0] == got[0] == 'ok':
            same = type(want[1]) is type(got[1]) and repr(want[1]) == repr(got[1])
        else:
            same = want == got
        if not same:
            c['mismatches'] += 1
            if len(self.examples) < 20:
                self.examples.append({'part': part, 'where': where, 'frozen': repr(want)[:300],
                                      'fast7': repr(got)[:300]})

    def position(self, game, where) -> None:
        f = self.fast7
        board = game.board
        self.compare('order', board, lambda: f.frozen('order')(game), lambda: f.ordered_moves(game), where)
        self.compare('board_key', board, lambda: f.frozen('board_key')(game), lambda: f.board_key(game), where)
        self.compare('legal_black', board, lambda: f.frozen('legal_black')(board),
                     lambda: f.legal_black_points(board), where)
        for player in (1, -1):
            self.compare('winning_points', board, lambda: f.frozen('winning_points')(board, player),
                         lambda: f.winning_points(board, player), where)
        legal = game.legal_moves()
        self.compare('mask', board, lambda: f.frozen('mask')(legal), lambda: f.legal_moves_to_mask(legal), where)

    def patterns(self, game, where) -> None:
        f = self.fast7
        for player in (1, -1):
            for assume in (False, True):
                for row in range(-1, 16):
                    for col in range(15):
                        move = (row, col)
                        self.compare('patterns', game.board,
                                     lambda: f.frozen('patterns')(game, player, move, assume_legal=assume),
                                     lambda: f.pattern_features_for_move(game, player, move, assume_legal=assume),
                                     where)


def _edges() -> dict:
    """Hand-picked edges: each named check 'ok' or what went wrong."""
    from renju import BLACK, Game
    from rt30 import fast7
    from search import mcts_v321

    out = {}

    def check(name, fn):
        try:
            out[name] = 'ok' if fn() else 'failed'
        except Exception as error:  # noqa: BLE001
            out[name] = f'{type(error).__name__}: {error}'

    game = Game()
    for move in ((7, 7), (0, 0), (5, 4), (0, 2), (5, 6), (0, 4), (4, 5), (0, 6), (6, 5), (0, 8)):
        game.play(*move)
    nope = mcts_v321._NO_PATTERN
    check('pattern_off_board', lambda: fast7.pattern_features_for_move(game, BLACK, (-1, 0)) is nope
          and fast7.pattern_features_for_move(game, BLACK, (15, 3)) is nope)
    check('pattern_taken', lambda: fast7.pattern_features_for_move(game, BLACK, (5, 4)) is nope)
    check('pattern_black_forbidden', lambda: fast7.pattern_features_for_move(game, BLACK, (5, 5)) is nope)
    check('order_initial', lambda: fast7.ordered_moves(Game()) == fast7.frozen('order')(Game()))

    def mask_same(moves, **kw):
        frozen = fast7.frozen('mask')
        try:
            want = ('ok', frozen(moves() if callable(moves) else moves, **kw))
        except Exception as error:  # noqa: BLE001
            want = ('error', type(error).__name__, str(error))
        try:
            got = ('ok', fast7.legal_moves_to_mask(moves() if callable(moves) else moves, **kw))
        except Exception as error:  # noqa: BLE001
            got = ('error', type(error).__name__, str(error))
        if want[0] == got[0] == 'ok':
            a, b = want[1], got[1]
            return (a.dtype == b.dtype and a.device == b.device and tuple(a.shape) == tuple(b.shape)
                    and bool((a == b).all()))
        return want == got

    check('mask_empty', lambda: mask_same([]) and mask_same(()))
    check('mask_duplicates', lambda: mask_same([(1, 2), (1, 2)]))
    check('mask_off_board', lambda: mask_same([(15, 0)]) and mask_same([(-1, 3)]))
    check('mask_not_int', lambda: mask_same([(True, 0)]) and mask_same([(1.0, 2)]))
    check('mask_bad_shape', lambda: mask_same([(1, 2, 3)]))
    check('mask_iterator', lambda: mask_same(lambda: iter([(3, 3), (4, 4)])))
    check('mask_device_cpu', lambda: mask_same([(0, 0)], device='cpu'))
    return out


def cmd_diff(args, parser) -> int:
    from random import Random

    from hybrid.h6_fast import install
    from hybrid.progress import Progress
    from renju import Game
    from rt30 import fast7

    c = check_common(parser, args, cuda=False)
    ev = _ev()
    source = json.loads((ROOT / ev.DIFF_GAMES['source']).read_text(encoding='utf-8'))
    raw_sha = (source.get('raw') or {}).get('sha256')
    try:
        games = _diff_games(Path(args.games), raw_sha)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    c['inputs'].append(Path(args.games))
    c['before'] = __import__('scripts.fast6_g0', fromlist=['run_state']).run_state(c['inputs'],
                                                                                  {Path(args.games): raw_sha})
    install('fast4')   # the frozen native forbidden classifier bound, as in every fast7 process
    if not fast7.frozen_bindings():
        parser.error('fast7 is bound in this process: G0-a compares the wrappers with the frozen functions directly')
    fast7.reset_counts()
    differ = Differ()
    rng = Random(DIFF_SEED)
    progress = Progress('fast7-diff', len(games) + DIFF_RANDOM_GAMES, 'games')
    positions = {'real': 0, 'children': 0, 'random': 0}
    for index, moves in zip(DIFF_INDICES, games):
        game = Game()
        for ply, move in enumerate([None, *moves]):
            if move is not None:
                game.play(*move)
            where = f'g{index}@{ply}'
            differ.position(game, where)
            differ.patterns(game, where)
            positions['real'] += 1
            if game.done:
                break
            legal = game.legal_moves()
            for child in rng.sample(legal, min(DIFF_CHILDREN, len(legal))):
                game.play(*child)
                differ.position(game, f'{where}+{child}')
                if positions['children'] % 12 == 0:
                    differ.patterns(game, f'{where}+{child}')
                positions['children'] += 1
                game.undo()
        progress.update()
    for i in range(DIFF_RANDOM_GAMES):   # every position of a random game of up to 90 moves
        game = Game()
        differ.position(game, f'random{i}@0')
        positions['random'] += 1
        for ply in range(1, rng.randrange(0, 90) + 1):
            legal = game.legal_moves()
            if game.done or not legal:
                break
            game.play(*rng.choice(legal))
            differ.position(game, f'random{i}@{ply}')
            positions['random'] += 1
        if i % 50 == 0:
            differ.patterns(game, f'random{i}')
        progress.update()
    edges = _edges()
    counts = fast7.counts()
    parts = {p: {**differ.parts[p], **counts[p]} for p in fast7.PARTS}
    reasons = []
    for p, v in parts.items():
        if v['comparisons'] < ev.DIFF_MIN_COMPARISONS or v['native'] < 1 or v['mismatches'] or v['board_changed']:
            reasons.append(f'{p}: {v}')
    bad_edges = {k: v for k, v in edges.items() if v != 'ok'}
    if bad_edges:
        reasons.append(f'edges failed: {bad_edges}')
    body = {'games': {**ev.DIFF_GAMES, 'raw_sha256': raw_sha, 'raw_file': str(args.games)},
            'positions': positions, 'children_per_position': DIFF_CHILDREN, 'random_games': DIFF_RANDOM_GAMES,
            'random_seed': DIFF_SEED, 'fast_mode': 'fast4', 'parts': parts, 'edges': edges,
            'examples': differ.examples}
    verdict = 'DIFF_FAIL' if reasons else 'DIFF_PASS'
    return finish(parser, args, c, 'diff', verdict, reasons or ['every part equal to its frozen function'], body)


# --- G0-b: shadow runs ----------------------------------------------------------------------------------------------

def _shadow_game(task: dict) -> dict:
    import h7c_selfplay as selfplay

    before = snapshot()
    shown = len(getattr(_W['leaf'], 'shadow_examples', []))
    row = selfplay.play_game(task, make_agent=lambda seed: make_agent('s400', seed))
    d = since(before)
    return {'game_index': task['game_index'], 'game_seed': row['game_seed'], 'opening_seed': row['opening_seed'],
            'truncated': row['truncated'], 'plies': len(row['plies']), 'fast7_counts': d['fast7_counts'],
            'shadow': d['shadow'], 'graph': d['graph'], 'examples': d['examples'],
            'graph_examples': getattr(_W['leaf'], 'shadow_examples', [])[shown:], 'pid': str(os.getpid()),
            'worker': _W['identity']}


def _shadow_chunk(tasks):
    return [_shadow_game(t) for t in tasks]


def shadow_verdict(name: str, rows: list, worker: dict) -> dict:
    from rt30.fast7 import PARTS

    graph = name == 'g0g'
    bad = []
    for r in sorted(rows, key=lambda r: r['game_index']):
        problems = []
        if r['truncated'] or not r['plies']:
            problems.append('incomplete game')
        if r['worker'] != worker:
            problems.append('worker identity')
        if any(r['shadow'][p]['mismatched'] for p in PARTS):
            problems.append('fast7 shadow mismatch')
        if graph:
            g = r['graph']
            if not (g.get('shadow_comparisons') == g.get('graph_replays') == g.get('calls') - g.get('cache_hits')):
                problems.append('graph comparisons != replays != cache misses')
            if g.get('shadow_mismatches') or g.get('shadow_invalid'):
                problems.append('graph mismatch or invalid output')
        if problems:
            bad.append({'game_index': r['game_index'], 'problems': problems})
    totals = _sum_parts(rows)
    compared = {p: sum(r['shadow'][p]['compared'] for r in rows) for p in PARTS}
    reasons = []
    if sorted(r['game_index'] for r in rows) != list(G0_INDICES):
        reasons.append('not games 90-109')
    if bad:
        reasons.append(f'{len(bad)} games failed their checks (first: {bad[0]})')
    for p in PARTS:
        if totals[p]['native'] < 1 or compared[p] < 1:
            reasons.append(f'{p}: {totals[p]["native"]} native answers, {compared[p]} comparisons')
    by_worker: dict = {}
    if graph:
        for r in rows:
            w = by_worker.setdefault(r['pid'], {'shadow_comparisons': 0, 'graph_replays': 0, 'misses': 0})
            w['shadow_comparisons'] += r['graph']['shadow_comparisons']
            w['graph_replays'] += r['graph']['graph_replays']
            w['misses'] += r['graph']['calls'] - r['graph']['cache_hits']
        if not all(w['shadow_comparisons'] == w['graph_replays'] == w['misses'] > 0 for w in by_worker.values()):
            reasons.append(f'per worker graph balance: {by_worker}')
    return {'fast7_counts': totals, 'compared': compared, 'bad_games': bad, 'graph_by_worker': by_worker,
            'verdict': 'G0_FAIL' if reasons else 'G0_PASS',
            'reasons': reasons or ['every call of every part equal to its frozen function in 20 games']}


def cmd_shadow(args, parser, name: str) -> int:
    from hybrid.progress import Progress, run_chunks

    ev = _ev()
    mode = 'fast7g' if name == 'g0g' else 'fast7'
    c = check_common(parser, args)
    check_prior(parser, args, c, name)
    c['before'] = __import__('scripts.fast6_g0', fromlist=['run_state']).run_state(c['inputs'])
    identity = ev.run_identity(name, mode, c['git'], c['ident']['runtime_hashes'])
    worker = expected_worker(mode, c['ident'], c['models'], c['code'], 'shadow', shadow_leaf=name == 'g0g')
    tasks = selfplay_tasks(G0_INDICES, identity)
    print(f'[fast7-{name}] {len(tasks)} games, {args.workers} workers, {mode} shadow', flush=True)
    progress = Progress(f'fast7-{name}', len(tasks), 'games')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'), initializer=init_worker,
                             initargs=(mode, c['policy'], c['value'], args.device, 'shadow', name == 'g0g')) as pool:
        rows = [r for chunk in run_chunks(pool, _shadow_chunk, [[t] for t in tasks], progress, len,
                                          unit_name='games') for r in chunk]
    result = shadow_verdict(name, rows, worker)
    body = {'games': {'seed': 8800, 'cycle': CYCLE, 'indices': [G0_INDICES.start, G0_INDICES.stop - 1],
                      'count': len(G0_INDICES)}, 'identity': identity, 'workers': args.workers,
            'worker_environments': worker_envs(rows), 'fast7_counts': result['fast7_counts'],
            'compared': result['compared'], 'bad_games': result['bad_games'],
            'examples': [e for r in rows for e in r['examples']][:20],
            'graph_examples': [e for r in rows for e in r['graph_examples']][:20],
            'per_game': [{k: r[k] for k in ('game_index', 'game_seed', 'opening_seed', 'plies', 'fast7_counts',
                                            'shadow', 'pid')} | {'worker_sha256': ev.canonical_sha256(r['worker'])}
                         | ({'graph': r['graph']} if name == 'g0g' else {})
                         for r in sorted(rows, key=lambda r: r['game_index'])]}
    if name == 'g0g':
        body['graph_by_worker'] = result['graph_by_worker']
    return finish(parser, args, c, name, result['verdict'], result['reasons'], body)


# --- G0-c: paired production run ------------------------------------------------------------------------------------

def _paired_game(task: dict) -> dict:
    import h7c_selfplay as selfplay
    from scripts.fast6g_gate import Counted

    sink: list = []
    before = snapshot()
    row = selfplay.play_game(task, make_agent=lambda seed: Counted(make_agent('s400', seed), sink))
    d = since(before)
    return {'row': row, 'counters': sink, 'fast7_counts': d['fast7_counts'], 'graph_replays': d['graph_replays'],
            'pid': str(os.getpid()), 'worker': _W['identity']}


def _paired_chunk(tasks):
    return [_paired_game(t) for t in tasks]


def compare_passes(passes: dict, identities: dict, workers: dict, indices) -> tuple[dict, list]:
    """``passes``: mode -> list of game results (``_paired_game`` or G2's). Completeness, identity, workers, seeds,
    then each pass's records and counters against fast6's."""
    from h7c_throughput import first_difference
    from scripts.fast6_g2 import content

    ev = _ev()
    seeds = {d['index']: (d['game_seed'], d['opening_seed']) for d in ev.derived_seeds(indices)}
    keys = set().union(*(set(i) for i in identities.values()))
    want = list(indices)
    out, reasons = {}, []
    base = {g['row']['game_index']: g for g in passes['fast6']}
    for mode, games in passes.items():
        rows = [g['row'] for g in games]
        wanted = {k: identities[mode].get(k, '<absent>') for k in keys}
        p = {'identity_mismatch_games': [r['game_index'] for r in rows
                                         if {k: r.get(k, '<absent>') for k in keys} != wanted],
             'worker_mismatch_games': sorted(g['row']['game_index'] for g in games if g['worker'] != workers[mode]),
             'seed_mismatch_games': sorted(
                 r['game_index'] for r in rows
                 if (r.get('game_seed'), r.get('opening_seed')) != seeds.get(r['game_index'])),
             'complete': sorted(r['game_index'] for r in rows) == want and not any(r['truncated'] or not r['plies']
                                                                                 for r in rows)}
        diffs, counter_diffs = {}, {}
        for g in games:
            r = g['row']
            b = base.get(r['game_index'])
            if b is None:
                continue
            d = first_difference(content(b['row'], keys), content(r, keys))
            if d is not None:
                diffs[str(r['game_index'])] = d
            if (g['counters'] != b['counters'] or len(g['counters']) != len(r['plies'])
                    or not all(type(m.get(k)) is int and m[k] >= 0 for m in g['counters'] for k in COUNTERS)):
                found = first_difference(b['counters'], g['counters'])
                counter_diffs[str(r['game_index'])] = found or 'counter missing'
        p.update(differences=diffs, counter_differences=counter_diffs,
                 same_as_fast6=len(rows) - len(set(diffs) | set(counter_diffs)),
                 games=sorted((ev.game_entry(g, sorted(keys)) for g in games), key=lambda e: e['game_index']))
        out[mode] = p
        for k in ('identity_mismatch_games', 'worker_mismatch_games', 'seed_mismatch_games'):
            if p[k]:
                reasons.append(f'{mode}: {k} {p[k]}')
        if not p['complete']:
            reasons.append(f'{mode}: the games are not {want[0]}-{want[-1]}, complete')
        if diffs or counter_diffs:
            reasons.append(f'{mode}: {len(set(diffs) | set(counter_diffs))} games differ from fast6')
    return out, reasons


def cmd_g0c(args, parser) -> int:
    from hybrid.progress import Progress, run_chunks

    from rt30.fast7 import PARTS

    ev = _ev()
    c = check_common(parser, args)
    check_prior(parser, args, c, 'g0c')
    c['before'] = __import__('scripts.fast6_g0', fromlist=['run_state']).run_state(c['inputs'])
    hashes = c['ident']['runtime_hashes']
    identities = {m: ev.run_identity('g0c', m, c['git'], hashes) for m in ev.G0C_PASSES}
    workers = {m: expected_worker(m, c['ident'], c['models'], c['code']) for m in ev.G0C_PASSES}
    passes = {}
    for mode in ev.G0C_PASSES:
        tasks = selfplay_tasks(G0C_INDICES, identities[mode])
        print(f'[fast7-g0c] pass {mode}: {len(tasks)} games, {args.workers} workers', flush=True)
        progress = Progress(f'fast7-g0c-{mode}', len(tasks), 'games')
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'), initializer=init_worker,
                                 initargs=(mode, c['policy'], c['value'], args.device)) as pool:
            passes[mode] = [g for chunk in run_chunks(pool, _paired_chunk, [[t] for t in tasks], progress, len,
                                                      unit_name='games') for g in chunk]
    out, reasons = compare_passes(passes, identities, workers, G0C_INDICES)
    totals = _sum_parts(out['fast7']['games'])
    for p in PARTS:
        if totals[p]['native'] < 1:
            reasons.append(f'{p}: no native answer in the fast7 pass')
    raw_sha = write_raw(Path(args.raw_out), raw_lines(passes))
    body = {'games': {'seed': 8800, 'cycle': CYCLE, 'indices': [G0C_INDICES.start, G0C_INDICES.stop - 1]},
            'workers': args.workers, 'worker_environments': worker_envs([g for m in passes for g in passes[m]]),
            'identities': identities, 'worker_identities': workers, 'passes': out, 'fast7_counts': totals,
            'raw': {'file': str(args.raw_out), 'sha256': raw_sha}}
    verdict, reasons = raw_self_check('g0c', body, 'G0C_FAIL' if reasons else 'G0C_PASS', reasons)
    return finish(parser, args, c, 'g0c', verdict,
                  reasons or ['fast7 (native) equal to fast6 in every record and counter of 10 games'], body)


# --- G1: paired arena replay ----------------------------------------------------------------------------------------

def _g1_game(task: dict) -> dict:
    from scripts.fast6g_gate import replay_records

    before = snapshot()
    row = replay_records(task, lambda seed: make_agent('arena', seed))
    d = since(before)
    return {**row, 'fast7_counts': d['fast7_counts'], 'graph_replays': d['graph_replays'], 'pid': str(os.getpid()),
            'worker': _W['identity']}


def _g1_chunk(tasks):
    return [_g1_game(t) for t in tasks]


def workers_summary(rows, pid_of, with_parts: bool) -> dict:
    from rt30.fast7 import PARTS

    by: dict = {}
    for r in rows:
        w = by.setdefault(pid_of(r), {'graph_replays': 0, 'native': {p: 0 for p in PARTS}})
        w['graph_replays'] += r['graph_replays']
        if with_parts:
            for p in PARTS:
                w['native'][p] += r['fast7_counts'][p]['native']
    return by


def g1_compare(passes: dict, workers: dict, expected_games: int, expected_moves: int) -> dict:
    from h7c_throughput import first_difference
    from scripts.fast6g_gate import counter_problems

    reasons = []
    by = {m: {(r['key'], r['run_sha256']): r for r in rows} for m, rows in passes.items()}
    keys = sorted(by['fast6'])
    s = {'games': len(keys), 'moves': sum(by['fast6'][k]['moves'] for k in keys), 'paired_move_mismatches': [],
         'paired_record_mismatches': [], 'counter_problems': [], 'worker_mismatch_games': [],
         'vs_arena': {'move': 0, 'decision': 0, 'record': 0}}
    if set(by['fast6']) != set(by['fast7g']):
        reasons.append('the two passes replayed different games')
    for mode, rows in passes.items():
        s['worker_mismatch_games'] += [f"{mode}:{r['key']}" for r in rows if r['worker'] != workers[mode]]
    for k in keys:
        a, b = by['fast6'][k], by['fast7g'].get(k)
        if b is None:
            continue
        for mode, r in (('fast6', a), ('fast7g', b)):
            s['counter_problems'] += [f'{mode}:{k[0]}@{ply}' for ply in counter_problems(r['records'])]
        if [x.get('played') for x in a['records']] != [x.get('played') for x in b['records']]:
            s['paired_move_mismatches'].append(k[0])
        found = first_difference(a['records'], b['records'])
        if found is not None:
            s['paired_record_mismatches'].append({'key': k[0], 'path': found})
        for name in s['vs_arena']:
            s['vs_arena'][name] += len(b['vs_arena'][name])
    ev = _ev()
    s['rows'] = [{'key': k[0], 'run_sha256': k[1], 'moves': by['fast6'][k]['moves'],
                  'fast6': ev.g1_entry(by['fast6'][k]), 'fast7g': ev.g1_entry(by['fast7g'][k]),
                  'graph_replays': by['fast7g'][k]['graph_replays'], 'fast7_counts': by['fast7g'][k]['fast7_counts']}
                 for k in keys if k in by['fast7g']]
    s['fast7g_workers'] = workers_summary(s['rows'], lambda r: r['fast7g']['pid'], True)
    if (s['games'], s['moves']) != (expected_games, expected_moves):
        reasons.append(f"{s['games']} games / {s['moves']} moves, the arena has {expected_games} / {expected_moves}")
    for name, why in (('paired_move_mismatches', 'games choose another move'),
                      ('paired_record_mismatches', 'games differ in a move record'),
                      ('counter_problems', 'tree moves lack a counter'),
                      ('worker_mismatch_games', 'games ran in a worker on another identity')):
        if s[name]:
            reasons.append(f'{len(s[name])} {why} (first: {s[name][0]})')
    for pid, w in s['fast7g_workers'].items():
        if w['graph_replays'] <= 0 or not all(n > 0 for n in w['native'].values()):
            reasons.append(f'fast7g worker {pid}: no graph replay or a part without a native answer ({w})')
    return {'summary': s, 'verdict': 'G1_FAIL' if reasons else 'G1_PASS',
            'reasons': reasons or [f'{expected_moves} moves: every record of fast7g equal to fast6, counters included']}


def cmd_g1(args, parser) -> int:
    from analysis import tb_v3
    from hybrid.progress import Progress, run_chunks
    from scripts import fast6_g0 as g0
    from scripts.fast6_g1 import tasks_of
    import summarize_h7_e4 as arena_rules

    arena_bytes, arena_sha = g0.read_input(args.arena)
    arena = json.loads(arena_bytes.decode('utf-8'))
    if arena_sha != tb_v3.ADOPTION['arena_sha256'] or arena.get('verdict', {}).get('decision') != 'ADOPT':
        parser.error(f'{args.arena} is not the adopting arena of {tb_v3.ENGINE_NAME}')
    loaded = []
    for path in args.runs:
        data, sha = g0.read_input(path)
        run = json.loads(data.decode('utf-8'))
        if sha not in arena['runs'].values() or run.get('arm') != arena_rules.CANDIDATE:
            parser.error(f'{path} is not a {arena_rules.CANDIDATE} run of {args.arena}')
        try:
            arena_rules.check_run(run)
        except ValueError as exc:
            parser.error(str(exc))
        loaded.append((run, sha))
    if sorted(r['seed'] for r, _ in loaded) != list(arena_rules.SEEDS):
        parser.error(f'--runs must be the E runs of both seeds {arena_rules.SEEDS}')
    c = check_common(parser, args)
    check_prior(parser, args, c, 'g1')
    c['inputs'] += [Path(args.arena), *map(Path, args.runs)]
    c['before'] = g0.run_state(c['inputs'], {Path(args.arena): arena_sha,
                                             **{Path(p): s for p, (_, s) in zip(args.runs, loaded)}})
    tasks = tasks_of(loaded)
    modes = _ev().G1_PASSES
    workers = {m: expected_worker(m, c['ident'], c['models'], c['code']) for m in modes}
    passes = {}
    for mode in modes:
        print(f'[fast7-g1] pass {mode}: {len(tasks)} games, {args.workers} workers', flush=True)
        progress = Progress(f'fast7-g1-{mode}', len(tasks), 'games')
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'), initializer=init_worker,
                                 initargs=(mode, c['policy'], c['value'], args.device)) as pool:
            passes[mode] = [r for chunk in run_chunks(pool, _g1_chunk, [[t] for t in tasks], progress, len,
                                                      unit_name='games') for r in chunk]
    result = g1_compare(passes, workers, arena['arms'][arena_rules.CANDIDATE]['games'],
                        arena['report']['e4v2_steps']['moves'])
    raw_sha = write_raw(Path(args.raw_out), [{'pass': m, **r} for m in modes for r in
                                             sorted(passes[m], key=lambda r: (r['key'], r['run_sha256']))])
    body = {'arena_sha256': arena_sha, 'runs': {str(p): s for p, (_, s) in zip(args.runs, loaded)},
            'workers': args.workers, 'worker_environments': worker_envs([r for m in modes for r in passes[m]]),
            'raw': {'file': str(args.raw_out), 'sha256': raw_sha}, 'worker_identities': workers,
            'summary': result['summary']}
    verdict, reasons = raw_self_check('g1', body, result['verdict'], result['reasons'])
    return finish(parser, args, c, 'g1', verdict, reasons, body)


# --- G2: paired timing ----------------------------------------------------------------------------------------------

_STARTED = None


def _init_g2(mode, model_args, warmup_task, ready, start, start_time):
    """A fresh worker: the pass's runtime and models, one warm-up agent and evaluation, then wait for the start."""
    global _STARTED
    from h7c_selfplay import OPENING
    from run_mcts_v8_benchmark import make_opening

    from renju import Game

    init_worker(mode, *model_args)
    warm = make_agent('s400', warmup_task['game_seed'])
    game = Game()
    for move in make_opening(warmup_task['opening_seed'], OPENING['random_plies'], OPENING['radius']):
        game.play(*move)
    warm.base.root_policy(game)
    warm.base.leaf_value(game)
    runtime_check()           # once outside the timing, so the first game's check is not a cold one
    _W['agents'] = _W['checks'] = 0
    ready.put(None)
    start.wait()
    if start_time.value:
        _STARTED = mode


def _g2_game(task):
    import h7c_selfplay as selfplay
    from scripts.fast6g_gate import Counted

    if _STARTED is None:
        raise RuntimeError('measurement cancelled during worker startup')
    sink: list = []
    before, agents, checks = snapshot(), _W['agents'], _W['checks']
    runtime_check()
    row = selfplay.play_game(task, make_agent=lambda seed: Counted(build_s400(seed), sink))
    d = since(before)
    return {'row': row, 'ended': perf_counter(), 'counters': sink, 'fast7_counts': d['fast7_counts'],
            'graph_replays': d['graph_replays'], 'checks': _W['checks'] - checks, 'agents': _W['agents'] - agents,
            'pid': str(os.getpid()), 'worker': _W['identity']}


def run_pass(mode: str, workers: int, tasks: list[dict], model_args, log=print):
    """One timed pass in a fresh spawn pool (``fast6g_gate.run_pass``'s timing): (game results, wall seconds)."""
    from hybrid.progress import Progress
    from selfplay_throughput_s400 import _wait_ready

    context = get_context('spawn')
    start, start_time, ready = context.Event(), context.Value('d', 0.0), context.Queue()
    warmup = Progress(f'g2-{mode}-warmup', workers, 'workers', log=log)
    games = []
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_init_g2,
                                 initargs=(mode, model_args, tasks[0], ready, start, start_time)) as pool:
            try:
                pending = {pool.submit(_g2_game, task) for task in tasks}
                _wait_ready(ready, pending, warmup)
                progress = Progress(f'g2-{mode}', len(tasks), 'games', log=log)
                start_time.value = progress.started
                start.set()
                finished_at = start_time.value
                while pending:
                    done, pending = wait(pending, timeout=progress.every, return_when=FIRST_COMPLETED)
                    for future in done:
                        g = future.result()
                        finished_at = max(finished_at, g['ended'])
                        games.append(g)
                        progress.update()
                    if not done:
                        progress.heartbeat()
            except BaseException:
                start.set()
                pool.shutdown(cancel_futures=True)
                raise
    finally:
        ready.close()
        ready.join_thread()
    return games, finished_at - start_time.value


def g2_analyze(passes: dict, walls: dict, identities: dict, workers: dict, worker_count: int = WORKERS) -> dict:
    from scripts.fast6_g2 import pass_summary, quantiles
    from scripts.fast6g_gate import _finite

    ev = _ev()
    out, reasons = compare_passes(passes, identities, workers, G2_INDICES)
    result = {'passes': {}}
    for mode, games in passes.items():
        rows = [g['row'] for g in games]
        bad_times = [r['game_index'] for r in rows if not all(_finite(p.get('seconds')) for p in r['plies'])
                     or not _finite(r.get('game_seconds'))]
        if not _finite(walls[mode]) or walls[mode] <= 0:
            bad_times.append('wall')
        summary = pass_summary(rows, walls[mode], {g['row']['game_index']: {'v8_tree_seconds': 0.0} for g in games}) \
            if not bad_times else {}
        summary.pop('v8_tree_seconds', None)
        if summary:
            summary['game_seconds'] = quantiles([r['game_seconds'] for r in rows])
        games_by: dict = {}
        for g in games:
            games_by[g['pid']] = games_by.get(g['pid'], 0) + 1
        checks = sorted({g['checks'] for g in games})
        agents = sorted({g['agents'] for g in games})
        one = lambda v: v[0] if len(v) == 1 else v  # noqa: E731
        p = {**summary, **out[mode], 'game_count': len(games), 'bad_time_games': bad_times,
             'games_by_worker': dict(sorted(games_by.items())),
             'runtime_checks': {'per_game': one(checks), 'agents_per_game': one(agents), 'games': len(games),
                                'kind': RUNTIME_CHECKS[mode]}}
        if mode in ev.GRAPH_PASSES:
            p['workers'] = workers_summary(out[mode]['games'], lambda e: e['pid'], mode == 'fast7g')
            for pid, w in p['workers'].items():
                if w['graph_replays'] <= 0 or (mode == 'fast7g' and not all(n > 0 for n in w['native'].values())):
                    reasons.append(f'{mode} worker {pid}: no graph replay or a part without a native answer')
        if len(games_by) != worker_count:
            reasons.append(f'{mode}: {len(games_by)} workers played games, wanted {worker_count}')
        if bad_times:
            reasons.append(f'{mode}: {len(bad_times)} games with times not finite')
        if p['runtime_checks']['per_game'] != 1 or p['runtime_checks']['agents_per_game'] != 2:
            reasons.append(f'{mode}: not one runtime check and two agents per game ({checks}, {agents})')
        result['passes'][mode] = p
    if reasons:
        failure = 'equality' if any('differ from fast6' in r for r in reasons) else 'identity'
        return {**result, 'verdict': 'G2_FAIL', 'failure': failure, 'reasons': reasons}
    s = result['passes']
    speedup = s['fast6g']['wall_seconds'] / s['fast7g']['wall_seconds']
    result.update(speedup=speedup, speed_verdict=ev.speed_verdict(speedup),
                  speedup_vs_fast6=s['fast6']['wall_seconds'] / s['fast7g']['wall_seconds'],
                  tree_ratio_vs_fast6g=(s['fast7g']['tree_seconds'] / s['fast6g']['tree_seconds']
                                        if s['fast6g']['tree_seconds'] else None))
    return {**result, 'verdict': 'G2_PASS', 'failure': None,
            'reasons': [f'every game and counter equal; speed-up fast6g / fast7g = {speedup:.3f} '
                        f'({result["speed_verdict"]}); fast6 / fast7g = {result["speedup_vs_fast6"]:.3f}']}


def cmd_g2(args, parser) -> int:
    from scripts import fast6_g0 as g0

    ev = _ev()
    c = check_common(parser, args, workers=WORKERS)
    check_prior(parser, args, c, 'g2')
    c['before'] = g0.run_state(c['inputs'])
    hashes = c['ident']['runtime_hashes']
    identities = {m: ev.run_identity('g2', m, c['git'], hashes) for m in ev.G2_PASSES}
    workers = {m: expected_worker(m, c['ident'], c['models'], c['code']) for m in ev.G2_PASSES}
    passes, walls = {}, {}
    for mode in ev.G2_PASSES:
        print(f'[fast7-g2] pass {mode}: {len(G2_INDICES)} games, {args.workers} workers', flush=True)
        passes[mode], walls[mode] = run_pass(mode, args.workers, selfplay_tasks(G2_INDICES, identities[mode]),
                                             (c['policy'], c['value'], args.device))
    result = g2_analyze(passes, walls, identities, workers, args.workers)
    raw_sha = write_raw(Path(args.raw_out), raw_lines(passes))
    body = {'games': {'seed': 8800, 'cycle': CYCLE, 'indices': [G2_INDICES.start, G2_INDICES.stop - 1],
                      'derived': ev.derived_seeds(G2_INDICES)},
            'workers': args.workers, 'worker_environments': worker_envs([g for m in passes for g in passes[m]]),
            'identities': identities, 'worker_identities': workers,
            'raw': {'file': str(args.raw_out), 'sha256': raw_sha},
            'metric': 'speed-up = whole-pass wall seconds fast6g / fast7g (fast6 / fast7g reported)',
            'thresholds': [ev.SPEED_PASS, ev.SPEED_MARGINAL],
            **{k: v for k, v in result.items() if k not in ('verdict', 'reasons')}}
    verdict, reasons = raw_self_check('g2', body, result['verdict'], result['reasons'])
    return finish(parser, args, c, 'g2', verdict, reasons, body)


# --- command line ---------------------------------------------------------------------------------------------------

def cmd_verify(args, parser) -> int:
    ev = _ev()
    out = {}
    for name, check in (('fast7', ev.check_fast7_evidence), ('fast7g', ev.check_fast7g_evidence),
                        ('adoption', ev.check_fast7g_adoption)):
        try:
            result = check()
            out[name] = {k: v for k, v in result.items() if k != 'runtime_hashes'}
        except RuntimeError as exc:
            out[name] = {'error': str(exc)}
    for item in args.raw:
        gate, _, path = item.partition('=')
        try:
            ev.verify_raw(gate, json.loads(record_path(gate).read_text(encoding='utf-8')), Path(path))
            out[f'raw {gate}'] = {'ok': path}
        except (ValueError, RuntimeError, OSError) as exc:
            out[f'raw {gate}'] = {'error': str(exc)}
    print(json.dumps(out, indent=1, sort_keys=True), flush=True)
    return 0 if not any('error' in v for v in out.values()) else 1


def cmd_adopt(args, parser) -> int:
    """The adoption record (draft section 7), written only after the six committed records pass and the raw files
    of G0-c, G1 and G2 rebuild them (mandatory here: G2 is the last gate, no later gate reads its raw file).
    SPEED_PASS adopts by the rule, SPEED_MARGINAL only with ``--user-decision`` (the user's recorded words), SPEED_LOW
    never."""
    from scripts import fast6_g0 as g0

    ev = _ev()
    out = Path(args.output) if args.output else ROOT / ev.ADOPTION
    if out.exists():
        parser.error(f'{out} exists')
    git = g0.git_state()
    if git['git_dirty'] is not False:
        parser.error('the tree has uncommitted changes: adopt reads the committed records')
    try:
        result = ev.check_fast7g_evidence()
        raw = {}
        for name in ev.RAW_GATES:
            record = json.loads((ROOT / ev.EVIDENCE[name]).read_text(encoding='utf-8'))
            ev.verify_raw(name, record, _raw_path(record, getattr(args, f'{name}_raw')))
            raw[name] = record['raw']['sha256']
    except (RuntimeError, ValueError, OSError) as exc:
        parser.error(f'not adoptable: {exc}')
    verdict = result['g2_speed_verdict']
    if verdict == 'SPEED_PASS':
        decided = 'user' if args.user_decision else 'rule'
    elif verdict == 'SPEED_MARGINAL' and args.user_decision:
        decided = 'user'
    else:
        parser.error(f'{verdict}: not adopted ({"needs --user-decision" if verdict == "SPEED_MARGINAL" else "never"})')
    payload = {'format': ev.ADOPTION_FORMAT, **git, 'tool_sha256': TOOL_SHA256,
               'g2_sha256': hashlib.sha256((ROOT / ev.EVIDENCE['g2']).read_bytes()).hexdigest(),
               'speed_verdict': verdict, 'speedup': result['g2_speedup'],
               'speedup_vs_fast6': result['g2_speedup_vs_fast6'], 'raw_verified': raw, 'decision': 'adopt',
               'decided_by': decided}
    if args.user_decision:
        payload['user_decision'] = args.user_decision
    g0.write_record(out, payload)
    print(json.dumps({k: payload[k] for k in ('speed_verdict', 'speedup', 'decided_by', 'raw_verified')}, indent=1),
          flush=True)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    ev = _ev()
    a = sub.add_parser('adopt', help='write adoption.json after the records and all three raw files verify')
    a.add_argument('--output', type=Path)
    a.add_argument('--user-decision', default=None, help="the user's recorded decision (required for SPEED_MARGINAL)")
    for name in ev.RAW_GATES:
        a.add_argument(f'--{name}-raw', type=Path, default=None, help=f'the {name} raw file (default: as named)')
    v = sub.add_parser('verify')
    v.add_argument('--raw', nargs='*', default=[], metavar='GATE=PATH',
                   help='also rebuild these committed records from their raw files (g0c, g1, g2)')
    ev = _ev()
    for name in ev.GATES:
        g = sub.add_parser(name)
        g.add_argument('--allow-dirty', action='store_true', help='smoke runs only: the verdict is NOT_OFFICIAL')
        g.add_argument('--output', type=Path)
        for earlier in ev.prior_closure(name):
            g.add_argument(f'--{earlier}-record', type=Path, default=record_path(earlier))
            if earlier in ev.RAW_GATES:
                g.add_argument(f'--{earlier}-raw', type=Path, default=None,
                               help=f'the raw file of the {earlier} record (default: the file it names)')
        if name == 'diff':
            g.add_argument('--games', type=Path, required=True, help="fast6 G2's raw games file (g2.json names it)")
            continue
        g.add_argument('--device', default='cuda')
        g.add_argument('--policy-checkpoint', default=str(ROOT / POLICY))
        g.add_argument('--value-checkpoint', default=str(ROOT / VALUE))
        g.add_argument('--workers', type=int, default=WORKERS)
        if name in ('g0c', 'g1', 'g2'):
            g.add_argument('--raw-out', type=Path, required=True)
        if name == 'g1':
            from scripts.tb_v3_promotion import ARENA

            g.add_argument('--runs', nargs='+', type=Path, required=True, help='the arena E run files')
            g.add_argument('--arena', type=Path, default=ROOT / ARENA)
    return p


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if args.cmd == 'verify':
        return cmd_verify(args, p)
    if args.cmd == 'adopt':
        return cmd_adopt(args, p)
    if args.cmd in ('g0', 'g0g'):
        return cmd_shadow(args, p, args.cmd)
    return {'diff': cmd_diff, 'g0c': cmd_g0c, 'g1': cmd_g1, 'g2': cmd_g2}[args.cmd](args, p)


if __name__ == '__main__':
    raise SystemExit(main())
