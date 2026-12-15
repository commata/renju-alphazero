"""V9-LITEV-1 gate tool (docs/h7r/v9/V9-LITEV-1-draft.md, section 5). Run only on an idle desktop (AGENTS.md 2.2).

    env   read the section 1 environment in a fresh process (nothing set) and write it as JSON; the values were pinned
          in ``rt30.value_graph.PINNED_ENVIRONMENT`` and the draft (section 3) before any official gate.
    g0    shadow run: S400 self-play, seed 8800 cycle 1 games 70-89, on fast6 with a shadow ``GraphValueLeaf``: every
          cache miss is computed by the graph replay and by the frozen eager function, both checked (shape [1],
          float32, finite, in [-1, 1]) and compared bit for bit; the agent gets the eager value. Per game:
          comparisons = graph replays = calls - cache hits. G0_PASS: 20 complete games, at least 10,000 comparisons,
          0 mismatches, 0 invalid outputs, every worker on the pinned environment and the expected identity.
    g1    the E4-v2 arena (200 games, 3,201 moves; ``docs/h7/h7_e4v2_arena.json`` and its E runs by SHA-256)
          replayed twice at the arena budget 50 / 100, each pass in a fresh spawn pool: fast6
          (``tb_v3_fast6.make_tb_v3_fast6_agent``, eager leaf) and fast6g (``tb_v3_fast6g.make_gate_agent('arena')``).
          Every own move's record (times left out) must be equal between the passes, the two tree counters included
          and present on tree moves. The fast6g pass is also compared with the arena record by fast6 G1's rule
          (reported only). G1_PASS: all games and moves, 0 paired differences, graph replays in every fast6g worker.
    g2    S400 self-play, seed 8800 cycle 1 games 10-69, 8 workers, two passes in fresh spawn pools timed from the
          release of all warmed workers: fast6 (``fast6_g2.make_fast6_budget_agent``) then fast6g
          (``make_gate_agent('s400')``). The tool collects ``nn_calls`` and ``prior_fallbacks`` of every move from
          the agent's diagnostics (self-play records do not keep them; a missing value is a difference). Correctness:
          G2_PASS when all 60 games of both passes are complete, on their own identity, and equal (records without
          identity and time fields, and the counters). Speed, judged only then: speed-up = wall fast6 / wall fast6g;
          >= 1.15 SPEED_PASS, >= 1.05 SPEED_MARGINAL, else SPEED_LOW (``tb_v3_fast6g_evidence.speed_verdict``).

Official runs: a clean tree, the canonical models on CUDA, fast6 certified, the fast6 and fast6g sources and a fresh
tree core, the pinned environment, the default sizes, and nothing of the run state changed by its end; otherwise the
verdict is NOT_OFFICIAL (exit code 1). The records go to ``docs/h7r/v9/V9-LITEV-1/`` and are checked by
``analysis.tb_v3_fast6g_evidence``.

    python -u scripts/fast6g_gate.py env --out runs/agents/claude/litev/env.json
    python -u scripts/fast6g_gate.py g0 --workers 8 --output docs/h7r/v9/V9-LITEV-1/g0.json
    python -u scripts/fast6g_gate.py g1 --runs runs/h7_e4v2/e_8441.json runs/h7_e4v2/e_8442.json --workers 8 \\
        --raw-out runs/v9/litev/g1_records.jsonl.gz --output docs/h7r/v9/V9-LITEV-1/g1.json
    python -u scripts/fast6g_gate.py g2 --raw-out runs/v9/litev/g2_games.jsonl.gz \\
        --output docs/h7r/v9/V9-LITEV-1/g2.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

TOOL_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this file as the process imported it
FORMATS = {'g0': 'v9-litev-g0-v1', 'g1': 'v9-litev-g1-v1', 'g2': 'v9-litev-g2-v1'}
CYCLE = 1
G0_INDICES = range(70, 90)
G0_MIN_COMPARISONS = 10_000
G2_INDICES = range(10, 70)
WORKERS = 8
G2_PASSES = ('fast6', 'fast6g')
COUNTERS = ('nn_calls', 'prior_fallbacks')
RECORDS = {'g0': 'docs/h7r/v9/V9-LITEV-1/g0.json', 'g1': 'docs/h7r/v9/V9-LITEV-1/g1.json'}
POLICY = 'runs/h3_policy_64x4/best.pt'
VALUE = 'runs/h6_value_head_v3/best.pt'
_W: dict = {}


def git_state() -> dict:
    def run(*cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {'commit': run('git', 'rev-parse', 'HEAD'), 'dirty': bool(run('git', 'status', '--porcelain'))}
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'dirty': None}


def cmd_env(args) -> dict:
    import torch

    from rt30.value_graph import is_driver_version, read_environment

    env = read_environment(torch, args.device)
    if args.device.startswith('cuda'):
        if not is_driver_version(env['driver']):
            raise SystemExit(f"fast6g env: no valid NVIDIA driver version from nvidia-smi (got {env['driver']!r})")
    elif not args.allow_cpu:
        raise SystemExit('fast6g env: the pinned environment is a CUDA one; --allow-cpu is for tests only')
    return {'format': 'fast6g-env-v1', 'purpose': 'V9-LITEV-1 section 3 pinned environment (read only)',
            'evidence': 'desktop' if args.device.startswith('cuda') else 'smoke', 'environment': env,
            'python': sys.version.split()[0], 'git': git_state()}




# --- shared: identity, models, workers ------------------------------------------------------------------------------

def runtime_identity() -> dict:
    """fast6's gate identity (``fast6_g0.runtime_identity``: engine, fast6 hash and sources, tree core build) and
    fast6g's own hash and source."""
    from analysis import tb_v3_fast6g
    from scripts import fast6_g0 as g0

    base = g0.runtime_identity()
    return {'engine_hash': base['engine_hash'], 'fast6_runtime_hash': base['runtime_hash'],
            'fast5_runtime_hash': base['fast5_runtime_hash'], 'fast6_sources': base['fast6_sources'],
            'tree_core_build': base['tree_core_build'], 'fast6g_runtime_hash': tb_v3_fast6g.runtime_hash('cuda'),
            'fast6g_sources': tb_v3_fast6g.FAST6G_SOURCES}


def code_files() -> list[Path]:
    """The code a run depends on beyond fast6's run state: this tool, the fast6 gate helpers it imports, fast6g."""
    from scripts import fast6_g0, fast6_g1, fast6_g2

    return [Path(__file__), Path(fast6_g0.__file__), Path(fast6_g1.__file__), Path(fast6_g2.__file__),
            ROOT / 'src/analysis/tb_v3_fast6g.py', ROOT / 'src/rt30/value_graph.py']


def load_fast6g_checked(policy_checkpoint, value_checkpoint, device, shadow):
    """``fast6_g0.load_models_checked`` for the graph leaf: the four files' SHA-256 and stat before and after."""
    from analysis import tb_v3_fast6g, tb_v3_net
    from scripts import fast6_g0 as g0

    stats = g0._model_stats(policy_checkpoint, value_checkpoint)
    before = tb_v3_net.model_identity(policy_checkpoint, value_checkpoint)
    policy, leaf = tb_v3_fast6g.load_models(policy_checkpoint, value_checkpoint, device, shadow=shadow)
    if (tb_v3_net.model_identity(policy_checkpoint, value_checkpoint) != before
            or g0._model_stats(policy_checkpoint, value_checkpoint) != stats):
        raise RuntimeError('a model file was written or replaced while the worker loaded it')
    return policy, leaf, before


def worker_identity(mode: str) -> dict:
    """What a worker runs on, read in the worker: fast6's worker identity (runtime hash, loaded tree core, code on
    disk, models), the pass, the fast6g runtime hash, this tool as imported, and the environment (for fast6g: the
    one its leaf captured in; for fast6: read now)."""
    import torch

    from analysis import tb_v3_fast6g
    from rt30.value_graph import read_environment
    from scripts import fast6_g0 as g0

    leaf = _W['leaf']
    env = leaf.environment if mode == 'fast6g' else read_environment(torch, _W['device'])
    return {**g0.worker_identity(_W['models']), 'pass': mode, 'shadow': bool(getattr(leaf, 'shadow', False)),
            'fast6g_runtime_hash': tb_v3_fast6g.runtime_hash('cuda'), 'gate_tool_sha256': TOOL_SHA256,
            'environment': env}


def expected_worker(mode: str, ident: dict, models, code: dict, shadow: bool = False) -> dict:
    """``ident``: ``runtime_identity()`` as the parent read it; ``code``: ``fast6_g0.code_identity()`` at the start."""
    from rt30.value_graph import PINNED_ENVIRONMENT
    from scripts import fast6_g0 as g0

    return {'runtime_hash': ident['fast6_runtime_hash'], 'loaded': ident['tree_core_build']['loaded'], 'code': code,
            'tool_sha256': g0.TOOL_SHA256, 'models': models, 'pass': mode, 'shadow': shadow,
            'fast6g_runtime_hash': ident['fast6g_runtime_hash'], 'gate_tool_sha256': TOOL_SHA256,
            'environment': PINNED_ENVIRONMENT}


def init_worker(mode: str, policy_checkpoint, value_checkpoint, device, shadow=False) -> None:
    """Put this fresh process on fast6 (both parts) and load the pass's models: the eager leaf for fast6, a graph
    leaf (built on the pinned environment, or not at all) for fast6g."""
    from analysis import tb_v2_runtime, tb_v3_fast6, tb_v3_fast6g
    from analysis.tb_v3_fast6_evidence import check_fast6_evidence
    from scripts import fast6_g0 as g0

    tb_v2_runtime.install()   # as fast6_g2.load_pass: fast4, then fast5 and fast6 below
    if mode == 'fast6':
        tb_v3_fast6.install()
        policy, leaf, models = g0.load_models_checked(policy_checkpoint, value_checkpoint, device)
    elif mode == 'fast6g':
        tb_v3_fast6g.install()
        policy, leaf, models = load_fast6g_checked(policy_checkpoint, value_checkpoint, device, shadow)
    else:
        raise ValueError(f'pass {mode!r}')
    check_fast6_evidence()
    _W.clear()
    _W.update(mode=mode, policy=policy, leaf=leaf, models=models, device=device, shadow=shadow,
              policy_checkpoint=policy_checkpoint, value_checkpoint=value_checkpoint)
    _W['identity'] = worker_identity(mode)


def make_agent(budget: str, seed: int):
    """The pass's agent on the worker's models; the budget checked."""
    from analysis import tb_v3_fast6, tb_v3_fast6g

    w = _W
    p, v = w['policy_checkpoint'], w['value_checkpoint']
    if w['mode'] == 'fast6g':
        return tb_v3_fast6g.make_gate_agent(budget, w['policy'], w['leaf'], seed, p, v, shadow_allowed=w['shadow'])
    if budget == 'arena':
        agent = tb_v3_fast6.make_tb_v3_fast6_agent(w['policy'], w['leaf'], seed, p, v)
        tb_v3_fast6g.check_budget(agent, tb_v3_fast6g.ARENA_BUDGET)
        return agent
    import h7c_arena as ar
    from scripts.fast6_g2 import make_fast6_budget_agent

    # make_fast6_budget_agent takes its models from h7c_arena's per-process cache: put the worker's checked models
    # there first (as fast6_g0.make_s400_agent does) and confirm the agent runs on them.
    ar._MODELS[('p', p)] = w['policy']
    ar._MODELS[('v', v, w['device'])] = w['leaf']
    agent = make_fast6_budget_agent(tb_v3_fast6.PARTS, p, v, seed, w['device'])
    if agent.base.root_policy is not w['policy'] or agent.base.leaf_value is not w['leaf']:
        raise RuntimeError('the fast6 S400 agent does not run on the models the worker checked')
    tb_v3_fast6g.check_budget(agent, tb_v3_fast6g.S400_BUDGET)
    return agent


def leaf_counters() -> dict:
    leaf = _W['leaf']
    if hasattr(leaf, 'counters'):
        return leaf.counters()
    return {'calls': leaf.calls, 'cache_hits': leaf.cache_hits, 'graph_replays': 0}


def delta(after: dict, before: dict) -> dict:
    return {k: after[k] - before[k] if isinstance(after[k], int) else after[k] for k in after}


class Counted:
    """An agent wrapper that keeps the two tree counters of every move from the diagnostics (G2: self-play records
    do not keep them). A missing attribute is kept as None, which never equals a count."""

    def __init__(self, agent, sink: list):
        self.agent, self.sink = agent, sink

    def select_move(self, game):
        move = self.agent.select_move(game)
        diag = self.agent.diagnostics
        self.sink.append({'ply': len(game.history), 'route': getattr(diag, 'v8_route', None),
                          'nn_calls': getattr(diag, 'v8_puct_nn_calls', None),
                          'prior_fallbacks': getattr(diag, 'v8_puct_prior_fallbacks', None)})
        return move

    def __getattr__(self, name):
        return getattr(self.agent, name)


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def check_common(parser, args, *, workers: int | None = None) -> dict:
    """The preconditions of an official gate; returns git state, models, identity and code at the start."""
    from analysis import tb_v3_fast6g, tb_v3_runtime
    from analysis.tb_v3_fast6_evidence import check_fast6_evidence
    from scripts import fast6_g0 as g0

    for path in (args.output, getattr(args, 'raw_out', None)):
        if path is not None and Path(path).exists():
            parser.error(f'{path} exists')
    if args.device != 'cuda' or tb_v3_runtime.device_kind(args.device) != 'cuda':
        parser.error("the fast6g gates run on --device cuda (the pinned environment's device)")
    if workers is not None and args.workers != workers:
        parser.error(f'this gate runs {workers} workers')
    g0.check_runtime_files(parser)
    try:
        tb_v3_fast6g.check_sources()
        check_fast6_evidence()
    except RuntimeError as exc:
        parser.error(str(exc))
    git = g0.git_state()
    if git['git_dirty'] is not False and not args.allow_dirty:
        parser.error('the tree has uncommitted changes (or git is unavailable): an official gate needs a clean tree')
    policy, value = str(Path(args.policy_checkpoint).resolve()), str(Path(args.value_checkpoint).resolve())
    try:
        models = g0.canonical_models(policy, value)
    except ValueError as exc:
        parser.error(str(exc))
    inputs = [*code_files(), *g0.model_files(policy, value)]
    before = g0.run_state(inputs)
    return {'git': git, 'models': models, 'policy': policy, 'value': value, 'ident': runtime_identity(),
            'code': g0.code_identity(), 'inputs': inputs, 'before': before,
            'practice': ['--allow-dirty'] if args.allow_dirty else []}


def check_prior(parser, args, c: dict, names) -> None:
    """The gates run in order (draft section 5): before G1 the official G0 PASS record, before G2 those of G0 and G1,
    each checked by ``tb_v3_fast6g_evidence.verify_record`` (official, passing, this runtime, models and environment,
    its own work re-derived) before any worker starts. The SHA-256 of each goes into the new record."""
    from analysis import tb_v3_fast6g_evidence as ev
    from scripts.fast6_g0 import read_input

    hashes = {'fast6g': c['ident']['fast6g_runtime_hash'], 'fast6': c['ident']['fast6_runtime_hash']}
    prior = {}
    for name in names:
        path = Path(getattr(args, f'{name}_record'))
        data, sha = read_input(path) if path.is_file() else (None, None)
        if data is None:
            parser.error(f'the {name.upper()} record {path} is missing: the gates run G0, G1, G2 in order')
        try:
            record = json.loads(data.decode('utf-8'))
            ev.verify_record(name, record, ROOT, hashes, prior.get)
        except (ValueError, RuntimeError) as exc:
            parser.error(f'the {name.upper()} record {path} does not allow the next gate: {exc}')
        prior[name] = {'file': str(path), 'sha256': sha}
    c['prior'] = prior
    c['inputs'] += [Path(getattr(args, f'{name}_record')) for name in names]


def finish(parser, args, c: dict, fmt: str, verdict: str, reasons: list, body: dict) -> int:
    """The record: identity, environment, verdict (official or not) and the gate's own fields."""
    from rt30.value_graph import PINNED_ENVIRONMENT
    from scripts import fast6_g0 as g0

    changed = g0._changed_now(c['before'], c['inputs'])
    verdict, reasons = g0.official(verdict, reasons, c['git']['git_dirty'], c['practice'] + changed)
    payload = {'format': fmt, **c['git'], 'tool_sha256': TOOL_SHA256, **c['ident'], 'models': c['models'],
               'device': 'cuda', 'environment': PINNED_ENVIRONMENT, 'prior': c.get('prior', {}), **body,
               'verdict': verdict, 'reasons': reasons,
               'practice': c['practice'] + changed}
    print(json.dumps({k: payload.get(k) for k in ('verdict', 'reasons', 'speedup', 'speed_verdict')}, indent=1),
          flush=True)
    g0.write_record(args.output, payload)
    return 0 if verdict in ('G0_PASS', 'G1_PASS', 'G2_PASS') else 1


def selfplay_tasks(indices, identity: dict) -> list[dict]:
    import h7c_selfplay as selfplay

    selfplay.check_seeds(selfplay.MEASURE_SEED, CYCLE, indices, measurement=True)
    return [{'identity': identity, 'game_index': i, 'game_seed': selfplay.game_seed(selfplay.MEASURE_SEED, CYCLE, i),
             'opening_seed': selfplay.opening_seed(selfplay.MEASURE_SEED, CYCLE, i)} for i in indices]


def run_identity(c: dict, mode: str) -> dict:
    """``tb_v3_fast6g_evidence.g2_identity``: the evidence check rebuilds the same identity."""
    from analysis.tb_v3_fast6g_evidence import g2_identity

    hashes = {'fast6': c['ident']['fast6_runtime_hash'], 'fast6g': c['ident']['fast6g_runtime_hash']}
    return g2_identity(mode, c['git'], hashes)


# --- G0: shadow run -----------------------------------------------------------------------------------------------

def _g0_game(task: dict) -> dict:
    import h7c_selfplay as selfplay

    before = leaf_counters()
    shown = len(_W['leaf'].shadow_examples)
    row = selfplay.play_game(task, make_agent=lambda seed: make_agent('s400', seed))
    counts = delta(leaf_counters(), before)
    return {'game_index': task['game_index'], 'game_seed': row['game_seed'], 'opening_seed': row['opening_seed'],
            'truncated': row['truncated'], 'plies': len(row['plies']),
            'counts': counts, 'examples': _W['leaf'].shadow_examples[shown:], 'pid': os.getpid(),
            'worker': _W['identity']}


def _g0_chunk(tasks):
    return [_g0_game(t) for t in tasks]


def g0_verdict(rows: list[dict], worker: dict) -> dict:
    """Per game: comparisons = graph replays = calls - cache hits, no mismatch, no invalid output, the expected
    worker; then 20 games and at least 10,000 comparisons."""
    from analysis.tb_v3_fast6g_evidence import derived_seeds

    keys = ('comparisons', 'graph_replays', 'calls', 'cache_hits', 'mismatches', 'invalid')
    seeds = {d['index']: (d['game_seed'], d['opening_seed']) for d in derived_seeds(G0_INDICES)}
    total = {k: 0 for k in keys}
    bad, reasons = [], []
    for r in sorted(rows, key=lambda r: r['game_index']):
        c = r['counts']
        got = {'comparisons': c.get('shadow_comparisons'), 'graph_replays': c.get('graph_replays'),
               'calls': c.get('calls'), 'cache_hits': c.get('cache_hits'), 'mismatches': c.get('shadow_mismatches'),
               'invalid': c.get('shadow_invalid')}
        problems = []
        if not all(_count(v) for v in got.values()):
            problems.append('counts')
        elif not got['comparisons'] == got['graph_replays'] == got['calls'] - got['cache_hits']:
            problems.append('comparisons != graph replays != cache misses')
        else:
            for k in keys:
                total[k] += got[k]
        if _count(got['mismatches']) and got['mismatches']:
            problems.append(f"{got['mismatches']} mismatches")
        if _count(got['invalid']) and got['invalid']:
            problems.append(f"{got['invalid']} invalid outputs")
        if r['truncated'] or not r['plies']:
            problems.append('incomplete game')
        if r['worker'] != worker:
            problems.append('worker identity')
        if (r.get('game_seed'), r.get('opening_seed')) != seeds.get(r['game_index']):
            problems.append('seeds not the pre-registered ones')
        if problems:
            bad.append({'game_index': r['game_index'], 'problems': problems})
    indices = sorted(r['game_index'] for r in rows)
    if indices != list(G0_INDICES):
        reasons.append(f'games {indices}, wanted {G0_INDICES.start}-{G0_INDICES.stop - 1}')
    if bad:
        reasons.append(f'{len(bad)} games failed their checks (first: {bad[0]})')
    if total['comparisons'] < G0_MIN_COMPARISONS:
        reasons.append(f"{total['comparisons']} comparisons, at least {G0_MIN_COMPARISONS} needed")
    return {'counts': {**total, 'games': len(rows)}, 'bad_games': bad,
            'max_abs_diff': max((r['counts'].get('shadow_max_abs_diff') or 0.0 for r in rows), default=0.0),
            'verdict': 'G0_FAIL' if reasons else 'G0_PASS',
            'reasons': reasons or [f"{total['comparisons']} graph replays bit-identical to eager in 20 games"]}


def cmd_g0(args, parser) -> int:
    from hybrid.progress import Progress, run_chunks

    c = check_common(parser, args)
    worker = expected_worker('fast6g', c['ident'], c['models'], c['code'], shadow=True)
    tasks = selfplay_tasks(G0_INDICES, run_identity(c, 'fast6g'))
    print(f'[fast6g-g0] {len(tasks)} games, {args.workers} workers, shadow comparisons', flush=True)
    progress = Progress('fast6g-g0', len(tasks), 'games')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'), initializer=init_worker,
                             initargs=('fast6g', c['policy'], c['value'], args.device, True)) as pool:
        rows = [r for chunk in run_chunks(pool, _g0_chunk, [[t] for t in tasks], progress, len, unit_name='games')
                for r in chunk]
    result = g0_verdict(rows, worker)
    envs = sorted({json.dumps(r['worker']['environment'], sort_keys=True) for r in rows})
    body = {'games': {'seed': 8800, 'cycle': CYCLE, 'indices': [G0_INDICES.start, G0_INDICES.stop - 1],
                      'count': len(G0_INDICES)},
            'workers': args.workers, 'worker_environments': [json.loads(e) for e in envs],
            'counts': result['counts'], 'bad_games': result['bad_games'], 'max_abs_diff': result['max_abs_diff'],
            'examples': [e for r in rows for e in r['examples']][:20],
            'per_game': [{k: r[k] for k in ('game_index', 'game_seed', 'opening_seed', 'plies', 'counts', 'pid')}
                         for r in sorted(rows, key=lambda r: r['game_index'])]}
    return finish(parser, args, c, FORMATS['g0'], result['verdict'], result['reasons'], body)


# --- G1: paired arena replay --------------------------------------------------------------------------------------

def replay_records(task: dict, make) -> dict:
    """Replay one arena game: the agent chooses at every own ply on the recorded history (the recorded move is then
    played). Returns each own move's record without times, and fast6 G1's comparison with the arena record."""
    from renju import Game
    from scripts.fast6_g1 import compare
    from scripts.run_mcts_v8_benchmark import _move_record, derive_seed
    from scripts.tb_v3_promotion import _untimed

    agent = make(derive_seed(task['seed'], 'v8'))
    recorded_moves = {m['ply']: m for m in task['v8_moves']}
    game, out = Game(), []
    arena = {'move': [], 'decision': [], 'record': []}
    for ply, move in enumerate(task['moves']):
        recorded = recorded_moves.get(ply)
        if recorded is not None:
            if list(recorded.get('played') or move) != list(move):
                raise ValueError(f"{task['key']} ply {ply}: the record's move is not the game's move")
            chosen = agent.select_move(game)
            got = _move_record(ply, 0.0, agent.diagnostics)
            if getattr(agent, 'attack_info', None):
                got['e4_attack'] = dict(agent.attack_info)
            got['played'] = list(chosen)
            diff = compare({**recorded, 'played': list(move)}, got)
            for k in arena:
                if diff[k]:
                    arena[k].append(ply)
            out.append(_untimed(got))
        game.play(*move)
    return {'key': task['key'], 'run_sha256': task['run_sha256'], 'moves': len(recorded_moves), 'records': out,
            'vs_arena': arena}


def _g1_game(task: dict) -> dict:
    before = leaf_counters()
    row = replay_records(task, lambda seed: make_agent('arena', seed))
    return {**row, 'counts': delta(leaf_counters(), before), 'pid': os.getpid(), 'worker': _W['identity']}


def _g1_chunk(tasks):
    return [_g1_game(t) for t in tasks]


def counter_problems(records: list) -> list[int]:
    """Plies of tree moves whose record lacks either tree counter (a count must be present to be compared)."""
    out = []
    for r in records:
        tree = r.get('tree')
        if r.get('route') == 'tree' and not (isinstance(tree, dict) and all(_count(tree.get(k)) for k in COUNTERS)):
            out.append(r.get('ply'))
    return out


def g1_compare(passes: dict, workers: dict, expected_games: int, expected_moves: int) -> dict:
    """``passes``: mode -> rows. Paired equality of every own-move record; the fast6g pass against the arena."""
    from h7c_throughput import first_difference

    reasons = []
    by = {m: {(r['key'], r['run_sha256']): r for r in rows} for m, rows in passes.items()}
    keys = sorted(by['fast6'])
    summary = {'games': len(keys), 'moves': sum(by['fast6'][k]['moves'] for k in keys),
               'paired_move_mismatches': [], 'paired_record_mismatches': [], 'counter_problems': [],
               'worker_mismatch_games': [], 'vs_arena': {'move': 0, 'decision': 0, 'record': 0}}
    if set(by['fast6']) != set(by['fast6g']):
        reasons.append('the two passes replayed different games')
    for mode, rows in passes.items():
        for r in rows:
            if r['worker'] != workers[mode]:
                summary['worker_mismatch_games'].append(f"{mode}:{r['key']}")
    for k in keys:
        a, b = by['fast6'][k], by['fast6g'].get(k)
        if b is None:
            continue
        for mode, r in (('fast6', a), ('fast6g', b)):
            for ply in counter_problems(r['records']):
                summary['counter_problems'].append(f'{mode}:{k[0]}@{ply}')
        if [x.get('played') for x in a['records']] != [x.get('played') for x in b['records']]:
            summary['paired_move_mismatches'].append(k[0])
        found = first_difference(a['records'], b['records'])
        if found is not None:
            summary['paired_record_mismatches'].append({'key': k[0], 'path': found})
        for name in summary['vs_arena']:
            summary['vs_arena'][name] += len(b['vs_arena'][name])
    replays: dict = {}
    for r in passes['fast6g']:
        replays[str(r['pid'])] = replays.get(str(r['pid']), 0) + r['counts'].get('graph_replays', 0)
    summary['graph_replays'] = sum(replays.values())
    summary['replays_by_worker'] = dict(sorted(replays.items()))
    summary['workers_without_replays'] = sorted(pid for pid, n in replays.items() if n <= 0)
    summary['rows'] = [{'key': k[0], 'run_sha256': k[1], 'moves': by['fast6'][k]['moves'],
                        'fast6_pid': str(by['fast6'][k]['pid']),
                        'fast6g_pid': str(by['fast6g'][k]['pid']) if k in by['fast6g'] else None,
                        'graph_replays': by['fast6g'][k]['counts'].get('graph_replays') if k in by['fast6g'] else None}
                       for k in keys]
    if (summary['games'], summary['moves']) != (expected_games, expected_moves):
        reasons.append(f"{summary['games']} games / {summary['moves']} moves, the arena has "
                       f'{expected_games} / {expected_moves}')
    for name, why in (('paired_move_mismatches', 'games choose another move'),
                      ('paired_record_mismatches', 'games differ in a move record'),
                      ('counter_problems', 'tree moves lack a counter'),
                      ('worker_mismatch_games', 'games ran in a worker on another identity'),
                      ('workers_without_replays', 'fast6g workers made no graph replay')):
        if summary[name]:
            reasons.append(f'{len(summary[name])} {why} (first: {summary[name][0]})')
    if summary['graph_replays'] <= 0:
        reasons.append('the fast6g pass made no graph replay')
    return {'summary': summary, 'verdict': 'G1_FAIL' if reasons else 'G1_PASS',
            'reasons': reasons or [f'{expected_moves} moves: every record of fast6g equal to fast6, counters included']}


def write_raw(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as handle:
        for row in rows:
            handle.write((json.dumps(row, sort_keys=True) + '\n').encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    check_prior(parser, args, c, ('g0',))
    c['inputs'] += [Path(args.arena), *map(Path, args.runs)]
    c['before'] = g0.run_state(c['inputs'], {Path(args.arena): arena_sha,
                                             **{Path(p): s for p, (_, s) in zip(args.runs, loaded)}})
    tasks = tasks_of(loaded)
    workers = {m: expected_worker(m, c['ident'], c['models'], c['code']) for m in G2_PASSES}
    passes = {}
    for mode in G2_PASSES:
        print(f'[fast6g-g1] pass {mode}: {len(tasks)} games, {args.workers} workers', flush=True)
        progress = Progress(f'fast6g-g1-{mode}', len(tasks), 'games')
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'), initializer=init_worker,
                                 initargs=(mode, c['policy'], c['value'], args.device)) as pool:
            passes[mode] = [r for chunk in run_chunks(pool, _g1_chunk, [[t] for t in tasks], progress, len,
                                                      unit_name='games') for r in chunk]
    result = g1_compare(passes, workers, arena['arms'][arena_rules.CANDIDATE]['games'],
                        arena['report']['e4v2_steps']['moves'])
    raw_sha = write_raw(Path(args.raw_out), [{'pass': m, **r} for m in G2_PASSES for r in
                                             sorted(passes[m], key=lambda r: (r['key'], r['run_sha256']))])
    envs = sorted({json.dumps(r['worker']['environment'], sort_keys=True) for m in G2_PASSES for r in passes[m]})
    body = {'arena_sha256': arena_sha, 'runs': {str(p): s for p, (_, s) in zip(args.runs, loaded)},
            'run_counts': {s: {'games': len(r['games']), 'moves': sum(len(g['v8_moves']) for g in r['games'])}
                           for r, s in loaded},
            'workers': args.workers, 'worker_environments': [json.loads(e) for e in envs],
            'raw': {'file': str(args.raw_out), 'sha256': raw_sha}, 'summary': result['summary'],
            'rules': {'paired': 'every own-move record (times left out) of fast6g equal to fast6, tree counters '
                                'present on tree moves', 'vs_arena': 'fast6 G1 rule, reported only'}}
    return finish(parser, args, c, FORMATS['g1'], result['verdict'], result['reasons'], body)


# --- G2: paired timing --------------------------------------------------------------------------------------------

_FACTORY = None


def _init_g2(mode, model_args, warmup_task, ready, start, start_time):
    """A fresh worker: the pass's runtime and models, one warm-up agent and evaluation, then wait for the start."""
    global _FACTORY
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
    ready.put(None)
    start.wait()
    if start_time.value:
        _FACTORY = mode


def _g2_game(task):
    import h7c_selfplay as selfplay

    if _FACTORY is None:
        raise RuntimeError('measurement cancelled during worker startup')
    sink: list = []
    before = leaf_counters()
    row = selfplay.play_game(task, make_agent=lambda seed: Counted(make_agent('s400', seed), sink))
    return row, perf_counter(), {'counters': sink, 'counts': delta(leaf_counters(), before), 'pid': os.getpid(),
                                 'worker_identity': _W['identity']}


def run_pass(mode: str, workers: int, tasks: list[dict], model_args, log=print):
    """One timed pass in a fresh spawn pool (as ``fast6_g2.run_pass``): (records, wall seconds, extra per game)."""
    from hybrid.progress import Progress
    from selfplay_throughput_s400 import _wait_ready

    context = get_context('spawn')
    start, start_time, ready = context.Event(), context.Value('d', 0.0), context.Queue()
    warmup = Progress(f'g2-{mode}-warmup', workers, 'workers', log=log)
    extra = {}
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_init_g2,
                                 initargs=(mode, model_args, tasks[0], ready, start, start_time)) as pool:
            try:
                pending = {pool.submit(_g2_game, task) for task in tasks}
                _wait_ready(ready, pending, warmup)
                progress = Progress(f'g2-{mode}', len(tasks), 'games', log=log)
                start_time.value = progress.started
                start.set()
                rows, finished_at = [], start_time.value
                while pending:
                    done, pending = wait(pending, timeout=progress.every, return_when=FIRST_COMPLETED)
                    for future in done:
                        row, ended, more = future.result()
                        finished_at = max(finished_at, ended)
                        rows.append(row)
                        extra[row['game_index']] = more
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
    return rows, finished_at - start_time.value, extra


def g2_analyze(passes: dict, identities: dict, workers: dict, worker_count: int = WORKERS) -> dict:
    """``passes``: mode -> (records, wall, extra). Identity and completeness per pass, equality with fast6 (records
    and counters), graph replays, then the speed."""
    from h7c_throughput import first_difference

    from analysis.tb_v3_fast6g_evidence import derived_seeds, speed_verdict
    from scripts.fast6_g2 import content, pass_summary, quantiles

    reasons, out = [], {'passes': {}}
    if set(passes) != set(G2_PASSES) or set(identities) != set(G2_PASSES):
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'identity', 'reasons': ['passes missing']}
    identity_keys = set().union(*(set(i) for i in identities.values()))
    want = list(G2_INDICES)
    seeds = {d['index']: (d['game_seed'], d['opening_seed']) for d in derived_seeds(G2_INDICES)}
    for mode in G2_PASSES:
        records, wall, extra = passes[mode]
        wanted = {k: identities[mode].get(k, '<absent>') for k in identity_keys}
        bad_identity = [r['game_index'] for r in records
                        if {k: r.get(k, '<absent>') for k in identity_keys} != wanted]
        bad_worker = [i for i in want if (extra.get(i) or {}).get('worker_identity') != workers[mode]]
        bad_seeds = sorted(r['game_index'] for r in records
                           if (r.get('game_seed'), r.get('opening_seed')) != seeds.get(r['game_index']))
        incomplete = sorted(r['game_index'] for r in records) != want or any(r['truncated'] or not r['plies']
                                                                           for r in records)
        bad_times = [r['game_index'] for r in records if not all(_finite(p.get('seconds')) for p in r['plies'])
                     or not _finite(r.get('game_seconds'))]
        if not _finite(wall) or wall <= 0:
            bad_times.append('wall')
        summary = pass_summary(records, wall, {i: {'v8_tree_seconds': 0.0} for i in extra}) if not bad_times else {}
        summary.pop('v8_tree_seconds', None)
        replays: dict = {}
        games_by: dict = {}
        for e in extra.values():
            pid = str(e['pid'])
            replays[pid] = replays.get(pid, 0) + e['counts'].get('graph_replays', 0)
            games_by[pid] = games_by.get(pid, 0) + 1
        if summary:
            summary['game_seconds'] = quantiles([r['game_seconds'] for r in records])
        out['passes'][mode] = {**summary, 'identity_mismatch_games': bad_identity, 'worker_mismatch_games': bad_worker,
                               'seed_mismatch_games': bad_seeds,
                               'bad_time_games': bad_times, 'complete': not incomplete,
                               'games_by_worker': dict(sorted(games_by.items())),
                               'graph_replays': sum(replays.values()),
                               'replays_by_worker': dict(sorted(replays.items())),
                               'workers_without_replays': sorted(p for p, n in replays.items() if n <= 0)
                               if mode == 'fast6g' else []}
        if len(games_by) != worker_count or not all(n >= 1 for n in games_by.values()):
            reasons.append(f'{mode}: {len(games_by)} workers played games, wanted {worker_count} each with a game')
        for name, why in ((bad_identity, 'games carry another identity'),
                          (bad_seeds, 'games not played from their pre-registered seeds'),
                          (bad_worker, 'games ended in a worker not on the pass identity'),
                          (bad_times, 'times not finite')):
            if name:
                reasons.append(f'{mode}: {len(name)} {why}')
        if incomplete:
            reasons.append(f'{mode}: the games are not indices 10-69, complete and untruncated')
    if not out['passes']['fast6g']['graph_replays'] > 0 or out['passes']['fast6g']['workers_without_replays']:
        reasons.append('a fast6g worker made no graph replay')
    if reasons:
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'identity', 'reasons': reasons}
    base = {r['game_index']: content(r, identity_keys) for r in passes['fast6'][0]}
    base_counters = passes['fast6'][2]
    for mode in G2_PASSES:
        records, _, extra = passes[mode]
        diffs, counter_diffs = {}, {}
        for r in records:
            d = first_difference(base[r['game_index']], content(r, identity_keys))
            if d is not None:
                diffs[str(r['game_index'])] = d
            mine, theirs = extra[r['game_index']]['counters'], base_counters[r['game_index']]['counters']
            if (mine != theirs or len(mine) != len(r['plies'])
                    or not all(_count(m.get(k)) for m in mine for k in COUNTERS)):
                counter_diffs[str(r['game_index'])] = first_difference(theirs, mine) or 'counter missing'
        out['passes'][mode].update(differences=diffs, counter_differences=counter_diffs,
                                   same_as_fast6=len(records) - len(set(diffs) | set(counter_diffs)))
        if diffs or counter_diffs:
            reasons.append(f'{mode}: {len(set(diffs) | set(counter_diffs))} games differ from fast6')
    if reasons:
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'equality', 'reasons': reasons}
    s = out['passes']
    speedup = s['fast6']['wall_seconds'] / s['fast6g']['wall_seconds']
    out.update(speedup=speedup, speed_verdict=speed_verdict(speedup),
               tree_ratio=s['fast6g']['tree_seconds'] / s['fast6']['tree_seconds'] if s['fast6']['tree_seconds']
               else None)
    return {**out, 'verdict': 'G2_PASS', 'failure': None,
            'reasons': [f'every game and counter equal; speed-up fast6 / fast6g = {speedup:.3f} '
                        f'({out["speed_verdict"]})']}


def cmd_g2(args, parser) -> int:
    from scripts import fast6_g0 as g0

    c = check_common(parser, args, workers=WORKERS)
    check_prior(parser, args, c, ('g0', 'g1'))
    c['before'] = g0.run_state(c['inputs'])
    identities = {m: run_identity(c, m) for m in G2_PASSES}
    workers = {m: expected_worker(m, c['ident'], c['models'], c['code']) for m in G2_PASSES}
    passes = {}
    for mode in G2_PASSES:
        print(f'[fast6g-g2] pass {mode}: {len(G2_INDICES)} games, {args.workers} workers', flush=True)
        passes[mode] = run_pass(mode, args.workers, selfplay_tasks(G2_INDICES, identities[mode]),
                                (c['policy'], c['value'], args.device))
    result = g2_analyze(passes, identities, workers, args.workers)
    raw_sha = write_raw(Path(args.raw_out), [{'pass': m, **r, 'counters': passes[m][2][r['game_index']]['counters']}
                                             for m in G2_PASSES for r in sorted(passes[m][0],
                                                                                key=lambda r: r['game_index'])])
    envs = sorted({json.dumps(e['worker_identity']['environment'], sort_keys=True)
                   for m in G2_PASSES for e in passes[m][2].values()})
    from analysis.tb_v3_fast6g_evidence import derived_seeds

    seeds = derived_seeds(G2_INDICES)
    body = {'games': {'seed': 8800, 'cycle': CYCLE, 'indices': [G2_INDICES.start, G2_INDICES.stop - 1],
                      'derived': seeds},
            'workers': args.workers, 'worker_environments': [json.loads(e) for e in envs],
            'identities': identities, 'raw': {'file': str(args.raw_out), 'sha256': raw_sha},
            'metric': 'speed-up = whole-pass wall seconds fast6 / fast6g', 'thresholds': [1.15, 1.05],
            **{k: v for k, v in result.items() if k not in ('verdict', 'reasons')}}
    return finish(parser, args, c, FORMATS['g2'], result['verdict'], result['reasons'], body)


# --- command line ---------------------------------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    env = sub.add_parser('env')
    env.add_argument('--device', default='cuda')
    env.add_argument('--allow-cpu', action='store_true', help=argparse.SUPPRESS)
    env.add_argument('--out', required=True)
    for name in ('g0', 'g1', 'g2'):
        g = sub.add_parser(name)
        g.add_argument('--device', default='cuda')
        g.add_argument('--policy-checkpoint', default=str(ROOT / POLICY))
        g.add_argument('--value-checkpoint', default=str(ROOT / VALUE))
        g.add_argument('--workers', type=int, default=WORKERS)
        g.add_argument('--allow-dirty', action='store_true', help='smoke runs only: the verdict is NOT_OFFICIAL')
        g.add_argument('--output', type=Path)
        if name in ('g1', 'g2'):
            g.add_argument('--raw-out', type=Path, required=True)
            g.add_argument('--g0-record', type=Path, default=ROOT / RECORDS['g0'])
        if name == 'g2':
            g.add_argument('--g1-record', type=Path, default=ROOT / RECORDS['g1'])
        if name == 'g1':
            from scripts.tb_v3_promotion import ARENA

            g.add_argument('--runs', nargs='+', type=Path, required=True, help='the arena E run files')
            g.add_argument('--arena', type=Path, default=ROOT / ARENA)
    return p


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if args.cmd == 'env':
        report = cmd_env(args)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        print(json.dumps(report['environment'], sort_keys=True), flush=True)
        return 0
    return {'g0': cmd_g0, 'g1': cmd_g1, 'g2': cmd_g2}[args.cmd](args, p)


if __name__ == '__main__':
    raise SystemExit(main())
