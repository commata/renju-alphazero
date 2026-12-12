"""V9-FAST6-1 G2 (docs/h7r/v9/V9-FAST6-1-draft.md, section 5): paired S400 self-play timing, fast5 against fast6.

Games: the throughput seed 8800, cycle 1, game indices 10-69 (60 games; ``h7c_selfplay.check_seeds`` with
``measurement=True``; the derived game and opening seeds are in the record), played by ``h7c_selfplay.play_game``
with an S400 factory injected (the generator's default factory does not build S400). Four passes, each in a fresh
process pool of the same size, the same game order, timed from the release of all warmed workers (the T-001 / T-005
way):
    fast5       ``h7c_budget.make_budget_agent(8, ...)``; every agent is built only while ``rt30.fast6`` holds the
                frozen bindings (``frozen_bindings``), so a worker that is not a clean fast5 process stops
    fast6       ``make_fast6_budget_agent``: the same configuration after the fast6 checks (both parts), the verdict
    lazy        diagnostic: part L alone
    candidates  diagnostic: part C alone
Every agent's general / tactical budget is checked to be 400 / 800.

Identity: each pass's records carry that pass's identity (runtime, runtime hash, diagnostic part), and each game
also carries what its worker found when it finished (``worker_identity``: the fast6 parts bound exactly, every other
site frozen, the runtime hash of that process, the 400 / 800 budget of its agent). Both are checked per pass first:
all four passes present, 60 complete games each, every identity key of every pass exactly as that pass's (none from
another pass), the worker identity as the pass's, every ply time finite and not negative. Then the identity fields
and the time fields (``seconds``, ``game_seconds``) are left out and every game of every pass must equal the fast5
pass's. Any difference: G2_FAIL (identity or equality), speed not judged.
Speed (fixed before running): the sum of ``plies[].seconds`` over the plies with ``route == 'tree'`` (the whole
``select_move`` time of the tree moves, T-005 / T-008's "tree move time"); G2_PASS when fast6 / fast5 <= 0.60.
Reported only: the ratio of all move time, time per route, per-move quantiles, games per hour, the diagnostic
passes' ratios, and ``diag.v8_tree_seconds`` (the PUCT search alone, collected by a wrapper around each agent).

    python -u scripts/fast6_g2.py --workers 6 --device cuda --raw-out runs/v9/fast6/g2_games.jsonl.gz \\
        --output docs/h7r/v9/V9-FAST6-1/g2.json
An official run needs a clean tree, the canonical models, 6 workers on CUDA, and the fast6 sources and a fresh tree
core checked before it starts; ``--allow-dirty`` makes a practice run (NOT_OFFICIAL, exit code 1).
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts.fast6_g0 import (_changed_now, check_budget, check_runtime_files, git_state, model_files,  # noqa: E402
                              official,
                              run_state, runtime_identity, write_record)

FORMAT = 'v9-fast6-g2-v1'
CYCLE = 1
INDICES = range(10, 70)
FACTOR = 8
WORKERS = 6
PASSES = ('fast5', 'fast6', 'lazy', 'candidates')
THRESHOLD = 0.60
TIME_FIELDS = {'seconds', 'game_seconds'}
_FACTORY = None
_TREE_SECONDS: list = []
_PASS: dict = {}


# --- agents -------------------------------------------------------------------------------------------------------

class TreeTimed:
    """An agent wrapper that keeps ``diag.v8_tree_seconds`` of each tree move (reported only)."""

    def __init__(self, agent):
        self.agent = agent

    def select_move(self, game):
        move = self.agent.select_move(game)
        diag = self.agent.diagnostics
        if diag.v8_route == 'tree':
            _TREE_SECONDS.append(float(diag.v8_tree_seconds))
        return move

    def __getattr__(self, name):
        return getattr(self.agent, name)


def make_fast6_budget_agent(parts, policy_path: str, value_path: str, seed: int, device: str):
    """S400 on TB-V3 / fast6 (or one part, diagnostic): ``h7c_budget.make_budget_agent``'s configuration and checks,
    with the fast6 checks in place of fast5's."""
    import h7c_arena as ar
    from h7c_budget import BASE, budget

    from analysis import tb_v2_runtime, tb_v2_value, tb_v3, tb_v3_fast5, tb_v3_fast6, tb_v3_net, track_b_guard
    from analysis.mcts_v8_agent import MCTSV8Agent
    from analysis.tb_v2_value_e4v2 import E4v2AttackAgent

    policy, leaf = ar._loaded(policy_path, value_path, device)
    tb_v3.check_identity()
    tb_v3_net.check_models(policy, leaf, policy_path, value_path)
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    tb_v3_fast6.check_sources()
    tb_v3_fast6.check_bound(parts)
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError('analysis.tb_v2_value is not the frozen configuration')
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf,
                       **{**tb_v2_value.TB_V2_VALUE, **budget(FACTOR)}, **tb_v2_value.ENGINE_OPTIONS)
    agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    label = 'fast6' if tuple(parts) == tb_v3_fast6.PARTS else f'fast6 diagnostic: {parts[0]} only'
    agent.name = f'TB-V3 S{BASE["simulations"] * FACTOR} (measurement) / {label}'
    return agent


def _fast5_agent(policy_path, value_path, device, seed):
    from h7c_budget import make_budget_agent

    from rt30 import fast6

    if not fast6.frozen_bindings() or fast6.installed_parts():
        raise RuntimeError('fast6 G2: the fast5 pass runs in a process with a fast6 binding')
    return make_budget_agent(FACTOR, policy_path, value_path, seed, device)


def pass_parts(mode: str) -> tuple:
    from analysis import tb_v3_fast6

    return {'fast6': tb_v3_fast6.PARTS, 'lazy': ('lazy',), 'candidates': ('candidates',)}[mode]


def load_pass(mode: str, policy_path: str, value_path: str, device: str, warmup_task: dict):
    """In a fresh worker: put the process on the pass's runtime, warm both models up, return the agent factory."""
    from functools import partial

    from h7c_selfplay import OPENING
    from run_mcts_v8_benchmark import make_opening

    from renju import Game

    if mode == 'fast5':
        import h7c_arena as ar

        from rt30 import fast6

        ar.install_runtime()
        if not fast6.frozen_bindings() or fast6.installed_parts():
            raise RuntimeError('fast6 G2: a fast5 worker holds a fast6 binding')
        make = partial(_fast5_agent, policy_path, value_path, device)
    else:
        from analysis import tb_v2_runtime, tb_v3_fast6

        tb_v2_runtime.install()
        parts = pass_parts(mode)
        tb_v3_fast6.install(parts)
        make = partial(make_fast6_budget_agent, parts, policy_path, value_path, device=device)

    def factory(seed):
        agent = make(seed=seed)
        check_budget(agent, 400, 800)
        _PASS['budget'] = [agent.base.simulations, agent.base.tactical_simulations]
        return TreeTimed(agent)

    _PASS.update(mode=mode, device=device)

    warm = factory(warmup_task['game_seed'])
    game = Game()
    for move in make_opening(warmup_task['opening_seed'], OPENING['random_plies'], OPENING['radius']):
        game.play(*move)
    warm.base.root_policy(game)
    warm.base.leaf_value(game)
    return factory


# --- the timed pass -----------------------------------------------------------------------------------------------

def _init_worker(mode, model_args, warmup_task, ready, start, start_time):
    global _FACTORY
    factory = load_pass(mode, *model_args, warmup_task)
    ready.put(None)
    start.wait()
    if start_time.value:
        _FACTORY = factory


def _play_timed(task):
    import h7c_selfplay as selfplay

    if _FACTORY is None:
        raise RuntimeError('measurement cancelled during worker startup')
    _TREE_SECONDS.clear()
    _PASS.pop('budget', None)
    row = selfplay.play_game(task, make_agent=_FACTORY)
    return row, perf_counter(), {'v8_tree_seconds': sum(_TREE_SECONDS), 'tree_moves': len(_TREE_SECONDS),
                                 'worker_identity': worker_identity()}


def worker_identity() -> dict:
    """What this worker's process is on, read from its bindings when a game ends (not from the task)."""
    from analysis import tb_v3_fast5, tb_v3_fast6
    from rt30 import fast5, fast6

    exact = [list(p) for p in ((), ('lazy',), ('candidates',), tb_v3_fast6.PARTS) if fast6.bound_exactly(p)]
    mode, device = _PASS.get('mode'), _PASS.get('device')
    runtime = tb_v3_fast5.runtime_hash(device) if mode == 'fast5' else tb_v3_fast6.runtime_hash(device)
    return {'g2_pass': mode, 'fast5_installed': fast5.installed(), 'fast6_parts': exact[0] if len(exact) == 1 else None,
            'runtime_hash': runtime, 'budget': _PASS.get('budget'), 'loaded': fast6.LOADED_SHA256}


def expected_worker(mode: str, identity: dict, loaded=None) -> dict:
    """``loaded``: the SHA-256 of the tree core binary every worker must have loaded (the parent's build record)."""
    return {'g2_pass': mode, 'fast5_installed': True, 'fast6_parts': [] if mode == 'fast5' else list(pass_parts(mode)),
            'runtime_hash': identity.get('runtime_hash'), 'budget': [400, 800], 'loaded': loaded}


def run_pass(mode: str, workers: int, tasks: list[dict], model_args, log=print):
    """One pass in a fresh spawn pool: (records, wall seconds, per-game tree-search seconds)."""
    from hybrid.progress import Progress
    from selfplay_throughput_s400 import _wait_ready

    context = get_context('spawn')
    start, start_time, ready = context.Event(), context.Value('d', 0.0), context.Queue()
    warmup = Progress(f'g2-{mode}-warmup', workers, 'workers', log=log)
    extra = {}
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_init_worker,
                                 initargs=(mode, model_args, tasks[0], ready, start, start_time)) as pool:
            try:
                pending = {pool.submit(_play_timed, task) for task in tasks}
                _wait_ready(ready, pending, warmup)
                progress = Progress(f'g2-{mode}', len(tasks), 'games', log=log)
                start_time.value = progress.started
                start.set()
                rows, finished_at = [], start_time.value
                while pending:
                    done, pending = wait(pending, timeout=progress.every, return_when=FIRST_COMPLETED)
                    for future in done:
                        row, ended, tree = future.result()
                        finished_at = max(finished_at, ended)
                        rows.append(row)
                        extra[row['game_index']] = tree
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


# --- tasks, identities, analysis ----------------------------------------------------------------------------------

def tasks_of(identity: dict) -> list[dict]:
    import h7c_selfplay as selfplay

    selfplay.check_seeds(selfplay.MEASURE_SEED, CYCLE, INDICES, measurement=True)
    return [{'identity': identity, 'game_index': i, 'game_seed': selfplay.game_seed(selfplay.MEASURE_SEED, CYCLE, i),
             'opening_seed': selfplay.opening_seed(selfplay.MEASURE_SEED, CYCLE, i)} for i in INDICES]


def pass_identity(mode: str, base: dict, device: str) -> dict:
    """The run identity of one pass: the generator's (fast5) for fast5, fast6's runtime otherwise."""
    from analysis import tb_v3_fast6

    if mode == 'fast5':
        return {**base, 'g2_pass': mode}
    out = {**base, 'runtime': 'fast6', 'runtime_hash': tb_v3_fast6.runtime_hash(device), 'g2_pass': mode}
    if mode != 'fast6':
        out.update(runtime='fast6-diagnostic', diagnostic_parts=list(pass_parts(mode)))
    return out


def untimed(value):
    if isinstance(value, dict):
        return {k: untimed(v) for k, v in value.items() if k not in TIME_FIELDS}
    if isinstance(value, list):
        return [untimed(v) for v in value]
    return value


def content(record: dict, identity_keys) -> dict:
    return untimed({k: v for k, v in record.items() if k not in identity_keys})


def quantiles(values: list[float]) -> dict:
    if not values:
        return {'median': None, 'p90': None, 'max': None}
    ordered = sorted(values)
    return {'median': statistics.median(ordered), 'p90': ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
            'max': ordered[-1]}


def pass_summary(records: list[dict], wall: float, extra: dict) -> dict:
    plies = [p for r in records for p in r['plies']]
    routes: dict = {}
    for p in plies:
        routes[p['route']] = routes.get(p['route'], 0.0) + p['seconds']
    tree = [p['seconds'] for p in plies if p['route'] == 'tree']
    return {'games': len(records), 'plies': len(plies), 'tree_plies': len(tree), 'tree_seconds': sum(tree),
            'all_seconds': sum(p['seconds'] for p in plies), 'route_seconds': routes, 'tree_move': quantiles(tree),
            'wall_seconds': wall, 'games_per_hour': len(records) * 3600 / wall if wall > 0 else None,
            'v8_tree_seconds': sum(e['v8_tree_seconds'] for e in extra.values())}


_ABSENT = '<absent>'


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def analyze(passes: dict, identities: dict, loaded=None) -> dict:
    """``passes``: mode -> (records, wall, extra). The identity checks, the equality with fast5 and the verdict."""
    from h7c_throughput import first_difference

    reasons, out = [], {'passes': {}}
    if set(passes) != set(PASSES) or set(identities) != set(PASSES):
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'identity',
                'reasons': [f'passes {sorted(passes)} / identities {sorted(identities)}, wanted {list(PASSES)}']}
    identity_keys = set().union(*(set(i) for i in identities.values()))
    want = sorted(INDICES)
    for mode in PASSES:
        records, wall, extra = passes[mode]
        wanted = {k: identities[mode].get(k, _ABSENT) for k in identity_keys}
        indices = sorted(r['game_index'] for r in records)
        bad_identity = [r['game_index'] for r in records if {k: r.get(k, _ABSENT) for k in identity_keys} != wanted]
        bad_worker = [i for i in want if (extra.get(i) or {}).get('worker_identity')
                      != expected_worker(mode, identities[mode], loaded)]
        incomplete = indices != want or any(r['truncated'] or not r['plies'] for r in records)
        bad_times = [r['game_index'] for r in records if not all(_finite(p.get('seconds')) for p in r['plies'])]
        if not _finite(wall) or wall <= 0:
            bad_times.append('wall')
        summary = pass_summary(records, wall, extra) if not bad_times else {}
        out['passes'][mode] = {**summary, 'identity_mismatch_games': bad_identity, 'worker_mismatch_games': bad_worker,
                               'bad_time_games': bad_times, 'complete': not incomplete}
        if bad_identity:
            reasons.append(f'{mode}: {len(bad_identity)} games carry another identity')
        if bad_worker:
            reasons.append(f'{mode}: {len(bad_worker)} games ended in a worker not on the pass\'s runtime and budget')
        if incomplete:
            reasons.append(f'{mode}: the games are not indices 10-69, complete and untruncated')
        if bad_times:
            reasons.append(f'{mode}: times not finite or negative ({bad_times[:5]})')
    if reasons:
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'identity', 'reasons': reasons}
    base = {r['game_index']: content(r, identity_keys) for r in passes['fast5'][0]}
    for mode in PASSES:
        records = passes[mode][0]
        diffs = {}
        for r in records:
            d = first_difference(base[r['game_index']], content(r, identity_keys))
            if d is not None:
                diffs[str(r['game_index'])] = d
        out['passes'][mode]['same_as_fast5'] = len(records) - len(diffs)
        out['passes'][mode]['differences'] = diffs
        if diffs:
            reasons.append(f'{mode}: {len(diffs)} games differ from fast5 (first: {next(iter(diffs.items()))})')
    if reasons:
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'equality', 'reasons': reasons}
    s = out['passes']
    sums = ('tree_seconds', 'all_seconds', 'v8_tree_seconds', 'wall_seconds')
    overflow = [f'{mode}.{key}' for mode in PASSES for key in sums if not _finite(s[mode].get(key))]
    if overflow:  # finite ply times can still sum to inf
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'identity',
                'reasons': [f'time sums not finite: {overflow}']}
    no_time = [mode for mode in PASSES if not s[mode]['tree_seconds'] > 0 or not s[mode]['all_seconds'] > 0]
    if no_time:  # as check_fast6_evidence: every pass, the diagnostics too, has measured tree move time
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'identity',
                'reasons': [f'passes with no tree move time: {no_time}']}

    def ratio_of(key, mode):
        return s[mode][key] / s['fast5'][key] if s['fast5'][key] else None

    out['ratios'] = {mode: {'tree': ratio_of('tree_seconds', mode), 'all': ratio_of('all_seconds', mode),
                            'v8_tree': ratio_of('v8_tree_seconds', mode), 'wall': ratio_of('wall_seconds', mode)}
                     for mode in PASSES}
    ratio = out['ratios']['fast6']['tree']
    out['tree_ratio'] = ratio
    if not math.isfinite(ratio) or not ratio > 0:  # as check_fast6_evidence: no tree move time is no measurement
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'identity',
                'reasons': [f'tree move time fast6 / fast5 = {ratio} is not a positive measurement']}
    if ratio > THRESHOLD:
        return {**out, 'verdict': 'G2_FAIL', 'failure': 'speed',
                'reasons': [f'tree move time fast6 / fast5 = {ratio:.3f} > {THRESHOLD}']}
    return {**out, 'verdict': 'G2_PASS', 'failure': None,
            'reasons': [f'every game equal in all passes; tree move time fast6 / fast5 = {ratio:.3f} <= {THRESHOLD}']}


def write_raw(path: Path, passes: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as handle:
        for mode, (records, _, extra) in passes.items():
            for r in sorted(records, key=lambda r: r['game_index']):
                found = (extra.get(r['game_index']) or {}).get('worker_identity')
                handle.write((json.dumps({'pass': mode, **r, 'worker_identity': found}) + '\n').encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--policy-checkpoint', type=Path, default=ROOT / 'runs/h3_policy_64x4/best.pt')
    parser.add_argument('--value-checkpoint', type=Path, default=ROOT / 'runs/h6_value_head_v3/best.pt')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--raw-out', type=Path, required=True, help='every game of every pass (a fresh .jsonl.gz)')
    parser.add_argument('--allow-dirty', action='store_true', help='smoke runs only: the verdict is NOT_OFFICIAL')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    for path in (args.output, args.raw_out):
        if path is not None and path.exists():
            parser.error(f'{path} exists')
    import h7c_budget as budget
    import h7c_selfplay as selfplay

    from analysis import tb_v3, tb_v3_net, tb_v3_runtime
    from scripts.run_mcts_v8_benchmark import file_sha256

    device = tb_v3_runtime.device_kind(args.device)
    if device != 'cuda':
        parser.error('G2 measures the CUDA runtime')
    if args.workers != WORKERS:
        parser.error(f'G2 runs {WORKERS} workers (ACTOR-1)')
    check_runtime_files(parser)
    git = git_state()
    if git['git_dirty'] is not False and not args.allow_dirty:
        parser.error('the tree has uncommitted changes (or git is unavailable): an official G2 needs a clean tree')
    policy, value = str(args.policy_checkpoint.resolve()), str(args.value_checkpoint.resolve())
    models = tb_v3_net.model_identity(policy, value)
    if models != tb_v3.MODELS:
        parser.error('G2 runs the canonical models (tb_v3.MODELS)')
    base = {**selfplay.run_identity(CYCLE, selfplay.MEASURE_SEED, models, args.device), 'purpose': 'measurement',
            'generator_git': git, 'actor_budget_factor': FACTOR, 'actor_budget_name': 'S400',
            'budget': budget.budget(FACTOR)}
    identities = {mode: pass_identity(mode, base, device) for mode in PASSES}
    practice = ['--allow-dirty'] if args.allow_dirty else []
    inputs = [Path(__file__), *model_files(policy, value)]  # the resolved paths the loaders read
    before = run_state(inputs)
    # The start state must hold the canonical models themselves: a file replaced between the canonical check above
    # and this state would otherwise be the state compared at the end, while the record names the canonical SHA.
    keys = ('policy_checkpoint_sha256', 'policy_metadata_sha256', 'value_checkpoint_sha256', 'value_metadata_sha256')
    if [before['files'][str(p)] for p in model_files(policy, value)] != [tb_v3.MODELS[k] for k in keys]:
        parser.error('a model file changed after the canonical check: the start state is not tb_v3.MODELS')
    passes = {}
    for mode in PASSES:
        print(f'[fast6-g2] pass {mode}: {len(INDICES)} games, {args.workers} workers', flush=True)
        tasks = tasks_of(identities[mode])
        passes[mode] = run_pass(mode, args.workers, tasks, (policy, value, args.device))
    result = analyze(passes, identities, runtime_identity()['tree_core_build']['loaded'])
    raw_sha = write_raw(args.raw_out, passes)
    changed = _changed_now(before, inputs)
    verdict, reasons = official(result['verdict'], result['reasons'], git['git_dirty'], practice + changed)
    seeds = [{'index': t['game_index'], 'game_seed': t['game_seed'], 'opening_seed': t['opening_seed']}
             for t in tasks_of({})]
    payload = {'format': FORMAT, **git, 'tool_sha256': file_sha256(Path(__file__)), **runtime_identity(),
               'models': models, 'device': device, 'workers': args.workers,
               'games': {'seed': selfplay.MEASURE_SEED, 'cycle': CYCLE, 'indices': [INDICES.start, INDICES.stop - 1],
                         'derived': seeds},
               'identities': identities, 'threshold': THRESHOLD, 'metric': "sum of plies[].seconds, route == 'tree'",
               'raw': {'file': str(args.raw_out), 'sha256': raw_sha}, **result, 'verdict': verdict,
               'reasons': reasons, 'practice': practice + changed}
    print(json.dumps({k: payload.get(k) for k in ('verdict', 'reasons', 'tree_ratio', 'ratios')}, indent=1),
          flush=True)
    write_record(args.output, payload)
    return 0 if verdict == 'G2_PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
