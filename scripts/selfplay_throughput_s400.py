"""Measure S400 self-play throughput after all workers have warmed up."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
import json
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
from queue import Empty
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'src', ROOT / 'scripts'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import h7c_arena as arena  # noqa: E402
import h7c_budget as budget  # noqa: E402
import h7c_selfplay as selfplay  # noqa: E402
import h7c_throughput as throughput  # noqa: E402
from hybrid.progress import Progress  # noqa: E402
from renju import Game  # noqa: E402

FORMAT = 'selfplay-throughput-s400-v1'
CYCLE = 1
FACTOR = 8
GAMES_PER_WORKER = 8
_worker_factory = None


def measurement_tasks(games, identity):
    indices = range(games)
    selfplay.check_seeds(selfplay.MEASURE_SEED, CYCLE, indices, measurement=True)
    return [
        {'identity': identity, 'game_index': i,
         'game_seed': selfplay.game_seed(selfplay.MEASURE_SEED, CYCLE, i),
         'opening_seed': selfplay.opening_seed(selfplay.MEASURE_SEED, CYCLE, i)}
        for i in indices
    ]


def measurement_identity(args):
    from analysis import tb_v3_net

    git = arena._git()
    if git['dirty'] is not False or not git['commit']:
        raise ValueError('the measurement requires a clean Git checkout')
    models = tb_v3_net.model_identity(args.policy_checkpoint, args.value_checkpoint)
    return {**selfplay.run_identity(CYCLE, selfplay.MEASURE_SEED, models, args.device),
            'purpose': 'measurement', 'generator_git': git, 'actor_budget_factor': FACTOR,
            'actor_budget_name': 'S400', 'budget': budget.budget(FACTOR)}


def load_s400(policy, value, device):
    """Load the worker's models and prime both inference paths before timed games."""
    from run_mcts_v8_benchmark import make_opening

    make_agent = partial(budget.make_budget_agent, FACTOR, policy, value, device=device)
    task = measurement_tasks(1, {})[0]
    warmup = make_agent(task['game_seed'])
    game = Game()
    for move in make_opening(task['opening_seed'], selfplay.OPENING['random_plies'], selfplay.OPENING['radius']):
        game.play(*move)
    warmup.base.root_policy(game)
    warmup.base.leaf_value(game)
    return make_agent


def _init_worker(load, model_args, ready, start, start_time):
    global _worker_factory
    factory = load(*model_args)
    ready.put(None)
    start.wait()
    if start_time.value:
        _worker_factory = factory


def _play_timed(task):
    if _worker_factory is None:
        raise RuntimeError('measurement cancelled during worker startup')
    row = selfplay.play_game(task, make_agent=_worker_factory)
    return row, perf_counter()


def _wait_ready(ready, pending, progress):
    while progress.done < progress.total:
        try:
            ready.get(timeout=1.0)
        except Empty:
            # A broken pool completes futures even if no worker signals ready.
            for future in pending:
                if future.done():
                    future.result()
            progress.heartbeat()
        else:
            progress.update()


def run_setting(workers, tasks, model_args, *, load=load_s400, log=print):
    if not 1 <= workers <= len(tasks):
        raise ValueError('a timing run needs at least one game per worker')
    context = get_context('spawn')
    start = context.Event()
    start_time = context.Value('d', 0.0)
    label = f's400-w{workers}'
    warmup = Progress(f'{label}-warmup', workers, 'workers', log=log)
    ready = context.Queue()
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_init_worker,
                                 initargs=(load, model_args, ready, start, start_time)) as pool:
            try:
                pending = {pool.submit(_play_timed, task) for task in tasks}
                _wait_ready(ready, pending, warmup)
                progress = Progress(label, len(tasks), 'games', log=log)
                start_time.value = progress.started
                start.set()
                rows = []
                finished_at = start_time.value
                while pending:
                    done, pending = wait(pending, timeout=progress.every, return_when=FIRST_COMPLETED)
                    for future in done:
                        row, ended = future.result()
                        finished_at = max(finished_at, ended)
                        rows.append(row)
                        progress.update()
                    if not done:
                        progress.heartbeat()
            except BaseException:
                # Release blocked initializers on startup failure too so shutdown can reap them.
                start.set()
                pool.shutdown(cancel_futures=True)
                raise
    finally:
        ready.close()
        ready.join_thread()
    return rows, finished_at - start_time.value


def sweep(workers, games, identity, measure):
    if not workers or min(workers) < 1 or len(set(workers)) != len(workers):
        raise ValueError('worker counts must be distinct positive integers')
    minimum = max(workers) * GAMES_PER_WORKER
    games = minimum if games is None else games
    if games < minimum:
        raise ValueError(f'every setting needs the same games and at least {minimum} games')
    tasks = measurement_tasks(games, identity)
    reference = None
    timings, comparisons = [], []
    for count in workers:
        records, elapsed = measure(count, tasks)
        if (len(records) != games or {r['game_index'] for r in records} != set(range(games))
                or any(r['truncated'] or not r['plies'] for r in records) or not isfinite(elapsed) or elapsed <= 0):
            raise ValueError(f'{count} workers returned incomplete games or invalid timing')
        if reference is None:
            reference = records
        comparison = throughput.compare_runs(reference, records)
        comparisons.append({'workers': count, **comparison})
        timings.append(elapsed)
    payload = {'format': FORMAT, 'identity': identity, 'games': games, 'comparisons': comparisons}
    diverged = [row['workers'] for row in comparisons if row['identical'] != games]
    if diverged:
        return {**payload, 'verdict': 'SWEEP_REPRO_FAIL', 'diverged_workers': diverged, 'chosen_workers': None}
    rows = [{'workers': count, 'wall_seconds': elapsed, 'games_per_hour': games * 3600 / elapsed}
            for count, elapsed in zip(workers, timings)]
    return {**payload, 'verdict': 'SWEEP_PASS', 'rows': rows, 'chosen_workers': throughput.choose(rows),
            'timing': 'wall time from releasing all warmed workers to completion of the last game',
            'choice_rule': f'fewest workers within {throughput.CHOICE_SHARE:.0%} of the best games per hour'}


def measurement_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--policy-checkpoint', type=Path, required=True)
    parser.add_argument('--value-checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='cuda', help='value device (policy remains on CPU)')
    parser.add_argument('--output', type=Path, required=True, help='write the JSON report to a fresh file')
    return parser


def model_paths(args):
    return str(args.policy_checkpoint.resolve()), str(args.value_checkpoint.resolve()), args.device


def write_report(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as out:
        json.dump(payload, out, indent=2)
        out.write('\n')
    print(f'Wrote {path}', flush=True)


def main(argv=None):
    parser = measurement_parser(__doc__)
    parser.add_argument('--workers', type=int, nargs='+', default=throughput.SWEEP_WORKERS)
    parser.add_argument('--games', type=int, help='games per setting (default: 8 times the largest worker count)')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f'{args.output} exists')
    try:
        measure = partial(run_setting, model_args=model_paths(args))
        payload = sweep(args.workers, args.games, measurement_identity(args), measure)
        write_report(args.output, payload)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0 if payload['verdict'] == 'SWEEP_PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
