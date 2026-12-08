"""Time S400 select_move boundaries with perf_counter and report the cost split by route, without cProfile.

The cProfile tool (`selfplay_cprofile.py`) pays a hook on every Python call, which inflates Python-heavy work and
biases the shares. This tool keeps the same boundaries and groups but times them with `sys.monitoring` events
enabled only on the boundary functions' own code objects, so ordinary Python calls run unhooked. Every game is played
twice, in two passes: a baseline pass with no events and a timed pass, each in a fresh worker process that plays
the games in the same order, so every cache of the engine and its models (the ValueLeaf position cache, the
per-agent VCF cache, any module cache) is in the same state for the same game in both passes. The two game records
must be identical; the report gives the per-route time overhead of the timed pass against the baseline.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gc
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import threading
from time import perf_counter_ns
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import selfplay_cprofile as cprof  # noqa: E402
from scripts import selfplay_throughput_s400 as s400  # noqa: E402

from hybrid.progress import Progress, run_chunks  # noqa: E402

FORMAT = 'selfplay-perf-s400-v1'
BOUNDARIES = cprof.BOUNDARIES
GROUPS = cprof.GROUPS
REQUIRED_TREE_GROUPS = cprof.REQUIRED_TREE_GROUPS
LABELS = tuple(':'.join(key) for key in BOUNDARIES)
SRC = ROOT / 'src'
CALLER_FILE = str(SRC / 'analysis' / 'mcts_v8.py')
# A negative residual larger than this share of the move means the timed boundaries overlapped or the clock failed.
RESIDUAL_TOLERANCE = 1e-6
NOT_PLAIN = 0x20 | 0x80 | 0x100 | 0x200  # CO_GENERATOR, CO_COROUTINE, CO_ITERABLE_COROUTINE, CO_ASYNC_GENERATOR
_worker = None


def boundary_codes(src=SRC):
    """Code objects of every live function the cProfile tool would key as a boundary: {id(code): (code, label, group,
    caller)}. Keys are identities: code objects compare by value, so two equal ones would collapse in a value-keyed
    dict and only one of them would get its events.

    Like `selfplay_cprofile.profile_cost`, a function is a boundary when its file (relative to `src`) and its name
    match an entry of BOUNDARIES; call this after the agent factory has loaded the engine and its runtime.
    """
    prefix = str(src) + '/'
    codes = {}
    for obj in gc.get_objects():
        if not isinstance(obj, types.FunctionType):
            continue
        code = obj.__code__
        if not code.co_filename.startswith(prefix):
            continue
        key = (code.co_filename.removeprefix(prefix), code.co_name)
        boundary = BOUNDARIES.get(key)
        if boundary is None:
            continue
        if code.co_flags & NOT_PLAIN:
            raise RuntimeError(f'{":".join(key)} is a generator or coroutine; enter / exit timing would be wrong')
        codes[id(code)] = (code, ':'.join(key), *boundary)
    return codes


def unresolved(codes):
    found = {info[1] for info in codes.values()}
    return [label for label in LABELS if label not in found]


class BoundaryTimer:
    """Exclusive outermost-boundary timing from PY_START / PY_RETURN / PY_UNWIND events.

    Only the outermost selected boundary on the stack is timed, so the groups partition the move: a boundary that runs
    inside another one (or inside itself) is counted in `nested_calls`, never timed twice. A caller-restricted
    boundary is selected only when its direct caller is that function of `analysis/mcts_v8.py`, as in the cProfile
    tool. Callbacks never raise into the engine: a broken invariant is recorded and raised by `finish`.
    """

    def __init__(self, codes, clock=perf_counter_ns, caller_file=CALLER_FILE):
        self.codes = codes
        self.clock = clock
        self.caller_file = caller_file
        self.thread = threading.get_ident()
        self.reset()

    def reset(self):
        self.stack = []
        self.timing = False
        self.ns = dict.fromkeys(GROUPS, 0)
        self.calls = dict.fromkeys(LABELS, 0)
        self.nested = dict.fromkeys(LABELS, 0)
        self.errors = []

    def _selected(self, code, caller):
        if caller is None:
            return True
        # Frames: 0 _selected, 1 start (the monitoring callback), 2 the boundary call that is starting.
        frame = sys._getframe(2)
        if frame.f_code is not code:
            raise RuntimeError('the starting boundary frame is not where sys.monitoring puts it')
        parent = frame.f_back
        return parent is not None and parent.f_code.co_name == caller and parent.f_code.co_filename == self.caller_file

    def start(self, code, offset):
        try:
            info = self.codes.get(id(code))
            if info is None or info[0] is not code:
                return
            _, label, group, caller = info
            if threading.get_ident() != self.thread:
                self.errors.append(f'boundary {label} entered on another thread')
                return
            try:
                selected = self._selected(code, caller)
            except Exception as exc:
                self.errors.append(f'caller check failed for {label}: {exc!r}')
                selected = False
            timed = selected and not self.timing
            if timed:
                self.calls[label] += 1
                self.timing = True
            elif selected:
                self.nested[label] += 1
            self.stack.append((code, timed, group, self.clock() if timed else 0))
        except Exception as exc:  # never raise into the engine; finish() reports it
            self.errors.append(f'start callback failed: {exc!r}')

    def end(self, code, offset, value=None):
        try:
            now = self.clock()
            info = self.codes.get(id(code))
            if info is None or info[0] is not code:
                return
            if threading.get_ident() != self.thread:
                self.errors.append(f'boundary {info[1]} exited on another thread')
                return
            if not self.stack or self.stack[-1][0] is not code:
                self.errors.append(f'unbalanced boundary exit: {info[1]}')
                return
            _, timed, group, started = self.stack.pop()
            if timed:
                self.ns[group] += now - started
                self.timing = False
        except Exception as exc:  # never raise into the engine; finish() reports it
            self.errors.append(f'end callback failed: {exc!r}')

    def finish(self, move_ns):
        """The move's cost split; raises on a broken invariant or overlapping time."""
        if self.stack:
            self.errors.append(f'{len(self.stack)} boundary calls still open after select_move')
        if self.errors:
            raise RuntimeError('perf boundary timing failed: ' + '; '.join(self.errors[:5]))
        seconds = {group: ns / 1e9 for group, ns in self.ns.items()}
        move_seconds = move_ns / 1e9
        residual = move_seconds - sum(seconds.values())
        if residual < -max(RESIDUAL_TOLERANCE, RESIDUAL_TOLERANCE * move_seconds):
            raise RuntimeError('timed boundaries exceeded the move time')
        seconds['rest'] = max(0.0, residual)
        return {'move_seconds': move_seconds, 'seconds': seconds,
                'boundary_calls': dict(self.calls), 'nested_calls': dict(self.nested)}


@contextmanager
def monitoring(timer, tool=None):
    """Enable the boundary events of `timer` for the duration of the block, then release the tool id."""
    mon = getattr(sys, 'monitoring', None)
    if mon is None:
        raise RuntimeError('perf boundary timing needs Python 3.12 or later (sys.monitoring)')
    tool = mon.PROFILER_ID if tool is None else tool
    if mon.get_tool(tool) is not None:
        raise RuntimeError(f'sys.monitoring tool {tool} is in use by {mon.get_tool(tool)!r}')
    events = mon.events
    mon.use_tool_id(tool, 'selfplay-perf-profile')
    try:
        mon.register_callback(tool, events.PY_START, timer.start)
        mon.register_callback(tool, events.PY_RETURN, timer.end)
        mon.register_callback(tool, events.PY_UNWIND, timer.end)
        for code, *_ in timer.codes.values():
            mon.set_local_events(tool, code, events.PY_START | events.PY_RETURN)
        # PY_UNWIND cannot be set per code object; `end` ignores every other code.
        mon.set_events(tool, events.PY_UNWIND)
        yield timer
    finally:
        mon.set_events(tool, 0)
        for code, *_ in timer.codes.values():
            mon.set_local_events(tool, code, 0)
        for event in (events.PY_START, events.PY_RETURN, events.PY_UNWIND):
            mon.register_callback(tool, event, None)
        mon.free_tool_id(tool)


def _empty_route():
    return {'moves': 0, 'move_seconds': 0.0, 'baseline_moves': 0, 'baseline_move_seconds': 0.0,
            'seconds': dict.fromkeys(GROUPS, 0.0), 'boundary_calls': dict.fromkeys(LABELS, 0),
            'nested_calls': dict.fromkeys(LABELS, 0)}


def _add(routes, route, row):
    out = routes.setdefault(route, _empty_route())
    for key in ('moves', 'move_seconds', 'baseline_moves', 'baseline_move_seconds'):
        out[key] += row.get(key, 0)
    for field in ('seconds', 'boundary_calls', 'nested_calls'):
        for name, value in row.get(field, {}).items():
            out[field][name] += value


class _TimedAgent:
    """Times each select_move; with a timer, also splits it into the boundary groups."""

    def __init__(self, agent, routes, timer):
        self.agent = agent
        self.routes = routes
        self.timer = timer

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def select_move(self, game):
        if self.timer is not None:
            self.timer.reset()
        started = perf_counter_ns()
        move = self.agent.select_move(game)
        move_ns = perf_counter_ns() - started
        route = self.agent.diagnostics.v8_route
        if not route:
            raise RuntimeError('the engine did not report a route for the timed move')
        if self.timer is None:
            _add(self.routes, route, {'baseline_moves': 1, 'baseline_move_seconds': move_ns / 1e9})
        else:
            cost = self.timer.finish(move_ns)
            _add(self.routes, route, {'moves': 1, **cost})
        return move


def _play(task, make_agent, timer, max_plies):
    routes = {}
    play = s400.selfplay.play_game

    def wrapped(seed):
        return _TimedAgent(make_agent(seed), routes, timer)

    if timer is None:
        record = play(task, make_agent=wrapped, max_plies=max_plies)
    else:
        with monitoring(timer):
            record = play(task, make_agent=wrapped, max_plies=max_plies)
    moves = sum(row['moves'] + row['baseline_moves'] for row in routes.values())
    if moves != len(record['plies']):
        raise RuntimeError('the timed move count differs from the game record')
    return record, routes


MODES = ('baseline', 'timed')


def record_digest(record):
    """SHA-256 of the game record without its time fields (h7c_throughput.untimed)."""
    text = json.dumps(s400.throughput.untimed(record), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def play_task(task, make_agent, codes, mode, *, max_plies=None):
    """One game of one pass: timed with `codes` (mode 'timed') or with no events (mode 'baseline')."""
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}')
    timer = BoundaryTimer(codes) if mode == 'timed' else None
    record, routes = _play(task, make_agent, timer, max_plies)
    return {'game_index': task['game_index'], 'mode': mode, 'digest': record_digest(record), 'routes': routes}


def merge_passes(passes):
    """{mode: [play_task results in play order]} -> per-game profiles; refuses differing games or orders."""
    if set(passes) != set(MODES):
        raise RuntimeError(f'expected the passes {MODES}, got {sorted(passes)}')
    indices = {mode: [row['game_index'] for row in rows] for mode, rows in passes.items()}
    if indices['baseline'] != indices['timed']:
        raise RuntimeError('the two passes did not play the same games in the same order')
    games = []
    for base, timed in zip(passes['baseline'], passes['timed']):
        if base['mode'] != 'baseline' or timed['mode'] != 'timed':
            raise RuntimeError('a pass returned a game of the other mode')
        if base['digest'] != timed['digest']:
            raise RuntimeError(f"game {base['game_index']}: the timed play differs from the baseline")
        merged = {}
        for row in (base, timed):
            for route, values in row['routes'].items():
                _add(merged, route, values)
        games.append({'game_index': base['game_index'], 'routes': merged})
    return games


def profile_passes(tasks, load, codes, *, max_plies=None):
    """Both passes in this process (for tests): `load()` returns a fresh agent factory for each pass, standing in for
    the fresh worker process `run` uses, so state shared inside a factory starts over for the second pass."""
    passes = {}
    for mode in MODES:
        make_agent = load()
        passes[mode] = [play_task(task, make_agent, codes, mode, max_plies=max_plies) for task in tasks]
    return merge_passes(passes)


def summarize(game_profiles):
    routes = {}
    for game in game_profiles:
        for route, row in game['routes'].items():
            _add(routes, route, row)
    for route, row in routes.items():
        if row['moves'] != row['baseline_moves']:
            raise RuntimeError(f'route {route}: {row["moves"]} timed moves but {row["baseline_moves"]} baseline moves')
    if 'tree' in routes:
        calls = routes['tree']['boundary_calls']
        for required in REQUIRED_TREE_GROUPS:
            if not any(calls[':'.join(key)] for key, (group, _) in BOUNDARIES.items() if group == required):
                raise RuntimeError(f'tree route had no timed calls to the {required} boundary')
    totals = {}
    for row in routes.values():
        total_s = row['move_seconds']
        row['shares'] = {group: value / total_s if total_s else 0.0 for group, value in row['seconds'].items()}
        base = row['baseline_move_seconds']
        row['overhead'] = total_s / base - 1.0 if base else None
        _add(totals, 'all', row)
    total = totals.get('all', _empty_route())
    total_s, base = total['move_seconds'], total['baseline_move_seconds']
    total['shares'] = {group: value / total_s if total_s else 0.0 for group, value in total['seconds'].items()}
    total['overhead'] = total_s / base - 1.0 if base else None
    return routes, total


def _init_worker(model_args, mode):
    global _worker
    # load_s400 builds and warms one agent, so the engine, its runtime and both adapters are loaded here.
    make_agent = s400.load_s400(*model_args)
    codes = boundary_codes()
    missing = unresolved(codes)
    if missing:
        raise RuntimeError(f'boundaries were not loaded: {missing}')
    _worker = {'make_agent': make_agent, 'codes': codes, 'mode': mode, 'played': 0}


def _play_in_worker(task):
    worker = _worker
    result = play_task(task, worker['make_agent'], worker['codes'], worker['mode'])
    result['worker_order'] = worker['played']
    worker['played'] += 1
    return result


def run_pass(mode, tasks, model_args, log=print):
    """One pass in a fresh single-worker process, which plays the games in task order."""
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'), initializer=_init_worker,
                             initargs=(model_args, mode)) as pool:
        rows = run_chunks(pool, _play_in_worker, tasks,
                          Progress(f's400-perf-{mode}', len(tasks), 'games', log=log), lambda _: 1, unit_name='games')
    if [row['worker_order'] for row in rows] != list(range(len(tasks))):
        raise RuntimeError(f'the {mode} worker did not play the games in task order')
    return rows


def run(args, log=print):
    if args.games < 1:
        raise ValueError('--games must be positive')
    if getattr(sys, 'monitoring', None) is None:
        raise ValueError('perf boundary timing needs Python 3.12 or later (sys.monitoring)')
    identity = s400.measurement_identity(args)
    tasks = s400.measurement_tasks(args.games, identity)
    model_args = s400.model_paths(args)
    passes = {mode: run_pass(mode, tasks, model_args, log=log) for mode in MODES}
    by_route, total = summarize(merge_passes(passes))
    return {'format': FORMAT, 'identity': identity, 'games': args.games, 'python': sys.version.split()[0],
            'pass_order': list(MODES), 'by_route': by_route, 'total': total,
            'scope': 'select_move wall time (perf_counter_ns), grouped by the final route; every game played in a '
                     'baseline pass and then a timed pass, each a fresh single-worker process playing the games '
                     'in the same order, with identical game records',
            'method': 'Boundaries and groups are those of selfplay_cprofile.py. sys.monitoring PY_START / '
                      'PY_RETURN events are enabled only on the boundary code objects (PY_UNWIND globally, '
                      'filtered), and only the outermost selected boundary is timed, so the groups partition the '
                      'move and rest is the remainder. Each pass starts from a fresh process and plays the same '
                      'games in the same order, so engine and model caches match game by game. Overhead is timed / '
                      'baseline move time minus one; it bounds the timing bias and includes run-to-run noise and '
                      'drift between the two passes (always baseline first). Value time includes waiting for the '
                      'GPU result inside the adapter.'}


def main(argv=None):
    parser = s400.measurement_parser(__doc__.splitlines()[0])
    parser.add_argument('--games', type=int, default=10)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f'{args.output} exists')
    try:
        s400.write_report(args.output, run(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
