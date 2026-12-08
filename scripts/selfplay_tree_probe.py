"""Measure what the stage-0 tree speed-ups would remove from S400 self-play, without changing a move (T-008).

`docs/h7r/v9/V9-POST-LEARN-PLAN.md` section 6.5 item 4 and `docs/h7r/v9/research/V9-SPEED-RESEARCH.md` name four
numbers to measure before any exact runtime step (fast6) is designed:

(a) the share of tree-move time spent in candidate generation (`_search_candidates_v321` called by the PUCT tree);
(b) lazy leaf expansion (D8): the expansions whose node ends its search with one visit, so its children and priors
    were never read, and the candidate / policy time they cost;
(c) a policy cache (D6) keyed by (board, side to move, last move), the network's input: its hit rate per search,
    per move, per agent and per game, for every policy call and for the calls left after lazy expansion;
(d) duplicate `Game.legal_moves()` calls (the same position asked again) and the `legal_moves_to_mask` calls.

Every game is played three times, each pass in a fresh single-worker process playing the games in the same order
(as `selfplay_perf_profile.py`, T-005): a baseline pass with no events, a timed pass (T-005's boundaries plus a
`candidates` group, outermost boundary only) and a probe pass that records the calls above from `sys.monitoring`
events on those functions only. The three game records must be identical. The probe never calls into the engine:
it reads the arguments and return values of the hooked calls and, when a tree search returns, the visit counts of
the nodes it expanded. Its call times are inclusive with its own callback work inside the call subtracted. Cache
results are simulated over each game's calls in call order (unbounded caches; a hit whose result differs from the
first one is counted as a conflict, which would make that cache inexact) and tallied per final route. `estimates`
combines the timed shares with these ratios; only its `upper_bounds` (whole timed groups) are bounds.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
from multiprocessing import get_context
from pathlib import Path
import sys
import threading
from time import perf_counter_ns
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import selfplay_perf_profile as perf  # noqa: E402
from scripts import selfplay_throughput_s400 as s400  # noqa: E402

from hybrid.progress import Progress, run_chunks  # noqa: E402

FORMAT = 'selfplay-tree-probe-s400-v1'
SRC = ROOT / 'src'
MODES = ('baseline', 'timed', 'probe')
TREE_SEARCH = ('analysis/puct_value_v1.py', 'search_tree_puct_value')
V8_CALLER_FILE = 'analysis/mcts_v8.py'

# The T-005 boundaries plus candidate generation, timed only when the PUCT value tree calls it directly.
TIMED_BOUNDARIES = {**perf.BOUNDARIES, ('search/mcts_v321.py', '_search_candidates_v321'): ('candidates', TREE_SEARCH)}
GROUPS = ('h6_value_leaf', 'h4_policy', 'solver_safety', 'candidates', 'rest')
LABELS = tuple(':'.join(key) for key in TIMED_BOUNDARIES)
REQUIRED_TREE_GROUPS = ('h6_value_leaf', 'h4_policy', 'candidates')

# The probe's hooks: what each one records.
PROBE_KINDS = {
    TREE_SEARCH: 'search',
    ('analysis/puct_v8.py', '_expand'): 'expand',
    ('search/mcts_v321.py', '_search_candidates_v321'): 'candidates',
    ('hybrid/h4_policy.py', '__call__'): 'policy',
    ('renju/game.py', 'legal_moves'): 'legal',
    ('model/masking.py', 'legal_moves_to_mask'): 'mask',
}
SCOPES = ('search', 'move', 'agent', 'game')
VISIT_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, None))
_worker = None


def find_codes(table, src=SRC):
    """{id(code): (code, label, *table[key])} for every live function whose file (relative to `src`) and name are a
    key of `table`; code identities as keys, as in `selfplay_perf_profile.boundary_codes`."""
    prefix = str(src) + '/'
    codes = {}
    for obj in gc.get_objects():
        if not isinstance(obj, types.FunctionType):
            continue
        code = obj.__code__
        if not code.co_filename.startswith(prefix):
            continue
        key = (code.co_filename.removeprefix(prefix), code.co_name)
        value = table.get(key)
        if value is None:
            continue
        if code.co_flags & perf.NOT_PLAIN:
            raise RuntimeError(f'{":".join(key)} is a generator or coroutine; enter / exit events would be wrong')
        codes[id(code)] = (code, ':'.join(key), *(value if isinstance(value, tuple) else (value,)))
    return codes


def timed_codes(src=SRC):
    """Timer codes: (code, label, group, caller) with the caller as (absolute file, function) or None."""
    out = {}
    for key, (code, label, group, caller) in find_codes(TIMED_BOUNDARIES, src).items():
        if isinstance(caller, str):
            caller = (V8_CALLER_FILE, caller)
        out[key] = (code, label, group, None if caller is None else (str(src / caller[0]), caller[1]))
    return out


def probe_codes(src=SRC):
    return find_codes(PROBE_KINDS, src)


def missing(codes, table):
    found = {info[1] for info in codes.values()}
    return [':'.join(key) for key in table if ':'.join(key) not in found]


class TreeTimer(perf.BoundaryTimer):
    """T-005's exclusive outermost-boundary timer with the `candidates` group and per-boundary caller files."""

    def reset(self):
        super().reset()
        self.ns = dict.fromkeys(GROUPS, 0)
        self.calls = dict.fromkeys(LABELS, 0)
        self.nested = dict.fromkeys(LABELS, 0)

    def _selected(self, code, caller):
        if caller is None:
            return True
        # Frames: 0 _selected, 1 start (the monitoring callback), 2 the boundary call that is starting.
        frame = sys._getframe(2)
        if frame.f_code is not code:
            raise RuntimeError('the starting boundary frame is not where sys.monitoring puts it')
        parent = frame.f_back
        return parent is not None and (parent.f_code.co_filename, parent.f_code.co_name) == caller


class Call:
    """One recorded call: its cache key, a digest of its result, inclusive time and where it happened."""
    __slots__ = ('kind', 'key', 'digest', 'ns', 'search', 'move', 'agent', 'context', 'expansion', 'caller', 'color')

    def __init__(self, kind, key, search, move, agent, context=None, expansion=None, caller=None, color=None):
        self.kind, self.key, self.search, self.move, self.agent = kind, key, search, move, agent
        self.context, self.expansion, self.caller, self.color = context, expansion, caller, color
        self.digest = None
        self.ns = 0


def position_key(game):
    """(board, side to move, last move): the policy network's input (its legal mask follows from the board)."""
    last = bytes(game.history[-1]) if game.history else b'\xff\xff'
    return bytes(v + 1 for row in game.board for v in row) + bytes((game.to_play + 1,)) + last


def legal_key(game):
    """Everything `Game.legal_moves` reads: board, side to move, done and whether it is the initial position."""
    return (bytes(v + 1 for row in game.board for v in row)
            + bytes((game.to_play + 1, bool(game.done), bool(game.history))))


def result_digest(value):
    if isinstance(value, dict):
        return hash(tuple(value.items()))
    return hash(tuple(value))


def _code_label(code, src=SRC):
    return f"{code.co_filename.removeprefix(str(src) + '/')}:{code.co_name}"


class TreeProbe:
    """Records the hooked calls of one game from PY_START / PY_RETURN / PY_UNWIND events (see the module doc).

    Callbacks never raise into the engine: a broken invariant is recorded and raised by `end_move`.
    """

    def __init__(self, codes, clock=perf_counter_ns, src=SRC):
        self.codes = codes
        self.clock = clock
        self.src = src
        self.search_file = str(src / TREE_SEARCH[0])
        self.thread = threading.get_ident()
        self.calls = []        # policy, candidates and legal Calls in call order
        self.searches = []     # finished search records
        self.moves = {}        # move id -> {'agent', 'route', 'ns', 'searches', 'nn_calls'}
        self.mask = {'calls': 0, 'ns': 0}
        self.outside = {}      # hooked calls made between moves (the game loop), by label
        self.overhead_ns = 0   # time spent inside the probe's own callbacks, subtracted from enclosing calls
        self.errors = []
        self.stack = []
        self.search = None
        self.expansion = None
        self.pending_candidates = None
        self.move = None
        self.agent = None

    # Moves are opened and closed by the agent wrapper.
    def begin_move(self, agent):
        if self.stack or self.search is not None:
            self.errors.append('a move started inside a hooked call')
        self.move = len(self.moves)
        self.agent = agent
        self.moves[self.move] = {'agent': agent, 'route': None, 'ns': 0, 'searches': [], 'nn_calls': None}

    def end_move(self, route, move_ns, nn_calls=None):
        if self.stack:
            self.errors.append(f'{len(self.stack)} hooked calls still open after select_move')
        if self.errors:
            raise RuntimeError('tree probe failed: ' + '; '.join(self.errors[:5]))
        row = self.moves[self.move]
        row.update(route=route, ns=move_ns, nn_calls=nn_calls)
        self.move = self.agent = None

    def _is_tree_caller(self, frame):
        parent = frame.f_back
        return parent is not None and parent.f_code.co_name == TREE_SEARCH[1] and \
            parent.f_code.co_filename == self.search_file

    def start(self, code, offset):
        entered = None
        try:
            info = self.codes.get(id(code))
            if info is None or info[0] is not code:
                return
            kind = info[2]
            if threading.get_ident() != self.thread:
                self.errors.append(f'{info[1]} entered on another thread')
                return
            entered = self.clock()
            frame = sys._getframe(1)
            if frame.f_code is not code:
                self.errors.append(f'{info[1]}: the starting frame is not where sys.monitoring puts it')
                self.stack.append((code, None, None, 0, 0))
                return
            extra = None
            if self.move is None:
                # The game loop (between moves) is not part of a move: kept on the stack for balance, not recorded.
                self.outside[info[1]] = self.outside.get(info[1], 0) + 1
                kind = None
            elif kind == 'search':
                if self.search is not None:
                    self.errors.append('a tree search started inside another one')
                self.search = {'id': len(self.searches), 'move': self.move,
                               'simulations': int(frame.f_locals['simulations']), 'expansions': []}
                self.expansion = None
                self.pending_candidates = None
            elif kind == 'expand':
                if self.search is not None and self._is_tree_caller(frame):
                    node, moves = frame.f_locals['node'], frame.f_locals['moves']
                    root = node.parent is None
                    pending, self.pending_candidates = self.pending_candidates, None
                    if root == (pending is not None):
                        self.errors.append('an expansion did not follow its candidate call' if not root
                                           else 'the root expansion followed a candidate call')
                    extra = {'node': node, 'root': root, 'moves': len(moves), 'candidates': pending,
                             'policy': [], 'removable': False, 'visits': None}
                    self.search['expansions'].append(extra)
                    self.expansion = extra
            elif kind == 'candidates':
                tree = self.search is not None and self._is_tree_caller(frame)
                extra = Call('candidates', position_key(frame.f_locals['game']),
                             self.search['id'] if tree else None, self.move, self.agent,
                             context='tree' if tree else 'other')
                self.calls.append(extra)
            elif kind == 'policy':
                expansion = self.expansion
                context = 'other' if expansion is None else ('tree_root' if expansion['root'] else 'tree_inner')
                extra = Call('policy', position_key(frame.f_locals['game']),
                             None if expansion is None else self.search['id'], self.move, self.agent,
                             context=context, expansion=expansion)
                if expansion is not None:
                    expansion['policy'].append(extra)
                self.calls.append(extra)
            elif kind == 'legal':
                game = frame.f_locals['self']
                caller = frame.f_back
                extra = Call('legal', legal_key(game), None if self.search is None else self.search['id'],
                             self.move, self.agent, caller=_code_label(caller.f_code, self.src) if caller else '?',
                             color=game.to_play)
                self.calls.append(extra)
            elif kind == 'mask':
                extra = 'mask'
            left = self.clock()
            self.overhead_ns += left - entered
            self.stack.append((code, kind, extra, left, self.overhead_ns))
        except Exception as exc:  # never raise into the engine; end_move reports it
            self.errors.append(f'start callback failed: {exc!r}')

    def end(self, code, offset, value=None):
        try:
            now = self.clock()
            info = self.codes.get(id(code))
            if info is None or info[0] is not code:
                return
            if threading.get_ident() != self.thread:
                self.errors.append(f'{info[1]} exited on another thread')
                return
            if not self.stack or self.stack[-1][0] is not code:
                self.errors.append(f'unbalanced exit: {info[1]}')
                return
            _, kind, extra, started, overhead_at_start = self.stack.pop()
            # Inclusive time without the probe's own callback work inside the call (nested hooked calls' callbacks).
            ns = now - started - (self.overhead_ns - overhead_at_start)
            if kind == 'search':
                self._finish_search()
            elif kind == 'expand':
                if extra is not None:
                    self.expansion = None
            elif kind == 'candidates':
                extra.ns = ns
                extra.digest = result_digest(value) if isinstance(value, list) else None
                if extra.context == 'tree':
                    self.pending_candidates = extra
            elif kind in ('policy', 'legal'):
                extra.ns = ns
                extra.digest = result_digest(value) if isinstance(value, (dict, list)) else None
            elif kind == 'mask':
                self.mask['calls'] += 1
                self.mask['ns'] += ns
            self.overhead_ns += self.clock() - now
        except Exception as exc:  # never raise into the engine; end_move reports it
            self.errors.append(f'end callback failed: {exc!r}')

    def _finish_search(self):
        search = self.search
        self.search = self.expansion = self.pending_candidates = None
        if search is None:
            self.errors.append('a tree search returned that never started')
            return
        expanded = {}
        for expansion in search['expansions']:
            node = expansion['node']
            expanded[id(node)] = expanded.get(id(node), 0) + 1
            expansion['visits'] = node.visits
        for expansion in search['expansions']:
            # Lazy expansion would skip it: an inner node expanded once whose visit count stayed at the expanding one,
            # so no later simulation read its children or priors.
            once = expanded[id(expansion.pop('node'))] == 1
            expansion['removable'] = not expansion['root'] and expansion['visits'] == 1 and once
        self.searches.append(search)
        self.moves[search['move']]['searches'].append(search['id'])

    # Summary of one game.
    def summary(self):
        if self.stack or self.errors:
            raise RuntimeError('tree probe failed after the last move: '
                               + '; '.join(self.errors[:5] or [f'{len(self.stack)} hooked calls still open']))
        routes = {mid: row['route'] for mid, row in self.moves.items()}
        return {'moves': _move_summary(self.moves, self.searches),
                'all': _call_summary(self.calls, self.searches, self.mask, None, routes),
                'tree_route': _call_summary(self.calls, self.searches, None, 'tree', routes),
                'checks': _checks(self.moves, self.searches), 'outside_moves': dict(self.outside)}


def cache_stats(calls, scope, keep=None, count=None):
    """Simulated unbounded cache over `calls` in order, reset at each `scope` id; skips calls outside the scope.

    `keep` removes calls from the simulation (the calls lazy expansion would not make); `count` only decides which
    of the simulated calls are tallied, so a call on another route still fills the cache for later ones (Codex T-008
    review: a tree search whose move E4-v2 turns into own_vct2 warms the game cache for later tree moves).
    """
    seen = {}
    out = {'calls': 0, 'hits': 0, 'ns': 0, 'hit_ns': 0, 'conflicts': 0}
    for call in calls:
        if keep is not None and not keep(call):
            continue
        sid = 0 if scope == 'game' else getattr(call, scope)
        if sid is None:
            continue
        slot = (sid, call.key)
        hit = slot in seen
        if not hit:
            seen[slot] = call.digest
        if count is not None and not count(call):
            continue
        out['calls'] += 1
        out['ns'] += call.ns
        if hit:
            out['hits'] += 1
            out['hit_ns'] += call.ns
            if seen[slot] != call.digest:
                out['conflicts'] += 1
    return out


def _kept_after_lazy(call):
    return call.expansion is None or not call.expansion['removable']


def _call_summary(calls, searches, mask, route, routes):
    """Counters of the calls made in moves whose final route is `route` (all moves when None). Caches are simulated
    over every call of the game in call order and only tallied on the route."""
    def on_route(call):
        return route is None or routes.get(call.move) == route

    if route is not None:
        searches = [s for s in searches if routes.get(s['move']) == route]
    game_calls = {'policy': [], 'candidates': [], 'legal': []}
    for call in calls:
        game_calls[call.kind].append(call)
    by_kind = {kind: [c for c in rows if on_route(c)] for kind, rows in game_calls.items()}
    policy, candidates, legal = by_kind['policy'], by_kind['candidates'], by_kind['legal']
    game_policy, game_legal = game_calls['policy'], game_calls['legal']
    game_tree_candidates = [c for c in game_calls['candidates'] if c.context == 'tree']
    lazy_removed = [e for s in searches for e in s['expansions'] if e['removable']]
    out = {
        'searches': len(searches),
        'simulations': sum(s['simulations'] for s in searches),
        'expansions': _expansion_summary(searches),
        'policy': {
            'calls': len(policy), 'ns': sum(c.ns for c in policy),
            'by_context': _count_ns(policy, lambda c: c.context),
            'lazy_removed': {'calls': sum(len(e['policy']) for e in lazy_removed),
                             'ns': sum(c.ns for e in lazy_removed for c in e['policy'])},
            'cache': {scope: cache_stats(game_policy, scope, count=on_route) for scope in SCOPES},
            'cache_after_lazy': {scope: cache_stats(game_policy, scope, _kept_after_lazy, on_route)
                                 for scope in SCOPES},
        },
        'candidates': {
            'calls': len(candidates), 'ns': sum(c.ns for c in candidates),
            'by_context': _count_ns(candidates, lambda c: c.context),
            'lazy_removed': {'calls': sum(e['candidates'] is not None for e in lazy_removed),
                             'ns': sum(e['candidates'].ns for e in lazy_removed if e['candidates'] is not None)},
            'cache': {scope: cache_stats(game_tree_candidates, scope, count=on_route) for scope in SCOPES},
        },
        'legal': {
            'calls': len(legal), 'ns': sum(c.ns for c in legal),
            'by_caller': _count_ns(legal, lambda c: c.caller),
            'by_color': _count_ns(legal, lambda c: 'black' if c.color == 1 else 'white'),
            'duplicates': {scope: cache_stats(game_legal, scope, count=on_route) for scope in SCOPES},
        },
    }
    if mask is not None:
        out['mask'] = dict(mask)
    return out


def _count_ns(calls, field):
    out = {}
    for call in calls:
        row = out.setdefault(str(field(call)), {'calls': 0, 'ns': 0})
        row['calls'] += 1
        row['ns'] += call.ns
    return out


def _expansion_summary(searches):
    out = {'root': 0, 'inner': 0, 'inner_without_moves': 0, 'removable': 0,
           'inner_visits': {_bin_name(b): 0 for b in VISIT_BINS}}
    for search in searches:
        for e in search['expansions']:
            if e['root']:
                out['root'] += 1
                continue
            out['inner'] += 1
            out['inner_without_moves'] += e['moves'] == 0
            out['removable'] += e['removable']
            out['inner_visits'][_bin_name(_visit_bin(e['visits']))] += 1
    return out


def _bin_name(b):
    low, high = b
    return f'{low}' if low == high else (f'{low}+' if high is None else f'{low}-{high}')


def _visit_bin(visits):
    for low, high in VISIT_BINS:
        if visits >= low and (high is None or visits <= high):
            return (low, high)
    return VISIT_BINS[0]


def _move_summary(moves, searches):
    out = {}
    for row in moves.values():
        r = out.setdefault(row['route'], {'moves': 0, 'probe_move_seconds': 0.0, 'searches': 0})
        r['moves'] += 1
        r['probe_move_seconds'] += row['ns'] / 1e9
        r['searches'] += len(row['searches'])
    return out


def _checks(moves, searches):
    """Soft cross-checks against the engine's own counters; the report shows them, a non-zero count is a finding."""
    by_id = {s['id']: s for s in searches}
    out = {'tree_moves_without_search': 0, 'nn_calls_mismatch': 0, 'roots_not_one_per_search': 0,
           'expansions_over_simulations': 0}
    for row in moves.values():
        if row['route'] != 'tree':
            continue
        if not row['searches']:
            out['tree_moves_without_search'] += 1
            continue
        last = by_id[row['searches'][-1]]
        tree_policy = sum(len(e['policy']) for e in last['expansions'])
        if row['nn_calls'] is not None and tree_policy != row['nn_calls']:
            out['nn_calls_mismatch'] += 1
    for s in searches:
        roots = sum(e['root'] for e in s['expansions'])
        out['roots_not_one_per_search'] += roots != 1
        out['expansions_over_simulations'] += len(s['expansions']) - roots > s['simulations']
    return out


def merge(dst, src):
    """Add the numbers of `src` into `dst`, recursively (dicts of numbers; None values are kept from `src`)."""
    for key, value in src.items():
        if isinstance(value, dict):
            merge(dst.setdefault(key, {}), value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            dst[key] = dst.get(key, 0) + value
        else:
            dst.setdefault(key, value)
    return dst


class _Agent:
    """Times each select_move; opens and closes the move in the probe or splits it with the timer."""

    def __init__(self, agent, rows, recorder, mode, index):
        self.agent, self.rows, self.recorder, self.mode, self.index = agent, rows, recorder, mode, index

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def select_move(self, game):
        if self.mode == 'timed':
            self.recorder.reset()
        elif self.mode == 'probe':
            self.recorder.begin_move(self.index)
        started = perf_counter_ns()
        move = self.agent.select_move(game)
        move_ns = perf_counter_ns() - started
        diag = self.agent.diagnostics
        route = diag.v8_route
        if not route:
            raise RuntimeError('the engine did not report a route for the move')
        if self.mode == 'baseline':
            row = {'baseline_moves': 1, 'baseline_move_seconds': move_ns / 1e9}
        elif self.mode == 'timed':
            row = {'moves': 1, **self.recorder.finish(move_ns)}
        else:
            nn_calls = getattr(diag, 'v8_puct_nn_calls', None) if route == 'tree' else None
            self.recorder.end_move(route, move_ns, nn_calls)
            row = {'probe_moves': 1, 'probe_move_seconds': move_ns / 1e9}
        merge(self.rows.setdefault(route, {}), row)
        return move


def play_task(task, make_agent, codes, mode, *, max_plies=None):
    """One game of one pass: no events (baseline), timed with `codes` (timed) or probed with `codes` (probe)."""
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}')
    recorder = {'baseline': None, 'timed': TreeTimer, 'probe': TreeProbe}[mode]
    recorder = recorder(codes) if recorder else None
    rows = {}
    made = []

    def wrapped(seed):
        made.append(seed)
        return _Agent(make_agent(seed), rows, recorder, mode, len(made) - 1)

    play = s400.selfplay.play_game
    if recorder is None:
        record = play(task, make_agent=wrapped, max_plies=max_plies)
    else:
        with perf.monitoring(recorder):
            record = play(task, make_agent=wrapped, max_plies=max_plies)
    counted = sum(row.get(k, 0) for row in rows.values() for k in ('moves', 'baseline_moves', 'probe_moves'))
    if counted != len(record['plies']):
        raise RuntimeError('the counted move count differs from the game record')
    result = {'game_index': task['game_index'], 'mode': mode, 'digest': perf.record_digest(record), 'routes': rows}
    if mode == 'probe':
        result['probe'] = recorder.summary()
    return result


def merge_passes(passes):
    """{mode: [play_task results in play order]} -> per-game rows; refuses differing games or orders."""
    if set(passes) != set(MODES):
        raise RuntimeError(f'expected the passes {MODES}, got {sorted(passes)}')
    orders = {mode: [row['game_index'] for row in rows] for mode, rows in passes.items()}
    if len({tuple(order) for order in orders.values()}) != 1:
        raise RuntimeError('the passes did not play the same games in the same order')
    games = []
    for rows in zip(*(passes[mode] for mode in MODES)):
        for mode, row in zip(MODES, rows):
            if row['mode'] != mode:
                raise RuntimeError('a pass returned a game of another mode')
            if row['digest'] != rows[0]['digest']:
                raise RuntimeError(f"game {row['game_index']}: the {mode} play differs from the baseline")
        routes = {}
        for row in rows:
            merge(routes, row['routes'])
        games.append({'game_index': rows[0]['game_index'], 'routes': routes, 'probe': rows[2]['probe']})
    return games


def profile_passes(tasks, load, codes_by_mode, *, max_plies=None):
    """All passes in this process (for tests): `load()` returns a fresh agent factory for each pass."""
    passes = {}
    for mode in MODES:
        make_agent = load()
        passes[mode] = [play_task(task, make_agent, codes_by_mode.get(mode), mode, max_plies=max_plies)
                        for task in tasks]
    return merge_passes(passes)


def _ratio(num, den):
    return num / den if den else None


def _cache_rates(stats):
    return {scope: {**row, 'hit_rate': _ratio(row['hits'], row['calls']), 'hit_ns_share': _ratio(row['hit_ns'],
                    row['ns'])} for scope, row in stats.items()}


def _finish_calls(calls):
    """Rates for a merged `_call_summary`."""
    exp = calls['expansions']
    expansions = exp['root'] + exp['inner']
    exp['removable_share_of_expansions'] = _ratio(exp['removable'], expansions)
    exp['removable_share_of_inner'] = _ratio(exp['removable'], exp['inner'])
    policy, candidates, legal = calls['policy'], calls['candidates'], calls['legal']
    tree_policy = sum(policy['by_context'].get(k, {}).get('calls', 0) for k in ('tree_root', 'tree_inner'))
    policy['lazy_removed']['share_of_calls'] = _ratio(policy['lazy_removed']['calls'], policy['calls'])
    policy['lazy_removed']['share_of_tree_calls'] = _ratio(policy['lazy_removed']['calls'], tree_policy)
    policy['lazy_removed']['share_of_ns'] = _ratio(policy['lazy_removed']['ns'], policy['ns'])
    policy['cache'] = _cache_rates(policy['cache'])
    policy['cache_after_lazy'] = _cache_rates(policy['cache_after_lazy'])
    tree_cand = candidates['by_context'].get('tree', {'calls': 0, 'ns': 0})
    candidates['lazy_removed']['share_of_tree_calls'] = _ratio(candidates['lazy_removed']['calls'], tree_cand['calls'])
    candidates['lazy_removed']['share_of_tree_ns'] = _ratio(candidates['lazy_removed']['ns'], tree_cand['ns'])
    candidates['cache'] = _cache_rates(candidates['cache'])
    legal['duplicates'] = _cache_rates(legal['duplicates'])
    return calls


def summarize(games):
    """(routes, probe) for merged games: per-route time split and overheads, and the probe's counters and rates."""
    routes, probe = {}, {}
    for game in games:
        merge(routes, game['routes'])
        merge(probe, game['probe'])
    for route, row in routes.items():
        if not (row.get('moves', 0) == row.get('baseline_moves', 0) == row.get('probe_moves', 0)):
            raise RuntimeError(f'route {route}: the passes counted different moves')
    tree = routes.get('tree')
    if tree is not None:
        calls = tree.get('boundary_calls', {})
        for required in REQUIRED_TREE_GROUPS:
            if not any(calls.get(':'.join(key), 0) for key, (group, _) in TIMED_BOUNDARIES.items()
                       if group == required):
                raise RuntimeError(f'tree route had no timed calls to the {required} boundary')
    total = {}
    for row in routes.values():
        merge(total, row)
    for row in (*routes.values(), total):
        seconds = row.get('move_seconds', 0.0)
        row['shares'] = {group: _ratio(value, seconds) for group, value in row.get('seconds', {}).items()}
        row['timed_overhead'] = _ratio(seconds, row.get('baseline_move_seconds', 0.0))
        row['probe_overhead'] = _ratio(row.get('probe_move_seconds', 0.0), row.get('baseline_move_seconds', 0.0))
        for key in ('timed_overhead', 'probe_overhead'):
            if row[key] is not None:
                row[key] -= 1.0
    if tree is not None:
        tree_calls = probe.get('tree_route', {})
        if not tree_calls.get('searches') or not tree_calls['policy']['calls'] or \
                not tree_calls['candidates']['by_context'].get('tree'):
            raise RuntimeError('the probe saw no tree search, policy call or tree candidate call on the tree route')
    for part in ('all', 'tree_route'):
        if part in probe:
            _finish_calls(probe[part])
    return routes, total, probe


def estimates_for(shares, calls):
    """Shares of move time each stage-0 change would remove, for one part of the report (`shares`: the timed group
    shares; `calls`: the probe's matching call summary).

    `upper_bounds` are whole timed groups: lazy expansion can remove at most all candidate and policy time, a policy
    cache at most all policy time. The other values are estimates, not bounds: they weight the timed groups by the
    probe's time ratios (inclusive times with the probe's own callback work subtracted, so the hooks' dispatch cost
    remains), or by call counts (`*_by_calls`, which assume an equal cost per call). The cache denominators are the
    whole policy population of the part, as the timed group is; after lazy expansion the kept calls move to the second
    selection, so an unbounded cache keeps its hit count per scope but which call's cost a hit saves may change.
    """
    policy, candidates = calls['policy'], calls['candidates']
    cand_share, policy_share = shares.get('candidates') or 0.0, shares.get('h4_policy') or 0.0
    tree_cand = candidates['by_context'].get('tree', {'calls': 0})
    out = {
        'upper_bounds': {'lazy_expansion': cand_share + policy_share, 'policy_cache': policy_share,
                         'candidates': cand_share},
        'lazy_expansion': cand_share * (candidates['lazy_removed']['share_of_tree_ns'] or 0.0)
        + policy_share * (policy['lazy_removed']['share_of_ns'] or 0.0),
        'lazy_expansion_by_calls': cand_share * (_ratio(candidates['lazy_removed']['calls'], tree_cand['calls']) or 0.0)
        + policy_share * (_ratio(policy['lazy_removed']['calls'], policy['calls']) or 0.0),
    }
    for scope in SCOPES:
        hit_ns = policy['cache'][scope]['hit_ns']
        after = policy['cache_after_lazy'][scope]
        out[f'policy_cache_{scope}'] = policy_share * (_ratio(hit_ns, policy['ns']) or 0.0)
        out[f'policy_cache_{scope}_by_calls'] = policy_share * (_ratio(policy['cache'][scope]['hits'],
                                                                       policy['calls']) or 0.0)
        out[f'lazy_plus_policy_cache_{scope}'] = out['lazy_expansion'] + \
            policy_share * (_ratio(after['hit_ns'], policy['ns']) or 0.0)
    return out


def estimates(routes, probe, total=None):
    """{'tree': tree-route estimates, 'all': every move's} (see `estimates_for`); a part without data is None."""
    out = {'tree': None, 'all': None}
    if routes.get('tree') is not None and probe.get('tree_route') is not None:
        out['tree'] = estimates_for(routes['tree']['shares'], probe['tree_route'])
    if total is not None and probe.get('all') is not None:
        out['all'] = estimates_for(total['shares'], probe['all'])
    return out


def _init_worker(model_args, mode):
    global _worker
    make_agent = s400.load_s400(*model_args)
    codes = None
    if mode == 'timed':
        codes = timed_codes()
        left = missing(codes, TIMED_BOUNDARIES)
    elif mode == 'probe':
        codes = probe_codes()
        left = missing(codes, PROBE_KINDS)
    else:
        left = []
    if left:
        raise RuntimeError(f'functions to hook were not loaded: {left}')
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
                          Progress(f's400-probe-{mode}', len(tasks), 'games', log=log), lambda _: 1, unit_name='games')
    if [row['worker_order'] for row in rows] != list(range(len(tasks))):
        raise RuntimeError(f'the {mode} worker did not play the games in task order')
    return rows


def run(args, log=print):
    if args.games < 1:
        raise ValueError('--games must be positive')
    if getattr(sys, 'monitoring', None) is None:
        raise ValueError('the probe needs Python 3.12 or later (sys.monitoring)')
    identity = s400.measurement_identity(args)
    tasks = s400.measurement_tasks(args.games, identity)
    model_args = s400.model_paths(args)
    passes = {mode: run_pass(mode, tasks, model_args, log=log) for mode in MODES}
    routes, total, probe = summarize(merge_passes(passes))
    return {'format': FORMAT, 'identity': identity, 'games': args.games, 'python': sys.version.split()[0],
            'pass_order': list(MODES), 'by_route': routes, 'total': total, 'probe': probe,
            'estimates': estimates(routes, probe, total),
            'scope': 'S400 self-play with the T-005 measurement games; three passes (baseline, timed, probe), each a '
                     'fresh single-worker process playing the games in the same order, with identical game records',
            'method': __doc__.strip()}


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
