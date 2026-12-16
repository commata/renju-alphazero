"""Measure where fast6 S400 self-play time goes, before any fast7 step is designed (T-012).

`docs/h7r/v9/V9-FAST7-PLAN.md` section 4 asks for the split of fast6's remaining time: inside the PUCT loop (policy,
value, candidate generation, the loop itself) and outside it (root preparation, the solver and safety checks, the
non-tree routes), each split into its Python and native parts, so that the fast7 candidates (S1, P1, P3, P4, N1, C1)
can be sized against the GO threshold of plan section 5.

Runtime: TB-V3 / fast6 (both parts) with the canonical models only (`tb_v3.MODELS`; AGENTS.md section 1 keeps
candidate models on fast6 to the `learn_scale` tools). Each worker is put on fast6 by `fast6_g2.load_pass('fast6')`,
the factory of the certified G2 measurement, and checked with `rt30.fast6.installed_parts() == PARTS` and
`tb_v3_fast6.check_bound()`. (`rt30.fast6.frozen_bindings()` checks a clean fast5 process; it is false here by
design.) Nothing rebinds a name: the timer only listens to `sys.monitoring` events on function objects.

Games: the T-005 / T-008 measurement games (seed 8800, cycle 1, game indices 0 .. games-1). Three passes, each a fresh
single-worker process playing the same games in the same order; the three game records must be identical (time
fields aside):
    baseline  no events: the move times the other passes are compared with (overhead)
    timed     PY_START / PY_RETURN / PY_UNWIND events on the BOUNDARIES code objects only. Every boundary call is
              timed inclusively and exclusively (minus the selected boundaries it calls), so the exclusive times plus
              `rest` partition each move. A call made while `_search_lazy` (the fast6 PUCT loop) is on the stack is
              `in` the search, every other call `out` (the loop's own exclusive time is reported `in`). Inclusive time
              counts the outermost call of a label only. Each time is kept twice: wall (`perf_counter_ns`) and
              this thread's CPU time (`thread_time_ns`, read inside the wall interval). Wall minus CPU is time the
              thread was not on a CPU: a CUDA wait, but also OS scheduling and I/O, and a spinning CUDA wait counts
              as CPU time, so the difference is not all removable GPU wait. `calibration` gives the timer's own
              floor per call (an empty boundary pair); shares of very short calls are within it.
              The legal-move, mask and encoding time is also split by its nearest enclosing caller (policy, value or
              other), for P4.
              P3 (reusing, at a node's deferred expansion, the legal mask its first-visit value encoding built) is
              counted exactly: inside each search, the nodes (move sequences, so a transposition is two nodes) whose
              value call ran `encode_game` without a mask are kept, and every policy call in the loop is classed as
              root (the search's first), reusable (its node was value-encoded in this search), value_cache_hit
              (value was called for the node but served from its cache) or no_value (an exact or terminal leaf: no
              value call). Reusable calls whose position had a
              policy call earlier in the game are also counted as p1_overlap (a P1 game cache would serve them).
              P1's hit rate is T-008's (fast6 is exact).
              `_expand` and `leaf_evaluation` calls in the loop give the expansion counts.
    cprofile  cProfile around each `select_move`, kept per route: self time of every function, native (C) functions
              apart, and the native self time per calling Python function. cProfile inflates Python call costs, so
              this pass gives the Python / native proportions and the ranking, not absolute times.

    python -u scripts/fast7_probe.py --policy-checkpoint <H3> --value-checkpoint <H6 v3> --device cuda \\
        --games 10 --output runs/agents/claude/t012/probe.json
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import cProfile
from multiprocessing import get_context
from pathlib import Path
from pstats import Stats
import sys
from time import perf_counter_ns, thread_time_ns

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts import selfplay_perf_profile as perf  # noqa: E402
from scripts import selfplay_throughput_s400 as s400  # noqa: E402
from scripts.selfplay_tree_probe import find_codes, position_key  # noqa: E402

from hybrid.progress import Progress, run_chunks  # noqa: E402

FORMAT = 'fast7-probe-s400-v2'
SRC = ROOT / 'src'
MODES = ('baseline', 'timed', 'cprofile')
SCOPES = ('in', 'out')
CONTAINER = ('analysis/puct_value_lazy.py', '_search_lazy')
DEVICE = 'cuda'  # fast6 is certified on CUDA only (AGENTS.md section 1; V9-FAST6-1 section 3)
# (file relative to src/, function) -> group. Every call of these functions is timed, wherever it happens.
BOUNDARIES = {
    CONTAINER: 'puct_loop',
    ('analysis/puct_v8.py', '_expand'): 'puct_loop',
    ('analysis/puct_value_v1.py', 'leaf_evaluation'): 'puct_loop',
    ('hybrid/h4_policy.py', '__call__'): 'policy',
    ('hybrid/h6_value_leaf.py', '__call__'): 'value',
    ('model/encoding.py', 'encode_game'): 'encode',
    ('model/masking.py', 'legal_moves_to_mask'): 'mask',
    ('renju/game.py', 'legal_moves'): 'legal_moves',
    ('renju/rules.py', 'legal_black_points'): 'legal_moves',
    ('rt30/fast6.py', 'search_candidates'): 'candidates',
    ('search/mcts_v321.py', '_search_candidates_v321'): 'candidates_fallback',
    ('analysis/mcts_v8.py', 'prepare_root_moves'): 'root_prepare',
    ('analysis/puct_value_v1.py', 'exact_leaf'): 'solver',
    ('analysis/e4v2_attack.py', 'decide'): 'solver',
    ('analysis/mcts_v8.py', '_own_vct_attack'): 'solver',
    ('analysis/mcts_v8.py', '_stage_vct_move'): 'solver',
    ('analysis/mcts_v8.py', '_verify_root_choice'): 'solver',
    ('analysis/mcts_v8.py', '_vct2_veto'): 'solver',
    ('search/mcts_v5.py', '_forced_v5_move'): 'solver',
    ('search/mcts_v7.py', '_stage4_v7_move'): 'solver',
    ('search/mcts_v7.py', '_vcf_safety_tiers'): 'solver',
    ('search/mcts_v7.py', '_penalize_within_tiers'): 'solver',
    ('rt30/fast5.py', 'find_vcf_with_stats'): 'solver_vcf_native',
    # v2: the S1 / P4 port targets inside the groups above, so their own (exclusive) time is measured, not inferred
    # from cProfile. Each is a live module-level function or method; nested helpers (threats' `key`) stay in their
    # enclosing function. Calls per 10 games (cProfile, v1 run): 60k to 1.3M, so the event cost stays small.
    ('analysis/threats.py', 'decision'): 'solver_threats',
    ('analysis/threats.py', '_after_move'): 'solver_threats',
    ('analysis/threats.py', 'ordered_moves'): 'solver_order',
    ('analysis/threats.py', '_board_key'): 'solver_board_key',
    ('search/mcts_v321.py', '_fast_pattern_features_for_move'): 'solver_patterns',
    ('search/tactics.py', 'winning_points'): 'solver_winning_points',
    ('analysis/mcts_v8.py', 'vcf'): 'solver_vcf_python',
    ('renju/game.py', 'play'): 'game_play_undo',
    ('renju/game.py', 'undo'): 'game_play_undo',
    ('renju/rules.py', '_classify_black_stone'): 'legal_classify',
}
LABELS = tuple(':'.join(key) for key in BOUNDARIES)
CONTAINER_LABEL = ':'.join(CONTAINER)
POLICY_LABEL = 'hybrid/h4_policy.py:__call__'
VALUE_LABEL = 'hybrid/h6_value_leaf.py:__call__'
ENCODE_LABEL = 'model/encoding.py:encode_game'
EXPAND_LABEL = 'analysis/puct_v8.py:_expand'
LEAF_LABEL = 'analysis/puct_value_v1.py:leaf_evaluation'
OWNED = ('renju/game.py:legal_moves', 'renju/rules.py:legal_black_points', 'renju/rules.py:_classify_black_stone',
         'model/masking.py:legal_moves_to_mask', ENCODE_LABEL)
OWNERS = ('policy', 'value', 'other')
P3_CLASSES = ('root', 'reusable', 'value_cache_hit', 'no_value')
GROUPS = tuple(dict.fromkeys(BOUNDARIES.values())) + ('rest',)
TOP_FUNCTIONS = 80
TOP_NATIVE_CALLERS = 40
_worker = None


def boundary_codes(src=SRC):
    """{id(code): (code, label, group)} for every live function named in BOUNDARIES."""
    return find_codes(BOUNDARIES, src)


def missing(codes):
    found = {info[1] for info in codes.values()}
    return [label for label in LABELS if label not in found]


def _scoped(value=0):
    return {scope: value for scope in SCOPES}


class NestedTimer:
    """Inclusive and exclusive time of every boundary call, split by whether the PUCT loop is on the stack.

    Callbacks never raise into the engine: a broken invariant is recorded and raised by `finish`. The callback work
    between the clock reads of an enclosing boundary is counted in that boundary (the `overhead` of the report).
    """

    def __init__(self, codes, clock=perf_counter_ns, cpu_clock=thread_time_ns, key=None):
        self.codes = codes
        self.clock = clock
        self.cpu_clock = cpu_clock
        self.key = key if key is not None else position_key
        self.game_policy_keys = set()  # positions with a policy call earlier in this game (P1 overlap)
        self.reset()

    def reset(self):
        self.stack = []
        self.open = Counter()
        self.depth = 0
        self.self_ns = {label: _scoped() for label in LABELS}
        self.incl_ns = {label: _scoped() for label in LABELS}
        self.self_cpu_ns = {label: _scoped() for label in LABELS}
        self.incl_cpu_ns = {label: _scoped() for label in LABELS}
        self.calls = {label: _scoped() for label in LABELS}
        self.owned_ns = {label: {owner: 0 for owner in OWNERS} for label in OWNED}
        self.p3 = {name: 0 for name in (*P3_CLASSES, 'p1_overlap')}
        self.search_valued = set()
        self.search_encoded = set()
        self.search_policy_calls = 0
        self.errors = []

    def _owner(self):
        for frame in reversed(self.stack):
            if frame[1] == POLICY_LABEL:
                return 'policy'
            if frame[1] == VALUE_LABEL:
                return 'value'
        return 'other'

    def _observe(self, label):
        """P3 bookkeeping from the starting call's arguments (frame 2: 0 _observe, 1 start, 2 the call)."""
        if label == CONTAINER_LABEL and not self.depth:
            self.search_valued.clear()
            self.search_encoded.clear()
            self.search_policy_calls = 0
            return
        if not self.depth or label not in (POLICY_LABEL, VALUE_LABEL, ENCODE_LABEL):
            return
        frame = sys._getframe(2)
        if frame.f_code is not self.stack_code:
            raise RuntimeError('the starting boundary frame is not where sys.monitoring puts it')
        local = frame.f_locals
        game = local.get('game')
        if game is None:
            raise RuntimeError(f'{label} was called without a game argument')
        # P3 stores the mask on the tree node, so its key is the node: the move sequence that reaches it. Two
        # orders reaching one position are two nodes (a transposition); only P1's game cache keys by position.
        node = tuple(map(tuple, game.history))
        if label == VALUE_LABEL:
            self.search_valued.add(node)
        elif label == ENCODE_LABEL:
            if self.stack and self.stack[-1][1] == VALUE_LABEL and local.get('legal_mask') is None:
                self.search_encoded.add(node)
        else:
            key = self.key(game)
            self.search_policy_calls += 1
            if self.search_policy_calls == 1:
                cls = 'root'
            elif node in self.search_encoded:
                cls = 'reusable'
                if key in self.game_policy_keys:
                    self.p3['p1_overlap'] += 1
            elif node in self.search_valued:
                cls = 'value_cache_hit'
            else:
                cls = 'no_value'
            self.p3[cls] += 1
            self.game_policy_keys.add(key)

    def start(self, code, offset):
        try:
            info = self.codes.get(id(code))
            if info is None or info[0] is not code:
                return
            label = info[1]
            self.stack_code = code
            self._observe(label)
            scope = 'in' if self.depth else 'out'
            self.calls[label][scope] += 1
            outermost = self.open[label] == 0
            self.open[label] += 1
            if label == CONTAINER_LABEL:
                self.depth += 1
            owner = self._owner() if label in OWNED else None
            started = self.clock()
            self.stack.append([code, label, scope, outermost, 0, 0, owner, started, self.cpu_clock()])
        except Exception as exc:  # never raise into the engine; finish() reports it
            self.errors.append(f'start callback failed: {exc!r}')

    def end(self, code, offset, value=None):
        try:
            cpu_now = self.cpu_clock()
            now = self.clock()
            info = self.codes.get(id(code))
            if info is None or info[0] is not code:
                return
            if not self.stack or self.stack[-1][0] is not code:
                self.errors.append(f'unbalanced boundary exit: {info[1]}')
                return
            _, label, scope, outermost, child, cpu_child, owner, started, cpu_started = self.stack.pop()
            inclusive = now - started
            cpu = cpu_now - cpu_started
            self.self_ns[label][scope] += inclusive - child
            if owner is not None:
                self.owned_ns[label][owner] += inclusive - child
            self.self_cpu_ns[label][scope] += cpu - cpu_child
            if outermost:
                self.incl_ns[label][scope] += inclusive
                self.incl_cpu_ns[label][scope] += cpu
            self.open[label] -= 1
            if label == CONTAINER_LABEL:
                self.depth -= 1
            if self.stack:
                self.stack[-1][4] += inclusive
                self.stack[-1][5] += cpu
        except Exception as exc:  # never raise into the engine; finish() reports it
            self.errors.append(f'end callback failed: {exc!r}')

    def finish(self, move_ns):
        """The move's split; raises on a broken invariant or timed boundaries longer than the move."""
        if self.stack:
            self.errors.append(f'{len(self.stack)} boundary calls still open after select_move')
        if self.errors:
            raise RuntimeError('fast7 probe timing failed: ' + '; '.join(self.errors[:5]))
        timed = sum(sum(row.values()) for row in self.self_ns.values())
        rest = move_ns - timed
        if rest < -max(1000, move_ns * perf.RESIDUAL_TOLERANCE):
            raise RuntimeError('timed boundaries exceeded the move time')
        sec = 1e9
        return {'move_seconds': move_ns / sec, 'rest_seconds': max(0, rest) / sec,
                'self_seconds': {k: {s: v / sec for s, v in row.items()} for k, row in self.self_ns.items()},
                'inclusive_seconds': {k: {s: v / sec for s, v in row.items()} for k, row in self.incl_ns.items()},
                'self_cpu_seconds': {k: {s: v / sec for s, v in row.items()} for k, row in self.self_cpu_ns.items()},
                'inclusive_cpu_seconds': {k: {s: v / sec for s, v in row.items()}
                                          for k, row in self.incl_cpu_ns.items()},
                'calls': {k: dict(row) for k, row in self.calls.items()},
                'owned_seconds': {k: {o: v / sec for o, v in row.items()} for k, row in self.owned_ns.items()},
                'p3': dict(self.p3)}


def calibrate(pairs=10000):
    """The timer's floor: wall and CPU self time it records for one empty boundary call, as mean ns."""
    def empty():
        return None

    label = 'renju/game.py:legal_moves'
    code = empty.__code__
    timer = NestedTimer({id(code): (code, label, BOUNDARIES[tuple(label.split(':', 1))])})
    for _ in range(pairs):
        timer.start(code, 0)
        timer.end(code, 0)
    if timer.errors:
        raise RuntimeError('calibration failed: ' + '; '.join(timer.errors[:3]))
    return {'pairs': pairs, 'wall_ns': timer.self_ns[label]['out'] / pairs,
            'cpu_ns': timer.self_cpu_ns[label]['out'] / pairs}


def merge(dst, src):
    """Add `src` into `dst`: numbers add, dicts merge recursively."""
    for key, value in src.items():
        if isinstance(value, dict):
            merge(dst.setdefault(key, {}), value)
        else:
            dst[key] = dst.get(key, 0) + value
    return dst


# --- cProfile pass -------------------------------------------------------------------------------------------------

def function_name(key, src=SRC):
    """A stable name for a pstats key (file, line, function); native functions as '<native> name'."""
    filename, _, name = key
    if filename == '~':
        return f'<native> {name}'
    prefix = str(src) + '/'
    if filename.startswith(prefix):
        filename = filename.removeprefix(prefix)
    return f'{filename}:{name}'


def profile_rows(stats):
    """pstats.Stats -> {'functions': {name: [calls, self_s, cum_s]}, 'native_by_caller': {caller: self_s}}."""
    functions, native_by_caller = {}, {}
    for key, (_, calls, tottime, cumtime, callers) in stats.stats.items():
        name = function_name(key)
        row = functions.setdefault(name, [0, 0.0, 0.0])
        row[0] += calls
        row[1] += tottime
        row[2] += cumtime
        if key[0] == '~':
            for caller, edge in callers.items():
                caller_name = function_name(caller)
                native_by_caller[caller_name] = native_by_caller.get(caller_name, 0.0) + edge[2]
    return {'functions': functions, 'native_by_caller': native_by_caller}


def merge_profile(dst, src):
    for name, row in src['functions'].items():
        out = dst['functions'].setdefault(name, [0, 0.0, 0.0])
        for i in range(3):
            out[i] += row[i]
    for name, value in src['native_by_caller'].items():
        dst['native_by_caller'][name] = dst['native_by_caller'].get(name, 0.0) + value
    return dst


def profile_summary(rows):
    functions = rows['functions']
    native = sum(r[1] for n, r in functions.items() if n.startswith('<native> '))
    total = sum(r[1] for r in functions.values())
    top = sorted(functions.items(), key=lambda item: (-item[1][1], item[0]))[:TOP_FUNCTIONS]
    callers = sorted(rows['native_by_caller'].items(), key=lambda item: (-item[1], item[0]))[:TOP_NATIVE_CALLERS]
    return {'self_seconds': total, 'native_self_seconds': native, 'python_self_seconds': total - native,
            'native_share': native / total if total else None,
            'top_functions': [{'function': n, 'calls': r[0], 'self_seconds': r[1], 'cumulative_seconds': r[2]}
                              for n, r in top],
            'native_by_caller': [{'caller': n, 'native_self_seconds': v} for n, v in callers]}


# --- passes --------------------------------------------------------------------------------------------------------

class _Agent:
    """Times each select_move and hands it to the pass's recorder."""

    def __init__(self, agent, rows, mode, timer, profiles):
        self.agent, self.rows, self.mode, self.timer, self.profiles = agent, rows, mode, timer, profiles

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def select_move(self, game):
        profiler = None
        if self.mode == 'timed':
            self.timer.reset()
        elif self.mode == 'cprofile':
            profiler = cProfile.Profile()
            profiler.enable()
        started = perf_counter_ns()
        try:
            move = self.agent.select_move(game)
        finally:
            if profiler is not None:
                profiler.disable()
        move_ns = perf_counter_ns() - started
        diag = self.agent.diagnostics
        route = diag.v8_route
        if not route:
            raise RuntimeError('the engine did not report a route for the move')
        row = {f'{self.mode}_moves': 1, f'{self.mode}_move_seconds': move_ns / 1e9}
        if route == 'tree':
            row[f'{self.mode}_v8_tree_seconds'] = float(diag.v8_tree_seconds)
        if self.mode == 'timed':
            row.update(self.timer.finish(move_ns))
        elif self.mode == 'cprofile':
            rows = profile_rows(Stats(profiler))
            merge_profile(self.profiles.setdefault(route, {'functions': {}, 'native_by_caller': {}}), rows)
        merge(self.rows.setdefault(route, {}), row)
        return move


def play_task(task, make_agent, codes, mode, *, max_plies=None):
    """One game of one pass."""
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}')
    timer = NestedTimer(codes) if mode == 'timed' else None
    rows, profiles = {}, {}

    def wrapped(seed):
        return _Agent(make_agent(seed), rows, mode, timer, profiles)

    play = s400.selfplay.play_game
    if timer is None:
        record = play(task, make_agent=wrapped, max_plies=max_plies)
    else:
        with perf.monitoring(timer):
            record = play(task, make_agent=wrapped, max_plies=max_plies)
    counted = sum(row.get(f'{mode}_moves', 0) for row in rows.values())
    if counted != len(record['plies']):
        raise RuntimeError('the counted move count differs from the game record')
    return {'game_index': task['game_index'], 'mode': mode, 'digest': perf.record_digest(record), 'routes': rows,
            'profiles': profiles}


def merge_passes(passes):
    """{mode: [play_task results in play order]} -> (routes, profiles); refuses differing games or orders."""
    if set(passes) != set(MODES):
        raise RuntimeError(f'expected the passes {MODES}, got {sorted(passes)}')
    orders = {mode: [row['game_index'] for row in rows] for mode, rows in passes.items()}
    if len({tuple(order) for order in orders.values()}) != 1:
        raise RuntimeError('the passes did not play the same games in the same order')
    routes, profiles = {}, {}
    for rows in zip(*(passes[mode] for mode in MODES)):
        for mode, row in zip(MODES, rows):
            if row['mode'] != mode:
                raise RuntimeError('a pass returned a game of another mode')
            if row['digest'] != rows[0]['digest']:
                raise RuntimeError(f"game {row['game_index']}: the {mode} play differs from the baseline")
            merge(routes, row['routes'])
            for route, prof in row['profiles'].items():
                merge_profile(profiles.setdefault(route, {'functions': {}, 'native_by_caller': {}}), prof)
    return routes, profiles


def expansions_of(row):
    """Expansion counts in the loop. `deferred` counts the childless re-expansions too (rare; not separable)."""
    calls = row.get('calls', {})
    searches = calls.get(CONTAINER_LABEL, {}).get('out', 0)
    expansions = calls.get(EXPAND_LABEL, {}).get('in', 0)
    leaves = calls.get(LEAF_LABEL, {}).get('in', 0)
    return {'searches': searches, 'expansions': expansions, 'deferred': max(0, expansions - searches),
            'leaf_evaluations': leaves}


def _route_split(row):
    """Group shares of the timed move time, the search / outside split and the cross-checks of one route."""
    move = row.get('timed_move_seconds', 0.0)
    groups = {group: _scoped(0.0) for group in GROUPS}
    for label, scoped in row.get('self_seconds', {}).items():
        group = BOUNDARIES[tuple(label.split(':', 1))]
        for scope, value in scoped.items():
            groups[group][scope] += value
    groups['rest']['out'] += row.get('rest_seconds', 0.0)
    cpu = {group: _scoped(0.0) for group in GROUPS if group != 'rest'}
    for label, scoped in row.get('self_cpu_seconds', {}).items():
        group = BOUNDARIES[tuple(label.split(':', 1))]
        for scope, value in scoped.items():
            cpu[group][scope] += value
    cpu['puct_loop'] = {'in': cpu['puct_loop']['in'] + cpu['puct_loop']['out'], 'out': 0.0}
    # The loop is entered from outside it, but its own (exclusive) time is spent in the search.
    groups['puct_loop'] = {'in': groups['puct_loop']['in'] + groups['puct_loop']['out'], 'out': 0.0}
    search = row.get('inclusive_seconds', {}).get(CONTAINER_LABEL, _scoped(0.0))
    in_search = search['in'] + search['out']
    out = {'move_seconds': move, 'puct_loop_seconds': in_search, 'outside_loop_seconds': move - in_search,
           'groups': groups, 'groups_cpu': cpu,
           'owned_seconds': row.get('owned_seconds', {}),
           'p3': row.get('p3', {}),
           'expansions': expansions_of(row),
           'cpu_share_of_wall': {g: {sc: (cpu[g][sc] / groups[g][sc] if groups[g][sc] else None) for sc in SCOPES}
                                 for g in cpu},
           'shares': {g: {s: (v / move if move else None) for s, v in sc.items()} for g, sc in groups.items()}}
    base = row.get('baseline_move_seconds')
    out['overhead'] = {mode: (row.get(f'{mode}_move_seconds', 0.0) / base - 1.0) if base else None
                       for mode in ('timed', 'cprofile')}
    if 'timed_v8_tree_seconds' in row:
        out['v8_tree_seconds'] = row['timed_v8_tree_seconds']
        out['puct_loop_within_v8_tree'] = in_search <= row['timed_v8_tree_seconds'] + 1e-6
    return out


def summarize(routes, profiles):
    by_route = {}
    for route, row in routes.items():
        moves = {mode: row.get(f'{mode}_moves', 0) for mode in MODES}
        if len(set(moves.values())) != 1:
            raise RuntimeError(f'route {route}: move counts differ between passes {moves}')
        by_route[route] = {'moves': moves['baseline'], **_route_split(row),
                           'by_label': {'self_seconds': row.get('self_seconds', {}),
                                        'inclusive_seconds': row.get('inclusive_seconds', {}),
                                        'self_cpu_seconds': row.get('self_cpu_seconds', {}),
                                        'inclusive_cpu_seconds': row.get('inclusive_cpu_seconds', {}),
                                        'calls': row.get('calls', {})},
                           'cprofile': profile_summary(profiles[route]) if route in profiles else None}
    if 'tree' in routes and not routes['tree'].get('calls', {}).get(CONTAINER_LABEL, {}).get('out'):
        raise RuntimeError('tree route had no timed fast6 PUCT loop call: is fast6 installed?')
    total_row, total_prof = {}, {'functions': {}, 'native_by_caller': {}}
    for row in routes.values():
        merge(total_row, row)
    for prof in profiles.values():
        merge_profile(total_prof, prof)
    total = {**_route_split(total_row), 'cprofile': profile_summary(total_prof)}
    # The v8 tree time exists for tree moves only; the per-route check is in by_route['tree'].
    total.pop('v8_tree_seconds', None)
    total.pop('puct_loop_within_v8_tree', None)
    return by_route, total


# --- workers -------------------------------------------------------------------------------------------------------

def _sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def model_files(policy, value):
    """The four SHA-256 of a model pair, keyed as `tb_v3.MODELS` (checkpoint and metadata files, by file bytes)."""
    policy, value = Path(policy), Path(value)
    return {'policy_checkpoint_sha256': _sha256(policy),
            'policy_metadata_sha256': _sha256(policy.with_suffix('.json')),
            'value_checkpoint_sha256': _sha256(value),
            'value_metadata_sha256': _sha256(value.with_name('best.json'))}


def check_canonical(policy, value):
    # Hashed here rather than through the candidate-model module: this tool never builds candidate models.
    from analysis import tb_v3

    models = model_files(policy, value)
    if models != tb_v3.MODELS:
        raise ValueError('the fast7 probe runs fast6 with the canonical models only (tb_v3.MODELS); AGENTS.md '
                         'section 1 keeps candidate models on fast6 to the learn_scale tools')
    return models


def check_device(device):
    if device != DEVICE:
        raise ValueError(f'the fast7 probe runs fast6 on {DEVICE!r} only (its certification); got {device!r}')


def check_certified_runtime(device, certified_hash=None):
    """The runtime this process would run is the one the committed fast6 evidence certifies."""
    from analysis import tb_v3_fast6, tb_v3_fast6_evidence

    check_device(device)
    if certified_hash is None:
        certified_hash = tb_v3_fast6_evidence.check_fast6_evidence()['runtime_hash_cuda']
    actual = tb_v3_fast6.runtime_hash(device)
    if actual != certified_hash:
        raise ValueError(f'fast6 runtime hash {actual[:12]} is not the certified {certified_hash[:12]}')
    return actual


def check_fast6_worker():
    from analysis import tb_v3_fast6
    from rt30 import fast6

    if fast6.installed_parts() != tb_v3_fast6.PARTS:
        raise RuntimeError(f'fast7 probe: fast6 parts {fast6.installed_parts()}, wanted {tb_v3_fast6.PARTS}')
    tb_v3_fast6.check_bound(tb_v3_fast6.PARTS)


def _init_worker(model_args, mode, certified_hash):
    global _worker
    from scripts import fast6_g2

    policy, value, device = model_args
    check_device(device)
    check_canonical(policy, value)
    warmup = s400.measurement_tasks(1, {})[0]
    make_agent = fast6_g2.load_pass('fast6', policy, value, device, warmup)
    check_fast6_worker()
    check_certified_runtime(device, certified_hash)
    codes = None
    if mode == 'timed':
        codes = boundary_codes()
        left = missing(codes)
        if left:
            raise RuntimeError(f'functions to time were not loaded: {left}')
    _worker = {'make_agent': make_agent, 'codes': codes, 'mode': mode, 'played': 0,
               'calibration': calibrate() if mode == 'timed' else None}


def _play_in_worker(task):
    worker = _worker
    result = play_task(task, worker['make_agent'], worker['codes'], worker['mode'])
    check_fast6_worker()
    result['calibration'] = worker['calibration']
    result['worker_order'] = worker['played']
    worker['played'] += 1
    return result


def run_pass(mode, tasks, model_args, certified_hash, log=print):
    """One pass in a fresh single-worker process, which plays the games in task order."""
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn'), initializer=_init_worker,
                             initargs=(model_args, mode, certified_hash)) as pool:
        rows = run_chunks(pool, _play_in_worker, tasks,
                          Progress(f'fast7-probe-{mode}', len(tasks), 'games', log=log), lambda _: 1,
                          unit_name='games')
    if [row['worker_order'] for row in rows] != list(range(len(tasks))):
        raise RuntimeError(f'the {mode} worker did not play the games in task order')
    return rows


def identity_of(args):
    from analysis import tb_v3_fast6

    policy, value, device = s400.model_paths(args)
    check_device(device)
    check_canonical(policy, value)
    runtime_hash = check_certified_runtime(device)
    identity = s400.measurement_identity(args)
    identity.update(runtime='fast6', runtime_hash=runtime_hash,
                    fast6=tb_v3_fast6.provenance(device), purpose='measurement (T-012 fast7 probe)')
    return identity


def run(args, log=print):
    if args.games < 1:
        raise ValueError('--games must be positive')
    if getattr(sys, 'monitoring', None) is None:
        raise ValueError('the probe needs Python 3.12 or later (sys.monitoring)')
    identity = identity_of(args)
    tasks = s400.measurement_tasks(args.games, identity)
    model_args = s400.model_paths(args)
    passes = {mode: run_pass(mode, tasks, model_args, identity['runtime_hash'], log=log) for mode in MODES}
    by_route, total = summarize(*merge_passes(passes))
    return {'format': FORMAT, 'identity': identity, 'games': args.games, 'python': sys.version.split()[0],
            'pass_order': list(MODES), 'by_route': by_route, 'total': total,
            'calibration': passes['timed'][0]['calibration'], 'method': __doc__.strip()}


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
