"""Regression tests from the T-005 code review (scripts/selfplay_perf_profile.py): they failed before 764b458."""
import sys
import threading
from time import perf_counter_ns
from types import SimpleNamespace

import pytest

from analysis.mcts_v8 import SearchDiagnostics
from scripts import selfplay_perf_profile as perf

pytestmark = pytest.mark.skipif(not hasattr(sys, 'monitoring'), reason='needs Python 3.12+ sys.monitoring')

SRC = perf.ROOT / 'src'


def _relocate(func, module, name=None):
    func.__code__ = func.__code__.replace(co_filename=str(SRC / module), co_name=name or func.__code__.co_name)
    return func


def _busy(ns):
    end = perf_counter_ns() + ns
    while perf_counter_ns() < end:
        pass


def test_shared_value_cache_contaminates_second_play():
    """Blocker proof: h7c_arena._loaded shares one ValueLeaf (and its _cache) across both plays of a game.

    On even game indices (`baseline` then `timed`), `baseline` fills `_cache` with every leaf position of the game,
    so `timed` gets 100% cache hits (zero GPU work), cutting `h6_value_leaf` time in half across a multi-game run
    and skewing `overhead` by odd-vs-even game length.
    """
    class FakeValueLeaf:
        def __init__(self):
            self._cache = {}
            self.misses = 0

        def __call__(self, game):
            key = (tuple(map(tuple, game.board)), game.to_play, game.history[-1] if game.history else None)
            if key not in self._cache:
                self.misses += 1
                _busy(4_000_000)
                self._cache[key] = 0.0
            return self._cache[key]

    class FakeRootPolicy:
        def __call__(self, game):
            _busy(1_000_000)
            return {}

    _relocate(FakeValueLeaf.__call__, 'hybrid/h6_value_leaf.py', '__call__')
    _relocate(FakeRootPolicy.__call__, 'hybrid/h4_policy.py', '__call__')

    shared_policy = FakeRootPolicy()
    leaves = []
    codes = {
        k: v for k, v in perf.boundary_codes().items()
        if k in {id(FakeValueLeaf.__call__.__code__), id(FakeRootPolicy.__call__.__code__)}
    }

    class CachingAgent:
        def __init__(self, seed, shared_leaf):
            self.diagnostics = SearchDiagnostics()
            self.base = SimpleNamespace(leaf_value=shared_leaf, root_policy=shared_policy)

        def select_move(self, game):
            tree = len(game.history) % 2 == 0
            self.diagnostics.v8_route = 'tree' if tree else 'stage2'
            if tree:
                self.base.leaf_value(game)
                self.base.root_policy(game)
            return game.legal_moves()[0]

    # Updated by claude for the fix: the two plays run as separate passes, each from a fresh factory (a fresh worker
    # process in `run`), sharing one ValueLeaf only within a pass.
    def load():
        leaf = FakeValueLeaf()
        leaves.append(leaf)
        return lambda seed: CachingAgent(seed, leaf)

    task = perf.s400.measurement_tasks(1, {})[0]
    game = perf.profile_passes([task], load, codes, max_plies=6)[0]
    tree = game['routes']['tree']
    assert tree['boundary_calls']['hybrid/h6_value_leaf.py:__call__'] == 1
    assert tree['boundary_calls']['hybrid/h4_policy.py:__call__'] == 1
    # Both plays hit 1 tree move; with cache isolation, total misses would be 2 and timed value time >= 4 ms.
    assert sum(leaf.misses for leaf in leaves) == 2
    assert tree['seconds']['h6_value_leaf'] >= 0.004


def test_cross_thread_boundary_exit_after_reset_raises():
    """Minor proof: a boundary entered on another thread before reset() and exiting during select_move is ignored."""
    entered = threading.Event()
    release = threading.Event()

    def policy_call():
        entered.set()
        release.wait(timeout=2.0)

    _relocate(policy_call, 'hybrid/h4_policy.py', '__call__')
    codes = {k: v for k, v in perf.boundary_codes().items() if k == id(policy_call.__code__)}
    timer = perf.BoundaryTimer(codes)

    worker = threading.Thread(target=policy_call)
    with perf.monitoring(timer):
        worker.start()
        assert entered.wait(timeout=2.0)
        # Next select_move calls reset() while the other thread is still inside the boundary.
        timer.reset()
        started = perf_counter_ns()
        release.set()
        worker.join(timeout=2.0)
        move_ns = perf_counter_ns() - started
    with pytest.raises(RuntimeError, match='another thread'):
        timer.finish(move_ns)
