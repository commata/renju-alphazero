"""V9-D1: TB-V3 plus the candidate D package (docs/h7r/v9/V9-D-ARENA-1-draft.md §2).

A new engine version built from new files only; no frozen file is edited and nothing here is canonical
(``CANONICAL = False``). The agent is assembled as

    E4v2AttackAgent(V9D1Agent(MCTSV8Agent(**TB_V2_VALUE, S-budget, root_vct2_check=False)), config=tb_v3.ATTACK)

- tree route: the base runs without its own selective depth-2 veto; ``V9D1Agent`` applies the rule of
  ``analysis.mcts_v8._vct2_veto`` to the base's final move (after V8-C), with ``RelevanceSelectiveSolver`` instead of
  ``SelectiveSolver`` and TB-V3's budget (20k / 20k / 50k, up to 4 children). The children's order is
  ``mcts_v8._root_order`` on ``diag.v8_root_visits``; V8-C's UNSAFE moves come from ``diag.v8_root_checked``. The
  result is written to ``diag.v8_vct2_*`` in ``_vct2_veto``'s format. ``_vct2_veto`` draws no random number, so the
  tree search and its random stream are TB-V3's.
- stage4 / stage5: the E3-S rule (``analysis.e3_arms``) on V8-A's move with the same solver and budget: check the
  move; if it is proven lost, walk ``e3_arms.stage_defense_order`` (forced defenses, then the widened root) skipping
  the move itself, V8-A's UNSAFE moves and moves lost at once; play the first move not proven lost. A
  ``ValueError`` of the defence order is recorded and no replacement is made (as in V9-D0-1). Stage results go to
  ``d1_info`` only; ``diag.v8_vct2_*`` stays the tree veto's record, as in TB-V3. A replacement sets
  ``diag.v8_changed``.
- every route: ``d1_info`` keeps a snapshot of the base diagnostics taken before any D processing (``base``), the
  check list (move, status, nodes, calls, seconds, replay counts, tier), the final move and its tier.
  ``diag.v6_selected_reasons`` keeps describing the base's move (the reasons are local to the search).

``engine_hash()`` is the SHA-256 of TB-V3's engine hash, the SHA-256 of ``SOURCES`` and ``D_CONFIG``.
"""
from __future__ import annotations

from collections import namedtuple
import hashlib
import json
from pathlib import Path
from time import perf_counter

ENGINE_ID = 'V9-D1'
CANONICAL = False
REPLAY_K = 4
CHECK_BUDGET = {'node_limit': 20_000, 'call_limit': 20_000, 'node_budget': 50_000}
TREE_MAX_CHILDREN = 4
STAGE_ROUTES = ('stage4', 'stage5')
BASE_BUDGET = {'simulations': 50, 'tactical_simulations': 100}
SOURCES = ('src/analysis/v9_relevance.py', 'src/analysis/v9_d1.py')
D_CONFIG = {
    'solver': 'analysis.v9_relevance.RelevanceSelectiveSolver',
    'replay_k': REPLAY_K,
    'budget': CHECK_BUDGET,
    'tree_max_children': TREE_MAX_CHILDREN,
    'stage_routes': list(STAGE_ROUTES),
    'tree_rule': 'analysis.mcts_v8._vct2_veto (fresh solver per check)',
    'stage_rule': 'E3-S: analysis.e3_arms.stage_defense_order with the base candidate_limit / neighborhood_radius',
    'base': 'TB-V3 (tb_v2_value.TB_V2_VALUE, ENGINE_OPTIONS, tb_v3.ATTACK) with root_vct2_check=False',
}
_ROOT = Path(__file__).resolve().parents[2]
_MODELS: dict = {}

Move = tuple[int, int]
_Child = namedtuple('_Child', 'move visits mean_value')


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(root: Path = _ROOT) -> dict:
    return {rel: _sha(Path(root) / rel) for rel in SOURCES}


def engine_hash(root: Path = _ROOT) -> str:
    from . import tb_v3

    payload = {'engine_id': ENGINE_ID, 'tb_v3_engine_hash': tb_v3.ENGINE_HASH, 'sources': source_hashes(root),
               'd_config': D_CONFIG}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def identity(root: Path = _ROOT) -> dict:
    from . import tb_v3

    return {'engine_id': ENGINE_ID, 'canonical': CANONICAL, 'engine_hash': engine_hash(root),
            'tb_v3_engine_hash': tb_v3.ENGINE_HASH, 'sources': source_hashes(root), 'd_config': D_CONFIG}


def check_config() -> None:
    """The tree veto replaces TB-V3's own at TB-V3's budget: refuse if the frozen configuration says otherwise."""
    from .tb_v2_value import TB_V2_VALUE

    tb = {'node_limit': TB_V2_VALUE['vct2_node_limit'], 'call_limit': TB_V2_VALUE['vct2_call_limit'],
          'node_budget': TB_V2_VALUE['vct2_node_budget']}
    if (TB_V2_VALUE['root_vct2_check'] is not True or tb != CHECK_BUDGET
            or TB_V2_VALUE['vct2_max_children'] != TREE_MAX_CHILDREN):
        raise RuntimeError(f'{ENGINE_ID}: TB-V3 tree veto is not the one D replaces ({tb})')


def budget(factor: int) -> dict:
    if not isinstance(factor, int) or factor < 1:
        raise ValueError('the budget factor is an integer of at least 1')
    return {k: v * factor for k, v in BASE_BUDGET.items()}


# --- checks -------------------------------------------------------------------------------------------------------

def run_check(game, move: Move, check_budget: dict, *, solver_cls=None, replay_k: int | None = REPLAY_K) -> dict:
    """One selective depth-2 check of ``move`` for ``game.to_play`` with a fresh solver (``_vct2_veto``'s call)."""
    if solver_cls is None:
        from .v9_relevance import RelevanceSelectiveSolver as solver_cls
    kwargs = {'node_limit': check_budget['node_limit'], 'call_limit': check_budget['call_limit'],
              'node_budget': check_budget['node_budget']}
    if replay_k is not None:
        kwargs['replay_k'] = replay_k
    solver = solver_cls(**kwargs)
    started = perf_counter()
    status = solver._bounded(game, tuple(move), None, None, lambda g: solver.after_move(g, 2)[0])
    return {
        'move': [int(move[0]), int(move[1])],
        'status': status,
        'nodes': int(solver.nodes_used),
        'calls': int(solver.vcf_calls),
        'seconds': round(perf_counter() - started, 6),
        'replay_attempts': int(getattr(solver, 'replay_attempts', 0)),
        'replay_hits': int(getattr(solver, 'replay_hits', 0)),
        'replay_moves': int(getattr(solver, 'replay_moves', 0)),
        'replay_seconds': round(float(getattr(solver, 'replay_seconds', 0.0)), 6),
    }


def _summary(checks: list[dict], final: Move, tier: str, final_status: str, played: Move, started: float) -> dict:
    return {
        'checked': checks,
        'final': [int(final[0]), int(final[1])],
        'final_tier': tier,
        'final_status': final_status,
        'switched': tuple(final) != tuple(played),
        'nodes': sum(c['nodes'] for c in checks),
        'calls': sum(c['calls'] for c in checks),
        'seconds': round(perf_counter() - started, 6),
        'replay_attempts': sum(c['replay_attempts'] for c in checks),
        'replay_hits': sum(c['replay_hits'] for c in checks),
        'replay_moves': sum(c['replay_moves'] for c in checks),
        'replay_seconds': round(sum(c['replay_seconds'] for c in checks), 6),
    }


def root_order(chosen: Move, root_visits) -> list[Move]:
    """``mcts_v8._root_order`` on the children rebuilt from ``diag.v8_root_visits`` (move, visits, mean value)."""
    from .mcts_v8 import _root_order

    children = [_Child(tuple(m), int(v), float(q)) for m, v, q in root_visits]
    return _root_order(tuple(chosen), children)


def tree_d_veto(game, chosen: Move, root_visits, root_checked, diag=None, *, check_budget: dict = CHECK_BUDGET,
                max_children: int = TREE_MAX_CHILDREN, solver_cls=None,
                replay_k: int | None = REPLAY_K) -> tuple[Move, dict]:
    """The rule of ``mcts_v8._vct2_veto`` with the D solver; writes ``diag.v8_vct2_*`` in its format."""
    from .mcts_v8 import _not_immediately_lost
    from .threats import UNSAFE

    started = perf_counter()
    chosen = tuple(chosen)
    root_status = {tuple(m): s for m, s in root_checked}
    statuses: dict[Move, str] = {}
    checks: list[dict] = []

    def proven_lost(move, tier) -> bool:
        c = run_check(game, move, check_budget, solver_cls=solver_cls, replay_k=replay_k)
        c['tier'] = tier
        checks.append(c)
        statuses[tuple(move)] = c['status']
        return c['status'] == UNSAFE

    final, tier = chosen, 'chosen'
    if proven_lost(chosen, 'chosen'):
        for rank, move in enumerate(root_order(chosen, root_visits)[1:max_children], start=2):
            if root_status.get(move) == UNSAFE or not _not_immediately_lost(game, move):
                continue
            if not proven_lost(move, f'rank{rank}'):
                final, tier = move, f'rank{rank}'
                break
    info = _summary(checks, final, tier, statuses[final], chosen, started)
    if diag is not None:
        diag.v8_vct2_checked = tuple(statuses.items())
        diag.v8_vct2_check_nodes = tuple(c['nodes'] for c in checks)
        diag.v8_vct2_switched = final != chosen
        diag.v8_vct2_nodes = info['nodes']
        diag.v8_vct2_seconds = perf_counter() - started
    return final, info


def stage_d_check(game, route: str, played: Move, v7_move: Move, v8a_checked, *, candidate_limit: int,
                  neighborhood_radius: int, check_budget: dict = CHECK_BUDGET, solver_cls=None,
                  replay_k: int | None = REPLAY_K) -> tuple[Move, dict]:
    """The E3-S rule with the D solver (V9-D0-1 ``evaluate_stage_package``, V8-A's own V7 move as the order's
    head). A defence order that does not fit the position (``ValueError``) is recorded: no replacement."""
    from .e3_arms import stage_defense_order
    from .mcts_v8 import _not_immediately_lost
    from .threats import UNSAFE

    started = perf_counter()
    played = tuple(played)
    v8a = {tuple(m): s for m, s in v8a_checked}
    first = run_check(game, played, check_budget, solver_cls=solver_cls, replay_k=replay_k)
    first['tier'] = 'played'
    checks = [first]
    final, tier, final_status = played, 'played', first['status']
    order_error = None
    if first['status'] == UNSAFE:
        try:
            order = stage_defense_order(game, route, tuple(v7_move), candidate_limit=candidate_limit,
                                        neighborhood_radius=neighborhood_radius)
        except ValueError as exc:
            order_error, order = str(exc), []
        for move, move_tier in order:
            if move == played or v8a.get(move) == UNSAFE or not _not_immediately_lost(game, move):
                continue
            c = run_check(game, move, check_budget, solver_cls=solver_cls, replay_k=replay_k)
            c['tier'] = move_tier
            checks.append(c)
            if c['status'] != UNSAFE:
                final, tier, final_status = move, move_tier, c['status']
                break
    info = _summary(checks, final, tier, final_status, played, started)
    info['order_error'] = order_error
    return final, info


# --- agent --------------------------------------------------------------------------------------------------------

def base_snapshot(diag, move: Move) -> dict:
    """The base's diagnostics right after its search, before any D processing (G0-a compares these)."""
    pair = lambda m: [int(m[0]), int(m[1])]  # noqa: E731
    return {
        'route': str(diag.v8_route),
        'move': pair(move),
        'v7_move': pair(diag.v8_v7_move) if diag.v8_v7_move is not None else None,
        'v8_root_visits': [[pair(m), int(v), float(q)] for m, v, q in diag.v8_root_visits],
        'v8_vct_checked': [[pair(m), str(s)] for m, s in diag.v8_vct_checked],
        'v8_root_checked': [[pair(m), str(s)] for m, s in diag.v8_root_checked],
    }


class V9D1Agent:
    """The D package between ``MCTSV8Agent`` (built with ``root_vct2_check=False``) and ``E4v2AttackAgent``."""

    def __init__(self, base, *, check_budget: dict | None = None, replay_k: int = REPLAY_K,
                 max_children: int = TREE_MAX_CHILDREN, solver_cls=None):
        if getattr(base, 'root_vct2_check', False):
            raise ValueError(f'{ENGINE_ID}: the base must run without its own VCT2 veto (root_vct2_check=False)')
        self.base = base
        self.check_budget = dict(check_budget or CHECK_BUDGET)
        self.replay_k = replay_k
        self.max_children = max_children
        self.solver_cls = solver_cls
        self.name = f'{getattr(base, "name", "base")}+D1'
        self.d1_info: dict = {}

    @property
    def diagnostics(self):
        return self.base.diagnostics

    @property
    def candidate_limit(self):
        return self.base.candidate_limit

    @property
    def neighborhood_radius(self):
        return self.base.neighborhood_radius

    def new_game(self) -> None:
        self.d1_info = {}

    def select_move(self, game) -> Move:
        move = tuple(self.base.select_move(game))
        diag = self.base.diagnostics
        info = {'route': str(diag.v8_route), 'base': base_snapshot(diag, move), 'kind': None, 'check': None}
        final = move
        if diag.v8_route == 'tree':
            final, check = tree_d_veto(game, move, diag.v8_root_visits, diag.v8_root_checked, diag,
                                       check_budget=self.check_budget, max_children=self.max_children,
                                       solver_cls=self.solver_cls, replay_k=self.replay_k)
            diag.v8_changed = final != diag.v8_v7_move
            info.update(kind='tree', check=check)
        elif diag.v8_route in STAGE_ROUTES:
            final, check = stage_d_check(game, diag.v8_route, move, diag.v8_v7_move, diag.v8_vct_checked,
                                         candidate_limit=self.base.candidate_limit,
                                         neighborhood_radius=self.base.neighborhood_radius,
                                         check_budget=self.check_budget, solver_cls=self.solver_cls,
                                         replay_k=self.replay_k)
            if check['switched']:
                diag.v8_changed = True
            info.update(kind='stage', check=check)
        info['final'] = [int(final[0]), int(final[1])]
        self.d1_info = info
        return final


def compact_info(agent) -> dict:
    """Per-move record of a V9-D1 agent (``E4v2AttackAgent`` around ``V9D1Agent``): route, D kind, checks
    (move, status, nodes, calls, seconds, replay hits, tier), final, switch, E4 attack over D."""
    from .tb_v2_value_e4v2 import ROUTE

    info = agent.base.d1_info
    check = info.get('check')
    out = {'route': info.get('route'), 'kind': info.get('kind'), 'final': info.get('final'),
           'e4': agent.diagnostics.v8_route == ROUTE}
    if check:
        out.update({
            'checks': [[c['move'], c['status'], c['nodes'], c['calls'], c['seconds'], c['replay_hits'], c['tier']]
                       for c in check['checked']],
            'switched': check['switched'], 'final_tier': check['final_tier'], 'final_status': check['final_status'],
            'replay_attempts': check['replay_attempts'], 'replay_hits': check['replay_hits'],
            'order_error': check.get('order_error'),
        })
    return out


def _loaded(policy_path: str, value_path: str, device: str):
    """The models as ``h7c_arena._loaded`` loads them (one copy per process)."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    if ('p', policy_path) not in _MODELS:
        _MODELS[('p', policy_path)] = RootPolicy(policy_path, threads=1)
    if ('v', value_path, device) not in _MODELS:
        _MODELS[('v', value_path, device)] = ValueLeaf(value_path, device=device, threads=1, expected_sha256=None)
    return _MODELS[('p', policy_path)], _MODELS[('v', value_path, device)]


def install_runtime() -> None:
    from rt30 import fast5

    from . import tb_v2_runtime, tb_v3_fast5

    if not fast5.installed():  # fast4 then fast5 in this process, once (h7c_arena.install_runtime)
        tb_v2_runtime.install()
        tb_v3_fast5.install()


def make_v9_d1_agent(factor: int, policy_path: str, value_path: str, seed: int, device: str, *,
                     require_canonical_models: bool):
    """V9-D1 at S(50 * factor) with these models for one game, after ``h7c_budget.make_budget_agent``'s checks.

    ``require_canonical_models=True`` (arena, E1): the four model SHA-256 must be ``tb_v3.MODELS``. False (G0):
    any model pair ``tb_v3_net.check_models`` accepts (its identity is on ``agent.models``).
    """
    if not isinstance(require_canonical_models, bool):
        raise TypeError('require_canonical_models must be given as a bool')
    from . import tb_v2_runtime, tb_v2_value, tb_v3, tb_v3_fast5, tb_v3_net, track_b_guard

    budget(factor)
    install_runtime()
    policy, leaf = _loaded(policy_path, value_path, device)
    tb_v3.check_identity()
    models = tb_v3_net.check_models(policy, leaf, policy_path, value_path)
    if require_canonical_models and models != dict(tb_v3.MODELS):
        raise ValueError(f'{ENGINE_ID}: the models are not the canonical pair ({policy_path}, {value_path})')
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    tb_v3_fast5.check_bound()
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError('analysis.tb_v2_value is not the frozen configuration')
    agent = assemble(policy, leaf, seed, factor)
    agent.models = models
    return agent


def assemble(policy, leaf, seed: int, factor: int):
    """``E4v2AttackAgent(V9D1Agent(MCTSV8Agent(TB_V2_VALUE, S-budget, root_vct2_check=False)))`` (no checks: the
    factory runs them first)."""
    from . import tb_v2_value, tb_v3
    from .mcts_v8_agent import MCTSV8Agent
    from .tb_v2_value_e4v2 import E4v2AttackAgent

    check_config()
    sims = budget(factor)
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf,
                       **{**tb_v2_value.TB_V2_VALUE, **sims, 'root_vct2_check': False}, **tb_v2_value.ENGINE_OPTIONS)
    agent = E4v2AttackAgent(V9D1Agent(base), attack=True, config=tb_v3.ATTACK)
    agent.name = f'{ENGINE_ID} S{sims["simulations"]}'
    agent.engine_id = ENGINE_ID
    return agent

