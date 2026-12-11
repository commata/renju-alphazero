"""fast6 part L: the PUCT value tree with lazy leaf expansion (docs/h7r/v9/V9-FAST6-1-draft.md, sections 1.1, 2.1).

The frozen loop (``analysis.puct_value_v1.search_tree_puct_value``, unchanged) expands a leaf on its first visit:
candidate list, policy prior and children, then the leaf value. The children and priors are first read when the node
is selected again. This loop expands a non-root node when it is selected the second time instead, right there, and
then goes on selecting below it, so:
    - an expansion happens at the same node, with the same move sequence (the same ``Game`` state, history included)
      as in the frozen loop, hence the same candidates, child order and priors;
    - leaf values are asked for the same states in the same order, and every backup adds the same values;
    - every selection is the same (visits, value sums and priors are equal), and so are the root children
      (move, prior, visits, value sum) and the chosen move.
What differs: a non-root node whose search ends after one visit is never expanded (no candidate or policy call), so
``nn_calls`` and ``prior_fallbacks`` can only go down. A non-terminal node that has no candidates is expanded again on
every later visit, as the frozen loop does.

The functions this loop runs are the frozen ones (``puct_v8._expand`` / ``_select``, ``puct_value_v1.backup`` /
``leaf_evaluation``); only the order of the loop differs. The loop body takes its candidate generator as an argument:
``search_tree_puct_value_lazy`` passes this module's global ``_search_candidates_v321`` at call time (the name
``rt30.fast6.install`` rebinds for part C), and the G0 shadow run passes the C generator itself.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from renju import Game
from search.mcts_v321 import _search_candidates_v321

from .puct_v8 import PUCT_PRIORS, PUCTNode, _expand, _select
from .puct_value_v1 import PUCTValueStats, backup, leaf_evaluation

Move = tuple[int, int]


@dataclass
class PUCTLazyStats(PUCTValueStats):
    """Diagnostics of the lazy loop (never in a move record)."""
    deferred_expansions: int = 0     # non-root expansions made when a visited node was selected again
    childless_reexpansions: int = 0  # expansions again of an expanded node without children (as the frozen loop)
    skipped_expansions: int = 0      # non-root, non-terminal nodes visited once and left unexpanded at the end


def _search_lazy(game: Game, root_moves: list[Move], simulations: int, *, c_puct: float, prior: str, policy,
                 leaf_value, candidate_limit: int, neighborhood_radius: int, stats: PUCTValueStats | None,
                 candidates):
    """The loop body; ``candidates(state, limit, radius)`` is the candidate generator."""
    if prior not in PUCT_PRIORS:
        raise ValueError(f"prior must be one of {PUCT_PRIORS}")
    if prior == "policy" and policy is None:
        raise ValueError("the policy prior needs a policy callable")
    if leaf_value is None:
        raise ValueError("search_tree_puct_value needs a leaf_value callable")
    if not root_moves:
        raise ValueError("search_tree_puct_value needs at least one root move")
    stats = stats if stats is not None else PUCTLazyStats()
    lazy = isinstance(stats, PUCTLazyStats)
    state = deepcopy(game)
    root_length = len(state.history)
    root = PUCTNode(parent=None, move=None, player_just_moved=None)
    _expand(root, state, list(root_moves), prior, policy, stats)
    stats.root_prior = {c.move: c.prior for c in root.children}
    deferred = reexpanded = skipped = 0
    for _ in range(simulations):
        node = root
        expanded_now = False
        while True:
            while node.expanded and node.children and not state.done:
                node = _select(node, c_puct)
                state.play(*node.move)
            if state.done or node.visits == 0 or node.expanded:
                break
            # A visited, unexpanded node selected again: the expansion the frozen loop made on its first visit.
            _expand(node, state, candidates(state, candidate_limit, neighborhood_radius), prior, policy, stats)
            deferred += 1
            skipped -= 1
            if not node.children:
                expanded_now = True
                break
        if state.done:
            stats.terminal_leaves += 1
            if state.winner is None:
                backup(node, 0.0, state.to_play)
            else:
                backup(node, 1.0, state.winner)
        else:
            if node.visits == 0:
                skipped += 1  # a new leaf: evaluated without expansion
            elif not expanded_now:
                # Expanded with no candidates: the frozen loop expands such a node again on every visit.
                _expand(node, state, candidates(state, candidate_limit, neighborhood_radius), prior, policy, stats)
                reexpanded += 1
            value, player = leaf_evaluation(state, leaf_value, stats)
            backup(node, value, player)
        while len(state.history) > root_length:
            state.undo()
        stats.simulations += 1
    if lazy:
        stats.deferred_expansions += deferred
        stats.childless_reexpansions += reexpanded
        stats.skipped_expansions += skipped
    best = max(root.children, key=lambda c: (c.visits, c.mean_value, c.prior, (-c.move[0], -c.move[1])))
    return best.move, root.children


def search_tree_puct_value_lazy(game: Game, root_moves: list[Move], simulations: int, *, c_puct: float, prior: str,
                                policy=None, leaf_value=None, candidate_limit: int, neighborhood_radius: int,
                                priority_top_k: int, random=None, stats: PUCTValueStats | None = None):
    """``puct_value_v1.search_tree_puct_value`` with lazy expansion: the same signature, checks and return value
    (chosen move, root children). ``random`` and ``priority_top_k`` are unused, as there."""
    return _search_lazy(game, root_moves, simulations, c_puct=c_puct, prior=prior, policy=policy,
                        leaf_value=leaf_value, candidate_limit=candidate_limit,
                        neighborhood_radius=neighborhood_radius, stats=stats, candidates=_search_candidates_v321)
