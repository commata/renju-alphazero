"""V9-FAST6-1 G0: the comparison rules of the lazy loop against the frozen one (docs/h7r/v9/V9-FAST6-1-draft.md, §5).

The rules (shared by the unit tests, G0-a, and the shadow run, G0-b):
    tree    walk both trees from the root along the same paths. A node present in both must have the same move,
            player_just_moved, prior, visits and value_sum (floats bit for bit). Where both are expanded, the child
            lists (moves in order) must be equal and the walk goes on below. Where only the frozen node is expanded,
            it is an allowed omission when the node is not the root, has one visit, the lazy node has no children,
            and every frozen child has 0 visits; the walk stops there. Anything else is a mismatch.
    stats   simulations, root_prior, value_calls, exact_leaves, terminal_leaves, black / white leaves and value sums
            equal (floats bit for bit); value_seconds (elapsed time) and the lazy-only fields not compared;
            nn_calls(frozen) - nn_calls(lazy) = policy calls the omitted expansions made (an omitted node with
            children, under the policy prior: one call each; an empty candidate list makes none);
            prior_fallbacks(lazy) <= prior_fallbacks(frozen); skipped_expansions = allowed omissions.
"""
from __future__ import annotations

import struct

STAT_FIELDS = ('simulations', 'value_calls', 'exact_leaves', 'terminal_leaves', 'black_leaves', 'black_value_sum',
               'white_leaves', 'white_value_sum')
NODE_FIELDS = ('move', 'player_just_moved', 'prior', 'visits', 'value_sum')


def _bits(value):
    """A value with floats replaced by their IEEE-754 bytes (so 0.0 and -0.0 differ, as they must here)."""
    if isinstance(value, float):
        return struct.pack('<d', value)
    if isinstance(value, dict):
        return {k: _bits(v) for k, v in value.items()}
    return value


def compare_trees(frozen_root, lazy_root) -> dict:
    """Walk both trees (see the module doc): {'nodes', 'omitted', 'omitted_policy_nodes', 'mismatches'}."""
    out = {'nodes': 0, 'omitted': 0, 'omitted_policy_nodes': 0, 'mismatches': []}
    stack = [(frozen_root, lazy_root, ())]
    while stack:
        a, b, path = stack.pop()
        out['nodes'] += 1
        diff = [f for f in NODE_FIELDS if _bits(getattr(a, f)) != _bits(getattr(b, f))]
        if diff:
            out['mismatches'].append({'path': list(path), 'fields': diff})
            continue
        if a.expanded and b.expanded:
            if [c.move for c in a.children] != [c.move for c in b.children]:
                out['mismatches'].append({'path': list(path), 'fields': ['children']})
                continue
            stack.extend((ca, cb, path + (ca.move,)) for ca, cb in zip(a.children, b.children))
        elif a.expanded:
            if a.parent is None or a.visits != 1 or b.children or any(c.visits for c in a.children):
                out['mismatches'].append({'path': list(path), 'fields': ['omission']})
                continue
            out['omitted'] += 1
            out['omitted_policy_nodes'] += bool(a.children)
        elif b.expanded or a.children or b.children:
            out['mismatches'].append({'path': list(path), 'fields': ['expanded']})
    return out


def compare_stats(frozen, lazy, tree: dict, prior: str) -> list[str]:
    """Names of the failed stats checks (empty when the stats agree under the rules above)."""
    bad = [f for f in STAT_FIELDS if _bits(getattr(frozen, f)) != _bits(getattr(lazy, f))]
    if _bits(frozen.root_prior) != _bits(lazy.root_prior):
        bad.append('root_prior')
    saved = tree['omitted_policy_nodes'] if prior == 'policy' else 0
    if frozen.nn_calls - lazy.nn_calls != saved:
        bad.append('nn_calls')
    if lazy.prior_fallbacks > frozen.prior_fallbacks:
        bad.append('prior_fallbacks')
    if getattr(lazy, 'skipped_expansions', tree['omitted']) != tree['omitted']:
        bad.append('skipped_expansions')
    return bad


def root_of(children):
    """The root node of a search, from the root children it returned."""
    return children[0].parent
