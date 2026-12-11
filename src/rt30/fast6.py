"""Sixth exact speed-up (V9-FAST6-1; docs/h7r/v9/V9-FAST6-1-draft.md): fast5 plus two parts, rebound by name.

    lazy        ``analysis.mcts_v8.search_tree_puct_value`` -> ``analysis.puct_value_lazy.search_tree_puct_value_lazy``
                (the PUCT value tree expands a leaf when it is selected the second time, not on its first visit)
    candidates  every alias of ``search.mcts_v321._search_candidates_v321`` -> ``search_candidates`` below
                (the native generator of ``rt30/treecore/tree_core.c``; anything it does not take on goes to the
                frozen function itself)
Both keep every move, root visit and record field but the policy call counters (the contract's sections 1, 4).
The certified runtime is both parts on (``analysis.tb_v3_fast6``); one part alone is for the G0 / G2 diagnostics.

``PATCH_SITES`` is the one list of names ``install`` rebinds and ``frozen_bindings`` checks: the call site of the
tree search in ``analysis.mcts_v8`` and the candidate aliases in the six modules that import the generator. The
modules that define the fast6 functions (this one, ``analysis.puct_value_lazy``, ``rt30.treecore``) are not
checked. ``install`` refuses when a module loaded from ``src/`` holds the frozen generator under a name outside
the list. Nothing here edits a frozen file; the process is changed, never the checkout.
"""
from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

from analysis import puct_value_lazy, puct_value_v1
from search import mcts_v321

try:
    from .treecore import _tree_core as _native
except ImportError:  # not built on this machine
    _native = None

MODE = 'fast6'
PARTS = ('lazy', 'candidates')
FROZEN_SEARCH = puct_value_v1.search_tree_puct_value
LAZY_SEARCH = puct_value_lazy.search_tree_puct_value_lazy
FROZEN_CANDIDATES = mcts_v321._search_candidates_v321
CANDIDATE_MODULES = ('search.mcts_v321', 'search.mcts_v5', 'analysis.puct_v8', 'analysis.puct_value_v1',
                     'analysis.mcts_v8', 'analysis.puct_value_lazy')
PATCH_SITES = {
    'lazy': (('analysis.mcts_v8', 'search_tree_puct_value'),),
    'candidates': tuple((module, '_search_candidates_v321') for module in CANDIDATE_MODULES),
}
_SRC = Path(__file__).resolve().parents[1]
_MISSING = object()


def available() -> bool:
    return _native is not None


def candidates_native(game, limit, radius):
    """The native list, or None where the frozen function must answer (the contract's section 1.2): a finished
    game, the initial position, arguments that are not plain ints or out of range, and whatever the C side
    declines (an unusual board, no stone, too few local legal moves)."""
    if (game.done or type(limit) is not int or type(radius) is not int or limit < 1 or radius < 0
            or game._is_initial_position()):
        return None
    return _native.candidates(game.board, game.to_play, limit, radius)


def search_candidates(game, limit, radius):
    """``search.mcts_v321._search_candidates_v321`` with the same result for every input."""
    moves = candidates_native(game, limit, radius)
    return FROZEN_CANDIDATES(game, limit, radius) if moves is None else moves


FAST = {'lazy': LAZY_SEARCH, 'candidates': search_candidates}
FROZEN = {'lazy': FROZEN_SEARCH, 'candidates': FROZEN_CANDIDATES}


def _site(module: str, name: str):
    loaded = sys.modules.get(module)
    return _MISSING if loaded is None else getattr(loaded, name, _MISSING)


def frozen_bindings() -> bool:
    """Every name of ``PATCH_SITES`` in a loaded module holds the frozen function (a clean fast5 process)."""
    return all(_site(module, name) in (_MISSING, FROZEN[part])
               for part, sites in PATCH_SITES.items() for module, name in sites)


def installed_parts() -> tuple[str, ...]:
    """The parts bound at every one of their sites (diagnostics; a site of an unloaded module counts as not)."""
    return tuple(part for part in PARTS
                 if all(_site(module, name) is FAST[part] for module, name in PATCH_SITES[part]))


def stray_aliases() -> list[str]:
    """Names outside ``PATCH_SITES``, in modules loaded from ``src/`` (this one excepted), that hold the frozen
    generator: a caller ``install`` would miss."""
    sites = {site for part in PATCH_SITES.values() for site in part}
    out = []
    for module in list(sys.modules.values()):
        name = getattr(module, '__name__', None)
        path = getattr(module, '__file__', None)
        if module is None or name == __name__ or not path:
            continue
        try:
            if not Path(path).resolve().is_relative_to(_SRC):
                continue
        except (OSError, ValueError):
            continue
        for attr, value in list(getattr(module, '__dict__', {}).items()):
            if value is FROZEN_CANDIDATES and (name, attr) not in sites:
                out.append(f'{name}.{attr}')
    return sorted(out)


def installed() -> bool:
    """Both parts bound at every site and no stray frozen alias."""
    return installed_parts() == PARTS and not stray_aliases()


def _load_sites() -> None:
    for part in PATCH_SITES.values():
        for module, _ in part:
            import_module(module)


def install(parts=PARTS) -> dict:
    """Put this process on fast5 (``analysis.tb_v3_fast5.install``), then rebind the chosen parts; returns the
    names rebound. Strict: an unknown part, a missing or stale native build, or a stray alias fails."""
    parts = tuple(parts)
    if not parts or any(part not in PARTS for part in parts) or len(set(parts)) != len(parts):
        raise ValueError(f'fast6 parts must be distinct names among {PARTS}: {parts}')
    parts = tuple(part for part in PARTS if part in parts)
    if 'candidates' in parts:
        from .treecore import build

        if _native is None:
            raise RuntimeError('fast6 needs the native tree core: python -m rt30.treecore.build (run in src/)')
        reason = build.stale()
        if reason is not None:
            raise RuntimeError(f'fast6: the native tree core is stale ({reason}); '
                               'python -m rt30.treecore.build --if-stale (run in src/)')
    from analysis import tb_v3_fast5

    tb_v3_fast5.install()
    _load_sites()
    stray = stray_aliases()
    if stray:
        raise RuntimeError(f'fast6: the frozen candidate generator is bound outside PATCH_SITES: {stray}')
    bound = {}
    for part in parts:
        for module, name in PATCH_SITES[part]:
            setattr(sys.modules[module], name, FAST[part])
        bound[part] = [f'{module}.{name}' for module, name in PATCH_SITES[part]]
    if installed_parts() != parts:
        raise RuntimeError(f'fast6: installed {installed_parts()}, wanted {parts}')
    return bound


def uninstall() -> int:
    """Put the frozen functions back at every site (fast5 stays); fails unless ``frozen_bindings`` then holds."""
    count = 0
    for part, sites in PATCH_SITES.items():
        for module, name in sites:
            loaded = sys.modules.get(module)
            if loaded is not None and getattr(loaded, name, _MISSING) is FAST[part]:
                setattr(loaded, name, FROZEN[part])
                count += 1
    if not frozen_bindings():
        raise RuntimeError('fast6: a patch site still holds another function after uninstall')
    return count
