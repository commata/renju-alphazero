"""Seventh exact speed-up (V9-FAST7-1; docs/h7r/v9/V9-FAST7-1-draft.md): fast6 plus six solver helpers in C.

    order           ``analysis.threats.ordered_moves``                 (the sort after ``game.legal_moves()``)
    patterns        ``search.mcts_v321._fast_pattern_features_for_move``
    winning_points  ``search.tactics.winning_points``
    board_key       ``analysis.threats._board_key``
    legal_black     ``renju.rules.legal_black_points``                (as ``Game.legal_moves`` calls it)
    mask            ``model.masking.legal_moves_to_mask``             (the index list only; the tensor stays torch's)

Each wrapper returns what the frozen function returns (the contract's section 2). The wrapper checks the inputs
first: what the original answers without computing (a cell off the board or taken, a black move the bound
``forbidden_reason`` refuses, a mask input that is not a list or tuple of (int, int) on the board) the wrapper
answers in Python, with the original's own object or the original's expression and exceptions, and counts it as
``handled``; everything else goes to ``rt30/solvercore/solver_core.c`` and counts as ``native``. No wrapper calls
the frozen function: an input outside the ported domain (a board that is not 15 x 15 ints in {-1, 0, 1}, a player
other than +/-1) raises instead of falling back.

``BINDINGS`` is the one list of (module, name) sites that ``install`` rebinds, in both modes:
    native   the C wrappers (the fast7 runtime, ``analysis.tb_v3_fast7`` / ``tb_v3_fast7g``)
    shadow   for G0-b: each site calls the frozen function and the C wrapper on the same input, compares the two
             results (or exceptions) strictly, and goes on with the frozen one; ``shadow_counts`` has the
             comparisons and the mismatches per part
The defining modules of ``renju.rules.legal_black_points`` and ``model.masking.legal_moves_to_mask`` are not sites:
their names stay the frozen oracle (as fast4 keeps ``renju.rules.forbidden_reason``). ``install`` puts the process on
fast6 first (both parts), imports every site module, refuses a frozen alias outside ``BINDINGS`` in a module loaded
from ``src/`` (``stray_aliases``), rebinds, and checks that every site holds the chosen wrapper and that no wrapper
is bound outside the list (``spread_aliases``). Nothing here edits a frozen file.
"""
from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

from analysis import threats
from renju import rules
from search import mcts_v321, tactics


def _file_sha256(path) -> str | None:
    import hashlib

    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _load_native():
    """The solver core and the SHA-256 of the file it was loaded from (None when the file changed while it loaded
    or the module was loaded before this one), as ``rt30.fast6._load_native``."""
    from importlib.util import find_spec

    name = f'{__package__}.solvercore._solver_core'
    cached = sys.modules.get(name)
    if cached is not None:
        return cached, None
    try:
        spec = find_spec(name)
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return None, None
    before = _file_sha256(spec.origin)
    try:
        from .solvercore import _solver_core as native
    except ImportError:
        return None, None
    after = _file_sha256(native.__file__)
    return native, (before if before is not None and before == after else None)


_native, LOADED_SHA256 = _load_native()  # not built on this machine: (None, None)

MODE = 'fast7'
PARTS = ('order', 'patterns', 'winning_points', 'board_key', 'legal_black', 'mask')
MODES = ('native', 'shadow')
BINDINGS = {
    'order': (('analysis.threats', 'ordered_moves'), ('analysis.e4v2_attack', 'ordered_moves'),
              ('analysis.selective_vct', 'ordered_moves')),
    'patterns': tuple((module, '_fast_pattern_features_for_move') for module in (
        'search.mcts_v321', 'search.mcts_v5', 'analysis.e4_attack', 'analysis.mcts_v8', 'analysis.selective_vct')),
    'winning_points': (('search.tactics', 'winning_points'), ('analysis.puct_value_v1', 'winning_points')),
    'board_key': (('analysis.threats', '_board_key'), ('analysis.mcts_v8', '_board_key')),
    'legal_black': (('renju.game', 'legal_black_points'),),
    'mask': (('hybrid.h4_policy', 'legal_moves_to_mask'), ('model.encoding', 'legal_moves_to_mask')),
}
ORACLES = {'legal_black': ('renju.rules', 'legal_black_points'), 'mask': ('model.masking', 'legal_moves_to_mask')}

_SRC = Path(__file__).resolve().parents[1]
_MISSING = object()

# The frozen functions, taken before anything is rebound (the mask's on first use: model.masking needs torch).
_FROZEN = {
    'order': threats.ordered_moves,
    'patterns': mcts_v321._fast_pattern_features_for_move,
    'winning_points': tactics.winning_points,
    'board_key': threats._board_key,
    'legal_black': rules.legal_black_points,
}


def frozen(part: str):
    """The frozen function of ``part``."""
    if part == 'mask':
        return import_module('model.masking').legal_moves_to_mask
    return _FROZEN[part]


def available() -> bool:
    return _native is not None


# ---- counters ----------------------------------------------------------------------------------------------------
_INDEX = {part: i for i, part in enumerate(PARTS)}
_NATIVE = [0] * len(PARTS)
_HANDLED = [0] * len(PARTS)
_COMPARED = [0] * len(PARTS)
_MISMATCHED = [0] * len(PARTS)
_MISMATCH_EXAMPLES: list[dict] = []
MAX_EXAMPLES = 20
ORDER, PATTERNS, WINNING_POINTS, BOARD_KEY, LEGAL_BLACK, MASK = range(len(PARTS))


def counts() -> dict:
    """Per part: calls the C core answered (``native``) and calls the wrapper answered in Python (``handled``)."""
    return {part: {'native': _NATIVE[i], 'handled': _HANDLED[i]} for part, i in _INDEX.items()}


def shadow_counts() -> dict:
    """Per part: shadow comparisons and mismatches, plus up to ``MAX_EXAMPLES`` mismatch descriptions."""
    return {'parts': {part: {'compared': _COMPARED[i], 'mismatched': _MISMATCHED[i]} for part, i in _INDEX.items()},
            'examples': [dict(e) for e in _MISMATCH_EXAMPLES]}


def reset_counts() -> None:
    for values in (_NATIVE, _HANDLED, _COMPARED, _MISMATCHED):
        values[:] = [0] * len(PARTS)
    _MISMATCH_EXAMPLES.clear()


# ---- the C wrappers ----------------------------------------------------------------------------------------------
def ordered_moves(game):
    """``analysis.threats.ordered_moves``, exact."""
    legal = game.legal_moves()
    out = _native.order(game.board, legal, game.history[-1] if game.history else None)
    _NATIVE[ORDER] += 1
    return out


def pattern_features_for_move(game, player, move, *, assume_legal=False):
    """``search.mcts_v321._fast_pattern_features_for_move``, exact."""
    row, col = move
    if not rules.inside(row, col) or game.board[row][col] != rules.EMPTY:
        _HANDLED[PATTERNS] += 1
        return mcts_v321._NO_PATTERN
    if not assume_legal and player == rules.BLACK:
        # the original's legality check, through the name it looks up (fast4 binds the native classifier there)
        if mcts_v321.forbidden_reason(game.board, row, col) is not None:
            _HANDLED[PATTERNS] += 1
            return mcts_v321._NO_PATTERN
    immediate, max_run, fours, threes, four_three = _native.pattern(game.board, player, row, col)
    _NATIVE[PATTERNS] += 1  # counted only once C has answered
    return mcts_v321.PatternFeatures(True, immediate, max_run, fours, threes, four_three)


def winning_points(board, player):
    """``search.tactics.winning_points``, exact."""
    out = _native.winning_points(board, player)
    _NATIVE[WINNING_POINTS] += 1
    return out


def board_key(game):
    """``analysis.threats._board_key``, exact."""
    out = _native.board_key(game.board)
    _NATIVE[BOARD_KEY] += 1
    return out


def legal_black_points(board):
    """``renju.rules.legal_black_points``, exact."""
    out = _native.legal_black(board)
    _NATIVE[LEGAL_BLACK] += 1
    return out


_MASKING = []


def _masking():
    if not _MASKING:
        _MASKING.append(import_module('model.masking'))
    return _MASKING[0]


def legal_moves_to_mask(moves, *, device=None):
    """``model.masking.legal_moves_to_mask``, exact: the same tensor calls, the index list from C."""
    m = _masking()
    mask = m.torch.zeros(m.ACTION_COUNT, dtype=m.torch.bool, device=device)
    indices = _native.mask_indices(moves)
    if indices is None:  # not a list or tuple of (int, int) on the board: the original's expression and errors
        indices = [m.coordinate_to_action(row, col) for row, col in moves]
        mask[indices] = True
        _HANDLED[MASK] += 1
    else:
        mask[indices] = True
        _NATIVE[MASK] += 1
    return mask


FAST = {'order': ordered_moves, 'patterns': pattern_features_for_move, 'winning_points': winning_points,
        'board_key': board_key, 'legal_black': legal_black_points, 'mask': legal_moves_to_mask}


# ---- shadow mode (G0-b) ------------------------------------------------------------------------------------------
def _outcome(call):
    try:
        return True, call()
    except Exception as error:  # noqa: BLE001 - the exception itself is what is compared
        return False, error


def _same(part: str, a, b) -> bool:
    if part == 'mask':
        return (type(a) is type(b) and a.dtype == b.dtype and a.device == b.device and tuple(a.shape) == tuple(b.shape)
                and bool((a == b).all()))
    return type(a) is type(b) and repr(a) == repr(b)  # repr tells True from 1 and a list from a tuple


def _shadow(part: str):
    index = _INDEX[part]
    fast = FAST[part]

    def shadow(*args, **kwargs):
        if part == 'mask':
            # a one-shot iterable, positional or ``moves=``: both calls get the same elements (the frozen call would
            # exhaust it)
            if args and not isinstance(args[0], (list, tuple)):
                args = (tuple(args[0]), *args[1:])
            if 'moves' in kwargs and not isinstance(kwargs['moves'], (list, tuple)):
                kwargs = {**kwargs, 'moves': tuple(kwargs['moves'])}
        ok, value = _outcome(lambda: frozen(part)(*args, **kwargs))
        fast_ok, fast_value = _outcome(lambda: fast(*args, **kwargs))
        _COMPARED[index] += 1
        if ok and fast_ok:
            same = _same(part, value, fast_value)
        elif not ok and not fast_ok:
            same = type(value) is type(fast_value) and str(value) == str(fast_value)
        else:
            same = False
        if not same:
            _MISMATCHED[index] += 1
            if len(_MISMATCH_EXAMPLES) < MAX_EXAMPLES:
                _MISMATCH_EXAMPLES.append({'part': part, 'frozen': repr(value)[:300], 'fast7': repr(fast_value)[:300]})
        if not ok:
            raise value
        return value

    shadow.__name__ = f'shadow_{part}'
    shadow.__qualname__ = shadow.__name__
    shadow.fast7_part = part
    return shadow


SHADOW = {part: _shadow(part) for part in PARTS}
_WRAPPERS = {'native': FAST, 'shadow': SHADOW}


# ---- binding -----------------------------------------------------------------------------------------------------
def _site(module: str, name: str):
    loaded = sys.modules.get(module)
    return _MISSING if loaded is None else getattr(loaded, name, _MISSING)


def _is_frozen(part: str, value) -> bool:
    if part == 'mask':
        masking = sys.modules.get('model.masking')
        return masking is not None and value is masking.legal_moves_to_mask
    return value is _FROZEN[part]


def frozen_bindings() -> bool:
    """Every loaded site of ``BINDINGS`` holds the frozen function (a fast5 / fast6 process)."""
    return all((found := _site(module, name)) is _MISSING or _is_frozen(part, found)
               for part, sites in BINDINGS.items() for module, name in sites)


def installed_parts(mode: str = 'native') -> tuple[str, ...]:
    """The parts whose wrapper of ``mode`` is bound at every site (a site of an unloaded module counts as not)."""
    wrappers = _WRAPPERS[mode]
    return tuple(part for part in PARTS
                 if all(_site(module, name) is wrappers[part] for module, name in BINDINGS[part]))


def _src_modules():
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
        yield name, module


def _sites() -> set:
    return {site for sites in BINDINGS.values() for site in sites}


def stray_aliases() -> list[str]:
    """Names outside ``BINDINGS`` (and the two oracles), in modules loaded from ``src/``, that hold a frozen
    function: a caller ``install`` would miss."""
    sites, oracles = _sites(), set(ORACLES.values())
    out = []
    for name, module in _src_modules():
        for attr, value in list(getattr(module, '__dict__', {}).items()):
            if (name, attr) in sites or (name, attr) in oracles or not callable(value):
                continue
            if any(_is_frozen(part, value) for part in PARTS):
                out.append(f'{name}.{attr}')
    return sorted(out)


def spread_aliases() -> list[str]:
    """Names outside ``BINDINGS``, in modules loaded from ``src/``, that hold a fast7 wrapper (native or shadow)."""
    sites = _sites()
    wrappers = {id(w) for mode in _WRAPPERS.values() for w in mode.values()}
    return sorted(f'{name}.{attr}' for name, module in _src_modules()
                  for attr, value in list(getattr(module, '__dict__', {}).items())
                  if id(value) in wrappers and (name, attr) not in sites)


def bound_exactly(parts, mode: str = 'native') -> bool:
    """Every site of each part in ``parts`` holds the ``mode`` wrapper and every loaded site of the other parts the
    frozen function."""
    parts, wrappers = tuple(parts), _WRAPPERS[mode]
    for part, sites in BINDINGS.items():
        for module, name in sites:
            found = _site(module, name)
            if part in parts and found is not wrappers[part]:
                return False
            if part not in parts and found is not _MISSING and not _is_frozen(part, found):
                return False
    return True


def installed(mode: str = 'native') -> bool:
    """All six parts bound in ``mode`` at every site, no stray frozen alias and no wrapper outside the list."""
    return installed_parts(mode) == PARTS and not stray_aliases() and not spread_aliases()


def _load_sites() -> None:
    for sites in BINDINGS.values():
        for module, _ in sites:
            import_module(module)
    for module, _ in ORACLES.values():
        import_module(module)


def install(parts=PARTS, *, mode: str = 'native') -> dict:
    """Put this process on fast6 (both parts), then bind the chosen parts in ``mode``; returns the sites rebound.
    Strict: an unknown part or mode, a missing or stale solver core, or a stray alias fails."""
    parts = tuple(parts)
    if not parts or any(part not in PARTS for part in parts) or len(set(parts)) != len(parts):
        raise ValueError(f'fast7 parts must be distinct names among {PARTS}: {parts}')
    if mode not in MODES:
        raise ValueError(f'fast7 mode must be one of {MODES}: {mode!r}')
    parts = tuple(part for part in PARTS if part in parts)
    from .solvercore import build

    if _native is None:
        raise RuntimeError('fast7 needs the native solver core: python -m rt30.solvercore.build (run in src/)')
    reason = build.stale()
    if reason is not None:
        raise RuntimeError(f'fast7: the native solver core is stale ({reason}); '
                           'python -m rt30.solvercore.build --if-stale (run in src/)')
    from . import fast6

    if not fast6.installed():
        fast6.install()
    _load_sites()
    check_loaded(build)
    if not frozen_bindings():
        raise RuntimeError('fast7: a site already holds another function; use a fresh process')
    stray = stray_aliases()
    if stray:
        raise RuntimeError(f'fast7: a frozen function is bound outside BINDINGS: {stray}')
    wrappers, bound = _WRAPPERS[mode], {}
    for part in parts:
        for module, name in BINDINGS[part]:
            setattr(sys.modules[module], name, wrappers[part])
        bound[part] = [f'{module}.{name}' for module, name in BINDINGS[part]]
    if not bound_exactly(parts, mode) or spread_aliases() or not fast6.installed():
        raise RuntimeError(f'fast7: installed {installed_parts(mode)} ({mode}), wanted exactly {parts}')
    return bound


def check_loaded(build) -> None:
    """The solver core loaded in this process is the module of the build record: same path, and the SHA-256 read
    when it was imported is the recorded one (None, a module imported before this one or replaced while it loaded,
    is refused: start a fresh process)."""
    loaded = getattr(_native, '__file__', None)
    if loaded is None or Path(loaded).resolve() != build.module_path().resolve():
        raise RuntimeError(f'fast7: the loaded solver core {loaded} is not {build.module_path()}')
    recorded = ((build.build_info() or {}).get('modules') or {}).values()
    if LOADED_SHA256 is None or LOADED_SHA256 not in recorded:
        raise RuntimeError(f'fast7: the solver core loaded in this process ({LOADED_SHA256}) is not the module of the '
                           'build record; start a fresh process')


def uninstall() -> int:
    """Put the frozen functions back at every site (fast6 stays); fails unless ``frozen_bindings`` then holds."""
    count = 0
    for part, sites in BINDINGS.items():
        wrappers = {id(FAST[part]), id(SHADOW[part])}
        for module, name in sites:
            loaded = sys.modules.get(module)
            if loaded is not None and id(getattr(loaded, name, None)) in wrappers:
                setattr(loaded, name, frozen(part))
                count += 1
    if not frozen_bindings():
        raise RuntimeError('fast7: a site still holds another function after uninstall')
    return count
