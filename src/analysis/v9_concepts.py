"""V9-TACTICS-1 T1: mechanical Renju tactical concept detectors (read-only over frozen evaluators).

Imports and calls only frozen modules (``renju.rules``, ``analysis.threats``,
``analysis.mcts_v8``, ``analysis.tactical_labels``, ``search.threat_patterns``,
``search.threat_planning``, ``search.mcts_v5``). Every solver-backed check uses
``DEFAULT_BUDGET`` (identical to ``scripts/h7_e4_truth.py``) and reports
``UNRESOLVED`` whenever the budget is exhausted; ``UNRESOLVED`` is never treated
as ``SAFE``.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable

from analysis.mcts_v8 import _BudgetExhausted, _BudgetedSolver
from analysis.selective_vct import SelectiveSolver
from analysis.tactical_labels import vcf_first_moves
from analysis.threats import SAFE, UNKNOWN, UNSAFE, VCF_UNKNOWN, VCF_WIN, decision_status
from renju import BLACK, EMPTY, SIZE as BOARD_SIZE, WHITE, Game, rules
from search.mcts import DIRECTIONS, Move, _is_legal_for_player, _wins_for_player
from search.mcts_v5 import _winning_moves
from search.threat_patterns import (
    BY_CELL,
    Threat,
    compound_at,
    compound_moves,
    fours_at,
    placed,
    threes_at,
)
from search.threat_planning import _as_player, white_defense_profile

DEFAULT_BUDGET = {'node_limit': 100_000, 'call_limit': 1_000_000, 'node_budget': 10_000_000}

SHAPE_IDS = ('SH-5', 'SH-OF', 'SH-F', 'SH-O3', 'SH-P3', 'SH-C3', 'SH-43', 'SH-FB')
ATTACK_IDS = ('AT-VCF', 'AT-VCT1', 'AT-MISE', 'AT-VCT2', 'AT-NOBI')
FORBIDDEN_TACTIC_IDS = ('FT-1', 'FT-2', 'FT-3', 'FT-DEF')
DEFENCE_IDS = ('DF-END', 'DF-GAP', 'DF-FAR', 'DF-CF', 'DF-CVCF', 'DF-FD')
ALL_CONCEPT_IDS = SHAPE_IDS + ATTACK_IDS + FORBIDDEN_TACTIC_IDS + DEFENCE_IDS


def _clone_game(game: Game, to_play: int | None = None) -> Game:
    clone = Game()
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            clone.board[r][c] = game.board[r][c]
    clone.to_play = game.to_play if to_play is None else to_play
    clone.history = list(game.history)
    clone.winner = game.winner
    clone.done = game.done
    return clone


def _make_solver(budget: dict | None = None, *, selective: bool = False) -> _BudgetedSolver:
    b = DEFAULT_BUDGET if budget is None else budget
    cls = SelectiveSolver if selective else _BudgetedSolver
    solver = cls(node_limit=int(b['node_limit']), call_limit=int(b['call_limit']),
                 node_budget=int(b['node_budget']))
    solver._cap = solver.node_budget
    solver._call_cap = solver.call_limit
    return solver


def _inside(r: int, c: int) -> bool:
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def _pt_list(moves: Iterable[Move]) -> list[list[int]]:
    return [[int(r), int(c)] for r, c in sorted(set(moves))]


def _axis_cells_through(move: Move, axis: tuple[int, int]) -> list[Move]:
    r, c = move
    dr, dc = axis
    pts = []
    for k in range(-4, 5):
        nr, nc = r + k * dr, c + k * dc
        if _inside(nr, nc):
            pts.append((nr, nc))
    return pts


def _freestyle_open_three_axes(game: Game, move: Move) -> dict[tuple[int, int], list[Move]]:
    """Axes where placing BLACK at ``move`` makes a 3-stone shape in a 6-cell open pattern
    that would become a straight-four in freestyle (ignoring black forbiddenness/overline)."""
    found: dict[tuple[int, int], list[Move]] = {}
    r, c = move
    for dr, dc in DIRECTIONS:
        exts: set[Move] = set()
        for offset in range(-3, 1):
            group = tuple((r + (offset + i) * dr, c + (offset + i) * dc) for i in range(4))
            ends = ((group[0][0] - dr, group[0][1] - dc), (group[-1][0] + dr, group[-1][1] + dc))
            if not all(_inside(*p) for p in (*group, *ends)):
                continue
            if any(game.board[x][y] != EMPTY for x, y in ends):
                continue
            stones = [p for p in group if game.board[p[0]][p[1]] == BLACK]
            blanks = [p for p in group if game.board[p[0]][p[1]] == EMPTY]
            if len(stones) == 3 and len(blanks) == 1 and move in stones:
                exts.add(blanks[0])
        if exts:
            found[(dr, dc)] = sorted(exts)
    return found


def _closed_three_evidence(game: Game, player: int, move: Move, fours: tuple[Threat, ...],
                           threes: tuple[Threat, ...]) -> list[dict]:
    """Axes through ``move`` without a four or open three where one legal follow-up makes SH-F."""
    strong_axes = {t.axis for t in fours} | {t.axis for t in threes}
    out = []
    for axis in DIRECTIONS:
        if axis in strong_axes:
            continue
        followups: list[Move] = []
        for p in _axis_cells_through(move, axis):
            if p == move or game.board[p[0]][p[1]] != EMPTY:
                continue
            if not _is_legal_for_player(game, player, p) or _wins_for_player(game, player, p):
                continue
            with placed(game, player, p):
                nf = [t for t in fours_at(game, player, p) if t.axis == axis and move in t.stones]
                if nf and all(len(t.continuations) == 1 for t in nf):
                    followups.append(p)
        if followups:
            out.append({'axis': list(axis), 'four_extensions': _pt_list(followups)})
    return out


def _player_threats(game: Game, player: int) -> tuple[list[Threat], list[Threat]]:
    """All live fours and open threes currently on ``game`` for ``player`` (deduplicated)."""
    fours_map: dict[tuple, Threat] = {}
    threes_map: dict[tuple, Threat] = {}
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if game.board[r][c] != player:
                continue
            for t in fours_at(game, player, (r, c)):
                fours_map[(t.axis, t.stones)] = t
            for t in threes_at(game, player, (r, c)):
                threes_map[(t.axis, t.stones)] = t
    return list(fours_map.values()), list(threes_map.values())


def _split_endpoints_and_gaps(threat: Threat) -> tuple[set[Move], set[Move]]:
    """Classify a threat's blocking points into immediate outer endpoints (distance 1) vs internal gaps."""
    dr, dc = threat.axis
    step = dr * dr + dc * dc
    proj = sorted((r * dr + c * dc, (r, c)) for r, c in threat.stones)
    lo, hi = proj[0][0], proj[-1][0]
    ends: set[Move] = set()
    gaps: set[Move] = set()
    for p in threat.defenses:
        val = p[0] * dr + p[1] * dc
        if lo < val < hi:
            gaps.add(p)
        elif val == lo - step or val == hi + step:
            ends.add(p)
    return ends, gaps


def _far_stops(game: Game, threat: Threat) -> set[Move]:
    """Natsudome (夏止め) squares: one cell beyond each outer endpoint of a consecutive open three."""
    dr, dc = threat.axis
    step = dr * dr + dc * dc
    proj = sorted((r * dr + c * dc, (r, c)) for r, c in threat.stones)
    if len(proj) != 3 or proj[2][0] - proj[0][0] != 2 * step:
        return set()  # consecutive three only
    r0, c0 = proj[0][1]
    r2, c2 = proj[2][1]
    out: set[Move] = set()
    for end_pt, far_pt in (
        ((r0 - dr, c0 - dc), (r0 - 2 * dr, c0 - 2 * dc)),
        ((r2 + dr, c2 + dc), (r2 + 2 * dr, c2 + 2 * dc)),
    ):
        if (_inside(*end_pt) and _inside(*far_pt)
                and game.board[end_pt[0]][end_pt[1]] == EMPTY
                and game.board[far_pt[0]][far_pt[1]] == EMPTY):
            out.add(far_pt)
    return out


@contextmanager
def _temp_play(game: Game, player: int, move: Move):
    """Play ``move`` as ``player`` on a fresh clone (never mutates caller's ``game``)."""
    clone = _clone_game(game, to_play=player)
    clone.play(*move)
    yield clone


def detect_shapes(game: Game, player: int, move: Move | None = None) -> tuple[dict[str, str], dict[str, dict]]:
    """Detect SH-* concepts for ``(game, player, move)``."""
    status = {cid: 'NOT_DETECTED' for cid in SHAPE_IDS}
    evidence: dict[str, dict] = {}
    if move is None:
        # Position-level forbidden points near stones for Black.
        if player == BLACK and not game.done:
            pts = []
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    if game.board[r][c] == EMPTY:
                        reason = rules.forbidden_reason(game.board, r, c)
                        if reason is not None:
                            pts.append({'move': [r, c], 'reason': reason})
            if pts:
                status['SH-FB'] = 'DETECTED'
                evidence['SH-FB'] = {'forbidden_points': pts}
        return status, evidence

    r, c = move
    if not _inside(r, c) or game.board[r][c] != EMPTY:
        return status, evidence

    # SH-FB (Black forbidden point under RIF 9.2/9.3)
    if player == BLACK:
        reason = rules.forbidden_reason(game.board, r, c)
        if reason is not None:
            status['SH-FB'] = 'DETECTED'
            evidence['SH-FB'] = {'move': [r, c], 'reason': reason}
            return status, evidence

    # SH-5 (immediate win)
    if _wins_for_player(game, player, move):
        status['SH-5'] = 'DETECTED'
        evidence['SH-5'] = {'move': [r, c]}
        return status, evidence

    if not _is_legal_for_player(game, player, move):
        return status, evidence

    with placed(game, player, move):
        fours = fours_at(game, player, move)
        threes = threes_at(game, player, move, exact=True)
        straight_fours = [t for t in fours if len(t.continuations) >= 2]
        simple_fours = [t for t in fours if len(t.continuations) == 1]

        if straight_fours:
            status['SH-OF'] = 'DETECTED'
            evidence['SH-OF'] = {
                'continuations': _pt_list(p for t in straight_fours for p in t.continuations),
            }
        if simple_fours:
            status['SH-F'] = 'DETECTED'
            evidence['SH-F'] = {
                'continuations': _pt_list(p for t in simple_fours for p in t.continuations),
            }
        if threes:
            status['SH-O3'] = 'DETECTED'
            evidence['SH-O3'] = {
                'extensions': _pt_list(p for t in threes for p in t.continuations),
                'defenses': _pt_list(p for t in threes for p in t.defenses),
            }

        # SH-P3 (pseudothree for Black: freestyle open-3 axis rejected by RIF 9.3 / overline)
        if player == BLACK:
            exact_axes = {t.axis for t in threes}
            four_axes = {t.axis for t in fours}
            free_axes = _freestyle_open_three_axes(game, move)
            pseudo = []
            for axis, exts in sorted(free_axes.items()):
                if axis in exact_axes or axis in four_axes:
                    continue
                reasons = {}
                for e in exts:
                    fr = rules.forbidden_reason(game.board, e[0], e[1])
                    if fr is not None:
                        reasons[f'{e[0]},{e[1]}'] = fr
                    else:
                        reasons[f'{e[0]},{e[1]}'] = 'no_legal_straight_four'
                pseudo.append({'axis': list(axis), 'blocked_extensions': reasons})
            if pseudo:
                status['SH-P3'] = 'DETECTED'
                evidence['SH-P3'] = {'axes': pseudo}

        # SH-C3 (closed three / 眠三)
        c3 = _closed_three_evidence(game, player, move, fours, threes)
        if c3:
            status['SH-C3'] = 'DETECTED'
            evidence['SH-C3'] = {'axes': c3}

    # SH-43 (compound 4-3)
    comp = compound_at(game, player, move)
    if comp is not None and '43' in comp.kinds:
        status['SH-43'] = 'DETECTED'
        evidence['SH-43'] = {
            'move': [r, c],
            'four_continuations': _pt_list(p for t in comp.fours for p in t.continuations),
            'three_extensions': _pt_list(p for t in comp.threes for p in t.continuations),
        }

    return status, evidence


def _vcf_after_move(game: Game, player: int, move: Move, budget: dict | None) -> tuple[str, list[list[int]]]:
    """Check if playing ``move`` (as a four) wins by VCF within ``budget``."""
    if not _is_legal_for_player(game, player, move):
        return 'NOT_DETECTED', []
    if _wins_for_player(game, player, move):
        return 'NOT_DETECTED', []
    with placed(game, player, move):
        fours = fours_at(game, player, move)
        if not fours:
            return 'NOT_DETECTED', []
    with _temp_play(game, player, move) as after:
        if after.done:
            return 'NOT_DETECTED', []
        # Opponent immediate five refutes our four.
        if _winning_moves(after, -player):
            return 'NOT_DETECTED', []
        completions = [m for m in _winning_moves(after, player) if _is_legal_for_player(after, player, m)]
        if len(completions) >= 2:
            return 'DETECTED', [[int(move[0]), int(move[1])], [int(completions[0][0]), int(completions[0][1])]]
        if not completions:
            return 'NOT_DETECTED', []
        block = completions[0]
        if not _is_legal_for_player(after, -player, block):
            # Forced block is forbidden for opponent (Black): immediate VCF win in 1 four.
            return 'DETECTED', [[int(move[0]), int(move[1])]]
        after.play(*block)
        if after.done:
            return 'NOT_DETECTED', []
        if _winning_moves(after, -player):
            return 'NOT_DETECTED', []
        solver = _make_solver(budget)
        try:
            st, line = solver.vcf(after, player)
        except _BudgetExhausted:
            return 'UNRESOLVED', []
        if st == VCF_WIN:
            full = [move, block, *line]
            return 'DETECTED', [[int(r), int(c)] for r, c in full]
        if st == VCF_UNKNOWN or solver.exhausted:
            return 'UNRESOLVED', []
        return 'NOT_DETECTED', []


def _after_move_vct_status(game: Game, player: int, move: Move, depth: int, budget: dict | None) -> tuple[str, dict]:
    """After ``player`` plays ``move``, check if defender (-player) loses at ``depth`` (0=VCF, 1=VCT1)."""
    with _temp_play(game, player, move) as after:
        if after.done:
            return SAFE, {}
        solver = _make_solver(budget, selective=(depth >= 1))
        try:
            counts, per_move = solver.decision(after, vct_depth=depth, stop_at_safe=True)
        except _BudgetExhausted:
            return UNKNOWN, {'nodes': solver.nodes_used}
        st = decision_status(counts)
        if solver.exhausted and st != UNSAFE:
            return UNKNOWN, {'nodes': solver.nodes_used}
        if st == UNSAFE:
            sample_reply = next(iter(per_move), None)
            return UNSAFE, {
                'replies_checked': len(per_move),
                'nodes': solver.nodes_used,
                'sample_reply': None if sample_reply is None else [int(sample_reply[0]), int(sample_reply[1])],
            }
        return st, {'nodes': solver.nodes_used}


def _is_point(value) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in value))


def parse_witness(witness, witness_line=None) -> dict | None:
    """Normalise a refutation witness.

    Accepts the truth solver's form (``scripts/h7_e4_truth.py``: ``[kind, [r, c]]``, the attacker's first move only,
    with the VCF line given separately as ``witness_line``) and the ``analysis.threats`` form (``(kind, move)`` or
    ``('vcf', line)``). Returns ``{'kind', 'first_move', 'line', 'vcf_length'}`` or ``None`` when it is not a witness.
    """
    if not isinstance(witness, (list, tuple)) or len(witness) < 2 or not isinstance(witness[0], str):
        return None
    kind, data = witness[0], witness[1]
    line = None
    if _is_point(data):
        first = (int(data[0]), int(data[1]))
    elif isinstance(data, (list, tuple)) and data and all(_is_point(m) for m in data):
        line = [[int(m[0]), int(m[1])] for m in data]
        first = (line[0][0], line[0][1])
    else:
        return None
    if witness_line and all(_is_point(m) for m in witness_line):
        line = [[int(m[0]), int(m[1])] for m in witness_line]
    vcf_length = (len(line) + 1) // 2 if kind == 'vcf' and line else None
    return {'kind': kind, 'first_move': first, 'line': line, 'vcf_length': vcf_length}


def detect_attacks(game: Game, player: int, move: Move | None = None, witness=None, *,
                   budget: dict | None = None) -> tuple[dict[str, str], dict[str, dict]]:
    """Detect AT-* concepts for ``(game, player, move, witness)``."""
    status = {cid: 'NOT_DETECTED' for cid in ATTACK_IDS}
    evidence: dict[str, dict] = {}
    if game.done:
        return status, evidence

    # Witness shortcut tags when witness from truth solver is supplied without candidate_move.
    parsed = parse_witness(witness) if witness is not None and move is None else None
    if parsed is not None:
        first = [parsed['first_move'][0], parsed['first_move'][1]]
        if parsed['kind'] == 'vcf':
            # Length in fours, as everywhere else here; unknown when the witness carries only its first move.
            status['AT-VCF'] = 'DETECTED'
            evidence['AT-VCF'] = {'source': 'witness', 'first_move': first, 'length': parsed['vcf_length']}
        elif parsed['kind'] == 'threat':
            status['AT-VCT1'] = 'DETECTED'
            evidence['AT-VCT1'] = {'source': 'witness', 'move': first}

    if move is None:
        # Position-level VCF / VCT1 check for ``player``
        clone = _clone_game(game, to_play=player)
        if not _winning_moves(clone, player):
            solver = _make_solver(budget)
            try:
                st, line = solver.vcf(clone, player)
            except _BudgetExhausted:
                st, line = VCF_UNKNOWN, ()
            if st == VCF_WIN:
                status['AT-VCF'] = 'DETECTED'
                evidence['AT-VCF'] = {
                    'line': [[int(r), int(c)] for r, c in line],
                    'length': (len(line) + 1) // 2,
                    'first_moves': _pt_list(vcf_first_moves(clone, _make_solver(budget))),
                }
            elif st == VCF_UNKNOWN or solver.exhausted:
                status['AT-VCF'] = 'UNRESOLVED'
                evidence['AT-VCF'] = {'nodes': solver.nodes_used}
        return status, evidence

    if not _inside(*move) or game.board[move[0]][move[1]] != EMPTY or not _is_legal_for_player(game, player, move):
        return status, evidence
    if _wins_for_player(game, player, move):
        return status, evidence

    with placed(game, player, move):
        is_four = bool(fours_at(game, player, move))

    # AT-VCF
    if is_four:
        st_vcf, line = _vcf_after_move(game, player, move, budget)
        status['AT-VCF'] = st_vcf
        if st_vcf == 'DETECTED':
            evidence['AT-VCF'] = {'line': line, 'length': (len(line) + 1) // 2}

    # AT-MISE (quiet move creating a new immediate 4-3 / white 4-4/3-3 focal point)
    if not is_four:
        before_compounds = set(compound_moves(_clone_game(game, to_play=player), player))
        with placed(game, player, move):
            after_compounds = compound_moves(_clone_game(game, to_play=player), player)
        new_43 = [m for m, comp in after_compounds.items() if m not in before_compounds and '43' in comp.kinds]
        if new_43:
            status['AT-MISE'] = 'DETECTED'
            evidence['AT-MISE'] = {'move': [int(move[0]), int(move[1])], 'focal_43_points': _pt_list(new_43)}

    # AT-VCT1 (quiet move after which every legal reply loses to VCF)
    if not is_four:
        st0, info0 = _after_move_vct_status(game, player, move, depth=0, budget=budget)
        if st0 == UNSAFE:
            status['AT-VCT1'] = 'DETECTED'
            evidence['AT-VCT1'] = {'move': [int(move[0]), int(move[1])], **info0}
        elif st0 == UNKNOWN:
            status['AT-VCT1'] = 'UNRESOLVED'
            evidence['AT-VCT1'] = {'move': [int(move[0]), int(move[1])], **info0}

        # AT-VCT2 (quiet move not winning at VCT1, but winning at depth-2 VCT)
        if st0 == SAFE:
            st1, info1 = _after_move_vct_status(game, player, move, depth=1, budget=budget)
            if st1 == UNSAFE:
                status['AT-VCT2'] = 'DETECTED'
                evidence['AT-VCT2'] = {'move': [int(move[0]), int(move[1])], **info1}
            elif st1 == UNKNOWN:
                status['AT-VCT2'] = 'UNRESOLVED'
                evidence['AT-VCT2'] = {'move': [int(move[0]), int(move[1])], **info1}

    # AT-NOBI (unnecessary four that erases an existing <=depth-1 win)
    if is_four and status['AT-VCF'] == 'NOT_DETECTED':
        # Check if before `move`, player had a VCF or VCT1 win; and after `move` + forced block, win is gone.
        with placed(game, player, move):
            fours = fours_at(game, player, move)
            completions = set().union(*(t.continuations for t in fours))
        if len(completions) == 1:
            block = next(iter(completions))
            if _is_legal_for_player(game, -player, block):
                before_game = _clone_game(game, to_play=player)
                before_solver = _make_solver(budget)
                try:
                    vst, _ = before_solver.vcf(before_game, player)
                except _BudgetExhausted:
                    vst = VCF_UNKNOWN
                had_win = vst == VCF_WIN
                before_unknown = vst == VCF_UNKNOWN or before_solver.exhausted
                if not had_win and not before_unknown:
                    # Check if player had any quiet VCT1 win before playing the unnecessary four.
                    # Only probe structural/threat quiet moves to stay fast and bounded.
                    from analysis.selective_vct import threat_moves
                    for qm in threat_moves(before_game):
                        if qm == move or _wins_for_player(before_game, player, qm):
                            continue
                        with placed(before_game, player, qm):
                            if fours_at(before_game, player, qm):
                                continue
                        qst, _ = _after_move_vct_status(before_game, player, qm, depth=0, budget=budget)
                        if qst == UNSAFE:
                            had_win = True
                            break
                        if qst == UNKNOWN:
                            before_unknown = True
                if had_win:
                    with _temp_play(game, player, move) as after1:
                        if not after1.done and block in after1.legal_moves():
                            after1.play(*block)
                            after_solver = _make_solver(budget)
                            try:
                                avst, _ = after_solver.vcf(after1, player)
                            except _BudgetExhausted:
                                avst = VCF_UNKNOWN
                            if avst == VCF_WIN:
                                pass
                            elif avst == VCF_UNKNOWN or after_solver.exhausted:
                                status['AT-NOBI'] = 'UNRESOLVED'
                            else:
                                # Also ensure no immediate VCT1 win remains after the premature four.
                                from analysis.selective_vct import threat_moves
                                still_wins = False
                                after_unknown = False
                                for qm in threat_moves(after1):
                                    if _wins_for_player(after1, player, qm):
                                        still_wins = True
                                        break
                                    qst, _ = _after_move_vct_status(after1, player, qm, depth=0, budget=budget)
                                    if qst == UNSAFE:
                                        still_wins = True
                                        break
                                    if qst == UNKNOWN:
                                        after_unknown = True
                                if not still_wins and not after_unknown:
                                    status['AT-NOBI'] = 'DETECTED'
                                    evidence['AT-NOBI'] = {
                                        'move': [int(move[0]), int(move[1])],
                                        'forced_block': [int(block[0]), int(block[1])],
                                    }
                                elif after_unknown:
                                    status['AT-NOBI'] = 'UNRESOLVED'
                elif before_unknown:
                    status['AT-NOBI'] = 'UNRESOLVED'

    return status, evidence


def detect_forbidden_tactics(game: Game, player: int, move: Move | None = None) -> tuple[dict[str, str], dict[str, dict]]:
    """Detect FT-1, FT-2, FT-3, FT-DEF (White tactics exploiting Black forbidden rules)."""
    status = {cid: 'NOT_DETECTED' for cid in FORBIDDEN_TACTIC_IDS}
    evidence: dict[str, dict] = {}
    if player != WHITE or move is None or game.done:
        return status, evidence
    r, c = move
    if not _inside(r, c) or game.board[r][c] != EMPTY or _wins_for_player(game, WHITE, move):
        return status, evidence

    # Pre-move Black open-3 extensions and 4-3 focal points for FT-DEF.
    _, pre_black_threes = _player_threats(game, BLACK)
    pre_three_exts = set().union(*(t.continuations for t in pre_black_threes)) if pre_black_threes else set()
    pre_black_43 = {
        m for m, comp in compound_moves(_clone_game(game, to_play=BLACK), BLACK).items()
        if '43' in comp.kinds
    }
    pre_targets = pre_three_exts | pre_black_43

    profile = white_defense_profile(game, move)
    with placed(game, WHITE, move):
        fours = fours_at(game, WHITE, move)
        threes = threes_at(game, WHITE, move)

        # Mandatory / critical defense points that are Black forbidden points.
        four_blocks = set().union(*(t.continuations for t in fours)) if fours else set()
        three_exts = set().union(*(t.continuations for t in threes)) if threes else set()
        four_forbidden = {
            p: rules.forbidden_reason(game.board, p[0], p[1])
            for p in sorted(four_blocks)
            if rules.forbidden_reason(game.board, p[0], p[1]) is not None
        }
        three_forbidden = {
            p: rules.forbidden_reason(game.board, p[0], p[1])
            for p in sorted(three_exts)
            if rules.forbidden_reason(game.board, p[0], p[1]) is not None
        }
        all_forbidden = {**four_forbidden, **three_forbidden}

        # FT-1: White direct forcing move (four or open three) whose mandatory defense point is forbidden.
        # Note: counter-five by Black refutes a four trap; check profile.legal_defense_count for four traps.
        four_trap = profile.forbidden_defense_count > 0 and profile.legal_defense_count == 0
        three_trap = bool(three_forbidden) and not bool(_winning_moves(game, BLACK))
        if four_trap or three_trap:
            status['FT-1'] = 'DETECTED'
            evidence['FT-1'] = {
                'move': [r, c],
                'forbidden_defenses': {f'{p[0]},{p[1]}': reason for p, reason in sorted(all_forbidden.items())},
                'via': 'four' if four_trap else 'open_three',
            }

        # FT-2 (一子双禁): White's single move creates >= 2 distinct forbidden defense points.
        if len(all_forbidden) >= 2 and not bool(_winning_moves(game, BLACK)):
            status['FT-2'] = 'DETECTED'
            evidence['FT-2'] = {
                'move': [r, c],
                'forbidden_defenses': {f'{p[0]},{p[1]}': reason for p, reason in sorted(all_forbidden.items())},
            }

        # FT-3 (一杀一禁): White simultaneously creates a normal winning threat (legal defenses)
        # AND an independent forbidden-trap threat on another line.
        if all_forbidden and not bool(_winning_moves(game, BLACK)):
            normal_threats = []
            forbidden_threats = []
            for t in (*fours, *threes):
                t_forb = [p for p in t.continuations if p in all_forbidden]
                t_legal = [p for p in t.continuations if p not in all_forbidden]
                if t_forb:
                    forbidden_threats.append(t)
                elif t_legal:
                    normal_threats.append(t)
            for nt in normal_threats:
                for ft in forbidden_threats:
                    if not nt.defenses.intersection(ft.defenses) and nt.axis != ft.axis:
                        status['FT-3'] = 'DETECTED'
                        evidence['FT-3'] = {
                            'move': [r, c],
                            'normal_defenses': _pt_list(nt.defenses),
                            'forbidden_defenses': _pt_list(p for p in ft.continuations if p in all_forbidden),
                        }
                        break
                if status['FT-3'] == 'DETECTED':
                    break

        # FT-DEF (FORBIDDEN_DEFUSE): White turns a pre-existing Black open-3 extension or 4-3 focal point
        # into a Black forbidden point either directly (RIF 9.3) or via a forcing four whose sole legal Black
        # reply adds a Black stone that makes that target point 4-4 / overline / 3-3 forbidden.
        defused = {}
        forced_reply = None
        for p in sorted(pre_targets):
            if p == move or game.board[p[0]][p[1]] != EMPTY:
                continue
            reason = rules.forbidden_reason(game.board, p[0], p[1])
            if reason is not None:
                defused[f'{p[0]},{p[1]}'] = reason
        if not defused and len(four_blocks) == 1 and not bool(_winning_moves(game, BLACK)):
            block = next(iter(four_blocks))
            if _is_legal_for_player(game, BLACK, block):
                with placed(game, BLACK, block):
                    for p in sorted(pre_targets):
                        if p == move or p == block or game.board[p[0]][p[1]] != EMPTY:
                            continue
                        reason = rules.forbidden_reason(game.board, p[0], p[1])
                        if reason is not None:
                            defused[f'{p[0]},{p[1]}'] = reason
                            forced_reply = [int(block[0]), int(block[1])]
        if defused:
            status['FT-DEF'] = 'DETECTED'
            ev_def = {'move': [r, c], 'defused_points': defused}
            if forced_reply is not None:
                ev_def['forced_black_reply'] = forced_reply
            evidence['FT-DEF'] = ev_def

    return status, evidence


def detect_defenses(game: Game, player: int, move: Move | None = None, *,
                    budget: dict | None = None) -> tuple[dict[str, str], dict[str, dict]]:
    """Detect DF-* defense move types against opponent's live threats."""
    status = {cid: 'NOT_DETECTED' for cid in DEFENCE_IDS}
    evidence: dict[str, dict] = {}
    if move is None or game.done:
        return status, evidence
    r, c = move
    if not _inside(r, c) or game.board[r][c] != EMPTY or not _is_legal_for_player(game, player, move):
        return status, evidence

    opp = -player
    opp_fours, opp_threes = _player_threats(game, opp)
    has_opp_threat = bool(opp_fours or opp_threes)
    if not has_opp_threat:
        # Also check opponent VCF threat if no immediate four/open-three pattern was found.
        opp_clone = _clone_game(game, to_play=opp)
        solver = _make_solver(budget)
        try:
            vst, _ = solver.vcf(opp_clone, opp)
        except _BudgetExhausted:
            vst = VCF_UNKNOWN
        if vst == VCF_WIN:
            has_opp_threat = True

    if not has_opp_threat:
        return status, evidence

    # DF-END / DF-GAP / DF-FAR against opponent fours and open threes
    end_hits, gap_hits, far_hits = [], [], []
    for t in (*opp_fours, *opp_threes):
        ends, gaps = _split_endpoints_and_gaps(t)
        if move in ends:
            end_hits.append({'axis': list(t.axis), 'stones': _pt_list(t.stones)})
        if move in gaps:
            gap_hits.append({'axis': list(t.axis), 'stones': _pt_list(t.stones)})
    for t in opp_threes:
        if move in _far_stops(game, t):
            far_hits.append({'axis': list(t.axis), 'stones': _pt_list(t.stones)})

    if end_hits:
        status['DF-END'] = 'DETECTED'
        evidence['DF-END'] = {'move': [r, c], 'threats': end_hits}
    if gap_hits:
        status['DF-GAP'] = 'DETECTED'
        evidence['DF-GAP'] = {'move': [r, c], 'threats': gap_hits}
    if far_hits:
        status['DF-FAR'] = 'DETECTED'
        evidence['DF-FAR'] = {'move': [r, c], 'threats': far_hits}

    # DF-CF (counter-four when opponent has threat and does not already have an immediate 5 that kills us)
    if not _wins_for_player(game, player, move):
        with placed(game, player, move):
            my_fours = fours_at(game, player, move)
            if my_fours and not _winning_moves(game, opp):
                status['DF-CF'] = 'DETECTED'
                evidence['DF-CF'] = {
                    'move': [r, c],
                    'continuations': _pt_list(p for t in my_fours for p in t.continuations),
                }

    # DF-CVCF (counter-VCF winning before opponent's threat)
    if not _wins_for_player(game, player, move):
        st_vcf, line = _vcf_after_move(game, player, move, budget)
        if st_vcf == 'DETECTED':
            status['DF-CVCF'] = 'DETECTED'
            evidence['DF-CVCF'] = {'move': [r, c], 'line': line, 'length': (len(line) + 1) // 2}
        elif st_vcf == 'UNRESOLVED':
            status['DF-CVCF'] = 'UNRESOLVED'

    # DF-FD (forbidden-defuse defense by White)
    if player == WHITE:
        ft_st, ft_ev = detect_forbidden_tactics(game, WHITE, move)
        if ft_st['FT-DEF'] == 'DETECTED':
            status['DF-FD'] = 'DETECTED'
            evidence['DF-FD'] = ft_ev['FT-DEF']

    return status, evidence


def detect_concepts(game: Game, player: int | None = None, candidate_move: Move | None = None,
                    witness=None, *, budget: dict | None = None) -> dict:
    """Detect all V9-TACTICS-1 concepts for a position (and optional candidate move / witness)."""
    side = game.to_play if player is None else player
    move = None if candidate_move is None else (int(candidate_move[0]), int(candidate_move[1]))
    b = DEFAULT_BUDGET if budget is None else budget

    sh_st, sh_ev = detect_shapes(game, side, move)
    at_st, at_ev = detect_attacks(game, side, move, witness=witness, budget=b)
    ft_st, ft_ev = detect_forbidden_tactics(game, side, move)
    df_st, df_ev = detect_defenses(game, side, move, budget=b)

    status = {**sh_st, **at_st, **ft_st, **df_st}
    evidence = {**sh_ev, **at_ev, **ft_ev, **df_ev}
    detected = sorted(cid for cid, st in status.items() if st == 'DETECTED')
    unresolved = sorted(cid for cid, st in status.items() if st == 'UNRESOLVED')
    return {
        'player': 'black' if side == BLACK else 'white',
        'candidate_move': None if move is None else [move[0], move[1]],
        'concepts': detected,
        'unresolved': unresolved,
        'status': status,
        'evidence': evidence,
        'budget': dict(b),
    }


def tag_critical_mistake(moves: list[Move], loser_color: int, mistake_move: Move,
                         safe_alternatives: list[Move], witness=None, *, witness_line=None,
                         budget: dict | None = None) -> dict:
    """Descriptive V9-TACTICS-1 concept tags for a V9-OBSERVE-1 critical mistake (never used in gating).

    ``witness`` is the truth solver's ``[kind, first_move]`` (or an ``analysis.threats`` witness) and ``witness_line``
    its VCF line when it has one. The refutation is tagged at the opponent's first move of the witness. A truth VCF
    witness is a proof, so AT-VCF is kept even when the detector's own budget does not see it (recorded in
    ``refutation_from_truth``)."""
    game = Game()
    for r, c in moves:
        game.play(int(r), int(c))
    opp = -loser_color
    after_mistake = _clone_game(game, to_play=loser_color)
    after_mistake.play(int(mistake_move[0]), int(mistake_move[1]))

    parsed = parse_witness(witness, witness_line)
    witness_move = None if parsed is None else parsed['first_move']

    mistake_tags = detect_concepts(game, loser_color, mistake_move, budget=budget)
    refutation_tags = detect_concepts(after_mistake, opp, witness_move, witness=witness, budget=budget)
    refutation_concepts = list(refutation_tags['concepts'])
    refutation_unresolved = list(refutation_tags['unresolved'])
    from_truth: list[str] = []
    if parsed is not None and parsed['kind'] == 'vcf' and 'AT-VCF' not in refutation_concepts:
        refutation_concepts = sorted([*refutation_concepts, 'AT-VCF'])
        refutation_unresolved = [c for c in refutation_unresolved if c != 'AT-VCF']
        from_truth.append('AT-VCF')
    alt_tags: dict[str, list[str]] = {}
    for alt in safe_alternatives[:8]:
        a_res = detect_concepts(game, loser_color, alt, budget=budget)
        alt_tags[f'{int(alt[0])},{int(alt[1])}'] = a_res['concepts']
    return {
        'mistake_concepts': mistake_tags['concepts'],
        'refutation_concepts': refutation_concepts,
        'refutation_unresolved': refutation_unresolved,
        'refutation_witness': None if parsed is None else {
            'kind': parsed['kind'], 'first_move': [parsed['first_move'][0], parsed['first_move'][1]],
            'vcf_length': parsed['vcf_length'],
        },
        'refutation_from_truth': from_truth,
        'alternative_concepts': alt_tags,
    }
