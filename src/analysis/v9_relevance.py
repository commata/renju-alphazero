"""Candidate D (V9-D0-1): sibling-VCF line replay on top of SelectiveSolver.

Specification: ``docs/h7r/v9/V9-D0-1-draft.md`` §2.1–§2.3.

Only imports frozen search/analysis modules; never modifies any frozen file.
At a defender AND node (``decision``), up to ``replay_k`` (default 4) recent winning
VCF witness lines ``('vcf', line)`` from earlier sibling replies are kept in a
call-local list and replayed against subsequent sibling replies via the exact helper
sequence of ``search.mcts_v7._find_vcf_recursive``. A verified replay establishes
``(UNSAFE, ('vcf', line))`` with zero VCF nodes and zero VCF calls, and populates
both ``_after_cache`` and ``_vcf_cache`` in the exact format of ``ThreatSolver``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

from renju import EMPTY, Game
from search.mcts import _is_legal_for_player, _wins_for_player
from search.mcts_v5 import _winning_moves
from search.mcts_v7 import _legal_completions, _reverse_four_after_block

from .selective_vct import SelectiveSolver
from .threats import SAFE, UNSAFE, VCF_WIN, _board_key, ordered_moves

Move = tuple[int, int]
DEFAULT_REPLAY_K = 4


def can_replay_vcf(game: Game, attacker: int) -> bool:
    """Precondition checked once per defender reply r' (V9-D0-1 §2.2).

    Replay runs only when the game is not finished and neither side already has an
    immediate five (cases handled directly by ``ThreatSolver._after_move`` before VCF).
    """
    if game.done:
        return False
    defender = -attacker
    if _winning_moves(game, attacker) or _winning_moves(game, defender):
        return False
    return True


def replay_vcf_line(
    game: Game,
    attacker: int,
    line: tuple[Move, ...],
    *,
    check_precondition: bool = True,
) -> tuple[bool, int]:
    """Verify ``line`` along the exact path rules of ``search.mcts_v7._find_vcf_recursive``.

    Returns ``(ok, steps)`` where ``steps`` is the number of attack moves examined.
    Every temporarily placed stone is restored on exit; ``game`` is left unchanged.
    """
    if not line:
        return False, 0
    if check_precondition and not can_replay_vcf(game, attacker):
        return False, 0
    defender = -attacker
    board = game.board
    touched: list[Move] = []
    steps = 0
    try:
        for move in line:
            steps += 1
            if not _is_legal_for_player(game, attacker, move):
                return False, steps
            if _wins_for_player(game, attacker, move):
                return True, steps
            r, c = move
            board[r][c] = attacker
            touched.append(move)
            completions = _legal_completions(game, attacker, move)
            if not completions:
                return False, steps
            if len(completions) >= 2:
                return True, steps
            block = completions[0]
            if not _is_legal_for_player(game, defender, block):
                return True, steps
            if _wins_for_player(game, defender, block):
                return False, steps
            br, bc = block
            board[br][bc] = defender
            touched.append(block)
            if _reverse_four_after_block(game, defender, block):
                return False, steps
        return False, steps
    finally:
        for tr, tc in reversed(touched):
            board[tr][tc] = EMPTY


def replay_vcf_line_reference(game: Game, attacker: int, line: tuple[Move, ...]) -> bool:
    """Slow whole-board reference verifier matching ``_find_vcf_recursive`` step-for-step.

    Used by unit tests (§6 unit test #2) to prove equivalence with the fast verifier
    that checks global ``_winning_moves`` only once at the start of r'.
    """
    if not line or game.done:
        return False
    defender = -attacker
    if _winning_moves(game, attacker) or _winning_moves(game, defender):
        return False
    board = game.board
    touched: list[Move] = []
    try:
        for move in line:
            immediate = sorted(_winning_moves(game, attacker))
            if immediate:
                return move == immediate[0] or _wins_for_player(game, attacker, move)
            if not _is_legal_for_player(game, attacker, move):
                return False
            if _wins_for_player(game, attacker, move):
                return True
            r, c = move
            board[r][c] = attacker
            touched.append(move)
            completions = _legal_completions(game, attacker, move)
            if not completions:
                return False
            if _winning_moves(game, defender):
                return False
            if len(completions) >= 2:
                return True
            block = completions[0]
            if not _is_legal_for_player(game, defender, block):
                return True
            if _wins_for_player(game, defender, block):
                return False
            br, bc = block
            board[br][bc] = defender
            touched.append(block)
            if _reverse_four_after_block(game, defender, block):
                return False
        return False
    finally:
        for tr, tc in reversed(touched):
            board[tr][tc] = EMPTY


@dataclass
class RelevanceSelectiveSolver(SelectiveSolver):
    """``SelectiveSolver`` with call-local sibling VCF line replay in ``decision``."""

    replay_k: int = DEFAULT_REPLAY_K
    replay_attempts: int = 0
    replay_hits: int = 0
    replay_moves: int = 0
    replay_seconds: float = 0.0

    def decision(
        self,
        game: Game,
        vct_depth: int = 0,
        chain: int = 0,
        *,
        stop_at_safe: bool = False,
    ) -> tuple[Counter, dict[Move, tuple[str, tuple]]]:
        """Classify defender replies, reusing up to ``replay_k`` recent sibling VCF lines."""
        per_move: dict[Move, tuple[str, tuple]] = {}
        recent_lines: list[tuple[Move, ...]] = []
        for move in ordered_moves(game):
            game.play(*move)
            try:
                outcome: tuple[str, tuple] | None = None
                if recent_lines and self.replay_k > 0:
                    attacker = game.to_play
                    bkey = _board_key(game)
                    after_key = (bkey, attacker, vct_depth, chain)
                    cached = self._after_cache.get(after_key)
                    if cached is not None:
                        outcome = cached
                    else:
                        started = perf_counter()
                        if can_replay_vcf(game, attacker):
                            for idx in range(len(recent_lines) - 1, -1, -1):
                                line = recent_lines[idx]
                                self.replay_attempts += 1
                                ok, steps = replay_vcf_line(
                                    game, attacker, line, check_precondition=False,
                                )
                                self.replay_moves += steps
                                if ok:
                                    self.replay_hits += 1
                                    outcome = (UNSAFE, ('vcf', line))
                                    self._after_cache[after_key] = outcome
                                    self._vcf_cache[(bkey, attacker)] = (VCF_WIN, line)
                                    break
                        self.replay_seconds += perf_counter() - started
                if outcome is None:
                    outcome = self.after_move(game, vct_depth, chain)
                per_move[move] = outcome
                status, witness = outcome
                if status == UNSAFE and witness and witness[0] == 'vcf' and self.replay_k > 0:
                    line = tuple(witness[1])
                    if line:
                        if line in recent_lines:
                            recent_lines.remove(line)
                        recent_lines.append(line)
                        if len(recent_lines) > self.replay_k:
                            del recent_lines[0]
            finally:
                game.undo()
            if stop_at_safe and per_move[move][0] == SAFE:
                break
        return Counter(status for status, _ in per_move.values()), per_move
