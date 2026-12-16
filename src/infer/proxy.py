"""Policy / value proxies: drop-in callables for ``RootPolicy`` / ``ValueLeaf`` that ask the inference server.

One ``Channel`` per game thread (its own connection, plan 3.2). The proxies build the request exactly as the
in-process callables build their model input, and turn the reply into the same Python objects:

- ``PolicyProxy(game)`` -> ``{move: probability}`` over ``game.legal_moves()`` in that order, ``{}`` with no legal
  move (no request sent), like ``hybrid.h4_policy.policy_probabilities``.
- ``ValueProxy(game)`` -> the D4-averaged value, with ``ValueLeaf``'s cache rule (exact-position key,
  ``CACHE_LIMIT`` entries, then cleared) kept per game (plan 3.5) and its ``calls`` / ``cache_hits`` / ``seconds``.

``trace`` (optional list) records ``(kind, position key, output)`` for every logical call: the 8a gate compares
these against the same trace of the in-process callables (plan 6.1); ``Traced`` wraps those.
"""
from __future__ import annotations

from multiprocessing.connection import Client
from time import perf_counter

from .protocol import ServerError, ServerLost, planes_to_bytes

CACHE_LIMIT = 200_000          # hybrid.h6_value_leaf.CACHE_LIMIT (checked by the tests)
DEFAULT_TIMEOUT = 600.0        # seconds; the run stops when a reply takes longer (plan 3.4)


def position_key(game):
    """``ValueLeaf.key``: stones, side to move, last move (the network's input)."""
    return (tuple(map(tuple, game.board)), game.to_play, game.history[-1] if game.history else None)


class Channel:
    """One connection to the server; request ids ``(game_id, seq)`` must come back in order."""

    def __init__(self, address, authkey: bytes, game_id, *, timeout: float = DEFAULT_TIMEOUT, connection=None):
        self.conn = connection if connection is not None else Client(address, authkey=authkey)
        self.game_id = game_id
        self.timeout = timeout
        self.seq = 0
        self.wait_seconds = 0.0

    def request(self, kind: str, *payload):
        self.seq += 1
        rid = (self.game_id, self.seq)
        started = perf_counter()
        try:
            self.conn.send((kind, rid, *payload))
            if not self.conn.poll(self.timeout):
                raise ServerLost(f'no reply to {rid} within {self.timeout} s')
            reply = self.conn.recv()
        except (EOFError, OSError, BrokenPipeError) as exc:
            raise ServerLost(f'connection lost at {rid}: {exc}') from exc
        finally:
            self.wait_seconds += perf_counter() - started
        if not isinstance(reply, tuple) or len(reply) != 2 or reply[0] != rid:
            raise ServerLost(f'reply {reply[0] if isinstance(reply, tuple) and reply else reply!r} '
                             f'does not answer {rid}')
        if isinstance(reply[1], ServerError):
            raise reply[1]
        return reply[1]

    def hello(self) -> dict:
        return self.request('hello')

    def close(self):
        self.conn.close()


class PolicyProxy:
    def __init__(self, channel: Channel, *, checkpoint: str, describe: dict | None = None, trace: list | None = None):
        self.channel = channel
        self.checkpoint = checkpoint
        self._describe = dict(describe or {'checkpoint': checkpoint})
        self.trace = trace
        self.calls = 0
        self.requests = 0
        self.seconds = 0.0

    def __call__(self, game) -> dict:
        from model.config import BOARD_SIZE
        from model.encoding import encode_game
        from model.masking import legal_moves_to_mask

        started = perf_counter()
        legal = game.legal_moves()
        if legal:
            mask = legal_moves_to_mask(legal)
            probs = self.channel.request('p', planes_to_bytes(encode_game(game, mask)))
            self.requests += 1
            result = {(r, c): probs[r * BOARD_SIZE + c] for r, c in legal}
        else:
            result = {}
        self.calls += 1
        self.seconds += perf_counter() - started
        if self.trace is not None:
            self.trace.append(('p', position_key(game), tuple(result.items())))
        return result

    def describe(self) -> dict:
        return dict(self._describe, transport='fast8-proxy')


class ValueProxy:
    def __init__(self, channel: Channel, *, checkpoint: str, sha256: str, describe: dict | None = None,
                 trace: list | None = None):
        self.channel = channel
        self.checkpoint = checkpoint
        self.sha256 = sha256
        self._describe = dict(describe or {'checkpoint': checkpoint, 'sha256': sha256})
        self.trace = trace
        self._cache: dict = {}
        self.calls = 0
        self.cache_hits = 0
        self.requests = 0
        self.seconds = 0.0

    key = staticmethod(position_key)

    def __call__(self, game) -> float:
        from model.encoding import encode_game

        started = perf_counter()
        key = position_key(game)
        value = self._cache.get(key)
        if value is None:
            value = self.channel.request('v', planes_to_bytes(encode_game(game)))
            if type(value) is not float:
                raise ServerLost(f'value reply is {type(value).__name__}, not float')
            self.requests += 1
            if len(self._cache) >= CACHE_LIMIT:
                self._cache.clear()
            self._cache[key] = value
        else:
            self.cache_hits += 1
        self.calls += 1
        self.seconds += perf_counter() - started
        if self.trace is not None:
            self.trace.append(('v', key, value))
        return value

    def describe(self) -> dict:
        return dict(self._describe, transport='fast8-proxy')


class Traced:
    """Wraps an in-process ``RootPolicy`` / ``ValueLeaf`` so it leaves the same trace as the proxies."""

    def __init__(self, inner, kind: str, trace: list):
        if kind not in ('p', 'v'):
            raise ValueError(kind)
        self.inner = inner
        self.kind = kind
        self.trace = trace

    def __call__(self, game):
        out = self.inner(game)
        self.trace.append((self.kind, position_key(game), tuple(out.items()) if self.kind == 'p' else out))
        return out

    def __getattr__(self, name):
        return getattr(self.inner, name)
