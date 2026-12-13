"""Inference server, reference mode (plan 8a): one request at a time, computed exactly as the in-process callables.

``ReferenceBackend`` evaluates one request the way ``hybrid.h4_policy.policy_probabilities`` and
``hybrid.h6_value_leaf.ValueLeaf`` do (same model objects, same functions, same devices, batch 1 / D4 batch 8), from
the planes the proxy sent. ``serve`` answers every connection of a ``multiprocessing.connection.Listener`` in one
loop. There is no batching and no cache here: the proxies keep ``ValueLeaf``'s per-game cache (plan 3.5).
"""
from __future__ import annotations

import threading
from multiprocessing.connection import Listener, wait

from .protocol import KINDS, LEGAL_PLANE, ServerError, bytes_to_planes


class ReferenceBackend:
    """``policy`` is an object with ``model`` and ``device`` (a ``RootPolicy``); ``leaf`` one with ``_fn`` and
    ``device`` (a ``ValueLeaf``). ``identity`` is what ``hello`` returns (the factory checks it)."""

    mode = 'reference'

    def __init__(self, policy, leaf, identity: dict):
        self.policy = policy
        self.leaf = leaf
        self.identity = dict(identity, mode=self.mode)

    def evaluate(self, kind: str, planes_bytes: bytes):
        import torch

        planes = bytes_to_planes(planes_bytes)
        if kind == 'p':
            from model.masking import masked_softmax

            mask = planes[LEGAL_PLANE].reshape(-1) == 1   # the bool mask encode_game wrote into the legal plane
            if not bool(mask.any()):
                raise ServerError('a policy request needs at least one legal move')
            device = self.policy.device
            with torch.inference_mode():
                model = self.policy.model
                logits = model.policy_head(model.trunk(planes.unsqueeze(0).to(device)))
                probs = masked_softmax(logits, mask.unsqueeze(0).to(device))[0].cpu()
            return probs.tolist()
        if kind == 'v':
            with torch.inference_mode():
                return float(self.leaf._fn(planes.unsqueeze(0).to(self.leaf.device))[0])
        raise ServerError(f'unknown request kind {kind!r}')


def handle(backend, message):
    """One request tuple -> the reply tuple (errors become ``ServerError`` replies, never a crash)."""
    if not isinstance(message, tuple) or len(message) < 2:
        return (None, ServerError('malformed request'))
    kind, rid = message[0], message[1]
    try:
        if kind == 'hello':
            return (rid, dict(backend.identity))
        if kind in KINDS and len(message) == 3:
            return (rid, backend.evaluate(kind, message[2]))
        raise ServerError(f'malformed request of kind {kind!r}')
    except ServerError as exc:
        return (rid, exc)
    except Exception as exc:  # report, keep serving the other games
        return (rid, ServerError(f'{type(exc).__name__}: {exc}'))


class Server:
    """Owns a Listener; ``serve_forever`` until ``stop()``. Every accepted connection is one game thread."""

    def __init__(self, backend, address, authkey: bytes):
        self.backend = backend
        self.listener = Listener(address, authkey=authkey)
        self.address = self.listener.address
        self._conns: list = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.requests = 0
        self._acceptor = threading.Thread(target=self._accept, daemon=True)

    def _accept(self):
        while not self._stop.is_set():
            try:
                conn = self.listener.accept()
            except OSError:
                return
            with self._lock:
                self._conns.append(conn)

    def serve_forever(self, poll: float = 0.05):
        self._acceptor.start()
        try:
            while not self._stop.is_set():
                with self._lock:
                    conns = list(self._conns)
                if not conns:
                    self._stop.wait(poll)
                    continue
                for conn in wait(conns, timeout=poll):
                    try:
                        message = conn.recv()
                    except (EOFError, OSError):
                        with self._lock:
                            self._conns.remove(conn)
                        conn.close()
                        continue
                    conn.send(handle(self.backend, message))
                    self.requests += 1
        finally:
            self.close()

    def stop(self):
        self._stop.set()

    def close(self):
        self._stop.set()
        try:
            self.listener.close()
        except OSError:
            pass
        with self._lock:
            for conn in self._conns:
                conn.close()
            self._conns.clear()


class EchoBackend:
    """Transport only (bench 2): decodes the planes as the real server does, answers 225 zeros / 0.0."""

    mode = 'echo'

    def __init__(self):
        self.identity = {'mode': self.mode}

    def evaluate(self, kind: str, planes_bytes: bytes):
        bytes_to_planes(planes_bytes)
        if kind == 'p':
            return [0.0] * 225
        if kind == 'v':
            return 0.0
        raise ServerError(f'unknown request kind {kind!r}')


def echo_server_main(address, authkey: bytes) -> None:
    """Entry point of a separate server process running the echo backend (bench 2, plan 7)."""
    Server(EchoBackend(), address, authkey).serve_forever()


def start_thread_server(backend, address, authkey: bytes) -> tuple[Server, threading.Thread]:
    """A server in a thread of this process (tests and single-process smoke runs)."""
    server = Server(backend, address, authkey)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
