"""Wire format between proxies and the inference server (multiprocessing connections, pickled tuples).

Requests:   ('p', rid, planes)  policy of one position          -> (rid, [225 floats])
            ('v', rid, planes)  D4-averaged value of a position -> (rid, float)
            ('hello', rid)      model identity of the server     -> (rid, dict)
Errors:     (rid, ServerError(message)) for a request the server refused.

``rid`` is ``(game_id, seq)``: the proxy checks that every reply carries the rid it sent. ``planes`` is the
6x15x15 encoder output (``model.encoding.encode_game``) as 1350 bytes; every plane is 0 / 1, so the bytes carry the
float32 planes exactly.
"""
from __future__ import annotations

from model.config import BOARD_SIZE, INPUT_PLANE_NAMES

PLANES_SHAPE = (len(INPUT_PLANE_NAMES), BOARD_SIZE, BOARD_SIZE)
PLANES_BYTES = PLANES_SHAPE[0] * PLANES_SHAPE[1] * PLANES_SHAPE[2]
LEGAL_PLANE = INPUT_PLANE_NAMES.index('legal_actions')
KINDS = ('p', 'v')


class ServerError(RuntimeError):
    """The server refused a request (bad payload, unknown kind) or could not evaluate it."""


class ServerLost(RuntimeError):
    """No reply in time, a reply for another request, or the connection closed: the run must stop."""


def planes_to_bytes(planes) -> bytes:
    """float32 [6,15,15] tensor of 0 / 1 -> 1350 bytes (refuses any other value)."""
    import torch

    if tuple(planes.shape) != PLANES_SHAPE or planes.dtype != torch.float32:
        raise ValueError(f'planes must be float32 {PLANES_SHAPE}, got {planes.dtype} {tuple(planes.shape)}')
    as_bytes = planes.to(torch.uint8)
    if not torch.equal(as_bytes.to(torch.float32), planes):
        raise ValueError('planes must hold only 0 and 1')
    return as_bytes.contiguous().numpy().tobytes()


def bytes_to_planes(data: bytes):
    """1350 bytes -> float32 [6,15,15] tensor on the CPU (the exact planes ``planes_to_bytes`` read)."""
    import torch

    if not isinstance(data, (bytes, bytearray)) or len(data) != PLANES_BYTES:
        raise ServerError(f'planes payload must be {PLANES_BYTES} bytes')
    flat = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    if bool((flat > 1).any()):
        raise ServerError('planes payload must hold only 0 and 1')
    return flat.to(torch.float32).reshape(PLANES_SHAPE)
