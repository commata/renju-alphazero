"""V9-D1 frozen engine version: runtime identity and the only frozen factory (V9-D1-FREEZE-draft.md §2.2).

``runtime_hash(device)`` binds the engine and freeze hashes, the SHA-256 of ``analysis/v9_d1_frozen.py`` (the one
file the code manifest cannot hold), TB-V3's fast5 runtime hash on that device and the value device. A later runtime
step that only speeds V9-D1 up keeps the engine hash and takes this hash as its reference (same-move gate first).

``make_v9_d1_frozen_agent`` is the versioned factory of V9-D1: its meaning never changes. It fails closed, in order:
    identity       ``v9_d1_frozen.check_identity`` (constants, engine, TB-V3, models, adoption, code manifest)
    models         the real H3 ``RootPolicy`` / H6 ``ValueLeaf`` loaded from the given paths with the arenas'
                   arguments (``v9_d1._loaded``), their four SHA-256 equal to the canonical pair before and after
                   loading; no other models. The models are kept in this module's own cache, which only ever holds
                   models loaded from canonical files: ``v9_d1._loaded`` caches by path alone, so a candidate it
                   loaded earlier from the same path would otherwise be reused under the canonical file's SHA-256
    runtime        fast4 then fast5 installed (``v9_d1.install_runtime``), every runtime source, both native builds
                   bound and fresh; on CUDA, TB-V3's fast5 runtime hash equal to the certified one
    certification  S400 (factor 8) on a CUDA value device; anything else is refused unless
                   ``allow_uncertified=True`` is passed, and is then marked ``certified: False`` on the agent
then ``v9_d1.assemble`` (the arenas' agent): one agent per game.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

NAME = 'V9-D1/fast5'
ENGINE_ID = 'V9-D1'
FAST_MODE = 'fast5'
_IDENTITY_FILE = Path(__file__).resolve().parent / 'v9_d1_frozen.py'
_MODELS: dict = {}  # (policy path, value path, device) -> (RootPolicy, ValueLeaf), canonical files only


def identity_sha256() -> str:
    return hashlib.sha256(_IDENTITY_FILE.read_bytes()).hexdigest()


def runtime_hash(device: str) -> str:
    from . import tb_v3_fast5, v9_d1_frozen
    from .tb_v2_runtime import device_kind

    payload = {'engine_id': ENGINE_ID, 'engine_hash': v9_d1_frozen.ENGINE_HASH,
               'freeze_hash': v9_d1_frozen.FREEZE_HASH, 'identity_sha256': identity_sha256(),
               'fast_mode': FAST_MODE, 'tb_v3_fast5_runtime_hash': tb_v3_fast5.runtime_hash(device),
               'value_device': device_kind(device)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def certification(factor: int, device: str, *, allow_uncertified: bool) -> dict:
    """``{'certified': bool, 'factor', 'device'}``; raises outside S400 + CUDA unless the caller opted in."""
    from . import v9_d1_frozen
    from .tb_v2_runtime import device_kind

    if not isinstance(allow_uncertified, bool):
        raise TypeError('allow_uncertified must be given as a bool')
    kind = device_kind(device)
    cert = v9_d1_frozen.CERTIFIED
    certified = factor == cert['factor'] and kind == cert['device']
    if not certified and not allow_uncertified:
        raise ValueError(f'{ENGINE_ID} is certified at S{50 * cert["factor"]} on {cert["device"]} only, not '
                         f'S{50 * factor} on {kind}: pass allow_uncertified=True to run it uncertified')
    return {'certified': certified, 'factor': factor, 'device': kind}


def check_runtime(device: str) -> str:
    """Install fast4 then fast5 in this process (once) and check every runtime source and binding; the runtime hash.
    On CUDA, TB-V3's fast5 runtime must be the one the two arenas ran on."""
    from . import tb_v2_runtime, tb_v2_value, tb_v3_fast5, track_b_guard, v9_d1, v9_d1_frozen
    from .tb_v2_runtime import device_kind

    v9_d1.install_runtime()
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    tb_v3_fast5.check_bound()
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError('analysis.tb_v2_value is not the frozen configuration')
    if device_kind(device) == 'cuda':
        found = tb_v3_fast5.runtime_hash(device)
        if found != v9_d1_frozen.CERTIFIED['fast5_runtime_hash_cuda']:
            raise RuntimeError(f'{NAME}: fast5 runtime {found[:12]} is not the certified '
                               f'{v9_d1_frozen.CERTIFIED["fast5_runtime_hash_cuda"][:12]}')
    return runtime_hash(device)


def load_models(policy_path, value_path, device: str):
    """The canonical pair from these paths, built as ``v9_d1._loaded`` builds them (one copy per process).

    The four SHA-256 must be the canonical ones on every call, and right after a fresh load as well (a file swapped
    while it loads is refused). A cached pair was loaded from canonical files, so reuse never serves other weights."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    from . import tb_v3_net, v9_d1_frozen

    if tb_v3_net.model_identity(policy_path, value_path) != v9_d1_frozen.MODELS:
        raise ValueError(f'{NAME}: the models are not the canonical pair ({policy_path}, {value_path})')
    key = (str(Path(policy_path).resolve()), str(Path(value_path).resolve()), str(device))
    if key not in _MODELS:
        policy = RootPolicy(str(policy_path), threads=1)
        leaf = ValueLeaf(str(value_path), device=device, threads=1, expected_sha256=None)
        if tb_v3_net.model_identity(policy_path, value_path) != v9_d1_frozen.MODELS:
            raise ValueError(f'{NAME}: a model file changed while it was loaded ({policy_path}, {value_path})')
        _MODELS[key] = (policy, leaf)
    return _MODELS[key]


def make_v9_d1_frozen_agent(policy_path: str, value_path: str, seed: int, *, device: str = 'cuda', factor: int = 8,
                            allow_uncertified: bool = False):
    """Frozen V9-D1 at S(50 * factor) for one game, after every check (raises on the first failure)."""
    from . import tb_v3_net, v9_d1, v9_d1_frozen

    if not isinstance(allow_uncertified, bool):
        raise TypeError('allow_uncertified must be given as a bool')
    v9_d1.budget(factor)
    v9_d1_frozen.check_identity()
    policy, leaf = load_models(policy_path, value_path, device)
    models = tb_v3_net.check_models(policy, leaf, policy_path, value_path)
    if models != v9_d1_frozen.MODELS:
        raise ValueError(f'{NAME}: the models are not the canonical pair ({policy_path}, {value_path})')
    found_runtime = check_runtime(device)
    cert = certification(factor, device, allow_uncertified=allow_uncertified)
    agent = v9_d1.assemble(policy, leaf, seed, factor)
    agent.engine_id = ENGINE_ID
    agent.engine_hash = v9_d1_frozen.ENGINE_HASH
    agent.freeze_hash = v9_d1_frozen.FREEZE_HASH
    agent.models = models
    agent.runtime_hash = found_runtime
    agent.certification = cert
    return agent


make_agent = make_v9_d1_frozen_agent


def provenance(device: str) -> dict:
    from . import v9_d1_frozen

    return {'engine_id': ENGINE_ID, 'engine_hash': v9_d1_frozen.ENGINE_HASH, 'freeze_hash': v9_d1_frozen.FREEZE_HASH,
            'identity_sha256': identity_sha256(), 'code_manifest_sha256': v9_d1_frozen.CODE_MANIFEST_SHA256,
            'models': v9_d1_frozen.MODELS, 'certified': v9_d1_frozen.CERTIFIED, 'runtime': NAME,
            'runtime_hash': runtime_hash(device)}
