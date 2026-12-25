"""TB-V3 Resolve + fast7g: fast7 with the value replayed as a CUDA Graph (V9-FAST7-1; docs/h7r/v9/V9-FAST7-1-draft.md).

Same engine (``analysis.tb_v3``), the fast7 process (``tb_v3_fast7.install``: fast5, both fast6 parts and the six
fast7 parts bound; no binding of its own), and the value leaf of fast6g: ``rt30.value_graph.GraphValueLeaf``,
unchanged, on fast6g's pinned environment (``value_graph.PINNED_ENVIRONMENT``). Not canonical, not in
``canonical.RUNTIMES``; only the fast7 gate tool and, once certified and adopted, a training contract that names
fast7g call this module.

``runtime_hash`` covers the fast7 runtime hash (which covers fast6, fast5, the engine and the fast7 sources),
``FAST7G_SOURCES`` (``rt30/value_graph.py``, which also holds the pinned environment), this file, the binding mode
and the value device. None of them changes once a gate record exists.

Builders (arena 50 / 100 for G1, S400 400 / 800 for G0-b, G2 and training) and two entry points:
    ``make_gate_agent``   for the gate tool: fast6 certified by its records, the canonical models, the sources, fast7
                          bound in the mode the gate asks for, a ``GraphValueLeaf`` on the pinned environment (a
                          shadow leaf only with ``shadow_allowed``); no fast7g record needed (the gates make them)
    ``make_agent``        for production (S400 only): fast7 native, a non-shadow leaf, fast6 certified, and
                          ``check_fast7g_evidence`` and ``check_fast7g_adoption`` (``analysis.tb_v3_fast7_evidence``)
"""
from __future__ import annotations

from pathlib import Path

NAME = 'TB-V3 Resolve/fast7g'
ENGINE_ID = 'TB-V3'
FAST_MODE = 'fast7g'
FAST7G_SOURCES = {
    'src/rt30/value_graph.py': '353518135b1ccd61ba3cacf867d77db714bef108d213fb93018ff68e3f96b206',
}
_ROOT = Path(__file__).resolve().parents[2]
_FILE = Path(__file__).resolve()
_MODELS: dict = {}
_PRODUCTION_CERTIFIED: dict = {}


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_file_sha256() -> str:
    return _sha(_FILE)


def check_sources() -> None:
    for name, digest in FAST7G_SOURCES.items():
        path = _ROOT / name
        if not path.is_file() or _sha(path) != digest:
            raise RuntimeError(f'{NAME}: {name} is not the fast7g source of this runtime')


def runtime_hash(device: str, mode: str = 'native') -> str:
    import hashlib
    import json

    from . import tb_v3, tb_v3_fast7
    from .tb_v2_runtime import device_kind

    payload = {'engine_id': ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH,
               'fast7_runtime_hash': tb_v3_fast7.runtime_hash(device, mode),
               'runtime_file_sha256': runtime_file_sha256(), 'fast_mode': FAST_MODE,
               'fast7g_sources': FAST7G_SOURCES, 'value_device': device_kind(device)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def install(mode: str = 'native') -> dict:
    """fast7 in ``mode`` in this process (``tb_v3_fast7.install``), and the fast7g source checked."""
    from . import tb_v3_fast7

    check_sources()
    return tb_v3_fast7.install(mode)


def check_leaf(leaf, *, shadow_allowed: bool) -> dict:
    """A ``GraphValueLeaf`` on CUDA whose capture-time environment is the pinned one and equals the environment now;
    a shadow leaf only where allowed (G0-b). Returns the environment (``tb_v3_fast6g.check_leaf``'s rule)."""
    import torch

    from rt30.value_graph import PINNED_ENVIRONMENT, GraphValueLeaf, check_environment, environment_mismatches

    if not isinstance(leaf, GraphValueLeaf):
        raise TypeError(f'{NAME} needs a GraphValueLeaf, got {type(leaf).__name__}')
    if leaf.shadow and not shadow_allowed:
        raise ValueError(f'{NAME}: a shadow leaf (G0-b only) is not a production leaf')
    if not str(leaf.device).startswith('cuda'):
        raise ValueError(f'{NAME}: the value leaf is on {leaf.device}, not CUDA')
    bad = environment_mismatches(PINNED_ENVIRONMENT, leaf.environment)
    if bad:
        raise RuntimeError(f'{NAME}: the leaf was captured on another environment ({bad})')
    return check_environment(torch, leaf.device, driver=leaf.environment['driver'])


def load_models(policy_checkpoint, value_checkpoint, device: str = 'cuda', *, shadow: bool = False):
    """The H3 policy and a ``GraphValueLeaf`` of the frozen value checkpoint, once per process and arguments."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import V3_CHECKPOINT_SHA256

    from rt30.value_graph import GraphValueLeaf

    policy_checkpoint, value_checkpoint = str(policy_checkpoint), str(value_checkpoint)
    if ('p', policy_checkpoint) not in _MODELS:
        _MODELS[('p', policy_checkpoint)] = RootPolicy(policy_checkpoint, threads=1)
    key = ('v', value_checkpoint, device, bool(shadow))
    if key not in _MODELS:
        _MODELS[key] = GraphValueLeaf(value_checkpoint, device=device, threads=1,
                                      expected_sha256=V3_CHECKPOINT_SHA256, shadow=shadow)
    return _MODELS[('p', policy_checkpoint)], _MODELS[key]


def _check_all(policy, leaf, policy_checkpoint, value_checkpoint, mode: str, shadow_allowed: bool) -> dict:
    from . import tb_v3_fast7

    hashes = tb_v3_fast7.check_all(policy, leaf, policy_checkpoint, value_checkpoint, mode)
    check_sources()
    check_leaf(leaf, shadow_allowed=shadow_allowed)
    return hashes


def make_arena_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *, mode: str = 'native',
                     shadow_allowed: bool = False):
    """The arena budget (50 / 100), the leaf a graph leaf (G1)."""
    from . import tb_v3_fast7

    _check_all(policy, leaf, policy_checkpoint, value_checkpoint, mode, shadow_allowed)
    agent = tb_v3_fast7.build_arena_agent(policy, leaf, seed)
    agent.name = f'{NAME} (arena budget)'
    return agent


def make_s400_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *, mode: str = 'native',
                    shadow_allowed: bool = False):
    """S400 (400 / 800), the leaf a graph leaf (G0-b, G2, training)."""
    from . import tb_v3_fast7

    _check_all(policy, leaf, policy_checkpoint, value_checkpoint, mode, shadow_allowed)
    agent = tb_v3_fast7.build_s400_agent(policy, leaf, seed)
    agent.name = f'{NAME} S400{" (shadow)" if mode == "shadow" or shadow_allowed else ""}'
    return agent


BUILDERS = {'arena': make_arena_agent, 's400': make_s400_agent}


def make_gate_agent(budget: str, policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *,
                    mode: str = 'native', shadow_allowed: bool = False):
    """The gate entry: fast6 certified by its records, then the chosen builder (no fast7g record needed)."""
    from . import tb_v3_fast7

    if budget not in BUILDERS:
        raise ValueError(f'{NAME}: budget {budget!r}, wanted one of {sorted(BUILDERS)}')
    tb_v3_fast7.check_mode(mode)
    tb_v3_fast7.check_fast6_certified()
    return BUILDERS[budget](policy, leaf, seed, policy_checkpoint, value_checkpoint, mode=mode,
                            shadow_allowed=shadow_allowed)


def make_agent(policy_checkpoint, value_checkpoint, seed: int, device: str = 'cuda'):
    """The production entry (S400 only): fast6 certified, fast7g certified and adopted, fast7 native, a non-shadow
    graph leaf."""
    from . import tb_v3_fast6_evidence as ev6
    from . import tb_v3_fast7_evidence as ev7

    # The record checks read files and git: once per process for the same runtime and the same record bytes (any
    # change to a record, the adoption or a runtime makes a new key and a new check). The model, binding and
    # environment checks of make_s400_agent run for every agent.
    files = [*ev6.EVIDENCE.values(), *ev7.EVIDENCE.values(), ev7.ADOPTION]
    key = (runtime_hash('cuda'), tuple(_sha(_ROOT / rel) if (_ROOT / rel).is_file() else None for rel in files))
    if key not in _PRODUCTION_CERTIFIED:
        ev6.check_fast6_evidence()
        ev7.check_fast7g_evidence()
        ev7.check_fast7g_adoption()
        _PRODUCTION_CERTIFIED[key] = True
    policy, leaf = load_models(policy_checkpoint, value_checkpoint, device)
    return make_s400_agent(policy, leaf, seed, policy_checkpoint, value_checkpoint, mode='native',
                           shadow_allowed=False)


def provenance(device: str, mode: str = 'native') -> dict:
    """The identity a record carries."""
    from . import tb_v3_fast7

    base = tb_v3_fast7.provenance(device, mode)
    return {**base, 'runtime': NAME if mode == 'native' else f'{NAME} [shadow]', 'fast_mode': FAST_MODE,
            'runtime_hash': runtime_hash(device, mode), 'runtime_file_sha256': runtime_file_sha256(),
            'fast7g_sources': FAST7G_SOURCES, 'fast7_runtime_hash': base['runtime_hash'],
            'certification': 'by records: analysis.tb_v3_fast7_evidence.check_fast7g_evidence'}
