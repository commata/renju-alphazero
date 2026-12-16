"""TB-V3 Resolve + fast6g: fast6 with the value replayed as a CUDA Graph (V9-LITEV-1; docs/h7r/v9/V9-LITEV-1-draft.md).

Same engine (``analysis.tb_v3``), same fast6 process (``tb_v3_fast6.install``: fast5 and both fast6 parts bound; no
binding of its own), another value leaf object: ``rt30.value_graph.GraphValueLeaf``, the frozen ``ValueLeaf`` whose
``_fn`` replays a CUDA Graph of itself. Not canonical, not in ``canonical.RUNTIMES``; only the fast6g gate tool and,
once certified and adopted, a training contract that names fast6g call this module.

``runtime_hash`` covers the fast6 runtime hash (which covers fast5, the engine and the fast6 sources),
``FAST6G_SOURCES`` (``rt30/value_graph.py``, which also holds the pinned environment), this file and the value device.
None of them changes once a gate record exists.

Two builders, one per budget (draft section 2.1, Codex M1), both checking the budget of the agent they built:
    ``make_arena_agent``  arena budget 50 / 100: ``tb_v3_fast6.make_tb_v3_fast6_agent``'s configuration (G1 only)
    ``make_s400_agent``   S400 400 / 800: ``fast6_g2.make_fast6_budget_agent``'s configuration (G0, G2, training)
Two entry points (Codex m2):
    ``make_gate_agent``   for the gate tool: fast6 certified (``check_fast6_evidence``), the canonical models, the
                          sources, both fast6 parts bound, the leaf a ``GraphValueLeaf`` on the pinned environment;
                          no fast6g record is needed (the gates make them)
    ``make_agent``        for production (S400 only): the same, a non-shadow leaf, and ``check_fast6g_evidence`` and
                          ``check_fast6g_adoption`` (``analysis.tb_v3_fast6g_evidence``)
"""
from __future__ import annotations

from pathlib import Path

NAME = 'TB-V3 Resolve/fast6g'
ENGINE_ID = 'TB-V3'
FAST_MODE = 'fast6g'
FAST6G_SOURCES = {
    'src/rt30/value_graph.py': '353518135b1ccd61ba3cacf867d77db714bef108d213fb93018ff68e3f96b206',
}
ARENA_BUDGET = (50, 100)
S400_BUDGET = (400, 800)
S400_FACTOR = 8
_ROOT = Path(__file__).resolve().parents[2]
_FILE = Path(__file__).resolve()
_MODELS: dict = {}
_FAST6_CERTIFIED: dict = {}
_PRODUCTION_CERTIFIED: dict = {}


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_file_sha256() -> str:
    return _sha(_FILE)


def check_sources() -> None:
    for name, digest in FAST6G_SOURCES.items():
        path = _ROOT / name
        if not path.is_file() or _sha(path) != digest:
            raise RuntimeError(f'{NAME}: {name} is not the fast6g source of this runtime')


def runtime_hash(device: str) -> str:
    import hashlib
    import json

    from . import tb_v3, tb_v3_fast6
    from .tb_v2_runtime import device_kind

    payload = {'engine_id': ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH,
               'fast6_runtime_hash': tb_v3_fast6.runtime_hash(device), 'runtime_file_sha256': runtime_file_sha256(),
               'fast_mode': FAST_MODE, 'fast6g_sources': FAST6G_SOURCES, 'value_device': device_kind(device)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def install() -> dict:
    """fast6 with both parts in this process (``tb_v3_fast6.install``), and the fast6g source checked."""
    from . import tb_v3_fast6

    check_sources()
    return tb_v3_fast6.install(tb_v3_fast6.PARTS)


def budget_of(agent) -> tuple:
    base = getattr(agent, 'base', agent)
    return (getattr(base, 'simulations', None), getattr(base, 'tactical_simulations', None))


def check_budget(agent, want: tuple) -> None:
    got = budget_of(agent)
    if got != tuple(want):
        raise RuntimeError(f'{NAME}: the agent runs {got} simulations, wanted {tuple(want)}')


def check_leaf(leaf, *, shadow_allowed: bool) -> dict:
    """A ``GraphValueLeaf`` on CUDA whose capture-time environment is the pinned one and equals the environment now;
    a shadow leaf only where allowed (G0). Returns the environment."""
    import torch

    from rt30.value_graph import PINNED_ENVIRONMENT, GraphValueLeaf, check_environment, environment_mismatches

    if not isinstance(leaf, GraphValueLeaf):
        raise TypeError(f'{NAME} needs a GraphValueLeaf, got {type(leaf).__name__}')
    if leaf.shadow and not shadow_allowed:
        raise ValueError(f'{NAME}: a shadow leaf (G0 only) is not a production leaf')
    if not str(leaf.device).startswith('cuda'):
        raise ValueError(f'{NAME}: the value leaf is on {leaf.device}, not CUDA')
    bad = environment_mismatches(PINNED_ENVIRONMENT, leaf.environment)
    if bad:
        raise RuntimeError(f'{NAME}: the leaf was captured on another environment ({bad})')
    return check_environment(torch, leaf.device, driver=leaf.environment['driver'])


def load_models(policy_checkpoint, value_checkpoint, device: str = 'cuda', *, shadow: bool = False):
    """The H3 policy and a ``GraphValueLeaf`` of the frozen value checkpoint, once per process and arguments (as
    ``h7c_arena._loaded``: the value cache is kept across the games of a worker, as fast6's is)."""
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


def _check_all(policy, leaf, policy_checkpoint, value_checkpoint, *, shadow_allowed: bool) -> dict:
    """Everything both entry points need before an agent is built; the models' four SHA-256."""
    from . import tb_v2_runtime, tb_v2_value, tb_v3, tb_v3_fast5, tb_v3_fast6, track_b_guard

    tb_v3.check_identity()
    if policy_checkpoint is None or value_checkpoint is None:
        raise ValueError(f'{NAME} needs both checkpoint paths to verify its models')
    hashes = track_b_guard.check_models(policy, leaf, policy_checkpoint, value_checkpoint)
    if hashes != tb_v3.MODELS:
        raise ValueError(f'{NAME}: the models are not the canonical ones: {hashes}')
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    tb_v3_fast6.check_sources()
    check_sources()
    tb_v3_fast6.check_bound(tb_v3_fast6.PARTS)
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError('analysis.tb_v2_value is not the frozen configuration')
    if (tb_v2_value.TB_V2_VALUE['simulations'], tb_v2_value.TB_V2_VALUE['tactical_simulations']) != ARENA_BUDGET:
        raise RuntimeError(f'the frozen arena budget is not {ARENA_BUDGET}')
    check_leaf(leaf, shadow_allowed=shadow_allowed)
    return hashes


def make_arena_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *, shadow_allowed=False):
    """The arena budget (50 / 100): the agent of ``tb_v3_runtime._build`` (as fast6 G1's), the leaf a graph leaf."""
    from . import tb_v3_runtime

    _check_all(policy, leaf, policy_checkpoint, value_checkpoint, shadow_allowed=shadow_allowed)
    agent = tb_v3_runtime._build(policy, leaf, seed)
    check_budget(agent, ARENA_BUDGET)
    agent.name = f'{NAME} (arena budget)'
    return agent


def make_s400_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *, shadow_allowed=False):
    """S400 (400 / 800): ``fast6_g2.make_fast6_budget_agent``'s configuration on these models."""
    from . import tb_v2_value, tb_v3
    from .mcts_v8_agent import MCTSV8Agent
    from .tb_v2_value_e4v2 import E4v2AttackAgent

    _check_all(policy, leaf, policy_checkpoint, value_checkpoint, shadow_allowed=shadow_allowed)
    scaled = {k: v * S400_FACTOR for k, v in zip(('simulations', 'tactical_simulations'), ARENA_BUDGET)}
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **{**tb_v2_value.TB_V2_VALUE, **scaled},
                       **tb_v2_value.ENGINE_OPTIONS)
    agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    check_budget(agent, S400_BUDGET)
    agent.name = f'{NAME} S400'
    return agent


BUILDERS = {'arena': make_arena_agent, 's400': make_s400_agent}


def make_gate_agent(budget: str, policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *,
                    shadow_allowed: bool = False):
    """The gate entry: fast6 certified by its records, then the chosen builder (no fast6g record needed)."""
    from .tb_v3_fast6_evidence import check_fast6_evidence

    from . import tb_v3_fast6

    if budget not in BUILDERS:
        raise ValueError(f'{NAME}: budget {budget!r}, wanted one of {sorted(BUILDERS)}')
    key = tb_v3_fast6.runtime_hash('cuda')
    if _FAST6_CERTIFIED.get(key) is None:   # once per process and fast6 runtime: it reads the records and git
        _FAST6_CERTIFIED[key] = check_fast6_evidence()
    return BUILDERS[budget](policy, leaf, seed, policy_checkpoint, value_checkpoint, shadow_allowed=shadow_allowed)


def make_agent(policy_checkpoint, value_checkpoint, seed: int, device: str = 'cuda'):
    """The production entry (S400 only): fast6 and fast6g certified, fast6g adopted, a non-shadow graph leaf."""
    from . import tb_v3_fast6_evidence as ev6
    from . import tb_v3_fast6g_evidence as ev6g

    # The record checks read files and git: once per process for the same runtime and the same record bytes (any
    # change to a record, the adoption or either runtime makes a new key and a new check). The model, binding and
    # environment checks of make_s400_agent run for every agent.
    files = [*ev6.EVIDENCE.values(), *ev6g.EVIDENCE.values(), ev6g.ADOPTION]
    key = (runtime_hash('cuda'), tuple(ev6g._sha(_ROOT / rel) for rel in files))
    if key not in _PRODUCTION_CERTIFIED:
        ev6.check_fast6_evidence()
        ev6g.check_fast6g_evidence()
        ev6g.check_fast6g_adoption()
        _PRODUCTION_CERTIFIED[key] = True
    policy, leaf = load_models(policy_checkpoint, value_checkpoint, device)
    return make_s400_agent(policy, leaf, seed, policy_checkpoint, value_checkpoint, shadow_allowed=False)


def provenance(device: str) -> dict:
    """The identity a record carries."""
    from . import tb_v3_fast6

    base = tb_v3_fast6.provenance(device)
    return {**base, 'runtime': NAME, 'fast_mode': FAST_MODE, 'runtime_hash': runtime_hash(device),
            'runtime_file_sha256': runtime_file_sha256(), 'fast6g_sources': FAST6G_SOURCES,
            'fast6_runtime_hash': base['runtime_hash'],
            'certification': 'by records: analysis.tb_v3_fast6g_evidence.check_fast6g_evidence'}
