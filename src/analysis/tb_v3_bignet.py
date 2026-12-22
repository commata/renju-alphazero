"""TB-V3 on fast5 or fast6 with a bigger policy / value network (BIGNET-B2-1, docs/h7r/v9/BIGNET-B2-1-draft.md 2.1).

Every other candidate-model path (``tb_v3_net``, ``tb_v3_fast6_net``, ``tb_v3_head_net``) requires the frozen H3 trunk,
so none can take the BIGNET-B0-1 N3 policy (128 x 10) or a value head trained on its trunk (BIGNET-B1-1). This module
builds the same agent as those factories (``MCTSV8Agent`` with the frozen TB-V2-Value configuration and engine
options, wrapped in ``E4v2AttackAgent`` with ``tb_v3.ATTACK``) with only the models and the tree budget changed.
Never canonical: the web, the benchmarks and ``analysis.canonical`` keep TB-V3 with H3 / H6 v3; only ``bignet_*``
tools may use it (AGENTS.md section 1).

Which models a stage may load is decided by the caller from the contract and its records and passed in (``expected``,
the four SHA-256 of ``tb_v3_net.model_identity``), never read here.

    make_gate_agent(stage, runtime, factor, ...)   prepare / g0 / r1 / measure of BIGNET-B2-1, the combinations of
                                                   ``GATE`` only; a fast6 agent whose certification key is not in
                                                   ``certified`` is marked ``uncertified`` (timing only, never an
                                                   arena)
    make_agent(runtime, factor, ..., ...)          later contracts: fast6 only with a certification key in ``passed``;
                                                   fast5 (the reference runtime) only for allowed models and after
                                                   the G0 gates passed (the caller says so with ``g0_passed``)

Checks before building (the order of ``tb_v3_head_net``): the frozen TB-V3 engine and configuration,
``track_b_guard.check_runtime_sources()`` and ``tb_v3_fast5.check_sources()``; fast5: its binding and no fast6 binding
in the process; fast6: the fast6 certification records, its sources and exactly both parts bound. Models (draft 2.1):
a policy-only ``RootPolicy`` whose network is one of ``POLICY_ARCHS``; an H6-2a ``ValueLeaf`` whose value head is one
of ``HEADS``; both networks of the same shape outside the value head (``PAIR_KEYS``); the value checkpoint's trunk and
policy head tensors bit-equal to the paired policy checkpoint's; the value metadata's ``parent_h3_checkpoint_sha256``
equal to the paired policy's checkpoint SHA-256 (required, no exception). Budget: ``factor`` k in ``FACTORS``,
``simulations`` 50k and ``tactical_simulations`` 100k (k = 1 is TB-V2-Value's own budget), checked after building.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

NAME = 'TB-V3 (BIGNET-B2-1 big-network factory)'
CANONICAL = False
RUNTIMES = ('fast5', 'fast6')
FACTORS = (1, 8, 12, 16, 24)
BASE = {'simulations': 50, 'tactical_simulations': 100}   # TB-V2-Value's budget, k = 1
POLICY_ARCHS = ((64, 4), (128, 10))                       # H3, BIGNET-B0-1 N3
HEADS = ((1, 64), (8, 128))                               # (value_channels, value_hidden)
PAIR_KEYS = ('board_size', 'input_planes', 'channels', 'blocks', 'policy_channels')
FROZEN_PREFIXES = ('trunk.', 'policy_head.')
MODEL_KEYS = ('policy_checkpoint_sha256', 'policy_metadata_sha256', 'value_checkpoint_sha256',
              'value_metadata_sha256')
GATE = {   # stage -> runtime -> allowed factors (draft 2.1 table)
    'prepare': {'fast5': (8,), 'fast6': (8,)},
    'g0': {'fast5': (1, 8), 'fast6': (8,)},
    'r1': {'fast5': (8,), 'fast6': (8,)},
    'measure': {'fast5': (8, 12, 16, 24), 'fast6': (8, 12, 16, 24)},
}
AGENT_FACTORS = (8, 12, 16, 24)
_EVIDENCE: dict = {}
_MODELS: dict = {}
_TRUNK: dict = {}


# --- budget ----------------------------------------------------------------------------------------------------------
def budget(factor: int) -> dict:
    if factor not in FACTORS:
        raise ValueError(f'{NAME}: budget factor {factor!r} is not one of {FACTORS}')
    return {k: v * factor for k, v in BASE.items()}


def agent_config(factor: int) -> dict:
    """``MCTSV8Agent`` keyword arguments besides seed and models: ``{**TB_V2_VALUE, **budget(k)}`` then the engine
    options (one merged dictionary: unpacking the budget separately would repeat ``simulations``)."""
    from . import tb_v2_value

    if {k: tb_v2_value.TB_V2_VALUE.get(k) for k in BASE} != BASE:
        raise RuntimeError(f'{NAME}: TB-V2-Value no longer runs {BASE}')
    config = {**tb_v2_value.TB_V2_VALUE, **budget(factor)}
    duplicate = set(config) & set(tb_v2_value.ENGINE_OPTIONS)
    if duplicate:
        raise RuntimeError(f'{NAME}: the engine options repeat {sorted(duplicate)}')
    return {**config, **tb_v2_value.ENGINE_OPTIONS}


def agent_budget(agent) -> list:
    base = getattr(agent, 'base', agent)
    return [getattr(base, 'simulations', None), getattr(base, 'tactical_simulations', None)]


def check_budget(agent, factor: int) -> None:
    want = [budget(factor)['simulations'], budget(factor)['tactical_simulations']]
    got = agent_budget(agent)
    if got != want:
        raise RuntimeError(f'{NAME}: the agent runs {got} simulations, wanted {want}')


# --- models ----------------------------------------------------------------------------------------------------------
def model_identity(policy_checkpoint, value_checkpoint) -> dict:
    from . import tb_v3_net

    return tb_v3_net.model_identity(policy_checkpoint, value_checkpoint)


def model_hash(identity: dict) -> str:
    from . import tb_v3_net

    return tb_v3_net.model_hash(identity)


def loaded(policy_path: str, value_path: str, device: str):
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    if ('p', policy_path) not in _MODELS:
        _MODELS[('p', policy_path)] = RootPolicy(policy_path, threads=1)
    if ('v', value_path, device) not in _MODELS:
        _MODELS[('v', value_path, device)] = ValueLeaf(value_path, device=device, threads=1, expected_sha256=None)
    return _MODELS[('p', policy_path)], _MODELS[('v', value_path, device)]


def raw_bytes(t):
    """The tensor's bytes (row-major, on the CPU) as uint8: the trunk compare is bit for bit."""
    import torch

    return t.detach().cpu().reshape(-1).contiguous().view(torch.uint8)


def check_trunk(policy_model, value_model, key) -> None:
    """The value checkpoint's trunk and policy head are the paired policy checkpoint's, tensor for tensor: the same
    names, dtypes, shapes and bytes (once per pair of loaded models in a process)."""
    import torch

    if _TRUNK.get(key):
        return
    p, v = policy_model.state_dict(), value_model.state_dict()
    keys = sorted(k for k in p if k.startswith(FROZEN_PREFIXES))
    vkeys = sorted(k for k in v if k.startswith(FROZEN_PREFIXES))
    if not keys or keys != vkeys:
        raise ValueError(f'{NAME}: the value network has other trunk / policy-head tensors than its policy')
    for k in keys:
        if p[k].dtype != v[k].dtype or p[k].shape != v[k].shape or not torch.equal(raw_bytes(p[k]), raw_bytes(v[k])):
            raise ValueError(f'{NAME}: {k} of the value network is not its policy\'s tensor (dtype, shape and bytes)')
    _TRUNK[key] = True


def check_models(policy, leaf, policy_checkpoint, value_checkpoint) -> dict:
    """Draft 2.1: the architectures, the pair, the trunk bytes and the parent SHA-256; the four SHA-256 plus the
    policy architecture and the value head."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    if policy_checkpoint is None or value_checkpoint is None:
        raise ValueError(f'{NAME} needs both checkpoint paths to record its models')
    if not isinstance(policy, RootPolicy) or not isinstance(leaf, ValueLeaf):
        raise TypeError(f'{NAME} needs a RootPolicy and a ValueLeaf, got {type(policy).__name__} and '
                        f'{type(leaf).__name__}')
    for model, path, what in ((policy, policy_checkpoint, 'policy'), (leaf, value_checkpoint, 'value')):
        if Path(model.checkpoint).resolve() != Path(path).resolve():
            raise ValueError(f'the {what} was not loaded from {path} (it reports {model.checkpoint})')
    pc, vc = asdict(policy.model.config), asdict(leaf.model.config)
    arch = (pc.get('channels'), pc.get('blocks'))
    head = (vc.get('value_channels'), vc.get('value_hidden'))
    if arch not in POLICY_ARCHS:
        raise ValueError(f'{NAME}: policy network {arch} is not one of {POLICY_ARCHS}')
    if head not in HEADS:
        raise ValueError(f'{NAME}: value head {head} is not one of {HEADS}')
    bad = [k for k in PAIR_KEYS if pc.get(k) != vc.get(k)]
    if bad:
        raise ValueError(f'{NAME}: the policy and value networks differ in {bad}')
    identity = model_identity(policy_checkpoint, value_checkpoint)
    if leaf.sha256 != identity['value_checkpoint_sha256']:
        raise ValueError(f'the value leaf reports {leaf.sha256[:12]}..., the file is '
                         f"{identity['value_checkpoint_sha256'][:12]}...")
    meta = leaf.meta
    if meta.get('trunk_frozen') is not True or meta.get('policy_head_frozen') is not True:
        raise ValueError(f'{value_checkpoint}: not a value head trained on a frozen trunk and policy head')
    if meta.get('parent_h3_checkpoint_sha256') != identity['policy_checkpoint_sha256']:
        raise ValueError(f'{value_checkpoint}: its parent policy is {str(meta.get("parent_h3_checkpoint_sha256"))[:12]}'
                         f"..., not the paired policy {identity['policy_checkpoint_sha256'][:12]}...")
    check_trunk(policy.model, leaf.model, (str(policy_checkpoint), identity['value_checkpoint_sha256']))
    return {**identity, 'policy_arch': list(arch), 'value_head': list(head)}


def check_expected(models: dict, expected: dict) -> None:
    if not isinstance(expected, dict) or set(expected) != set(MODEL_KEYS):
        raise ValueError(f'{NAME}: the expected model identity needs exactly {MODEL_KEYS}')
    bad = sorted(k for k in MODEL_KEYS if models.get(k) != expected[k])
    if bad:
        raise ValueError(f'{NAME}: the loaded models differ from the expected ones in {bad}')


# --- runtime ---------------------------------------------------------------------------------------------------------
def check_evidence() -> dict:
    from . import tb_v3_fast6_evidence

    if 'ok' not in _EVIDENCE:
        _EVIDENCE['ok'] = tb_v3_fast6_evidence.check_fast6_evidence()
    return _EVIDENCE['ok']


def check_runtime(runtime: str) -> None:
    from . import tb_v2_runtime, tb_v2_value, tb_v3, tb_v3_fast5, tb_v3_fast6, track_b_guard

    if runtime not in RUNTIMES:
        raise ValueError(f'{NAME}: runtime {runtime!r} is not one of {RUNTIMES}')
    tb_v3.check_identity()
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError(f'{NAME}: analysis.tb_v2_value is not the frozen configuration')
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    if runtime == 'fast5':
        from rt30 import fast6

        tb_v3_fast5.check_bound()
        if not fast6.frozen_bindings() or fast6.installed_parts():
            raise RuntimeError(f'{NAME}: a fast5 agent in a process that holds a fast6 binding')
    else:
        check_evidence()
        tb_v3_fast6.check_sources()
        tb_v3_fast6.check_bound(tb_v3_fast6.PARTS)


def runtime_hash(runtime: str, device: str) -> str:
    from . import tb_v3_fast5, tb_v3_fast6

    if runtime not in RUNTIMES:
        raise ValueError(f'{NAME}: runtime {runtime!r} is not one of {RUNTIMES}')
    return tb_v3_fast5.runtime_hash(device) if runtime == 'fast5' else tb_v3_fast6.runtime_hash(device)


def cert_key(identity: dict, runtime: str, rhash: str, factor: int) -> str:
    """A fast6 certification is per (model, runtime, budget): the SHA-256 of the four model SHA-256, the runtime, its
    hash and the factor (draft 2.1)."""
    body = {'models': {k: identity[k] for k in MODEL_KEYS}, 'runtime': runtime, 'runtime_hash': rhash,
            'factor': int(factor)}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _build(runtime: str, factor: int, policy_path: str, value_path: str, seed: int, device: str, expected: dict):
    from . import tb_v3
    from .mcts_v8_agent import MCTSV8Agent
    from .tb_v2_value_e4v2 import E4v2AttackAgent

    config = agent_config(factor)
    check_runtime(runtime)
    policy, leaf = loaded(policy_path, value_path, device)
    models = check_models(policy, leaf, policy_path, value_path)
    check_expected(models, expected)
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **config)
    agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    check_budget(agent, factor)
    rhash = runtime_hash(runtime, device)
    key = cert_key(models, runtime, rhash, factor)
    agent.name = f"{NAME} [{runtime} S{budget(factor)['simulations']}]"
    agent.bignet = {'runtime': runtime, 'runtime_hash': rhash, 'factor': factor, 'budget': agent_budget(agent),
                    'models': models, 'model_hash': model_hash({k: models[k] for k in MODEL_KEYS}),
                    'cert_key': key, 'canonical': CANONICAL}
    return agent


def make_gate_agent(stage: str, runtime: str, factor: int, policy_path: str, value_path: str, seed: int,
                    device: str, *, expected: dict, certified: frozenset = frozenset()):
    """A BIGNET-B2-1 stage agent: only the (stage, runtime, factor) combinations of ``GATE`` and exactly the
    ``expected`` models. fast6 without its key in ``certified`` is marked ``uncertified`` (timing only)."""
    allowed = GATE.get(stage)
    if allowed is None:
        raise ValueError(f'{NAME}: stage {stage!r} is not one of {tuple(GATE)}')
    if factor not in allowed.get(runtime, ()):
        raise ValueError(f'{NAME}: {runtime} with factor {factor} is not allowed in stage {stage!r}')
    agent = _build(runtime, factor, policy_path, value_path, seed, device, expected)
    uncertified = runtime == 'fast6' and agent.bignet['cert_key'] not in frozenset(certified)
    agent.bignet.update(stage=stage, uncertified=uncertified)
    agent.uncertified = uncertified
    return agent


def make_agent(runtime: str, factor: int, policy_path: str, value_path: str, seed: int, device: str, *,
               expected: dict, allowed_models: frozenset, passed: frozenset, g0_passed: bool):
    """After BIGNET-B2-1 (draft 2.1): fast6 only with this (model, runtime, budget) key in ``passed`` (an R1 pass
    record's); fast5 only for a model hash in ``allowed_models`` and with the G0 gates passed."""
    if factor not in AGENT_FACTORS:
        raise ValueError(f'{NAME}: factor {factor} is not one of {AGENT_FACTORS}')
    if g0_passed is not True:
        raise ValueError(f'{NAME}: the G0 gates have not passed')
    agent = _build(runtime, factor, policy_path, value_path, seed, device, expected)
    info = agent.bignet
    if runtime == 'fast6':
        if info['cert_key'] not in frozenset(passed):
            raise ValueError(f'{NAME}: fast6 {info["model_hash"][:12]}... at factor {factor} is not certified')
    elif info['model_hash'] not in frozenset(allowed_models):
        raise ValueError(f'{NAME}: model {info["model_hash"][:12]}... is not an allowed model here')
    info.update(stage='agent', uncertified=False)
    agent.uncertified = False
    return agent
