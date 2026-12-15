"""TB-V3 S400 on fast5 or fast6 with a wider value head (VALUE-HEAD-1, docs/h7r/v9/VALUE-HEAD-1-draft.md section 4).

``tb_v3_net.ARCHITECTURE`` locks the value head to 1 x 64 and stays untouched (an engine boundary and a LEARN-SCALE-1
source). VALUE-HEAD-1 plays three value models: C5 (1 x 64), and its h8x128 / h16x128 candidates, each a value head on
the frozen H3 trunk. This module builds their S400 agents on both runtimes; which value checkpoints it accepts is
decided by the caller from the contract and its records and passed in, never read here:

    make_recert_agent(runtime, stage, ..., value_sha256)  an R1 pair check, fast5 or fast6 side: stage 'r1' only and
                                                          exactly the one value SHA-256 the contract (C5) or its train
                                                          record (a candidate) names
    make_agent(runtime, ..., passed)                      arenas and R3: only value SHA-256 an R1 pass record holds

Checks before building, on both runtimes (the order of ``tb_v3_fast6_net``): the frozen TB-V3 engine and
configuration, ``track_b_guard.check_runtime_sources()`` and ``tb_v3_fast5.check_sources()``; then fast5: its binding
(``tb_v3_fast5.check_bound``) and no fast6 binding in the process; fast6: the fast6 certification records, its
sources and exactly both parts bound. Models: the paths they were loaded from, the architecture (``ARCHITECTURE``
with only the value head allowed to be one of ``HEADS``), the value leaf SHA-256, H6-2a metadata on the H3 trunk, and
the trunk and policy head tensors of the value checkpoint bit-equal to the H3 policy checkpoint's. Then
``MCTSV8Agent`` with the budget dictionary merged first and the 400 / 800 budget checked after building.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

NAME = 'TB-V3 S400 (VALUE-HEAD-1 wide-head factory)'
RUNTIMES = ('fast5', 'fast6')
RECERT_STAGES = ('r1',)
HEADS = ((1, 64), (8, 128), (16, 128))
SIMULATIONS = (400, 800)
BUDGET = {'simulations': 400, 'tactical_simulations': 800}   # h7c_budget.budget(8)
FROZEN_PREFIXES = ('trunk.', 'policy_head.')
_EVIDENCE: dict = {}
_MODELS: dict = {}
_TRUNK: dict = {}


def check_evidence() -> dict:
    from . import tb_v3_fast6_evidence

    if 'ok' not in _EVIDENCE:
        _EVIDENCE['ok'] = tb_v3_fast6_evidence.check_fast6_evidence()
    return _EVIDENCE['ok']


def check_budget(agent) -> None:
    base = getattr(agent, 'base', agent)
    got = (getattr(base, 'simulations', None), getattr(base, 'tactical_simulations', None))
    if got != SIMULATIONS:
        raise RuntimeError(f'{NAME}: the agent runs {got} simulations, wanted {SIMULATIONS}')


def agent_config() -> dict:
    from . import tb_v2_value

    config = {**tb_v2_value.TB_V2_VALUE, **BUDGET}
    duplicate = set(config) & set(tb_v2_value.ENGINE_OPTIONS)
    if duplicate:
        raise RuntimeError(f'{NAME}: the engine options repeat {sorted(duplicate)}')
    return {**config, **tb_v2_value.ENGINE_OPTIONS}


def loaded(policy_path: str, value_path: str, device: str):
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    if ('p', policy_path) not in _MODELS:
        _MODELS[('p', policy_path)] = RootPolicy(policy_path, threads=1)
    if ('v', value_path, device) not in _MODELS:
        _MODELS[('v', value_path, device)] = ValueLeaf(value_path, device=device, threads=1, expected_sha256=None)
    return _MODELS[('p', policy_path)], _MODELS[('v', value_path, device)]


def check_architecture(config: dict, what: str) -> tuple[int, int]:
    """``tb_v3_net.ARCHITECTURE`` except the value head, which must be one of ``HEADS``; the head."""
    from . import tb_v3_net

    head = (config.get('value_channels'), config.get('value_hidden'))
    rest = {k: v for k, v in config.items() if k not in ('value_channels', 'value_hidden')}
    want = {k: v for k, v in tb_v3_net.ARCHITECTURE.items() if k not in ('value_channels', 'value_hidden')}
    if rest != want or head not in HEADS:
        raise ValueError(f'{NAME}: the {what} network is not an allowed architecture: {config}')
    return head


def check_trunk(policy_model, value_model, key) -> None:
    """The value checkpoint's trunk and policy head are the H3 policy checkpoint's, tensor for tensor: the same names,
    dtypes, shapes and bytes (once per pair of loaded models in a process)."""
    import torch

    if _TRUNK.get(key):
        return
    p, v = policy_model.state_dict(), value_model.state_dict()
    keys = sorted(k for k in p if k.startswith(FROZEN_PREFIXES))
    vkeys = sorted(k for k in v if k.startswith(FROZEN_PREFIXES))
    if not keys or keys != vkeys:
        raise ValueError(f'{NAME}: the value network has other trunk / policy-head tensors than H3')
    for k in keys:
        if p[k].dtype != v[k].dtype or p[k].shape != v[k].shape or not torch.equal(raw_bytes(p[k]), raw_bytes(v[k])):
            raise ValueError(f'{NAME}: {k} of the value network is not the H3 tensor (dtype, shape and bytes)')
    _TRUNK[key] = True


def raw_bytes(t):
    """The tensor's bytes (row-major, on the CPU) as uint8, so the trunk compare is bit for bit: +0.0 and -0.0
    differ, as do NaN payloads; integer buffers and 0-d tensors work too."""
    import torch

    return t.detach().cpu().reshape(-1).contiguous().view(torch.uint8)


def check_models(policy, leaf, policy_checkpoint, value_checkpoint) -> dict:
    """``tb_v3_net.check_models`` with the value head allowed to be one of ``HEADS`` and the trunk compared with H3's
    tensors; the four SHA-256 plus the value head."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    from . import tb_v3, tb_v3_net

    if policy_checkpoint is None or value_checkpoint is None:
        raise ValueError(f'{NAME} needs both checkpoint paths to record its models')
    if not isinstance(policy, RootPolicy) or not isinstance(leaf, ValueLeaf):
        raise TypeError(f'{NAME} needs a RootPolicy and a ValueLeaf, got {type(policy).__name__} and '
                        f'{type(leaf).__name__}')
    for model, path, what in ((policy, policy_checkpoint, 'policy'), (leaf, value_checkpoint, 'value')):
        if Path(model.checkpoint).resolve() != Path(path).resolve():
            raise ValueError(f'the {what} was not loaded from {path} (it reports {model.checkpoint})')
    if asdict(policy.model.config) != tb_v3_net.ARCHITECTURE:
        raise ValueError(f'{NAME}: the policy network is not the frozen architecture')
    head = check_architecture(asdict(leaf.model.config), 'value')
    identity = tb_v3_net.model_identity(policy_checkpoint, value_checkpoint)
    if identity['policy_checkpoint_sha256'] != tb_v3.MODELS['policy_checkpoint_sha256']:
        raise ValueError(f'{NAME}: the policy is not H3')
    if leaf.sha256 != identity['value_checkpoint_sha256']:
        raise ValueError(f'the value leaf reports {leaf.sha256[:12]}..., the file is '
                         f"{identity['value_checkpoint_sha256'][:12]}...")
    meta = leaf.meta
    if (meta.get('trunk_frozen') is not True or meta.get('policy_head_frozen') is not True
            or meta.get('parent_h3_checkpoint_sha256') != tb_v3.MODELS['policy_checkpoint_sha256']):
        raise ValueError(f'{value_checkpoint}: not a value head trained on the frozen H3 trunk')
    check_trunk(policy.model, leaf.model, (str(policy_checkpoint), identity['value_checkpoint_sha256']))
    return {**identity, 'value_head': list(head)}


def check_allowed_set(allowed: frozenset) -> None:
    if not allowed or any(not isinstance(s, str) or len(s) != 64 for s in allowed):
        raise ValueError(f'{NAME}: no allowed value checkpoint SHA-256 given')


def check_allowed(models: dict, allowed: frozenset) -> None:
    check_allowed_set(allowed)
    if models.get('value_checkpoint_sha256') not in allowed:
        raise ValueError(f"{NAME}: value {str(models.get('value_checkpoint_sha256'))[:12]}... is not an allowed "
                         'model here')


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


def _build(runtime: str, policy_path: str, value_path: str, seed: int, device: str, allowed: frozenset):
    from . import tb_v3
    from .mcts_v8_agent import MCTSV8Agent
    from .tb_v2_value_e4v2 import E4v2AttackAgent

    check_allowed_set(allowed)
    check_runtime(runtime)
    policy, leaf = loaded(policy_path, value_path, device)
    models = check_models(policy, leaf, policy_path, value_path)
    check_allowed(models, allowed)
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **agent_config())
    agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    check_budget(agent)
    agent.name = f'{NAME} [{runtime}]'
    agent.value_head_models = models
    agent.value_head_runtime = runtime
    return agent


def make_recert_agent(runtime: str, stage: str, policy_path: str, value_path: str, seed: int, device: str, *,
                      value_sha256: str):
    """One side of an R1 pair check: only ``value_sha256`` (the contract's C5 or the train record's candidate)."""
    if stage not in RECERT_STAGES:
        raise ValueError(f'{NAME}: the re-certification entry point is for {RECERT_STAGES} only, not {stage!r}')
    return _build(runtime, policy_path, value_path, seed, device, frozenset([value_sha256]))


def make_agent(runtime: str, policy_path: str, value_path: str, seed: int, device: str, *, passed: frozenset):
    """Arenas and R3: only value checkpoints an R1 pass record holds."""
    return _build(runtime, policy_path, value_path, seed, device, frozenset(passed))
