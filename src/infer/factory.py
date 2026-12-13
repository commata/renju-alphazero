"""fast8 S400 agents on proxies (plan 3.8), built like ``analysis.tb_v3_fast6_net`` (LEARN-SCALE-1's factory).

Server side: ``load_reference_backend`` loads the real ``RootPolicy`` / ``ValueLeaf`` and checks them with
``analysis.tb_v3_net.check_models`` (paths, architecture, value SHA-256, value head on the H3 trunk); the server's
``hello`` reports the resulting model hashes. Client side: ``make_agent`` runs every engine / runtime check of
``tb_v3_fast6_net._build``, requires the reported value SHA-256 to be in ``allowed``, builds ``MCTSV8Agent`` with the
merged S400 configuration and the proxies, wraps the E4-v2 attack and checks the 400 / 800 budget.

Not a runtime step: the agent's name says fast8 pre-work and it carries no runtime identity or certification.
"""
from __future__ import annotations

NAME = 'TB-V3 S400 / fast6 + fast8 proxies (pre-work, uncertified)'


def load_reference_backend(policy_path: str, value_path: str, device: str):
    """The reference backend over the real models, after ``tb_v3_net.check_models`` (runs in the server process)."""
    from analysis import tb_v3_net
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    from .server import ReferenceBackend

    policy = RootPolicy(policy_path, threads=1)
    leaf = ValueLeaf(value_path, device=device, threads=1, expected_sha256=None)
    models = tb_v3_net.check_models(policy, leaf, policy_path, value_path)
    identity = {'models': models, 'policy_checkpoint': str(policy_path), 'value_checkpoint': str(value_path),
                'value_sha256': leaf.sha256, 'device': device,
                'policy_describe': policy.describe(), 'value_describe': leaf.describe()}
    return ReferenceBackend(policy, leaf, identity)


MODEL_KEYS = ('policy_checkpoint_sha256', 'policy_metadata_sha256', 'value_checkpoint_sha256',
              'value_metadata_sha256')   # analysis.tb_v3_net.model_identity


def _sha_like(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def check_identity(identity: dict, *, expected: dict, allowed: frozenset, device: str,
                   mode: str = 'reference') -> dict:
    """The server's ``hello`` must name exactly the expected models (all four SHA-256), an allowed value model,
    the required value device and mode. ``expected`` comes from the caller's contract records, never the server."""
    from analysis.tb_v3_fast6_net import check_allowed

    if not isinstance(expected, dict) or set(expected) != set(MODEL_KEYS) or not all(
            _sha_like(expected[k]) for k in MODEL_KEYS):
        raise ValueError(f'{NAME}: expected models must give all of {MODEL_KEYS} as SHA-256')
    if expected['value_checkpoint_sha256'] not in allowed:
        raise ValueError(f'{NAME}: the expected value model is not in the allowed set')
    if not isinstance(identity, dict):
        raise ValueError(f'{NAME}: the server sent no identity')
    if identity.get('mode') != mode:
        raise ValueError(f"{NAME}: the server runs mode {identity.get('mode')!r}, wanted {mode!r}")
    if identity.get('device') != device:
        raise ValueError(f"{NAME}: the server's value runs on {identity.get('device')!r}, wanted {device!r}")
    models = identity.get('models')
    if not isinstance(models, dict) or set(models) != set(MODEL_KEYS):
        raise ValueError(f'{NAME}: the server must report exactly {MODEL_KEYS}')
    for key in MODEL_KEYS:
        if models[key] != expected[key]:
            raise ValueError(f'{NAME}: server {key} {str(models[key])[:12]}... is not the expected '
                             f'{expected[key][:12]}...')
    check_allowed(models, allowed)
    if identity.get('value_sha256') != models['value_checkpoint_sha256']:
        raise ValueError(f'{NAME}: the server value SHA-256 and its model check disagree')
    return dict(models)


def check_engine() -> None:
    """``tb_v3_fast6_net._build``'s engine and runtime checks (the model checks happen on the server)."""
    from analysis import tb_v2_runtime, tb_v2_value, tb_v3, tb_v3_fast5, tb_v3_fast6, track_b_guard
    from analysis.tb_v3_fast6_net import check_evidence

    check_evidence()
    tb_v3.check_identity()
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError(f'{NAME}: analysis.tb_v2_value is not the frozen configuration')
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    tb_v3_fast6.check_sources()
    tb_v3_fast6.check_bound(tb_v3_fast6.PARTS)


def build(policy, leaf, seed: int):
    """The S400 agent over any policy / value callables (after the checks; tests call it directly)."""
    from analysis import tb_v3
    from analysis.mcts_v8_agent import MCTSV8Agent
    from analysis.tb_v2_value_e4v2 import E4v2AttackAgent
    from analysis.tb_v3_fast6_net import agent_config, check_budget

    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **agent_config())
    agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    check_budget(agent)
    agent.name = NAME
    return agent


def make_agent(channel, seed: int, *, expected_models: dict, allowed: frozenset, device: str = 'cuda',
               trace: list | None = None):
    """One game's agent: checks, the server's identity, then proxies on ``channel`` (one channel per game).
    ``device`` is the value device the run must use (CUDA for every certification run, plan 6)."""
    from .proxy import PolicyProxy, ValueProxy

    check_engine()
    identity = channel.hello()
    models = check_identity(identity, expected=expected_models, allowed=frozenset(allowed), device=device)
    policy = PolicyProxy(channel, checkpoint=identity['policy_checkpoint'],
                         describe=identity.get('policy_describe'), trace=trace)
    leaf = ValueProxy(channel, checkpoint=identity['value_checkpoint'], sha256=identity['value_sha256'],
                      describe=identity.get('value_describe'), trace=trace)
    agent = build(policy, leaf, seed)
    agent.learn_scale_models = models
    return agent
