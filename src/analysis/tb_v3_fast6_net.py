"""TB-V3 S400 on fast6 with a candidate value model (LEARN-SCALE-1, docs/h7r/v9/LEARN-SCALE-1-draft.md section 5.4).

fast6 is certified with the canonical models only (``analysis.tb_v3_fast6_evidence``). LEARN-SCALE-1 runs it with
H3 + C5 and with its trained value candidates, each re-certified inside the contract (R1 / R2: fast5 and fast6 play
the G2 game set and every game must be equal). This module builds the agent; which value checkpoints it accepts is
decided by the caller from the contract's records and passed in, never read here:

    make_recert_agent(stage, ...)   the fast6 side of an R1 / R2 pair check only: stage 'r1' or 'r2' and exactly the
                                    one value SHA-256 the contract (r1: C5) or its train record (r2) names
    make_agent(...)                 every other use (self-play, arenas, R3): the value SHA-256 must be in the set of
                                    models an R1 / R2 pass record holds

Both run the same checks before building (draft section 5.4): the fast6 certification records, the frozen TB-V3
engine and configuration, the fast5 and fast6 sources with exactly both fast6 parts bound, the models (paths,
architecture, value leaf SHA-256, a value head on the H3 trunk), then ``MCTSV8Agent`` with the budget dictionary
merged first (``{**TB_V2_VALUE, **budget(8)}``: unpacking the two separately repeats ``simulations``) and the agent's
400 / 800 budget checked. The configuration is ``scripts/fast6_g2.make_fast6_budget_agent``'s (not imported: a
script, and without the allowed-model rule). fast5 never runs in a process that holds a fast6 binding; the caller
installs fast6 (``tb_v3_fast6.install``) in its own worker processes.
"""
from __future__ import annotations

NAME = 'TB-V3 S400 / fast6 (LEARN-SCALE-1 candidate factory)'
FACTOR = 8
SIMULATIONS = (400, 800)
RECERT_STAGES = ('r1', 'r2')
BUDGET = {'simulations': 50 * FACTOR, 'tactical_simulations': 100 * FACTOR}  # h7c_budget.budget(8)
_EVIDENCE: dict = {}
_MODELS: dict = {}


def check_evidence() -> dict:
    """``check_fast6_evidence`` once per process (it reads the committed records and git blobs)."""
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
    """The keyword arguments of ``MCTSV8Agent`` besides seed and models: one merged dictionary."""
    from . import tb_v2_value

    config = {**tb_v2_value.TB_V2_VALUE, **BUDGET}
    duplicate = set(config) & set(tb_v2_value.ENGINE_OPTIONS)
    if duplicate:
        raise RuntimeError(f'{NAME}: the engine options repeat {sorted(duplicate)}')
    return {**config, **tb_v2_value.ENGINE_OPTIONS}


def loaded(policy_path: str, value_path: str, device: str):
    """The models, loaded once per process (``h7c_arena._loaded``'s way)."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    if ('p', policy_path) not in _MODELS:
        _MODELS[('p', policy_path)] = RootPolicy(policy_path, threads=1)
    if ('v', value_path, device) not in _MODELS:
        _MODELS[('v', value_path, device)] = ValueLeaf(value_path, device=device, threads=1, expected_sha256=None)
    return _MODELS[('p', policy_path)], _MODELS[('v', value_path, device)]


def check_allowed_set(allowed: frozenset) -> None:
    if not allowed or any(not isinstance(s, str) or len(s) != 64 for s in allowed):
        raise ValueError(f'{NAME}: no allowed value checkpoint SHA-256 given')


def check_allowed(models: dict, allowed: frozenset) -> None:
    """The value checkpoint of ``models`` must be one of ``allowed`` (a non-empty set of SHA-256)."""
    check_allowed_set(allowed)
    if models.get('value_checkpoint_sha256') not in allowed:
        raise ValueError(f"{NAME}: value {str(models.get('value_checkpoint_sha256'))[:12]}... is not an allowed "
                         'model here')


def _build(policy_path: str, value_path: str, seed: int, device: str, allowed: frozenset):
    from . import tb_v2_runtime, tb_v2_value, tb_v3, tb_v3_fast5, tb_v3_fast6, tb_v3_net, track_b_guard
    from .mcts_v8_agent import MCTSV8Agent
    from .tb_v2_value_e4v2 import E4v2AttackAgent

    check_allowed_set(allowed)
    check_evidence()
    tb_v3.check_identity()
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError(f'{NAME}: analysis.tb_v2_value is not the frozen configuration')
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    tb_v3_fast6.check_sources()
    tb_v3_fast6.check_bound(tb_v3_fast6.PARTS)
    policy, leaf = loaded(policy_path, value_path, device)
    models = tb_v3_net.check_models(policy, leaf, policy_path, value_path)
    check_allowed(models, allowed)
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **agent_config())
    agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    check_budget(agent)
    agent.name = NAME
    agent.learn_scale_models = models
    return agent


def make_recert_agent(stage: str, policy_path: str, value_path: str, seed: int, device: str, *, value_sha256: str):
    """The fast6 side of an R1 / R2 pair check: only ``value_sha256`` (C5 for r1, the train record's candidate for
    r2), never a model from a pass record."""
    if stage not in RECERT_STAGES:
        raise ValueError(f'{NAME}: the re-certification entry point is for {RECERT_STAGES} only, not {stage!r}')
    return _build(policy_path, value_path, seed, device, frozenset([value_sha256]))


def make_agent(policy_path: str, value_path: str, seed: int, device: str, *, passed: frozenset):
    """Self-play, arenas and R3: only value checkpoints an R1 / R2 pass record holds."""
    return _build(policy_path, value_path, seed, device, frozenset(passed))
