"""TB-V3 with the big network or H3 + C5 at S400-S1800 for the BIGNET-B3-1 arena (docs/h7r/v9/BIGNET-B3-1-draft.md 2.3).

The BIGNET-B2-1 factory ``analysis.tb_v3_bignet`` stays as it is: the B2 contract pins its SHA-256, so editing it would
leave the finished B2 records unverifiable. This module imports its model loading, model and pair checks, runtime
checks, runtime hash and certification key unchanged and only widens the budget table (factor 8 / 24 / 28 / 32 / 36,
S400-S1800). The agent is the same as B2's (``MCTSV8Agent`` with the frozen TB-V2-Value configuration and engine
options at k times its budget, wrapped in ``E4v2AttackAgent`` with ``tb_v3.ATTACK``), so the certification key of a
B2 R1 pass (the big network, fast6, k = 8) is a key of this factory too.

Never canonical: the web, the benchmarks and ``analysis.canonical`` keep TB-V3 with H3 / H6 v3; only ``bignet_b3``
tools may use it (AGENTS.md section 1). Which models a stage may load is decided by the caller from the contract
(``expected``, the four SHA-256) and which fast6 keys are certified from the committed records (``certified``).

    make_agent(stage, pair, runtime, factor, ...)   only the (stage, pair, runtime, factor) rows of ``GATE``; the pair's
                                                    policy architecture and value head checked; in an arena stage a
                                                    fast6 agent needs its key in ``certified`` (else refused); in the
                                                    other stages it is marked ``uncertified`` (timing or gate only)
"""
from __future__ import annotations

from . import tb_v3_bignet as bn

NAME = 'TB-V3 (BIGNET-B3-1 big-network factory)'
CANONICAL = False
RUNTIMES = bn.RUNTIMES
BASE = bn.BASE
FACTORS = (8, 24, 28, 32, 36)
H_FACTORS = (24, 28, 32, 36)
MODEL_KEYS = bn.MODEL_KEYS
PAIRS = {'big': {'policy_arch': [128, 10], 'value_head': [8, 128]},      # N3 + B1 b
         'h3c5': {'policy_arch': [64, 4], 'value_head': [1, 64]}}        # H3 + C5
GATE = {   # stage -> pair -> runtime -> allowed factors (draft 2.3 table)
    'prepare': {'big': {'fast6': (8,)}},
    'g0': {'big': {'fast6': (8,)}, 'h3c5': {'fast6': (8,)}},
    'calibrate': {'big': {'fast6': (8,)}, 'h3c5': {'fast6': H_FACTORS}},
    'r1': {'h3c5': {'fast5': H_FACTORS, 'fast6': H_FACTORS}},
    'arena-s': {'big': {'fast5': (8,), 'fast6': (8,)}, 'h3c5': {'fast5': (8,), 'fast6': (8,)}},
    'arena-t': {'big': {'fast5': (8,), 'fast6': (8,)}, 'h3c5': {'fast5': H_FACTORS, 'fast6': H_FACTORS}},
}
ARENA_STAGES = ('arena-s', 'arena-t')


def budget(factor: int) -> dict:
    if factor not in FACTORS:
        raise ValueError(f'{NAME}: budget factor {factor!r} is not one of {FACTORS}')
    return {k: v * factor for k, v in BASE.items()}


def agent_config(factor: int) -> dict:
    """``{**TB_V2_VALUE, **budget(k)}`` then the engine options, as ``tb_v3_bignet.agent_config`` (one merged dict)."""
    from . import tb_v2_value

    if {k: tb_v2_value.TB_V2_VALUE.get(k) for k in BASE} != BASE:
        raise RuntimeError(f'{NAME}: TB-V2-Value no longer runs {BASE}')
    config = {**tb_v2_value.TB_V2_VALUE, **budget(factor)}
    duplicate = set(config) & set(tb_v2_value.ENGINE_OPTIONS)
    if duplicate:
        raise RuntimeError(f'{NAME}: the engine options repeat {sorted(duplicate)}')
    return {**config, **tb_v2_value.ENGINE_OPTIONS}


def check_budget(agent, factor: int) -> None:
    want = [budget(factor)['simulations'], budget(factor)['tactical_simulations']]
    got = bn.agent_budget(agent)
    if got != want:
        raise RuntimeError(f'{NAME}: the agent runs {got} simulations, wanted {want}')


def check_gate(stage: str, pair: str, runtime: str, factor: int) -> None:
    rows = GATE.get(stage)
    if rows is None:
        raise ValueError(f'{NAME}: stage {stage!r} is not one of {tuple(GATE)}')
    if pair not in rows:
        raise ValueError(f'{NAME}: pair {pair!r} is not allowed in stage {stage!r}')
    if factor not in rows[pair].get(runtime, ()):
        raise ValueError(f'{NAME}: {pair} on {runtime} with factor {factor} is not allowed in stage {stage!r}')


def check_pair(pair: str, models: dict) -> None:
    want = PAIRS[pair]
    got = {'policy_arch': list(models['policy_arch']), 'value_head': list(models['value_head'])}
    if got != want:
        raise ValueError(f'{NAME}: pair {pair} needs {want}, the models are {got}')


def side_info(agent) -> dict:
    """What a game row records for one side, read from the built agent (draft 4.5)."""
    info = agent.bignet
    return {'models': {k: info['models'][k] for k in MODEL_KEYS}, 'budget': list(info['budget']),
            'runtime': info['runtime'], 'runtime_hash': info['runtime_hash'], 'factor': info['factor'],
            'cert_key': info['cert_key'], 'model_hash': info['model_hash']}


def _build(pair: str, runtime: str, factor: int, policy_path: str, value_path: str, seed: int, device: str,
           expected: dict):
    """The agent (B2's construction at this budget) and its checked models: the pair's architecture and value head,
    the four expected SHA-256 and the budget the built agent runs."""
    from . import tb_v3
    from .mcts_v8_agent import MCTSV8Agent
    from .tb_v2_value_e4v2 import E4v2AttackAgent

    config = agent_config(factor)
    bn.check_runtime(runtime)
    policy, leaf = bn.loaded(policy_path, value_path, device)
    models = bn.check_models(policy, leaf, policy_path, value_path)
    check_pair(pair, models)
    bn.check_expected(models, expected)
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **config)
    agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    check_budget(agent, factor)
    return agent, models


def make_agent(stage: str, pair: str, runtime: str, factor: int, policy_path: str, value_path: str, seed: int,
               device: str, *, expected: dict, certified: frozenset = frozenset()):
    """A BIGNET-B3-1 agent for one row of ``GATE`` with exactly the ``expected`` models (draft 2.3)."""
    check_gate(stage, pair, runtime, factor)
    agent, models = _build(pair, runtime, factor, policy_path, value_path, seed, device, expected)
    rhash = bn.runtime_hash(runtime, device)
    key = bn.cert_key(models, runtime, rhash, factor)
    certified_here = key in frozenset(certified)
    if stage in ARENA_STAGES and runtime == 'fast6' and not certified_here:
        raise ValueError(f'{NAME}: {pair} on fast6 at factor {factor} is not certified (stage {stage})')
    uncertified = runtime == 'fast6' and not certified_here
    agent.name = f"{NAME} [{pair} {runtime} S{budget(factor)['simulations']}]"
    agent.bignet = {'runtime': runtime, 'runtime_hash': rhash, 'factor': factor, 'budget': bn.agent_budget(agent),
                    'models': models, 'model_hash': bn.model_hash({k: models[k] for k in MODEL_KEYS}),
                    'cert_key': key, 'canonical': CANONICAL, 'stage': stage, 'pair': pair,
                    'uncertified': uncertified}
    agent.uncertified = uncertified
    return agent
