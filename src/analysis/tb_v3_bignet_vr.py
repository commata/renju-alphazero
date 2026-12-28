"""TB-V3 with the big network at S400 on fast5 or fast7g for BIGNET-VR-1 (docs/h7r/v9/BIGNET-VR-1-draft.md section 4).

The BIGNET-B4-1 factory ``analysis.tb_v3_bignet_b4`` stays as it is (its contract pins its SHA-256). This module
imports its model loading, role table, runtime checks, runtime hash and certification key, and adds only what
BIGNET-VR-1 needs:

- two roles: ``champion`` (N3 policy + B1 b value: B4's champion rules) and ``vw`` (N3 policy + the BIGNET-DIAG-1 VW
  value head: B4's ``v`` rules, a value warm-started from B1 b on the frozen N3 trunk). The B4 factory accepts only
  its own roles, so ``vw`` is passed to it as ``v``; the agent records ``vw``;
- its own gate table (the B4 ``GATE`` has none of this contract's stages) and certification rule: champion B on
  fast7g carries the BIGNET-B4-1 g7 key, VW on fast7g its key from this contract's r1, fast5 needs no key.

Only S400 (factor 8), fast5 and fast7g (fast6 is not used). Never canonical: the web, the benchmarks and
``analysis.canonical`` keep TB-V3 with H3 / H6 v3; only ``bignet_vr`` tools may use it (AGENTS.md section 1). Which
models a stage may load is decided by the caller from the contract and its records (``expected``: the four SHA-256;
``lineage``: the N3 policy path and SHA-256 and the B1 b value SHA-256) and which keys are certified from the
committed records (``certified``).

    make_agent(stage, role, runtime, ...)   only the (stage, role, runtime) rows of ``GATE``; the role's model rules;
                                            in ``CERT_STAGES`` a fast7g agent needs its key in ``certified`` (else
                                            refused); in r1 (the runtime under test) it is marked ``uncertified``
"""
from __future__ import annotations

from . import tb_v3_bignet as bn
from . import tb_v3_bignet_b4 as b4f

NAME = 'TB-V3 (BIGNET-VR-1 value recipe arena factory)'
CANONICAL = False
RUNTIMES = ('fast5', 'fast7g')
FACTOR = b4f.FACTOR
MODEL_KEYS = b4f.MODEL_KEYS
ROLES = ('champion', 'vw')
B4_ROLE = {'champion': 'champion', 'vw': 'v'}     # the B4 role table's row each role is checked against
POLICY_ARCH = b4f.POLICY_ARCH
VALUE_HEAD = b4f.VALUE_HEAD
LINEAGE_KEYS = b4f.LINEAGE_KEYS
GATE = {   # stage -> role -> allowed runtimes (draft section 4 table, all S400)
    'prepare': {'champion': ('fast7g',)},
    'g0': {'champion': ('fast7g',)},
    'r1': {'vw': RUNTIMES},
    'arena': {'champion': RUNTIMES, 'vw': RUNTIMES},
}
CERT_STAGES = ('prepare', 'g0', 'arena')   # a fast7g agent needs its key in ``certified``


def budget() -> dict:
    return b4f.budget()


def check_gate(stage: str, role: str, runtime: str) -> None:
    rows = GATE.get(stage)
    if rows is None:
        raise ValueError(f'{NAME}: stage {stage!r} is not one of {tuple(GATE)}')
    if role not in rows:
        raise ValueError(f'{NAME}: role {role!r} is not allowed in stage {stage!r}')
    if runtime not in rows[role]:
        raise ValueError(f'{NAME}: {role} on {runtime} is not allowed in stage {stage!r}')


def check_runtime(runtime: str) -> None:
    if runtime not in RUNTIMES:
        raise ValueError(f'{NAME}: runtime {runtime!r} is not one of {RUNTIMES}')
    b4f.check_runtime(runtime)


def runtime_hash(runtime: str, device: str) -> str:
    if runtime not in RUNTIMES:
        raise ValueError(f'{NAME}: runtime {runtime!r} is not one of {RUNTIMES}')
    return b4f.runtime_hash(runtime, device)


def cert_key(identity: dict, runtime: str, rhash: str) -> str:
    """The B2 / B4 key (the four model SHA-256, the runtime, its hash, factor 8): BIGNET-B4-1 g7's key of champion B
    on fast7g is a key of this factory too when today's fast7g runtime hash is the one g7 recorded."""
    return b4f.cert_key(identity, runtime, rhash)


def install(runtime: str) -> None:
    """Put a fresh worker process on ``runtime`` (one runtime per process)."""
    if runtime not in RUNTIMES:
        raise ValueError(f'{NAME}: runtime {runtime!r} is not one of {RUNTIMES}')
    b4f.install(runtime)


def check_models(role: str, policy, leaf, policy_path: str, value_path: str, lineage: dict) -> dict:
    """The B4 role table's row of ``role`` (``vw`` checked as B4's ``v``)."""
    if role not in ROLES:
        raise ValueError(f'{NAME}: role {role!r} is not one of {ROLES}')
    return b4f.check_models(B4_ROLE[role], policy, leaf, policy_path, value_path, lineage)


def _build(role: str, runtime: str, policy_path: str, value_path: str, seed: int, device: str, expected: dict,
           lineage: dict):
    if role not in ROLES:
        raise ValueError(f'{NAME}: role {role!r} is not one of {ROLES}')
    check_runtime(runtime)
    return b4f._build(B4_ROLE[role], runtime, policy_path, value_path, seed, device, expected, lineage)


def make_agent(stage: str, role: str, runtime: str, policy_path: str, value_path: str, seed: int, device: str, *,
               expected: dict, lineage: dict, certified: frozenset = frozenset()):
    """A BIGNET-VR-1 agent for one row of ``GATE`` with exactly the ``expected`` models (draft section 4)."""
    check_gate(stage, role, runtime)
    agent, models = _build(role, runtime, policy_path, value_path, seed, device, expected, lineage)
    rhash = runtime_hash(runtime, device)
    key = cert_key(models, runtime, rhash)
    certified_here = key in frozenset(certified)
    if stage in CERT_STAGES and runtime != 'fast5' and not certified_here:
        raise ValueError(f'{NAME}: {role} on {runtime} is not certified (stage {stage})')
    uncertified = runtime != 'fast5' and not certified_here
    agent.name = f"{NAME} [{role} {runtime} S{budget()['simulations']}]"
    agent.bignet = {'runtime': runtime, 'runtime_hash': rhash, 'factor': FACTOR, 'budget': bn.agent_budget(agent),
                    'models': models, 'model_hash': bn.model_hash({k: models[k] for k in MODEL_KEYS}),
                    'cert_key': key, 'canonical': CANONICAL, 'stage': stage, 'role': role,
                    'uncertified': uncertified}
    agent.uncertified = uncertified
    return agent


def side_info(agent) -> dict:
    """What a game row records for one side, read from the built agent."""
    return b4f.side_info(agent)


def clear_value_caches() -> int:
    """Empty the position cache of every value leaf loaded (the models live in the B4 factory's table)."""
    return b4f.clear_value_caches()


def release_models() -> None:
    """Drop every loaded model (the parent's checks load N3, B1 b and VW before a worker loads its own)."""
    b4f.clear_value_caches()
    b4f._MODELS.clear()
    b4f._N3.clear()
