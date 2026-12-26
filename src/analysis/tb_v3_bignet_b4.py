"""TB-V3 with the big network at S400 on fast5, fast6 or fast7g for BIGNET-B4-1 (docs/h7r/v9/BIGNET-B4-1-draft.md 6.1).

The BIGNET-B2-1 and BIGNET-B3-1 factories and ``tb_v3_fast7g.make_agent`` stay as they are (their contracts and
evidence pin their SHA-256). This module imports B2's model loading helpers, trunk check, runtime check, runtime hash
and certification key, and adds what B4 needs:

- three roles: ``champion`` (N3 policy + B1 b value), ``v`` (N3 policy + a value head trained in this contract from
  B1 b) and ``pv`` (a policy fine-tuned from N3 in this contract + V's value, or B1 b's when V has no candidate);
- the fast7g runtime: a ``rt30.value_graph.GraphValueLeaf`` of the value checkpoint (its SHA-256 passed as
  ``expected_sha256``), the engine from ``tb_v3_fast7.build_s400_agent``, the fast6 and fast7g records checked once
  per process, ``tb_v3_fast7.check_sources`` / ``check_bound('native')``, ``tb_v3_fast7g.check_sources`` /
  ``check_leaf(leaf, shadow_allowed=False)`` for every agent, and the runtime hash ``tb_v3_fast7g.runtime_hash``;
- fast5 and fast6 processes also refuse a fast7 binding (``rt30.fast7.frozen_bindings``);
- ``clear_value_caches()``: empties the position cache of every value leaf this module loaded (draft 8.1 item 1; the
  cache only remembers evaluations, so the moves must not change, which g0 and R3 check).

Only S400 (factor 8). Never canonical: the web, the benchmarks and ``analysis.canonical`` keep TB-V3 with H3 / H6 v3;
only ``bignet_b4`` tools may use it (AGENTS.md section 1). Which models a stage may load is decided by the caller from
the contract and its records (``expected``: the four SHA-256; ``lineage``: the N3 policy path and SHA-256 and the
B1 b value SHA-256) and which keys are certified from the committed records (``certified``).

    make_agent(stage, role, runtime, ...)   only the (stage, role, runtime) rows of ``GATE``; the role's model rules;
                                            in ``CERT_STAGES`` a fast6 / fast7g agent needs its key in ``certified``
                                            (else refused); in g7 / r1 (the runtime under test) it is marked
                                            ``uncertified``
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from . import tb_v3_bignet as bn

NAME = 'TB-V3 (BIGNET-B4-1 big-network self-play factory)'
CANONICAL = False
RUNTIMES = ('fast5', 'fast6', 'fast7g')
FACTOR = 8
BASE = bn.BASE
MODEL_KEYS = bn.MODEL_KEYS
ROLES = ('champion', 'v', 'pv')
POLICY_ARCH = [128, 10]          # BIGNET-B0-1 N3
VALUE_HEAD = [8, 128]            # BIGNET-B1-1 b
LINEAGE_KEYS = ('n3_policy', 'n3_policy_checkpoint_sha256', 'b1b_value_checkpoint_sha256')
GATE = {   # stage -> role -> allowed runtimes (draft 6.1 table, all S400)
    'prepare': {'champion': ('fast6',)},
    'g0': {'champion': ('fast6',)},
    'g7': {'champion': ('fast7g',)},
    'selfplay': {'champion': ('fast6', 'fast7g')},
    'r1': {'v': RUNTIMES, 'pv': RUNTIMES},
    'arena': {'champion': RUNTIMES, 'v': RUNTIMES, 'pv': RUNTIMES},
}
CERT_STAGES = ('prepare', 'g0', 'selfplay', 'arena')   # a fast6 / fast7g agent needs its key in ``certified``
_MODELS: dict = {}
_FAST7G: dict = {}
_N3: dict = {}


# --- budget ----------------------------------------------------------------------------------------------------------
def budget() -> dict:
    return bn.budget(FACTOR)


def check_budget(agent) -> None:
    want = [budget()['simulations'], budget()['tactical_simulations']]
    got = bn.agent_budget(agent)
    if got != want:
        raise RuntimeError(f'{NAME}: the agent runs {got} simulations, wanted {want}')


def check_gate(stage: str, role: str, runtime: str) -> None:
    rows = GATE.get(stage)
    if rows is None:
        raise ValueError(f'{NAME}: stage {stage!r} is not one of {tuple(GATE)}')
    if role not in rows:
        raise ValueError(f'{NAME}: role {role!r} is not allowed in stage {stage!r}')
    if runtime not in rows[role]:
        raise ValueError(f'{NAME}: {role} on {runtime} is not allowed in stage {stage!r}')


# --- models ----------------------------------------------------------------------------------------------------------
def loaded(policy_path: str, value_path: str, device: str, runtime: str, value_sha256: str):
    """The policy and the value leaf, once per process (a ``GraphValueLeaf`` on fast7g, a ``ValueLeaf`` otherwise)."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    policy_path, value_path = str(policy_path), str(value_path)
    if ('p', policy_path) not in _MODELS:
        _MODELS[('p', policy_path)] = RootPolicy(policy_path, threads=1)
    graph = runtime == 'fast7g'
    key = ('v', value_path, device, graph)
    if key not in _MODELS:
        if graph:
            from rt30.value_graph import GraphValueLeaf

            _MODELS[key] = GraphValueLeaf(value_path, device=device, threads=1, expected_sha256=value_sha256)
        else:
            _MODELS[key] = ValueLeaf(value_path, device=device, threads=1, expected_sha256=value_sha256)
    return _MODELS[('p', policy_path)], _MODELS[key]


def n3_policy(path: str):
    """The N3 policy whose trunk every B4 value network must carry (loaded once per process)."""
    from hybrid.h4_policy import RootPolicy

    path = str(path)
    if ('p', path) not in _MODELS:
        _MODELS[('p', path)] = RootPolicy(path, threads=1)
    return _MODELS[('p', path)]


def clear_value_caches() -> int:
    """Empty the position cache of every value leaf loaded here; the number of entries dropped (draft 8.1 item 1)."""
    from hybrid.h6_value_leaf import ValueLeaf

    dropped = 0
    for model in _MODELS.values():
        if isinstance(model, ValueLeaf):
            dropped += len(model._cache)
            model._cache.clear()
    return dropped


def check_lineage(lineage: dict) -> dict:
    if not isinstance(lineage, dict) or set(lineage) != set(LINEAGE_KEYS):
        raise ValueError(f'{NAME}: the lineage needs exactly {LINEAGE_KEYS}')
    return lineage


def check_models(role: str, policy, leaf, policy_path: str, value_path: str, lineage: dict) -> dict:
    """Draft 6.1 role table. Every role: a ``RootPolicy`` 128 x 10 and an H6-2a ``ValueLeaf`` with an 8 x 128 head
    loaded from exactly these paths, the same network shape outside the value head, the value trained on a frozen
    trunk and policy head whose parent is N3 and whose trunk and policy head are N3's tensor for tensor. ``champion``
    and ``v``: the policy is N3 itself; ``v``: the value's warm-start parent is B1 b; ``pv``: the policy is a
    policy-only fine-tune whose parent and teacher are N3 (its own trunk may differ from N3's)."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    if role not in ROLES:
        raise ValueError(f'{NAME}: role {role!r} is not one of {ROLES}')
    check_lineage(lineage)
    n3 = lineage['n3_policy_checkpoint_sha256']
    if not isinstance(policy, RootPolicy) or not isinstance(leaf, ValueLeaf):
        raise TypeError(f'{NAME} needs a RootPolicy and a ValueLeaf, got {type(policy).__name__} and '
                        f'{type(leaf).__name__}')
    for model, path, what in ((policy, policy_path, 'policy'), (leaf, value_path, 'value')):
        if Path(model.checkpoint).resolve() != Path(path).resolve():
            raise ValueError(f'the {what} was not loaded from {path} (it reports {model.checkpoint})')
    pc, vc = asdict(policy.model.config), asdict(leaf.model.config)
    arch = [pc.get('channels'), pc.get('blocks')]
    head = [vc.get('value_channels'), vc.get('value_hidden')]
    if arch != POLICY_ARCH or head != VALUE_HEAD:
        raise ValueError(f'{NAME}: policy {arch} / value head {head}, wanted {POLICY_ARCH} / {VALUE_HEAD}')
    bad = [k for k in bn.PAIR_KEYS if pc.get(k) != vc.get(k)]
    if bad:
        raise ValueError(f'{NAME}: the policy and value networks differ in {bad}')
    identity = bn.model_identity(policy_path, value_path)
    if leaf.sha256 != identity['value_checkpoint_sha256']:
        raise ValueError(f'the value leaf reports {leaf.sha256[:12]}..., the file is '
                         f"{identity['value_checkpoint_sha256'][:12]}...")
    meta = leaf.meta
    if meta.get('trunk_frozen') is not True or meta.get('policy_head_frozen') is not True:
        raise ValueError(f'{value_path}: not a value head trained on a frozen trunk and policy head')
    if meta.get('parent_h3_checkpoint_sha256') != n3:
        raise ValueError(f'{value_path}: its trunk parent is {str(meta.get("parent_h3_checkpoint_sha256"))[:12]}..., '
                         f'not N3 {n3[:12]}...')
    if role in ('champion', 'v'):
        if identity['policy_checkpoint_sha256'] != n3:
            raise ValueError(f'{NAME}: the {role} policy is not N3')
        trunk_model = policy.model
    else:
        pmeta = policy.meta
        if pmeta.get('parent_checkpoint_sha256') != n3 or pmeta.get('teacher_checkpoint_sha256') != n3:
            raise ValueError(f'{policy_path}: the PV policy needs parent and teacher N3')
        trunk_model = n3_policy(lineage['n3_policy']).model
        if _N3.get(str(lineage['n3_policy'])) != n3:
            _N3[str(lineage['n3_policy'])] = bn.model_identity(lineage['n3_policy'], value_path)[
                'policy_checkpoint_sha256']
        if _N3[str(lineage['n3_policy'])] != n3:
            raise ValueError(f"{NAME}: {lineage['n3_policy']} is not N3")
    if role == 'champion' and identity['value_checkpoint_sha256'] != lineage['b1b_value_checkpoint_sha256']:
        raise ValueError(f'{NAME}: the champion value is not B1 b')
    if role == 'v' and meta.get('parent_value_checkpoint_sha256') != lineage['b1b_value_checkpoint_sha256']:
        raise ValueError(f'{value_path}: the V value was not warm-started from B1 b')
    if role == 'pv' and lineage['b1b_value_checkpoint_sha256'] not in (
            identity['value_checkpoint_sha256'], meta.get('parent_value_checkpoint_sha256')):
        raise ValueError(f'{value_path}: the PV value is neither B1 b nor warm-started from it')
    bn.check_trunk(trunk_model, leaf.model, (str(lineage['n3_policy']), identity['value_checkpoint_sha256']))
    return {**identity, 'policy_arch': arch, 'value_head': head}


# --- runtime ---------------------------------------------------------------------------------------------------------
def check_fast7g_records() -> None:
    """fast6 and fast7g certified and fast7g adopted by their committed records, once per process and runtime."""
    from . import tb_v3_fast7_evidence, tb_v3_fast7g

    key = tb_v3_fast7g.runtime_hash('cuda')
    if not _FAST7G.get(key):
        bn.check_evidence()
        tb_v3_fast7_evidence.check_fast7g_evidence()
        tb_v3_fast7_evidence.check_fast7g_adoption()
        _FAST7G[key] = True


def check_runtime(runtime: str) -> None:
    """B2's checks for fast5 / fast6 plus no fast7 binding; fast7g: the engine, the configuration, the runtime
    sources, fast5 / fast6 / fast7 / fast7g sources, all fast7 parts bound and the records (draft 6.1 items 2-3)."""
    from rt30 import fast7

    from . import tb_v2_runtime, tb_v2_value, tb_v3, tb_v3_fast5, tb_v3_fast6, tb_v3_fast7, tb_v3_fast7g, track_b_guard

    if runtime not in RUNTIMES:
        raise ValueError(f'{NAME}: runtime {runtime!r} is not one of {RUNTIMES}')
    if runtime in ('fast5', 'fast6'):
        bn.check_runtime(runtime)
        if not fast7.frozen_bindings() or fast7.installed_parts():
            raise RuntimeError(f'{NAME}: a {runtime} agent in a process that holds a fast7 binding')
        return
    tb_v3.check_identity()
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError(f'{NAME}: analysis.tb_v2_value is not the frozen configuration')
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    tb_v3_fast6.check_sources()
    tb_v3_fast7.check_sources()
    tb_v3_fast7g.check_sources()
    tb_v3_fast7.check_bound('native')
    check_fast7g_records()


def runtime_hash(runtime: str, device: str) -> str:
    from . import tb_v3_fast7g

    if runtime not in RUNTIMES:
        raise ValueError(f'{NAME}: runtime {runtime!r} is not one of {RUNTIMES}')
    return tb_v3_fast7g.runtime_hash(device) if runtime == 'fast7g' else bn.runtime_hash(runtime, device)


def cert_key(identity: dict, runtime: str, rhash: str) -> str:
    """B2's key (the four model SHA-256, the runtime, its hash, factor 8): the B2 R1 key of champion B on fast6 is a
    key of this factory too."""
    return bn.cert_key(identity, runtime, rhash, FACTOR)


def install(runtime: str) -> None:
    """Put a fresh worker process on ``runtime`` (one runtime per process)."""
    from rt30 import fast6, fast7

    from . import tb_v2_runtime, tb_v3_fast5, tb_v3_fast6, tb_v3_fast7g

    if runtime not in RUNTIMES:
        raise ValueError(f'{NAME}: runtime {runtime!r} is not one of {RUNTIMES}')
    if runtime == 'fast5':
        from rt30 import fast5

        if not fast5.installed():
            tb_v2_runtime.install()
            tb_v3_fast5.install()
        if not fast6.frozen_bindings() or fast6.installed_parts() or not fast7.frozen_bindings():
            raise RuntimeError(f'{NAME}: a fast5 worker holds a fast6 or fast7 binding')
    elif runtime == 'fast6':
        tb_v2_runtime.install()
        tb_v3_fast6.install(tb_v3_fast6.PARTS)
        if not fast7.frozen_bindings() or fast7.installed_parts():
            raise RuntimeError(f'{NAME}: a fast6 worker holds a fast7 binding')
    else:
        tb_v2_runtime.install()
        tb_v3_fast7g.install('native')


# --- agents ----------------------------------------------------------------------------------------------------------
def side_info(agent) -> dict:
    """What a game row records for one side, read from the built agent."""
    info = agent.bignet
    return {'role': info['role'], 'models': {k: info['models'][k] for k in MODEL_KEYS}, 'budget': list(info['budget']),
            'runtime': info['runtime'], 'runtime_hash': info['runtime_hash'], 'factor': info['factor'],
            'cert_key': info['cert_key'], 'model_hash': info['model_hash']}


def _build(role: str, runtime: str, policy_path: str, value_path: str, seed: int, device: str, expected: dict,
           lineage: dict):
    from . import tb_v3, tb_v3_fast7, tb_v3_fast7g
    from .mcts_v8_agent import MCTSV8Agent
    from .tb_v2_value_e4v2 import E4v2AttackAgent

    check_runtime(runtime)
    if not isinstance(expected, dict) or set(expected) != set(MODEL_KEYS):
        raise ValueError(f'{NAME}: the expected model identity needs exactly {MODEL_KEYS}')
    policy, leaf = loaded(policy_path, value_path, device, runtime, expected['value_checkpoint_sha256'])
    models = check_models(role, policy, leaf, policy_path, value_path, lineage)
    bn.check_expected(models, expected)
    if runtime == 'fast7g':
        tb_v3_fast7g.check_leaf(leaf, shadow_allowed=False)
        agent = tb_v3_fast7.build_s400_agent(policy, leaf, seed)
    else:
        if type(leaf).__name__ != 'ValueLeaf':
            raise TypeError(f'{NAME}: {runtime} runs the eager ValueLeaf, got {type(leaf).__name__}')
        base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **bn.agent_config(FACTOR))
        agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    check_budget(agent)
    return agent, models


def make_agent(stage: str, role: str, runtime: str, policy_path: str, value_path: str, seed: int, device: str, *,
               expected: dict, lineage: dict, certified: frozenset = frozenset()):
    """A BIGNET-B4-1 agent for one row of ``GATE`` with exactly the ``expected`` models (draft 6.1)."""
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
