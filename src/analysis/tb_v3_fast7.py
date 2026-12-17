"""TB-V3 Resolve + fast7: fast6 with six solver helpers in C (V9-FAST7-1; docs/h7r/v9/V9-FAST7-1-draft.md).

Same engine (``analysis.tb_v3``: ``ENGINE_HASH`` unchanged), another runtime: the fast6 process (fast5 and both fast6
parts bound) plus the six parts of ``rt30.fast7`` bound at ``rt30.fast7.BINDINGS``. Not canonical, not in
``canonical.RUNTIMES``. In this contract fast7 is the base module of fast7g (``analysis.tb_v3_fast7g``): it has the
gate entry only (G0-b shadow, G0-c paired run), no production entry (the draft's section 3.3).

``runtime_hash`` covers the fast6 runtime hash (fast5, the engine and the fast6 sources), ``FAST7_SOURCES``, this
file, the parts, the binding mode and the value device. None of them changes once a gate record exists.

Builders, one per budget (as ``tb_v3_fast6g``), both checking the budget of the agent they built:
    ``make_arena_agent``  arena budget 50 / 100 (``tb_v3_runtime._build``)
    ``make_s400_agent``   S400 400 / 800 (``fast6_g2.make_fast6_budget_agent``'s configuration)
``make_gate_agent`` is the entry of the gate tool: fast6 certified by its records, the canonical models, the sources,
a fresh solver core, fast6 and the six fast7 parts bound in the mode the gate asks for, and the eager value leaf
(``hybrid.h6_value_leaf.ValueLeaf``; fast7g swaps it for the graph leaf).
"""
from __future__ import annotations

from pathlib import Path

NAME = 'TB-V3 Resolve/fast7'
ENGINE_ID = 'TB-V3'
FAST_MODE = 'fast7'
PARTS = ('order', 'patterns', 'winning_points', 'board_key', 'legal_black', 'mask')
MODES = ('native', 'shadow')
FAST7_SOURCES = {
    'src/rt30/fast7.py': 'b882e35b104178fe2925df9b8e24e92da5d0d49164c8886a005b07b9f42f2b03',
    'src/rt30/solvercore/solver_core.c': 'a2e323ec22f4916e1cb2cfe6e353adafb5dc752518f6300fa25abe75955b0d66',
    'src/rt30/solvercore/build.py': '1242d96c4ec957dbd5734eace180fd03d17509afd1f3cbc90efdc0a7b45a49c2',
    'src/rt30/solvercore/__init__.py': '9561b1e377e151b9af6fac4d49be46444d2d69271ee51dba9cf5bb43a15f4b5b',
    'src/rt30/native/forbidden.c': '211fd89d65db9963b8d1c31f09c4d235f927ad6744010672b0ae6c70d3435822',
}
ARENA_BUDGET = (50, 100)
S400_BUDGET = (400, 800)
S400_FACTOR = 8
_ROOT = Path(__file__).resolve().parents[2]
_FILE = Path(__file__).resolve()
_MODELS: dict = {}
_FAST6_CERTIFIED: dict = {}


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_file_sha256() -> str:
    return _sha(_FILE)


def check_sources() -> None:
    for name, digest in FAST7_SOURCES.items():
        path = _ROOT / name
        if not path.is_file() or _sha(path) != digest:
            raise RuntimeError(f'{NAME}: {name} is not the fast7 source of this runtime')


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f'{NAME}: mode {mode!r}, wanted one of {MODES}')
    return mode


def runtime_hash(device: str, mode: str = 'native') -> str:
    """The fast7 runtime identity; ``mode`` 'shadow' (G0-b) is a different identity from 'native'."""
    import hashlib
    import json

    from . import tb_v3, tb_v3_fast6
    from .tb_v2_runtime import device_kind

    payload = {'engine_id': ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH,
               'fast6_runtime_hash': tb_v3_fast6.runtime_hash(device), 'runtime_file_sha256': runtime_file_sha256(),
               'fast_mode': FAST_MODE, 'parts': list(PARTS), 'mode': check_mode(mode),
               'fast7_sources': FAST7_SOURCES, 'value_device': device_kind(device)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_build() -> None:
    """The native solver core built fresh from ``FAST7_SOURCES`` and the one loaded in this process."""
    from rt30.solvercore import build

    reason = build.stale()
    if reason is not None:
        raise RuntimeError(f'{NAME}: the native solver core is stale ({reason}); '
                           'python -m rt30.solvercore.build --if-stale (run in src/)')
    sources = (build.build_info() or {}).get('sources', {})
    want = {'solver_core.c': FAST7_SOURCES['src/rt30/solvercore/solver_core.c'],
            'forbidden.c': FAST7_SOURCES['src/rt30/native/forbidden.c']}
    if sources != want:
        raise RuntimeError(f'{NAME}: the native solver core was built from other sources: {sources}')
    from rt30 import fast7

    loaded = getattr(fast7._native, '__file__', None)
    if loaded is None or Path(loaded).resolve() != build.module_path().resolve():
        raise RuntimeError(f'{NAME}: the loaded solver core {loaded} is not {build.module_path()}')
    if fast7.LOADED_SHA256 not in ((build.build_info() or {}).get('modules') or {}).values():
        raise RuntimeError(f'{NAME}: the solver core loaded in this process ({fast7.LOADED_SHA256}) is not the '
                           'module of the build record; start a fresh process')


def check_bound(mode: str = 'native') -> None:
    """fast6 bound (``tb_v3_fast6.check_bound``), a fresh solver core, and all six fast7 parts bound in ``mode`` with
    no frozen alias left and no wrapper outside ``BINDINGS``."""
    from rt30 import fast7

    from . import tb_v3_fast6

    check_mode(mode)
    tb_v3_fast6.check_bound(tb_v3_fast6.PARTS)
    check_build()
    if tuple(fast7.PARTS) != PARTS:
        raise RuntimeError(f'{NAME}: rt30.fast7 has the parts {fast7.PARTS}, wanted {PARTS}')
    if not fast7.bound_exactly(PARTS, mode):
        raise RuntimeError(f'{NAME}: fast7 parts bound {fast7.installed_parts(mode)} ({mode}), wanted all of {PARTS}')
    stray, spread = fast7.stray_aliases(), fast7.spread_aliases()
    if stray or spread:
        raise RuntimeError(f'{NAME}: a frozen function is still bound at {stray}, a fast7 wrapper at {spread}')


def install(mode: str = 'native') -> dict:
    """Check the sources, put this process on fast6 and the six fast7 parts in ``mode``, check the result."""
    from rt30 import fast7

    from . import tb_v3_fast5, tb_v3_fast6

    check_mode(mode)
    tb_v3_fast5.check_sources()
    tb_v3_fast6.check_sources()
    check_sources()
    tb_v3_fast6.install(tb_v3_fast6.PARTS)
    bound = fast7.install(PARTS, mode=mode)
    check_bound(mode)
    return bound


def budget_of(agent) -> tuple:
    base = getattr(agent, 'base', agent)
    return (getattr(base, 'simulations', None), getattr(base, 'tactical_simulations', None))


def check_budget(agent, want: tuple) -> None:
    got = budget_of(agent)
    if got != tuple(want):
        raise RuntimeError(f'{NAME}: the agent runs {got} simulations, wanted {tuple(want)}')


def load_models(policy_checkpoint, value_checkpoint, device: str = 'cuda'):
    """The H3 policy and the eager value leaf of the frozen checkpoint, once per process and arguments (the value
    cache is kept across the games of a worker, as fast6's is)."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import V3_CHECKPOINT_SHA256, ValueLeaf

    policy_checkpoint, value_checkpoint = str(policy_checkpoint), str(value_checkpoint)
    if ('p', policy_checkpoint) not in _MODELS:
        _MODELS[('p', policy_checkpoint)] = RootPolicy(policy_checkpoint, threads=1)
    key = ('v', value_checkpoint, device)
    if key not in _MODELS:
        _MODELS[key] = ValueLeaf(value_checkpoint, device=device, threads=1, expected_sha256=V3_CHECKPOINT_SHA256)
    return _MODELS[('p', policy_checkpoint)], _MODELS[key]


def check_all(policy, leaf, policy_checkpoint, value_checkpoint, mode: str) -> dict:
    """Everything a fast7 or fast7g agent needs before it is built, but the leaf type; the models' four SHA-256."""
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
    check_bound(mode)
    if tb_v2_value.config_hash() != tb_v2_runtime.ENGINE_HASH:
        raise RuntimeError('analysis.tb_v2_value is not the frozen configuration')
    if (tb_v2_value.TB_V2_VALUE['simulations'], tb_v2_value.TB_V2_VALUE['tactical_simulations']) != ARENA_BUDGET:
        raise RuntimeError(f'the frozen arena budget is not {ARENA_BUDGET}')
    return hashes


def check_eager_leaf(leaf) -> None:
    from hybrid.h6_value_leaf import ValueLeaf

    if type(leaf) is not ValueLeaf:
        raise TypeError(f'{NAME} runs the eager ValueLeaf, got {type(leaf).__name__} (the graph leaf is fast7g)')


def build_arena_agent(policy, leaf, seed: int):
    from . import tb_v3_runtime

    agent = tb_v3_runtime._build(policy, leaf, seed)
    check_budget(agent, ARENA_BUDGET)
    return agent


def build_s400_agent(policy, leaf, seed: int):
    from . import tb_v2_value, tb_v3
    from .mcts_v8_agent import MCTSV8Agent
    from .tb_v2_value_e4v2 import E4v2AttackAgent

    scaled = {k: v * S400_FACTOR for k, v in zip(('simulations', 'tactical_simulations'), ARENA_BUDGET)}
    base = MCTSV8Agent(seed=seed, root_policy=policy, leaf_value=leaf, **{**tb_v2_value.TB_V2_VALUE, **scaled},
                       **tb_v2_value.ENGINE_OPTIONS)
    agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    check_budget(agent, S400_BUDGET)
    return agent


def make_arena_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *, mode: str = 'native'):
    """The arena budget (50 / 100) on fast7, the eager leaf."""
    check_eager_leaf(leaf)
    check_all(policy, leaf, policy_checkpoint, value_checkpoint, mode)
    agent = build_arena_agent(policy, leaf, seed)
    agent.name = f'{NAME} (arena budget{", shadow" if mode == "shadow" else ""})'
    return agent


def make_s400_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *, mode: str = 'native'):
    """S400 (400 / 800) on fast7, the eager leaf."""
    check_eager_leaf(leaf)
    check_all(policy, leaf, policy_checkpoint, value_checkpoint, mode)
    agent = build_s400_agent(policy, leaf, seed)
    agent.name = f'{NAME} S400{" (shadow)" if mode == "shadow" else ""}'
    return agent


BUILDERS = {'arena': make_arena_agent, 's400': make_s400_agent}


def check_fast6_certified() -> None:
    """fast6 certified by its committed records, once per process and fast6 runtime (it reads the records and git)."""
    from . import tb_v3_fast6
    from .tb_v3_fast6_evidence import check_fast6_evidence

    key = tb_v3_fast6.runtime_hash('cuda')
    if _FAST6_CERTIFIED.get(key) is None:
        _FAST6_CERTIFIED[key] = check_fast6_evidence()


def make_gate_agent(budget: str, policy, leaf, seed: int, policy_checkpoint, value_checkpoint, *,
                    mode: str = 'native'):
    """The gate entry (the only fast7 entry in this contract): fast6 certified, then the chosen builder."""
    if budget not in BUILDERS:
        raise ValueError(f'{NAME}: budget {budget!r}, wanted one of {sorted(BUILDERS)}')
    check_mode(mode)
    check_fast6_certified()
    return BUILDERS[budget](policy, leaf, seed, policy_checkpoint, value_checkpoint, mode=mode)


def provenance(device: str, mode: str = 'native') -> dict:
    """The identity a record carries."""
    from rt30.solvercore import build

    from . import tb_v3_fast6

    base = tb_v3_fast6.provenance(device)
    info = build.build_info() or {}
    return {**base, 'runtime': NAME if mode == 'native' else f'{NAME} [shadow]', 'fast_mode': FAST_MODE,
            'runtime_hash': runtime_hash(device, mode), 'runtime_file_sha256': runtime_file_sha256(),
            'fast7_sources': FAST7_SOURCES, 'fast7_parts': list(PARTS), 'fast7_mode': check_mode(mode),
            'fast6_runtime_hash': base['runtime_hash'],
            'certification': 'gate entry only (V9-FAST7-1 section 3.3); fast7g is the certified runtime',
            'solver_core_binaries': info.get('modules'), 'solver_core_python': info.get('python'),
            'solver_core_compiler': info.get('compiler_version')}
