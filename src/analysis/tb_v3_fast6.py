"""TB-V3 Resolve + fast6: an exact runtime of TB-V3 (V9-FAST6-1; docs/h7r/v9/V9-FAST6-1-draft.md).

Same engine (``analysis.tb_v3``: ``ENGINE_HASH`` unchanged, its manifest untouched), another runtime: fast5 plus
the lazy PUCT value tree (part L, ``analysis.puct_value_lazy``) and the native tree candidate generator (part C,
``rt30/treecore/tree_core.c``), both rebound by ``rt30.fast6``. Not canonical: ``analysis.canonical`` does not
know it (the contract's section 2.2); its gate tools and later training contracts call this module directly.

Its certification is not kept here: ``analysis.tb_v3_fast6_evidence.check_fast6_evidence`` reads the committed
G0-b / G0-c / G1 / G2 records, which must all carry this checkout's ``runtime_hash('cuda')``. Every file of
``FAST6_SOURCES`` and this file are in that hash, so none of them changes once a record exists.

``runtime_hash`` covers the fast5 runtime hash (engine hash, ``tb_v3.py``, the fast5 runtime file, the fast4
sources and bindings, the native VCF core), the fast5 sources, this file, ``FAST6_SOURCES``, the parts and the
value device. ``make_tb_v3_fast6_agent`` fails closed on everything the fast5 factory checks, then on the fast6
sources, a fresh tree core build of those sources and both parts bound (one part alone is refused), and builds
the same agent (``tb_v3_runtime._build``). ``make_tb_v3_fast6_diagnostic_agent`` takes one part alone and marks
the agent and its provenance as a diagnostic (G2 only, never certified).
"""
from __future__ import annotations

from pathlib import Path

NAME = 'TB-V3 Resolve/fast6'
ENGINE_ID = 'TB-V3'
FAST_MODE = 'fast6'
PARTS = ('lazy', 'candidates')
FAST6_SOURCES = {
    'src/analysis/puct_value_lazy.py': 'd53411f4d3f32dcdb39f04474b3ccea60d746b29bc74fadf14bb340063622934',
    'src/rt30/fast6.py': 'a24b65bfeef551b6a42db7517a8ff1deb40bcc7df1a730ae083ef54ac7a356d4',
    'src/rt30/treecore/tree_core.c': '0f19528a410012c64f12e436db9963ee24b43bdf6fe46d43ed0cc7f40f48ecdf',
    'src/rt30/native/forbidden.c': '211fd89d65db9963b8d1c31f09c4d235f927ad6744010672b0ae6c70d3435822',
    'src/rt30/treecore/build.py': '105e88f121318147403adbdae9fce9259249f4aef43e8787cdea375f26575f80',
    'src/rt30/treecore/__init__.py': 'e3e9b14ffaf8c0c78d47f974b9241d3751d539a7cfc505a5a025b495a8b4ed32',
}
_ROOT = Path(__file__).resolve().parents[2]
_FILE = Path(__file__).resolve()


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_file_sha256() -> str:
    return _sha(_FILE)


def check_sources() -> None:
    for name, digest in FAST6_SOURCES.items():
        path = _ROOT / name
        if not path.is_file() or _sha(path) != digest:
            raise RuntimeError(f'{NAME}: {name} is not the fast6 source of this runtime')


def runtime_hash(device: str) -> str:
    import hashlib
    import json

    from . import tb_v3, tb_v3_fast5
    from .tb_v2_runtime import device_kind

    payload = {'engine_id': ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH,
               'fast5_runtime_hash': tb_v3_fast5.runtime_hash(device),
               'fast5_sources': tb_v3_fast5.FAST5_SOURCES, 'runtime_file_sha256': runtime_file_sha256(),
               'fast_mode': FAST_MODE, 'parts': list(PARTS), 'fast6_sources': FAST6_SOURCES,
               'value_device': device_kind(device)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_build() -> None:
    """The native tree core built fresh from ``FAST6_SOURCES``."""
    from rt30.treecore import build

    reason = build.stale()
    if reason is not None:
        raise RuntimeError(f'{NAME}: the native tree core is stale ({reason}); '
                           'python -m rt30.treecore.build --if-stale (run in src/)')
    sources = (build.build_info() or {}).get('sources', {})
    want = {'tree_core.c': FAST6_SOURCES['src/rt30/treecore/tree_core.c'],
            'forbidden.c': FAST6_SOURCES['src/rt30/native/forbidden.c']}
    if sources != want:
        raise RuntimeError(f'{NAME}: the native tree core was built from other sources: {sources}')
    from rt30 import fast6

    loaded = getattr(fast6._native, '__file__', None)
    if loaded is not None and Path(loaded).resolve() != build.module_path().resolve():
        raise RuntimeError(f'{NAME}: the loaded tree core {loaded} is not {build.module_path()}')
    if loaded is not None and fast6.LOADED_SHA256 not in ((build.build_info() or {}).get('modules') or {}).values():
        raise RuntimeError(f'{NAME}: the tree core loaded in this process ({fast6.LOADED_SHA256}) is not the '
                           'module of the build record; start a fresh process')


def check_bound(parts=PARTS) -> None:
    """fast5 bound (``tb_v3_fast5.check_bound``), a fresh tree core, and exactly ``parts`` bound by fast6."""
    from rt30 import fast6

    from . import tb_v3_fast5

    tb_v3_fast5.check_bound()
    check_build()
    if not fast6.v9_d1_guarded():
        raise RuntimeError(f'{NAME}: V9-D1 is not refused in this process (rt30.fast6.install puts the guard)')
    parts = tuple(part for part in PARTS if part in tuple(parts))
    if not fast6.bound_exactly(parts):
        raise RuntimeError(f'{NAME}: fast6 parts bound {fast6.installed_parts()}, wanted exactly {parts} '
                           '(every site of the chosen parts fast6, every other site frozen)')
    stray = fast6.stray_aliases()
    if stray:
        raise RuntimeError(f'{NAME}: the frozen candidate generator is still bound at {stray}')


def install(parts=PARTS) -> dict:
    """Check the sources, put this process on fast5 and the chosen fast6 parts, check the result."""
    from rt30 import fast6

    from . import tb_v3_fast5

    tb_v3_fast5.check_sources()
    check_sources()
    bound = fast6.install(parts)
    check_bound(parts)
    return bound


def _checked_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint, parts):
    from . import tb_v3, tb_v3_fast5, tb_v3_runtime, track_b_guard

    tb_v3.check_identity()
    if policy_checkpoint is None or value_checkpoint is None:
        raise ValueError(f'{NAME} needs both checkpoint paths to verify its models')
    hashes = track_b_guard.check_models(policy, leaf, policy_checkpoint, value_checkpoint)
    if hashes != tb_v3.MODELS:
        raise ValueError(f'{NAME}: the models are not the frozen ones: {hashes}')
    track_b_guard.check_runtime_sources()
    tb_v3_fast5.check_sources()
    check_sources()
    check_bound(parts)
    return tb_v3_runtime._build(policy, leaf, seed)


def make_tb_v3_fast6_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint):
    """TB-V3 Resolve on fast6 (both parts) for one game, after every check (raises on the first failure)."""
    agent = _checked_agent(policy, leaf, seed, policy_checkpoint, value_checkpoint, PARTS)
    agent.name = NAME
    return agent


def check_diagnostic_parts(parts) -> tuple[str, ...]:
    parts = tuple(parts)
    if len(parts) != 1 or parts[0] not in PARTS:
        raise ValueError(f'{NAME}: a diagnostic runs exactly one part of {PARTS}: {parts}')
    return parts


def make_tb_v3_fast6_diagnostic_agent(policy, leaf, seed: int, policy_checkpoint, value_checkpoint, parts):
    """The same agent with one part alone bound (G2 diagnostics; never certified)."""
    parts = check_diagnostic_parts(parts)
    agent = _checked_agent(policy, leaf, seed, policy_checkpoint, value_checkpoint, parts)
    agent.name = f'{NAME} [diagnostic: {parts[0]} only]'
    return agent


def provenance(device: str, parts=PARTS) -> dict:
    """The identity a record carries. ``parts`` other than both marks a diagnostic run."""
    from rt30.treecore import build

    from . import tb_v3_fast5

    parts = tuple(parts)
    diagnostic = parts != PARTS
    if diagnostic:
        check_diagnostic_parts(parts)
    base = tb_v3_fast5.provenance(device)
    base.pop('certified', None)
    info = build.build_info() or {}
    return {**base, 'runtime': f'{NAME} [diagnostic]' if diagnostic else NAME, 'fast_mode': FAST_MODE,
            'runtime_hash': runtime_hash(device), 'runtime_file_sha256': runtime_file_sha256(),
            'fast6_sources': FAST6_SOURCES, 'parts': list(parts), 'diagnostic': diagnostic,
            'fast5_runtime_hash': base['runtime_hash'],
            'certification': 'by records: analysis.tb_v3_fast6_evidence.check_fast6_evidence',
            'tree_core_binaries': info.get('modules'), 'tree_core_python': info.get('python'),
            'tree_core_compiler': info.get('compiler_version')}
