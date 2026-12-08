"""V9-D1 frozen engine version: the identity (docs/h7r/v9/V9-D1-FREEZE-draft.md §2.1).

V9-D1 is the engine that ``V9-D-ARENA-1`` (STRONGER) and ``V9-D-CONFIRM-1`` (CONFIRMED) measured, frozen as it was:
``analysis.v9_d1`` (pinned by both contracts, never edited) assembled by ``v9_d1.assemble`` on TB-V3 Resolve, the
canonical models and the fast5 runtime. Nothing here changes a move; it only makes every input of the engine
checkable, as ``analysis.tb_v3`` does for TB-V3:

    engine      ``v9_d1.engine_hash()`` (TB-V3's engine hash, ``v9_d1.py`` / ``v9_relevance.py``, ``D_CONFIG``)
    base        TB-V3's own identity check and engine hash
    models      the four SHA-256 of the canonical H3 policy / H6 v3 value pair (``tb_v3.MODELS``)
    code        the SHA-256 of the code manifest ``tests/v9_d1_frozen.sha256``: every file of the import closure of
                the frozen factory, the modules ``v9_d1.py`` imports inside functions included, except this file
    adoption    the two contracts and their judge records, by SHA-256, with the verdicts the freeze rests on
    certified   S400 (factor 8), CUDA value, the fast5 runtime hash the two arenas ran on

``FREEZE_HASH`` is the SHA-256 of the canonical JSON of all of the above. This file holds the manifest's hash, so it
is not in the manifest; ``v9_d1_runtime.runtime_hash`` pins it by its own SHA-256 instead. ``CANONICAL = False``:
the canonical engine stays the one ``analysis.canonical`` names.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ENGINE_ID = 'V9-D1'
CANONICAL = False
ENGINE_HASH = 'e0d5cb2ce39f4192d244cd5dcafba3eccb851f9e4233e8dad0687b0a88559a68'
TB_V3_ENGINE_HASH = 'd0ef0da6b8b922cf3020acf6ff6090424a3f321079b658abd88833dd4ce5f85b'
MODELS = {
    'policy_checkpoint_sha256': 'efee483284dfdd87eb6caa59d0ea3fd015c9dd5862e5e26925b9a23095d0ce61',
    'policy_metadata_sha256': '5648b7fbe71dfa4ab92f6c9bc505ee9ec0af68414f86b97ea22744c9fc022609',
    'value_checkpoint_sha256': 'a0fcccc401a833a08994e21cd7e963d5e7adc7a7cff715de14259bbed733ceca',
    'value_metadata_sha256': '51fd3fa4623314d415e1c75140c048a88daf9526098bd38ef771e11929d306ea',
}
CODE_MANIFEST = 'tests/v9_d1_frozen.sha256'
CODE_MANIFEST_SHA256 = '02e87dc8c697f2eab5184a58e27bacdc5449dd0a0fd579b4fa2185f174543176'
CERTIFIED = {'factor': 8, 'device': 'cuda',
             'fast5_runtime_hash_cuda': '7c727150922dc87207e61447e26f9348cec4a19d15a61d16d00e6f209d98ad0e'}
ADOPTION = {
    'V9-D-ARENA-1': {
        'contract': 'docs/h7r/v9/V9-D-ARENA-1/arena-contract.json',
        'contract_sha256': '98b53fd3de7839b2961b3db39af46830d1b9f3b826132c60971b4eac050370d5',
        'judge': 'docs/h7r/v9/V9-D-ARENA-1/judge.json',
        'judge_sha256': '657ed171094493fb0b72ae682c27169aad55a57d2b623e618c5a63db50d48d1b',
        'verdict': 'STRONGER',
    },
    'V9-D-CONFIRM-1': {
        'contract': 'docs/h7r/v9/V9-D-CONFIRM-1/confirm-contract.json',
        'contract_sha256': 'fc3a4109b9c3f9f937387a9c542a18d49b0e20c042c48c756601039ac2043535',
        'judge': 'docs/h7r/v9/V9-D-CONFIRM-1/judge.json',
        'judge_sha256': '9af833020dd403101408ed78597a83206f153dcc0c7eef9e0e81053877e39e10',
        'verdict': 'CONFIRMED',
    },
}
FREEZE_HASH = 'ce528667a651d7b2f0fda86d6b37e951baf615e37a062ba4b3f9b5dc82348f6d'
_ROOT = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_hash() -> str:
    """SHA-256 of the canonical JSON of every constant above but ``FREEZE_HASH`` itself."""
    payload = {'engine_id': ENGINE_ID, 'canonical': CANONICAL, 'engine_hash': ENGINE_HASH,
               'tb_v3_engine_hash': TB_V3_ENGINE_HASH, 'models': MODELS, 'code_manifest': CODE_MANIFEST,
               'code_manifest_sha256': CODE_MANIFEST_SHA256, 'certified': CERTIFIED, 'adoption': ADOPTION}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_adoption(root: Path = _ROOT) -> None:
    """Both contracts and judges are the recorded files, each judge read the recorded contract and gave the
    recorded verdict, and both contracts measured this engine."""
    for contract_id, a in ADOPTION.items():
        contract, judge = Path(root) / a['contract'], Path(root) / a['judge']
        if not contract.is_file() or _sha(contract) != a['contract_sha256']:
            raise RuntimeError(f'{ENGINE_ID}: {a["contract"]} is not the {contract_id} contract the freeze rests on')
        if not judge.is_file() or _sha(judge) != a['judge_sha256']:
            raise RuntimeError(f'{ENGINE_ID}: {a["judge"]} is not the {contract_id} judge record the freeze rests on')
        c = json.loads(contract.read_text(encoding='utf-8'))
        j = json.loads(judge.read_text(encoding='utf-8'))
        if (j.get('contract_id') != contract_id or c.get('contract_id') != contract_id
                or j.get('contract_file_sha256') != a['contract_sha256'] or j.get('verdict') != a['verdict']):
            raise RuntimeError(f'{ENGINE_ID}: the {contract_id} judge does not give {a["verdict"]} on its contract')
        if c.get('engines', {}).get('tested', {}).get('engine_hash') != ENGINE_HASH:
            raise RuntimeError(f'{ENGINE_ID}: {contract_id} did not measure engine {ENGINE_HASH[:12]}')


def check_identity(root: Path = _ROOT) -> None:
    """Raise unless the constants, the engine, its TB-V3 base, the models, the adoption records and every file of
    the code manifest are the frozen ones (fail-closed: nothing is skipped)."""
    from . import tb_v3, track_b_guard, v9_d1

    if freeze_hash() != FREEZE_HASH:
        raise RuntimeError(f'{ENGINE_ID}: freeze_hash {freeze_hash()[:12]} != FREEZE_HASH {FREEZE_HASH[:12]}')
    if v9_d1.ENGINE_ID != ENGINE_ID or v9_d1.CANONICAL is not False or CANONICAL is not False:
        raise RuntimeError(f'{ENGINE_ID}: analysis.v9_d1 is not the non-canonical {ENGINE_ID}')
    if v9_d1.engine_hash(root) != ENGINE_HASH:
        raise RuntimeError(f'{ENGINE_ID}: engine_hash {v9_d1.engine_hash(root)[:12]} != ENGINE_HASH {ENGINE_HASH[:12]}')
    tb_v3.check_identity()
    if tb_v3.ENGINE_HASH != TB_V3_ENGINE_HASH:
        raise RuntimeError(f'{ENGINE_ID}: the base is not TB-V3 {TB_V3_ENGINE_HASH[:12]}')
    if dict(tb_v3.MODELS) != MODELS:
        raise RuntimeError(f'{ENGINE_ID}: the model constants are not TB-V3 canonical models')
    v9_d1.check_config()
    check_adoption(root)
    root = Path(root)
    manifest = root / CODE_MANIFEST
    if not manifest.is_file() or _sha(manifest) != CODE_MANIFEST_SHA256:
        raise RuntimeError(f'{ENGINE_ID}: {CODE_MANIFEST} is not the frozen code manifest')
    bad = [name for name, digest in track_b_guard.read_manifest(manifest).items()
           if not (root / name).is_file() or _sha(root / name) != digest]
    if bad:
        raise RuntimeError(f'{ENGINE_ID}: the code differs from {CODE_MANIFEST}: {bad}')
