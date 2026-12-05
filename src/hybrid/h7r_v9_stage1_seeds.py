"""Seed registry for v9 stage 1 contracts (V9-OBSERVE-1 and R3-S400-POLICY-GATE-1).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``,
``hybrid.h7r_suite_seeds_s400``) are never edited. The four seeds below are
allocated outside every prior seed block and checked by ``conflicts()`` and
``tests/test_h7r_v9_stage1_seeds.py``.

Registered 2026-12-05, before any stage 1 contract execution.
"""
from __future__ import annotations

from pathlib import Path
import re

POLICY = 'h7r-v9-stage1-seeds'
REGISTERED = '2026-12-05'

OBSERVE_SAMPLE_SEED = 20261261
OBSERVE_BOOTSTRAP_SEED = 20261262
P2A_TRAIN_SEED = 20261263
P2A_BOOTSTRAP_SEED = 20261264
P2A_REPLAY_SEED_OFFSET = 1000003
P2A_REPLAY_SEED = P2A_TRAIN_SEED + P2A_REPLAY_SEED_OFFSET

SEEDS = {
    OBSERVE_SAMPLE_SEED: 'V9-OBSERVE-1 stratified unique-opening sampling seed',
    OBSERVE_BOOTSTRAP_SEED: 'V9-OBSERVE-1 20,000-sample opening_id bootstrap seed',
    P2A_TRAIN_SEED: 'R3-S400-POLICY-GATE-1 policy training seed (1 seed)',
    P2A_BOOTSTRAP_SEED: 'R3-S400-POLICY-GATE-1 game-level offline eval bootstrap seed',
}

STAGE1_OWNERS = (
    'docs/h7r/v9/V9-OBSERVE-1/',
    'docs/h7r/r3/R3-S400-POLICY-GATE-1/',
)
SEED_KEY_RE = re.compile(r'"(?:seed|run_seed|base_seed|confirm_seed|arena_seed|sample_seed|bootstrap_seed|training_seed|generator_seed)":\s*(\d+)')


def conflicts(root: Path | None = None) -> dict[str, list[int]]:
    """Every seed here that collides with any prior reservation or committed JSON record."""
    from hybrid import h7r_seeds as v2
    from hybrid import h7r_suite_seeds_dev2 as dev2
    from hybrid import h7r_suite_seeds_s400 as s400
    from hybrid.h6_labels import RESERVED_SEEDS

    mine = set(SEEDS) | {P2A_REPLAY_SEED}
    out = {
        'v1_reserved': sorted(mine & set(RESERVED_SEEDS)),
        'v2_arena_seeds': sorted(mine & set(v2.ARENA_SEEDS)),
        'v2_suite_seeds': sorted(mine & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted(mine & set(dev2.SUITE_SEEDS)),
        's400_suite_seeds': sorted(mine & set(s400.SUITE_SEEDS)),
        's400_e1_source_seeds': sorted(mine & set(s400.E1_SOURCE_SEEDS)),
        'training_run_seeds': sorted(mine & set(v2.TRAINING_RUN_SEEDS)),
        'measure_seed': sorted(mine & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(mine & {v2.S1_PROBE_BASE_SEED}),
        'duplicate_internal': [] if len(SEEDS) == 4 and P2A_REPLAY_SEED not in SEEDS else sorted(mine),
    }
    if root is not None:
        base = Path(root)
        used_docs: set[int] = set()
        docs_dir = base / 'docs'
        if docs_dir.is_dir():
            for path in docs_dir.rglob('*.json'):
                rel = path.relative_to(base).as_posix()
                if rel.startswith(STAGE1_OWNERS):
                    continue
                text = path.read_text(encoding='utf-8', errors='ignore')
                used_docs |= {int(m) for m in SEED_KEY_RE.findall(text)}
        out['committed_docs'] = sorted(mine & used_docs)
    return out
