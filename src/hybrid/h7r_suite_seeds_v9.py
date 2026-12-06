"""Seed registry for V9-D-ARENA-1 (stage-2 S400 arena of the candidate D package, docs/h7r/v9/V9-D-ARENA-1-draft.md).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``) are never edited. Suites are generated in one fixed order:
    1. O1-v9-a (202612061)
    2. O1-v9-b (202612062, excluding O1-v9-a)

Arena game seeds come from the v2 block (``hybrid.h7r_seeds.ARENA_SEEDS``): 9130 for O1-v9-a, 9131 for O1-v9-b;
``conflicts(root)`` checks that no committed record outside this contract's folder already uses them.

E1 source-game batch seeds: 202612071..202612080 (10 batches x 100 games, canonical S50 with root_vct2_check=False).
E1 control seed 20261272, bootstrap seed 20261271.

Registered 2026-12-06 (approval of the V9-D-ARENA-1 draft), before any suite, batch or game was built.
"""
from __future__ import annotations

from pathlib import Path
import re

POLICY = 'h7r-suite-seeds-v9'
REGISTERED = '2026-12-06'
OWNER = 'docs/h7r/v9/V9-D-ARENA-1/'

SUITE_ORDER = (
    ('v9-a', 202612061),
    ('v9-b', 202612062),
)
SUITE_SEEDS = {
    202612061: 'docs/h7r/suites/O1-v9-a.json (V9-D-ARENA-1 arena suite a)',
    202612062: 'docs/h7r/suites/O1-v9-b.json (V9-D-ARENA-1 arena suite b)',
}
ARENA_GAME_SEEDS = {'v9-a': 9130, 'v9-b': 9131}
E1_SOURCE_SEED_LIST = tuple(202612071 + i for i in range(10))
E1_SOURCE_SEEDS = {
    seed: f'V9-D-ARENA-1 E1 source batch {i + 1}/10 (100 games, canonical S50 root_vct2_check=False)'
    for i, seed in enumerate(E1_SOURCE_SEED_LIST)
}
E1_CONTROL_SEED = 20261272
BOOTSTRAP_SEED = 20261271
OTHER_SEEDS = {
    E1_CONTROL_SEED: 'V9-D-ARENA-1 E1 control-position selection seed',
    BOOTSTRAP_SEED: 'V9-D-ARENA-1 20,000-sample stratified opening bootstrap seed',
}
SEED_KEY_RE = re.compile(r'"(?:seed|run_seed|base_seed|confirm_seed|arena_seed|sample_seed|bootstrap_seed|'
                         r'training_seed|generator_seed|control_seed)":\s*(\d+)')


def own_seeds() -> set[int]:
    return set(SUITE_SEEDS) | set(E1_SOURCE_SEEDS) | set(OTHER_SEEDS)


def conflicts(root: Path | None = None) -> dict[str, list[int]]:
    """Every seed here that collides with a prior reservation, internally, or (with ``root``) with a committed JSON
    record outside this contract's folder (the arena game seeds included). Empty lists when sound."""
    from hybrid import h7r_seeds as v2
    from hybrid import h7r_suite_seeds_dev2 as dev2
    from hybrid import h7r_suite_seeds_s400 as s400
    from hybrid import h7r_v9_stage1_seeds as stage1
    from hybrid.h6_labels import RESERVED_SEEDS

    mine = own_seeds()
    arena = set(ARENA_GAME_SEEDS.values())
    blocks = [set(SUITE_SEEDS), set(E1_SOURCE_SEEDS), set(OTHER_SEEDS)]
    internal = sorted({s for i, a in enumerate(blocks) for b in blocks[i + 1:] for s in a & b} | (mine & arena))
    stage1_seeds = set(stage1.SEEDS) | {stage1.P2A_REPLAY_SEED}
    out = {
        'duplicate_internal': internal,
        'arena_seed_not_v2_arena': sorted(s for s in arena if s not in v2.ARENA_SEEDS),
        'v1_reserved': sorted((mine | arena) & set(RESERVED_SEEDS)),
        'v2_arena_seeds': sorted(mine & set(v2.ARENA_SEEDS)),
        'v2_suite_seeds': sorted((mine | arena) & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted((mine | arena) & set(dev2.SUITE_SEEDS)),
        's400_suite_seeds': sorted((mine | arena) & set(s400.SUITE_SEEDS)),
        's400_e1_source_seeds': sorted((mine | arena) & set(s400.E1_SOURCE_SEEDS)),
        'v9_stage1_seeds': sorted((mine | arena) & stage1_seeds),
        'training_run_seeds': sorted((mine | arena) & set(v2.TRAINING_RUN_SEEDS)),
        'measure_seed': sorted((mine | arena) & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted((mine | arena) & {v2.S1_PROBE_BASE_SEED}),
    }
    if root is not None:
        base = Path(root)
        used: set[int] = set()
        docs = base / 'docs'
        if docs.is_dir():
            for path in docs.rglob('*.json'):
                if path.relative_to(base).as_posix().startswith(OWNER):
                    continue
                used |= {int(m) for m in SEED_KEY_RE.findall(path.read_text(encoding='utf-8', errors='ignore'))}
        out['committed_docs'] = sorted((mine | arena) & used)
    return out
