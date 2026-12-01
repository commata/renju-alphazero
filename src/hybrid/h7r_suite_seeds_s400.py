"""Opening-suite and E1-B source seeds for the S400 track contracts (TB-V3-BUDGET-2 and R3-S400-ACTOR-1).

Pinned registries ``hybrid.h7r_seeds`` and ``hybrid.h7r_suite_seeds_dev2`` are never edited.
All three opening suites are always generated in one fixed order regardless of which contract runs first:
    1. O1-confirm-b2 (202612011) -- TB-V3-BUDGET-2 confirmation suite
    2. O1-dev-e      (202612012) -- R3-S400-ACTOR-1 development suite e
    3. O1-dev-f      (202612013) -- R3-S400-ACTOR-1 development suite f

TB-V3-BUDGET-2 E1-B source-game batch seeds (separate from v2 Arena seeds and training run seeds):
    202612021..202612030 -- 10 batches x 100 games (canonical S50 with root_vct2_check=False)

Registered 2026-12-01, before any of the suites or E1-B batches was built.
"""
from __future__ import annotations

POLICY = 'h7r-suite-seeds-s400'
REGISTERED = '2026-12-01'
SUITE_ORDER = (
    ('confirm-b2', 202612011),
    ('dev-e', 202612012),
    ('dev-f', 202612013),
)
SUITE_SEEDS = {
    202612011: 'docs/h7r/suites/O1-confirm-b2.json (TB-V3-BUDGET-2 confirmation suite)',
    202612012: 'docs/h7r/suites/O1-dev-e.json (R3-S400-ACTOR-1 development suite e)',
    202612013: 'docs/h7r/suites/O1-dev-f.json (R3-S400-ACTOR-1 development suite f)',
}
E1_SOURCE_SEED_LIST = tuple(202612021 + i for i in range(10))
E1_SOURCE_SEEDS = {
    seed: f'TB-V3-BUDGET-2 E1-B source batch {i + 1}/10 (100 games, canonical S50 root_vct2_check=False)'
    for i, seed in enumerate(E1_SOURCE_SEED_LIST)
}


def conflicts() -> dict:
    """Every seed here that collides with any prior reservation or internally (empty lists when sound)."""
    from hybrid import h7r_seeds as v2
    from hybrid import h7r_suite_seeds_dev2 as dev2
    from hybrid.h6_labels import RESERVED_SEEDS

    mine = set(SUITE_SEEDS) | set(E1_SOURCE_SEEDS)
    return {
        'suite_vs_e1_source': sorted(set(SUITE_SEEDS) & set(E1_SOURCE_SEEDS)),
        'v1_reserved': sorted(mine & set(RESERVED_SEEDS)),
        'v2_arena_seeds': sorted(mine & set(v2.ARENA_SEEDS)),
        'v2_suite_seeds': sorted(mine & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted(mine & set(dev2.SUITE_SEEDS)),
        'training_run_seeds': sorted(mine & set(v2.TRAINING_RUN_SEEDS)),
        'measure_seed': sorted(mine & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(mine & {v2.S1_PROBE_BASE_SEED}),
    }
