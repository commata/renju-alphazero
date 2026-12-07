"""Seed registry for V9-D-CONFIRM-1 (independent confirmation of V9-D1, docs/h7r/v9/V9-D-CONFIRM-1-draft.md).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``) are never edited. Suites are generated in one order:
    1. O1-v9c-a (202612091)
    2. O1-v9c-b (202612092, excluding O1-v9c-a)

Arena game seeds come from the v2 block (``hybrid.h7r_seeds.ARENA_SEEDS``): 9132 for O1-v9c-a, 9133 for O1-v9c-b.
E1 source-game batch seeds: 202612101..202612110 (10 batches x 100 games, canonical S50 with root_vct2_check=False).
E1 control seed 20261274, bootstrap seed 20261273.

``conflicts(root)`` reads every committed JSON record outside this contract's folder as JSON and collects the
integers under any key whose name contains ``seed`` (scalars, arrays and seed maps such as the TB-V3-BUDGET-1 timing
map ``{"8": 9112, ...}``), so a seed kept in an array or a map is seen too (V9-D-CONFIRM-1 draft §2).

Registered 2026-12-07 (approval of the V9-D-CONFIRM-1 draft), before any suite, batch or game was built.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

POLICY = 'h7r-suite-seeds-v9c'
REGISTERED = '2026-12-07'
OWNER = 'docs/h7r/v9/V9-D-CONFIRM-1/'

SUITE_ORDER = (
    ('v9c-a', 202612091),
    ('v9c-b', 202612092),
)
SUITE_SEEDS = {
    202612091: 'docs/h7r/suites/O1-v9c-a.json (V9-D-CONFIRM-1 arena suite a)',
    202612092: 'docs/h7r/suites/O1-v9c-b.json (V9-D-CONFIRM-1 arena suite b)',
}
ARENA_GAME_SEEDS = {'v9c-a': 9132, 'v9c-b': 9133}
E1_SOURCE_SEED_LIST = tuple(202612101 + i for i in range(10))
E1_SOURCE_SEEDS = {
    seed: f'V9-D-CONFIRM-1 E1 source batch {i + 1}/10 (100 games, canonical S50 root_vct2_check=False)'
    for i, seed in enumerate(E1_SOURCE_SEED_LIST)
}
E1_CONTROL_SEED = 20261274
BOOTSTRAP_SEED = 20261273
OTHER_SEEDS = {
    E1_CONTROL_SEED: 'V9-D-CONFIRM-1 E1 control-position selection seed',
    BOOTSTRAP_SEED: 'V9-D-CONFIRM-1 20,000-sample stratified opening bootstrap seed',
}


def own_seeds() -> set[int]:
    return set(SUITE_SEEDS) | set(E1_SOURCE_SEEDS) | set(OTHER_SEEDS)


def all_seeds() -> set[int]:
    return own_seeds() | set(ARENA_GAME_SEEDS.values())


def seed_values(obj, under_seed_key: bool = False) -> set[int]:
    """Every integer under a key whose name contains ``seed`` (any depth: scalars, arrays, maps)."""
    out: set[int] = set()
    if isinstance(obj, bool):
        return out
    if isinstance(obj, int):
        return {obj} if under_seed_key else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out |= seed_values(v, under_seed_key or 'seed' in str(k).lower())
    elif isinstance(obj, list):
        for v in obj:
            out |= seed_values(v, under_seed_key)
    return out


# This contract's own outputs: its folder and the two suites it publishes under docs/h7r/suites/ (the V9-D-ARENA-1
# registry excludes only its folder, so its own committed suites later collide with it; not repeated here).
OWN_FILES = tuple(f'docs/h7r/suites/O1-{label}.json' for label, _ in SUITE_ORDER)


def committed_json(root: Path) -> list[str]:
    """Tracked JSON files (``git ls-files``) other than this contract's own outputs."""
    out = subprocess.run(['git', 'ls-files', '-z', '--', '*.json'], cwd=root, check=True,
                         capture_output=True).stdout.decode('utf-8')
    return sorted(p for p in out.split('\0') if p and not p.startswith(OWNER) and p not in OWN_FILES)


def committed_seeds(root: Path) -> dict[int, list[str]]:
    """seed -> committed JSON files that carry it under a seed key (this contract's seeds only)."""
    root = Path(root)
    wanted = all_seeds()
    hits: dict[int, list[str]] = {}
    for rel in committed_json(root):
        try:
            body = json.loads((root / rel).read_text(encoding='utf-8'))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f'{rel}: unreadable committed JSON ({exc}); the seed check refuses to skip it') from exc
        for s in seed_values(body) & wanted:
            hits.setdefault(s, []).append(rel)
    return hits


def conflicts(root: Path | None = None) -> dict[str, list[int]]:
    """Every seed here that collides with a prior reservation, internally, or (with ``root``) with a committed JSON
    record outside this contract's folder. Empty lists when sound."""
    from hybrid import h7r_seeds as v2
    from hybrid import h7r_suite_seeds_dev2 as dev2
    from hybrid import h7r_suite_seeds_s400 as s400
    from hybrid import h7r_suite_seeds_v9 as v9
    from hybrid import h7r_v9_stage1_seeds as stage1
    from hybrid.h6_labels import RESERVED_SEEDS

    mine = own_seeds()
    arena = set(ARENA_GAME_SEEDS.values())
    every = mine | arena
    blocks = [set(SUITE_SEEDS), set(E1_SOURCE_SEEDS), set(OTHER_SEEDS), arena]
    internal = sorted({s for i, a in enumerate(blocks) for b in blocks[i + 1:] for s in a & b})
    stage1_seeds = set(stage1.SEEDS) | {stage1.P2A_REPLAY_SEED}
    v9_seeds = v9.own_seeds() | set(v9.ARENA_GAME_SEEDS.values())
    out = {
        'duplicate_internal': internal,
        'arena_seed_not_v2_arena': sorted(s for s in arena if s not in v2.ARENA_SEEDS),
        'own_seed_in_v2_arena_block': sorted(mine & set(v2.ARENA_SEEDS)),
        'v1_reserved': sorted(every & set(RESERVED_SEEDS)),
        'v2_suite_seeds': sorted(every & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted(every & set(dev2.SUITE_SEEDS)),
        's400_suite_seeds': sorted(every & set(s400.SUITE_SEEDS)),
        's400_e1_source_seeds': sorted(every & set(s400.E1_SOURCE_SEEDS)),
        'v9_stage1_seeds': sorted(every & stage1_seeds),
        'v9_arena_registry': sorted(every & v9_seeds),
        'training_run_seeds': sorted(every & set(v2.TRAINING_RUN_SEEDS)),
        'measure_seed': sorted(every & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(every & {v2.S1_PROBE_BASE_SEED}),
    }
    if root is not None:
        out['committed_json'] = sorted(committed_seeds(Path(root)))
    return out
