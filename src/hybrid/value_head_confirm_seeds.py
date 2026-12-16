"""Seed registry for VALUE-HEAD-CONFIRM-1 (the h8x128 confirmation arena, docs/h7r/v9/VALUE-HEAD-CONFIRM-1-draft.md).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``, ``hybrid.h7r_suite_seeds_v9c``,
``hybrid.learn_scale_seeds``, ``hybrid.value_head_seeds``) are never edited.

    re-cert      the measurement seed 8800, cycle 1, games 10-69: the V9-FAST6-1 G2 game set (measurement only)
    suites       O1-vhc-a (202612161) then O1-vhc-b (202612162, excluding O1-vhc-a), 600 openings each
    arena        main (h8x128 vs C5): 9145 / 9146, aux (h8x128 vs LS10000): 9147 / 9148 (suite a / b), right after the
                 VALUE-HEAD-1 block 9141-9144, checked against every registry and committed JSON record below
    bootstrap    20261611 (20,000-sample stratified opening-pair bootstrap, both arenas)

``conflicts(root)`` reads every committed JSON record outside this contract's folder and its two suites and collects
the integers under any key whose name contains ``seed``, as the VALUE-HEAD-1 registry.

Registered 2026-12-17 (the user's approval of the VALUE-HEAD-CONFIRM-1 draft decisions), before any suite or game.
"""
from __future__ import annotations

from pathlib import Path

POLICY = 'value-head-confirm-seeds-v1'
REGISTERED = '2026-12-17'
OWNER = 'docs/h7r/v9/VALUE-HEAD-CONFIRM-1/'

RECERT_SEED = 8800                  # h7c_selfplay.MEASURE_SEED: the G2 game set, never training data
RECERT_INDICES = range(10, 70)
SUITE_ORDER = (
    ('vhc-a', 202612161),
    ('vhc-b', 202612162),
)
SUITE_SEEDS = {
    202612161: 'docs/h7r/suites/O1-vhc-a.json (VALUE-HEAD-CONFIRM-1 arena suite a)',
    202612162: 'docs/h7r/suites/O1-vhc-b.json (VALUE-HEAD-CONFIRM-1 arena suite b)',
}
ARENA_GAME_SEEDS = {
    'main': {'vhc-a': 9145, 'vhc-b': 9146},
    'aux': {'vhc-a': 9147, 'vhc-b': 9148},
}
BOOTSTRAP_SEED = 20261611
OTHER_SEEDS = {BOOTSTRAP_SEED: 'VALUE-HEAD-CONFIRM-1 20,000-sample stratified opening bootstrap seed'}
OWN_FILES = tuple(f'docs/h7r/suites/O1-{label}.json' for label, _ in SUITE_ORDER)


def arena_seeds() -> set[int]:
    return {s for arena in ARENA_GAME_SEEDS.values() for s in arena.values()}


def all_seeds() -> set[int]:
    return set(SUITE_SEEDS) | set(OTHER_SEEDS) | arena_seeds()


def committed_json(root: Path) -> list[str]:
    import subprocess

    out = subprocess.run(['git', 'ls-files', '-z', '--', '*.json'], cwd=root, check=True,
                         capture_output=True).stdout.decode('utf-8')
    return sorted(p for p in out.split('\0') if p and not p.startswith(OWNER) and p not in OWN_FILES)


def committed_seeds(root: Path) -> dict[int, list[str]]:
    import json

    from hybrid.h7r_suite_seeds_v9c import seed_values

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


def conflicts(root: Path | None = None) -> dict[str, list]:
    """Every seed here that collides internally, with a registered block or registry, or (with ``root``) with a
    committed JSON record outside this contract's folder. Empty lists when sound."""
    from hybrid import h7r_seeds as v2
    from hybrid import h7r_suite_seeds_dev2 as dev2
    from hybrid import h7r_suite_seeds_s400 as s400
    from hybrid import h7r_suite_seeds_v9 as v9
    from hybrid import h7r_suite_seeds_v9c as v9c
    from hybrid import h7r_v9_stage1_seeds as stage1
    from hybrid import learn_scale_seeds as ls
    from hybrid import value_head_seeds as vh
    from hybrid.h6_labels import RESERVED_SEEDS

    arena = arena_seeds()
    every = all_seeds()
    blocks = [set(SUITE_SEEDS), set(OTHER_SEEDS), arena]
    internal = sorted({s for i, a in enumerate(blocks) for b in blocks[i + 1:] for s in a & b})
    n_arena = sum(len(a) for a in ARENA_GAME_SEEDS.values())
    stage1_seeds = set(stage1.SEEDS) | {stage1.P2A_REPLAY_SEED}
    prior = v9.own_seeds() | set(v9.ARENA_GAME_SEEDS.values()) | v9c.all_seeds() | ls.all_seeds() | vh.all_seeds()
    out = {
        'duplicate_internal': internal + ([] if len(arena) == n_arena else ['arena seed used twice']),
        'v2_arena_block': sorted(every & set(v2.ARENA_SEEDS)),
        'training_block': sorted(every & set(v2.TRAINING_RUN_SEEDS)),
        'v1_reserved': sorted(every & set(RESERVED_SEEDS)),
        'v2_suite_seeds': sorted(every & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted(every & set(dev2.SUITE_SEEDS)),
        's400_suite_seeds': sorted(every & set(s400.SUITE_SEEDS)),
        's400_e1_source_seeds': sorted(every & set(s400.E1_SOURCE_SEEDS)),
        'v9_stage1_seeds': sorted(every & stage1_seeds),
        'earlier_registries': sorted(every & prior),
        'value_head_1': sorted(every & vh.all_seeds()),
        'measure_seed': sorted(every & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(every & {v2.S1_PROBE_BASE_SEED}),
    }
    if root is not None:
        out['committed_json'] = sorted(committed_seeds(Path(root)))
    return out
