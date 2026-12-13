"""Seed registry for LEARN-SCALE-1 (the per-generation S400 self-play game-count curve,
docs/h7r/v9/LEARN-SCALE-1-draft.md).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``, ``hybrid.h7r_suite_seeds_v9c``) are never edited.

    self-play    training run 8821 (cycle 1, games 0-9,999) and validation run 8822 (cycle 1, games 0-499), both from
                 the training block ``h7c_selfplay.RUN_SEEDS``; never used by an earlier run (checked below)
    re-cert      the measurement seed 8800, cycle 1, games 10-69: the V9-FAST6-1 G2 game set (measurement only)
    suites       O1-ls-a (202612131) then O1-ls-b (202612132, excluding O1-ls-a), 600 openings each
    arena        v2 block (``hybrid.h7r_seeds.ARENA_SEEDS``): main 9134 / 9135, aux 9136 / 9137 (suite a / b)
    bootstrap    20261311 (20,000-sample stratified opening bootstrap)

``conflicts(root)`` reads every committed JSON record outside this contract's folder and its two suites and collects
the integers under any key whose name contains ``seed`` (scalars, arrays and maps), as V9-D-CONFIRM-1's registry.

Registered 2026-12-13 (the user's approval of the LEARN-SCALE-1 draft decisions), before any game was played.
"""
from __future__ import annotations

from pathlib import Path

POLICY = 'learn-scale-seeds-v1'
REGISTERED = '2026-12-13'
OWNER = 'docs/h7r/v9/LEARN-SCALE-1/'

TRAIN_RUN_SEED = 8821
VAL_RUN_SEED = 8822
RUN_SEEDS = {TRAIN_RUN_SEED: 'LEARN-SCALE-1 training self-play (cycle 1, games 0-9,999)',
             VAL_RUN_SEED: 'LEARN-SCALE-1 common validation self-play (cycle 1, games 0-499)'}
RECERT_SEED = 8800                  # h7c_selfplay.MEASURE_SEED: the G2 game set, never training data
RECERT_INDICES = range(10, 70)
SUITE_ORDER = (
    ('ls-a', 202612131),
    ('ls-b', 202612132),
)
SUITE_SEEDS = {
    202612131: 'docs/h7r/suites/O1-ls-a.json (LEARN-SCALE-1 arena suite a)',
    202612132: 'docs/h7r/suites/O1-ls-b.json (LEARN-SCALE-1 arena suite b)',
}
ARENA_GAME_SEEDS = {
    'main': {'ls-a': 9134, 'ls-b': 9135},
    'aux': {'ls-a': 9136, 'ls-b': 9137},
}
BOOTSTRAP_SEED = 20261311
OTHER_SEEDS = {BOOTSTRAP_SEED: 'LEARN-SCALE-1 20,000-sample stratified opening bootstrap seed'}
OWN_FILES = tuple(f'docs/h7r/suites/O1-{label}.json' for label, _ in SUITE_ORDER)


def arena_seeds() -> set[int]:
    return {s for arena in ARENA_GAME_SEEDS.values() for s in arena.values()}


def own_seeds() -> set[int]:
    """Seeds registered here outside the shared blocks (suites, bootstrap)."""
    return set(SUITE_SEEDS) | set(OTHER_SEEDS)


def all_seeds() -> set[int]:
    return own_seeds() | arena_seeds() | set(RUN_SEEDS)


def committed_json(root: Path) -> list[str]:
    """Tracked JSON files (``git ls-files``) other than this contract's own outputs."""
    import subprocess

    out = subprocess.run(['git', 'ls-files', '-z', '--', '*.json'], cwd=root, check=True,
                         capture_output=True).stdout.decode('utf-8')
    return sorted(p for p in out.split('\0') if p and not p.startswith(OWNER) and p not in OWN_FILES)


def committed_seeds(root: Path) -> dict[int, list[str]]:
    """seed -> committed JSON files that carry it under a seed key (this contract's seeds only)."""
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


def conflicts(root: Path | None = None) -> dict[str, list[int]]:
    """Every seed here that collides with a prior reservation, internally, or (with ``root``) with a committed JSON
    record outside this contract's folder. Empty lists when sound."""
    from hybrid import h7r_seeds as v2
    from hybrid import h7r_suite_seeds_dev2 as dev2
    from hybrid import h7r_suite_seeds_s400 as s400
    from hybrid import h7r_suite_seeds_v9 as v9
    from hybrid import h7r_suite_seeds_v9c as v9c
    from hybrid import h7r_v9_stage1_seeds as stage1
    from hybrid.h6_labels import RESERVED_SEEDS

    mine, arena, runs = own_seeds(), arena_seeds(), set(RUN_SEEDS)
    every = mine | arena | runs
    blocks = [set(SUITE_SEEDS), set(OTHER_SEEDS), arena, runs]
    internal = sorted({s for i, a in enumerate(blocks) for b in blocks[i + 1:] for s in a & b})
    n_arena = sum(len(a) for a in ARENA_GAME_SEEDS.values())
    stage1_seeds = set(stage1.SEEDS) | {stage1.P2A_REPLAY_SEED}
    prior = (v9.own_seeds() | set(v9.ARENA_GAME_SEEDS.values()) | v9c.all_seeds())
    out = {
        'duplicate_internal': internal + ([] if len(arena) == n_arena else ['arena seed used twice']),
        'arena_seed_not_v2_arena': sorted(s for s in arena if s not in v2.ARENA_SEEDS),
        'run_seed_not_training_block': sorted(s for s in runs if s not in v2.TRAINING_RUN_SEEDS),
        'own_seed_in_v2_arena_block': sorted(mine & set(v2.ARENA_SEEDS)),
        'own_seed_in_training_block': sorted(mine & set(v2.TRAINING_RUN_SEEDS)),
        'v1_reserved': sorted(every & set(RESERVED_SEEDS)),
        'v2_suite_seeds': sorted(every & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted(every & set(dev2.SUITE_SEEDS)),
        's400_suite_seeds': sorted(every & set(s400.SUITE_SEEDS)),
        's400_e1_source_seeds': sorted(every & set(s400.E1_SOURCE_SEEDS)),
        'v9_stage1_seeds': sorted(every & stage1_seeds),
        'v9_v9c_registries': sorted(every & prior),
        'measure_seed': sorted(every & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(every & {v2.S1_PROBE_BASE_SEED}),
    }
    if root is not None:
        out['committed_json'] = sorted(committed_seeds(Path(root)))
    return out
