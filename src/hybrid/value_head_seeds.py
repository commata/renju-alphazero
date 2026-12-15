"""Seed registry for VALUE-HEAD-1 (wider value heads in an S400 arena, docs/h7r/v9/VALUE-HEAD-1-draft.md).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``, ``hybrid.h7r_suite_seeds_v9c``,
``hybrid.learn_scale_seeds``) are never edited.

    re-cert      the measurement seed 8800, cycle 1, games 10-69: the V9-FAST6-1 G2 game set (measurement only)
    suites       O1-vh-a (202612151) then O1-vh-b (202612152, excluding O1-vh-a), 600 openings each
    arena        h8: 9141 / 9142, h16: 9143 / 9144 (suite a / b). The v2 arena block (9101-9140) has only three unused
                 seeds left (9138-9140), not the four this contract needs; these four sit right after it, outside every
                 registered block, and are checked against every registry and committed JSON record below
    bootstrap    20261511 (20,000-sample stratified opening bootstrap, both arenas)

No self-play run seed: the contract trains on the LEARN-SCALE-1 condition 10000 data. ``conflicts(root)`` reads every
committed JSON record outside this contract's folder and its two suites and collects the integers under any key whose
name contains ``seed``, as LEARN-SCALE-1's registry.

Registered 2026-12-15 (the user's approval of the VALUE-HEAD-1 draft decisions), before any suite or game was built.
"""
from __future__ import annotations

from pathlib import Path

POLICY = 'value-head-seeds-v1'
REGISTERED = '2026-12-15'
OWNER = 'docs/h7r/v9/VALUE-HEAD-1/'

RECERT_SEED = 8800                  # h7c_selfplay.MEASURE_SEED: the G2 game set, never training data
RECERT_INDICES = range(10, 70)
SUITE_ORDER = (
    ('vh-a', 202612151),
    ('vh-b', 202612152),
)
SUITE_SEEDS = {
    202612151: 'docs/h7r/suites/O1-vh-a.json (VALUE-HEAD-1 arena suite a)',
    202612152: 'docs/h7r/suites/O1-vh-b.json (VALUE-HEAD-1 arena suite b)',
}
ARENA_GAME_SEEDS = {
    'h8': {'vh-a': 9141, 'vh-b': 9142},
    'h16': {'vh-a': 9143, 'vh-b': 9144},
}
BOOTSTRAP_SEED = 20261511
OTHER_SEEDS = {BOOTSTRAP_SEED: 'VALUE-HEAD-1 20,000-sample stratified opening bootstrap seed'}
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
    from hybrid.h6_labels import RESERVED_SEEDS

    arena = arena_seeds()
    every = all_seeds()
    blocks = [set(SUITE_SEEDS), set(OTHER_SEEDS), arena]
    internal = sorted({s for i, a in enumerate(blocks) for b in blocks[i + 1:] for s in a & b})
    n_arena = sum(len(a) for a in ARENA_GAME_SEEDS.values())
    stage1_seeds = set(stage1.SEEDS) | {stage1.P2A_REPLAY_SEED}
    prior = v9.own_seeds() | set(v9.ARENA_GAME_SEEDS.values()) | v9c.all_seeds() | ls.all_seeds()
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
        'measure_seed': sorted(every & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(every & {v2.S1_PROBE_BASE_SEED}),
    }
    if root is not None:
        out['committed_json'] = sorted(committed_seeds(Path(root)))
    return out
