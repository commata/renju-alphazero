"""Seed registry for BIGNET-VR-1 (the VW value recipe arena; docs/h7r/v9/BIGNET-VR-1-draft.md sections 5-6).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``, ``hybrid.h7r_suite_seeds_v9c``,
``hybrid.learn_scale_seeds``, ``hybrid.value_head_seeds``, ``hybrid.value_head_confirm_seeds``,
``hybrid.bignet_b2_seeds``, ``hybrid.bignet_b3_seeds``, ``hybrid.bignet_b4_seeds``, ``hybrid.bignet_diag_seeds``) are
never edited.

    g0 / r1    the measurement seed 8800, cycle 1, as BIGNET-B4-1: g0 games 10-29 (the first 20 games of the B4 g7
               raw file), r1 games 10-69 (the V9-FAST6-1 G2 game set); ``h7c_selfplay.check_seeds(...,
               measurement=True)``. Reused on purpose: g0 replays B4 g7's games
    smoke      prepare's one game: seed 8800, cycle 1, game 70 (outside every gate set; never data; as B4)
    suites     O1-vr-d (202612281, 200 openings), then O1-vr-a (202612282) and O1-vr-b (202612283), 600 openings
               each, each excluding the ones before it
    arena      development 9251 (O1-vr-d), confirmation 9252 / 9253 (O1-vr-a / O1-vr-b)
    bootstrap  ``BOOTSTRAP_SEED``: the 20,000-sample opening-pair bootstrap of both arenas (stratified by suite in the
               confirmation)

``conflicts(root)`` reads every committed JSON record outside this contract's folder and its three suites and collects
the integers under any key whose name contains ``seed``, as the earlier registries do.

Registered 2026-12-28 (the user's approval of the BIGNET-VR-1 draft decisions), before any suite or game.
"""
from __future__ import annotations

from pathlib import Path

POLICY = 'bignet-vr-seeds-v1'
REGISTERED = '2026-12-28'
OWNER = 'docs/h7r/v9/BIGNET-VR-1/'

G2_SEED = 8800                       # h7c_selfplay.MEASURE_SEED
CYCLE = 1
G0_INDICES = range(10, 30)
R1_INDICES = range(10, 70)
SMOKE_INDEX = 70
SUITE_ORDER = (
    ('vr-d', 202612281),
    ('vr-a', 202612282),
    ('vr-b', 202612283),
)
SUITE_COUNTS = {'vr-d': 200, 'vr-a': 600, 'vr-b': 600}
SUITE_SEEDS = {
    202612281: 'docs/h7r/suites/O1-vr-d.json (BIGNET-VR-1 development suite)',
    202612282: 'docs/h7r/suites/O1-vr-a.json (BIGNET-VR-1 confirmation suite a)',
    202612283: 'docs/h7r/suites/O1-vr-b.json (BIGNET-VR-1 confirmation suite b)',
}
ARENA_GAME_SEEDS = {
    'dev': {'vr-d': 9251},
    'confirm': {'vr-a': 9252, 'vr-b': 9253},
}
BOOTSTRAP_SEED = 20262814
BOOTSTRAP_SAMPLES = 20_000
OTHER_SEEDS = {BOOTSTRAP_SEED: 'BIGNET-VR-1 arena bootstrap seed'}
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
    from hybrid import bignet_b2_seeds as b2
    from hybrid import bignet_b3_seeds as b3
    from hybrid import bignet_b4_seeds as b4
    from hybrid import bignet_diag_seeds as diag
    from hybrid import h7r_seeds as v2
    from hybrid import h7r_suite_seeds_dev2 as dev2
    from hybrid import h7r_suite_seeds_s400 as s400
    from hybrid import h7r_suite_seeds_v9 as v9
    from hybrid import h7r_suite_seeds_v9c as v9c
    from hybrid import h7r_v9_stage1_seeds as stage1
    from hybrid import learn_scale_seeds as ls
    from hybrid import value_head_confirm_seeds as vhc
    from hybrid import value_head_seeds as vh
    from hybrid.h6_labels import RESERVED_SEEDS

    arena = arena_seeds()
    every = all_seeds()
    blocks = [set(SUITE_SEEDS), set(OTHER_SEEDS), arena]
    internal = sorted({s for i, a in enumerate(blocks) for b in blocks[i + 1:] for s in a & b})
    n_arena = sum(len(a) for a in ARENA_GAME_SEEDS.values())
    stage1_seeds = set(stage1.SEEDS) | {stage1.P2A_REPLAY_SEED}
    prior = (v9.own_seeds() | set(v9.ARENA_GAME_SEEDS.values()) | v9c.all_seeds() | ls.all_seeds() | vh.all_seeds()
             | vhc.all_seeds() | b2.all_seeds() | b3.all_seeds() | b4.all_seeds() | diag.all_seeds())
    out = {
        'duplicate_internal': internal + ([] if len(arena) == n_arena else ['arena seed used twice']),
        'suite_counts': sorted(lb for lb, _ in SUITE_ORDER if SUITE_COUNTS.get(lb) not in (200, 600)),
        'v2_arena_block': sorted(every & set(v2.ARENA_SEEDS)),
        'training_block': sorted(every & set(v2.TRAINING_RUN_SEEDS)),
        'v1_reserved': sorted(every & set(RESERVED_SEEDS)),
        'v2_suite_seeds': sorted(every & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted(every & set(dev2.SUITE_SEEDS)),
        's400_suite_seeds': sorted(every & set(s400.SUITE_SEEDS)),
        's400_e1_source_seeds': sorted(every & set(s400.E1_SOURCE_SEEDS)),
        'v9_stage1_seeds': sorted(every & stage1_seeds),
        'earlier_registries': sorted(every & prior),
        'h7c_run_seeds': sorted(every & set(range(8800, 9000))),
        'measure_seed': sorted(every & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(every & {v2.S1_PROBE_BASE_SEED}),
    }
    if root is not None:
        out['committed_json'] = sorted(committed_seeds(Path(root)))
    return out
