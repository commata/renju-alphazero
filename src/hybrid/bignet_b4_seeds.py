"""Seed registry for BIGNET-B4-1 (big-network self-play, one generation; docs/h7r/v9/BIGNET-B4-1-draft.md section 4).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``, ``hybrid.h7r_suite_seeds_v9c``,
``hybrid.learn_scale_seeds``, ``hybrid.value_head_seeds``, ``hybrid.value_head_confirm_seeds``,
``hybrid.bignet_b2_seeds``, ``hybrid.bignet_b3_seeds``) are never edited.

    g0 / g7 / r1  the measurement seed 8800, cycle 1: g0 games 10-29 (the recorded B2 R1 games), g7 and r1 games 10-69
                  (the V9-FAST6-1 G2 game set; ``h7c_selfplay.check_seeds(..., measurement=True)``)
    smoke         prepare's one game: seed 8800, cycle 1, game 70 (outside every gate set; never data)
    self-play     training run 8841 (cycle 1, games 0-2,999) and validation run 8842 (cycle 1, games 0-299), inside
                  ``h7c_selfplay.RUN_SEEDS`` (8801-8999) as ``h7c_labels.check_games`` requires; the runs 8801-8814,
                  8821 and 8822 of earlier contracts are taken
    suites        O1-b4-a (202612261) then O1-b4-b (202612262, excluding O1-b4-a), 600 openings each
    arena         V: 9241 / 9242, PV: 9243 / 9244 (suite a / b)
    bootstrap     ``BOOTSTRAP_SEED``: the 20,000-sample stratified opening-pair bootstrap of each arena

``conflicts(root)`` reads every committed JSON record outside this contract's folder and its two suites and collects
the integers under any key whose name contains ``seed``, as the earlier registries do. The two run seeds are checked
against the earlier run seeds instead of the whole ``h7c_selfplay`` block (they must lie in it).

Registered 2026-12-26 (the user's approval of the BIGNET-B4-1 draft decisions), before any suite or game.
"""
from __future__ import annotations

from pathlib import Path

POLICY = 'bignet-b4-seeds-v1'
REGISTERED = '2026-12-26'
OWNER = 'docs/h7r/v9/BIGNET-B4-1/'

G2_SEED = 8800                       # h7c_selfplay.MEASURE_SEED
CYCLE = 1
G0_INDICES = range(10, 30)
G7_INDICES = range(10, 70)
R1_INDICES = range(10, 70)
SMOKE_INDEX = 70
TRAIN_RUN_SEED = 8841
VAL_RUN_SEED = 8842
TRAIN_GAMES = 3000
VAL_GAMES = 300
RUN_SEEDS = {TRAIN_RUN_SEED: 'BIGNET-B4-1 training self-play run', VAL_RUN_SEED: 'BIGNET-B4-1 validation self-play run'}
EARLIER_RUN_SEEDS = frozenset({*range(8801, 8815), 8821, 8822})
SUITE_ORDER = (
    ('b4-a', 202612261),
    ('b4-b', 202612262),
)
SUITE_SEEDS = {
    202612261: 'docs/h7r/suites/O1-b4-a.json (BIGNET-B4-1 arena suite a)',
    202612262: 'docs/h7r/suites/O1-b4-b.json (BIGNET-B4-1 arena suite b)',
}
ARENA_GAME_SEEDS = {
    'v': {'b4-a': 9241, 'b4-b': 9242},
    'pv': {'b4-a': 9243, 'b4-b': 9244},
}
BOOTSTRAP_SEED = 20262612
BOOTSTRAP_SAMPLES = 20_000
OTHER_SEEDS = {BOOTSTRAP_SEED: 'BIGNET-B4-1 arena bootstrap seed'}
OWN_FILES = tuple(f'docs/h7r/suites/O1-{label}.json' for label, _ in SUITE_ORDER)


def arena_seeds() -> set[int]:
    return {s for arena in ARENA_GAME_SEEDS.values() for s in arena.values()}


def all_seeds() -> set[int]:
    return set(SUITE_SEEDS) | set(OTHER_SEEDS) | arena_seeds() | set(RUN_SEEDS)


def derived_collisions() -> list[str]:
    """Self-play games whose game or opening seed repeats another derived seed of the two runs or of the gate and
    smoke games (none when sound)."""
    import h7c_selfplay as sp

    seen: dict[int, str] = {}
    bad = []
    games = [(TRAIN_RUN_SEED, i) for i in range(TRAIN_GAMES)] + [(VAL_RUN_SEED, i) for i in range(VAL_GAMES)]
    games += [(G2_SEED, i) for i in [*G7_INDICES, SMOKE_INDEX]]
    for run, i in games:
        for s in (sp.game_seed(run, CYCLE, i), sp.opening_seed(run, CYCLE, i)):
            if s in seen and seen[s] != f'{run}:{i}':
                bad.append(f'{run}:{i}')
            seen[s] = f'{run}:{i}'
    return sorted(set(bad))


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
    others = every - set(RUN_SEEDS)
    blocks = [set(SUITE_SEEDS), set(OTHER_SEEDS), arena, set(RUN_SEEDS)]
    internal = sorted({s for i, a in enumerate(blocks) for b in blocks[i + 1:] for s in a & b})
    n_arena = sum(len(a) for a in ARENA_GAME_SEEDS.values())
    stage1_seeds = set(stage1.SEEDS) | {stage1.P2A_REPLAY_SEED}
    prior = (v9.own_seeds() | set(v9.ARENA_GAME_SEEDS.values()) | v9c.all_seeds() | ls.all_seeds() | vh.all_seeds()
             | vhc.all_seeds() | b2.all_seeds() | b3.all_seeds())
    h7c_runs = set(range(8800, 9000))   # h7c_selfplay: MEASURE_SEED and RUN_SEEDS
    out = {
        'duplicate_internal': internal + ([] if len(arena) == n_arena else ['arena seed used twice']),
        'derived_collisions': derived_collisions(),
        'run_seeds_outside_block': sorted(s for s in RUN_SEEDS if s not in range(8801, 9000)),
        'run_seeds_taken': sorted(set(RUN_SEEDS) & (EARLIER_RUN_SEEDS | set(RESERVED_SEEDS))),
        'v2_arena_block': sorted(every & set(v2.ARENA_SEEDS)),
        'training_block': sorted(others & set(v2.TRAINING_RUN_SEEDS)),
        'v1_reserved': sorted(every & set(RESERVED_SEEDS)),
        'v2_suite_seeds': sorted(every & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted(every & set(dev2.SUITE_SEEDS)),
        's400_suite_seeds': sorted(every & set(s400.SUITE_SEEDS)),
        's400_e1_source_seeds': sorted(every & set(s400.E1_SOURCE_SEEDS)),
        'v9_stage1_seeds': sorted(every & stage1_seeds),
        'earlier_registries': sorted(every & prior),
        'h7c_run_seeds': sorted(others & h7c_runs),
        'measure_seed': sorted(every & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(every & {v2.S1_PROBE_BASE_SEED}),
    }
    if root is not None:
        out['committed_json'] = sorted(committed_seeds(Path(root)))
    return out
