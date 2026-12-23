"""Seed registry for BIGNET-B3-1 (the big-network arena, docs/h7r/v9/BIGNET-B3-1-draft.md section 3).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``, ``hybrid.h7r_suite_seeds_v9c``,
``hybrid.learn_scale_seeds``, ``hybrid.value_head_seeds``, ``hybrid.value_head_confirm_seeds``,
``hybrid.bignet_b2_seeds``) are never edited.

    g0 / r1      the measurement seed 8800, cycle 1: G0 games 10-29 (the recorded B2 R1 and LEARN-SCALE-1 R1 games),
                 R1 games 10-69 (the V9-FAST6-1 G2 game set; ``h7c_selfplay.check_seeds(..., measurement=True)``)
    suites       O1-b3-a (202612231) then O1-b3-b (202612232, excluding O1-b3-a), 600 openings each
    arena        S (equal simulations): 9221 / 9222, T (equal time): 9223 / 9224 (suite a / b)
    calibrate    run seed ``CALIBRATE_RUN_SEED``, cycle 1 (``h7c_selfplay.game_seed`` / ``opening_seed``): measured
                 games 0-39, warm-up games 40-47, prepare's smoke game 48, filler games 50-249 (B2's layout); every
                 derived seed of the block is checked for internal collisions
    bootstrap    ``BOOTSTRAP_SEED``: the 20,000-sample stratified opening-pair bootstrap of each arena and the
                 10,000-resample game bootstrap of the calibrate per-move times (descriptive)

``conflicts(root)`` reads every committed JSON record outside this contract's folder and its two suites and collects
the integers under any key whose name contains ``seed``, as the earlier registries do.

Registered 2026-12-23 (the user's approval of the BIGNET-B3-1 draft decisions), before any suite or game.
"""
from __future__ import annotations

from pathlib import Path

POLICY = 'bignet-b3-seeds-v1'
REGISTERED = '2026-12-23'
OWNER = 'docs/h7r/v9/BIGNET-B3-1/'

G2_SEED = 8800                       # h7c_selfplay.MEASURE_SEED
CYCLE = 1
G0_INDICES = range(10, 30)
R1_INDICES = range(10, 70)
SUITE_ORDER = (
    ('b3-a', 202612231),
    ('b3-b', 202612232),
)
SUITE_SEEDS = {
    202612231: 'docs/h7r/suites/O1-b3-a.json (BIGNET-B3-1 arena suite a)',
    202612232: 'docs/h7r/suites/O1-b3-b.json (BIGNET-B3-1 arena suite b)',
}
ARENA_GAME_SEEDS = {
    's': {'b3-a': 9221, 'b3-b': 9222},
    't': {'b3-a': 9223, 'b3-b': 9224},
}
CALIBRATE_RUN_SEED = 9231
MEASURED = range(0, 40)
WARMUP = range(40, 48)
SMOKE = range(48, 49)
FILLER = range(50, 250)
BOOTSTRAP_SEED = 20262311
BOOTSTRAP_SAMPLES = 20_000
TIMING_RESAMPLES = 10_000
OTHER_SEEDS = {CALIBRATE_RUN_SEED: 'BIGNET-B3-1 calibrate run seed',
               BOOTSTRAP_SEED: 'BIGNET-B3-1 arena and timing bootstrap seed'}
OWN_FILES = tuple(f'docs/h7r/suites/O1-{label}.json' for label, _ in SUITE_ORDER)


def arena_seeds() -> set[int]:
    return {s for arena in ARENA_GAME_SEEDS.values() for s in arena.values()}


def all_seeds() -> set[int]:
    return set(SUITE_SEEDS) | set(OTHER_SEEDS) | arena_seeds()


def block_indices() -> list[int]:
    return [*MEASURED, *WARMUP, *SMOKE, *FILLER]


def derived_collisions() -> list[int]:
    """Calibrate indices whose game or opening seed repeats another seed of the block (none when sound)."""
    import h7c_selfplay as sp

    seen: dict[int, int] = {}
    bad = []
    for i in block_indices():
        for s in (sp.game_seed(CALIBRATE_RUN_SEED, CYCLE, i), sp.opening_seed(CALIBRATE_RUN_SEED, CYCLE, i)):
            if s in seen:
                bad.append(i)
            seen[s] = i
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
             | vhc.all_seeds() | b2.all_seeds())
    h7c_runs = set(range(8800, 9000))   # h7c_selfplay: MEASURE_SEED and RUN_SEEDS
    out = {
        'duplicate_internal': internal + ([] if len(arena) == n_arena else ['arena seed used twice']),
        'derived_collisions': derived_collisions(),
        'v2_arena_block': sorted(every & set(v2.ARENA_SEEDS)),
        'training_block': sorted(every & set(v2.TRAINING_RUN_SEEDS)),
        'v1_reserved': sorted(every & set(RESERVED_SEEDS)),
        'v2_suite_seeds': sorted(every & set(v2.SUITE_SEEDS)),
        'dev2_suite_seeds': sorted(every & set(dev2.SUITE_SEEDS)),
        's400_suite_seeds': sorted(every & set(s400.SUITE_SEEDS)),
        's400_e1_source_seeds': sorted(every & set(s400.E1_SOURCE_SEEDS)),
        'v9_stage1_seeds': sorted(every & stage1_seeds),
        'earlier_registries': sorted(every & prior),
        'h7c_run_seeds': sorted(every & h7c_runs),
        'measure_seed': sorted(every & {v2.MEASURE_SEED}),
        's1_probe_base_seed': sorted(every & {v2.S1_PROBE_BASE_SEED}),
    }
    if root is not None:
        out['committed_json'] = sorted(committed_seeds(Path(root)))
    return out
