"""Seed registry for BIGNET-B2-1 (runtime measurement of the big network, docs/h7r/v9/BIGNET-B2-1-draft.md).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``, ``hybrid.h7r_suite_seeds_v9c``,
``hybrid.learn_scale_seeds``, ``hybrid.value_head_seeds``, ``hybrid.value_head_confirm_seeds``) are never edited.

    g0 / r1      the measurement seed 8800, cycle 1: G0 games 10-29, R1 games 10-69 (the V9-FAST6-1 G2 game set;
                 ``h7c_selfplay.check_seeds(..., measurement=True)``)
    measure      run seed ``MEASURE_RUN_SEED``, cycle 1, start positions and game seeds by ``h7c_selfplay.game_seed`` /
                 ``opening_seed``: measured games 0-39 (every configuration plays the same 40), warm-up games 40-47
                 (one per worker), prepare's one-game smoke tests 48-49, filler games 50-249 (draft 3.3). The
                 measurement seed 8800 is ``h7c_selfplay``'s only measurement seed, so this block is checked here
                 instead: the base seed against every registry and committed JSON record, every derived seed of the
                 block for internal collisions
    bootstrap    ``BOOTSTRAP_SEED``: the game bootstrap of the per-move time (10,000 resamples per configuration)

``conflicts(root)`` reads every committed JSON record outside this contract's folder and collects the integers under
any key whose name contains ``seed``, as the earlier registries do.

Registered 2026-12-23 (the user's approval of the BIGNET-B2-1 draft decisions), before any game was played.
"""
from __future__ import annotations

from pathlib import Path

POLICY = 'bignet-b2-seeds-v1'
REGISTERED = '2026-12-23'
OWNER = 'docs/h7r/v9/BIGNET-B2-1/'

G2_SEED = 8800                       # h7c_selfplay.MEASURE_SEED
CYCLE = 1
G0_INDICES = range(10, 30)
R1_INDICES = range(10, 70)
MEASURE_RUN_SEED = 9211
MEASURED = range(0, 40)
WARMUP = range(40, 48)
SMOKE = range(48, 50)
FILLER = range(50, 250)
BOOTSTRAP_SEED = 20261223
BOOTSTRAP_RESAMPLES = 10_000
OTHER_SEEDS = {BOOTSTRAP_SEED: 'BIGNET-B2-1 per-move time bootstrap seed'}


def all_seeds() -> set[int]:
    return {MEASURE_RUN_SEED} | set(OTHER_SEEDS)


def block_indices() -> list[int]:
    return [*MEASURED, *WARMUP, *SMOKE, *FILLER]


def derived_collisions() -> list[int]:
    """Indices whose game or opening seed repeats another seed of the block (none when sound)."""
    import h7c_selfplay as sp

    seen: dict[int, int] = {}
    bad = []
    for i in block_indices():
        for s in (sp.game_seed(MEASURE_RUN_SEED, CYCLE, i), sp.opening_seed(MEASURE_RUN_SEED, CYCLE, i)):
            if s in seen:
                bad.append(i)
            seen[s] = i
    return sorted(set(bad))


def committed_json(root: Path) -> list[str]:
    import subprocess

    out = subprocess.run(['git', 'ls-files', '-z', '--', '*.json'], cwd=root, check=True,
                         capture_output=True).stdout.decode('utf-8')
    return sorted(p for p in out.split('\0') if p and not p.startswith(OWNER))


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
    from hybrid import value_head_confirm_seeds as vhc
    from hybrid import value_head_seeds as vh
    from hybrid.h6_labels import RESERVED_SEEDS

    every = all_seeds()
    stage1_seeds = set(stage1.SEEDS) | {stage1.P2A_REPLAY_SEED}
    prior = (v9.own_seeds() | set(v9.ARENA_GAME_SEEDS.values()) | v9c.all_seeds() | ls.all_seeds() | vh.all_seeds()
             | vhc.all_seeds())
    h7c_runs = set(range(8800, 9000))   # h7c_selfplay: MEASURE_SEED and RUN_SEEDS
    out = {
        'duplicate_internal': [] if MEASURE_RUN_SEED != BOOTSTRAP_SEED else [MEASURE_RUN_SEED],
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
