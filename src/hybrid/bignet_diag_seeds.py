"""Seed registry for BIGNET-DIAG-1 (offline diagnosis of the B4 self-play training; docs/h7r/v9/BIGNET-DIAG-1-draft.md).

Pinned registries (``hybrid.h7r_seeds``, ``hybrid.h7r_suite_seeds_dev2``, ``hybrid.h7r_suite_seeds_s400``,
``hybrid.h7r_v9_stage1_seeds``, ``hybrid.h7r_suite_seeds_v9``, ``hybrid.h7r_suite_seeds_v9c``,
``hybrid.learn_scale_seeds``, ``hybrid.value_head_seeds``, ``hybrid.value_head_confirm_seeds``,
``hybrid.bignet_b2_seeds``, ``hybrid.bignet_b3_seeds``, ``hybrid.bignet_b4_seeds``) are never edited.

    P12        ``P12_SEED``: the game order of the S1200 sample (the games of set P sorted by game index, then
               ``random.Random(P12_SEED).shuffle``; whole games are added until 1,600 positions are reached)
    bootstrap  ``BOOTSTRAP_SEED``: the 20,000-sample game-cluster bootstrap of every reading
    training   the value candidates reuse BIGNET-B4-1 train-v's seed (``configs/h7c/c1_value.json``, 20261025) and PT
               reuses train-pv's (``configs/h7c/c1_policy.json``, 20261024): one change per candidate, not new seeds
    search     the S1200 agent of a position takes the B4 validation game's own seed rule
               (``derive_seed(game_seed, colour)``): no new seed

``conflicts(root)`` reads every committed JSON record outside this contract's folder and collects the integers under
any key whose name contains ``seed``, as the earlier registries do.

Registered 2026-12-28 (the user's approval of the BIGNET-DIAG-1 draft decisions), before any stage ran.
"""
from __future__ import annotations

from pathlib import Path

POLICY = 'bignet-diag-seeds-v1'
REGISTERED = '2026-12-28'
OWNER = 'docs/h7r/v9/BIGNET-DIAG-1/'

P12_SEED = 20262813
BOOTSTRAP_SEED = 20262812
BOOTSTRAP_SAMPLES = 20_000
SEEDS = {P12_SEED: 'BIGNET-DIAG-1 S1200 game sample order', BOOTSTRAP_SEED: 'BIGNET-DIAG-1 bootstrap seed'}


def all_seeds() -> set[int]:
    return set(SEEDS)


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
    """Every seed here that collides with a registered block or registry, or (with ``root``) with a committed JSON
    record outside this contract's folder. Empty lists when sound."""
    from hybrid import bignet_b2_seeds as b2
    from hybrid import bignet_b3_seeds as b3
    from hybrid import bignet_b4_seeds as b4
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
             | vhc.all_seeds() | b2.all_seeds() | b3.all_seeds() | b4.all_seeds())
    out = {
        'duplicate_internal': [] if len(every) == len(SEEDS) else ['a seed used twice'],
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
