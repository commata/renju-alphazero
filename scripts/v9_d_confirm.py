"""V9-D-CONFIRM-1: independent confirmation of V9-D1 on a fresh sample (V9-D1 S400 vs TB-V3 S400, canonical models).

Contract draft: ``docs/h7r/v9/V9-D-CONFIRM-1-draft.md`` (revision 2, Codex PASS with minors; approved 2026-12-07 with
every §12 item as recommended). Same engine, models, budget and verdict rules as V9-D-ARENA-1; new suites, arena seeds
and E1 sample. ``scripts/v9_d_arena.py`` (a finished contract's pinned source) is imported, never edited: only its
functions that read no contract-bound constant are reused (draft §9.2 class (a) and the G0 helpers fed with this
contract's inputs); everything bound to V9-D-ARENA-1's identifiers, seeds, paths or bootstrap is rewritten here.

Stages (each requires the previous stage's committed record):
    prepare   frozen check, identity checks 1-8 (draft §1: prior contract and evidence, engines and the 31 prior
              sources, the assembled agents of the real factory path, seed-derivation files vs the prior run commits,
              models, fast5 CUDA runtime hash, CUBLAS_WORKSPACE_CONFIG unset, environment digest), seed conflicts 0,
              the worker count fixed for every later stage, the G0 manifest; IDENTITY_FAIL stops the contract
    unit      tests.test_v9_d1 and tests.test_v9_d_confirm under fast5
    equiv     G0 (GPU) again in the current environment: forced replay of the 518 S400 games with V9-D1; exact game
              keys, plies and totals (518 / 7,288); G0_FAIL stops the contract
    suites    O1-v9c-a (202612091) then O1-v9c-b (202612092), excluding every earlier suite (O1-v9-a/b included) and
              every committed evaluation contract; the recorded source list must equal the contract's
    e1-build  fresh E1 sample (seeds 202612101..110, control 20261274, five D4 exclusions); journals bound to the
              experiment SHA, inputs, worker count and environment; E1-P < 5 after 10 batches: INVALID_INSUFFICIENT_E1P
    arena-a   600 colour-swapped pairs on O1-v9c-a, seed 9132 (GPU)
    arena-b   600 pairs on O1-v9c-b, seed 9133
    e1-eval   V9-D1 S400 and TB-V3 S400 on the E1 sample; rows bound to arm, engine, seeds, worker count, environment
    judge     §7: INVALID_NO_PAIRS / CONFIRMED / CONFIRMED (COST_EXCEEDED) / END_TACTICAL / WEAKER / NOT_CONFIRMED
    verify    re-check a published record (clean commit, approval, contract SHA, contents recomputed from raw rows)
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_budget as b1  # noqa: E402
import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, digest, file_sha256, require  # noqa: E402
import v9_d_arena as da  # noqa: E402
from hybrid import h7r_suite_seeds_v9c as seeds  # noqa: E402

FORMAT = 'v9-d-confirm-contract-v1'
CONTRACT_ID = 'V9-D-CONFIRM-1'
D = 'docs/h7r/v9/V9-D-CONFIRM-1'
CONTRACT = f'{D}/confirm-contract.json'
RUNS = 'runs/h7r/V9-D-CONFIRM-1'
DRAFT = 'docs/h7r/v9/V9-D-CONFIRM-1-draft.md'
STAGES = ('prepare', 'unit', 'equiv', 'suites', 'e1-build', 'arena-a', 'arena-b', 'e1-eval', 'judge')
PREVIOUS = {s: STAGES[i - 1] for i, s in enumerate(STAGES) if i}
POOL_STAGES = ('equiv', 'e1-build', 'arena-a', 'arena-b', 'e1-eval')

# The confirmed experiment (V9-D-ARENA-1) and what this contract pins of it.
PRIOR_ID = da.CONTRACT_ID
PRIOR_DIR = da.D
PRIOR_CONTRACT = da.CONTRACT
PRIOR_RECORDS = ('prepare', 'equiv', 'arena-a', 'judge')
PRIOR_RUN_COMMITS = {  # git.commit of the prior stage records: where the stage really ran (draft §1-4)
    'equiv': '80143db50f1e1f069b5e15a7a3be6061922211a4',
    'arena-a': '33cd85d577cb73533a20704856c4af84e15d008d',
    'arena-b': '5031f0473e902a27736fa096019591757492ae3b',
    'e1-build': 'bcf63ac444699ed6fded6c0c365ef88a81b078f5',
}
SEED_FILES = ('scripts/run_mcts_v8_benchmark.py', 'scripts/h7c_selfplay.py', 'src/hybrid/h7c_targets.py')

# Invariant constants shared with V9-D-ARENA-1 (draft §9.2 class (a)): same values in both contracts.
FACTOR = da.FACTOR                      # 8: S400 on both sides
TESTED_ENGINE = da.TESTED_ENGINE        # 'V9-D1'
OPPONENT_ENGINE = da.OPPONENT_ENGINE    # 'TB-V3'
CHECKED_ROUTES = da.CHECKED_ROUTES      # stage4 / stage5 / tree
TIME_CAP = da.TIME_CAP                  # 1.5
E1_HIGHER_IS_BETTER = da.E1_HIGHER_IS_BETTER
E1_LOWER_IS_BETTER = da.E1_LOWER_IS_BETTER
MODELS = da.MODELS                      # canonical H3 + H6 v3 paths under runs/
SUITE_DIR = da.SUITE_DIR
SUITE_COUNT = da.SUITE_COUNT
SUITE_RULE = da.SUITE_RULE
E1_BATCH_GAMES, E1_MAX_BATCHES, E1_MIN_E1P = da.E1_BATCH_GAMES, da.E1_MAX_BATCHES, da.E1_MIN_E1P
E1_CONTROL_COUNT, E1_RUNS = da.E1_CONTROL_COUNT, da.E1_RUNS

DEVICE = 'cuda'
DEFAULT_WORKERS = 6
# Confirmation-only values (draft §2, §4, §5).
SOURCE_SUITES = (*da.SOURCE_SUITES, 'O1-v9-a', 'O1-v9-b')
# V9-D-ARENA-1's openings are exactly O1-v9-a / O1-v9-b (above). Its folder holds stage records, not evaluation
# contracts: ``h7r_dev_suites.source`` would read e1-eval.json's ``arms`` map as arm samples, so it is not a
# contract dir here (draft §13.2).
CONTRACT_DIRS = da.CONTRACT_DIRS
ARENA = {'arena-a': ('v9c-a', seeds.ARENA_GAME_SEEDS['v9c-a']), 'arena-b': ('v9c-b', seeds.ARENA_GAME_SEEDS['v9c-b'])}
STATS = {'alpha_one_sided': 0.025,
         'bootstrap': {'samples': 20_000, 'seed': seeds.BOOTSTRAP_SEED, 'method': 'percentile',
                       'unit': 'opening pair', 'strata': 'suite (O1-v9c-a, O1-v9c-b), equal weight'}}
E1_EXCLUDE = (*da.E1_EXCLUDE, f'{PRIOR_DIR}/e1_v9d1_manifest.json')
E1_SPLIT = 'v9-d-confirm-fresh-e1'
ENV_FLAGS = ('CUBLAS_WORKSPACE_CONFIG', 'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'PYTORCH_CUDA_ALLOC_CONF', 'NVIDIA_TF32_OVERRIDE')

NEW_SOURCES = (
    'scripts/v9_d_confirm.py',
    'scripts/v9_d_confirm_run.sh',
    'src/hybrid/h7r_suite_seeds_v9c.py',
    'tests/test_v9_d_confirm.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'prior', 'identity', 'inputs',
        'engines', 'models', 'g0', 'suites', 'arena', 'workers', 'environment', 'reuse', 'e1', 'time', 'verdicts',
        'seeds', 'stages', 'output', 'sources', 'scope'}
ENV_EPOCH = 1
# Draft §9.2: what this tool takes from scripts/v9_d_arena.py and on which terms (implementation review minor).
REUSE = {
    'unchanged (constants shared by both contracts)': {
        'times_summary / within_time_cap': 'TIME_CAP 1.5, route groups (stage4, stage5, tree)',
        'e1_gate': 'E1_HIGHER_IS_BETTER (rescue_rate, veto_recall), E1_LOWER_IS_BETTER (false_veto), keys v9_d1/tb_v3',
        'd_descriptive': 'route groups',
        'tested_move_info / opponent_move_info': 'none',
        'compare_ply / equiv_game / judge_equiv (as a part)': 'CHECKED_ROUTES; FACTOR 8; plus exact keys and plies',
        'make_tested / make_opponent': 'called with factor 8, then the assembly check',
        'check_models': "this contract's models.identity (= tb_v3.MODELS)",
        '_runtime / _pool': 'none',
    },
    'fed with this contract': {
        'build_g0_manifest': 'inputs.g0 (the prior SHA-pinned observe / d0 inputs); totals = g0.expected',
        '_equiv_worker': 'per-game models of the G0 manifest',
    },
    'rewritten here': ['contract / stamp / record_format / committed_record / _begin / check_stamp',
                       'games_summary / judge_body (STATS bootstrap 20261273)', 'arena_identity / arena stage',
                       'play_game / check_game / check_times / _chunk (assembly check)',
                       'suite sources / build_suites / suite_checks (pinned exclusion files)',
                       'E1 build / pool / screen journals (bound, input digests)',
                       'e1-eval (_e1_eval_task, bound rows, recomputed verify)'],
}
VERDICTS = ('IDENTITY_FAIL', 'G0_FAIL', 'INVALID_INSUFFICIENT_E1P', 'INVALID_NO_PAIRS', 'CONFIRMED',
            'CONFIRMED (COST_EXCEEDED)', 'END_TACTICAL', 'WEAKER', 'NOT_CONFIRMED')


# --- contract -----------------------------------------------------------------------------------------------------

def contract_path(path, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def experiment_sha256(contract: dict) -> str:
    return digest({k: v for k, v in contract.items() if k != 'approved'})


def suite_path(label: str) -> str:
    return f'{SUITE_DIR}/O1-{label}.json'


def expected_config(side: str) -> dict:
    """The MCTSV8Agent attributes both factories must assemble at S400 (draft §1-3): TB_V2_VALUE with the S400 tree
    budget (``h7c_budget.BASE`` x 8), the frozen engine options; V9-D1's base without its own VCT2 veto."""
    from analysis import tb_v2_value
    from analysis.mcts_v8 import V8_DEFAULTS

    import h7c_budget as hb

    require(side in ('tested', 'opponent'), f'unknown side {side!r}')
    cfg = {**V8_DEFAULTS, **tb_v2_value.TB_V2_VALUE, **hb.budget(FACTOR)}
    if side == 'tested':
        cfg['root_vct2_check'] = False
    out = {k: cfg[k] for k in V8_DEFAULTS}
    out.update({f'option:{k}': v for k, v in tb_v2_value.ENGINE_OPTIONS.items()})
    return out


def expected_assembly(side: str) -> dict:
    from analysis import tb_v3, v9_d1

    cfg = expected_config(side)
    out = {'side': side, 'simulations': cfg['simulations'], 'tactical_simulations': cfg['tactical_simulations'],
           'root_vct2_check': cfg['root_vct2_check'], 'config_sha256': digest(cfg),
           'e4': {'attack': True, 'config_sha256': digest(dict(tb_v3.ATTACK))}}
    if side == 'tested':
        out['d1'] = {'check_budget': dict(v9_d1.CHECK_BUDGET), 'replay_k': v9_d1.REPLAY_K,
                     'max_children': v9_d1.TREE_MAX_CHILDREN, 'solver_cls': None}
    return out


def assembly_of(agent, side: str) -> dict:
    """What an assembled agent really carries (read from the objects, never from constants)."""
    from analysis.mcts_v8 import V8_DEFAULTS

    e4 = agent
    inner = getattr(e4, 'base', None)
    require(inner is not None, f'{side}: not an E4-v2 wrapped agent')
    out = {'side': side}
    if side == 'tested':
        d1 = inner
        require(hasattr(d1, 'd1_info') and getattr(d1, 'base', None) is not None, 'tested: no V9-D1 layer')
        out['d1'] = {'check_budget': dict(getattr(d1, 'check_budget', {})), 'replay_k': getattr(d1, 'replay_k', None),
                     'max_children': getattr(d1, 'max_children', None),
                     'solver_cls': None if getattr(d1, 'solver_cls', None) is None else repr(d1.solver_cls)}
        base = d1.base
    else:
        base = inner
    cfg = {k: getattr(base, k, None) for k in V8_DEFAULTS}
    cfg.update({'option:root_vcf_table': getattr(base, 'root_vcf_table', None)})
    e4_config = dict(getattr(e4, 'config', {}))
    out.update({'simulations': cfg['simulations'], 'tactical_simulations': cfg['tactical_simulations'],
                'root_vct2_check': cfg['root_vct2_check'], 'config_sha256': digest(cfg),
                'e4': {'attack': getattr(e4, 'attack', None), 'config_sha256': digest(e4_config)}})
    return {k: out[k] for k in ('side', 'simulations', 'tactical_simulations', 'root_vct2_check', 'config_sha256',
                                'e4', *(('d1',) if side == 'tested' else ()))}


def check_assembly(agent, side: str, expected: dict | None = None) -> dict:
    got = assembly_of(agent, side)
    want = expected if expected is not None else expected_assembly(side)
    require(_same(got, want), f'{side}: the assembled agent is not the contract S400 agent: {got} != {want}')
    return got


def _git_blob_sha(root: Path, commit: str, rel: str) -> str:
    data = subprocess.run(['git', 'show', f'{commit}:{rel}'], cwd=root, check=True, capture_output=True).stdout
    return hashlib.sha256(data).hexdigest()


def seed_file_identity(root: Path) -> dict:
    """Each seed-derivation file must be the same at every prior run commit (and now)."""
    out = {}
    for rel in SEED_FILES:
        shas = {stage: _git_blob_sha(root, commit, rel) for stage, commit in PRIOR_RUN_COMMITS.items()}
        require(len(set(shas.values())) == 1, f'{rel}: differs between the prior run commits {shas}')
        sha = next(iter(shas.values()))
        require(file_sha256(root / rel) == sha, f'{rel}: differs from the prior run commits')
        out[rel] = {'sha256': sha, 'run_commits': dict(PRIOR_RUN_COMMITS)}
    return out


def _prior(root: Path) -> dict:
    cpath = root / PRIOR_CONTRACT
    prior_c = json.loads(cpath.read_text(encoding='utf-8'))
    recs = {s: {'path': f'{PRIOR_DIR}/{s}.json', 'sha256': file_sha256(root / f'{PRIOR_DIR}/{s}.json')}
            for s in PRIOR_RECORDS}
    prep = json.loads((root / recs['prepare']['path']).read_text(encoding='utf-8'))
    judge = json.loads((root / recs['judge']['path']).read_text(encoding='utf-8'))
    arena = json.loads((root / recs['arena-a']['path']).read_text(encoding='utf-8'))
    require(judge['verdict'] == 'STRONGER', f'{PRIOR_ID} did not end STRONGER')
    return {'contract_id': PRIOR_ID, 'contract': {'path': PRIOR_CONTRACT, 'sha256': file_sha256(cpath)},
            'experiment_sha256': prep['experiment_sha256'], 'verdict': judge['verdict'], 'records': recs,
            'g0': {k: prep['g0_manifest'][k] for k in ('games', 'loser_plies', 'checked_plies')},
            'runtime_hash_cuda': arena['games']['identity']['runtime_hash'],
            'sources': prior_c['sources'], 'inputs': {k: prior_c['inputs'][k] for k in ('observe', 'd0')}}


def contract_body(root=ROOT, *, approved_all: bool = True) -> dict:
    from analysis import tb_v3, v9_d1

    root = Path(root)
    prior = _prior(root)
    sources = list(dict.fromkeys([*NEW_SOURCES, *(s['path'] for s in prior['sources']), *SEED_FILES]))
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {stage: bool(approved_all) for stage in STAGES},
        'purpose': ('Independent confirmation of V9-D-ARENA-1 STRONGER on a fresh sample: with the canonical models '
                    'and the same S400 budget, is V9-D1 still stronger than TB-V3 on new openings and a new E1 sample, '
                    'without tactical regression and within 1.5x the per-move time? CONFIRMED opens a separate '
                    'engine-version freeze step, never promotion'),
        'draft': {
            'path': DRAFT,
            'approved_date': '2026-12-07',
            'reviews': {'codex_draft': ['37bf7b2 BLOCK', '1b7e8ac BLOCK', '4317a21 PASS with minors']},
            'decisions': {
                '1_g0_again_and_environment_bound_to_prepare': True,
                '2_seeds': {'suites': [202612091, 202612092], 'arena': [9132, 9133],
                            'e1_sources': [202612101, 202612110], 'e1_control': 20261274, 'bootstrap': 20261273,
                            'prior_suites_excluded': ['O1-v9-a', 'O1-v9-b']},
                '3_e1_same_rule_plus_prior_manifest_excluded': True,
                '4_same_verdict_items_confirmed_not_confirmed_1200_pairs_no_extension': True,
                '5_workers_fixed_at_prepare_for_every_stage_and_resume': True,
                '6_confirmed_opens_a_separate_freeze_step': True,
                '7_agents_md_run_check_pattern_extended': True,
            },
        },
        'basis': {
            'v9_entry': {'path': 'docs/h7r/v9/V9-ENTRY-2.md',
                         'sha256': file_sha256(root / 'docs/h7r/v9/V9-ENTRY-2.md')},
            'prior_draft': {'path': 'docs/h7r/v9/V9-D-ARENA-1-draft.md',
                            'sha256': file_sha256(root / 'docs/h7r/v9/V9-D-ARENA-1-draft.md')},
            'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT)},
        },
        'prior': {k: prior[k] for k in ('contract_id', 'contract', 'experiment_sha256', 'verdict', 'records', 'g0',
                                        'runtime_hash_cuda')},
        'identity': {
            'tested_engine_hash': v9_d1.engine_hash(root),
            'opponent_engine_hash': tb_v3.ENGINE_HASH,
            'prior_sources': prior['sources'],
            'assembly': {side: expected_assembly(side) for side in ('tested', 'opponent')},
            'seed_files': seed_file_identity(root),
            'runtime_hash_cuda': prior['runtime_hash_cuda'],
            'cublas_workspace_config': 'must be unset',
            'environment': 'recorded at prepare; every later stage and resume re-collects it and compares',
        },
        'inputs': {'g0': prior['inputs'],
                   'e1_exclude': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in E1_EXCLUDE]},
        'engines': {
            'tested': {**v9_d1.identity(root), 'factor': FACTOR, 'factory': 'analysis.v9_d1.make_v9_d1_agent'},
            'opponent': {'engine_id': tb_v3.ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH, 'factor': FACTOR,
                         'factory': 'v9_d_arena.make_opponent (h7c_budget.make_budget_agent after the model check)'},
            'runtime': 'fast5 (CUDA runtime hash = identity.runtime_hash_cuda)',
        },
        'models': {'policy': MODELS['policy'], 'value': MODELS['value'], 'identity': dict(tb_v3.MODELS),
                   'rule': 'arena and E1: both sides require the canonical pair; G0: each recorded game with its own '
                           'models (identity matched)'},
        'g0': {'bundles': list(da.G0_BUNDLES), 'device': DEVICE, 'expected': prior['g0'],
               'seed_rule': 'run_mcts_v8_benchmark.derive_seed(game seed, loser side) (v9_observe replay)',
               'checks': 'V9-D-ARENA-1 §3 (G0-a, G0-b, G0-c, models), plus exact game keys and plies',
               'scope': "V9-D1's moves on the archived 518 games; the opponent path is covered by the assembly check",
               'max_mismatches': 0},
        'suites': {'order': [label for label, _ in seeds.SUITE_ORDER], 'seeds': dict(seeds.SUITE_ORDER),
                   'count': SUITE_COUNT, 'rule': SUITE_RULE, 'distinct_classes': True,
                   'exclude': {'suites': list(SOURCE_SUITES), 'contract_dirs': list(CONTRACT_DIRS),
                               'sources': [{'path': rel, 'sha256': file_sha256(root / rel)}
                                           for rel in suite_source_rels(root)],
                               'rule': 'exactly these files at these SHA-256 (fixed at approval); the folders are '
                                       'never listed again at run time'},
                   'paths': {label: suite_path(label) for label, _ in seeds.SUITE_ORDER}},
        'arena': {'stages': {k: {'suite': v[0], 'seed': v[1]} for k, v in ARENA.items()},
                  'pairs_per_suite': SUITE_COUNT, 'openings': 'the whole suite in its order, colours swapped',
                  'device': DEVICE, 'stats': STATS,
                  'strength': 'one-sided lower bound of P = score - 0.5 above 0 (opening unit, suites 50:50); '
                              'class-unit bounds reported'},
        'workers': {'default': DEFAULT_WORKERS, 'rule': 'operational value fixed at prepare (default 6, or the T-001 '
                                                        'sweep choice); every later pool stage and resume must use it'},
        'environment': {'epoch': ENV_EPOCH,
                        'fields': ['python', 'torch', 'cuda', 'cudnn', 'gpu', 'driver', 'torch flags',
                                   'torch intra-op / inter-op threads (intra-op pinned to 1 first, as the model '
                                   'loaders do)', *ENV_FLAGS, 'native binaries (fast4, fast5) and build_info.json'],
                        'rule': 'digest recorded at prepare; equiv, e1-build, arena-a/b and e1-eval re-collect it at '
                                'start and at resume, and every worker compares its own digest with it before its '
                                'first computation; a difference stops the stage',
                        'on_change': 'raise environment.epoch: a new experiment SHA, a recorded re-approval, a '
                                     'fresh prepare and G0'},
        'reuse': REUSE,
        'e1': {'sources': {'seeds': list(seeds.E1_SOURCE_SEED_LIST), 'games_per_batch': E1_BATCH_GAMES,
                           'max_batches': E1_MAX_BATCHES, 'engine': 'canonical S50, root_vct2_check=False'},
               'min_e1_p': E1_MIN_E1P, 'control_count': E1_CONTROL_COUNT, 'control_seed': seeds.E1_CONTROL_SEED,
               'runs_per_position': E1_RUNS, 'exclude_d4': list(E1_EXCLUDE), 'split': E1_SPLIT,
               'truth': 'h7r_budget2.truth_b2 (fast5, TRUTH_BUDGET, per-move timeout)',
               'arms': {'tested': 'V9-D1 S400', 'opponent': 'TB-V3 S400'},
               'unproven': 'e1_evaluate classification as in V9-D-ARENA-1: an unproven E1-P final earns no rescue, '
                           'recall counts runs whose pre-veto move is PROVEN_LOSS, an E1-C TIMEOUT without veto is '
                           'NO_VETO; no separate gate',
               'gate': {'unsound_witness': 'V9-D1: exactly 0', 'rescue_rate': 'V9-D1 >= TB-V3',
                        'veto_recall': 'V9-D1 >= TB-V3', 'false_veto': 'V9-D1 <= TB-V3',
                        'fractions': 'exact; no denominator on both sides = no regression, on one side = FAIL'}},
        'time': {'cap': TIME_CAP, 'formula': 'mean(V9-D1)/mean(TB-V3) and p95/p95 over every arena move '
                                             '(h7r_budget.percentile nearest-rank), cap on ratio_exact',
                 'keys': ['tested_v9_d1', 'opponent_tb_v3_s400'], 'over_cap': 'COST_EXCEEDED, recorded apart'},
        'verdicts': list(VERDICTS),
        'seeds': {'policy': seeds.POLICY, 'registered': seeds.REGISTERED},
        'stages': list(STAGES),
        'output': {**{s: f'{D}/{s}.json' for s in STAGES}, 'e1_manifest': f'{D}/e1_v9d1c_manifest.json',
                   'runs_dir': RUNS},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in sources],
        'scope': 'S400 vs S400 on the desktop GPU, canonical models; V9-D1 is never canonical; no frozen engine, '
                 'runtime, model, canonical, web or self-play change; CONFIRMED is not promotion',
    }


def load_contract(path=None, root=ROOT, stage=None, *, check_sources: bool = True) -> tuple[dict, str, str]:
    root = Path(root)
    cpath = contract_path(path, root)
    require(cpath.is_file(), f'{cpath}: confirmation contract missing')
    raw = cpath.read_text(encoding='utf-8')
    c = json.loads(raw)
    require(set(c) == KEYS and c.get('format') == FORMAT and c.get('contract_id') == CONTRACT_ID
            and c.get('status') == 'fixed', f'{cpath}: invalid {CONTRACT_ID} contract')
    require(set(c.get('approved', {})) == set(STAGES) and all(isinstance(v, bool) for v in c['approved'].values()),
            f'{cpath}: invalid approved stage map')
    if check_sources:
        for entry in c['sources']:
            actual = file_sha256(root / entry['path'])
            require(actual == entry['sha256'], f"{entry['path']}: source SHA mismatch ({actual[:12]} != "
                                               f"{entry['sha256'][:12]})")
    if stage is not None:
        require(stage in STAGES, f'unknown stage {stage!r}')
        require(c['approved'].get(stage) is True, f'{cpath}: stage {stage!r} is not approved')
    return c, hashlib.sha256(raw.encode('utf-8')).hexdigest(), experiment_sha256(c)


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def log_field(args, prefix: str) -> dict:
    return {'log_name': getattr(args, 'log_name', None) or f'{prefix}.log'}


def record_format(stage: str) -> str:
    return f'v9-d-confirm-{stage}-v1'


def committed_record(root: Path, rel: str, what: str, eid: str, *, require_committed: bool = True) -> dict:
    path = Path(root) / rel
    require(path.is_file(), f'{rel}: the {what} is missing')
    require(not require_committed or committed(path, root), f'{rel}: the {what} is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('contract_id') == CONTRACT_ID and rec.get('experiment_sha256') == eid,
            f'{rel}: the {what} is of another experiment')
    return rec


def _begin(args, root: Path, stage: str):
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    prev = committed_record(root, c['output'][PREVIOUS[stage]], f'{PREVIOUS[stage]} record', eid) \
        if stage in PREVIOUS else None
    out = root / c['output'][stage]
    require(not out.exists(), f'{out} exists: never overwritten')
    return c, sha, eid, prev, out


def _skip(args) -> bool:
    return bool(getattr(args, 'skip_runtime_for_tests', False))


def _device(args) -> str:
    device = getattr(args, 'device', DEVICE)
    if not _skip(args):
        b1.no_cublas()
        require(device == DEVICE, f'--device {device!r}: {CONTRACT_ID} runs on {DEVICE!r} only (desktop GPU)')
    return device


def _same(a, b) -> bool:
    return json.loads(json.dumps(a)) == json.loads(json.dumps(b))


# --- environment --------------------------------------------------------------------------------------------------

_ENV: dict = {}


def environment(root=ROOT) -> dict:
    """The run environment of this process, collected once before any model is loaded (draft §1-8).

    The intra-op thread count is first pinned to 1, as the policy and value loaders do (``threads=1``), so the
    parent and every spawned worker report the count the engine really runs with; the effective intra-op and
    inter-op counts are recorded (implementation review M2)."""
    if 'env' in _ENV:
        return _ENV['env']
    import platform
    import sysconfig

    import torch

    torch.set_num_threads(1)
    root = Path(root)
    suffix = sysconfig.get_config_var('EXT_SUFFIX') or '.so'
    native = {}
    for folder in ('src/rt30/native', 'src/rt30/vcfcore'):
        for path in sorted((root / folder).glob(f'*{suffix}')) + [root / folder / 'build_info.json']:
            if path.is_file():
                native[path.relative_to(root).as_posix()] = file_sha256(path)
    try:
        driver = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                capture_output=True, text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        driver = None
    cuda = torch.cuda.is_available()
    env = {
        'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0) if cuda else None,
        'driver': driver,
        'torch_flags': {'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                        'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
                        'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
                        'cudnn_allow_tf32': bool(torch.backends.cudnn.allow_tf32),
                        'matmul_allow_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
                        'float32_matmul_precision': torch.get_float32_matmul_precision()},
        'threads': {'intra_op': torch.get_num_threads(), 'inter_op': torch.get_num_interop_threads()},
        'env': {k: os.environ.get(k) for k in ENV_FLAGS},
        'native': native,
    }
    _ENV['env'] = env
    return env


def env_digest(args=None, root=ROOT) -> str:
    """The digest of this process's environment (tests pass a fixed value)."""
    fixed = getattr(args, 'env_digest_for_tests', None) if args is not None else None
    return fixed if fixed is not None else digest(environment(root))


def worker_env(cond) -> str:
    """A worker's own environment digest, compared with prepare's before its first computation.

    ``cond``: ``{'fixed': <digest for tests or None>, 'expected': <prepare's digest or None>}`` (``None`` or a bare
    digest is accepted for the fixed value alone)."""
    if not isinstance(cond, dict):
        cond = {'fixed': cond, 'expected': None}
    env = cond.get('fixed') if cond.get('fixed') is not None else digest(environment(ROOT))
    expected = cond.get('expected')
    require(expected is None or env == expected,
            f'worker environment mismatch ({env[:12]} != prepare {str(expected)[:12]}): nothing is computed')
    return env


def worker_cond(args, env: str) -> dict:
    return {'fixed': getattr(args, 'env_digest_for_tests', None), 'expected': env}


def check_stage_conditions(args, root: Path, prep: dict) -> tuple[int, str]:
    """A pool stage (or its resume) runs with prepare's worker count and environment, measured now."""
    workers = int(getattr(args, 'workers', DEFAULT_WORKERS))
    require(workers == prep['workers'], f'--workers {workers}: prepare fixed {prep["workers"]} for every stage')
    if not _skip(args):
        b1.no_cublas()
    now = env_digest(args, root)
    require(now == prep['environment']['digest'],
            f"the environment changed since prepare ({now[:12]} != {prep['environment']['digest'][:12]}): a new "
            'prepare and G0 are needed (new experiment SHA, re-approval)')
    return workers, now


# --- bound journals -----------------------------------------------------------------------------------------------

def load_bound_rows(path: Path, key: str, binding: dict, *, valid_keys: set | None = None, log=print) -> dict:
    """Rows of an interrupted run of exactly this binding (experiment, inputs, worker count, environment, ...).

    A torn last line is cut off (its task is computed again); any other unreadable line, a row with another
    binding or another worker environment, a key outside ``valid_keys`` or a key twice stops the stage."""
    done: dict = {}
    if not path.is_file():
        return done
    repair_final_newline(path, log)
    raw = path.read_bytes()
    lines = raw.split(b'\n')
    offset = 0
    for i, line in enumerate(lines):
        start = offset
        offset += len(line) + 1
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            require(i == len(lines) - 1 or not any(x.strip() for x in lines[i + 1:]),
                    f'{path}: unreadable line {i + 1} (not the last): refused')
            log(f'[v9-d-confirm] {path.name}: torn last line cut ({len(line)} bytes)', flush=True)
            with path.open('r+b') as handle:
                handle.truncate(start)
            break
        require(_same(row.get('binding'), binding),
                f'{path}: line {i + 1} has another binding (experiment, inputs, workers or environment): move the '
                'file away')
        require(row.get('env_digest') == binding.get('env_digest'),
                f'{path}: line {i + 1} was computed in another worker environment')
        require(valid_keys is None or row[key] in valid_keys, f'{path}: line {i + 1}: {key}={row[key]!r} outside '
                                                              'the inputs')
        require(row[key] not in done, f'{path}: duplicate {key}={row[key]!r}')
        done[row[key]] = row
    return done


def repair_final_newline(path: Path, log=print) -> None:
    """A journal whose last JSON object was written but not its newline (a crash between the two): add the newline,
    so the next append starts a new line (implementation review M3). A torn last line is left to the loaders."""
    if not path.is_file() or path.stat().st_size == 0:
        return
    raw = path.read_bytes()
    if raw.endswith(b'\n'):
        return
    tail = raw.rsplit(b'\n', 1)[-1]
    try:
        json.loads(tail)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return
    with path.open('ab') as handle:
        handle.write(b'\n')
    log(f'[v9-d-confirm] {path.name}: the complete last row had no newline; newline added', flush=True)


def _bound_writer(handle, binding: dict, done: dict, key: str, inputs: dict | None = None):
    """Append each finished row with its binding (and, with ``inputs``, the digest of the input it was computed
    from, so a resume can refuse a row whose upstream input changed)."""
    def keep(_, row):
        require(row.get('env_digest') == binding['env_digest'],
                f"a worker ran in another environment ({str(row.get('env_digest'))[:12]})")
        row = {**row, 'binding': binding}
        if inputs is not None:
            row['input_sha256'] = digest(inputs[row[key]])
        handle.write(json.dumps(row, separators=(',', ':')) + '\n')
        handle.flush()
        done[row[key]] = row
    return keep


def check_inputs(rows: dict, inputs: dict, name: str) -> None:
    """Resumed rows must have been computed from the inputs they would be computed from now."""
    for k, row in rows.items():
        if k in inputs:
            require(row.get('input_sha256') == digest(inputs[k]),
                    f'{name}: {k} was computed from another upstream input (it changed since): move the file away')


def publish_or_match(path: Path, body: dict, log=print) -> None:
    """Publish a stage output, or accept an uncommitted one an interrupted run already published when it equals
    what this run rebuilds (the stage record was not written yet: implementation review M5)."""
    if path.exists():
        require(_same(json.loads(path.read_text(encoding='utf-8')), body),
                f'{path} exists and differs from the rebuilt output: never overwritten')
        log(f'[v9-d-confirm] {path.name}: already published by an interrupted run and identical, kept', flush=True)
        return
    p1.publish(path, body)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


# --- agents -------------------------------------------------------------------------------------------------------

def make_side(side: str, policy: str, value: str, seed: int, device: str):
    """An agent of the contract's real factory path, refused before its first move unless its assembly is the
    contract's S400 agent (draft §1-3)."""
    agent = (da.make_tested(policy, value, seed, device, FACTOR) if side == 'tested'
             else da.make_opponent(policy, value, seed, device, FACTOR))
    check_assembly(agent, side)
    return agent


# --- G0 -----------------------------------------------------------------------------------------------------------

def build_g0_manifest(c: dict, root: Path) -> dict:
    """V9-D-ARENA-1's G0 manifest rebuilt from its SHA-pinned inputs (``da.build_g0_manifest`` on those inputs)."""
    manifest = da.build_g0_manifest({'inputs': c['inputs']['g0']}, root)
    got = {k: manifest[k] for k in ('games', 'loser_plies', 'checked_plies')}
    require(got == c['g0']['expected'], f"the G0 manifest is not {PRIOR_ID}'s: {got} != {c['g0']['expected']}")
    return manifest


def _equiv_task(t) -> dict:
    task, root, device, skip, cond = t
    env = worker_env(cond)  # before any model is loaded or move searched
    row = da._equiv_worker((task, root, device, skip))
    return {**row, 'env_digest': env}


def g0_completeness(rows: list[dict], manifest: dict) -> dict:
    """Exact game keys (no duplicate), each game's compared plies = its manifest plies, the manifest totals."""
    tasks = {t['game_key']: t for t in manifest['tasks']}
    keys = [r['game_key'] for r in rows]
    problems = []
    if len(keys) != len(set(keys)):
        problems.append(f'duplicate game keys: {sorted(k for k, n in Counter(keys).items() if n > 1)[:5]}')
    if set(keys) != set(tasks):
        problems.append(f'game keys differ from the manifest (missing {len(set(tasks) - set(keys))}, extra '
                        f'{len(set(keys) - set(tasks))})')
    plies = 0
    for r in rows:
        t = tasks.get(r['game_key'])
        if t is None:
            continue
        want = sorted(int(p) for p in t['plies'])
        got = [p['ply'] for p in r['plies']]
        plies += len(got)
        if got != want:
            problems.append(f"{r['game_key']}: compared plies differ from the manifest")
    if len(rows) != manifest['games'] or plies != manifest['loser_plies']:
        problems.append(f"totals {len(rows)} games / {plies} plies != {manifest['games']} / {manifest['loser_plies']}")
    return {'complete': not problems, 'problems': problems[:20], 'games': len(rows), 'plies': plies}


def judge_equiv(rows: list[dict], manifest: dict) -> dict:
    body = da.judge_equiv(rows, manifest['games'])
    comp = g0_completeness(rows, manifest)
    verdict = 'G0_PASS' if body['verdict'] == 'G0_PASS' and comp['complete'] else 'G0_FAIL'
    return {**body, 'verdict': verdict, 'completeness': comp}


# --- arena games --------------------------------------------------------------------------------------------------

def play_game(task: dict, make_agent=None) -> dict:
    """One game V9-D1 S400 (tested) vs TB-V3 S400 (``da.play_game``'s loop); both agents' assemblies are checked
    before the first move and recorded with the game, every move carries the factor read from its agent."""
    from renju import BLACK, Game, IllegalMove
    from run_mcts_v8_benchmark import derive_seed

    ctx = task['context']
    env = worker_env(ctx.get('env_cond'))  # before any agent is built
    make_agent = make_agent or (lambda side, s: make_side(side, ctx['policy'], ctx['value'], s, ctx['device']))
    seed, tested_color = task['seed'], task['tested_color']
    agents, assembly = {}, {}
    for side, engine in (('tested', TESTED_ENGINE), ('opponent', OPPONENT_ENGINE)):
        agent = make_agent(side, derive_seed(seed, side))
        assembly[side] = check_assembly(agent, side, ctx['assembly'][side])
        agents[side] = (agent, engine, assembly[side]['simulations'] // 50)
    game = Game()
    for move in task['opening']:
        game.play(*move)
    times, illegal = [], None
    started_game = perf_counter()
    while not game.done:
        side = 'tested' if game.to_play == tested_color else 'opponent'
        agent, engine, factor = agents[side]
        started = perf_counter()
        move = agent.select_move(game)
        seconds = perf_counter() - started
        route = getattr(getattr(agent, 'diagnostics', None), 'v8_route', '') or ''
        entry = {'ply': len(game.history), 'side': side, 'factor': factor, 'engine': engine, 'route': route,
                 'seconds': round(seconds, 5)}
        extra = da.tested_move_info(agent) if side == 'tested' else da.opponent_move_info(agent)
        if extra is not None:
            entry['d1' if side == 'tested' else 'vct2'] = extra
        times.append(entry)
        try:
            game.play(*move)
        except IllegalMove as exc:
            illegal = {'side': side, 'ply': len(game.history), 'color': 'black' if game.to_play == BLACK else 'white',
                       'move': [int(move[0]), int(move[1])], 'reason': str(exc)}
            break
    if illegal is not None:
        result = 'loss' if illegal['side'] == 'tested' else 'opponent_illegal'
    else:
        result = 'draw' if game.winner is None else 'win' if game.winner == tested_color else 'loss'
    return {'key': task['key'], 'signature': ctx['signature'], 'arm': ctx['arm'], 'pair': task['pair'], 'seed': seed,
            'tested_color': 'black' if tested_color == BLACK else 'white', 'opening_id': task['opening_id'],
            'result': result, 'winner': game.winner, 'length': len(game.history),
            'moves': [list(m) for m in game.history], 'illegal': illegal, 'truncated': False, 'move_times': times,
            'assembly': assembly, 'env_digest': env,
            'game_seconds': round(perf_counter() - started_game, 2)}


def _chunk(tasks: list[dict]) -> list[dict]:
    if not tasks or not tasks[0]['context'].get('skip_runtime'):
        import h7r_budget2 as b2
        b2.install_and_verify_fast5()
    return [play_game(t) for t in tasks]


def check_times(game: dict, task: dict) -> None:
    """Every move after the opening carries its time, its side (by colour), its side's engine and the factor its
    agent's recorded assembly gives (S400 = 8)."""
    import math

    from renju import BLACK

    times = game.get('move_times')
    first = len(task['opening'])
    end = game['length'] + (1 if game.get('illegal') else 0)
    require(isinstance(times, list) and [t.get('ply') for t in times] == list(range(first, end)),
            f"{game['key']}: a move without its time (the times do not cover plies {first}-{end - 1})")
    tested_parity = 0 if task['tested_color'] == BLACK else 1
    for t in times:
        side = 'tested' if t['ply'] % 2 == tested_parity else 'opponent'
        engine = TESTED_ENGINE if side == 'tested' else OPPONENT_ENGINE
        factor = game['assembly'][side]['simulations'] // 50
        require(t.get('side') == side and t.get('engine') == engine and t.get('factor') == factor == FACTOR,
                f"{game['key']} ply {t['ply']}: the time is not the {side} side's ({engine} S{50 * FACTOR})")
        s = t.get('seconds')
        require(isinstance(s, (int, float)) and math.isfinite(s) and s >= 0, f"{game['key']} ply {t['ply']}: seconds")


def check_game(game: dict, tasks_by_key: dict, arm_name: str, sig: str, assembly: dict, env: str) -> None:
    import h7r_eval as cli

    task = tasks_by_key.get(game.get('key'))
    require(task is not None, f"{game.get('key')}: not a game of this arena stage")
    cli.check_games([game], [task], arm_name, sig)
    require(_same(game.get('assembly'), assembly), f"{game['key']}: the agents were not the contract S400 agents")
    require(game.get('env_digest') == env, f"{game['key']}: played in another worker environment")
    check_times(game, task)


def games_summary(games: list[dict], openings: list[dict], stats: dict) -> dict:
    from hybrid import h7r_eval as ev

    table = ev.pair_table(games, openings)
    res = Counter(g['result'] for g in games)
    return {'pairs': len(table['pairs']), 'results': dict(res), 'tested_illegal': table['tested_illegal'],
            'opponent_illegal_pairs': table['opponent_illegal_pairs'], 'valid': table['valid'],
            'mean_length': round(sum(g['length'] for g in games) / len(games), 2),
            'summary': ev.arm_summary(table, stats)}


def arena_identity(c: dict, eid: str, stage: str, suite: dict, seed: int, device: str, git: dict, workers: int,
                   env: str, runtime_hash: str | None) -> dict:
    return {'format': 'v9-d-confirm-games-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'stage': stage,
            'suite': suite, 'pairs': SUITE_COUNT, 'seed': seed,
            'tested': {'engine_id': TESTED_ENGINE, 'engine_hash': c['engines']['tested']['engine_hash']},
            'opponent': {'engine_id': OPPONENT_ENGINE, 'engine_hash': c['engines']['opponent']['engine_hash']},
            'assembly': c['identity']['assembly'], 'models': c['models']['identity'], 'runtime_hash': runtime_hash,
            'device': device, 'workers': workers, 'env_digest': env, 'git': git}


def arm_of(stage: str, seed: int) -> dict:
    return {'name': f'{stage}_V9-D1_vs_TB-V3_S{50 * FACTOR}_confirm', 'seed': seed}


def stage_openings(root: Path, srec: dict, label: str) -> tuple[dict, list[dict]]:
    from hybrid import h7r_openings as op

    ref = srec['suites'][label]
    path = root / ref['path']
    require(path.is_file() and file_sha256(path) == ref['sha256'] and committed(path, root),
            f"{ref['path']}: not the committed suite of the suites record")
    body = json.loads(path.read_text(encoding='utf-8'))
    op.check_suite(body)
    require(body['count'] == SUITE_COUNT, f"{ref['path']}: not {SUITE_COUNT} openings")
    return {'name': f'O1-{label}', 'path': ref['path'], 'sha256': ref['sha256']}, body['openings']


# --- suites -------------------------------------------------------------------------------------------------------

def suite_source_rels(root: Path) -> list[str]:
    """The exclusion files at contract-writing time: the named suites and the committed JSON of the contract folders
    (untracked files never enter). The contract pins this list with SHA-256; stages read only the pinned list."""
    rels = [f'{SUITE_DIR}/{name}.json' for name in SOURCE_SUITES]
    for folder in CONTRACT_DIRS:
        require((root / folder).is_dir(), f'{folder}: an exclusion folder of the contract is missing')
        rels += [p.relative_to(root).as_posix() for p in sorted((root / folder).glob('*.json')) if committed(p, root)]
    for rel in rels:
        require(committed(root / rel, root), f'{rel}: an exclusion file is not committed')
    return rels


def suite_sources(root: Path, c: dict) -> list[dict]:
    """The exclusion sources: exactly the files the contract pinned, each at its pinned SHA-256 (the folders are not
    listed again, so a file added or changed after approval cannot enter: implementation review M1)."""
    import h7r_dev_suites as ds

    out = []
    for ref in c['suites']['exclude']['sources']:
        require(file_sha256(root / ref['path']) == ref['sha256'] and committed(root / ref['path'], root),
                f"{ref['path']}: not the committed exclusion file the contract pinned")
        out.append(ds.source(root, ref['path']))
    return out


def build_suites(srcs: list[dict], count: int = SUITE_COUNT) -> dict:
    import h7r_dev_suites as ds

    from hybrid import h7r_openings as op

    base = ds.excluded_classes(srcs)
    out, extra = {}, set()
    for label_, seed in seeds.SUITE_ORDER:
        require(seed in seeds.SUITE_SEEDS, f'{seed}: not a registered {seeds.POLICY} suite seed')
        body = op.build_suite(SUITE_RULE, count, seed, exclude_classes=base | extra, distinct_classes=True)
        body['seed_policy'] = seeds.POLICY
        out[label_] = body
        extra |= {o['class_id'] for o in body['openings']}
    return {'suites': out, 'base_classes': len(base)}


def suite_checks(srcs: list[dict], suites: dict, count: int = SUITE_COUNT) -> tuple[dict, list[str]]:
    from hybrid import h7r_openings as op

    three = [m for s in srcs for m in s['moves'] if len(m) == 3]
    overlaps, bad = {}, []
    for label_, body in suites.items():
        by_source = op.overlap(body['openings'], {s['path']: s['moves'] for s in srcs if s['moves']})
        overlaps[label_] = {'by_source_class_id_total': sum(v['class_id'] for v in by_source.values()),
                            'by_source_history_id_total': sum(v['history_id'] for v in by_source.values()),
                            'prefix_of_3_move_openings': op.prefix_overlap(body['openings'], three)}
        if body['count'] != count or len({o['class_id'] for o in body['openings']}) != count:
            bad.append(f'O1-{label_}: not {count} distinct symmetry classes')
        bad += [f'O1-{label_} shares {v["class_id"]} class_id(s) with {p}' for p, v in by_source.items()
                if v['class_id']]
    (la, _), (lb, _) = seeds.SUITE_ORDER
    a, b = suites[la], suites[lb]
    cross = {'class_id': len({o['class_id'] for o in a['openings']} & {o['class_id'] for o in b['openings']}),
             'history_id': len({o['history_id'] for o in a['openings']} & {o['history_id'] for o in b['openings']})}
    overlaps[f'{la}_vs_{lb}'] = cross
    if any(cross.values()):
        bad.append(f'O1-{la} vs O1-{lb} overlap {cross}')
    return overlaps, bad


def check_suites_record(root: Path, rec: dict, c: dict) -> None:
    """The recorded exclusion sources are exactly the contract's pinned list (paths and SHA-256), unchanged; the
    deterministic rebuild gives the same suites and files."""
    import h7r_dev_suites as ds

    want = [(r['path'], r['sha256']) for r in c['suites']['exclude']['sources']]
    got = [(r['path'], r['sha256']) for r in rec['sources']]
    require(got == want, f'the recorded exclusion sources are not the contract list (missing '
                         f'{sorted(set(want) - set(got))[:5]}, extra {sorted(set(got) - set(want))[:5]})')
    srcs = []
    for ref in rec['sources']:
        require(file_sha256(root / ref['path']) == ref['sha256'], f"{ref['path']} changed since the build")
        srcs.append(ds.source(root, ref['path']))
    rebuilt = build_suites(srcs)
    _, bad = suite_checks(srcs, rebuilt['suites'])
    require(not bad, f'suite check failed: {bad}')
    require(set(rec['suites']) == {label_ for label_, _ in seeds.SUITE_ORDER}, 'the record has other suites')
    for label_, meta in rec['suites'].items():
        require(meta.get('path') == suite_path(label_),
                f"suites: {label_} is recorded at {meta.get('path')!r}, not its output {suite_path(label_)}")
        disk = json.loads((root / meta['path']).read_text(encoding='utf-8'))
        require(file_sha256(root / meta['path']) == meta['sha256'] and disk == rebuilt['suites'][label_],
                f"{meta['path']}: differs from the record or the deterministic rebuild")


# --- E1 -----------------------------------------------------------------------------------------------------------

def _load_excluded_d4(root: Path, c: dict) -> set:
    import h7r_budget2 as b2

    out = set()
    for ref in c['inputs']['e1_exclude']:
        path = root / ref['path']
        require(file_sha256(path) == ref['sha256'], f"{ref['path']}: E1 exclusion manifest changed")
        for p in json.loads(path.read_text(encoding='utf-8'))['positions']:
            out.add(b2._d4_canonical(p['history']))
    return out


def _e1_source_task(t) -> dict:
    import h7r_budget2 as b2

    *task, cond = t
    env = worker_env(cond)
    return {**b2._play_e1_source_game(tuple(task)), 'env_digest': env}


def _e1_screen_task(t) -> dict:
    import h7r_budget2 as b2

    pos, cond = t
    env = worker_env(cond)
    return {**b2._screen_task(pos), 'env_digest': env}


def _e1_pool_task(t) -> dict:
    import h7r_budget2 as b2

    *task, cond = t
    env = worker_env(cond)
    return {**b2._pool_task(tuple(task)), 'env_digest': env}


def _e1_eval_task(t) -> dict:
    import h7r_budget2 as b2

    position, arm, policy, value, device, cond = t
    env = worker_env(cond)
    b2.install_and_verify_fast5()
    side = 'tested' if arm == 'v9_d1' else 'opponent'
    row = b2.evaluate_position_b2(position, lambda s: make_side(side, policy, value, s, device), arm)
    return {**row, 'env_digest': env}


def e1_eval_binding(eid: str, msha: str, arm: str, c: dict, workers: int, env: str) -> dict:
    eng = c['engines']['tested' if arm == 'v9_d1' else 'opponent']
    return {'stage': 'e1-eval', 'experiment_sha256': eid, 'manifest_sha256': msha, 'arm': arm,
            'engine_id': eng['engine_id'], 'engine_hash': eng['engine_hash'], 'workers': workers, 'env_digest': env}


def check_e1_rows(rows_by_key: dict, positions: list[dict], arm: str) -> list[dict]:
    """Both arms cover exactly the manifest positions, each row is of its arm with the position's three run seeds."""
    keys = [p['key'] for p in positions]
    require(set(rows_by_key) == set(keys), f'e1-eval {arm}: the rows do not cover exactly the manifest positions')
    ordered = []
    for p in positions:
        row = rows_by_key[p['key']]
        require(row.get('arm') == arm, f"e1-eval {arm}: {p['key']} is a row of arm {row.get('arm')!r}")
        seeds_run = [r['seed'] for r in row['runs']]
        require(seeds_run == list(p['e1_seeds']) and len(seeds_run) == E1_RUNS,
                f"e1-eval {arm}: {p['key']} does not carry its {E1_RUNS} run seeds")
        ordered.append(row)
    return ordered


def summarize_arm(ordered: list[dict], positions: list[dict]) -> dict:
    from e1_evaluate import summarize

    truths_of = {p['key']: {**p['truths'], **row['truths_added']} for p, row in zip(positions, ordered)}
    s = summarize(ordered, truths_of)
    return {'metrics': s['metrics'], 'outcomes': s['outcomes'], 'cost': s['cost']}


# --- verdict ------------------------------------------------------------------------------------------------------

def label(bounds: dict) -> str:
    return 'CONFIRMED' if bounds['lower_one_sided'] > 0 else 'WEAKER' if bounds['upper_one_sided'] < 0 \
        else 'NOT_CONFIRMED'


def verdict_of(strength: str, illegal_ok: bool, e1_ok: bool, time_ok: bool) -> str:
    """§7 (fixed before any result)."""
    if strength == 'CONFIRMED':
        if illegal_ok and e1_ok:
            return 'CONFIRMED' if time_ok else 'CONFIRMED (COST_EXCEEDED)'
        return 'END_TACTICAL'
    return strength


NEXT_STEP = {
    'CONFIRMED': 'a separate V9-D1 engine-version freeze step (own task, user approval); never promotion',
    'CONFIRMED (COST_EXCEEDED)': 'the user decides whether to open the freeze step',
    'END_TACTICAL': 'END: V9-D1 is not frozen (failed items recorded)',
    'WEAKER': 'END: V9-D1 is not frozen; no re-judgement on pooled data; the user chooses the next candidate',
    'NOT_CONFIRMED': 'END: V9-D1 is not frozen; no re-judgement on pooled data; the user chooses the next candidate',
    'INVALID_NO_PAIRS': 'END without judgement (a suite has no scorable pair)',
}


def judge_body(tables: dict, times: dict, gate: dict, stats: dict = STATS) -> dict:
    """``tables``: suite name -> h7r_eval.pair_table. INVALID_NO_PAIRS before any bootstrap; else the stratified
    bounds with this contract's ``stats`` (bootstrap seed 20261273), the four items and the verdict."""
    tested_illegal = sum(t['tested_illegal'] for t in tables.values())
    opp_illegal = sum(len(t['opponent_illegal_pairs']) for t in tables.values())
    units = {name: len(t['pairs']) for name, t in tables.items()}
    if len(tables) != 2 or any(n == 0 for n in units.values()):
        return {'P': None, 'reading': None, 'units': units, 'sensitivity_class_level': None,
                'tested_illegal': tested_illegal, 'opponent_illegal_pairs': opp_illegal, 'items': {},
                'cost_exceeded': not da.within_time_cap(times) if times else None, 'verdict': 'INVALID_NO_PAIRS',
                'next_step': NEXT_STEP['INVALID_NO_PAIRS']}
    strata = {name: [(p['pair_score'], 0.5, p['class_id']) for p in t['pairs']] for name, t in tables.items()}
    boot = stats['bootstrap']
    main = p1.stratified_bounds(strata, boot['samples'], boot['seed'], stats['alpha_one_sided'], unit='opening')
    sens = p1.stratified_bounds(strata, boot['samples'], boot['seed'], stats['alpha_one_sided'], unit='class')
    strength = label(main['P'])
    illegal_key = 'illegal: V9-D1 0 and opponent illegal pairs 0'
    time_key = f'time: mean and p95 ratio <= {TIME_CAP}'
    items = {'strength: P lower bound > 0': strength == 'CONFIRMED',
             illegal_key: tested_illegal == 0 and opp_illegal == 0,
             'E1 gate': gate['verdict'] == 'PASS',
             time_key: da.within_time_cap(times)}
    verdict = verdict_of(strength, items[illegal_key], items['E1 gate'], items[time_key])
    return {'P': main['P'], 'reading': strength, 'units': main['units'],
            'sensitivity_class_level': {'P': sens['P'], 'reading': label(sens['P']), 'units': sens['units']},
            'tested_illegal': tested_illegal, 'opponent_illegal_pairs': opp_illegal, 'items': items,
            'cost_exceeded': not da.within_time_cap(times), 'verdict': verdict, 'next_step': NEXT_STEP[verdict]}


# --- stages -------------------------------------------------------------------------------------------------------

def _run_frozen_check(root: Path) -> dict:
    env = {**os.environ, 'PYTHONPATH': str(root / 'src')}
    proc = subprocess.run([sys.executable, str(root / 'scripts/check_track_b_frozen.py')], cwd=root, env=env,
                          capture_output=True, text=True)
    require(proc.returncode == 0, f'check_track_b_frozen.py failed:\n{proc.stdout}\n{proc.stderr}')
    return {'passed': True, 'lines': proc.stdout.strip().splitlines()[-3:]}


def identity_items(args, c: dict, root: Path) -> tuple[dict, dict]:
    """Draft §1 checks 1-7 (8, the environment, is recorded apart). Returns (items, details)."""
    from analysis import tb_v3, v9_d1

    skip = _skip(args)
    items, details = {}, {}
    prior = c['prior']
    ok = file_sha256(root / prior['contract']['path']) == prior['contract']['sha256']
    for ref in prior['records'].values():
        ok = ok and file_sha256(root / ref['path']) == ref['sha256'] and committed(root / ref['path'], root)
    items['1 prior contract and evidence unchanged'] = bool(ok)
    items['1b suite exclusion files = the pinned list'] = all(
        (root / r['path']).is_file() and file_sha256(root / r['path']) == r['sha256']
        and committed(root / r['path'], root) for r in c['suites']['exclude']['sources'])
    srcs_ok = all(file_sha256(root / s['path']) == s['sha256'] for s in c['identity']['prior_sources'])
    items['2 engine hashes and the prior 31 sources'] = (
        v9_d1.engine_hash(root) == c['identity']['tested_engine_hash'] == c['engines']['tested']['engine_hash']
        and tb_v3.ENGINE_HASH == c['identity']['opponent_engine_hash'] and srcs_ok)
    factory = getattr(args, 'factory_for_tests', None)
    try:
        if factory is None:
            for side in ('tested', 'opponent'):
                agent = make_side(side, str(root / MODELS['policy']), str(root / MODELS['value']), 1, DEVICE)
                details[f'assembly_{side}'] = check_assembly(agent, side, c['identity']['assembly'][side])
        else:
            for side in ('tested', 'opponent'):
                details[f'assembly_{side}'] = check_assembly(factory(side), side, c['identity']['assembly'][side])
        items['3 assembled agents of the real factory path'] = True
    except (ValueError, RuntimeError) as exc:
        details['assembly_error'] = str(exc)
        items['3 assembled agents of the real factory path'] = False
    items['4 seed-derivation files = the prior run commits'] = all(
        file_sha256(root / rel) == ref['sha256'] for rel, ref in c['identity']['seed_files'].items())
    if skip:
        items['5 canonical models'] = True
        items['6 fast5 bound and the CUDA runtime hash'] = True
        details['runtime'] = 'skipped for tests'
    else:
        from analysis import tb_v3_fast5
        try:
            details['models'] = da.check_models(c, root)
            items['5 canonical models'] = True
        except ValueError as exc:
            details['models_error'] = str(exc)
            items['5 canonical models'] = False
        rhash = tb_v3_fast5.runtime_hash(DEVICE)
        details['runtime_hash_cuda'] = rhash
        items['6 fast5 bound and the CUDA runtime hash'] = rhash == c['identity']['runtime_hash_cuda']
    items['7 CUBLAS_WORKSPACE_CONFIG unset'] = os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None
    return items, details


def prepare(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'prepare')
    guard = Guard(root, contract_path(args.contract, root), c, [r['path'] for r in c['prior']['records'].values()])
    workers = int(getattr(args, 'workers', DEFAULT_WORKERS))
    require(workers >= 1, '--workers must be positive')
    env = None if _skip(args) else environment(root)  # before any model is loaded in this process
    edigest = env_digest(args, root)
    frozen = {'passed': True, 'skipped_for_tests': True}
    rt = da._runtime(args)
    if not _skip(args):
        frozen = _run_frozen_check(root)
    conflicts = seeds.conflicts(root)
    require(not any(conflicts.values()), f'seed registry conflicts: {conflicts}')
    items, details = identity_items(args, c, root)
    verdict = None if all(items.values()) else 'IDENTITY_FAIL'
    g0 = None
    if verdict is None:
        manifest = build_g0_manifest(c, root)
        runs = root / RUNS
        runs.mkdir(parents=True, exist_ok=True)
        mpath = runs / 'g0-manifest.json'
        mpath.write_text(json.dumps({'experiment_sha256': eid, **manifest}, separators=(',', ':')) + '\n',
                         encoding='utf-8')
        g0 = {'path': mpath.relative_to(root).as_posix(), 'sha256': file_sha256(mpath), 'games': manifest['games'],
              'loser_plies': manifest['loser_plies'], 'checked_plies': manifest['checked_plies']}
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), **stamp(sha, eid, guard.check()),
           'verdict': verdict, 'identity': items, 'identity_details': details, 'workers': workers,
           'environment': {'digest': edigest, 'collected': env}, 'frozen': frozen, 'fast5': rt,
           'seed_conflicts': conflicts, 'g0_manifest': g0}
    p1.publish(out, rec)
    log(f"[v9-d-confirm] prepare: {'IDENTITY_FAIL ' + str([k for k, v in items.items() if not v]) if verdict else 'ok'}"
        f', workers {workers}, environment {edigest[:12]}', flush=True)
    return rec


def _prepare_record(root: Path, c: dict, eid: str) -> dict:
    prep = committed_record(root, c['output']['prepare'], 'prepare record', eid)
    require(prep.get('verdict') is None, f"prepare ended {prep.get('verdict')}: the contract stops (§7)")
    return prep


def unit_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'unit')
    _prepare_record(root, c, eid)
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['prepare']])
    rt = da._runtime(args)
    started = perf_counter()
    names = getattr(args, 'test_modules', None) or ['tests.test_v9_d1', 'tests.test_v9_d_confirm']
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TestResult()
    suite.run(result)
    passed = result.wasSuccessful() and result.testsRun > 0
    require(passed, f'unit tests failed: failures={result.failures} errors={result.errors}')
    rec = {'format': record_format('unit'), **log_field(args, 'unit'), **stamp(sha, eid, guard.check()),
           'fast5': rt, 'modules': list(names), 'tests_run': result.testsRun, 'failures': len(result.failures),
           'errors': len(result.errors), 'passed': passed, 'seconds': round(perf_counter() - started, 3)}
    p1.publish(out, rec)
    return rec


def _load_g0_manifest(root: Path, prep: dict, eid: str) -> dict:
    ref = prep['g0_manifest']
    mpath = root / ref['path']
    require(mpath.is_file() and file_sha256(mpath) == ref['sha256'], 'g0-manifest.json SHA mismatch')
    body = json.loads(mpath.read_text(encoding='utf-8'))
    require(body.get('experiment_sha256') == eid, 'g0-manifest.json is of another experiment')
    return body


def equiv(args, root=ROOT, log=print) -> dict:
    import v9_d0
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'equiv')
    device = _device(args)
    prep = _prepare_record(root, c, eid)
    workers, env = check_stage_conditions(args, root, prep)
    manifest = _load_g0_manifest(root, prep, eid)
    model_files = sorted({f"{t['item'][k]}" for t in manifest['tasks'] for k in ('policy_path', 'value_path')})
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['prepare'], c['output']['unit']] + ([] if _skip(args) else model_files))
    rt = da._runtime(args)
    msha = prep['g0_manifest']['sha256']
    tasks = manifest['tasks']
    runs = root / RUNS
    partial, final = runs / 'equiv.partial.jsonl', runs / 'equiv.jsonl'
    binding = {'stage': 'equiv', 'experiment_sha256': eid, 'manifest_sha256': msha, 'workers': workers,
               'env_digest': env}
    done = load_bound_rows(partial, 'game_key', binding, valid_keys={t['game_key'] for t in tasks}, log=log)
    cond = worker_cond(args, env)
    todo = [(t, str(root), device, _skip(args), cond) for t in tasks if t['game_key'] not in done]
    log(f'[v9-d-confirm] equiv: {len(tasks)} games, {len(done)} resumed, {len(todo)} to run, {workers} workers',
        flush=True)
    worker = getattr(args, 'equiv_worker_for_tests', None) or _equiv_task
    started = perf_counter()
    if todo:
        with partial.open('a', encoding='utf-8') as handle, da._pool(args, workers) as pool:
            run_chunks(pool, worker, todo, Progress('v9-d-confirm-equiv', len(todo), 'games'), lambda _: 1,
                       unit_name='games', on_result=_bound_writer(handle, binding, done, 'game_key'))
    rows = [done[t['game_key']] for t in tasks]
    v9_d0.write_final_rows(final, rows)
    body = judge_equiv(rows, manifest)
    rec = {'format': record_format('equiv'), **log_field(args, 'equiv'), **stamp(sha, eid, guard.check()),
           'device': device, 'workers': workers, 'env_digest': env, 'fast5': rt, 'g0_manifest_sha256': msha,
           'jsonl': final.relative_to(root).as_posix(), 'jsonl_sha256': file_sha256(final),
           'wall_seconds': round(perf_counter() - started, 1), **body}
    p1.publish(out, rec)
    log(f"[v9-d-confirm] equiv: {body['verdict']} {body['mismatches']} complete={body['completeness']['complete']}",
        flush=True)
    return rec


def suites_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, prev, out = _begin(args, root, 'suites')
    require(prev.get('verdict') == 'G0_PASS', f"equiv ended {prev.get('verdict')}: the arena is not opened")
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['equiv']])
    for label_, _ in seeds.SUITE_ORDER:
        require(not ((root / suite_path(label_)).exists() and committed(root / suite_path(label_), root)),
                f'{suite_path(label_)} is already committed')
    srcs = suite_sources(root, c)
    built = build_suites(srcs)
    overlaps, bad = suite_checks(srcs, built['suites'])
    require(not bad, f'suite checks failed: {bad}')
    meta = {}
    for label_, seed in seeds.SUITE_ORDER:
        rel = suite_path(label_)
        publish_or_match(root / rel, built['suites'][label_], log)
        meta[label_] = {'path': rel, 'sha256': file_sha256(root / rel), 'seed': seed,
                        'count': built['suites'][label_]['count']}
    rec = {'format': record_format('suites'), **log_field(args, 'suites'), **stamp(sha, eid, guard.check()),
           'seed_policy': seeds.POLICY, 'order': [label_ for label_, _ in seeds.SUITE_ORDER],
           'sources': [{'path': s['path'], 'sha256': s['sha256'], 'kind': s['kind']} for s in srcs],
           'excluded_base_classes': built['base_classes'], 'suites': meta, 'overlaps': overlaps}
    p1.publish(out, rec)
    return rec


def e1_build(args, root=ROOT, log=print) -> dict:
    import h7r_budget2 as b2
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'e1-build')
    prep = _prepare_record(root, c, eid)
    mpath = root / c['output']['e1_manifest']
    require(not (mpath.exists() and committed(mpath, root)), f'{mpath} is already committed')
    device = _device(args)
    workers, env = check_stage_conditions(args, root, prep)
    cond = worker_cond(args, env)
    guard = Guard(root, contract_path(args.contract, root), c,
                  [MODELS['policy'], MODELS['value'], c['output']['suites'], *E1_EXCLUDE])
    da.check_models(c, root)
    rt = b2.install_and_verify_fast5()
    excluded_d4 = _load_excluded_d4(root, c)
    src_dir = root / RUNS / 'e1-source'
    src_dir.mkdir(parents=True, exist_ok=True)
    policy, value = str(root / MODELS['policy']), str(root / MODELS['value'])
    base = {'experiment_sha256': eid, 'exclude_sha256': digest(c['inputs']['e1_exclude']),
            'models': digest(c['models']['identity']), 'workers': workers, 'env_digest': env}
    pfile = src_dir / 'pool-cache.jsonl'
    pbind = {**base, 'kind': 'pool'}
    pcache = load_bound_rows(pfile, 'key', pbind, log=log)
    batches, batch_meta, built = [], [], None
    for b_idx, b_seed in enumerate(seeds.E1_SOURCE_SEED_LIST, 1):
        gfile = src_dir / f'batch-{b_idx}-seed{b_seed}.jsonl'
        gbind = {**base, 'kind': 'source', 'batch_seed': b_seed}
        done = load_bound_rows(gfile, 'game_index', gbind, valid_keys=set(range(E1_BATCH_GAMES)), log=log)
        todo = [(b_seed, i, policy, value, device, cond) for i in range(E1_BATCH_GAMES) if i not in done]
        if todo:
            with gfile.open('a', encoding='utf-8') as fh, da._pool(args, workers) as pool:
                run_chunks(pool, _e1_source_task, todo, Progress(f'v9c-e1src-b{b_idx}', len(todo), 'games'),
                           lambda _: 1, unit_name='games', on_result=_bound_writer(fh, gbind, done, 'game_index'))
        games = [done[i] for i in range(E1_BATCH_GAMES)]
        positions = [p for g in games for p in g['tree_positions']]
        sfile = src_dir / f'batch-{b_idx}-screen.jsonl'
        sbind = {**base, 'kind': 'screen', 'batch_seed': b_seed}
        by_key = {p['key']: p for p in positions}
        sdone = load_bound_rows(sfile, 'key', sbind, valid_keys=set(by_key), log=log)
        check_inputs(sdone, by_key, sfile.name)
        stodo = [(p, cond) for p in positions if p['key'] not in sdone]
        if stodo:
            with sfile.open('a', encoding='utf-8') as fh, da._pool(args, workers) as pool:
                run_chunks(pool, _e1_screen_task, stodo, Progress(f'v9c-e1scr-b{b_idx}', len(stodo), 'positions'),
                           lambda _: 1, unit_name='positions',
                           on_result=_bound_writer(fh, sbind, sdone, 'key', by_key))
        sfile.touch()
        batches.append({'batch_seed': b_seed, 'screened': [sdone[p['key']] for p in positions]})
        batch_meta.append({'batch': b_idx, 'seed': b_seed, 'games': len(games), 'tree_positions': len(positions),
                           'games_sha256': file_sha256(gfile), 'screen_sha256': file_sha256(sfile)})

        def pool_batch(new_losses: list[dict], _b: int = b_idx) -> dict:
            wanted = {pos['key']: pos for pos in new_losses}
            check_inputs({k: pcache[k] for k in wanted if k in pcache}, wanted, pfile.name)
            ptodo = [(pos, policy, value, device, cond) for pos in new_losses if pos['key'] not in pcache]
            if ptodo:
                with pfile.open('a', encoding='utf-8') as fh, da._pool(args, workers) as pool:
                    run_chunks(pool, _e1_pool_task, ptodo, Progress(f'v9c-e1pool-b{_b}', len(ptodo), 'positions'),
                               lambda _: 1, unit_name='positions',
                               on_result=_bound_writer(fh, pbind, pcache, 'key', wanted))
            return {pos['key']: pcache[pos['key']] for pos in new_losses}

        built = b2.build_e1_manifest_from_batches(batches, excluded_d4=excluded_d4, pool_batch_fn=pool_batch,
                                                  control_seed=c['e1']['control_seed'], min_e1_p=E1_MIN_E1P,
                                                  control_count=E1_CONTROL_COUNT)
        log(f"[v9-d-confirm] e1-build batch {b_idx}/{E1_MAX_BATCHES} (seed {b_seed}): "
            f"E1-P={built['e1_p_found']}/{E1_MIN_E1P}", flush=True)
        if built['status'] == 'READY':
            break
    manifest_sha = None
    if built['status'] == 'READY':
        manifest = {**built['manifest'], 'split': E1_SPLIT,
                    'policy': {k: c['models']['identity'][k]
                               for k in ('policy_checkpoint_sha256', 'policy_metadata_sha256')},
                    'git_commit': guard.start['git']['commit'], 'git_dirty': False}
        publish_or_match(mpath, manifest, log)
        manifest_sha = file_sha256(mpath)
    else:
        require(not mpath.exists(), f'{mpath} exists although the sample is not READY')
    status = built['status']
    rec = {'format': record_format('e1-build'), **log_field(args, 'e1-build'), **stamp(sha, eid, guard.check()),
           'status': status, 'verdict': 'INVALID_INSUFFICIENT_E1P' if status != 'READY' else None,
           'workers': workers, 'env_digest': env, 'binding': base,
           'batches_used': built['batches_used'], 'e1_p_found': built['e1_p_found'],
           'e1_c_count': built.get('e1_c_count', 0), 'other_loss_found': built['other_loss_found'],
           'dropped': built.get('dropped'), 'manifest_path': c['output']['e1_manifest'] if manifest_sha else None,
           'manifest_sha256': manifest_sha, 'fast5_runtime': rt, 'batches': batch_meta}
    p1.publish(out, rec)
    log(f'[v9-d-confirm] e1-build {status} -> {out}', flush=True)
    return rec


def arena_stage(args, root=ROOT, log=print) -> dict:
    import h7c_arena as ar
    import h7r_eval as cli
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    stage = args.cmd
    c, sha, eid, _, out = _begin(args, root, stage)
    prep = _prepare_record(root, c, eid)
    erec = committed_record(root, c['output']['e1-build'], 'e1-build record', eid)
    require(erec.get('status') == 'READY', f"e1-build ended {erec.get('status')}: the arena is not played")
    srec = committed_record(root, c['output']['suites'], 'suites record', eid)
    label_, seed = ARENA[stage]
    suite, openings = stage_openings(root, srec, label_)
    device = _device(args)
    workers, env = check_stage_conditions(args, root, prep)
    skip = _skip(args)
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['suites'], c['output']['e1-build'], suite['path']]
                  + ([] if skip else [MODELS['policy'], MODELS['value']]))
    if not skip:
        da.check_models(c, root)
    rt = da._runtime(args)
    git = guard.start['git']
    rhash = None
    if not skip:
        from analysis import tb_v3_fast5
        rhash = tb_v3_fast5.runtime_hash(device)
        require(rhash == c['identity']['runtime_hash_cuda'], 'the fast5 CUDA runtime hash differs from the contract')
    ident = arena_identity(c, eid, stage, suite, seed, device, git, workers, env, rhash)
    sig = digest(ident)
    arm = arm_of(stage, seed)
    tasks = cli.build_tasks(arm, openings)
    by_key = {t['key']: t for t in tasks}
    jsonl = root / RUNS / f'{stage}.jsonl'
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    assembly = c['identity']['assembly']
    repair_final_newline(jsonl, log)
    finished = ar.load_finished(jsonl, set(by_key), sig, log=log)
    for g in finished.values():
        check_game(g, by_key, arm['name'], sig, assembly, env)
    ctx = {'policy': str(root / MODELS['policy']), 'value': str(root / MODELS['value']), 'device': device,
           'signature': sig, 'arm': arm['name'], 'skip_runtime': skip, 'assembly': assembly,
           'env_cond': worker_cond(args, env)}
    todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
    log(f"[v9-d-confirm] {arm['name']}: {len(tasks)} games ({len(finished)} done), workers {workers}, "
        f'signature {sig[:12]}', flush=True)
    chunk = getattr(args, 'chunk_for_tests', None) or _chunk
    started = perf_counter()
    if todo:
        with jsonl.open('a', encoding='utf-8') as fh, da._pool(args, workers) as pool:
            def keep(_, rows):
                for row in rows:
                    check_game(row, by_key, arm['name'], sig, assembly, env)
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                fh.flush()
            run_chunks(pool, chunk, [[t] for t in todo], Progress(f'v9c-{stage}', len(todo), 'games'), len,
                       unit_name='games', on_result=keep)
    games = [finished[t['key']] for t in tasks]
    rec = {'format': record_format(stage), **log_field(args, stage), **stamp(sha, eid, guard.check()),
           'device': device, 'workers': workers, 'env_digest': env, 'fast5': rt, 'suite': suite, 'seed': seed,
           'games': {'jsonl': jsonl.relative_to(root).as_posix(), 'sha256': file_sha256(jsonl),
                     'identity': ident, 'signature': sig, 'games': len(games)},
           'wall_seconds_this_run': round(perf_counter() - started, 1),
           **games_summary(games, openings, STATS), 'times': da.times_summary(games),
           'd_descriptive': da.d_descriptive(games)}
    p1.publish(out, rec)
    s = rec['summary']
    log(f"[v9-d-confirm] {stage}: score {s['score']}, results {rec['results']}, time ratio "
        f"{rec['times']['ratio']}", flush=True)
    return rec


def load_arena_games(root: Path, c: dict, eid: str, stage: str, *,
                     require_committed: bool = True) -> tuple[list[dict], list[dict], dict]:
    import h7r_eval as cli

    rec = committed_record(root, c['output'][stage], f'{stage} record', eid, require_committed=require_committed)
    srec = committed_record(root, c['output']['suites'], 'suites record', eid)
    _, openings = stage_openings(root, srec, ARENA[stage][0])
    gpath = root / rec['games']['jsonl']
    require(gpath.is_file() and file_sha256(gpath) == rec['games']['sha256'], f'{gpath}: games JSONL changed')
    rows = read_rows(gpath)
    arm = arm_of(stage, ARENA[stage][1])
    tasks = cli.build_tasks(arm, openings)
    by_key = {t['key']: t for t in tasks}
    by = {r['key']: r for r in rows}
    require(set(by) == set(by_key) and len(rows) == len(tasks), f'{stage}: incomplete or duplicated games')
    ident = rec['games']['identity']
    require(digest(ident) == rec['games']['signature'], f'{stage}: identity / signature differ')
    require(ident['workers'] == rec['workers'] and ident['env_digest'] == rec['env_digest'],
            f'{stage}: the record and its games identity disagree on workers or environment')
    games = [by[t['key']] for t in tasks]
    for g in games:
        check_game(g, by_key, arm['name'], rec['games']['signature'], c['identity']['assembly'], rec['env_digest'])
    return games, openings, rec


def e1_eval(args, root=ROOT, log=print) -> dict:
    import v9_d0
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'e1-eval')
    prep = _prepare_record(root, c, eid)
    erec = committed_record(root, c['output']['e1-build'], 'e1-build record', eid)
    require(erec.get('status') == 'READY', 'no E1 manifest')
    mpath = root / c['output']['e1_manifest']
    require(mpath.is_file() and committed(mpath, root) and file_sha256(mpath) == erec['manifest_sha256'],
            f'{mpath}: not the committed E1 manifest')
    device = _device(args)
    workers, env = check_stage_conditions(args, root, prep)
    skip = _skip(args)
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['e1-build'], c['output']['e1_manifest'], c['output']['arena-b']]
                  + ([] if skip else [MODELS['policy'], MODELS['value']]))
    if not skip:
        da.check_models(c, root)
    rt = da._runtime(args)
    positions = json.loads(mpath.read_text(encoding='utf-8'))['positions']
    msha = erec['manifest_sha256']
    policy, value = str(root / MODELS['policy']), str(root / MODELS['value'])
    task_fn = getattr(args, 'e1_task_for_tests', None) or _e1_eval_task
    cond = worker_cond(args, env)
    results, files, bindings = {}, {}, {}
    for arm in ('v9_d1', 'tb_v3'):
        binding = e1_eval_binding(eid, msha, arm, c, workers, env)
        bindings[arm] = binding
        partial = root / RUNS / f'e1-{arm}.partial.jsonl'
        done = load_bound_rows(partial, 'key', binding, valid_keys={p['key'] for p in positions}, log=log)
        todo = [(p, arm, policy, value, device, cond) for p in positions if p['key'] not in done]
        log(f'[v9-d-confirm] e1-eval {arm}: {len(positions)} positions, {len(done)} resumed', flush=True)
        if todo:
            with partial.open('a', encoding='utf-8') as fh, da._pool(args, workers) as pool:
                run_chunks(pool, task_fn, todo, Progress(f'v9c-e1-{arm}', len(todo), 'positions'), lambda _: 1,
                           unit_name='positions', on_result=_bound_writer(fh, binding, done, 'key'))
        ordered = check_e1_rows(done, positions, arm)
        results[arm] = summarize_arm(ordered, positions)
        final = root / RUNS / f'e1-{arm}.jsonl'
        v9_d0.write_final_rows(final, ordered)
        files[arm] = {'path': final.relative_to(root).as_posix(), 'sha256': file_sha256(final)}
    gate = da.e1_gate(results['v9_d1'], results['tb_v3'])
    rec = {'format': record_format('e1-eval'), **log_field(args, 'e1-eval'), **stamp(sha, eid, guard.check()),
           'device': device, 'workers': workers, 'env_digest': env, 'fast5': rt, 'manifest_sha256': msha,
           'positions': len(positions), 'bindings': bindings, 'arms': results, 'files': files, 'gate': gate}
    p1.publish(out, rec)
    log(f"[v9-d-confirm] e1-eval gate {gate['verdict']}", flush=True)
    return rec


def recompute_row(position: dict, row: dict) -> list[dict]:
    """Every run's outcome and unsound witnesses computed again the way ``h7r_budget2.evaluate_position_b2`` does:
    start from the manifest truths and, seed by seed, add the truths of that run's ``pre`` and ``played`` moves just
    before judging it (a later seed's truth never reaches an earlier run). ``truths_added`` must not touch a manifest
    truth and must hold exactly the keys the runs first needed (re-review 93343f1, majors 1 and 2)."""
    from e1_evaluate import _key, outcome
    from scripts.e1_build_suite import CLEAR

    key = position['key']
    added = row['truths_added']
    require(not set(added) & set(position['truths']), f'{key}: truths_added overwrites a manifest truth')
    truths, needed, results = dict(position['truths']), set(), []
    for run in row['runs']:
        checked = run['checked']
        require(run['pre'] == (checked[0][0] if checked else run['played']),
                f"{key} seed {run['seed']}: pre is not the first checked move (or the played move)")
        for move in {tuple(run['pre']), tuple(run['played'])}:
            k = _key(move)
            if k not in truths:
                require(k in added and added[k].get('computed_in_eval') is True,
                        f"{key} seed {run['seed']}: no evaluation truth for {k}")
                truths[k] = added[k]
                needed.add(k)
        unsound = [m for m, s in checked if s == 'UNSAFE' and truths.get(_key(m), {}).get('status') == CLEAR]
        results.append({'outcome': outcome(position['class'], truths, run), 'unsound': unsound})
    require(needed == set(added), f'{key}: truths_added holds keys no run needed: {sorted(set(added) - needed)}')
    return results


def recompute_e1(root: Path, c: dict, rec: dict) -> dict:
    """e1-eval from its raw rows: each arm's binding rebuilt from the contract and the stage record (never taken from
    the record), the manifest positions, the rows' classes, every run's outcome and unsound witnesses recomputed from
    the truths, then metrics and gate (implementation review M6)."""
    mpath = root / c['output']['e1_manifest']
    require(file_sha256(mpath) == rec['manifest_sha256'], 'the E1 manifest changed')
    positions = json.loads(mpath.read_text(encoding='utf-8'))['positions']
    arms = {}
    for arm in ('v9_d1', 'tb_v3'):
        binding = e1_eval_binding(rec['experiment_sha256'], rec['manifest_sha256'], arm, c, rec['workers'],
                                  rec['env_digest'])
        require(_same(rec['bindings'][arm], binding), f'{arm}: the recorded binding is not this stage\'s')
        ref = rec['files'][arm]
        path = root / ref['path']
        require(path.is_file() and file_sha256(path) == ref['sha256'], f"{ref['path']} changed")
        rows = read_rows(path)
        require(len({r['key'] for r in rows}) == len(rows), f'{arm}: duplicate rows')
        for r in rows:
            require(_same(r.get('binding'), binding) and r.get('env_digest') == binding['env_digest'],
                    f"{arm}: {r.get('key')} has another binding or environment")
        ordered = check_e1_rows({r['key']: r for r in rows}, positions, arm)
        for p, row in zip(positions, ordered):
            require(row['class'] == p['class'], f"{arm}: {p['key']} has class {row['class']}, manifest {p['class']}")
            for run, again in zip(row['runs'], recompute_row(p, row)):
                require(run['outcome'] == again['outcome'] and _same(run['unsound'], again['unsound']),
                        f"{arm}: {p['key']} seed {run['seed']}: outcome / unsound witnesses differ from the truths")
        arms[arm] = summarize_arm(ordered, positions)
    return {'arms': arms, 'gate': da.e1_gate(arms['v9_d1'], arms['tb_v3'])}


def judge_stage(args, root=ROOT, log=print) -> dict:
    from hybrid import h7r_eval as ev

    root = Path(root)
    c, sha, eid, _, out = _begin(args, root, 'judge')
    _prepare_record(root, c, eid)
    e1rec = committed_record(root, c['output']['e1-eval'], 'e1-eval record', eid)
    equiv_rec = committed_record(root, c['output']['equiv'], 'equiv record', eid)
    require(equiv_rec.get('verdict') == 'G0_PASS', 'G0 did not pass')
    guard = Guard(root, contract_path(args.contract, root), c, [c['output'][s] for s in STAGES if s != 'judge'])
    tables, all_games, per_suite = {}, [], {}
    for stage in ('arena-a', 'arena-b'):
        games, openings, rec = load_arena_games(root, c, eid, stage)
        name = rec['suite']['name']
        tables[name] = ev.pair_table(games, openings)
        per_suite[name] = games_summary(games, openings, STATS)
        all_games += games
    times = da.times_summary(all_games)
    body = judge_body(tables, times, e1rec['gate'], STATS)
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, guard.check()),
           **body, 'e1_gate': e1rec['gate'], 'times': times, 'per_suite': per_suite,
           'descriptive': {'d': da.d_descriptive(all_games),
                           'g0': {k: equiv_rec[k] for k in ('times_descriptive', 'd_switched', 'e4_over_d')},
                           'pooled_with_prior': 'descriptive only (draft §8), computed in the result section'}}
    p1.publish(out, rec)
    log(f"[v9-d-confirm] judge: {body['verdict']} P {body['P']}", flush=True)
    return rec


# --- verify & CLI -------------------------------------------------------------------------------------------------

def check_stamp(c: dict, eid: str, rec: dict, stage: str, root, contract_rel: str = CONTRACT) -> None:
    rel = c['output'][stage]
    git = rec.get('git') or {}
    require(rec.get('format') == record_format(stage) and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{rel}: not a {stage} record of this experiment from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{rel}: contract file SHA mismatch at commit {git["commit"][:12]}')
    then = json.loads(text)
    require(experiment_sha256(then) == eid and then['approved'].get(stage) is True,
            f'{rel}: {stage} was not approved at its commit')


def check_e1_build_record(root: Path, c: dict, rec: dict) -> None:
    """An e1-build record is one of the two ends the tool writes (implementation review of 33a8f7e): READY with the
    contract's manifest, whose class counts and batches agree with the record, after at least one and at most all
    batches, or INVALID_INSUFFICIENT_E1P after every batch with E1-P below the minimum and no manifest anywhere. Both
    ran with prepare's worker count and environment."""
    status, mrel = rec.get('status'), c['output']['e1_manifest']
    require(status in ('READY', 'INVALID_INSUFFICIENT_E1P'), f'e1-build: unknown status {status!r}')
    if status == 'READY':
        require(rec.get('manifest_path') == mrel, f"e1-build: manifest_path {rec.get('manifest_path')!r} is not {mrel}")
    used, found = rec.get('batches_used'), rec.get('e1_p_found')
    require(type(used) is int and type(found) is int and used >= 0 and found >= 0,
            'e1-build: batches_used / e1_p_found missing or negative')
    prep = json.loads((root / c['output']['prepare']).read_text(encoding='utf-8'))
    require(rec.get('workers') == prep['workers'] and rec.get('env_digest') == prep['environment']['digest'],
            'e1-build ran with another worker count or environment than prepare')
    if status == 'READY':
        require(rec.get('verdict') is None, 'e1-build: a READY record carries a verdict')
        require(1 <= used <= E1_MAX_BATCHES and found >= E1_MIN_E1P,
                f'e1-build: READY with {found} E1-P after {used} batches')
        mpath = root / mrel
        require(mpath.is_file() and not mpath.is_symlink() and file_sha256(mpath) == rec.get('manifest_sha256'),
                'E1 manifest missing, not a regular file, or changed')
        m = json.loads(mpath.read_text(encoding='utf-8'))
        classes = [p.get('class') for p in m.get('positions', [])]
        require(m.get('batches_used') == used and classes.count('E1-P') == found
                and classes.count('E1-C') == rec.get('e1_c_count') and len(classes) == found + rec.get('e1_c_count')
                and m.get('summary', {}).get('classes') == {'E1-P': found, 'E1-C': rec.get('e1_c_count')},
                'e1-build: the manifest does not match the record (batches or class counts)')
    else:
        require(rec.get('verdict') == 'INVALID_INSUFFICIENT_E1P', 'e1-build: INVALID record without its verdict')
        require(used == E1_MAX_BATCHES == len(seeds.E1_SOURCE_SEED_LIST) and found < E1_MIN_E1P,
                f'e1-build: INVALID_INSUFFICIENT_E1P with {found} E1-P after {used} of {E1_MAX_BATCHES} batches')
        require(rec.get('manifest_path') is None and rec.get('manifest_sha256') is None
                and not (root / mrel).exists() and not (root / mrel).is_symlink(),
                'e1-build: INVALID_INSUFFICIENT_E1P with a manifest')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(args.contract, root)
    stage = args.stage
    rel = c['output'][stage]
    rec = json.loads((root / rel).read_text(encoding='utf-8'))
    crel = contract_path(args.contract, root).relative_to(root).as_posix()
    check_stamp(c, eid, rec, stage, root, contract_rel=crel)
    if stage == 'prepare':
        require(rec.get('verdict') in (None, 'IDENTITY_FAIL'), f"prepare: unknown verdict {rec.get('verdict')!r}")
        require((rec['verdict'] is None) == all(rec['identity'].values()), 'prepare verdict does not match its items')
        if rec['verdict'] is None:
            mpath = root / rec['g0_manifest']['path']
            require(mpath.is_file() and file_sha256(mpath) == rec['g0_manifest']['sha256'], 'g0 manifest changed')
            got = {k: rec['g0_manifest'][k] for k in ('games', 'loser_plies', 'checked_plies')}
            require(got == c['g0']['expected'], 'the G0 manifest totals are not the prior ones')
    elif stage == 'equiv':
        path = root / rec['jsonl']
        require(path.is_file() and file_sha256(path) == rec['jsonl_sha256'], 'equiv.jsonl changed')
        rows = read_rows(path)
        binding = {'stage': 'equiv', 'experiment_sha256': eid, 'manifest_sha256': rec['g0_manifest_sha256'],
                   'workers': rec['workers'], 'env_digest': rec['env_digest']}
        for r in rows:
            require(_same(r.get('binding'), binding) and r.get('env_digest') == rec['env_digest'],
                    f"equiv: {r.get('game_key')} has another binding or environment")
        prep = json.loads((root / c['output']['prepare']).read_text(encoding='utf-8'))
        require(rec['workers'] == prep['workers'] and rec['env_digest'] == prep['environment']['digest'],
                'equiv ran with another worker count or environment than prepare')
        manifest = _load_g0_manifest(root, prep, eid)
        body = judge_equiv(rows, manifest)
        require(all(_same(rec[k], v) for k, v in body.items()), 'equiv record does not match its rows')
    elif stage == 'suites':
        check_suites_record(root, rec, c)
    elif stage == 'unit':
        require(rec.get('passed') is True and isinstance(rec.get('tests_run'), int) and rec['tests_run'] > 0
                and rec.get('failures') == 0 and rec.get('errors') == 0, 'unit: not a passing test run')
    elif stage == 'e1-build':
        check_e1_build_record(root, c, rec)
    elif stage in ARENA:
        games, openings, _ = load_arena_games(root, c, eid, stage, require_committed=False)
        prep = json.loads((root / c['output']['prepare']).read_text(encoding='utf-8'))
        require(rec['workers'] == prep['workers'] and rec['env_digest'] == prep['environment']['digest'],
                f'{stage} ran with another worker count or environment than prepare')
        again = {**games_summary(games, openings, STATS), 'times': da.times_summary(games),
                 'd_descriptive': da.d_descriptive(games)}
        require(all(_same(rec[k], v) for k, v in again.items()), f'{stage} record does not match its games')
    elif stage == 'e1-eval':
        prep = json.loads((root / c['output']['prepare']).read_text(encoding='utf-8'))
        require(rec['workers'] == prep['workers'] and rec['env_digest'] == prep['environment']['digest'],
                'e1-eval ran with another worker count or environment than prepare')
        again = recompute_e1(root, c, rec)
        require(_same(rec['arms'], again['arms']) and _same(rec['gate'], again['gate']),
                'e1-eval record does not match the gate recomputed from its raw rows')
    elif stage == 'judge':
        from hybrid import h7r_eval as ev
        tables, all_games = {}, []
        for s in ('arena-a', 'arena-b'):
            games, openings, arec = load_arena_games(root, c, eid, s)
            tables[arec['suite']['name']] = ev.pair_table(games, openings)
            all_games += games
        e1rec = json.loads((root / c['output']['e1-eval']).read_text(encoding='utf-8'))
        body = judge_body(tables, da.times_summary(all_games), e1rec['gate'], STATS)
        require(all(_same(rec[k], v) for k, v in body.items()), 'judge record does not match the games')
    return {'stage': stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare, 'unit': unit_stage, 'equiv': equiv, 'suites': suites_stage, 'e1-build': e1_build,
               'arena-a': arena_stage, 'arena-b': arena_stage, 'e1-eval': e1_eval, 'judge': judge_stage}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd')
    for name in STAGES:
        p = sub.add_parser(name)
        p.add_argument('--contract', default=None)
        p.add_argument('--device', default=DEVICE)
        p.add_argument('--workers', type=int, default=DEFAULT_WORKERS)
        p.add_argument('--log-name', default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    pw.add_argument('--unapproved', action='store_true')
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.error('command required')
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT, approved_all=not args.unapproved)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(body)}), flush=True)
        return
    fn = verify if args.cmd == 'verify' else STAGE_FUNCS[args.cmd]
    print(json.dumps(fn(args), ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
