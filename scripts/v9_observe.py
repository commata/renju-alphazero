"""V9-OBSERVE-1: TB-V3 critical-mistake cause classification (v9 stages 0-1, observation only).

Never modifies frozen TB-V3 / fast5 / runtime / model files; only imports and invokes frozen modules.
Follows the established H7-R contract pattern (fixed contract JSON, experiment SHA excluding
``approved``, ``check_stamp``, ``Guard``, ``p1.publish`` no-overwrite, ``Progress`` + ``run_chunks``,
resumable JSONL, and ``verify``).

Stages (``docs/h7r/v9/V9-OBSERVE-1-draft.md``):
    prepare       fix source record SHAs, draw unique-opening stratified samples, run 20-game pilot
                  and apply the 300 -> 150 reduction rule, check frozen integrity
    replay        (GPU, cuda + fast5) replay each sampled loss from opening to end with the exact
                  original agent factory + derived seed, restoring E4-v2 cooldown and caching
                  per-ply diagnostics and the first mismatch; m is not known yet, so this stage only
                  bounds the reproduction rate (REPRODUCED / STOP_NOT_REPRODUCED / PREFIX_CHECK_REQUIRED)
    observe-S400  (CPU truth) find loss tail (depth <= 2) and m; a game is reproduced when the loser's
                  moves match from the opening through m (else NOT_REPRODUCED, excluded and counted);
                  two-stage safe alternatives A (depth <= 1 ALT_BUDGET then depth <= 2 DEFAULT_BUDGET),
                  UNKNOWN -> A_unknown, classify CRITICAL_MISTAKE / H / U / Q (no backtracking from H),
                  attach cause categories (missing diagnostics are an error, never a default)
    observe-S50   same CPU truth classification for S50 bundles (S50-A primary, S50-B descriptive)
    report        S400-A + S50-A reproduction through m >= 95% (else STOP_NOT_REPRODUCED, no gate),
                  unique opening_id bootstrap (20,000 samples), S400-A - S50-A comparison,
                  descriptive B / WEB tables, mechanical V9-ENTRY-2 §2.2 stage-2 gate, and
                  descriptive V9-TACTICS-1 T1 concept tag appendix
    verify        re-verify a published stage record against its commit, approval, and raw JSONL
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, digest, file_sha256, require  # noqa: E402
from hybrid import h7r_v9_stage1_seeds as s1_seeds  # noqa: E402

FORMAT = 'v9-observe-contract-v1'
CONTRACT_ID = 'V9-OBSERVE-1'
D = 'docs/h7r/v9/V9-OBSERVE-1'
CONTRACT = f'{D}/observe-contract.json'
RUNS = 'runs/h7r/V9-OBSERVE-1'
STAGES = ('prepare', 'replay', 'observe-S400', 'observe-S50', 'report')

SAMPLE_TARGET = 300
SAMPLE_REDUCED = 150
PILOT_GAMES_PER_BUNDLE = 20
PILOT_CPU_LIMIT_SECONDS = 48 * 3600
PILOT_GPU_LIMIT_SECONDS = 8 * 3600
REPRO_MIN_RATE = 0.95
BOOTSTRAP_SAMPLES = 20_000
STAGE2_RATE_MIN = 0.20
STAGE2_CI_LOW_MIN = 0.10
STAGE2_MIN_S400_N = 50
STAGE2_AUX_S400_RATE_MIN = 0.10  # S50-A auxiliary: S400-A "not opposite" = >= 1 hit and rate >= half of 0.20

DEFAULT_TRUTH_BUDGET = {'node_limit': 100_000, 'call_limit': 1_000_000, 'node_budget': 10_000_000}
ALT_TRUTH_BUDGET = {'node_limit': 100_000, 'call_limit': 100_000, 'node_budget': 2_000_000}

# Exact V9-ENTRY-2 §2.2 table order for stage-2 gate eligibility (C3 explicitly excluded!).
STAGE2_CANDIDATE_MAP = (
    ('C1', 'A', 'forced inclusion candidate set'),
    ('C4-stage', 'B1-stage', 'chosen move UNKNOWN handling (stage VCT1 layer)'),
    ('C4-root', 'B1-root', 'chosen move UNKNOWN handling (root VCT1 layer)'),
    ('C4-vct2', 'B1-vct2', 'chosen move UNKNOWN handling (root VCT2 layer)'),
    ('C2', 'C', 'leaf VCF + forbidden trap terminal'),
    ('C5', 'C', 'leaf VCF + forbidden trap terminal'),
    ('C6', 'D', 'dependency / relevance zone pruning'),
    ('P', 'E', 'both-color planner (A10)'),
)
T_ROUTE_PREFIX = 'T-route:'
ALL_REPORT_CATEGORIES = (
    'T-route', 'C1', 'C2', 'C3', 'C4', 'C4-stage', 'C4-root', 'C4-vct2', 'C5', 'C6', 'P',
)

ACTOR_ARMS = {
    'S400-A': [
        {'cycle': c, 'suite': s, 'factor': 8,
         'arm': f'{s}_V{c}_S400_vs_champion_S400',
         'jsonl': f'runs/h7r/R3-S400-ACTOR-1/c{c}/arena/{s}_V{c}_S400_vs_champion_S400.jsonl',
         'arena_contract': f'docs/h7r/contracts-v2/R3-S400-ACTOR-ARENA-{c}.json',
         'judge_record': f'docs/h7r/r3/R3-S400-ACTOR-1/c{c}/judge.json',
         'tested_model_key': f'V{c}', 'opponent_model_key': 'champion'}
        for c in (1, 2, 3) for s in ('O1-dev-e', 'O1-dev-f')
    ],
    'S50-A': [
        {'cycle': c, 'suite': s, 'factor': 1,
         'arm': f'{s}_V{c}_S50_vs_champion_S50',
         'jsonl': f'runs/h7r/R3-S400-ACTOR-1/c{c}/arena/{s}_V{c}_S50_vs_champion_S50.jsonl',
         'arena_contract': f'docs/h7r/contracts-v2/R3-S400-ACTOR-ARENA-{c}.json',
         'judge_record': f'docs/h7r/r3/R3-S400-ACTOR-1/c{c}/judge.json',
         'tested_model_key': f'V{c}', 'opponent_model_key': 'champion'}
        for c in (1, 2, 3) for s in ('O1-dev-e', 'O1-dev-f')
    ],
}
BUDGET2_SOURCE = {
    'jsonl': 'runs/h7r/TB-V3-BUDGET-2/confirm.jsonl',
    'confirm_record': 'docs/h7r/budget/TB-V3-BUDGET-2/confirm.json',
    'contract': 'docs/h7r/budget/TB-V3-BUDGET-2/budget2-contract.json',
    'suite': 'O1-confirm-b2',
    'tested_factor': 8,
    'opponent_factor': 1,
}
WEB_CORPUS = 'docs/h7/h7_e4_web_corpus.json'

SOURCES = (
    'scripts/v9_observe.py',
    'src/analysis/v9_concepts.py',
    'src/hybrid/h7r_v9_stage1_seeds.py',
    'scripts/h7_e4_truth.py',
    'scripts/h7_web_loss_review.py',
    'scripts/h7c_budget.py',
    'scripts/h7c_arena.py',
    'scripts/h7r_p1.py',
    'src/analysis/mcts_v8.py',
    'src/analysis/threats.py',
    'src/analysis/tb_v3.py',
    'src/analysis/tb_v3_fast5.py',
    'src/analysis/tb_v3_net.py',
    'src/search/threat_planning.py',
)
KEYS = {
    'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'bundles',
    'sampling', 'replay', 'truth', 'categories', 'stage2_gate', 'bootstrap', 'seeds',
    'stages', 'output', 'sources', 'scope',
}


# --- contract -----------------------------------------------------------------------------------------------------

def contract_path(path, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def experiment_sha256(contract: dict) -> str:
    body = {k: v for k, v in contract.items() if k != 'approved'}
    return digest(body)


def _source_bundle_manifest(root: Path) -> dict:
    """Committed record SHAs for ACTOR and BUDGET-2 inputs (raw runs/ JSONLs verified at prepare)."""
    actor_refs = {}
    for bundle, arms in ACTOR_ARMS.items():
        items = []
        for arm in arms:
            jpath = root / arm['judge_record']
            acpath = root / arm['arena_contract']
            entry = {
                **arm,
                'judge_record_sha256': file_sha256(jpath) if jpath.is_file() else None,
                'arena_contract_sha256': file_sha256(acpath) if acpath.is_file() else None,
            }
            if acpath.is_file():
                ac = json.loads(acpath.read_text(encoding='utf-8'))
                entry['models'] = {
                    k: {'policy': ac['models'][k]['policy'], 'value': ac['models'][k]['value'],
                        'identity': ac['models'][k]['identity']}
                    for k in (arm['tested_model_key'], arm['opponent_model_key'])
                }
            items.append(entry)
        actor_refs[bundle] = items

    b2_confirm = root / BUDGET2_SOURCE['confirm_record']
    b2_contract = root / BUDGET2_SOURCE['contract']
    b2_info = {
        **BUDGET2_SOURCE,
        'confirm_record_sha256': file_sha256(b2_confirm) if b2_confirm.is_file() else None,
        'contract_sha256': file_sha256(b2_contract) if b2_contract.is_file() else None,
    }
    if b2_confirm.is_file():
        crec = json.loads(b2_confirm.read_text(encoding='utf-8'))
        b2_info['jsonl_expected_sha256'] = crec['games']['sha256']
    if b2_contract.is_file():
        bc = json.loads(b2_contract.read_text(encoding='utf-8'))
        b2_info['models'] = {
            'canonical': {'policy': bc['models']['policy'], 'value': bc['models']['value'],
                          'identity': bc['models']['identity']},
        }

    web_path = root / WEB_CORPUS
    web_info = {
        'path': WEB_CORPUS,
        'sha256': file_sha256(web_path) if web_path.is_file() else None,
        'mode': 're_search_observation',
        'note': 'descriptive only (no game seed / engine identity in web corpus)',
    }
    return {
        'primary': {'S400-A': actor_refs['S400-A'], 'S50-A': actor_refs['S50-A']},
        'descriptive': {'S400-B': b2_info, 'S50-B': b2_info, 'WEB': web_info},
    }


def contract_body(root=ROOT, sources=SOURCES) -> dict:
    root = Path(root)
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in STAGES},
        'purpose': 'v9 stages 0-1 observation only: classify TB-V3 critical mistakes across S400-A and S50-A '
                   'equal-budget losses (with S400-B, S50-B, WEB descriptive) and mechanically evaluate the '
                   'V9-ENTRY-2 §2.2 stage-2 gate',
        'draft': {'path': 'docs/h7r/v9/V9-OBSERVE-1-draft.md'},
        'basis': {
            'v9_entry': {'path': 'docs/h7r/v9/V9-ENTRY-2.md',
                         'sha256': file_sha256(root / 'docs/h7r/v9/V9-ENTRY-2.md')},
            'concepts_dict': {'path': 'docs/h7r/v9/V9-TACTICS-1/concepts-v1.json',
                              'sha256': file_sha256(root / 'docs/h7r/v9/V9-TACTICS-1/concepts-v1.json')},
        },
        'bundles': _source_bundle_manifest(root),
        'sampling': {
            'unit': 'opening_id',
            'max_per_opening_id': 1,
            'exclude_draws': True,
            'color_balance_target': '50:50',
            'primary_target': SAMPLE_TARGET,
            'primary_reduced': SAMPLE_REDUCED,
            'pilot_games_per_bundle': PILOT_GAMES_PER_BUNDLE,
            'reduce_if_cpu_seconds_gt': PILOT_CPU_LIMIT_SECONDS,
            'reduce_if_gpu_seconds_gt': PILOT_GPU_LIMIT_SECONDS,
            'sample_seed': s1_seeds.OBSERVE_SAMPLE_SEED,
            'seed_policy': s1_seeds.POLICY,
        },
        'replay': {
            'device': 'cuda',
            'runtime': 'fast5',
            'factory': 'h7c_budget.make_budget_agent',
            'seed_derivation': "derive_seed(game_seed, 'tested' | 'opponent')",
            'mode': 'full game from the opening (restores the E4-v2 cooldown); m is known only after the truth walk',
            'reproduced': "the loser's moves equal the record from the opening through m "
                          '(a game with no loss tail, Q: through its last loser move)',
            'min_reproduction_rate': REPRO_MIN_RATE,
            'replay_stage_status': {
                'REPRODUCED': 'whole-game rate of S400-A + S50-A (a lower bound) >= 0.95',
                'STOP_NOT_REPRODUCED': 'upper bound (a mismatch at the first loser move fails every m) < 0.95',
                'PREFIX_CHECK_REQUIRED': 'otherwise: observe judges every game through its own m',
            },
            'not_reproduced_games': 'NOT_REPRODUCED: no alternatives or causes, excluded from every denominator, '
                                    'count reported per bundle',
            'final_check': 'report: S400-A + S50-A reproduced through m >= 0.95, else STOP_NOT_REPRODUCED and '
                           'no stage-2 gate',
            'stop_status': 'STOP_NOT_REPRODUCED',
        },
        'truth': {
            'tail_solver': 'scripts/h7_e4_truth.py::solve (depth 0..2)',
            'default_budget': DEFAULT_TRUTH_BUDGET,
            'alt_stage1_solver': 'scripts/h7_web_loss_review.py::depth1_status (depth 0..1)',
            'alt_budget': ALT_TRUTH_BUDGET,
            'alt_stage2_solver': 'scripts/h7_e4_truth.py::solve (depth 0..2 on stage-1 SAFE moves)',
            'unknown_policy': 'UNKNOWN goes to A_unknown (never A); empty A + non-empty A_unknown -> U',
            'backtrack_from_H': False,
        },
        'categories': {
            'multi_label': True,
            'denominator': 'CRITICAL_MISTAKE only (H, Q, U excluded and reported separately)',
            'list': list(ALL_REPORT_CATEGORIES),
            'c1_root_set': 'actual root children (v8_root_visits keys, including planner injections)',
            'c4_layers': ['C4-stage', 'C4-root', 'C4-vct2'],
            'diagnostics_policy': 'read from the reproduced replay at m; a missing or empty field (route, root '
                                  'children on the tree route, the three checked layers) is an error, never a '
                                  'default category',
            'concept_tags': 'descriptive appendix from src/analysis/v9_concepts.py (never used in gating)',
        },
        'stage2_gate': {
            'primary_bundle': 'S400-A',
            'auxiliary_bundle': 'S50-A',
            'min_s400_critical_mistakes': STAGE2_MIN_S400_N,
            'rate_min': STAGE2_RATE_MIN,
            'ci95_low_min': STAGE2_CI_LOW_MIN,
            'c3_opens_stage2': False,
            'auxiliary_rule': {
                'applies_when': 'S400-A critical mistakes < 50',
                'opens_when': 'S400-A passes on its own, or S50-A passes (rate >= 0.20 and ci95_low >= 0.10) '
                              'and S400-A is not opposite',
                'not_opposite': 'S400-A has >= 1 critical mistake, the category has >= 1 hit there and its '
                                'S400-A rate >= 0.10 (half the 0.20 threshold)',
                'zero_s400_critical_mistakes': 'never opens (no S400 trend to agree with)',
                's400_rate_min': STAGE2_AUX_S400_RATE_MIN,
            },
            'candidate_map': [{'category': cat, 'candidate': cand, 'description': desc}
                              for cat, cand, desc in STAGE2_CANDIDATE_MAP],
            'tie_break': ['highest ci95_low', 'highest point estimate', 'V9-ENTRY-2 §2.2 table order'],
        },
        'bootstrap': {
            'samples': BOOTSTRAP_SAMPLES,
            'seed': s1_seeds.OBSERVE_BOOTSTRAP_SEED,
            'method': 'percentile',
            'unit': 'opening_id',
        },
        'seeds': {
            'policy': s1_seeds.POLICY,
            'sample': s1_seeds.OBSERVE_SAMPLE_SEED,
            'bootstrap': s1_seeds.OBSERVE_BOOTSTRAP_SEED,
        },
        'stages': list(STAGES),
        'output': {
            'prepare': f'{D}/prepare.json',
            'replay': f'{D}/replay.json',
            'observe-S400': f'{D}/observe-S400.json',
            'observe-S50': f'{D}/observe-S50.json',
            'report': f'{D}/report.json',
            'runs_dir': RUNS,
        },
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in sources],
        'scope': 'observation only; no frozen engine, runtime, model, canonical, or web changes',
    }


def load_contract(path=None, root=ROOT, stage=None, *, check_sources: bool = True) -> tuple[dict, str, str]:
    root = Path(root)
    cpath = contract_path(path, root)
    require(cpath.is_file(), f'{cpath}: observe contract missing')
    raw = cpath.read_text(encoding='utf-8')
    c = json.loads(raw)
    require(set(c) == KEYS and c.get('format') == FORMAT and c.get('contract_id') == CONTRACT_ID
            and c.get('status') == 'fixed', f'{cpath}: invalid V9-OBSERVE-1 contract')
    require(set(c.get('approved', {})) == set(STAGES)
            and all(isinstance(v, bool) for v in c['approved'].values()),
            f'{cpath}: invalid approved stage map')
    cfl = s1_seeds.conflicts(root)
    require(all(not v for v in cfl.values()), f'seed registry conflicts: {cfl}')
    if check_sources:
        for entry in c['sources']:
            rel, want = entry['path'], entry['sha256']
            actual = file_sha256(root / rel)
            require(actual == want, f'{rel}: source SHA mismatch ({actual[:12]} != {want[:12]})')
    if stage is not None:
        require(stage in STAGES, f'unknown stage {stage!r}')
        require(c['approved'].get(stage) is True, f'{cpath}: stage {stage!r} is not approved')
    return c, hashlib.sha256(raw.encode('utf-8')).hexdigest(), experiment_sha256(c)


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def log_field(args, prefix: str) -> dict:
    name = getattr(args, 'log_name', None)
    return {'log_name': name} if name else {'log_name': f'{prefix}.log'}


def committed_record(root: Path, rel: str, what: str, eid: str) -> dict:
    path = root / rel
    require(path.is_file() and committed(path, root), f'{rel}: {what} must be committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: {what} belongs to another experiment')
    return rec


# --- sampling & record parsing ------------------------------------------------------------------------------------

def _loser_info_from_game(row: dict, *, arm_meta: dict, bundle: str) -> dict | None:
    """Extract standardized loss record or None (draws/invalid)."""
    result = row.get('result')
    winner = row.get('winner')
    if result == 'draw' or winner == 0 or winner not in (1, -1):
        return None
    tested_color = row.get('tested_color')
    require(tested_color in ('black', 'white'), f"{row.get('key')}: missing/invalid tested_color")
    require(isinstance(row.get('seed'), int), f"{row.get('key')}: missing game seed")
    require(bool(row.get('opening_id')), f"{row.get('key')}: missing opening_id")
    require(isinstance(row.get('moves'), list) and len(row['moves']) >= 5, f"{row.get('key')}: missing moves")

    if result == 'loss':
        loser_side = 'tested'
        loser_color = tested_color
    elif result == 'win':
        loser_side = 'opponent'
        loser_color = 'white' if tested_color == 'black' else 'black'
    else:
        return None

    # For BUDGET-2 confirm (S400 vs S50): S400-B takes only tested (S400) losses; S50-B only opponent (S50) losses.
    if bundle == 'S400-B' and loser_side != 'tested':
        return None
    if bundle == 'S50-B' and loser_side != 'opponent':
        return None

    if bundle in ('S400-A', 'S50-A'):
        model_key = arm_meta['tested_model_key'] if loser_side == 'tested' else arm_meta['opponent_model_key']
        model = arm_meta['models'][model_key]
        factor = int(arm_meta['factor'])
        cycle = int(arm_meta['cycle'])
    else:
        model_key = 'canonical'
        model = arm_meta['models']['canonical']
        factor = int(arm_meta['tested_factor'] if loser_side == 'tested' else arm_meta['opponent_factor'])
        cycle = 0

    return {
        'bundle': bundle,
        'game_key': f"{bundle}::{row['key']}",
        'raw_key': row['key'],
        'arm': row.get('arm') or arm_meta.get('arm', bundle),
        'cycle': cycle,
        'suite': arm_meta['suite'],
        'pair': int(row['pair']),
        'opening_id': row['opening_id'],
        'seed': int(row['seed']),
        'tested_color': tested_color,
        'loser_side': loser_side,
        'loser_color': loser_color,
        'factor': factor,
        'model_name': model_key,
        'policy_path': model['policy'],
        'value_path': model['value'],
        'model_identity': model['identity'],
        'opening_len': 5,
        'moves': [[int(r), int(c)] for r, c in row['moves']],
        'winner': int(winner),
    }


def sample_unique_opening_losses(losses: list[dict], target: int | None, seed: int) -> list[dict]:
    """Select at most 1 loss per unique ``opening_id``, stratified toward 50:50 black/white loser color."""
    rng = Random(seed)
    by_opening: dict[str, list[dict]] = {}
    for item in sorted(losses, key=lambda x: (x['opening_id'], x['game_key'])):
        by_opening.setdefault(item['opening_id'], []).append(item)

    # Categorize unique openings by available loser colors: black-only, white-only, both.
    black_only, white_only, both = [], [], []
    for oid in sorted(by_opening):
        items = by_opening[oid]
        bs = [x for x in items if x['loser_color'] == 'black']
        ws = [x for x in items if x['loser_color'] == 'white']
        if bs and ws:
            both.append((oid, bs, ws))
        elif bs:
            black_only.append((oid, bs))
        elif ws:
            white_only.append((oid, ws))

    rng.shuffle(black_only)
    rng.shuffle(white_only)
    rng.shuffle(both)

    total_unique = len(by_opening)
    n = total_unique if target is None else min(target, total_unique)
    half_b = n // 2
    half_w = n - half_b

    chosen_b: list[dict] = []
    chosen_w: list[dict] = []

    # First draw from single-color openings up to each color quota.
    for _, bs in black_only:
        if len(chosen_b) < half_b:
            chosen_b.append(rng.choice(bs))
    for _, ws in white_only:
        if len(chosen_w) < half_w:
            chosen_w.append(rng.choice(ws))

    # Fill remaining quotas from openings that have both colors.
    used_oids = {x['opening_id'] for x in chosen_b} | {x['opening_id'] for x in chosen_w}
    for oid, bs, ws in both:
        if len(chosen_b) + len(chosen_w) >= n:
            break
        need_b = half_b - len(chosen_b)
        need_w = half_w - len(chosen_w)
        if need_b > need_w:
            chosen_b.append(rng.choice(bs))
        elif need_w > need_b:
            chosen_w.append(rng.choice(ws))
        else:
            if rng.random() < 0.5:
                chosen_b.append(rng.choice(bs))
            else:
                chosen_w.append(rng.choice(ws))
        used_oids.add(oid)

    # Top up from remaining single-color openings if one color was scarce.
    for _, bs in black_only:
        if len(chosen_b) + len(chosen_w) >= n:
            break
        if bs[0]['opening_id'] not in used_oids:
            chosen_b.append(rng.choice(bs))
            used_oids.add(bs[0]['opening_id'])
    for _, ws in white_only:
        if len(chosen_b) + len(chosen_w) >= n:
            break
        if ws[0]['opening_id'] not in used_oids:
            chosen_w.append(rng.choice(ws))
            used_oids.add(ws[0]['opening_id'])

    combined = chosen_b + chosen_w
    combined.sort(key=lambda x: (x['opening_id'], x['game_key']))
    assert len({x['opening_id'] for x in combined}) == len(combined)
    return combined


def apply_pilot_reduction(pilot_cpu_seconds: float, pilot_gpu_seconds: float, pilot_n: int,
                          *, target: int = SAMPLE_TARGET, reduced: int = SAMPLE_REDUCED) -> dict:
    """Apply V9-OBSERVE-1 §1.1 pilot scaling rule (300 -> 150 if > 48 CPUh or > 8 GPUh)."""
    if pilot_n <= 0:
        return {'selected_count': target, 'reduced': False, 'est_cpu_seconds': 0.0, 'est_gpu_seconds': 0.0}
    est_cpu = (pilot_cpu_seconds / pilot_n) * target
    est_gpu = (pilot_gpu_seconds / pilot_n) * target
    should_reduce = est_cpu > PILOT_CPU_LIMIT_SECONDS or est_gpu > PILOT_GPU_LIMIT_SECONDS
    return {
        'pilot_n': pilot_n,
        'est_cpu_seconds_at_target': round(est_cpu, 1),
        'est_gpu_seconds_at_target': round(est_gpu, 1),
        'reduced': should_reduce,
        'selected_count': reduced if should_reduce else target,
    }


# --- replay (GPU) -------------------------------------------------------------------------------------------------

def _extract_diag(agent) -> dict:
    """The diagnostics of the move just chosen. Fields are read directly: a missing one is an error, never a silent
    default that would later read as a cause category (V9-OBSERVE-1 §3.2)."""
    d = agent.diagnostics
    route = str(d.v8_route)
    require(route != '', 'diagnostics carry no v8_route: the move cannot be classified')
    return {
        'v8_route': route,
        'v8_root_visits': [[[int(m[0]), int(m[1])], int(v), float(q)] for m, v, q in d.v8_root_visits],
        'v8_vct_checked': [[[int(m[0]), int(m[1])], str(s)] for m, s in d.v8_vct_checked],
        'v8_root_checked': [[[int(m[0]), int(m[1])], str(s)] for m, s in d.v8_root_checked],
        'v8_vct2_checked': [[[int(m[0]), int(m[1])], str(s)] for m, s in d.v8_vct2_checked],
        'v8_vct_budget_exhausted': bool(d.v8_vct_budget_exhausted),
        'v8_root_budget_exhausted': bool(d.v8_root_budget_exhausted),
        'v8_vct2_nodes': int(d.v8_vct2_nodes),
        'v8_vct2_switched': bool(d.v8_vct2_switched),
        'planner_structural_candidates': int(d.planner_structural_candidates),
        'planner_examined_setups': int(d.planner_examined_setups),
        'planner_setup_cap_hits': int(d.planner_setup_cap_hits),
        'planner_legal_responses': int(d.planner_legal_responses),
    }


def replay_game_record(item: dict, make_agent) -> dict:
    """Replay the loser's every move from the opening to the end, restoring the E4-v2 cooldown and caching
    diagnostics. m is not known here, so the record keeps the first mismatch; ``reproduced_through`` judges a game
    through its m once the truth walk has found it (V9-OBSERVE-1 §2)."""
    from renju import Game

    loser_parity = 0 if item['loser_color'] == 'black' else 1
    agent = make_agent(item)
    game = Game()
    moves = [tuple(m) for m in item['moves']]
    opening_len = int(item.get('opening_len', 5))
    plies_diag: dict[str, dict] = {}
    mismatches: list[dict] = []
    started = perf_counter()

    for idx, mv in enumerate(moves):
        ply = idx + 1  # 1-indexed ply after playing mv
        if idx >= opening_len and idx % 2 == loser_parity:
            t0 = perf_counter()
            chosen = tuple(agent.select_move(game))
            dt = perf_counter() - t0
            matched = chosen == mv
            plies_diag[str(ply)] = {
                'recorded_move': [mv[0], mv[1]],
                'replayed_move': [chosen[0], chosen[1]],
                'matched': matched,
                'seconds': round(dt, 4),
                'diagnostics': _extract_diag(agent),
            }
            if not matched:
                mismatches.append({'ply': ply, 'recorded': [mv[0], mv[1]], 'replayed': [chosen[0], chosen[1]]})
        game.play(*mv)

    loser_plies = sorted(int(k) for k in plies_diag)
    return {
        'game_key': item['game_key'],
        'bundle': item['bundle'],
        'opening_id': item['opening_id'],
        'loser_color': item['loser_color'],
        'model_name': item['model_name'],
        'factor': item['factor'],
        'whole_game_reproduced': len(mismatches) == 0,
        'first_mismatch_ply': mismatches[0]['ply'] if mismatches else None,
        'first_loser_ply': loser_plies[0] if loser_plies else None,
        'last_loser_ply': loser_plies[-1] if loser_plies else None,
        'mismatches': mismatches,
        'plies': plies_diag,
        'seconds': round(perf_counter() - started, 3),
    }


def reproduced_through(replay_row: dict, ply: int) -> bool:
    """V9-OBSERVE-1 §2: the loser's moves equal the record from the opening through ``ply`` (m)."""
    require(replay_row is not None and 'first_mismatch_ply' in replay_row and 'plies' in replay_row,
            'replay row missing: reproduction cannot be judged')
    require(str(int(ply)) in replay_row['plies'], f'ply {ply} is not a replayed loser move')
    first = replay_row['first_mismatch_ply']
    return first is None or int(first) > int(ply)


def replay_bounds(rows: list[dict]) -> dict:
    """Bounds on the through-m reproduction rate before m is known: the whole-game rate is a lower bound; a mismatch
    at the first loser move fails every m, so the games without one give an upper bound."""
    n = len(rows)
    lower = sum(1 for r in rows if r['whole_game_reproduced'])
    upper = sum(1 for r in rows if r['first_mismatch_ply'] is None
                or r['first_loser_ply'] is None or int(r['first_mismatch_ply']) > int(r['first_loser_ply']))
    lo, hi = (lower / n, upper / n) if n else (0.0, 0.0)
    if lo >= REPRO_MIN_RATE:
        status = 'REPRODUCED'
    elif hi < REPRO_MIN_RATE:
        status = 'STOP_NOT_REPRODUCED'
    else:
        status = 'PREFIX_CHECK_REQUIRED'
    return {'games': n, 'whole_game_reproduced': lower, 'upper_bound_reproduced': upper,
            'lower_rate': round(lo, 6), 'upper_rate': round(hi, 6), 'status': status}


# --- truth & cause classification (CPU) ---------------------------------------------------------------------------

def _default_truth_solve(moves, budget: dict) -> dict:
    import h7_e4_truth as truth
    return truth.solve(moves, budget)


def _default_depth1_status(moves, move, budget: dict) -> str:
    import h7_web_loss_review as wlr
    return wlr.depth1_status(moves, move, budget=budget)


def _is_white_planner_setup(after_m_moves: list[tuple[int, int]], witness_first_move: tuple[int, int] | None) -> bool:
    """Check if witness_first_move is a White complex-threat (33/43/44) setup skipped when AI is Black."""
    if witness_first_move is None:
        return False
    from renju import WHITE, Game
    from search.threat_planning import future_setups

    g = Game()
    for r, c in after_m_moves:
        g.play(r, c)
    # future_setups returns {setup move: Setup} (not a tuple): the witness is a planner setup when it is a key.
    setups = future_setups(g, WHITE)
    return (int(witness_first_move[0]), int(witness_first_move[1])) in setups


def classify_causes(loser_color: str, m_move: tuple[int, int], safe_alts: list[tuple[int, int]],
                    diag: dict, witness_first_move: tuple[int, int] | None,
                    after_m_moves: list[tuple[int, int]], *,
                    white_planner_fn=_is_white_planner_setup) -> dict:
    """Compute V9-OBSERVE-1 §3.2 multi-label cause categories from frozen diagnostics."""
    for key in ('v8_route', 'v8_root_visits', 'v8_vct_checked', 'v8_root_checked', 'v8_vct2_checked'):
        require(key in diag, f'diagnostics miss {key}: refusing to classify')
    m = tuple(m_move)
    alts = {tuple(a) for a in safe_alts}
    route = diag['v8_route']
    require(isinstance(route, str) and route != '', 'diagnostics carry an empty v8_route: refusing to classify')
    cats: list[str] = []

    if route != 'tree':
        cats.append('T-route')
        if route:
            cats.append(f'{T_ROUTE_PREFIX}{route}')
    else:
        visits_raw = diag['v8_root_visits']
        require(len(visits_raw) > 0, 'tree route without root children: refusing to classify (C1 would be spurious)')
        visits_map = {(int(mv[0]), int(mv[1])): int(v) for mv, v, _ in visits_raw}
        root_children = set(visits_map)
        alts_in_root = alts & root_children
        if not alts_in_root:
            cats.append('C1')
        else:
            visited_alts = [a for a in alts_in_root if visits_map.get(a, 0) > 0]
            if not visited_alts:
                cats.append('C2')
            else:
                m_visits = visits_map.get(m, 0)
                if any(m_visits >= visits_map.get(a, 0) for a in visited_alts):
                    cats.append('C3')

    # C4 (layered UNKNOWN acceptance), C5 (unchecked), C6 (checked SAFE but truth found loss).
    layer_maps = {
        'C4-stage': {(int(mv[0]), int(mv[1])): st for mv, st in diag['v8_vct_checked']},
        'C4-root': {(int(mv[0]), int(mv[1])): st for mv, st in diag['v8_root_checked']},
        'C4-vct2': {(int(mv[0]), int(mv[1])): st for mv, st in diag['v8_vct2_checked']},
    }
    seen_statuses = []
    for layer_cat, lmap in layer_maps.items():
        if m in lmap:
            st = lmap[m]
            seen_statuses.append(st)
            if st == 'UNKNOWN':
                cats.append(layer_cat)

    if any(c in cats for c in ('C4-stage', 'C4-root', 'C4-vct2')):
        cats.append('C4')
    if not seen_statuses:
        cats.append('C5')
    elif all(st == 'SAFE' for st in seen_statuses):
        cats.append('C6')

    # P: relative planner (AI is Black, witness first move is White 33/43/44 setup).
    if loser_color == 'black' and witness_first_move is not None:
        if white_planner_fn(after_m_moves, witness_first_move):
            cats.append('P')

    return {'categories': sorted(set(cats)), 'route': route, 'checked_statuses': seen_statuses}


def observe_game(item: dict, replay_row: dict | None, *,
                 truth_solve_fn=_default_truth_solve,
                 depth1_status_fn=_default_depth1_status,
                 white_planner_fn=_is_white_planner_setup,
                 concept_tag_fn=None,
                 default_budget: dict = DEFAULT_TRUTH_BUDGET,
                 alt_budget: dict = ALT_TRUTH_BUDGET) -> dict:
    """Classify one game into CRITICAL_MISTAKE / H / U / Q (NO backtracking from H), or NOT_REPRODUCED when the
    replay differs from the record before or at m (Q: anywhere), which skips the alternatives."""
    from analysis.threats import ordered_moves
    from renju import Game

    require(replay_row is not None, f"{item['game_key']}: replay row missing")
    started = perf_counter()
    moves = [tuple(m) for m in item['moves']]
    opening_len = int(item.get('opening_len', 5))
    loser_parity = 0 if item['loser_color'] == 'black' else 1
    loser_plies = [i + 1 for i in range(opening_len, len(moves)) if i % 2 == loser_parity]

    walk = []
    for ply in reversed(loser_plies):
        r = truth_solve_fn(moves[:ply], default_budget)
        walk.append({
            'ply': ply,
            'move': [moves[ply - 1][0], moves[ply - 1][1]],
            'class': r['class'],
            'grade': r.get('grade'),
            'statuses': r.get('statuses'),
            'witness': r.get('witness'),
            'witness_line': r.get('witness_line'),
        })
        if r['class'] != 'PROVEN_WIN':
            break

    tail = [w for w in walk if w['class'] == 'PROVEN_WIN']
    base = {
        'game_key': item['game_key'],
        'bundle': item['bundle'],
        'opening_id': item['opening_id'],
        'loser_color': item['loser_color'],
        'model_name': item['model_name'],
        'factor': item['factor'],
        'walk_steps': len(walk),
        'tail_len': len(tail),
        'first_mismatch_ply': replay_row.get('first_mismatch_ply'),
    }

    if not tail:
        # No m: the whole game is the evidence, so it must be reproduced through the last loser move.
        need = loser_plies[-1] if loser_plies else None
        ok = need is None or reproduced_through(replay_row, need)
        return {**base, 'classification': 'Q' if ok else 'NOT_REPRODUCED', 'reproduced_through_ply': need,
                'first_loss': None, 'categories': [], 'seconds': round(perf_counter() - started, 3)}

    first = tail[-1]
    m_ply = int(first['ply'])
    m_move = (int(first['move'][0]), int(first['move'][1]))
    base['reproduced_through_ply'] = m_ply
    if not reproduced_through(replay_row, m_ply):
        return {**base, 'classification': 'NOT_REPRODUCED',
                'first_loss': {'ply': m_ply, 'move': [m_move[0], m_move[1]], 'grade': first.get('grade')},
                'categories': [], 'seconds': round(perf_counter() - started, 3)}
    before = moves[:m_ply - 1]
    g_before = Game()
    for mv in before:
        g_before.play(*mv)

    # Two-stage alternative evaluation (V9-OBSERVE-1 §3.1):
    # Stage 1: ALT_BUDGET depth <= 1 on all legal moves.
    # Stage 2: DEFAULT_BUDGET depth 0..2 on Stage-1 SAFE moves.
    safe_stage1: list[tuple[int, int]] = []
    a_unknown: list[tuple[int, int]] = []
    a_safe: list[tuple[int, int]] = []

    for alt in ordered_moves(g_before):
        if alt == m_move:
            continue
        st1 = depth1_status_fn(before, alt, alt_budget)
        if st1 == 'SAFE':
            safe_stage1.append(alt)
        elif st1.startswith('UNKNOWN'):
            a_unknown.append(alt)

    for alt in safe_stage1:
        r2 = truth_solve_fn([*before, alt], default_budget)
        if r2['class'] == 'NOT_FOUND':
            a_safe.append(alt)
        elif r2['class'] == 'UNKNOWN':
            a_unknown.append(alt)

    # Classification (explicitly NO backtracking from H!)
    if a_safe:
        cls = 'CRITICAL_MISTAKE'
    elif not a_unknown:
        cls = 'H'
    else:
        cls = 'U'

    witness = first.get('witness')
    witness_first = None
    if isinstance(witness, (list, tuple)) and len(witness) >= 2 and isinstance(witness[1], (list, tuple)):
        if len(witness[1]) == 2 and all(isinstance(v, int) for v in witness[1]):
            witness_first = (int(witness[1][0]), int(witness[1][1]))

    causes = {'categories': [], 'route': '', 'checked_statuses': []}
    concept_tags = None
    if cls == 'CRITICAL_MISTAKE':
        ply_entry = replay_row['plies'].get(str(m_ply))
        require(ply_entry is not None and ply_entry.get('matched') is True and 'diagnostics' in ply_entry,
                f"{item['game_key']}: no reproduced diagnostics at ply {m_ply}")
        diag = ply_entry['diagnostics']
        causes = classify_causes(
            item['loser_color'], m_move, a_safe, diag, witness_first, moves[:m_ply],
            white_planner_fn=white_planner_fn,
        )
        if concept_tag_fn is not None:
            from renju import BLACK, WHITE
            lcol = BLACK if item['loser_color'] == 'black' else WHITE
            concept_tags = concept_tag_fn(before, lcol, m_move, a_safe, witness,
                                          witness_line=first.get('witness_line'))

    return {
        **base,
        'classification': cls,
        'first_loss': {
            'ply': m_ply,
            'move': [m_move[0], m_move[1]],
            'grade': first.get('grade'),
            'witness': witness,
            'witness_len': len(first.get('witness_line') or []) if first.get('witness_line') else None,
            'safe_alternatives': [[r, c] for r, c in sorted(a_safe)],
            'unknown_alternatives': [[r, c] for r, c in sorted(a_unknown)],
            'stage1_safe_count': len(safe_stage1),
        },
        'route': causes['route'],
        'categories': causes['categories'],
        'concept_tags': concept_tags,
        'seconds': round(perf_counter() - started, 3),
    }


# --- statistics & mechanical stage-2 gate -------------------------------------------------------------------------

def bootstrap_rate_ci(rows: list[dict], predicate, samples: int, seed: int) -> dict:
    """Unique opening_id percentile bootstrap 95% CI for a binary category indicator over critical mistakes."""
    by_oid: dict[str, list[int]] = {}
    for r in rows:
        by_oid.setdefault(r['opening_id'], []).append(1 if predicate(r) else 0)
    oids = sorted(by_oid)
    n_rows = len(rows)
    if n_rows == 0 or not oids:
        return {'hits': 0, 'n': 0, 'rate': None, 'ci95': [None, None], 'ci95_low': None, 'ci95_high': None}
    hits = sum(sum(v) for v in by_oid.values())
    rate = hits / n_rows
    unit_hits = [sum(by_oid[oid]) for oid in oids]
    unit_cnts = [len(by_oid[oid]) for oid in oids]
    m = len(oids)
    rng = Random(seed)
    vals = []
    for _ in range(samples):
        sh, sc = 0, 0
        for _ in range(m):
            idx = rng.randrange(m)
            sh += unit_hits[idx]
            sc += unit_cnts[idx]
        vals.append(sh / sc if sc else 0.0)
    vals.sort()
    lo = vals[int(0.025 * samples)]
    hi = vals[min(samples - 1, int(0.975 * samples))]
    return {
        'hits': hits,
        'n': n_rows,
        'unique_openings': m,
        'rate': round(rate, 6),
        'ci95': [round(lo, 6), round(hi, 6)],
        'ci95_low': round(lo, 6),
        'ci95_high': round(hi, 6),
    }


def summarize_bundle(rows: list[dict], *, samples: int = BOOTSTRAP_SAMPLES,
                     seed: int = s1_seeds.OBSERVE_BOOTSTRAP_SEED) -> dict:
    """Aggregate counts (CRITICAL_MISTAKE/H/Q/U), category rates + bootstrap CIs, and breakdowns. NOT_REPRODUCED
    games leave every denominator and are only counted."""
    counts = {'CRITICAL_MISTAKE': 0, 'H': 0, 'U': 0, 'Q': 0}
    judged = [r for r in rows if r['classification'] != 'NOT_REPRODUCED']
    for r in judged:
        require(r['classification'] in counts, f"unknown classification {r['classification']!r}")
        counts[r['classification']] += 1
    total = len(judged)
    cm = [r for r in judged if r['classification'] == 'CRITICAL_MISTAKE']

    # Discover dynamic T-route:<route> subcategories in deterministic order.
    t_subs = sorted({c for r in cm for c in r.get('categories', []) if c.startswith(T_ROUTE_PREFIX)})
    cat_keys = [*ALL_REPORT_CATEGORIES, *t_subs]
    categories = {}
    for idx, cat in enumerate(cat_keys):
        # Deterministic per-category bootstrap stream from the contract bootstrap seed.
        categories[cat] = bootstrap_rate_ci(cm, lambda r, k=cat: k in r.get('categories', []),
                                            samples, seed + idx)

    by_color: dict[str, int] = {}
    by_model: dict[str, int] = {}
    by_route: dict[str, int] = {}
    plies: list[int] = []
    for r in cm:
        by_color[r['loser_color']] = by_color.get(r['loser_color'], 0) + 1
        by_model[r['model_name']] = by_model.get(r['model_name'], 0) + 1
        by_route[r.get('route', '')] = by_route.get(r.get('route', ''), 0) + 1
        if r.get('first_loss') and r['first_loss'].get('ply') is not None:
            plies.append(int(r['first_loss']['ply']))

    return {
        'sampled_games': len(rows),
        'not_reproduced': len(rows) - total,
        'reproduction_rate': round(total / len(rows), 6) if rows else None,
        'total_games': total,
        'counts': counts,
        'rates_over_total': {k: round(v / total, 6) if total else None for k, v in counts.items()},
        'critical_mistakes': len(cm),
        'categories': categories,
        'breakdowns': {
            'by_loser_color': by_color,
            'by_model': by_model,
            'by_route': by_route,
            'ply_mean': round(sum(plies) / len(plies), 2) if plies else None,
        },
    }


def judge_stage2_gate(s400_summary: dict, s50_summary: dict | None = None) -> dict:
    """Mechanical V9-ENTRY-2 §2.2 stage-2 gate decision.

    Rules:
      - Primary bundle S400-A: eligible category with rate >= 0.20 AND ci95_low >= 0.10.
      - C3 NEVER opens Stage 2 (recorded as learning_input_only).
      - If S400-A critical_mistakes < 50: may use S50-A as auxiliary when S50-A passes threshold AND
        S400-A trend is not opposite: S400-A has >= 1 critical mistake, the category has >= 1 hit there and its
        S400-A rate >= 0.10 (half the 0.20 threshold). With 0 S400-A critical mistakes S50-A never opens alone.
      - Multi-category tie-break: (1) highest ci95_low, (2) highest rate, (3) V9-ENTRY-2 §2.2 table order.
    """
    n400 = int(s400_summary.get('critical_mistakes', 0))
    cats400 = s400_summary.get('categories', {})
    cats50 = (s50_summary or {}).get('categories', {})

    # Build ordered eligible list: fixed table first, then T-route:<route> sorted alphabetically.
    t_subs = sorted({k for k in (*cats400, *cats50) if k.startswith(T_ROUTE_PREFIX)})
    eligible_order = [
        *STAGE2_CANDIDATE_MAP,
        *((k, k, f'route-specific candidate for {k}') for k in t_subs),
    ]

    use_aux = n400 < STAGE2_MIN_S400_N and s50_summary is not None
    passing = []
    for order_idx, (cat, cand, desc) in enumerate(eligible_order):
        st400 = cats400.get(cat, {})
        r400, lo400 = st400.get('rate'), st400.get('ci95_low')
        if not use_aux:
            if r400 is not None and lo400 is not None and r400 >= STAGE2_RATE_MIN and lo400 >= STAGE2_CI_LOW_MIN:
                passing.append({
                    'category': cat, 'candidate': cand, 'description': desc, 'source': 'S400-A',
                    'rate': r400, 'ci95_low': lo400, 'order_idx': order_idx,
                })
        else:
            st50 = cats50.get(cat, {})
            r50, lo50 = st50.get('rate'), st50.get('ci95_low')
            # Auxiliary rule: S400-A itself passes OR (S50-A passes AND S400-A trend is not opposite).
            s400_passes = (r400 is not None and lo400 is not None
                           and r400 >= STAGE2_RATE_MIN and lo400 >= STAGE2_CI_LOW_MIN)
            s50_passes = (r50 is not None and lo50 is not None
                          and r50 >= STAGE2_RATE_MIN and lo50 >= STAGE2_CI_LOW_MIN)
            s400_not_opposite = (n400 > 0 and r400 is not None and st400.get('hits', 0) > 0
                                 and r400 >= STAGE2_AUX_S400_RATE_MIN)
            if s400_passes:
                passing.append({
                    'category': cat, 'candidate': cand, 'description': desc, 'source': 'S400-A',
                    'rate': r400, 'ci95_low': lo400, 'order_idx': order_idx,
                })
            elif s50_passes and s400_not_opposite:
                passing.append({
                    'category': cat, 'candidate': cand, 'description': desc, 'source': 'S50-A_auxiliary',
                    'rate': r50, 'ci95_low': lo50, 's400_rate': r400, 'order_idx': order_idx,
                })

    c3_400 = cats400.get('C3', {})
    c3_exceeded = bool(c3_400.get('rate') is not None and c3_400.get('ci95_low') is not None
                       and c3_400['rate'] >= STAGE2_RATE_MIN and c3_400['ci95_low'] >= STAGE2_CI_LOW_MIN)

    if not passing:
        verdict = 'DO_NOT_OPEN_STAGE2_C3_LEARNING_ONLY' if c3_exceeded else 'DO_NOT_OPEN_STAGE2'
        return {
            'verdict': verdict,
            'open_stage2': False,
            'selected': None,
            'passing_categories': [],
            'used_s50_auxiliary': use_aux,
            'c3_exceeded_threshold': c3_exceeded,
            'c3_note': 'C3 never opens Stage 2 (learning track input only per V9-ENTRY-2 §2.2)',
        }

    # Tie-break: highest ci95_low, highest point estimate, then V9-ENTRY-2 §2.2 table order.
    passing.sort(key=lambda x: (-x['ci95_low'], -x['rate'], x['order_idx']))
    selected = passing[0]
    return {
        'verdict': 'OPEN_STAGE2',
        'open_stage2': True,
        'selected': {k: v for k, v in selected.items() if k != 'order_idx'},
        'passing_categories': [{k: v for k, v in p.items() if k != 'order_idx'} for p in passing],
        'used_s50_auxiliary': use_aux,
        'c3_exceeded_threshold': c3_exceeded,
        'c3_note': 'C3 excluded from Stage 2 gate per V9-ENTRY-2 §2.2',
    }


# --- CLI stages (prepare, replay, observe-S400, observe-S50, report, verify) --------------------------------------

def _load_bundle_losses(c: dict, bundle: str, root: Path) -> tuple[list[dict], dict[str, str]]:
    """Load all non-draw losses for a bundle and compute raw JSONL SHA-256s."""
    losses: list[dict] = []
    shas: dict[str, str] = {}
    if bundle in ('S400-A', 'S50-A'):
        for arm in c['bundles']['primary'][bundle]:
            jpath = root / arm['jsonl']
            require(jpath.is_file(), f'{jpath}: raw arena JSONL missing')
            shas[arm['jsonl']] = file_sha256(jpath)
            for line in jpath.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                rec = _loser_info_from_game(json.loads(line), arm_meta=arm, bundle=bundle)
                if rec is not None:
                    losses.append(rec)
    elif bundle in ('S400-B', 'S50-B'):
        b2 = c['bundles']['descriptive'][bundle]
        jpath = root / b2['jsonl']
        require(jpath.is_file(), f'{jpath}: BUDGET-2 confirm JSONL missing')
        actual_sha = file_sha256(jpath)
        require(actual_sha == b2['jsonl_expected_sha256'], f'{jpath}: confirm JSONL SHA mismatch')
        shas[b2['jsonl']] = actual_sha
        for line in jpath.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            rec = _loser_info_from_game(json.loads(line), arm_meta=b2, bundle=bundle)
            if rec is not None:
                losses.append(rec)
    return losses, shas


def _run_frozen_check(root: Path) -> dict:
    cmd = [sys.executable, str(root / 'scripts/check_track_b_frozen.py')]
    env = {**subprocess.os.environ, 'PYTHONPATH': str(root / 'src')}
    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    require(proc.returncode == 0, f'check_track_b_frozen.py failed:\n{proc.stdout}\n{proc.stderr}')
    return {'passed': True, 'lines': proc.stdout.strip().splitlines()[-3:]}


def prepare(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'prepare')
    out = root / c['output']['prepare']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, [])
    frozen = _run_frozen_check(root)

    samples_dir = root / RUNS
    samples_dir.mkdir(parents=True, exist_ok=True)
    raw_shas: dict[str, str] = {}
    bundle_samples: dict[str, list[dict]] = {}
    pilot_info: dict[str, dict] = {}

    for bname in ('S400-A', 'S50-A', 'S400-B', 'S50-B'):
        losses, shas = _load_bundle_losses(c, bname, root)
        raw_shas.update(shas)
        target = SAMPLE_TARGET if bname in ('S400-A', 'S50-A') else None
        b_offset = {'S400-A': 0, 'S50-A': 1, 'S400-B': 2, 'S50-B': 3}[bname]
        sampled = sample_unique_opening_losses(losses, target, c['sampling']['sample_seed'] + b_offset)
        bundle_samples[bname] = sampled

    # Optional pilot timing on desktop (skipped only if --skip-pilot-for-tests in unit tests).
    if not getattr(args, 'skip_pilot_for_tests', False):
        import h7c_budget as hb
        import h7r_budget2 as b2
        from run_mcts_v8_benchmark import derive_seed

        b2.install_and_verify_fast5()
        for bname in ('S400-A', 'S50-A'):
            pilot_items = bundle_samples[bname][:PILOT_GAMES_PER_BUNDLE]
            gpu_s, cpu_s = 0.0, 0.0
            for idx, item in enumerate(pilot_items):
                def _mk(it):
                    s = derive_seed(it['seed'], it['loser_side'])
                    return hb.make_budget_agent(it['factor'], str(root / it['policy_path']),
                                                str(root / it['value_path']), s, args.device)
                rr = replay_game_record(item, _mk)
                gpu_s += rr['seconds']
                ob = observe_game(item, rr)
                cpu_s += ob['seconds']
                log(f'[v9-observe pilot {bname}] {idx + 1}/{len(pilot_items)} gpu={gpu_s:.1f}s cpu={cpu_s:.1f}s',
                    flush=True)
            pinfo = apply_pilot_reduction(cpu_s, gpu_s, len(pilot_items))
            pilot_info[bname] = pinfo
            if pinfo['reduced']:
                bundle_samples[bname] = bundle_samples[bname][:pinfo['selected_count']]
    else:
        for bname in ('S400-A', 'S50-A'):
            pilot_info[bname] = {'pilot_n': 0, 'reduced': False, 'selected_count': len(bundle_samples[bname])}

    manifest_path = samples_dir / 'samples.json'
    manifest_body = {'experiment_sha256': eid, 'bundles': bundle_samples}
    manifest_path.write_text(json.dumps(manifest_body, indent=1) + '\n', encoding='utf-8')

    rec = {
        'format': 'v9-observe-prepare-v1',
        **log_field(args, 'prepare'),
        **stamp(sha, eid, guard.check()),
        'frozen': frozen,
        'raw_jsonl_sha256': raw_shas,
        'samples_path': manifest_path.relative_to(root).as_posix(),
        'samples_sha256': file_sha256(manifest_path),
        'sample_counts': {k: len(v) for k, v in bundle_samples.items()},
        'pilot': pilot_info,
    }
    p1.publish(out, rec)
    return rec


def replay(args, root=ROOT, log=print) -> dict:
    import h7c_budget as hb
    import h7r_budget2 as b2
    from hybrid.progress import Progress
    from run_mcts_v8_benchmark import derive_seed

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'replay')
    prep = committed_record(root, c['output']['prepare'], 'prepare record', eid)
    out = root / c['output']['replay']
    require(not out.exists(), f'{out} exists: never overwritten')
    require(args.device.startswith('cuda'), f'V9-OBSERVE-1 replay requires cuda (got {args.device!r})')
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['prepare']])

    mpath = root / prep['samples_path']
    require(mpath.is_file() and file_sha256(mpath) == prep['samples_sha256'], 'samples.json SHA mismatch')
    samples = json.loads(mpath.read_text(encoding='utf-8'))['bundles']
    b2.install_and_verify_fast5()

    all_items = [it for b in ('S400-A', 'S50-A', 'S400-B', 'S50-B') for it in samples[b]]
    jsonl = root / RUNS / 'replay.jsonl'
    done: dict[str, dict] = {}
    if jsonl.is_file():
        for line in jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                done[row['game_key']] = row
    todo = [it for it in all_items if it['game_key'] not in done]
    prog = Progress('v9-observe-replay', len(all_items), 'games')
    if done:
        prog.update(len(done))
    with jsonl.open('a', encoding='utf-8') as handle:
        for item in todo:
            def _mk(it):
                s = derive_seed(it['seed'], it['loser_side'])
                return hb.make_budget_agent(it['factor'], str(root / it['policy_path']),
                                            str(root / it['value_path']), s, args.device)
            row = replay_game_record(item, _mk)
            handle.write(json.dumps(row, separators=(',', ':')) + '\n')
            handle.flush()
            done[row['game_key']] = row
            prog.update(1)

    # m is known only after the truth walk: bound the through-m rate here, judge it exactly in observe / report.
    by_bundle = {b: replay_bounds([done[it['game_key']] for it in samples[b]])
                 for b in ('S400-A', 'S50-A', 'S400-B', 'S50-B')}
    primary = replay_bounds([done[it['game_key']] for b in ('S400-A', 'S50-A') for it in samples[b]])
    status = primary['status']

    rec = {
        'format': 'v9-observe-replay-v1',
        **log_field(args, 'replay'),
        **stamp(sha, eid, guard.check()),
        'status': status,
        'device': args.device,
        'reproduction_unit': "loser moves from the opening through m (judged in observe; bounds here)",
        'primary_bounds': primary,
        'by_bundle': by_bundle,
        'replay_jsonl': jsonl.relative_to(root).as_posix(),
        'replay_jsonl_sha256': file_sha256(jsonl),
    }
    p1.publish(out, rec)
    return rec


def _observe_worker(task: tuple[dict, dict]) -> dict:
    import h7r_budget2 as b2
    from analysis import v9_concepts as vc

    b2.install_and_verify_fast5()
    item, replay_row = task
    return observe_game(item, replay_row, concept_tag_fn=vc.tag_critical_mistake)


def _observe_stage(stage: str, bundles: tuple[str, ...], args, root=ROOT, log=print) -> dict:
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, stage)
    prep = committed_record(root, c['output']['prepare'], 'prepare record', eid)
    rep = committed_record(root, c['output']['replay'], 'replay record', eid)
    require(rep.get('status') in ('REPRODUCED', 'PREFIX_CHECK_REQUIRED'),
            f"replay status is {rep.get('status')}: observe refused")
    out = root / c['output'][stage]
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['prepare'], c['output']['replay']])

    samples = json.loads((root / prep['samples_path']).read_text(encoding='utf-8'))['bundles']
    replay_by_key = {
        r['game_key']: r
        for line in (root / rep['replay_jsonl']).read_text(encoding='utf-8').splitlines()
        if line.strip()
        for r in [json.loads(line)]
    }
    # Every sampled game: reproduction through m is judged per game (NOT_REPRODUCED rows are kept and counted).
    items = [it for b in bundles for it in samples[b]]
    jsonl = root / RUNS / f'{stage}.jsonl'
    done: dict[str, dict] = {}
    if jsonl.is_file():
        for line in jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                done[row['game_key']] = row
    todo = [(it, replay_by_key[it['game_key']]) for it in items if it['game_key'] not in done]
    workers = int(getattr(args, 'workers', 8))
    if todo:
        pool_of = (lambda: ThreadPoolExecutor(max_workers=1)) if getattr(args, 'threads_for_tests', False) else (
            lambda: ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')))
        with jsonl.open('a', encoding='utf-8') as handle, pool_of() as pool:
            def keep(_, row):
                handle.write(json.dumps(row, separators=(',', ':')) + '\n')
                handle.flush()
                done[row['game_key']] = row
            run_chunks(pool, _observe_worker, todo, Progress(f'v9-{stage}', len(todo), 'games'),
                       lambda _: 1, unit_name='games', on_result=keep)

    ordered = [done[it['game_key']] for it in items]
    by_bundle = {b: summarize_bundle([r for r in ordered if r['bundle'] == b],
                                     samples=c['bootstrap']['samples'], seed=c['bootstrap']['seed'])
                 for b in bundles}
    rec = {
        'format': f'v9-observe-{stage}-v1',
        **log_field(args, stage),
        **stamp(sha, eid, guard.check()),
        'bundles': list(bundles),
        'jsonl': jsonl.relative_to(root).as_posix(),
        'jsonl_sha256': file_sha256(jsonl),
        'summary': by_bundle,
    }
    p1.publish(out, rec)
    return rec


def report(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'report')
    obs400 = committed_record(root, c['output']['observe-S400'], 'observe-S400 record', eid)
    obs50 = committed_record(root, c['output']['observe-S50'], 'observe-S50 record', eid)
    out = root / c['output']['report']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c,
                  [c['output']['observe-S400'], c['output']['observe-S50']])

    s400_a = obs400['summary']['S400-A']
    s50_a = obs50['summary']['S50-A']
    diff = {}
    for cat in ALL_REPORT_CATEGORIES:
        r4 = s400_a['categories'].get(cat, {}).get('rate')
        r5 = s50_a['categories'].get(cat, {}).get('rate')
        diff[cat] = None if r4 is None or r5 is None else round(r4 - r5, 6)

    rep_n = s400_a['sampled_games'] + s50_a['sampled_games']
    rep_ok = s400_a['total_games'] + s50_a['total_games']
    rep_rate = rep_ok / rep_n if rep_n else 0.0
    reproduction = {
        'unit': 'loser moves from the opening through m (Q: through the last loser move)',
        'bundles': ['S400-A', 'S50-A'], 'games': rep_n, 'reproduced': rep_ok, 'rate': round(rep_rate, 6),
        'min_rate': REPRO_MIN_RATE,
        'status': 'REPRODUCED' if rep_rate >= REPRO_MIN_RATE else 'STOP_NOT_REPRODUCED',
    }
    if reproduction['status'] == 'REPRODUCED':
        gate = judge_stage2_gate(s400_a, s50_a)
    else:
        gate = {'verdict': 'STOP_NOT_REPRODUCED', 'open_stage2': False, 'selected': None,
                'passing_categories': [], 'reason': f'primary reproduction {rep_rate:.4f} < {REPRO_MIN_RATE}'}

    # Concept tag appendix (descriptive only, never in gate).
    tag_counts: dict[str, dict[str, int]] = {'S400-A': {}, 'S50-A': {}}
    for rec_obs, bkey in ((obs400, 'S400-A'), (obs50, 'S50-A')):
        jpath = root / rec_obs['jsonl']
        if jpath.is_file():
            for line in jpath.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('bundle') != bkey or row.get('classification') != 'CRITICAL_MISTAKE':
                    continue
                tags = (row.get('concept_tags') or {}).get('refutation_concepts', [])
                for t in tags:
                    tag_counts[bkey][t] = tag_counts[bkey].get(t, 0) + 1

    rec = {
        'format': 'v9-observe-report-v1',
        **log_field(args, 'report'),
        **stamp(sha, eid, guard.check()),
        'reproduction': reproduction,
        'primary': {'S400-A': s400_a, 'S50-A': s50_a, 'diff_S400_minus_S50': diff},
        'descriptive': {
            'S400-B': obs400['summary'].get('S400-B'),
            'S50-B': obs50['summary'].get('S50-B'),
            'WEB': {'mode': 're_search_observation', 'path': WEB_CORPUS},
        },
        'stage2_gate': gate,
        'concept_tag_appendix': tag_counts,
    }
    p1.publish(out, rec)
    return rec


def check_stamp(c: dict, eid: str, rec: dict, stage: str, root, contract_rel: str = CONTRACT) -> None:
    rel = c['output'][stage]
    git = rec.get('git') or {}
    expected_fmt = f'v9-observe-{stage}-v1'
    require(rec.get('format') == expected_fmt and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{rel}: not a {stage} record of this experiment from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{rel}: contract file SHA mismatch at commit {git["commit"][:12]}')
    then = json.loads(text)
    require(experiment_sha256(then) == eid and then['approved'].get(stage) is True,
            f'{rel}: {stage} was not approved at its commit')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(args.contract, root)
    rel = c['output'][args.stage]
    rec = json.loads((root / rel).read_text(encoding='utf-8'))
    crel = contract_path(args.contract, root).relative_to(root).as_posix()
    check_stamp(c, eid, rec, args.stage, root, contract_rel=crel)
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'exit_code': 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd')
    for name in ('prepare', 'replay', 'observe-S400', 'observe-S50', 'report'):
        p = sub.add_parser(name)
        p.add_argument('--contract', default=None)
        p.add_argument('--device', default='cuda')
        p.add_argument('--workers', type=int, default=8)
        p.add_argument('--log-name', default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args()
    if not args.cmd:
        parser.error('command required')
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(body)}), flush=True)
        return
    fn = {
        'prepare': prepare,
        'replay': replay,
        'observe-S400': lambda a: _observe_stage('observe-S400', ('S400-A', 'S400-B'), a),
        'observe-S50': lambda a: _observe_stage('observe-S50', ('S50-A', 'S50-B'), a),
        'report': report,
        'verify': verify,
    }[args.cmd]
    print(json.dumps(fn(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
