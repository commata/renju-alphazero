"""R3-S400-REARENA-1: budget-mismatch diagnostic re-evaluating R3 c1 (L1 + c5) vs champion (H3 + c5)
at S400 on both sides over O1-dev-c / O1-dev-d (docs/h7r/r3/R3-S400-REARENA-1-draft.md).

    prepare         (approved.prepare) verify L1/H3/c5 models, O1-dev-c/d, R3 c1 S50 reference records, and seeds
    arena-contract  (approved.arena)   write the v2 Arena contract (both sides budget=8)
    arena           (approved.arena)   play both 300-pair S400 arms (resume-safe) and publish paired judge.json
    verify          re-verify prepare or arena record against its commit, approval, and raw arm records

Decision rule (pre-registered):
    tested_illegal > 0 or opponent_illegal_pairs -> INVALID_ILLEGAL
    delta_budget.lower_one_sided > 0 and P_S400.upper_one_sided >= 0 -> CONSISTENT_WITH_MISMATCH
    P_S400.upper_one_sided < 0 -> STILL_WEAKER_AT_S400
    otherwise -> INCONCLUSIVE (policy training held)

Development diagnostic only; never a promotion, confirmation, or R4 entry.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_budget as b1  # noqa: E402
import h7r_eval as cli  # noqa: E402
import h7r_p1 as p1  # noqa: E402
import h7r_s400_arena as sa  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402
from hybrid import h7r_eval as ev  # noqa: E402
from hybrid import h7r_eval_v2 as ev2  # noqa: E402
from hybrid import h7r_openings as op  # noqa: E402
from hybrid import h7r_seeds as v2_seeds  # noqa: E402
from hybrid.progress import Progress, run_chunks  # noqa: E402

FORMAT = 'h7r-s400-rearena-contract-v1'
CONTRACT_ID = 'R3-S400-REARENA-1'
D = 'docs/h7r/r3/R3-S400-REARENA-1'
CONTRACT = f'{D}/rearena-contract.json'
RUNS = 'runs/h7r/R3-S400-REARENA-1'
ARENA_CONTRACT = 'docs/h7r/contracts-v2/R3-S400-REARENA-1-ARENA.json'
ARENA_ID = 'R3-S400-REARENA-1-ARENA'
STAGES = ('prepare', 'arena')
FACTOR = 8
WORKERS = 6
PAIRS = 300
BOOTSTRAP_SEED = 20261241
STATS = {'alpha_one_sided': 0.025,
         'bootstrap': {'samples': 20_000, 'seed': BOOTSTRAP_SEED, 'method': 'percentile', 'unit': 'opening pair'}}
SUITES = (
    ('O1-dev-c', 'docs/h7r/suites/O1-dev-c.json', 9116),
    ('O1-dev-d', 'docs/h7r/suites/O1-dev-d.json', 9117),
)
R3_C1_JUDGE = 'docs/h7r/r3/R3-POLICY-LOOP-1/c1/judge.json'
R3_C1_S50_ARMS = {
    'O1-dev-c': 'runs/h7r/R3-POLICY-LOOP-1/c1/arena/O1-dev-c_L1_vs_champion.json',
    'O1-dev-d': 'runs/h7r/R3-POLICY-LOOP-1/c1/arena/O1-dev-d_L1_vs_champion.json',
}
MODEL_PATHS = {
    'L1': {'policy': 'runs/h7r/R3-POLICY-LOOP-1/c1/model/best.pt', 'value': 'runs/h7c/c5/value/best.pt'},
    'champion': {'policy': 'runs/h3_policy_64x4/best.pt', 'value': 'runs/h7c/c5/value/best.pt'},
}
SOURCES = (
    'scripts/h7r_s400_rearena.py',
    'scripts/h7r_s400_arena.py',
    'scripts/h7r_budget.py',
    'scripts/h7c_budget.py',
    'scripts/h7c_arena.py',
    'scripts/h7r_eval.py',
    'scripts/h7r_p1.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_eval_v2.py',
    'src/hybrid/h7r_openings.py',
)
KEYS = {
    'format', 'contract_id', 'status', 'approved', 'purpose', 'basis', 'draft', 'models',
    'arena', 'reading', 'seeds', 'stages', 'output', 'sources', 'scope',
}
SEED_KEY = re.compile(r'"(?:seed|run_seed|base_seed|confirm_seed|arena_seed)": (\d+)')


def contract_path(path, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def arm_name(suite_name: str) -> str:
    return f'{suite_name}_L1_S400_vs_champion_S400'


def contract_body(root=ROOT, sources=SOURCES) -> dict:
    root = Path(root)
    r3_judge = json.loads((root / R3_C1_JUDGE).read_text(encoding='utf-8'))
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in STAGES},
        'purpose': 'development diagnostic: re-evaluate R3-POLICY-LOOP-1 cycle-1 candidate (L1 + c5) against '
                   'champion (H3 + c5) with both sides at S400 (factor 8) on O1-dev-c/d (300 pairs each) and test '
                   'the paired budget shift delta_budget = P_S400 - P_S50; never a promotion',
        'basis': {
            'survey': 'docs/h7r/research/RL-SURVEY-1.md',
            'r3_c1_judge': {'path': R3_C1_JUDGE, 'sha256': file_sha256(root / R3_C1_JUDGE)},
            'r3_c1_s50_arm_records_sha256': dict(r3_judge['arm_records_sha256']),
            'r3_c1_s50_bounds': r3_judge['bounds']['P'],
        },
        'draft': {'path': f'{D}-draft.md'},
        'models': {
            'L1': {**MODEL_PATHS['L1'], 'identity': dict(r3_judge['models']['L'])},
            'champion': {**MODEL_PATHS['champion'], 'identity': dict(r3_judge['models']['champion'])},
        },
        'arena': {
            'tested_budget_factor': FACTOR,
            'opponent_budget_factor': FACTOR,
            'budget_name': f'S{50 * FACTOR}',
            'workers': WORKERS,
            'device': 'cuda',
            'suites': [
                {'name': name, 'path': rel, 'sha256': file_sha256(root / rel), 'pairs': PAIRS, 'seed': seed}
                for name, rel, seed in SUITES
            ],
            'stats': {'suite_weights': '50:50 fixed', **STATS},
        },
        'reading': {
            'bootstrap_method': 'joint stratified opening-pair bootstrap (50:50 suite weights, 20,000 samples, '
                                'seed 20261241, one-sided alpha 0.025) over opening_id-matched pairs '
                                '(s400_pair_score, s50_pair_score, class_id); class-level sensitivity reported',
            'table': [
                'tested_illegal > 0 or opponent_illegal_pairs non-empty: INVALID_ILLEGAL',
                'delta_budget.lower_one_sided > 0 and P_S400.upper_one_sided >= 0: CONSISTENT_WITH_MISMATCH '
                '(supports opening policy training as a follow-up variable to R3-S400-ACTOR-1)',
                'P_S400.upper_one_sided < 0: STILL_WEAKER_AT_S400 (hold policy training)',
                'otherwise: INCONCLUSIVE (hold policy training)',
            ],
            'scope': 'development diagnostic only; never a promotion, confirmation, or R4 entry',
        },
        'seeds': {
            'arena': {name: seed for name, _, seed in SUITES},
            'bootstrap': BOOTSTRAP_SEED,
            'registry': 'v2 Arena seeds (9101-9140)',
        },
        'stages': {
            'prepare': 'verify L1/H3/c5 files, O1-dev-c/d suites, R3 c1 S50 arm records, and unused seeds',
            'arena': 'write v2 Arena contract, play both 300-pair S400 arms, and publish paired judge',
        },
        'output': {
            'prepare': f'{D}/prepare.json',
            'arena_contract': ARENA_CONTRACT,
            'arena': f'{D}/judge.json',
            'runs': RUNS,
        },
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in sources],
        'scope': 'development diagnostic only; never changes champion, canonical, or web',
    }


def experiment_sha256(c: dict) -> str:
    return p1.experiment_sha256(c)


def load_contract(path=None, root=ROOT, stage=None, *, check_sources=True) -> tuple[dict, str, str]:
    root = Path(root)
    path = contract_path(path, root)
    c = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(c, dict) and set(c) == KEYS, f'{path}: contract keys differ')
    require(c['format'] == FORMAT and c['contract_id'] == CONTRACT_ID and c['status'] == 'fixed',
            f'{path}: not the fixed {CONTRACT_ID} contract')
    a = c['approved']
    require(isinstance(a, dict) and list(a) == list(STAGES) and all(type(v) is bool for v in a.values()),
            f'{path}: approved flags')
    for i, s in enumerate(STAGES):
        if a[s]:
            require(all(a[x] for x in STAGES[:i]), f'{path}: {s} approved before {list(STAGES[:i])}')
    require(c['arena']['tested_budget_factor'] == FACTOR and c['arena']['opponent_budget_factor'] == FACTOR
            and c['arena']['workers'] == WORKERS
            and [(x['name'], x['seed'], x['pairs']) for x in c['arena']['suites']] == [(n, s, PAIRS) for n, _, s in SUITES]
            and c['arena']['stats']['bootstrap'] == STATS['bootstrap'],
            f'{path}: arena parameters differ')
    if check_sources:
        changed = [r['path'] for r in c['sources'] if file_sha256(root / r['path']) != r['sha256']]
        require(not changed, f'checkout differs from pinned sources: {changed}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[stage] is True, f'{path}: {stage} is not approved')
    return c, file_sha256(path), experiment_sha256(c)


def stamp(sha, eid, git) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def log_field(args, prefix: str) -> dict:
    name = getattr(args, 'log_name', None)
    if name is None:
        return {}
    require(re.fullmatch(rf'{prefix}-[A-Za-z0-9]+\.log', name) is not None, f'--log-name {name!r}')
    return {'log_name': name}


def committed_record(root, rel, what, eid) -> dict:
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: {what} is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: {what} is of another experiment')
    return rec


def used_seeds(root) -> dict:
    root = Path(root)
    want = {seed for _, _, seed in SUITES}
    hits = {}
    for path in (root / 'docs').rglob('*.json'):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(D + '/') or rel == f'{D}-draft.json' or rel == ARENA_CONTRACT:
            continue
        for s in sorted({int(x) for x in SEED_KEY.findall(path.read_text(errors='ignore'))} & want):
            hits.setdefault(s, []).append(rel)
    return hits


def check_s50_reference_arms(c: dict, root: Path) -> dict:
    """Verify the raw R3 c1 S50 arm records match the SHA-256 committed in R3 c1 judge.json."""
    expected = c['basis']['r3_c1_s50_arm_records_sha256']
    out = {}
    for name, rel in R3_C1_S50_ARMS.items():
        path = root / rel
        require(path.is_file(), f'{rel}: missing R3 c1 S50 reference arm record')
        key = f'{name}_L1_vs_champion'
        actual = file_sha256(path)
        require(actual == expected[key], f'{rel}: SHA {actual[:12]} != committed R3 c1 {expected[key][:12]}')
        out[name] = {'path': rel, 'sha256': actual}
    return out


def prepare(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'prepare')
    out = root / c['output']['prepare']
    require(not out.exists(), f'{out} exists: never overwritten')
    guard = Guard(root, contract_path(args.contract, root), c, [
        R3_C1_JUDGE, *(rel for _, rel, _ in SUITES),
    ])
    for name, _, seed in SUITES:
        v2_seeds.check_arena_seed(seed)
        suite_path = root / dict((n, r) for n, r, _ in SUITES)[name]
        op.check_suite(json.loads(suite_path.read_text(encoding='utf-8')))
    hits = used_seeds(root)
    require(not hits, f'seeds already used in docs: {hits}')
    models = sa.check_models({'models': c['models']}, root)
    s50_refs = check_s50_reference_arms(c, root)
    rdir = root / RUNS
    left = sorted(p.relative_to(root).as_posix() for p in rdir.rglob('*')
                  if p.is_file() and p.parent.name != 'logs') if rdir.exists() else []
    require(not left, f'{RUNS} is not empty: {left}')
    rec = {
        'format': 'h7r-s400-rearena-prepare-v1', **log_field(args, 'prepare'), **stamp(sha, eid, guard.check()),
        'passed': True, 'models': models, 's50_reference_arms': s50_refs,
        'seeds_checked': {name: seed for name, _, seed in SUITES},
    }
    p1.publish(out, rec)
    log(f'[rearena] prepare PASS -> {out}', flush=True)
    return rec


# --- v2 Arena contract & play -------------------------------------------------------------------------------------

def arena_contract_body(c: dict, eid: str) -> dict:
    arms = []
    for spec in c['arena']['suites']:
        arms.append({
            'name': arm_name(spec['name']),
            'tested': {'model': 'L1', 'budget': FACTOR},
            'opponent': {'model': 'champion', 'budget': FACTOR},
            'pairs': spec['pairs'],
            'seed': spec['seed'],
            'suite': {'path': spec['path'], 'sha256': spec['sha256']},
        })
    return {
        'format': ev2.CONTRACT_FORMAT,
        'seed_policy': v2_seeds.POLICY,
        'contract_id': ARENA_ID,
        'purpose': 'pilot',
        'status': 'fixed',
        'meaning': f'R3-S400-REARENA-1 ({eid[:12]}): L1 + c5 vs champion (H3 + c5), both S400; diagnostic only',
        'models': c['models'],
        'arms': arms,
        'stats': STATS,
        'rearena': {'contract_id': CONTRACT_ID, 'experiment_sha256': eid},
    }


def arena_contract(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, _, eid = load_contract(args.contract, root, 'arena')
    committed_record(root, c['output']['prepare'], 'prepare record', eid)
    guard = Guard(root, contract_path(args.contract, root), c, [c['output']['prepare']])
    body = arena_contract_body(c, eid)
    path = root / ARENA_CONTRACT
    ev2.check_contract(body, path, root, check_files=False)
    ev2.check_unique(body, path, root)
    guard.check()
    p1.publish(path, body)
    log(f'[rearena] arena-contract written -> {path}', flush=True)
    return body


def play_arm(arena: dict, asha: str, arm: dict, root: Path, device: str,
             jsonl: Path, log=print, threads_for_tests: bool = False) -> dict:
    import h7c_arena as ar

    git = cli._git(False)
    openings = op.pick(cli._suite(arm, root), arm['pairs'], arm['seed'])
    identity = cli.arm_identity(arena, asha, arm, device, git)
    sig = cli._sha_json(identity)
    tasks = cli.build_tasks(arm, openings)
    finished = ar.load_finished(jsonl, {t['key'] for t in tasks}, sig, log=log)
    cli.check_games(list(finished.values()), tasks, arm['name'], sig)
    side = lambda s: {  # noqa: E731
        'policy': str(root / arena['models'][arm[s]['model']]['policy']),
        'value': str(root / arena['models'][arm[s]['model']]['value']),
        'budget': arm[s]['budget'],
    }
    sides = {'tested': side('tested'), 'opponent': side('opponent')}
    ctx = {'models': {'candidate': sides['tested'], 'parent': sides['opponent']}, 'sides': sides,
           'device': device, 'signature': sig, 'arm': arm['name']}
    todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
    log(f"[rearena] {arm['name']}: {len(tasks)} games ({len(finished)} done), workers {WORKERS}", flush=True)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    if todo:
        pool_of = (lambda: ThreadPoolExecutor(max_workers=1)) if threads_for_tests else (
            lambda: ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context('spawn')))
        with jsonl.open('a', encoding='utf-8') as out, pool_of() as pool:
            def keep(_, rows):
                cli.check_games(rows, tasks, arm['name'], sig)
                for row in rows:
                    out.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                out.flush()
            run_chunks(pool, cli._play_chunk, [[t] for t in todo],
                       Progress(f"rearena-{arm['name'][:12]}", len(todo), 'games'), len,
                       unit_name='games', on_result=keep)
    games = [finished[t['key']] for t in tasks]
    rec = {'format': f'{cli.ARENA_FORMAT}-arm', 'identity': identity, 'signature': sig, 'openings': openings,
           'wall_seconds': round(perf_counter() - started, 1), 'workers': WORKERS,
           'games_played_now': len(todo), 'games': games}
    rec['summary'] = ev.arm_summary(ev.pair_table(games, openings), arena['stats'])
    return rec


# --- paired judge -------------------------------------------------------------------------------------------------

def decide_rearena(p_s400: dict, delta_budget: dict, *, illegal: bool) -> str:
    """Pre-registered diagnostic decision rule."""
    if illegal:
        return 'INVALID_ILLEGAL'
    if delta_budget['lower_one_sided'] > 0 and p_s400['upper_one_sided'] >= 0:
        return 'CONSISTENT_WITH_MISMATCH'
    if p_s400['upper_one_sided'] < 0:
        return 'STILL_WEAKER_AT_S400'
    return 'INCONCLUSIVE'


def compute_judge(s400_tables: dict[str, dict], s50_tables: dict[str, dict], stats: dict = STATS, *,
                  expected_pairs: int = PAIRS) -> dict:
    """Paired opening_id stratified bootstrap of P_S400 and delta_budget = P_S400 - P_S50."""
    require(set(s400_tables) == set(s50_tables) == {n for n, _, _ in SUITES}, 'suite set mismatch')
    strata = {}
    per_suite = {}
    illegal = False
    for name in sorted(s400_tables):
        t400, t50 = s400_tables[name], s50_tables[name]
        if t400['tested_illegal'] > 0 or not t400['valid']:
            illegal = True
        by400 = {p['opening_id']: p for p in t400['pairs']}
        by50 = {p['opening_id']: p for p in t50['pairs']}
        require(len(by50) == expected_pairs, f'{name}: S50 reference pairs {len(by50)} != {expected_pairs}')
        if t400['valid']:
            require(set(by400) == set(by50) and len(by400) == expected_pairs,
                    f'{name}: S400 and S50 opening_id sets do not match exactly ({len(by400)} vs {len(by50)})')
        else:
            all400 = set(by400) | set(t400['opponent_illegal_pairs'])
            require(all400 == set(by50),
                    f'{name}: S400 openings (including opponent_illegal_pairs) do not match S50')
        rows = []
        for oid in sorted(by400):
            p4, p5 = by400[oid], by50[oid]
            require(p4['class_id'] == p5['class_id'], f'{name} {oid}: class_id mismatch')
            rows.append((p4['pair_score'], p5['pair_score'], p4['class_id']))
        strata[name] = rows
        per_suite[name] = {
            's400': ev.arm_summary(t400, stats),
            's50': ev.arm_summary(t50, stats),
            'delta_estimate': round(sum(a - b for a, b, _ in rows) / len(rows), 6) if rows else None,
        }
    if all(strata.values()):
        main = p1.stratified_bounds(strata, stats['bootstrap']['samples'], stats['bootstrap']['seed'],
                                    stats['alpha_one_sided'], unit='opening')
        sens = p1.stratified_bounds(strata, stats['bootstrap']['samples'], stats['bootstrap']['seed'],
                                    stats['alpha_one_sided'], unit='class')
        p_s400, delta_b = main['P'], main['D']
        reading_s400 = b1.label(p_s400)
        sens_block = {
            'P_S400': sens['P'], 'delta_budget': sens['D'],
            'reading_S400': b1.label(sens['P']),
            'decision': decide_rearena(sens['P'], sens['D'], illegal=illegal),
        }
    else:
        p_s400, delta_b, reading_s400, sens_block = None, None, 'INVALID', None
    decision = decide_rearena(p_s400, delta_b, illegal=illegal)
    return {
        'bounds': {'P_S400': p_s400, 'delta_budget': delta_b, 'unit': 'opening',
                   'units': {k: len(v) for k, v in strata.items()}},
        'reading_S400': reading_s400,
        'sensitivity_class_level': sens_block,
        'per_suite': per_suite,
        'illegal': illegal,
        'decision': decision,
        'next': 'policy training may be opened as a follow-up contract to R3-S400-ACTOR-1'
                if decision == 'CONSISTENT_WITH_MISMATCH' else 'policy training held; keep VALUE_ONLY',
    }


def _table_from_arm_record(rec: dict) -> dict:
    return ev.pair_table(rec['games'], rec['openings'])


def arena(args, root=ROOT, log=print) -> dict:
    from hybrid.h7r_ledger import publish_json

    root = Path(root)
    c, sha, eid = load_contract(args.contract, root, 'arena')
    committed_record(root, c['output']['prepare'], 'prepare record', eid)
    apath = root / ARENA_CONTRACT
    require(apath.is_file() and committed(apath, root), f'{ARENA_CONTRACT}: not committed (run arena-contract first)')
    a_body, asha = ev2.load_contract(apath, root, check_files=False)
    require(a_body == json.loads(json.dumps(arena_contract_body(c, eid))),
            f'{ARENA_CONTRACT}: differs from contract expectation')
    out = root / c['output']['arena']
    require(not out.exists(), f'{out} exists: never overwritten')
    b1.no_cublas()
    require(args.device == 'cuda', f'--device {args.device!r}: {CONTRACT_ID} runs on cuda only')
    guard = Guard(root, contract_path(args.contract, root), c, [
        c['output']['prepare'], ARENA_CONTRACT, R3_C1_JUDGE, *(rel for _, rel, _ in SUITES),
    ])
    sa.check_models(a_body, root)
    s50_refs = check_s50_reference_arms(c, root)
    threads = getattr(args, 'threads_for_tests', False)
    adir = root / RUNS / 'arena'
    adir.mkdir(parents=True, exist_ok=True)
    s400_tables, s400_shas = {}, {}
    for spec, arm in zip(c['arena']['suites'], a_body['arms']):
        arm_json = adir / f"{arm['name']}.json"
        arm_jsonl = adir / f"{arm['name']}.jsonl"
        if arm_json.is_file():
            arec = json.loads(arm_json.read_text(encoding='utf-8'))
            require(arec.get('identity', {}).get('arena_contract_sha256') == asha
                    and len(arec.get('games', [])) == 2 * PAIRS,
                    f'{arm_json}: arm record of another contract or incomplete')
        else:
            arec = play_arm(a_body, asha, arm, root, args.device, arm_jsonl, log=log, threads_for_tests=threads)
            publish_json(arm_json, arec)
        s400_tables[spec['name']] = _table_from_arm_record(arec)
        s400_shas[arm['name']] = file_sha256(arm_json)
    s50_tables = {name: _table_from_arm_record(json.loads((root / rel).read_text(encoding='utf-8')))
                  for name, rel in R3_C1_S50_ARMS.items()}
    judged = compute_judge(s400_tables, s50_tables, STATS)
    rec = {
        'format': 'h7r-s400-rearena-arena-v1', **log_field(args, 'arena'), **stamp(sha, eid, guard.check()),
        'arena_contract_id': ARENA_ID, 'arena_contract_sha256': asha,
        's400_arm_records_sha256': s400_shas, 's50_reference_arms': s50_refs,
        'models': {k: v['identity'] for k, v in c['models'].items()},
        **judged,
        'scope': 'development diagnostic only; never a promotion, confirmation, or R4 entry',
    }
    p1.publish(out, rec)
    log(f"[rearena] judge {rec['decision']} (P_S400={rec['bounds']['P_S400']['estimate']:+.4f}, "
        f"delta={rec['bounds']['delta_budget']['estimate']:+.4f}) -> {out}", flush=True)
    return rec


def check_stamp(c: dict, eid: str, rec: dict, stage: str, root, contract_rel: str = CONTRACT) -> None:
    rel = c['output'][stage]
    git = rec.get('git') or {}
    require(rec.get('format') == f'h7r-s400-rearena-{stage}-v1' and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{rel}: not a {stage} record of this experiment from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{rel}: contract file SHA mismatch')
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
    if args.stage == 'arena':
        check_s50_reference_arms(c, root)
        s400_tables = {}
        for name, _, _ in SUITES:
            aname = arm_name(name)
            p = root / RUNS / 'arena' / f'{aname}.json'
            require(file_sha256(p) == rec['s400_arm_records_sha256'][aname], f'{p}: SHA changed')
            s400_tables[name] = _table_from_arm_record(json.loads(p.read_text(encoding='utf-8')))
        s50_tables = {name: _table_from_arm_record(json.loads((root / r).read_text(encoding='utf-8')))
                      for name, r in R3_C1_S50_ARMS.items()}
        judged = compute_judge(s400_tables, s50_tables, STATS)
        for k, v in json.loads(json.dumps(judged)).items():
            require(rec.get(k) == v, f'judge field {k!r} does not match recomputed records')
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'exit_code': 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'arena-contract', 'arena'):
        p = sub.add_parser(name)
        p.add_argument('--contract', default=None)
        p.add_argument('--device', default='cuda')
        p.add_argument('--log-name', default=None)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args()
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        p1.publish(out, contract_body(ROOT))
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': experiment_sha256(contract_body(ROOT))}),
              flush=True)
        return
    fn = {'prepare': prepare, 'arena-contract': arena_contract, 'arena': arena, 'verify': verify}[args.cmd]
    print(json.dumps(fn(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
