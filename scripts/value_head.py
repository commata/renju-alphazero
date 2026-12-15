"""VALUE-HEAD-1: do wider value heads (8x128, 16x128) make TB-V3 S400 stronger than H3 + C5?

Contract draft: ``docs/h7r/v9/VALUE-HEAD-1-draft.md`` (v2; every section 9 decision approved 2026-12-15). The only
change against the LEARN-SCALE-1 condition 10000 candidate is the value head: C5's head is widened
function-preservingly (``value_diag.widen_value_head``) and trained with the unchanged recipe on the same data. The
LEARN-SCALE-1 tools and records are imported and read, never edited.

Stages (each requires the previous stage's committed record; approvals: prepare, suites, train for train / recert,
arena for arena-h8 / arena-h16 / judge):
    prepare     contract, sources, seeds (registry and committed JSON), the LEARN-SCALE-1 inputs by SHA-256 (C5, recipe,
                condition 10000 cache, replay cache splits and labels, keep list), the fast6 certification records,
                an empty runs folder. The LEARN-SCALE-1 R1 record is read for reference only
    suites      O1-vh-a then O1-vh-b (600 openings each), excluding every pinned earlier suite (LEARN-SCALE-1's too)
                and contract sample
    train       h8x128 and h16x128: C5 widened, ``h7c_train.train_value`` with the LEARN-SCALE-1 inputs; the trainer
                must drop 0 val rows (STOP_SPLIT); H6-2a metadata; offline metrics (descriptive)
    recert      R1 for C5 and every candidate: the G2 game set on fast5 and fast6 (8 workers), every game equal; for C5
                also a 6-worker fast6 pass that must equal the 8-worker one (the worker check); else STOP_RUNTIME
    arena-h8    h8x128 vs H3 + C5, 600 pairs per suite, fast6 both sides, then R3 (first 10 pairs per suite on fast5)
    arena-h16   h16x128 vs H3 + C5, same
    judge       Holm over the two arenas (draft section 6, 6.2)
    verify      re-check a published record; R1 / R3 and the arena blocks recomputed from their raw files, the judge
                recomputed

    python scripts/value_head.py write-contract      # after the Codex code review; approvals all false
    bash scripts/value_head_run.sh                   # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402
import learn_scale as ls  # noqa: E402
import value_diag as vd  # noqa: E402
from hybrid import value_head_seeds as seeds  # noqa: E402

FORMAT = 'v9-value-head-contract-v1'
CONTRACT_ID = 'VALUE-HEAD-1'
D = 'docs/h7r/v9/VALUE-HEAD-1'
CONTRACT = f'{D}/value-head-contract.json'
DRAFT = 'docs/h7r/v9/VALUE-HEAD-1-draft.md'
DIAG = 'docs/h7r/v9/VALUE-DIAG-1-result.md'
RUNS = 'runs/h7r/VALUE-HEAD-1'
STAGES = ('prepare', 'suites', 'train', 'recert', 'arena-h8', 'arena-h16', 'judge')
APPROVALS = ('prepare', 'suites', 'train', 'arena')
APPROVAL = {'prepare': 'prepare', 'suites': 'suites', 'train': 'train', 'recert': 'train', 'arena-h8': 'arena',
            'arena-h16': 'arena', 'judge': 'arena'}
PREVIOUS = {s: STAGES[i - 1] for i, s in enumerate(STAGES) if i}
CANDIDATES = {'h8': (8, 128), 'h16': (16, 128)}            # arena name -> value head; h8 first on ties (draft 6)
CANDIDATE_NAME = {'h8': 'h8x128', 'h16': 'h16x128'}
WORKERS = 8
WORKER_CHECK = 6
PAIRS = 600
R3_PAIRS = 10
DELTA = 0.02
ALPHA = 0.025
HOLM = (ALPHA / 2, ALPHA)
DEVICE = 'cuda'
FACTOR = 8
BOOT = {'samples': 20_000, 'seed': seeds.BOOTSTRAP_SEED, 'method': 'percentile', 'unit': 'opening pair'}
H3_PATH = ls.H3_PATH
C5_VALUE_PATH = ls.C5_VALUE_PATH
VALUE_CONFIG_PATH = ls.VALUE_CONFIG_PATH
SUITE_DIR = ls.SUITE_DIR
SUITE_COUNT = ls.SUITE_COUNT
SUITE_RULE = ls.SUITE_RULE
SOURCE_SUITES = ls.SOURCE_SUITES + ('O1-ls-a', 'O1-ls-b')
CONTRACT_DIRS = ls.CONTRACT_DIRS + ('docs/h7r/v9/LEARN-SCALE-1',)
LS_RECORDS = {s: f'{ls.D}/{s}.json' for s in ('prepare', 'split', 'cache', 'train')}
SOURCES = (
    'scripts/value_head.py',
    'src/hybrid/value_head_seeds.py',
    'src/analysis/tb_v3_head_net.py',
    'scripts/value_diag.py',
    'scripts/learn_scale.py',
    'src/analysis/tb_v3_net.py',
    'src/analysis/tb_v3_fast6_evidence.py',
    'src/hybrid/h6_value_leaf.py',
    'scripts/h7c_selfplay.py',
    'scripts/h7c_train_value.py',
    'src/hybrid/h7c_train.py',
    'src/hybrid/h6_value_train.py',
    'src/hybrid/h6_value_cache.py',
    'scripts/h7c_arena.py',
    'scripts/h7r_eval.py',
    'scripts/h7r_p1.py',
    'scripts/h7r_budget.py',
    'scripts/h7r_dev_suites.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_openings.py',
    'src/model/network.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'single_variable_change',
        'engine', 'runtime', 'start', 'candidates', 'training', 'recertification', 'suites', 'arena', 'rules', 'seeds',
        'workers', 'stages', 'output', 'sources', 'scope'}
JUDGE_VERDICTS = ('STRONGER', 'WEAKER', 'NOT_ESTABLISHED', 'NO_CANDIDATE')


# --- paths and records ----------------------------------------------------------------------------------------------

def contract_path(path=None, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def record_path(stage: str) -> str:
    return f'{D}/{stage}.json'


def record_format(stage: str) -> str:
    return f'v9-value-head-{stage}-v1'


def suite_path(label: str) -> str:
    return f'{SUITE_DIR}/O1-{label}.json'


def cand_dir(arena: str) -> str:
    return f'{RUNS}/train/{CANDIDATE_NAME[arena]}'


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def log_field(args, stage: str) -> dict:
    import re

    name = getattr(args, 'log_name', None)
    if name is None:
        return {}
    require(re.fullmatch(rf'{re.escape(stage)}-[A-Za-z0-9]+\.log', name) is not None, f'--log-name {name!r}')
    return {'log_name': name}


def committed_record(root: Path, stage: str, eid: str) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: the {stage} record is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {stage} record is of another experiment')
    return rec


def as_json(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def write_json_atomic(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(body, indent=1, default=str) + '\n', encoding='utf-8')
    tmp.replace(path)


def model_identity(c: dict, value: dict) -> dict:
    return {'policy_checkpoint_sha256': c['start']['policy']['policy_checkpoint_sha256'],
            'policy_metadata_sha256': c['start']['policy']['policy_metadata_sha256'],
            'value_checkpoint_sha256': value['value_checkpoint_sha256'],
            'value_metadata_sha256': value['value_metadata_sha256']}


def champion(c: dict) -> dict:
    return {'name': 'C5', 'policy': H3_PATH, 'value': C5_VALUE_PATH, 'identity': model_identity(c, c['start']['value'])}


def candidate_model(c: dict, root: Path, train_rec: dict, arena: str) -> dict | None:
    """The arena's candidate as a model entry, its files checked against the train record (None: NO_CANDIDATE)."""
    t = train_rec['candidates'][arena]
    if t['verdict'] != 'CANDIDATE':
        return None
    vpath, mpath = f'{cand_dir(arena)}/best.pt', f'{cand_dir(arena)}/best.json'
    require(file_sha256(root / vpath) == t['candidate']['checkpoint_sha256']
            and file_sha256(root / mpath) == t['candidate']['metadata_sha256'],
            f'{arena}: the value files are not the train record candidate')
    return {'name': CANDIDATE_NAME[arena], 'policy': H3_PATH, 'value': vpath,
            'identity': model_identity(c, {'value_checkpoint_sha256': t['candidate']['checkpoint_sha256'],
                                           'value_metadata_sha256': t['candidate']['metadata_sha256']})}


# --- the contract ---------------------------------------------------------------------------------------------------

def suite_source_rels(root: Path) -> list[str]:
    rels = [f'{SUITE_DIR}/{name}.json' for name in SOURCE_SUITES]
    for folder in CONTRACT_DIRS:
        require((root / folder).is_dir(), f'{folder}: an exclusion folder is missing')
        rels += [p.relative_to(root).as_posix() for p in sorted((root / folder).glob('*contract*.json'))
                 if committed(p, root)]
    for rel in rels:
        require(committed(root / rel, root), f'{rel}: an exclusion file is not committed')
    return rels


def contract_body(root=ROOT, sources=SOURCES) -> dict:
    root = Path(root)
    lsp = json.loads((root / LS_RECORDS['prepare']).read_text(encoding='utf-8'))
    lsc = json.loads((root / ls.CONTRACT).read_text(encoding='utf-8'))
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'R3 development experiment: C5 value head widened to 8x128 and 16x128 and retrained with the '
                   'unchanged LEARN-SCALE-1 recipe on its condition 10000 data; each candidate vs H3 + C5 in an S400 '
                   'arena (1,200 pairs), Holm over the two. Never a promotion',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'diagnosis': DIAG,
                  'task': 'docs/agents/tasks/T-015-value-head.md',
                  'approval': 'user 2026-12-15: all eight section 9 decisions as recommended (draft section 9.1)'},
        'basis': {'learn_scale_contract': {'path': ls.CONTRACT, 'sha256': file_sha256(root / ls.CONTRACT)},
                  'learn_scale_records': {s: {'path': p, 'sha256': file_sha256(root / p)}
                                          for s, p in LS_RECORDS.items()}},
        'single_variable_change': {
            'changed': 'value head size: 1x64 (C5, LEARN-SCALE-1 10000) -> 8x128 and 16x128, widened from C5 so the '
                       'value is unchanged before training',
            'unchanged': 'policy and trunk (H3, frozen), training data (LEARN-SCALE-1 condition 10000 cache + replay '
                         'anchor), recipe and selection rule, engine and S400 budget',
            'scope': 'a STRONGER candidate is stronger than the current champion; the head size alone vs the '
                     'LEARN-SCALE-1 10000 candidate is not separated (draft section 1)'},
        'engine': lsc['engine'],
        'runtime': {**lsc['runtime'], 'note': 'fast6 is certified with the canonical models only; C5 and both '
                                              'candidates are re-certified in this contract (R1, R3)'},
        'start': {'policy': lsc['start']['policy'], 'value': lsc['start']['value'],
                  'champion': 'H3 + C5: parent of both candidates and the opponent of both arenas'},
        'candidates': {a: {'name': CANDIDATE_NAME[a], 'value_channels': ch, 'value_hidden': h}
                       for a, (ch, h) in CANDIDATES.items()},
        'training': {'mode': 'VALUE_ONLY', 'trainer': 'src/hybrid/h7c_train.py train_value',
                     'parent': 'C5 widened by scripts/value_diag.py widen_value_head (new weights: torch seed 0)',
                     'config_path': VALUE_CONFIG_PATH, 'config_sha256': lsp['value_config_sha256'],
                     'data': 'LEARN-SCALE-1 condition 10000 value cache + replay anchor with the split record keep '
                             'list, every input checked by SHA-256 against the LEARN-SCALE-1 records',
                     'selection': lsc['training']['selection'],
                     'offline': 'value_diag metrics (calibrated and raw val WMSE, saturation 0.90 / 0.95): '
                                'descriptive only'},
        'recertification': {
            'games': {'seed': seeds.RECERT_SEED, 'cycle': 1,
                      'indices': [seeds.RECERT_INDICES.start, seeds.RECERT_INDICES.stop - 1]},
            'R1': f'recert stage: C5 and every candidate, fast5 and fast6 with {WORKERS} workers, every game equal; '
                  f'C5 also fast6 with {WORKER_CHECK} workers equal to the {WORKERS}-worker pass',
            'R3': f'after each arena: the first {R3_PAIRS} pairs per suite replayed on fast5, every game equal',
            'factory': 'src/analysis/tb_v3_head_net.py: S400 on both runtimes, allowed models C5 / the train '
                       'record candidates, trunk and policy head bit-equal to H3',
            'failure': 'STOP_RUNTIME; no automatic fall-back to fast5'},
        'suites': {'order': [list(x) for x in seeds.SUITE_ORDER], 'count': SUITE_COUNT, 'rule': SUITE_RULE,
                   'seed_policy': seeds.POLICY,
                   'exclude': {'sources': [{'path': rel, 'sha256': file_sha256(root / rel)}
                                           for rel in suite_source_rels(root)]}},
        'arena': {'budget': 'S400 vs S400', 'pairs_per_suite': PAIRS, 'device': DEVICE, 'runtime': 'fast6 both sides',
                  'h8': {'tested': 'h8x128', 'opponent': 'C5', 'seeds': seeds.ARENA_GAME_SEEDS['h8']},
                  'h16': {'tested': 'h16x128', 'opponent': 'C5', 'seeds': seeds.ARENA_GAME_SEEDS['h16']},
                  'stats': {'suite_weights': '50:50', 'bootstrap': BOOT,
                            'p_value': 'p = (1 + #{P* <= 0}) / (1 + B); a draw P* = 0 counts against the candidate; '
                                       'an approximate (percentile bootstrap) test'}},
        'rules': {'delta': DELTA, 'alpha_one_sided': ALPHA, 'holm_levels': list(HOLM), 'table': [
            'any arena STOP_RUNTIME (R1 / R3) or STOP_ILLEGAL: the whole judge stops, no candidate verdict',
            'both NO_CANDIDATE: END_NO_CANDIDATE',
            'NO_CANDIDATE candidate: p = 1, family size stays 2',
            'Holm: the smaller p (h8 first on a tie) rejects at p <= 0.0125, then the other at p <= 0.025',
            'rejected: STRONGER', f'not rejected and the 98.75th percentile of P* < -{DELTA}: WEAKER',
            'otherwise: NOT_ESTABLISHED',
            'next head: both STRONGER h8x128, one STRONGER that one, none VALUE-TARGET-1']},
        'seeds': {'recert': seeds.RECERT_SEED, 'suite': {label: s for label, s in seeds.SUITE_ORDER},
                  'arena': seeds.ARENA_GAME_SEEDS, 'bootstrap': seeds.BOOTSTRAP_SEED, 'policy': seeds.POLICY},
        'workers': {'pool': WORKERS, 'check': WORKER_CHECK,
                    'rule': 'every pool stage uses 8 workers (LEARN-SCALE-1 prepare); the C5 R1 fast6 pass is also '
                            'played with 6 workers and must equal the 8-worker pass, else STOP_RUNTIME'},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS,
                   'suites': [suite_path(lb) for lb, _ in seeds.SUITE_ORDER]},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in sources],
        'scope': 'development only: no champion change, canonical change, confirmation or promotion',
    }


def check_exclusions(root: Path, refs) -> None:
    """The suite exclusion files the contract pinned: no duplicate, each committed with its SHA-256, every earlier
    suite of ``SOURCE_SUITES`` among them, and nothing but those suites and contract samples of ``CONTRACT_DIRS``
    (a contract committed after write-contract may be missing: the list is the one built then)."""
    paths = [r.get('path') for r in refs]
    require(len(paths) == len(set(paths)), 'the suite exclusion list names a file twice')
    fixed = {f'{SUITE_DIR}/{name}.json' for name in SOURCE_SUITES}
    require(fixed <= set(paths), f'suite exclusions miss {sorted(fixed - set(paths))}')
    for r in refs:
        rel = r['path']
        allowed = rel in fixed or (Path(rel).parent.as_posix() in CONTRACT_DIRS and 'contract' in Path(rel).name
                                   and rel.endswith('.json'))
        require(allowed, f'{rel}: not a suite exclusion file of this contract')
        require((root / rel).is_file() and file_sha256(root / rel) == r['sha256'] and committed(root / rel, root),
                f'{rel}: not the committed exclusion file the contract pinned')


def load_contract(path=None, root=ROOT, stage=None) -> tuple[dict, str, str]:
    """The committed contract, checked in full: every field except the approval flags must equal what
    ``contract_body`` builds from this checkout (sources, their SHA-256, the draft, the LEARN-SCALE-1 contract and
    records, seeds, bootstrap, recertification, rules), so the run cannot differ from the recorded experiment. The
    suite exclusion list is checked by ``check_exclusions`` (it was fixed when the contract was written)."""
    root = Path(root)
    path = contract_path(path, root)
    c = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(c, dict) and set(c) == KEYS, f'{path}: contract keys differ')
    require(c['format'] == FORMAT and c['contract_id'] == CONTRACT_ID and c['status'] == 'fixed',
            f'{path}: not the fixed {CONTRACT_ID} contract')
    a = c['approved']
    require(isinstance(a, dict) and list(a) == list(APPROVALS) and all(type(v) is bool for v in a.values()),
            f'{path}: approved flags')
    for i, s in enumerate(APPROVALS):
        if a[s]:
            require(all(a[x] for x in APPROVALS[:i]), f'{path}: {s} approved before {list(APPROVALS[:i])}')
    want = contract_body(root)
    srcs = [r.get('path') for r in c['sources']]
    require(srcs == [r['path'] for r in want['sources']], f'{path}: the source list is not {list(SOURCES)}')
    changed = [r['path'] for r, w in zip(c['sources'], want['sources']) if r.get('sha256') != w['sha256']]
    require(not changed, f'checkout differs from pinned sources: {changed}')
    basis = [s for s, r in c['basis']['learn_scale_records'].items()
             if r != want['basis']['learn_scale_records'].get(s)]
    require(not basis and c['basis']['learn_scale_records'].keys() == want['basis']['learn_scale_records'].keys(),
            f'the LEARN-SCALE-1 records changed: {basis}')
    check_exclusions(root, c['suites']['exclude']['sources'])

    def body(x):
        x = as_json(x)
        x.pop('approved')
        x['suites'].pop('exclude')
        return x
    got, exp = body(c), body(want)
    diff = sorted(k for k in KEYS if got.get(k) != exp.get(k))
    require(not diff, f'{path}: the contract differs from this checkout in {diff}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[APPROVAL[stage]] is True, f'{path}: {APPROVAL[stage]} (stage {stage}) is not approved')
    return c, file_sha256(path), p1.experiment_sha256(c)


def check_not_stopped(root: Path, stage: str) -> None:
    for s in STAGES[:STAGES.index(stage)]:
        path = Path(root) / record_path(s)
        if path.is_file():
            verdict = str(json.loads(path.read_text(encoding='utf-8')).get('verdict') or '')
            require(not verdict.startswith('STOP_'), f'{s} recorded {verdict}: the experiment stopped there')


def _begin(args, root: Path, stage: str) -> tuple[dict, str, str, dict | None]:
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    out = root / record_path(stage)
    require(not out.exists(), f'{out} exists: never overwritten')
    check_not_stopped(root, stage)
    prev = committed_record(root, PREVIOUS[stage], eid) if stage in PREVIOUS else None
    return c, sha, eid, prev


def _check_device(args) -> str:
    import h7r_budget as b1

    device = getattr(args, 'device', DEVICE)
    require(device == DEVICE, f'{device}: every engine stage runs on {DEVICE}')
    b1.no_cublas()
    return device


# --- prepare --------------------------------------------------------------------------------------------------------

def check_ls_inputs(root: Path, c: dict) -> dict:
    """The LEARN-SCALE-1 inputs by SHA-256 (``value_diag``'s checks): C5 against the contract and the LEARN-SCALE-1
    prepare record, the recipe, the condition 10000 cache, the keep list; the replay cache manifest."""
    champ = vd.expected_models(root)['C5']
    require(champ['checkpoint_sha256'] == c['start']['value']['value_checkpoint_sha256']
            and champ['metadata_sha256'] == c['start']['value']['value_metadata_sha256'],
            'the LEARN-SCALE-1 champion is not the contract C5')
    vd.check_model(root, 'C5', champ)
    inputs = vd.recipe_inputs(root)
    require(inputs['config_sha256'] == c['training']['config_sha256'], 'the recipe is not the contract config')
    rm = json.loads((root / vd.REPLAY_CACHE_DIR / 'manifest.json').read_text(encoding='utf-8'))
    vd.check_replay_manifest(rm, inputs, ('train', 'val'))
    return inputs


def prepare(args, root=ROOT, log=print) -> dict:
    from analysis import tb_v3_fast6_evidence

    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'prepare')
    device = _check_device(args)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [DRAFT, *LS_RECORDS.values()])
    bad = {k: v for k, v in seeds.conflicts(root).items() if v}
    require(not bad, f'seed conflicts: {bad}')
    import h7c_selfplay as sp
    sp.check_seeds(seeds.RECERT_SEED, 1, seeds.RECERT_INDICES, measurement=True)
    inputs = check_ls_inputs(root, c)
    lsp = json.loads((root / LS_RECORDS['prepare']).read_text(encoding='utf-8'))
    rpath = root / RUNS
    left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                  if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
    require(not left, f'{RUNS} is not empty: {left[:5]}')
    evidence = tb_v3_fast6_evidence.check_fast6_evidence(root)
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), **stamp(sha, eid, guard.check()),
           'verdict': 'PASS', 'device': device, 'inputs': inputs, 'fast6_evidence': evidence,
           'learn_scale_r1_reference': {'verdict': lsp['r1']['verdict'], 'workers': lsp['workers'],
                                        'note': 'reference only: this contract re-certifies C5 in its recert stage'}}
    p1.publish(root / record_path('prepare'), rec)
    log(f'[value-head] prepare PASS (LEARN-SCALE-1 R1 reference {lsp["r1"]["verdict"]})', flush=True)
    return rec


# --- suites (LEARN-SCALE-1's builder with this contract's seeds) ----------------------------------------------------

def build_suites(srcs: list[dict]) -> dict:
    import h7r_dev_suites as ds

    from hybrid import h7r_openings as op

    base = ds.excluded_classes(srcs)
    out, extra = {}, set()
    for label, seed in seeds.SUITE_ORDER:
        require(seed in seeds.SUITE_SEEDS, f'{seed}: not a {seeds.POLICY} suite seed')
        body = op.build_suite(SUITE_RULE, SUITE_COUNT, seed, exclude_classes=base | extra, distinct_classes=True)
        body['seed_policy'] = seeds.POLICY
        out[label] = body
        extra |= {o['class_id'] for o in body['openings']}
    return out


def suite_problems(srcs: list[dict], suites: dict) -> list[str]:
    from hybrid import h7r_openings as op

    bad = []
    for label, body in suites.items():
        if body['count'] != SUITE_COUNT or len({o['class_id'] for o in body['openings']}) != SUITE_COUNT:
            bad.append(f'O1-{label}: not {SUITE_COUNT} distinct symmetry classes')
        by_source = op.overlap(body['openings'], {s['path']: s['moves'] for s in srcs if s['moves']})
        bad += [f'O1-{label} shares {v["class_id"]} class(es) with {p}' for p, v in by_source.items() if v['class_id']]
    (la, _), (lb, _) = seeds.SUITE_ORDER
    if {o['class_id'] for o in suites[la]['openings']} & {o['class_id'] for o in suites[lb]['openings']}:
        bad.append(f'O1-{la} and O1-{lb} share a class')
    return bad


def suites_stage(args, root=ROOT, log=print) -> dict:
    from hybrid.h7r_ledger import publish_json

    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'suites')
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [r['path'] for r in c['suites']['exclude']['sources']])
    srcs = ls.suite_sources(root, c)
    suites = build_suites(srcs)
    bad = suite_problems(srcs, suites)
    require(not bad, f'suite check failed: {bad}')
    meta = {}
    for label, body in suites.items():
        path = root / suite_path(label)
        require(not path.exists(), f'{path} exists: never overwritten')
        publish_json(path, body)
        meta[label] = {'path': suite_path(label), 'sha256': file_sha256(path), 'count': body['count']}
    rec = {'format': record_format('suites'), **log_field(args, 'suites'), **stamp(sha, eid, guard.check()),
           'sources': [{'path': s['path'], 'sha256': s['sha256']} for s in srcs], 'suites': meta}
    p1.publish(root / record_path('suites'), rec)
    log(f'[value-head] suites: {sorted(meta)}', flush=True)
    return rec


def check_suites_record(root: Path, rec: dict, c: dict) -> None:
    import h7r_dev_suites as ds

    want = [(r['path'], r['sha256']) for r in c['suites']['exclude']['sources']]
    require([(r['path'], r['sha256']) for r in rec['sources']] == want, 'the recorded exclusion sources differ')
    srcs = [ds.source(root, ref['path']) for ref in rec['sources']]
    rebuilt = build_suites(srcs)
    require(not suite_problems(srcs, rebuilt), 'suite check failed on the rebuild')
    require(set(rec['suites']) == {lb for lb, _ in seeds.SUITE_ORDER}, 'suites: not the registered labels')
    for label, m in rec['suites'].items():
        disk = json.loads((root / m['path']).read_text(encoding='utf-8'))
        require(m['path'] == suite_path(label) and file_sha256(root / m['path']) == m['sha256']
                and disk == rebuilt[label], f"{m['path']}: differs from the record or the rebuild")


# --- train ----------------------------------------------------------------------------------------------------------

def candidate_want(c: dict, arena: str, inputs: dict, cfg: dict) -> dict:
    ch, h = CANDIDATES[arena]
    return {'format': record_format('train-candidate'), 'name': CANDIDATE_NAME[arena], 'value_head': [ch, h],
            'config': {k: v for k, v in cfg.items() if k != 'device'}, 'inputs': inputs,
            'experiment_sha256': None}


def check_resumed(d: Path, rec: dict, want: dict) -> None:
    """A finished candidate of an interrupted train stage is reused only if it is this experiment's run of these
    inputs, with a verdict of the trainer, no dropped val row and (with a candidate) its files."""
    for k, v in want.items():
        require(as_json(rec.get(k)) == as_json(v), f'{d}: a run of another {k}: remove it to train again')
    verdict = rec.get('verdict')
    require(verdict in ('CANDIDATE', 'NO_CANDIDATE') and (rec.get('record') or {}).get('verdict') == verdict,
            f'{d}: verdict {verdict!r}')
    dropped = (rec.get('record') or {}).get('union_masking')
    require(isinstance(dropped, dict) and set(dropped) == {'cycle_val_dropped', 'replay_val_dropped'}
            and all(v == 0 for v in dropped.values()), f'{d}: the trainer dropped val rows ({dropped})')
    cand = rec.get('candidate')
    require((verdict == 'CANDIDATE') == (cand is not None), f'{d}: verdict and candidate disagree')
    if cand is None:
        require(not (d / 'best.pt').exists() and not (d / 'best.json').exists(),
                f'{d}: candidate files without a candidate in the record')
        return
    for f, k in (('best.pt', 'checkpoint_sha256'), ('best.json', 'metadata_sha256')):
        require((d / f).is_file() and file_sha256(d / f) == cand[k], f'{d}: {f} is not the record\'s')
    meta = json.loads((d / 'best.json').read_text(encoding='utf-8'))
    require(meta.get('value_head') == want['value_head'] and meta.get('value_head_candidate') == want['name']
            and meta['model_config']['value_channels'] == want['value_head'][0]
            and meta['model_config']['value_hidden'] == want['value_head'][1], f'{d}: best.json is not this candidate')


def train_candidate(arena: str, c: dict, root: Path, eid: str, device: str, git: dict, data: dict,
                    log=print) -> dict:
    from hybrid import h7c_train as tr
    from model.checkpoint import save_checkpoint
    from model.config import ACTION_INDEX_VERSION, ENCODER_VERSION

    d = root / cand_dir(arena)
    cfg_body = json.loads((root / VALUE_CONFIG_PATH).read_text(encoding='utf-8'))
    want = {**candidate_want(c, arena, data['inputs'], cfg_body), 'experiment_sha256': eid}
    if (d / 'record.json').is_file():
        rec = json.loads((d / 'record.json').read_text(encoding='utf-8'))
        check_resumed(d, rec, want)
        log(f'[value-head] train {arena}: finished earlier, checked and kept', flush=True)
        return rec
    require(not (d / 'best.pt').exists() and not (d / 'best.json').exists(),
            f'{d} holds a partial run: remove it to train again')
    ch, h = CANDIDATES[arena]
    parent = vd.load_value_model(root / C5_VALUE_PATH, device)
    parent_meta = json.loads((root / C5_VALUE_PATH).with_name('best.json').read_text(encoding='utf-8'))
    model = vd.widen_value_head(parent, ch, h)
    cfg = tr.ValueConfig.from_dict({**cfg_body, 'device': device})
    log(f'[value-head] train {arena}: value head {ch}x{h}, {cfg.epochs} epochs', flush=True)
    started = perf_counter()
    result = tr.train_value(cfg, model, data['cycle'], data['replay'], log=log)
    rec_t = result['record']
    dropped = rec_t['union_masking']
    if not all(v == 0 for v in dropped.values()):
        return {**want, 'verdict': 'STOP_SPLIT', 'record': rec_t, 'candidate': None}
    d.mkdir(parents=True, exist_ok=True)
    cand = None
    if result['state'] is not None:
        model.load_state_dict(result['state'])
        save_checkpoint(d / 'best.pt.tmp', model)
        meta = {'stage': tr.VALUE_LOADER_STAGE, 'h7c_stage': tr.VALUE_STAGE, 'track': 'B', 'cycle': 1,
                'policy_trained': True, 'value_trained': True, 'trunk_frozen': True, 'policy_head_frozen': True,
                'parent_h3_checkpoint_sha256': parent_meta['parent_h3_checkpoint_sha256'],
                'parent_h3_metadata_sha256': parent_meta.get('parent_h3_metadata_sha256'),
                'parent_value_checkpoint_sha256': data['inputs']['parent_checkpoint_sha256'],
                'widened_from': data['inputs']['parent_checkpoint_sha256'],
                'value_head': [ch, h], 'value_head_candidate': CANDIDATE_NAME[arena],
                'frozen_state_sha256': rec_t['frozen_state_sha256'],
                'model_config': asdict(model.config), 'encoder_version': ENCODER_VERSION,
                'action_index_version': ACTION_INDEX_VERSION,
                'training_sources': {'cycle_labels_sha256': data['inputs']['cycle_labels_sha256'],
                                     'replay_anchor_labels_sha256': data['inputs']['replay_labels_sha256']},
                'mix': 'cycle:replay = 50:50 per epoch', 'config': tr.config_dict(cfg), 'best': rec_t['best'],
                'value_head_experiment_sha256': eid, 'git': git}
        (d / 'best.json.tmp').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
        (d / 'best.pt.tmp').replace(d / 'best.pt')
        (d / 'best.json.tmp').replace(d / 'best.json')
        cand = {'checkpoint_sha256': file_sha256(d / 'best.pt'), 'metadata_sha256': file_sha256(d / 'best.json')}
    rec = {**want, 'verdict': rec_t['verdict'], 'record': rec_t, 'candidate': cand, 'git': git,
           'seconds': round(perf_counter() - started, 1),
           'params': sum(p.numel() for p in model.value_head.parameters())}
    if cand is not None:
        rec['offline'] = vd.model_metrics(model.eval(), data['sets'], device)
    write_json_atomic(d / 'record.json', rec)
    return rec


def train_summary(r: dict, record_sha256: str | None) -> dict:
    """The train record's entry for one candidate, read from its run record (verify rebuilds it the same way)."""
    return {'verdict': r['verdict'], 'candidate': r.get('candidate'), 'value_head': r['value_head'],
            'best': r['record'].get('best'), 'parent_val': r['record'].get('parent_val'),
            'union_masking': r['record']['union_masking'], 'total_steps': r['record'].get('total_steps'),
            'offline': r.get('offline'), 'seconds': r.get('seconds'), 'params': r.get('params'),
            'record_sha256': record_sha256}


def train_stage(args, root=ROOT, log=print) -> dict:
    import h7c_train_value as tv

    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'train')
    device = _check_device(args)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, [*LS_RECORDS.values()])
    inputs = check_ls_inputs(root, c)
    cmeta = json.loads((root / LS_RECORDS['cache']).read_text(encoding='utf-8'))['conditions']['10000']
    cycle, cman = tv.load_cache_splits(root / cmeta['cache_dir'])
    require(cman['labels_sha256'] == inputs['cycle_labels_sha256'], 'the cycle cache labels are not the record\'s')
    replay, rman = tv.load_cache_splits(root / vd.REPLAY_CACHE_DIR)
    vd.check_replay_manifest(rman, inputs, ('train', 'val'))
    sets = vd.load_sets(root, splits=('train', 'val'))
    replay['val'] = sets['replay_val']
    data = {'inputs': inputs, 'cycle': cycle, 'replay': replay, 'sets': sets}
    out = {}
    for arena in CANDIDATES:
        out[arena] = train_candidate(arena, c, root, eid, device, guard.start['git'], data, log=log)
    split = [a for a, r in out.items() if r['verdict'] == 'STOP_SPLIT']
    cands = {a: train_summary(r, None if r['verdict'] == 'STOP_SPLIT' else file_sha256(root / cand_dir(a) /
                                                                                       'record.json'))
             for a, r in out.items()}
    rec = {'format': record_format('train'), **log_field(args, 'train'), **stamp(sha, eid, guard.check()),
           'verdict': 'STOP_SPLIT' if split else 'PASS', 'inputs': inputs, 'candidates': cands}
    p1.publish(root / record_path('train'), rec)
    log(f"[value-head] train {rec['verdict']}: {({a: v['verdict'] for a, v in cands.items()})}", flush=True)
    return rec


# --- worker side: agents from tb_v3_head_net in learn_scale's runtime-pure pools ------------------------------------

def make_side(side: dict, seed: int, device: str):
    """One side's agent in a worker of ``learn_scale.run_pool`` (its initialiser binds fast5 or fast6 and records
    which in ``learn_scale._W``). ``side``: {'policy', 'value', 'models', 'mode': recert | agent, 'value_sha256',
    'passed'}; the runtime is the worker's."""
    from analysis import tb_v3_head_net as net

    runtime = ls._W.get('runtime')
    require(runtime in net.RUNTIMES and side.get('runtime') == runtime,
            f"a {side.get('runtime')} side in a {runtime} worker")
    if side['mode'] == 'recert':
        agent = net.make_recert_agent(runtime, 'r1', side['policy'], side['value'], seed, device,
                                      value_sha256=side['value_sha256'])
    else:
        require(side['mode'] == 'agent', f"side mode {side['mode']!r}")
        agent = net.make_agent(runtime, side['policy'], side['value'], seed, device, passed=frozenset(side['passed']))
    ls.check_side_models(side, agent.value_head_models)
    ls._W['agent'] = agent
    return agent


def loaded_models(agent) -> dict:
    """The four SHA-256 of the models an agent was built with (``tb_v3_head_net`` reads them from the loaded files)."""
    m = agent.value_head_models
    return {k: m[k] for k in ls.MODEL_KEYS}


def _builder(side: dict, device: str, seen: list):
    """``make_side`` that also keeps each built agent's loaded models in ``seen``."""
    def build(seed):
        agent = make_side(side, seed, device)
        m = loaded_models(agent)
        if m not in seen:
            seen.append(m)
        return agent
    return build


def check_loaded(rows: list[dict], want: dict, what: str) -> None:
    """Every game row records, for each field of ``want`` (row field -> expected identity), that exactly the expected
    four model SHA-256 were loaded (draft section 4: every R1 / R3 / arena game names the models it actually used)."""
    for field, ident in want.items():
        expected = [{k: ident[k] for k in ls.MODEL_KEYS}]
        bad = [r.get('key', r.get('game_index')) for r in rows if r.get(field) != expected]
        require(not bad, f'{what}: games without exactly the expected loaded models in {field}: {bad[:3]}')


def _selfplay_chunk(tasks: list[dict]) -> list[dict]:
    import h7c_selfplay as sp

    out = []
    for t in tasks:
        ls._W.pop('agent', None)
        seen: list = []
        row = sp.play_game(t, make_agent=_builder(t['side'], t['device'], seen), max_plies=t.get('max_plies'))
        out.append({**row, 'loaded_models': seen,
                    'worker_identity': ls.worker_identity(t['device'], ls._W.get('agent'))})
    return out


def _arena_chunk(tasks: list[dict]) -> list[dict]:
    import h7c_arena as ar

    out = []
    for t in tasks:
        ctx = t['context']
        tested, opponent = ctx['sides']['tested'], ctx['sides']['opponent']
        ls._W.pop('agent', None)
        seen_t: list = []
        seen_o: list = []
        build_t, build_o = _builder(tested, ctx['device'], seen_t), _builder(opponent, ctx['device'], seen_o)
        game = ar.play_game(t, make_tested=lambda _, seed: build_t(seed), make_opponent=build_o,
                            max_plies=t.get('max_plies'))
        out.append({**game, 'arm': ctx['arm'], 'opening_id': t['opening_id'],
                    'tested_loaded_models': seen_t, 'opponent_loaded_models': seen_o,
                    'worker_identity': ls.worker_identity(ctx['device'], ls._W.get('agent'))})
    return out


# --- recert (R1) ----------------------------------------------------------------------------------------------------

def recert_plan(name: str) -> dict:
    """The passes an R1 record must hold, fixed here, never read from the record."""
    plan = {'fast5': WORKERS, 'fast6': WORKERS}
    if name == 'C5':
        plan[f'fast6_w{WORKER_CHECK}'] = WORKER_CHECK
    return plan


def recert_identities(name: str, model: dict, device: str, git: dict) -> dict:
    purpose = f'value-head-r1-{name}'
    return {p: ls.selfplay_identity(seeds.RECERT_SEED, model, device, git, 'fast5' if p == 'fast5' else 'fast6',
                                    purpose) for p in recert_plan(name)}


def recert_tasks(identity: dict, side: dict, device: str) -> list[dict]:
    import h7c_selfplay as sp

    sp.check_seeds(seeds.RECERT_SEED, 1, seeds.RECERT_INDICES, measurement=True)
    return [{'identity': identity, 'game_index': i, 'game_seed': sp.game_seed(seeds.RECERT_SEED, 1, i),
             'opening_seed': sp.opening_seed(seeds.RECERT_SEED, 1, i), 'side': side, 'device': device}
            for i in seeds.RECERT_INDICES]


def compare_recert(name: str, passes: dict, identities: dict, device: str) -> dict:
    workers = {p: ls.expected_worker('fast5' if p == 'fast5' else 'fast6', device) for p in passes}
    want = list(seeds.RECERT_INDICES)
    out = ls.compare_passes({k: passes[k] for k in ('fast5', 'fast6')}, identities, workers, 'game_index', want)
    if name == 'C5':
        extra = f'fast6_w{WORKER_CHECK}'
        out['worker_check'] = {'workers': WORKER_CHECK, **ls.compare_passes(
            {'fast6': passes['fast6'], extra: passes[extra]}, identities, workers, 'game_index', want)}
    else:
        out['worker_check'] = None
    return out


def r1_ok(r: dict) -> bool:
    return r['verdict'] == 'PASS' and (r['worker_check'] is None or r['worker_check']['verdict'] == 'PASS')


def run_r1(name: str, model: dict, root: Path, device: str, git: dict, *, threads_for_tests=False, log=print) -> dict:
    ident = model['identity']
    base = {'policy': str(root / model['policy']), 'value': str(root / model['value']), 'models': ident,
            'mode': 'recert', 'value_sha256': ident['value_checkpoint_sha256']}
    identities = recert_identities(name, ident, device, git)
    passes, walls = {}, {}
    for p, n in recert_plan(name).items():
        runtime = 'fast5' if p == 'fast5' else 'fast6'
        started = perf_counter()
        passes[p] = ls.run_pool(runtime, n, _selfplay_chunk,
                                recert_tasks(identities[p], {**base, 'runtime': runtime}, device),
                                f'vh-r1-{name}-{p}', threads_for_tests=threads_for_tests, log=log)
        walls[p] = round(perf_counter() - started, 1)
        check_loaded(passes[p], {'loaded_models': ident}, f'R1 {name} {p}')
    result = compare_recert(name, passes, identities, device)
    raw = root / RUNS / 'recert' / f'r1_{name}.jsonl.gz'
    raw_sha = ls.jsonl_gz_write(raw, ({'pass': p, **r} for p in passes
                                      for r in sorted(passes[p], key=lambda r: r['game_index'])))
    t5, t6 = ls.tree_seconds(passes['fast5']), ls.tree_seconds(passes['fast6'])
    return {'model': ident, 'workers': recert_plan(name), 'identities': identities, **result, 'wall_seconds': walls,
            'time_ratio_tree_descriptive': (t6 / t5) if t5 > 0 else None,
            'raw': {'path': raw.relative_to(root).as_posix(), 'sha256': raw_sha}}


def recert_models(c: dict, root: Path, train_rec: dict) -> dict:
    out = {'C5': champion(c)}
    for arena in CANDIDATES:
        m = candidate_model(c, root, train_rec, arena)
        if m is not None:
            out[CANDIDATE_NAME[arena]] = m
    return out


def recert_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, train_rec = _begin(args, root, 'recert')
    device = _check_device(args)
    require(train_rec['verdict'] == 'PASS', f"train recorded {train_rec['verdict']}")
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, [record_path('train')])
    models = recert_models(c, root, train_rec)
    r1 = {name: run_r1(name, m, root, device, guard.start['git'],
                       threads_for_tests=getattr(args, 'threads_for_tests', False), log=log)
          for name, m in models.items()}
    ok = all(r1_ok(r) for r in r1.values())
    rec = {'format': record_format('recert'), **log_field(args, 'recert'), **stamp(sha, eid, guard.check()),
           'verdict': 'PASS' if ok else 'STOP_RUNTIME', 'device': device, 'r1': r1,
           'passed_models': sorted(m['identity']['value_checkpoint_sha256'] for m in models.values()) if ok else []}
    p1.publish(root / record_path('recert'), rec)
    log(f"[value-head] recert {rec['verdict']}: {({n: r['verdict'] for n, r in r1.items()})}", flush=True)
    return rec


def recompute_r1(root: Path, name: str, r: dict, model: dict, device: str, git: dict) -> dict:
    import h7c_selfplay as sp

    require(r.get('model') == model, f'R1 {name}: re-certified another model')
    plan = recert_plan(name)
    require(r.get('workers') == plan, f"R1 {name}: passes {r.get('workers')}, the contract fixes {plan}")
    raw = root / r['raw']['path']
    require(raw.is_file() and file_sha256(raw) == r['raw']['sha256'], f'{raw}: the R1 raw file is missing or changed')
    rows = ls.jsonl_gz_read(raw)
    passes = {p: [{k: v for k, v in row.items() if k != 'pass'} for row in rows if row.get('pass') == p]
              for p in plan}
    require(sum(len(v) for v in passes.values()) == len(rows), f'R1 {name}: rows of an unknown pass')
    identities = recert_identities(name, model, device, git)
    require(as_json(identities) == as_json(r['identities']), f'R1 {name}: the identities do not recompute')
    for p, prows in passes.items():
        for row in prows:
            i = row.get('game_index')
            require(row.get('game_seed') == sp.game_seed(seeds.RECERT_SEED, 1, i)
                    and row.get('opening_seed') == sp.opening_seed(seeds.RECERT_SEED, 1, i),
                    f'R1 {name} {p}: game {i} was not played with its derived seeds')
    for p, prows in passes.items():
        check_loaded(prows, {'loaded_models': model}, f'R1 {name} {p}')
    out = compare_recert(name, passes, identities, device)
    for k in ('verdict', 'failure', 'reasons', 'passes', 'worker_check'):
        require(as_json(out[k]) == as_json(r[k]), f'R1 {name}: {k} does not recompute')
    return out


def verify_recert(root: Path, c: dict, eid: str, rec: dict) -> None:
    require(rec.get('device') == DEVICE, f"recert: ran on {rec.get('device')!r}")
    train_rec = committed_record(root, 'train', eid)
    models = recert_models(c, root, train_rec)
    require(set(rec['r1']) == set(models), f"recert: re-certified {sorted(rec['r1'])}, wanted {sorted(models)}")
    outs = {n: recompute_r1(root, n, rec['r1'][n], m['identity'], DEVICE, rec['git']) for n, m in models.items()}
    ok = all(r1_ok(o) for o in outs.values())
    want_passed = sorted(m['identity']['value_checkpoint_sha256'] for m in models.values()) if ok else []
    require(rec['verdict'] == ('PASS' if ok else 'STOP_RUNTIME') and rec['passed_models'] == want_passed,
            'recert: the verdict or the passed models do not recompute')


def passed_models(root: Path, eid: str) -> frozenset:
    rec = committed_record(root, 'recert', eid)
    require(rec['verdict'] == 'PASS', 'R1 did not pass: STOP_RUNTIME')
    return frozenset(rec['passed_models'])


# --- arenas ---------------------------------------------------------------------------------------------------------

def bootstrap(tables: dict, boot: dict = BOOT) -> dict:
    """The stratified opening-pair bootstrap of ``h7r_p1.stratified_bounds`` (same resampling and random sequence),
    keeping the draws of P = T - 0.5: estimate, the one-sided bounds at alpha 0.025 (descriptive), the 98.75th
    percentile (the WEAKER rule) and the bootstrap p value ``(1 + #{P* <= 0}) / (1 + B)``."""
    from random import Random

    from hybrid.h7r_eval import _q

    labels = [lb for lb, _ in seeds.SUITE_ORDER]
    groups = {s: [p['pair_score'] for p in tables[s]['pairs']] for s in labels}
    rng = Random(boot['seed'])

    def stat(chosen):
        return sum(sum(v) / len(v) for v in chosen.values()) / len(chosen) - 0.5
    point = stat(groups)
    draws = []
    for _ in range(boot['samples']):
        chosen = {s: [groups[s][rng.randrange(len(groups[s]))] for _ in range(len(groups[s]))] for s in labels}
        draws.append(stat(chosen))
    vals = sorted(draws)
    at_or_below = sum(1 for x in draws if x <= 0)
    return {'estimate': round(point, 6), 'lower_one_sided': round(_q(vals, ALPHA), 6),
            'upper_one_sided': round(_q(vals, 1 - ALPHA), 6), 'upper_holm': round(_q(vals, 1 - HOLM[0]), 6),
            'at_or_below_zero': at_or_below, 'samples': boot['samples'],
            'p_value': (1 + at_or_below) / (1 + boot['samples']), 'units': {s: len(groups[s]) for s in labels}}


def arena_block(tables: dict) -> dict:
    from hybrid import h7r_eval as ev

    labels = [lb for lb, _ in seeds.SUITE_ORDER]
    illegal = any(tables[n]['tested_illegal'] > 0 or not tables[n]['valid'] for n in labels)
    stats = {'alpha_one_sided': ALPHA, 'bootstrap': BOOT}
    return {'P': bootstrap(tables), 'per_suite': {n: ev.arm_summary(tables[n], stats) for n in labels},
            'illegal': illegal}


def arena_verdict(block: dict, r3_ok: bool) -> str:
    if not r3_ok:
        return 'STOP_RUNTIME'
    if block['illegal']:
        return 'STOP_ILLEGAL'
    return 'PLAYED'


def arena_identity(eid: str, arena: str, label: str, suite: dict, seed: int, tested: dict, opponent: dict,
                   device: str, git: dict) -> dict:
    from analysis import tb_v3, tb_v3_fast6

    return {'format': 'v9-value-head-arena-game-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid,
            'arena': arena, 'suite': label, 'suite_sha256': suite['sha256'], 'pairs': PAIRS, 'seed': seed,
            'tested': {'name': tested['name'], 'identity': tested['identity'], 'budget': FACTOR},
            'opponent': {'name': opponent['name'], 'identity': opponent['identity'], 'budget': FACTOR},
            'engine_id': tb_v3.ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH, 'runtime': 'fast6',
            'runtime_hash': tb_v3_fast6.runtime_hash(device), 'device': device, 'git': git, 'workers': WORKERS}


def side_of(model: dict, root: Path, runtime: str, passed) -> dict:
    return {'policy': str(root / model['policy']), 'value': str(root / model['value']), 'models': model['identity'],
            'mode': 'agent', 'runtime': runtime, 'passed': sorted(passed)}


def arm_name(arena: str, label: str) -> str:
    return f'arena-{arena}_{label}_{CANDIDATE_NAME[arena]}_vs_C5_S400'


def r3_compare(fast6_games: list[dict], fast5_games: list[dict], keys: list[str], device: str) -> dict:
    by6 = {g['key']: g for g in fast6_games}
    passes = {'fast5': fast5_games, 'fast6': [by6[k] for k in keys if k in by6]}
    workers = {'fast6': ls.expected_worker('fast6', device), 'fast5': ls.expected_worker('fast5', device)}
    return ls.compare_passes(passes, {'fast5': {}, 'fast6': {}}, workers, 'key', keys)


def arena_stage(args, root=ROOT, log=print, *, arena: str) -> dict:
    import h7c_arena as ar
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    stage = f'arena-{arena}'
    root = Path(root)
    c, sha, eid, _ = _begin(args, root, stage)
    device = _check_device(args)
    train_rec, suites_rec = committed_record(root, 'train', eid), committed_record(root, 'suites', eid)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [record_path('suites'), record_path('train'), record_path('recert')])
    base = {'format': record_format(stage), **log_field(args, stage)}
    tested = candidate_model(c, root, train_rec, arena)
    if tested is None:
        rec = {**base, **stamp(sha, eid, guard.check()), 'played': False, 'verdict': 'END_NO_CANDIDATE'}
        p1.publish(root / record_path(stage), rec)
        return rec
    passed = passed_models(root, eid)
    opponent = champion(c)
    for m in (tested, opponent):
        require(m['identity']['value_checkpoint_sha256'] in passed, f"{m['name']} is not R1-passed")
    git = guard.start['git']
    threads = getattr(args, 'threads_for_tests', False)
    arms, tables, r3 = {}, {}, {}
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        meta, body = ls.suite_openings(root, suites_rec, label)
        openings = op.pick(body, PAIRS, seed)
        name = arm_name(arena, label)
        identity = arena_identity(eid, arena, label, meta, seed, tested, opponent, device, git)
        sig = cli._sha_json(identity)
        tasks = ls.arm_tasks(name, seed, openings)
        sides6 = {'tested': side_of(tested, root, 'fast6', passed), 'opponent': side_of(opponent, root, 'fast6',
                                                                                        passed)}
        ctx = {'models': {'candidate': sides6['tested'], 'parent': sides6['opponent']}, 'sides': sides6,
               'device': device, 'signature': sig, 'arm': name}
        jsonl = root / RUNS / stage / f'{label}.jsonl'
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        finished = ar.load_finished(jsonl, {t['key'] for t in tasks}, sig, log=log)
        cli.check_games(list(finished.values()), tasks, name, sig)
        loaded = {'tested_loaded_models': tested['identity'], 'opponent_loaded_models': opponent['identity']}
        check_loaded(list(finished.values()), loaded, f'{name} (resumed)')
        ls.terminate_last_line(jsonl)
        todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
        log(f'[value-head] {name}: {len(tasks)} games ({len(finished)} done)', flush=True)
        started = perf_counter()
        with jsonl.open('a', encoding='utf-8') as fh:
            def keep(rows):
                cli.check_games(rows, tasks, name, sig)
                check_loaded(rows, loaded, name)
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                fh.flush()
            ls.run_pool('fast6', WORKERS, _arena_chunk, todo, f'vh-{stage}-{label}', on_result=keep,
                        threads_for_tests=threads, log=log)
        games = [finished[t['key']] for t in tasks]
        bad_worker = [g['key'] for g in games if g.get('worker_identity') != ls.expected_worker('fast6', device)]
        require(not bad_worker, f'{name}: games ended in a worker not on fast6 / 400-800: {bad_worker[:3]}')
        tables[label] = ev.pair_table(games, openings)
        arms[label] = {'name': name, 'seed': seed, 'suite': meta, 'signature': sig, 'identity': identity,
                       'jsonl': jsonl.relative_to(root).as_posix(), 'jsonl_sha256': file_sha256(jsonl),
                       'wall_seconds': round(perf_counter() - started, 1)}
        r3_tasks = [t for t in tasks if t['pair'] < R3_PAIRS]
        sides5 = {'tested': side_of(tested, root, 'fast5', passed), 'opponent': side_of(opponent, root, 'fast5',
                                                                                        passed)}
        replay = ls.run_pool('fast5', WORKERS, _arena_chunk, [{**t, 'context': {**ctx, 'sides': sides5}}
                                                              for t in r3_tasks],
                             f'vh-{stage}-{label}-r3', threads_for_tests=threads, log=log)
        cli.check_games(replay, tasks, name, sig)
        check_loaded(replay, loaded, f'{name} R3')
        keys = [t['key'] for t in r3_tasks]
        r3[label] = r3_compare([finished[k] for k in keys], replay, keys, device)
        raw = root / RUNS / stage / f'{label}_r3_fast5.jsonl.gz'
        r3[label]['raw'] = {'path': raw.relative_to(root).as_posix(),
                            'sha256': ls.jsonl_gz_write(raw, sorted(replay, key=lambda g: g['key']))}
    r3_ok = all(r['verdict'] == 'PASS' for r in r3.values())
    block = arena_block(tables)
    rec = {**base, **stamp(sha, eid, guard.check()), 'played': True, 'tested': tested['identity'],
           'opponent': opponent['identity'], 'arms': arms, 'r3': r3, 'r3_ok': r3_ok, 'block': block,
           'verdict': arena_verdict(block, r3_ok)}
    p1.publish(root / record_path(stage), rec)
    log(f"[value-head] {stage}: {rec['verdict']} P {block['P']['estimate']} p {block['P']['p_value']:.5f}",
        flush=True)
    return rec


def recompute_arena(root: Path, rec: dict) -> dict:
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    tables, r3 = {}, {}
    for label, arm in rec['arms'].items():
        p = root / arm['jsonl']
        require(file_sha256(p) == arm['jsonl_sha256'], f'{p}: SHA changed')
        require(cli._sha_json(arm['identity']) == arm['signature'], f'{label}: the signature is not its identity')
        suite = root / arm['suite']['path']
        require(suite.is_file() and file_sha256(suite) == arm['suite']['sha256'], f'{suite}: not the recorded suite')
        openings = op.pick(json.loads(suite.read_text(encoding='utf-8')), PAIRS, arm['seed'])
        tasks = ls.arm_tasks(arm['name'], arm['seed'], openings)
        rows = ls.read_jsonl(p)
        cli.check_games(rows, tasks, arm['name'], arm['signature'])
        device = arm['identity']['device']
        games = ls.check_game_list(rows, tasks, ls.expected_worker('fast6', device), f'{label} fast6')
        loaded = {'tested_loaded_models': rec['tested'], 'opponent_loaded_models': rec['opponent']}
        check_loaded(rows, loaded, f'{label} fast6')
        tables[label] = ev.pair_table([games[t['key']] for t in tasks], openings)
        raw = root / rec['r3'][label]['raw']['path']
        require(raw.is_file() and file_sha256(raw) == rec['r3'][label]['raw']['sha256'], f'{raw}: R3 raw changed')
        replay = ls.jsonl_gz_read(raw)
        cli.check_games(replay, tasks, arm['name'], arm['signature'])
        check_loaded(replay, loaded, f'{label} R3')
        keys = [t['key'] for t in tasks if t['pair'] < R3_PAIRS]
        got = [g.get('key') for g in replay]
        require(len(got) == len(set(got)), f'{label}: R3 replay games in the file twice')
        r3[label] = r3_compare([games[k] for k in keys if k in games], replay, keys, device)
    r3_ok = all(r['verdict'] == 'PASS' for r in r3.values())
    block = arena_block(tables)
    return {'block': block, 'r3': r3, 'r3_ok': r3_ok, 'verdict': arena_verdict(block, r3_ok)}


def verify_arena(root: Path, c: dict, eid: str, rec: dict, arena: str) -> None:
    train_rec = committed_record(root, 'train', eid)
    tested = candidate_model(c, root, train_rec, arena)
    stage = f'arena-{arena}'
    if tested is None:
        require(rec['played'] is False and rec['verdict'] == 'END_NO_CANDIDATE', f'{stage}: plan does not recompute')
        return
    require(rec['played'] is True and rec['tested'] == tested['identity']
            and rec['opponent'] == champion(c)['identity'], f'{stage}: not the planned models')
    passed = passed_models(root, eid)
    require(rec['tested']['value_checkpoint_sha256'] in passed
            and rec['opponent']['value_checkpoint_sha256'] in passed, f'{stage}: a model not R1-passed')
    require(set(rec['arms']) == set(seeds.ARENA_GAME_SEEDS[arena])
            and all(rec['arms'][lb]['seed'] == sd for lb, sd in seeds.ARENA_GAME_SEEDS[arena].items()),
            f'{stage}: not the registered suites and seeds')
    suites_rec = committed_record(root, 'suites', eid)
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        arm, meta = rec['arms'][label], suites_rec['suites'][label]
        require(arm['suite'] == meta and meta['path'] == suite_path(label), f'{stage} {label}: not the suite')
        want = arena_identity(eid, arena, label, meta, seed, tested, champion(c), DEVICE, rec['git'])
        require(as_json(arm['identity']) == as_json(want), f'{stage} {label}: the identity does not recompute')
        require(arm['name'] == arm_name(arena, label), f'{stage} {label}: not the planned arm')
    again = recompute_arena(root, rec)
    for label, r in again['r3'].items():
        for k in ('verdict', 'failure', 'reasons', 'passes'):
            require(as_json(r[k]) == as_json(rec['r3'][label][k]), f'{stage} R3 {label}: {k} does not recompute')
    require(again['r3_ok'] == rec['r3_ok'] and as_json(again['block']) == as_json(rec['block'])
            and again['verdict'] == rec['verdict'], f'{stage}: R3, the block or the verdict does not recompute')


# --- judge (Holm) ---------------------------------------------------------------------------------------------------

def holm(arenas: dict) -> dict:
    """The draft section 6 / 6.2 rule over ``arenas`` (arena name -> its record). Returns the verdict, each
    candidate's verdict, p values and the next head."""
    verdicts = {a: arenas[a]['verdict'] for a in CANDIDATES}
    stops = sorted({v for v in verdicts.values() if v.startswith('STOP_')})
    if stops:
        return {'verdict': stops[0], 'candidates': {a: None for a in CANDIDATES}, 'p_values': None, 'next': None,
                'reason': f'an arena recorded {stops}: no candidate verdict'}
    require(all(v in ('PLAYED', 'END_NO_CANDIDATE') for v in verdicts.values()), f'arena verdicts {verdicts}')
    if all(v == 'END_NO_CANDIDATE' for v in verdicts.values()):
        return {'verdict': 'END_NO_CANDIDATE', 'candidates': {a: 'NO_CANDIDATE' for a in CANDIDATES},
                'p_values': {a: 1.0 for a in CANDIDATES}, 'next': None, 'reason': 'no candidate passed selection'}
    p = {a: arenas[a]['block']['P']['p_value'] if verdicts[a] == 'PLAYED' else 1.0 for a in CANDIDATES}
    order = sorted(CANDIDATES, key=lambda a: (p[a], list(CANDIDATES).index(a)))
    rejected = set()
    for level, a in zip(HOLM, order):
        if p[a] <= level:
            rejected.add(a)
        else:
            break
    out = {}
    for a in CANDIDATES:
        if verdicts[a] != 'PLAYED':
            out[a] = 'NO_CANDIDATE'
        elif a in rejected:
            out[a] = 'STRONGER'
        elif arenas[a]['block']['P']['upper_holm'] < -DELTA:
            out[a] = 'WEAKER'
        else:
            out[a] = 'NOT_ESTABLISHED'
    strong = [a for a in CANDIDATES if out[a] == 'STRONGER']
    nxt = CANDIDATE_NAME[strong[0]] if strong else 'VALUE-TARGET-1'
    return {'verdict': 'JUDGED', 'candidates': out, 'p_values': p, 'order': order, 'next': nxt,
            'reason': 'Holm at 0.0125 then 0.025 (draft section 6)'}


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'judge')
    arenas = {a: committed_record(root, f'arena-{a}', eid) for a in CANDIDATES}
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [record_path(f'arena-{a}') for a in CANDIDATES])
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), **stamp(sha, eid, guard.check()),
           **holm(arenas), 'estimates': {a: (arenas[a].get('block') or {}).get('P') for a in CANDIDATES},
           'scope': 'development reading: a STRONGER candidate is stronger than H3 + C5 (not the head size alone)'}
    p1.publish(root / record_path('judge'), rec)
    log(f"[value-head] judge: {rec['verdict']} {rec['candidates']} next {rec['next']}", flush=True)
    return rec


# --- verify ---------------------------------------------------------------------------------------------------------

def check_stamp(c: dict, eid: str, rec: dict, stage: str, root: Path, contract_rel: str = CONTRACT) -> None:
    import hashlib
    import subprocess

    git = rec.get('git') or {}
    require(rec.get('format') == record_format(stage) and rec.get('contract_id') == CONTRACT_ID
            and rec.get('experiment_sha256') == eid and git.get('dirty') is False and git.get('commit'),
            f'{stage}: not a valid record from a clean commit')
    text = subprocess.check_output(['git', 'show', f"{git['commit']}:{contract_rel}"], cwd=root, text=True)
    require(hashlib.sha256(text.encode('utf-8')).hexdigest() == rec.get('contract_file_sha256'),
            f'{stage}: contract file SHA mismatch')
    then = json.loads(text)
    require(p1.experiment_sha256(then) == eid and then['approved'].get(APPROVAL[stage]) is True,
            f'{stage}: {APPROVAL[stage]} was not approved at its commit')


def verify_train(root: Path, c: dict, eid: str, rec: dict) -> None:
    cfg = json.loads((root / VALUE_CONFIG_PATH).read_text(encoding='utf-8'))
    require(as_json(rec['inputs']) == as_json(check_ls_inputs(root, c)), 'train: the inputs do not recompute')
    split = False
    for arena in CANDIDATES:
        t = rec['candidates'][arena]
        dropped = t['union_masking']
        if not all(v == 0 for v in dropped.values()):
            split = True
            continue
        d = root / cand_dir(arena)
        require(file_sha256(d / 'record.json') == t['record_sha256'], f'train {arena}: record.json changed')
        body = json.loads((d / 'record.json').read_text(encoding='utf-8'))
        check_resumed(d, body, {**candidate_want(c, arena, rec['inputs'], cfg), 'experiment_sha256': eid})
        require(body['verdict'] == t['verdict'] and body.get('candidate') == t['candidate'],
                f'train {arena}: the summary is not the candidate record')
        require(as_json(t) == as_json(train_summary(body, t['record_sha256'])),
                f'train {arena}: the summary (best, parent_val, steps, offline, ...) is not the candidate record')
    require(rec['verdict'] == ('STOP_SPLIT' if split else 'PASS'), 'train: the verdict does not recompute')


def verify_prepare(root: Path, c: dict, rec: dict) -> None:
    from analysis import tb_v3_fast6_evidence

    lsp = json.loads((root / LS_RECORDS['prepare']).read_text(encoding='utf-8'))
    require(rec.get('verdict') == 'PASS' and rec.get('device') == DEVICE, 'prepare: not a PASS on the contract device')
    require(as_json(rec['inputs']) == as_json(check_ls_inputs(root, c)), 'prepare: the inputs do not recompute')
    require(as_json(rec['fast6_evidence']) == as_json(tb_v3_fast6_evidence.check_fast6_evidence(root)),
            'prepare: the fast6 certification evidence does not recompute')
    ref = rec['learn_scale_r1_reference']
    require(ref['verdict'] == lsp['r1']['verdict'] and ref['workers'] == lsp['workers'],
            'prepare: the LEARN-SCALE-1 R1 reference is not its record')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(getattr(args, 'contract', None), root)
    crel = contract_path(getattr(args, 'contract', None), root).relative_to(root).as_posix()
    stage = args.stage
    rec = json.loads((root / record_path(stage)).read_text(encoding='utf-8'))
    check_stamp(c, eid, rec, stage, root, contract_rel=crel)
    if stage == 'prepare':
        verify_prepare(root, c, rec)
    elif stage == 'suites':
        check_suites_record(root, rec, c)
    elif stage == 'train':
        verify_train(root, c, eid, rec)
    elif stage == 'recert':
        verify_recert(root, c, eid, rec)
    elif stage in ('arena-h8', 'arena-h16'):
        verify_arena(root, c, eid, rec, stage.split('-')[1])
    elif stage == 'judge':
        arenas = {a: committed_record(root, f'arena-{a}', eid) for a in CANDIDATES}
        want = holm(arenas)
        require(as_json(want) == as_json({k: rec.get(k) for k in want}), 'judge: does not recompute')
    return {'stage': stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare, 'suites': suites_stage, 'train': train_stage, 'recert': recert_stage,
               'arena-h8': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='h8'),
               'arena-h16': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='h16'),
               'judge': judge_stage}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument('--contract', default=None)
        p.add_argument('--log-name', default=None)
        p.add_argument('--device', default=DEVICE)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args(argv)
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': p1.experiment_sha256(body)}), flush=True)
        return
    out = verify(args) if args.cmd == 'verify' else STAGE_FUNCS[args.cmd](args, ROOT)
    print(json.dumps({k: out.get(k) for k in ('verdict', 'exit_code', 'log_name') if k in out} or
                     {'stage': args.cmd, 'published': record_path(args.cmd)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
