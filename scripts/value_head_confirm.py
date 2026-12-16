"""VALUE-HEAD-CONFIRM-1: does the VALUE-HEAD-1 h8x128 value head beat H3 + C5 again on new openings?

Contract draft: ``docs/h7r/v9/VALUE-HEAD-CONFIRM-1-draft.md`` (v2; every section 9 decision approved 2026-12-17). No
training: the h8x128 file VALUE-HEAD-1 trained (``ae31c4b3...``) plays H3 + C5 (main arena) and H3 + LS10000, the
LEARN-SCALE-1 condition 10000 value with the 1x64 head (aux arena), on two new suites. The main arena is the
confirmation; the aux arena is tested only after a CONFIRMED main (fixed sequence, nominal one-sided alpha 0.025).

Contract-bound settings live here and in the contract JSON (suite labels and seeds, the exclusion list and its SHA-256,
the bootstrap, arena seeds, the R1 game set, the rules). Only contract-agnostic pieces of earlier tools are imported
(never edited): the ``tb_v3_head_net`` factory, ``learn_scale``'s worker pools and game comparisons, ``value_head``'s
game chunks and loaded-model checks.

Stages (each requires the previous stage's committed record; approvals: prepare, suites, recert, arena for
arena-main / arena-aux / judge):
    prepare     contract, sources, seeds, the three models by SHA-256 against the VALUE-HEAD-1 / LEARN-SCALE-1 train
                records, the fast6 certification records, an empty runs folder
    suites      O1-vhc-a then O1-vhc-b (600 openings each), no symmetry class shared with any pinned earlier suite,
                contract sample or each other
    recert      R1 for C5, h8x128 and LS10000 (G2 game set, fast5 = fast6 with 8 workers; C5 also a 6-worker fast6
                pass). C5 or h8x128 failing: STOP_RUNTIME. LS10000 alone failing: the aux arena is not played
    arena-main  h8x128 vs H3 + C5, 600 pairs per suite, fast6 both sides, then R3 (first 10 pairs per suite on fast5)
    arena-aux   h8x128 vs H3 + LS10000, same; NOT_AVAILABLE when LS10000's R1 failed or the main arena stopped
    judge       draft section 6 / 6.1
    verify      re-check a published record (R1 / R3 and the arena blocks recomputed from their raw files)

    python scripts/value_head_confirm.py write-contract      # after the Codex code review; approvals all false
    bash scripts/value_head_confirm_run.sh                   # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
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
import value_head as vh  # noqa: E402
from hybrid import value_head_confirm_seeds as seeds  # noqa: E402

FORMAT = 'v9-value-head-confirm-contract-v1'
CONTRACT_ID = 'VALUE-HEAD-CONFIRM-1'
D = 'docs/h7r/v9/VALUE-HEAD-CONFIRM-1'
CONTRACT = f'{D}/value-head-confirm-contract.json'
DRAFT = 'docs/h7r/v9/VALUE-HEAD-CONFIRM-1-draft.md'
RESULT_VH = 'docs/h7r/v9/VALUE-HEAD-1-result.md'
RUNS = 'runs/h7r/VALUE-HEAD-CONFIRM-1'
STAGES = ('prepare', 'suites', 'recert', 'arena-main', 'arena-aux', 'judge')
APPROVALS = ('prepare', 'suites', 'recert', 'arena')
APPROVAL = {'prepare': 'prepare', 'suites': 'suites', 'recert': 'recert', 'arena-main': 'arena', 'arena-aux': 'arena',
            'judge': 'arena'}
PREVIOUS = {'suites': 'prepare', 'recert': 'suites', 'arena-main': 'recert', 'arena-aux': 'arena-main',
            'judge': 'arena-aux'}
CHAIN = ('prepare', 'suites', 'recert')        # a STOP_* here stops every later stage
ARENAS = {'main': ('h8x128', 'C5'), 'aux': ('h8x128', 'LS10000')}    # arena -> (tested, opponent)
MODELS = ('C5', 'h8x128', 'LS10000')
WORKERS = 8
WORKER_CHECK = 6
PAIRS = 600
R3_PAIRS = 10
DELTA = 0.02
ALPHA = 0.025
DEVICE = 'cuda'
FACTOR = 8
BOOT = {'samples': 20_000, 'seed': seeds.BOOTSTRAP_SEED, 'method': 'percentile', 'unit': 'opening pair',
        'labels': [lb for lb, _ in seeds.SUITE_ORDER], 'suite_weights': '50:50'}
SUITE_DIR = ls.SUITE_DIR
SUITE_COUNT = ls.SUITE_COUNT
SUITE_RULE = ls.SUITE_RULE
H3_PATH = ls.H3_PATH
C5_VALUE_PATH = ls.C5_VALUE_PATH
VH_TRAIN = f'{vh.D}/train.json'
LS_TRAIN = f'{ls.D}/train.json'
BASIS = {'value_head_contract': vh.CONTRACT, 'value_head_train': VH_TRAIN, 'value_head_judge': f'{vh.D}/judge.json',
         'learn_scale_contract': ls.CONTRACT, 'learn_scale_train': LS_TRAIN}
CONTRACT_DIRS = ls.CONTRACT_DIRS + (ls.D, vh.D)
FIXED_SUITES = tuple(f'{ls.SUITE_DIR}/{n}.json' for n in vh.SOURCE_SUITES + ('O1-vh-a', 'O1-vh-b'))
SOURCES = (
    'scripts/value_head_confirm.py',
    'src/hybrid/value_head_confirm_seeds.py',
    'scripts/value_head.py',
    'src/hybrid/value_head_seeds.py',
    'src/analysis/tb_v3_head_net.py',
    'scripts/learn_scale.py',
    'src/analysis/tb_v3_net.py',
    'src/analysis/tb_v3_fast6_evidence.py',
    'src/hybrid/h6_value_leaf.py',
    'scripts/h7c_selfplay.py',
    'scripts/h7c_arena.py',
    'scripts/h7r_eval.py',
    'scripts/h7r_p1.py',
    'scripts/h7r_budget.py',
    'scripts/h7r_dev_suites.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/h7r_openings.py',
    'src/model/network.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'engine', 'runtime', 'models',
        'recertification', 'suites', 'arena', 'rules', 'seeds', 'workers', 'stages', 'output', 'sources', 'scope'}
MAIN_VERDICTS = ('CONFIRMED', 'NOT_CONFIRMED')
AUX_VERDICTS = ('HEAD_STRONGER', 'HEAD_NOT_ESTABLISHED', 'NOT_TESTED', 'NOT_AVAILABLE')


# --- paths and records ----------------------------------------------------------------------------------------------
def contract_path(path=None, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def record_path(stage: str) -> str:
    return f'{D}/{stage}.json'


def record_format(stage: str) -> str:
    return f'v9-value-head-confirm-{stage}-v1'


def suite_path(label: str) -> str:
    return f'{SUITE_DIR}/O1-{label}.json'


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def committed_record(root: Path, stage: str, eid: str) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: the {stage} record is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {stage} record is of another experiment')
    return rec


def read_json(root: Path, rel: str) -> dict:
    return json.loads((Path(root) / rel).read_text(encoding='utf-8'))


# --- the three models ------------------------------------------------------------------------------------------------
def model_entries(root: Path) -> dict:
    """C5, h8x128 and LS10000 as model entries, read from the committed records only (the VALUE-HEAD-1 contract and
    train record, the LEARN-SCALE-1 train record): no model file is read here."""
    root = Path(root)
    vc = read_json(root, vh.CONTRACT)
    vt, lt = read_json(root, VH_TRAIN)['candidates']['h8'], read_json(root, LS_TRAIN)['conditions']['10000']
    require(vt['verdict'] == 'CANDIDATE' and lt['verdict'] == 'CANDIDATE',
            'h8x128 or LS10000 is not a candidate of its train record')

    def ident(cand):
        return vh.model_identity(vc, {'value_checkpoint_sha256': cand['checkpoint_sha256'],
                                      'value_metadata_sha256': cand['metadata_sha256']})
    return {'C5': vh.champion(vc),
            'h8x128': {'name': 'h8x128', 'policy': H3_PATH, 'value': f"{vh.cand_dir('h8')}/best.pt",
                       'identity': ident(vt['candidate'])},
            'LS10000': {'name': 'LS10000', 'policy': H3_PATH, 'value': f'{ls.cond_dir(10000)}/value/best.pt',
                        'identity': ident(lt['candidate'])}}


def check_model_files(root: Path, m: dict) -> None:
    """The value checkpoint and its best.json on disk are the entry's (the factory checks the policy and the trunk)."""
    v = Path(root) / m['value']
    i = m['identity']
    require(v.is_file() and file_sha256(v) == i['value_checkpoint_sha256']
            and file_sha256(v.with_name('best.json')) == i['value_metadata_sha256'],
            f"{m['name']}: {m['value']} is not the recorded model")


def model_of(c: dict, root: Path, name: str) -> dict:
    """The model entry, its identity the contract's and its files on disk the recorded ones."""
    m = model_entries(root)[name]
    require(m['identity'] == c['models'][name]['identity'] and m['value'] == c['models'][name]['value'],
            f'{name}: not the contract model')
    check_model_files(root, m)
    return m


# --- suite exclusions ------------------------------------------------------------------------------------------------
def is_opening_suite(text: str) -> bool:
    from hybrid import h7r_openings as op

    try:
        op.check_suite(json.loads(text))
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def git_out(root: Path, *a: str) -> str:
    import subprocess

    return subprocess.run(['git', *a], cwd=root, capture_output=True, text=True, check=True).stdout


def git_blob(root: Path, commit: str, rel: str) -> bytes:
    import subprocess

    return subprocess.run(['git', 'show', f'{commit}:{rel}'], cwd=root, capture_output=True, check=True).stdout


def is_ancestor(root: Path, a: str, b: str) -> bool:
    import subprocess

    return subprocess.run(['git', 'merge-base', '--is-ancestor', a, b], cwd=root).returncode == 0


def exclusion_sources_at(root: Path, commit: str) -> list[dict]:
    """The exclusion list as it is at ``commit`` (read from git, never the working tree): every opening suite of
    ``SUITE_DIR`` except this contract's own (suite-stage records such as ``O1-dev-record.json`` are not suites), then
    every contract sample (``*contract*.json``) of ``CONTRACT_DIRS``, each with the SHA-256 of its bytes there. Every
    suite VALUE-HEAD-1 excluded and its own two suites must be among them."""
    import fnmatch
    import hashlib

    root = Path(root)
    own = set(seeds.OWN_FILES)

    def files(folder: str) -> list[str]:
        return sorted(r for r in git_out(root, 'ls-tree', '--name-only', commit, f'{folder}/').split('\n') if r)

    out = []
    for rel in files(SUITE_DIR):
        if rel.endswith('.json') and rel not in own:
            blob = git_blob(root, commit, rel)
            if is_opening_suite(blob.decode('utf-8')):
                out.append({'path': rel, 'sha256': hashlib.sha256(blob).hexdigest()})
    missing = sorted(set(FIXED_SUITES) - {r['path'] for r in out})
    require(not missing, f'earlier suites missing from the exclusion list at {commit[:12]}: {missing}')
    for folder in CONTRACT_DIRS:
        rels = [r for r in files(folder) if fnmatch.fnmatch(Path(r).name, '*contract*.json')]
        require(git_out(root, 'ls-tree', commit, f'{folder}/').strip() != '',
                f'{folder}: an exclusion folder is missing at {commit[:12]}')
        out += [{'path': rel, 'sha256': hashlib.sha256(git_blob(root, commit, rel)).hexdigest()} for rel in rels]
    return out


def check_exclusions(root: Path, exclude: dict) -> None:
    """The pinned exclusion list is exactly the list rebuilt at its pinned commit (paths, order and SHA-256), that
    commit is in this checkout's history, the list never names a suite of this contract, and every listed file is
    still in the checkout with the pinned bytes (a file deleted or changed later refuses the contract)."""
    root = Path(root)
    require(isinstance(exclude, dict) and set(exclude) == {'commit', 'sources'}, 'suite exclusion fields')
    commit, refs = exclude['commit'], exclude['sources']
    require(isinstance(commit, str) and len(commit) == 40 and is_ancestor(root, commit, 'HEAD'),
            f'suite exclusion commit {commit!r} is not in this checkout history')
    paths = [r.get('path') for r in refs]
    require(len(paths) == len(set(paths)), 'the suite exclusion list names a file twice')
    require(not set(paths) & set(seeds.OWN_FILES), 'the exclusion list names a suite of this contract')
    want = exclusion_sources_at(root, commit)
    require(refs == want, f'the suite exclusion list is not the list rebuilt at {commit[:12]}')
    for r in refs:
        f = root / r['path']
        require(f.is_file() and file_sha256(f) == r['sha256'], f"{r['path']}: not the exclusion file the contract "
                                                                f"pinned")


def exclusion_body(root: Path) -> dict:
    """The exclusion list for write-contract: pinned at HEAD, with no tracked change in its folders."""
    root = Path(root)
    commit = git_out(root, 'rev-parse', 'HEAD').strip()
    dirty = git_out(root, 'status', '--porcelain', '--untracked-files=no', '--', SUITE_DIR, *CONTRACT_DIRS).strip()
    require(not dirty, f'tracked changes in the exclusion folders: {dirty.splitlines()[:3]}')
    return {'commit': commit, 'sources': exclusion_sources_at(root, commit)}


# --- the contract ---------------------------------------------------------------------------------------------------
def contract_body(root=ROOT, sources=SOURCES, exclude=True) -> dict:
    root = Path(root)
    lc = read_json(root, ls.CONTRACT)
    entries = model_entries(root)
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'R3 development confirmation: the VALUE-HEAD-1 h8x128 value (no retraining) vs H3 + C5 on two new '
                   'suites (1,200 pairs); only if CONFIRMED, h8x128 vs H3 + LS10000 (same data, 1x64 head) on the '
                   'same openings. Never a promotion',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'basis_result': RESULT_VH,
                  'task': 'docs/agents/tasks/T-018-value-head-confirm.md',
                  'approval': 'user 2026-12-17: all seven section 9 decisions as recommended (draft section 9.1)'},
        'basis': {k: {'path': p, 'sha256': file_sha256(root / p)} for k, p in BASIS.items()},
        'engine': lc['engine'],
        'runtime': {**lc['runtime'], 'note': 'fast6 is certified with the canonical models only; C5, h8x128 and '
                                             'LS10000 are re-certified in this contract (R1, R3)'},
        'models': {n: {'policy': m['policy'], 'value': m['value'], 'identity': m['identity']}
                   for n, m in entries.items()},
        'recertification': {
            'games': {'seed': seeds.RECERT_SEED, 'cycle': 1,
                      'indices': [seeds.RECERT_INDICES.start, seeds.RECERT_INDICES.stop - 1]},
            'R1': f'recert stage: C5, h8x128 and LS10000, fast5 and fast6 with {WORKERS} workers, every game equal; C5 '
                  f'also fast6 with {WORKER_CHECK} workers equal to the {WORKERS}-worker pass. C5 or h8x128 failing: '
                  'STOP_RUNTIME; LS10000 alone failing: the aux arena is NOT_AVAILABLE',
            'R3': f'after each arena: the first {R3_PAIRS} pairs per suite replayed on fast5, every game equal',
            'factory': 'src/analysis/tb_v3_head_net.py',
            'failure': 'no automatic fall-back to fast5'},
        'suites': {'order': [list(x) for x in seeds.SUITE_ORDER], 'count': SUITE_COUNT, 'rule': SUITE_RULE,
                   'seed_policy': seeds.POLICY, 'distinct': 'no symmetry class (position under the 8 symmetries, '
                                                            'transposition-free) shared with an excluded file or '
                                                            'between the two suites',
                   'exclude': exclusion_body(root) if exclude else None},
        'arena': {'budget': 'S400 vs S400', 'pairs_per_suite': PAIRS, 'device': DEVICE, 'runtime': 'fast6 both sides',
                  'main': {'tested': 'h8x128', 'opponent': 'C5', 'seeds': seeds.ARENA_GAME_SEEDS['main']},
                  'aux': {'tested': 'h8x128', 'opponent': 'LS10000', 'seeds': seeds.ARENA_GAME_SEEDS['aux']},
                  'order': 'arena-main then arena-aux; the aux games are played whatever the main reading',
                  'stats': {'bootstrap': BOOT,
                            'p_value': 'p = (1 + #{P* <= 0}) / (1 + B): descriptive'}},
        'rules': {'delta': DELTA, 'alpha_one_sided': ALPHA, 'nominal': True, 'table': [
            'main: R3 PASS and no illegal move first (else STOP_RUNTIME / STOP_ILLEGAL, no verdict)',
            'main: lower one-sided bound (2.5th percentile of P*) > 0: CONFIRMED (confirmatory)',
            f'main: otherwise NOT_CONFIRMED; marked WEAKER (descriptive) when the 97.5th percentile < -{DELTA}',
            'aux only after CONFIRMED: lower > 0 HEAD_STRONGER (confirmatory), otherwise HEAD_NOT_ESTABLISHED, '
            f'marked HEAD_WEAKER (descriptive) when the upper bound < -{DELTA}',
            'aux: NOT_TESTED after NOT_CONFIRMED; NOT_AVAILABLE after a main STOP, an LS10000 R1 failure or an aux '
            'STOP (a valid main verdict stands)',
            'fixed sequence: family-wise error of the two superiority claims <= 0.025 (nominal)']},
        'seeds': {'recert': seeds.RECERT_SEED, 'suite': {label: s for label, s in seeds.SUITE_ORDER},
                  'arena': seeds.ARENA_GAME_SEEDS, 'bootstrap': seeds.BOOTSTRAP_SEED, 'policy': seeds.POLICY},
        'workers': {'pool': WORKERS, 'check': WORKER_CHECK},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS,
                   'suites': [suite_path(lb) for lb, _ in seeds.SUITE_ORDER]},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in sources],
        'scope': 'development only: no champion change, canonical change or promotion',
    }


def load_contract(path=None, root=ROOT, stage=None) -> tuple[dict, str, str]:
    """The committed contract checked in full: every field except the approval flags and the exclusion list equals
    what ``contract_body`` builds from this checkout; the exclusion list is checked by ``check_exclusions``."""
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
    want = contract_body(root, exclude=False)
    require([r.get('path') for r in c['sources']] == [r['path'] for r in want['sources']],
            f'{path}: the source list is not {list(SOURCES)}')
    changed = [r['path'] for r, w in zip(c['sources'], want['sources']) if r.get('sha256') != w['sha256']]
    require(not changed, f'checkout differs from pinned sources: {changed}')
    check_exclusions(root, c['suites']['exclude'])

    def body(x):
        x = vh.as_json(x)
        x.pop('approved')
        x['suites'].pop('exclude', None)
        return x
    got, exp = body(c), body(want)
    diff = sorted(k for k in KEYS if got.get(k) != exp.get(k))
    require(not diff, f'{path}: the contract differs from this checkout in {diff}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[APPROVAL[stage]] is True, f'{path}: {APPROVAL[stage]} (stage {stage}) is not approved')
    return c, file_sha256(path), p1.experiment_sha256(c)


def check_not_stopped(root: Path, stage: str) -> None:
    for s in CHAIN:
        if s == stage:
            return
        path = Path(root) / record_path(s)
        if path.is_file():
            verdict = str(json.loads(path.read_text(encoding='utf-8')).get('verdict') or '')
            require(not verdict.startswith('STOP_'), f'{s} recorded {verdict}: the experiment stopped there')


def _begin(args, root: Path, stage: str) -> tuple[dict, str, str, dict | None]:
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    out = root / record_path(stage)
    require(not out.exists(), f'{out} exists: never overwritten')
    check_not_stopped(root, stage)
    verify_prior(root, c, eid, stage, contract_path(getattr(args, 'contract', None), root).resolve()
                 .relative_to(root.resolve()).as_posix())
    prev = committed_record(root, PREVIOUS[stage], eid) if stage in PREVIOUS else None
    return c, sha, eid, prev


def _check_device(args) -> str:
    import h7r_budget as b1

    device = getattr(args, 'device', DEVICE)
    require(device == DEVICE, f'{device}: every engine stage runs on {DEVICE}')
    b1.no_cublas()
    return device


# --- prepare --------------------------------------------------------------------------------------------------------
def prepare(args, root=ROOT, log=print) -> dict:
    from analysis import tb_v3_fast6_evidence

    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'prepare')
    device = _check_device(args)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, [DRAFT, *BASIS.values()])
    bad = {k: v for k, v in seeds.conflicts(root).items() if v}
    require(not bad, f'seed conflicts: {bad}')
    import h7c_selfplay as sp
    sp.check_seeds(seeds.RECERT_SEED, 1, seeds.RECERT_INDICES, measurement=True)
    ident = {n: model_of(c, root, n)['identity'] for n in MODELS}
    rpath = root / RUNS
    left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                  if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
    require(not left, f'{RUNS} is not empty: {left[:5]}')
    evidence = tb_v3_fast6_evidence.check_fast6_evidence(root)
    vj = read_json(root, f'{vh.D}/judge.json')
    rec = {'format': record_format('prepare'), **vh.log_field(args, 'prepare'), **stamp(sha, eid, guard.check()),
           'verdict': 'PASS', 'device': device, 'models': ident, 'fast6_evidence': evidence,
           'value_head_1_reference': {'verdict': vj['verdict'], 'candidates': vj['candidates'], 'next': vj['next']}}
    p1.publish(root / record_path('prepare'), rec)
    log('[value-head-confirm] prepare PASS', flush=True)
    return rec


def verify_prepare(root: Path, c: dict, rec: dict) -> None:
    from analysis import tb_v3_fast6_evidence

    require(rec.get('verdict') == 'PASS' and rec.get('device') == DEVICE, 'prepare: not a PASS on the contract device')
    require(rec['models'] == {n: model_of(c, root, n)['identity'] for n in MODELS}, 'prepare: the models differ')
    require(vh.as_json(rec['fast6_evidence']) == vh.as_json(tb_v3_fast6_evidence.check_fast6_evidence(root)),
            'prepare: the fast6 certification evidence does not recompute')
    vj = read_json(root, f'{vh.D}/judge.json')
    require(rec['value_head_1_reference'] == {'verdict': vj['verdict'], 'candidates': vj['candidates'],
                                              'next': vj['next']}, 'prepare: the VALUE-HEAD-1 reference differs')


# --- suites ---------------------------------------------------------------------------------------------------------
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
    """Count, distinct classes, no history / position / class shared with an excluded file, none between the suites."""
    from hybrid import h7r_openings as op

    bad = []
    for label, body in suites.items():
        if body['count'] != SUITE_COUNT or len({o['class_id'] for o in body['openings']}) != SUITE_COUNT:
            bad.append(f'O1-{label}: not {SUITE_COUNT} distinct symmetry classes')
        by_source = op.overlap(body['openings'], {s['path']: s['moves'] for s in srcs if s['moves']})
        bad += [f'O1-{label} shares {k} with {p}' for p, v in by_source.items() for k, n in v.items() if n]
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
    rec = {'format': record_format('suites'), **vh.log_field(args, 'suites'), **stamp(sha, eid, guard.check()),
           'sources': [{'path': s['path'], 'sha256': s['sha256']} for s in srcs], 'suites': meta}
    p1.publish(root / record_path('suites'), rec)
    log(f'[value-head-confirm] suites: {sorted(meta)}', flush=True)
    return rec


def check_suites_record(root: Path, rec: dict, c: dict) -> None:
    srcs = ls.suite_sources(root, c)
    require(rec['sources'] == [{'path': s['path'], 'sha256': s['sha256']} for s in srcs],
            'suites: the exclusion sources are not the contract list')
    want = build_suites(srcs)
    require(set(rec['suites']) == set(want), 'suites: other labels')
    for label, meta in rec['suites'].items():
        path = root / suite_path(label)
        require(meta['path'] == suite_path(label) and path.is_file() and file_sha256(path) == meta['sha256'],
                f'suites: {label} file')
        body = json.loads(path.read_text(encoding='utf-8'))
        require(vh.as_json(body) == vh.as_json(want[label]), f'suites: {label} does not rebuild')
    require(not suite_problems(srcs, want), 'suites: the suite check fails')


# --- recert (R1) ----------------------------------------------------------------------------------------------------
def recert_plan(name: str) -> dict:
    plan = {'fast5': WORKERS, 'fast6': WORKERS}
    if name == 'C5':
        plan[f'fast6_w{WORKER_CHECK}'] = WORKER_CHECK
    return plan


def recert_identities(name: str, model: dict, device: str, git: dict) -> dict:
    purpose = f'value-head-confirm-r1-{name}'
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


def run_r1(name: str, model: dict, root: Path, device: str, git: dict, *, threads_for_tests=False, log=print) -> dict:
    ident = model['identity']
    base = {'policy': str(root / model['policy']), 'value': str(root / model['value']), 'models': ident,
            'mode': 'recert', 'value_sha256': ident['value_checkpoint_sha256']}
    identities = recert_identities(name, ident, device, git)
    passes, walls = {}, {}
    for p, n in recert_plan(name).items():
        runtime = 'fast5' if p == 'fast5' else 'fast6'
        started = perf_counter()
        passes[p] = ls.run_pool(runtime, n, vh._selfplay_chunk,
                                recert_tasks(identities[p], {**base, 'runtime': runtime}, device),
                                f'vhc-r1-{name}-{p}', threads_for_tests=threads_for_tests, log=log)
        walls[p] = round(perf_counter() - started, 1)
        vh.check_loaded(passes[p], {'loaded_models': ident}, f'R1 {name} {p}')
    result = compare_recert(name, passes, identities, device)
    raw = root / RUNS / 'recert' / f'r1_{name}.jsonl.gz'
    raw_sha = ls.jsonl_gz_write(raw, ({'pass': p, **r} for p in passes
                                      for r in sorted(passes[p], key=lambda r: r['game_index'])))
    t5, t6 = ls.tree_seconds(passes['fast5']), ls.tree_seconds(passes['fast6'])
    return {'model': ident, 'workers': recert_plan(name), 'identities': identities, **result, 'wall_seconds': walls,
            'time_ratio_tree_descriptive': (t6 / t5) if t5 > 0 else None,
            'raw': {'path': raw.relative_to(root).as_posix(), 'sha256': raw_sha}}


def recert_outcome(r1: dict) -> dict:
    """The recert verdict from the R1 results (draft section 6.1)."""
    ok = {n: vh.r1_ok(r) for n, r in r1.items()}
    main = ok['C5'] and ok['h8x128']
    return {'verdict': 'PASS' if main else 'STOP_RUNTIME', 'aux_available': main and ok['LS10000'],
            'passed_models': sorted(r1[n]['model']['value_checkpoint_sha256'] for n in MODELS if ok[n]) if main
            else []}


def recert_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'recert')
    device = _check_device(args)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, [record_path('suites')])
    r1 = {n: run_r1(n, model_of(c, root, n), root, device, guard.start['git'],
                    threads_for_tests=getattr(args, 'threads_for_tests', False), log=log) for n in MODELS}
    rec = {'format': record_format('recert'), **vh.log_field(args, 'recert'), **stamp(sha, eid, guard.check()),
           **recert_outcome(r1), 'device': device, 'r1': r1}
    p1.publish(root / record_path('recert'), rec)
    log(f"[value-head-confirm] recert {rec['verdict']} (aux {rec['aux_available']}): "
        f"{({n: r['verdict'] for n, r in r1.items()})}", flush=True)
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
    require(vh.as_json(identities) == vh.as_json(r['identities']), f'R1 {name}: the identities do not recompute')
    for p, prows in passes.items():
        for row in prows:
            i = row.get('game_index')
            require(row.get('game_seed') == sp.game_seed(seeds.RECERT_SEED, 1, i)
                    and row.get('opening_seed') == sp.opening_seed(seeds.RECERT_SEED, 1, i),
                    f'R1 {name} {p}: game {i} was not played with its derived seeds')
        vh.check_loaded(prows, {'loaded_models': model}, f'R1 {name} {p}')
    out = compare_recert(name, passes, identities, device)
    for k in ('verdict', 'failure', 'reasons', 'passes', 'worker_check'):
        require(vh.as_json(out[k]) == vh.as_json(r[k]), f'R1 {name}: {k} does not recompute')
    return out


def verify_recert(root: Path, c: dict, rec: dict) -> None:
    require(rec.get('device') == DEVICE, f"recert: ran on {rec.get('device')!r}")
    require(set(rec['r1']) == set(MODELS), f"recert: re-certified {sorted(rec['r1'])}, wanted {list(MODELS)}")
    outs = {n: recompute_r1(root, n, rec['r1'][n], model_of(c, root, n)['identity'], DEVICE, rec['git'])
            for n in MODELS}
    want = recert_outcome({n: {**o, 'model': rec['r1'][n]['model']} for n, o in outs.items()})
    require(all(rec[k] == v for k, v in want.items()), 'recert: the verdict, aux availability or passed models differ')


# --- arenas ---------------------------------------------------------------------------------------------------------
def bootstrap(tables: dict, boot: dict = BOOT) -> dict:
    """The stratified opening-pair bootstrap of ``h7r_p1.stratified_bounds`` (same resampling and random sequence)
    over this contract's labels: estimate, the one-sided bounds at alpha 0.025 and the descriptive p value."""
    from random import Random

    from hybrid.h7r_eval import _q

    labels = list(boot['labels'])
    require(sorted(labels) == labels and set(tables) == set(labels), f'tables {sorted(tables)}, labels {labels}')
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
            'upper_one_sided': round(_q(vals, 1 - ALPHA), 6), 'at_or_below_zero': at_or_below,
            'samples': boot['samples'], 'p_value': (1 + at_or_below) / (1 + boot['samples']),
            'units': {s: len(groups[s]) for s in labels}}


def arena_block(tables: dict) -> dict:
    from hybrid import h7r_eval as ev

    labels = list(BOOT['labels'])
    illegal = any(tables[n]['tested_illegal'] > 0 or not tables[n]['valid'] or not tables[n]['pairs']
                  for n in labels)
    if illegal:     # STOP_ILLEGAL (or no scored pair): no statistics, the record is still written and re-checked
        return {'P': None, 'per_suite': None, 'illegal': True}
    stats = {'alpha_one_sided': ALPHA, 'bootstrap': {k: BOOT[k] for k in ('samples', 'seed', 'method', 'unit')}}
    return {'P': bootstrap(tables), 'per_suite': {n: ev.arm_summary(tables[n], stats) for n in labels},
            'illegal': False}


def arena_identity(eid: str, arena: str, label: str, suite: dict, seed: int, tested: dict, opponent: dict,
                   device: str, git: dict) -> dict:
    from analysis import tb_v3, tb_v3_fast6

    return {'format': 'v9-value-head-confirm-arena-game-v1', 'contract_id': CONTRACT_ID, 'experiment_sha256': eid,
            'arena': arena, 'suite': label, 'suite_sha256': suite['sha256'], 'pairs': PAIRS, 'seed': seed,
            'tested': {'name': tested['name'], 'identity': tested['identity'], 'budget': FACTOR},
            'opponent': {'name': opponent['name'], 'identity': opponent['identity'], 'budget': FACTOR},
            'engine_id': tb_v3.ENGINE_ID, 'engine_hash': tb_v3.ENGINE_HASH, 'runtime': 'fast6',
            'runtime_hash': tb_v3_fast6.runtime_hash(device), 'device': device, 'git': git, 'workers': WORKERS}


def arm_name(arena: str, label: str) -> str:
    tested, opponent = ARENAS[arena]
    return f'vhc-{arena}_{label}_{tested}_vs_{opponent}_S400'


def arena_availability(root: Path, eid: str, arena: str) -> str | None:
    """None when the arena is played, else the reason it is NOT_AVAILABLE (draft section 6.1)."""
    rc = committed_record(root, 'recert', eid)
    require(rc['verdict'] == 'PASS', 'R1 did not pass: STOP_RUNTIME')
    if arena == 'aux':
        main = committed_record(root, 'arena-main', eid)
        if str(main['verdict']).startswith('STOP_'):
            return f"the main arena recorded {main['verdict']}"
        if not rc['aux_available']:
            return 'LS10000 failed R1'
    return None


def arena_stage(args, root=ROOT, log=print, *, arena: str) -> dict:
    import h7c_arena as ar
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    stage = f'arena-{arena}'
    root = Path(root)
    c, sha, eid, _ = _begin(args, root, stage)
    device = _check_device(args)
    suites_rec = committed_record(root, 'suites', eid)
    deps = [record_path('suites'), record_path('recert')] + ([record_path('arena-main')] if arena == 'aux' else [])
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c, deps)
    base = {'format': record_format(stage), **vh.log_field(args, stage)}
    reason = arena_availability(root, eid, arena)
    if reason is not None:
        rec = {**base, **stamp(sha, eid, guard.check()), 'played': False, 'verdict': 'NOT_AVAILABLE',
               'reason': reason}
        p1.publish(root / record_path(stage), rec)
        log(f'[value-head-confirm] {stage}: NOT_AVAILABLE ({reason})', flush=True)
        return rec
    passed = frozenset(committed_record(root, 'recert', eid)['passed_models'])
    tested, opponent = (model_of(c, root, n) for n in ARENAS[arena])
    for m in (tested, opponent):
        require(m['identity']['value_checkpoint_sha256'] in passed, f"{m['name']} is not R1-passed")
    git = guard.start['git']
    threads = getattr(args, 'threads_for_tests', False)
    arms, tables, r3 = {}, {}, {}
    loaded = {'tested_loaded_models': tested['identity'], 'opponent_loaded_models': opponent['identity']}
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        meta, body = ls.suite_openings(root, suites_rec, label)
        openings = op.pick(body, PAIRS, seed)
        name = arm_name(arena, label)
        identity = arena_identity(eid, arena, label, meta, seed, tested, opponent, device, git)
        sig = cli._sha_json(identity)
        tasks = ls.arm_tasks(name, seed, openings)
        sides6 = {'tested': vh.side_of(tested, root, 'fast6', passed),
                  'opponent': vh.side_of(opponent, root, 'fast6', passed)}
        ctx = {'models': {'candidate': sides6['tested'], 'parent': sides6['opponent']}, 'sides': sides6,
               'device': device, 'signature': sig, 'arm': name}
        jsonl = root / RUNS / stage / f'{label}.jsonl'
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        finished = ar.load_finished(jsonl, {t['key'] for t in tasks}, sig, log=log)
        cli.check_games(list(finished.values()), tasks, name, sig)
        vh.check_loaded(list(finished.values()), loaded, f'{name} (resumed)')
        ls.terminate_last_line(jsonl)
        todo = [{**t, 'context': ctx} for t in tasks if t['key'] not in finished]
        log(f'[value-head-confirm] {name}: {len(tasks)} games ({len(finished)} done)', flush=True)
        started = perf_counter()
        with jsonl.open('a', encoding='utf-8') as fh:
            def keep(rows):
                cli.check_games(rows, tasks, name, sig)
                vh.check_loaded(rows, loaded, name)
                for row in rows:
                    fh.write(json.dumps(row, separators=(',', ':')) + '\n')
                    finished[row['key']] = row
                fh.flush()
            ls.run_pool('fast6', WORKERS, vh._arena_chunk, todo, f'vhc-{stage}-{label}', on_result=keep,
                        threads_for_tests=threads, log=log)
        games = [finished[t['key']] for t in tasks]
        bad_worker = [g['key'] for g in games if g.get('worker_identity') != ls.expected_worker('fast6', device)]
        require(not bad_worker, f'{name}: games ended in a worker not on fast6 / 400-800: {bad_worker[:3]}')
        tables[label] = ev.pair_table(games, openings)
        arms[label] = {'name': name, 'seed': seed, 'suite': meta, 'signature': sig, 'identity': identity,
                       'jsonl': jsonl.relative_to(root).as_posix(), 'jsonl_sha256': file_sha256(jsonl),
                       'wall_seconds': round(perf_counter() - started, 1)}
        r3_tasks = [t for t in tasks if t['pair'] < R3_PAIRS]
        sides5 = {'tested': vh.side_of(tested, root, 'fast5', passed),
                  'opponent': vh.side_of(opponent, root, 'fast5', passed)}
        replay = ls.run_pool('fast5', WORKERS, vh._arena_chunk, [{**t, 'context': {**ctx, 'sides': sides5}}
                                                                 for t in r3_tasks],
                             f'vhc-{stage}-{label}-r3', threads_for_tests=threads, log=log)
        cli.check_games(replay, tasks, name, sig)
        vh.check_loaded(replay, loaded, f'{name} R3')
        keys = [t['key'] for t in r3_tasks]
        r3[label] = vh.r3_compare([finished[k] for k in keys], replay, keys, device)
        raw = root / RUNS / stage / f'{label}_r3_fast5.jsonl.gz'
        r3[label]['raw'] = {'path': raw.relative_to(root).as_posix(),
                            'sha256': ls.jsonl_gz_write(raw, sorted(replay, key=lambda g: g['key']))}
    r3_ok = all(r['verdict'] == 'PASS' for r in r3.values())
    block = arena_block(tables)
    rec = {**base, **stamp(sha, eid, guard.check()), 'played': True, 'tested': tested['identity'],
           'opponent': opponent['identity'], 'arms': arms, 'r3': r3, 'r3_ok': r3_ok, 'block': block,
           'verdict': vh.arena_verdict(block, r3_ok)}
    p1.publish(root / record_path(stage), rec)
    pb = block['P'] or {}
    log(f"[value-head-confirm] {stage}: {rec['verdict']} P {pb.get('estimate')} "
        f"[{pb.get('lower_one_sided')}, {pb.get('upper_one_sided')}]", flush=True)
    return rec


def recompute_arena(root: Path, rec: dict) -> dict:
    import h7r_eval as cli

    from hybrid import h7r_eval as ev
    from hybrid import h7r_openings as op

    tables, r3 = {}, {}
    loaded = {'tested_loaded_models': rec['tested'], 'opponent_loaded_models': rec['opponent']}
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
        vh.check_loaded(rows, loaded, f'{label} fast6')
        tables[label] = ev.pair_table([games[t['key']] for t in tasks], openings)
        raw = root / rec['r3'][label]['raw']['path']
        require(raw.is_file() and file_sha256(raw) == rec['r3'][label]['raw']['sha256'], f'{raw}: R3 raw changed')
        replay = ls.jsonl_gz_read(raw)
        cli.check_games(replay, tasks, arm['name'], arm['signature'])
        vh.check_loaded(replay, loaded, f'{label} R3')
        keys = [t['key'] for t in tasks if t['pair'] < R3_PAIRS]
        got = [g.get('key') for g in replay]
        require(len(got) == len(set(got)), f'{label}: R3 replay games in the file twice')
        r3[label] = vh.r3_compare([games[k] for k in keys if k in games], replay, keys, device)
    r3_ok = all(r['verdict'] == 'PASS' for r in r3.values())
    block = arena_block(tables)
    return {'block': block, 'r3': r3, 'r3_ok': r3_ok, 'verdict': vh.arena_verdict(block, r3_ok)}


def verify_arena(root: Path, c: dict, eid: str, rec: dict, arena: str) -> None:
    stage = f'arena-{arena}'
    reason = arena_availability(root, eid, arena)
    if reason is not None:
        require(rec['played'] is False and rec['verdict'] == 'NOT_AVAILABLE' and rec['reason'] == reason,
                f'{stage}: plan does not recompute')
        return
    tested, opponent = (model_of(c, root, n) for n in ARENAS[arena])
    require(rec['played'] is True and rec['tested'] == tested['identity'] and rec['opponent'] == opponent['identity'],
            f'{stage}: not the planned models')
    passed = set(committed_record(root, 'recert', eid)['passed_models'])
    require({rec['tested']['value_checkpoint_sha256'], rec['opponent']['value_checkpoint_sha256']} <= passed,
            f'{stage}: a model not R1-passed')
    require(set(rec['arms']) == set(seeds.ARENA_GAME_SEEDS[arena])
            and all(rec['arms'][lb]['seed'] == sd for lb, sd in seeds.ARENA_GAME_SEEDS[arena].items()),
            f'{stage}: not the registered suites and seeds')
    suites_rec = committed_record(root, 'suites', eid)
    for label, seed in seeds.ARENA_GAME_SEEDS[arena].items():
        arm, meta = rec['arms'][label], suites_rec['suites'][label]
        require(arm['suite'] == meta and meta['path'] == suite_path(label), f'{stage} {label}: not the suite')
        want = arena_identity(eid, arena, label, meta, seed, tested, opponent, DEVICE, rec['git'])
        require(vh.as_json(arm['identity']) == vh.as_json(want), f'{stage} {label}: the identity does not recompute')
        require(arm['name'] == arm_name(arena, label), f'{stage} {label}: not the planned arm')
    again = recompute_arena(root, rec)
    for label, r in again['r3'].items():
        for k in ('verdict', 'failure', 'reasons', 'passes'):
            require(vh.as_json(r[k]) == vh.as_json(rec['r3'][label][k]), f'{stage} R3 {label}: {k} does not recompute')
    require(again['r3_ok'] == rec['r3_ok'] and vh.as_json(again['block']) == vh.as_json(rec['block'])
            and again['verdict'] == rec['verdict'], f'{stage}: R3, the block or the verdict does not recompute')


# --- judge ----------------------------------------------------------------------------------------------------------
def judge(main: dict, aux: dict) -> dict:
    """Draft section 6 / 6.1 over the two arena records."""
    mv = main['verdict']
    require(mv in ('PLAYED', 'STOP_RUNTIME', 'STOP_ILLEGAL'), f'arena-main verdict {mv!r}')
    av = aux['verdict']
    require(av in ('PLAYED', 'STOP_RUNTIME', 'STOP_ILLEGAL', 'NOT_AVAILABLE'), f'arena-aux verdict {av!r}')
    marks = []
    if mv != 'PLAYED':
        return {'verdict': mv, 'main': None, 'aux': 'NOT_AVAILABLE', 'marks': marks, 'next': None,
                'reason': f'the main arena recorded {mv}: no verdict'}
    pm = main['block']['P']
    if pm['lower_one_sided'] > 0:
        m = 'CONFIRMED'
    else:
        m = 'NOT_CONFIRMED'
        if pm['upper_one_sided'] < -DELTA:
            marks.append('WEAKER')
    if av != 'PLAYED':          # main STOP, LS10000 R1 failure or aux STOP: first (draft section 6.1)
        a = 'NOT_AVAILABLE'
    elif m != 'CONFIRMED':
        a = 'NOT_TESTED'
    else:
        pa = aux['block']['P']
        if pa['lower_one_sided'] > 0:
            a = 'HEAD_STRONGER'
        else:
            a = 'HEAD_NOT_ESTABLISHED'
            if pa['upper_one_sided'] < -DELTA:
                marks.append('HEAD_WEAKER')
    nxt = 'h8x128 as the self-play value of the next training contract' if m == 'CONFIRMED' else \
        'the user chooses the next candidate (h8x128 is not used for self-play)'
    return {'verdict': 'JUDGED', 'main': m, 'aux': a, 'marks': marks, 'next': nxt,
            'reason': 'fixed sequence at nominal one-sided alpha 0.025 (draft section 6)'}


def judge_estimates(main: dict, aux: dict) -> dict:
    return {a: (r.get('block') or {}).get('P') for a, r in (('main', main), ('aux', aux))}


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid, _ = _begin(args, root, 'judge')
    main, aux = (committed_record(root, f'arena-{a}', eid) for a in ARENAS)
    guard = Guard(root, contract_path(getattr(args, 'contract', None), root), c,
                  [record_path(f'arena-{a}') for a in ARENAS])
    rec = {'format': record_format('judge'), **vh.log_field(args, 'judge'), **stamp(sha, eid, guard.check()),
           **judge(main, aux), 'estimates': judge_estimates(main, aux),
           'scope': 'development reading; the aux reading is the difference of two fixed checkpoints (head size and '
                    'widening initialisation together)'}
    p1.publish(root / record_path('judge'), rec)
    log(f"[value-head-confirm] judge: {rec['verdict']} main {rec['main']} aux {rec['aux']} {rec['marks']}",
        flush=True)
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


def verify_stage(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT, committed_only: bool = True) -> dict:
    """One committed stage record re-checked in full: stamp (clean commit, the stage approved there) and the stage's
    own recomputation from its sources (suites rebuilt, R1 and arena games re-read from their raw files, the judge
    recomputed). Returns the record. ``committed_only=False`` only for the record the runner verifies before its
    commit; every earlier record must be committed."""
    rel = record_path(stage)
    path = root / rel
    require(path.is_file() and (committed(path, root) or not committed_only), f'{rel}: the {stage} record is not '
                                                                             f'committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    check_stamp(c, eid, rec, stage, root, contract_rel=crel)
    if stage == 'prepare':
        verify_prepare(root, c, rec)
    elif stage == 'suites':
        check_suites_record(root, rec, c)
    elif stage == 'recert':
        verify_recert(root, c, rec)
    elif stage in ('arena-main', 'arena-aux'):
        verify_arena(root, c, eid, rec, stage.split('-')[1])
    elif stage == 'judge':
        arenas = [committed_record(root, f'arena-{a}', eid) for a in ARENAS]
        want = {**judge(*arenas), 'estimates': judge_estimates(*arenas)}
        require(vh.as_json(want) == vh.as_json({k: rec.get(k) for k in want}),
                'judge: the verdict or the estimates do not recompute')
    return rec


def verify_prior(root: Path, c: dict, eid: str, stage: str, crel: str = CONTRACT) -> None:
    """Every stage before ``stage`` re-checked by ``verify_stage`` (Codex review of fed257e, M1): a stage never builds
    on a record that does not recompute, also when the runner resumes or skips a committed stage."""
    for s in STAGES[:STAGES.index(stage)]:
        verify_stage(root, c, eid, s, crel)


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, _, eid = load_contract(getattr(args, 'contract', None), root)
    crel = contract_path(getattr(args, 'contract', None), root).relative_to(root).as_posix()
    stage = args.stage
    verify_prior(root, c, eid, stage, crel)
    rec = verify_stage(root, c, eid, stage, crel, committed_only=False)
    return {'stage': stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare, 'suites': suites_stage, 'recert': recert_stage,
               'arena-main': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='main'),
               'arena-aux': lambda a, root=ROOT, log=print: arena_stage(a, root, log, arena='aux'),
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
