"""BIGNET-DIAG-1: why did the B4 self-play training not turn into strength? An offline measurement on the B4 data.

Contract draft: ``docs/h7r/v9/BIGNET-DIAG-1-draft.md`` (v2.1; every section 9 decision approved 2026-12-28). Nothing
here plays a self-play game or an arena, or changes a champion. Every reading is a development reading.

    prepare  contract, sources, seeds, memory; the BIGNET-B4-1 records verified records-only by their tool, the B4 raw
             files (self-play journals, split rows, value cache, replay keep list, V and PV) against the SHA-256 the
             records give, the champion files, the BIGNET-B2-1 g0 record (G0_PASS), the Rapfi identity of
             R2-S400-VT-MEASURE-1 (= R2-D4); sets P (3,167 policy val visits rows), E (5,781 value val outcome rows,
             213 games) and P12 rebuilt and counted; the Q scale and sign checks; an empty runs folder; a smoke test
             (S1200 on 8 positions with 8 workers, 2 Rapfi move branches, 2 position branches; never data)
    train    VW, VG, VL, VQ (value candidates: the B4 train-v recipe with one change each, selection val = the B4
             originals) and PT (policy: the B4 train-pv recipe on the visits rows only, 294 steps)
    search   champion B (N3 + B1 b) S1200 on fast5 (``tb_v3_bignet.make_agent``, k 24) once on every P12 position,
             each position on a fresh agent (E4-v2 cooldown empty), seeds ``derive_seed(game_seed, colour)``; then the
             first 20 positions again in a fresh pool must give the same records (else STOP_RUNTIME)
    rapfi    the prior top-1 moves of H3, N3, PV, PT on P (``RootPolicy`` on the CPU, one thread, as the engine), the
             S400 / S1200 target top-1 and final moves; every distinct (position, move) branch of a comparison and
             every E position branch played by a fresh Rapfi (R2-D4 rules), resumable journals
    judge    network values on E (D4 average, ``ValueLeaf``), the statistics and the readings of draft section 5,
             descriptive metrics

Move definitions (draft 4.2): prior top-1 = the masked-softmax ``RootPolicy`` output's best legal move, ties by (row,
col); target top-1 = the most visited root child after the proven losses are removed
(``h7c_targets.visit_distribution``), ties by (Q larger, row, col); final move = the move the engine plays.
A point estimate (P3 / P4) is the resolved mean delta (unresolved branches out; more than 5 % of them already makes
the reading UNRESOLVED).

    python scripts/bignet_diag.py write-contract      # after the code review; approvals all false
    bash scripts/bignet_diag_run.sh                   # the user's runner on the desktop, after approval
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bignet_b2 as b2  # noqa: E402  (imported only: a finished contract's source)
import bignet_b4 as b4  # noqa: E402  (imported only: a finished contract's source)
import h7r_p1 as p1  # noqa: E402
from h7r_p1 import Guard, committed, file_sha256, require  # noqa: E402
from hybrid import bignet_diag_seeds as seeds  # noqa: E402

FORMAT = 'v9-bignet-diag-contract-v1'
CONTRACT_ID = 'BIGNET-DIAG-1'
D = 'docs/h7r/v9/BIGNET-DIAG-1'
CONTRACT = f'{D}/bignet-diag-contract.json'
DRAFT = 'docs/h7r/v9/BIGNET-DIAG-1-draft.md'
TASK = 'docs/agents/tasks/T-024-bignet-diag.md'
RUNS = 'runs/h7r/BIGNET-DIAG-1'

DEVICE = 'cuda'
DEVICES = (DEVICE,)                       # tests add 'cpu'
WORKERS = 8
RAPFI_WORKERS = 8
CYCLE = b4.CYCLE
MODEL_KEYS = b2.MODEL_KEYS
B4_RECORDS = ('selfplay', 'labels', 'split', 'train-v', 'train-pv', 'judge')
B4_RESULT = 'docs/h7r/v9/BIGNET-B4-1-result.md'
B2_G0 = f'{b2.D}/g0.json'
VT_CONTRACT = 'docs/h7r/r2/R2-S400-VT-MEASURE-1/vt-measure-contract.json'
H6_REPORT = 'docs/h6/h6_1_report_v3.json'
VALUE_CONFIG = b4.VALUE_CONFIG
POLICY_CONFIG = b4.POLICY_CONFIG
SET_P_ROWS = 3167
SET_E_ROWS = 5781
SET_PROOF_ROWS = 1095
SET_VAL_GAMES = 213                       # the value val games of the split record (outcome and proof rows together)
P12_MIN = 1600
RUNTIME = 'fast5'
FACTOR = 24
REPRODUCE = 20
SMOKE = {'positions': 8, 'move_branches': 2, 'position_branches': 2}
W_PROOF = 0.3
LAMBDA = 0.25
MIXES = (0.25, 0.5)                       # informational z / Q mixes (weight of Q)
LAST_N = 12
PT_STEPS = 294
VALUE_CANDIDATES = ('vw', 'vg', 'vl', 'vq')
CANDIDATES = (*VALUE_CANDIDATES, 'pt')
VALUE_MODELS = ('b1b', 'v', *VALUE_CANDIDATES)
POLICY_MODELS = ('h3', 'n3', 'pv', 'pt')
STATS = {'samples': seeds.BOOTSTRAP_SAMPLES, 'seed': seeds.BOOTSTRAP_SEED, 'level': 0.95, 'min_observations': 100,
         'min_games': 30, 'max_unresolved_share': '1/20', 'method': 'percentile (2.5 / 97.5)',
         'unit': 'source game (B4 validation run)', 'games': 'the games with a row in the reading\'s denominator'}
MOVE_CHOICES = ('h3_prior', 'n3_prior', 'pv_prior', 'pt_prior', 's400_target', 's400_final', 's1200_target',
                's1200_final')
COMPARISONS = {     # name -> (a, b, set): delta = score(a) - score(b) where the two moves differ
    'P1': ('s400_target', 'n3_prior', 'P'),
    'P2': ('s1200_target', 's400_target', 'P12'),
    'P2_final': ('s1200_final', 's400_final', 'P12'),
    'P2_s1200_n3': ('s1200_target', 'n3_prior', 'P12'),
    'P3_n3_h3': ('n3_prior', 'h3_prior', 'P'),
    'P3_pv_n3': ('pv_prior', 'n3_prior', 'P'),
    'P4_pt_n3': ('pt_prior', 'n3_prior', 'P'),
    'P4_pt_pv': ('pt_prior', 'pv_prior', 'P'),
}
MEM_MIN_KIB = b4.MEM_MIN_KIB
STALL_SECONDS = b4.STALL_SECONDS
EXIT_MEMORY = b4.EXIT_MEMORY
EXIT_STALL = b4.EXIT_STALL
SEARCH_KEYS = ('route', 'engine_move', 'visits', 'proven_loss', 'tree_budget', 'tree_move', 'prior_top', 'e4')

STAGES = ('prepare', 'train', 'search', 'rapfi', 'judge')
APPROVALS = ('prepare', 'run')
APPROVAL = {'prepare': 'prepare', **{s: 'run' for s in STAGES[1:]}}
PASSED = {'prepare': ('PASS',), 'train': ('DONE',), 'search': ('DONE',), 'rapfi': ('DONE',), 'judge': ('DONE',)}
VERDICTS = {
    'prepare': ('PASS', 'STOP_RUNTIME'),
    'train': ('DONE', 'STOP_SPLIT', 'STOP_RUNTIME'),
    'search': ('DONE', 'STOP_RUNTIME', 'STOP_ILLEGAL'),
    'rapfi': ('DONE', 'STOP_RUNTIME'),
    'judge': ('DONE', 'STOP_RUNTIME'),
}
SOURCES = (
    'scripts/bignet_diag.py',
    'src/hybrid/bignet_diag_seeds.py',
    'scripts/bignet_b4.py',
    'src/analysis/tb_v3_bignet_b4.py',
    'src/hybrid/bignet_b4_seeds.py',
    'scripts/bignet_b2.py',
    'src/analysis/tb_v3_bignet.py',
    'scripts/learn_scale.py',
    'scripts/h7c_selfplay.py',
    'scripts/h7c_labels.py',
    'scripts/build_h6_labels.py',
    'scripts/h7c_train_value.py',
    'scripts/h7c_train_policy.py',
    'scripts/h7c_retarget.py',
    'scripts/h7c_adjudicate.py',
    'scripts/h7r_vt_measure.py',
    'scripts/h7r_d4.py',
    'scripts/h7r_p1.py',
    'scripts/run_mcts_v8_benchmark.py',
    'src/analysis/tb_v3_net.py',
    'src/hybrid/h3_train.py',
    'src/hybrid/h4_policy.py',
    'src/hybrid/h6_labels.py',
    'src/hybrid/h6_value_cache.py',
    'src/hybrid/h6_value_leaf.py',
    'src/hybrid/h6_value_train.py',
    'src/hybrid/h7c_targets.py',
    'src/hybrid/h7c_train.py',
    'src/hybrid/h7r_p1_train.py',
    'src/hybrid/h7r_d4.py',
    'src/hybrid/h7r_r2.py',
    'src/hybrid/h7r_evidence.py',
    'src/hybrid/h7r_eval.py',
    'src/hybrid/progress.py',
    'src/model/network.py',
    'src/model/symmetry.py',
)
KEYS = {'format', 'contract_id', 'status', 'approved', 'purpose', 'draft', 'basis', 'models', 'sets', 'candidates',
        'search', 'rapfi', 'stats', 'rules', 'seeds', 'stability', 'stages', 'output', 'sources', 'scope'}

as_json = b2.as_json
read_json = b2.read_json
read_jsonl_gz = b2.read_jsonl_gz
digest = b4.digest
write_json_atomic = b4.write_json_atomic
MemoryShort = b4.MemoryShort
WorkerStall = b4.WorkerStall


# --- small helpers ---------------------------------------------------------------------------------------------------
def log_field(args, stage: str) -> dict:
    name = getattr(args, 'log_name', None)
    if name is None:
        return {}
    require(re.fullmatch(rf'{re.escape(stage)}-[A-Za-z0-9]+\.log', name) is not None, f'--log-name {name!r}')
    return {'log_name': name}


def contract_path(path=None, root=ROOT) -> Path:
    return Path(path) if path else Path(root) / CONTRACT


def record_path(stage: str) -> str:
    return f'{D}/{stage}.json'


def record_format(stage: str) -> str:
    return f'v9-bignet-diag-{stage}-v1'


def stamp(sha: str, eid: str, git: dict) -> dict:
    return {'contract_id': CONTRACT_ID, 'experiment_sha256': eid, 'contract_file_sha256': sha, 'git': git}


def runs_dir(root: Path, *parts: str) -> Path:
    return Path(root).joinpath(RUNS, *parts)


def rel_of(root: Path, path: Path) -> str:
    return Path(path).relative_to(Path(root)).as_posix()


def is_stop(verdict) -> bool:
    return str(verdict or '').startswith('STOP')


def committed_record(root: Path, stage: str, eid: str) -> dict:
    rel = record_path(stage)
    path = Path(root) / rel
    require(path.is_file() and committed(path, root), f'{rel}: the {stage} record is not committed')
    rec = json.loads(path.read_text(encoding='utf-8'))
    require(rec.get('experiment_sha256') == eid, f'{rel}: the {stage} record is of another experiment')
    return rec


def key_of(game_index: int, ply: int) -> str:
    return f'{int(game_index)}:{int(ply)}'


def jsonl_gz_write(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    os.replace(tmp, path)
    return file_sha256(path)


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def keyed(rows: list[dict], what: str, field: str = 'key') -> dict:
    """``field`` -> row; a key twice is refused (a journal row is never silently replaced)."""
    out: dict = {}
    for r in rows:
        require(r[field] not in out, f'{what}: {r[field]} twice')
        out[r[field]] = r
    return out


# --- move choices, Q, distributions (draft 3.2, 4.2) -----------------------------------------------------------------
def _mv(m) -> tuple[int, int]:
    return int(m[0]), int(m[1])


def prior_top(probs: dict) -> list[int] | None:
    """The best move of a masked-softmax policy (``RootPolicy``): the largest probability, ties by (row, col)."""
    if not probs:
        return None
    (r, c), _ = min(probs.items(), key=lambda kv: (-float(kv[1]), int(kv[0][0]), int(kv[0][1])))
    return [int(r), int(c)]


def target_top(visits: list, losses: list) -> list[int] | None:
    """The most visited root child without the proven losses (the policy target's argmax), ties by (Q larger, row,
    col); None when no visited child is left (``visit_distribution`` is None)."""
    excluded = {_mv(m) for m in losses or []}
    kept = [(int(n), float(q), int(r), int(c)) for r, c, n, q in visits or [] if n > 0 and (int(r), int(c)) not in
            excluded]
    if not kept:
        return None
    n, q, r, c = min(kept, key=lambda x: (-x[0], -x[1], x[2], x[3]))
    return [r, c]


def top_moves(visits: list, losses: list, k: int) -> list[list[int]]:
    """The first ``k`` moves of ``target_top``'s order."""
    excluded = {_mv(m) for m in losses or []}
    kept = sorted(((int(n), float(q), int(r), int(c)) for r, c, n, q in visits or [] if n > 0
                   and (int(r), int(c)) not in excluded), key=lambda x: (-x[0], -x[1], x[2], x[3]))
    return [[r, c] for _, _, r, c in kept[:k]]


def q_root(visits: list) -> float | None:
    """Sum N_a Q_a / sum N_a over the visited root children, in [-1, 1], side to move (None off the tree)."""
    total = sum(int(v[2]) for v in visits or [] if v[2] > 0)
    if total <= 0:
        return None
    return sum(int(v[2]) * float(v[3]) for v in visits if v[2] > 0) / total


def score(v: float) -> float:
    """[-1, 1] -> the score scale [0, 1] (``h7r_vt_measure.root_value``'s scale)."""
    return (float(v) + 1.0) / 2.0


# --- contract --------------------------------------------------------------------------------------------------------
def b4_record(root: Path, stage: str) -> dict:
    return read_json(root, f'{b4.D}/{stage}.json')


def model_entries(root: Path) -> dict:
    """Champion B (the BIGNET-B2-1 pair), H3 (``tb_v3.MODELS``), PV and V (the B4 train records)."""
    from analysis import tb_v3

    root = Path(root)
    champ = b2.model_pairs(root)['big']
    tv, tp = b4_record(root, 'train-v'), b4_record(root, 'train-pv')
    require(tv.get('verdict') == 'CANDIDATE' and tp.get('verdict') == 'CANDIDATE', 'B4: V or PV has no candidate')
    return {'champion': champ,
            'h3': {'policy': b2.PATHS['h3'], 'identity': {k: tb_v3.MODELS[k] for k in b2.POLICY_KEYS}},
            'pv': {'policy': tp['candidate']['checkpoint'],
                   'identity': {'policy_checkpoint_sha256': tp['candidate']['checkpoint_sha256'],
                                'policy_metadata_sha256': tp['candidate']['metadata_sha256']}},
            'v': {'value': tv['candidate']['checkpoint'],
                  'identity': {'value_checkpoint_sha256': tv['candidate']['checkpoint_sha256'],
                               'value_metadata_sha256': tv['candidate']['metadata_sha256']}}}


def rapfi_entry(root: Path) -> dict:
    """R2-S400-VT-MEASURE-1's Rapfi program, identity and INVALID policy (the R2-D4 values)."""
    c = read_json(root, VT_CONTRACT)
    return {'program': c['rapfi_program'], 'identity': c['rapfi_identity'], 'invalid_policy': c['invalid_policy'],
            'source': VT_CONTRACT}


def contract_body(root=ROOT) -> dict:
    from analysis import tb_v3_bignet as bn

    root = Path(root)
    basis = {**{f'b4_{s}': f'{b4.D}/{s}.json' for s in B4_RECORDS}, 'b4_contract': b4.CONTRACT, 'b4_draft': b4.DRAFT,
             'b4_result': B4_RESULT, 'b2_g0': B2_G0, 'b2_contract': b2.CONTRACT, 'vt_contract': VT_CONTRACT,
             'h6_report': H6_REPORT, 'value_config': VALUE_CONFIG, 'policy_config': POLICY_CONFIG}
    return {
        'format': FORMAT,
        'contract_id': CONTRACT_ID,
        'status': 'fixed',
        'approved': {s: False for s in APPROVALS},
        'purpose': 'Offline diagnosis of the BIGNET-B4-1 self-play training on its validation run: are the S400 / '
                   'S1200 targets better moves (Rapfi branches), does the move metric see the known cases, and do '
                   'value recipes with one change each (VW, VG, VL, VQ) or a visits-only policy (PT) come closer to '
                   'independent results. Measurement only: no self-play, no arena, no champion change',
        'draft': {'path': DRAFT, 'sha256': file_sha256(root / DRAFT), 'task': TASK,
                  'approval': 'user 2026-12-28 04:25 KST: all seven section 9 decisions as recommended (P12 sample)'},
        'basis': {k: {'path': p, 'sha256': file_sha256(root / p)} for k, p in basis.items()},
        'models': model_entries(root),
        'sets': {'source': 'BIGNET-B4-1 validation run 8842 (300 games): the split stage outputs and the journal',
                 'P': {'rows': SET_P_ROWS, 'rule': 'policy rows, split val, unmasked, kind visits'},
                 'E': {'rows': SET_E_ROWS, 'proof_rows': SET_PROOF_ROWS, 'val_games': SET_VAL_GAMES,
                       'rule': 'value rows, split val, unmasked, label_kind outcome; the outcome and proof rows '
                               'together cover the split record\'s 213 val games (E\'s own game count recorded)'},
                 'P12': {'seed': seeds.P12_SEED, 'min_positions': P12_MIN,
                         'rule': 'the games of P sorted by game index, random.Random(seed).shuffle, whole games '
                                 'added until at least min_positions P positions'}},
        'candidates': {
            'common_value': 'h7c_train.train_value, configs/h7c/c1_value.json (B1 b warm start, trunk frozen, '
                            '669 steps, D4, replay H6 v3 50:50 with the B4 keep list, guard 1.05); selection val = '
                            'the B4 cycle val and replay val unchanged; union_masking must drop 0 rows (STOP_SPLIT)',
            'vw': {'w_proof': W_PROOF, 'w_outcome': '(W_B4 - w_proof * N_proof) / N_outcome over the B4 cycle train'},
            'vg': {'rule': 'each outcome row of game g: (W_out / G_out) / n_g (G_out: games with an outcome row); '
                           'proof weights unchanged'},
            'vl': {'last_n': LAST_N, 'rule': 'the B4 training games relabelled with build_h6_labels._proofs_chunk '
                                             '(prove_losses, last_n 12, LOSS_BUDGET) and h6_labels.game_rows; the B4 '
                                             'probe masks carried over; val rows unchanged'},
            'vq': {'lambda': LAMBDA, 'rule': 'tree outcome rows of the cycle train: (1 - lambda) z + lambda Q_root, '
                                             'Q_root = sum N Q / sum N in [-1, 1]; set in memory'},
            'pt': {'steps': PT_STEPS, 'rule': 'h7r_p1_train.train_policy, configs/h7c/c1_policy.json, train-pv '
                                              'settings; train and selection val visits rows only; epochs = steps / '
                                              'ceil(train rows / batch)'}},
        'search': {'factory': 'analysis.tb_v3_bignet.make_agent', 'runtime': RUNTIME, 'factor': FACTOR,
                   'budget': bn.budget(FACTOR), 'workers': WORKERS, 'device': DEVICE,
                   'agent': 'one fresh agent per position (E4-v2 cooldown empty), seed derive_seed(game_seed, colour)',
                   'g0_passed': 'the BIGNET-B2-1 g0 record (G0_PASS)', 'reproduce': REPRODUCE,
                   'exclusions': 'a position whose S1200 route is not tree, or whose visit distribution is empty, '
                                 'leaves the target denominators and is counted'},
        'rapfi': {**rapfi_entry(root), 'workers': RAPFI_WORKERS,
                  'move_branch': 'position and fixed move; scored for the side of the fixed move',
                  'position_branch': 'each E position without a fixed move (h7r_vt_measure.play_position); r for '
                                     'the side to move',
                  'choices': list(MOVE_CHOICES), 'comparisons': {k: list(v) for k, v in COMPARISONS.items()}},
        'stats': dict(STATS),
        'rules': {
            'move': 'per comparison: selection_stats over the positions where the two moves differ (unresolved '
                    'branches at both bounds); BETTER when the lower bound\'s 2.5 percentile > 0, WORSE when the '
                    'upper bound\'s 97.5 percentile < 0, else UNCLEAR; fewer than 100 differing positions or 30 '
                    'games TOO_FEW; more than 5 % unresolved UNRESOLVED',
            'P1': 'VISITS_BETTER / VISITS_WORSE / VISITS_UNCLEAR',
            'P2': 'DEEPER_BETTER / DEEPER_WORSE / DEEPER_UNCLEAR (S1200 target - S400 target)',
            'P3': 'METRIC_VALID when N3 - H3 is BETTER and the PV - N3 point estimate < 0 (both readable), else '
                  'METRIC_UNPROVEN',
            'P4': 'read only after METRIC_VALID: PT_PROMISING when PT - N3 and PT - PV point estimates are both > 0 '
                  '(both readable), else PT_NOT_PROMISING',
            'value': 'd = (v_B1b - r)^2 - (v_X - r)^2 on the score scale; unresolved r at both bounds (0 and 1)',
            'V1': 'per candidate CLOSER / FARTHER / UNCLEAR (TOO_FEW, UNRESOLVED); VALUE_PROMISING when CLOSER and '
                  'its E MSE against z is not above B1 b\'s',
            'V1_check': 'V CLOSER: the Rapfi value metric over-predicts strength; a promising candidate needs a '
                        'development arena first',
            'V2': 'informational: S400 Q, S1200 Q, z and the z / Q mixes against B1 b',
            'stops': 'STOP_RUNTIME (inputs, identity, reproduction, CUDA), STOP_ILLEGAL; a stop ends the contract'},
        'seeds': {'p12': seeds.P12_SEED, 'bootstrap': seeds.BOOTSTRAP_SEED, 'samples': seeds.BOOTSTRAP_SAMPLES,
                  'policy': seeds.POLICY, 'training': 'the B4 config seeds (20261025 value, 20261024 policy)'},
        'stability': {'memory_floor_kib': MEM_MIN_KIB, 'stall_seconds': STALL_SECONDS,
                      'exit_codes': {'memory': EXIT_MEMORY, 'stall_or_broken_pool': EXIT_STALL},
                      'cache_clear': 'the value leaf caches after every searched position'},
        'stages': {s: APPROVAL[s] for s in STAGES},
        'output': {'records': f'{D}/<stage>.json', 'runs': RUNS},
        'sources': [{'path': rel, 'sha256': file_sha256(root / rel)} for rel in SOURCES],
        'scope': 'development measurement only: never canonical, no champion change, no promotion; the web, '
                 'benchmarks and analysis.canonical unchanged; RenjuNet-derived data and models stay under data/ and '
                 'runs/',
    }


def load_contract(path=None, root=ROOT, stage=None) -> tuple[dict, str, str]:
    """The committed contract: every field except the approval flags equals ``contract_body``."""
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
    require([r.get('path') for r in c['sources']] == list(SOURCES), f'{path}: the source list is not {list(SOURCES)}')
    changed = [r['path'] for r, w in zip(c['sources'], want['sources']) if r.get('sha256') != w['sha256']]
    require(not changed, f'checkout differs from pinned sources: {changed}')

    def body(x):
        x = as_json(x)
        x.pop('approved')
        return x
    got, exp = body(c), body(want)
    diff = sorted(k for k in KEYS if got.get(k) != exp.get(k))
    require(not diff, f'{path}: the contract differs from this checkout in {diff}')
    require(committed(path, root), f'{path}: not committed')
    if stage is not None:
        require(a[APPROVAL[stage]] is True, f'{path}: {APPROVAL[stage]} (stage {stage}) is not approved')
    return c, file_sha256(path), p1.experiment_sha256(c)


def check_previous(root: Path, stage: str, eid: str) -> None:
    for s in STAGES[:STAGES.index(stage)]:
        rec = committed_record(root, s, eid)
        require(rec.get('verdict') in PASSED[s], f'{s} recorded {rec.get("verdict")}: the experiment stopped there')


def begin(args, root: Path, stage: str) -> tuple[dict, str, str]:
    c, sha, eid = load_contract(getattr(args, 'contract', None), root, stage)
    out = Path(root) / record_path(stage)
    require(not out.exists(), f'{out} exists: never overwritten')
    check_previous(root, stage, eid)
    verify_prior(root, c, eid, stage, files=True)
    return c, sha, eid


def check_device(args) -> str:
    device = getattr(args, 'device', DEVICE)
    require(device in DEVICES, f'{device}: the stages run on {DEVICE}')
    if device == 'cuda':
        import h7r_budget as hb
        import torch

        require(torch.cuda.is_available(), 'CUDA is not available')
        hb.no_cublas()
    return device


def preflight(args) -> dict:
    return b4.memory_preflight(getattr(args, 'memory_floor_kib', None))


def guard(root: Path, args, c: dict, extra=()) -> Guard:
    files = [DRAFT, *[r['path'] for r in c['basis'].values()], *extra]
    return Guard(root, contract_path(getattr(args, 'contract', None), root), c, files)


def publish(root: Path, stage: str, rec: dict, log) -> dict:
    p1.publish(Path(root) / record_path(stage), rec)
    log(f"[bignet-diag] {stage} {rec['verdict']}" + (f": {rec.get('reason')}" if rec.get('reason') else ''),
        flush=True)
    return rec


# --- inputs ----------------------------------------------------------------------------------------------------------
def b4_files(root: Path) -> dict:
    """The B4 raw files this contract reads, each with the SHA-256 its committed B4 record gives."""
    sp, sl, tv, tp = (b4_record(root, s) for s in ('selfplay', 'split', 'train-v', 'train-pv'))
    return {
        'validation_journal': (sp['runs']['validation']['jsonl'], sp['runs']['validation']['jsonl_sha256']),
        'train_journal': (sp['runs']['train']['jsonl'], sp['runs']['train']['jsonl_sha256']),
        'value_rows': (sl['value']['rows'], sl['value']['rows_sha256']),
        'policy_rows': (sl['policy']['rows'], sl['policy']['rows_sha256']),
        'value_cache_manifest': (f"{sl['cache']['dir']}/manifest.json", sl['cache']['manifest_sha256']),
        'replay_keep': (sl['replay']['keep']['path'], sl['replay']['keep']['sha256']),
        'v_checkpoint': (tv['candidate']['checkpoint'], tv['candidate']['checkpoint_sha256']),
        'pv_checkpoint': (tp['candidate']['checkpoint'], tp['candidate']['checkpoint_sha256']),
    }


def check_b4_files(root: Path) -> dict:
    out = {}
    for name, (rel, sha) in b4_files(root).items():
        path = Path(root) / rel
        require(path.is_file() and file_sha256(path) == sha, f'{rel}: missing or not the file the B4 record gives')
        out[name] = {'path': rel, 'sha256': sha}
    return out


def check_models(root: Path, c: dict) -> dict:
    """Champion B through the B2 factory's own checks; H3, PV, V by their file SHA-256."""
    from analysis import tb_v3_bignet as bn

    m = c['models']
    ch = m['champion']
    got = bn.model_identity(str(root / ch['policy']), str(root / ch['value']))
    require(got == ch['identity'], 'champion B: the files differ from the contract')
    for name, kind in (('h3', 'policy'), ('pv', 'policy')):
        p = root / m[name]['policy']
        require(file_sha256(p) == m[name]['identity']['policy_checkpoint_sha256']
                and file_sha256(p.with_suffix('.json')) == m[name]['identity']['policy_metadata_sha256'],
                f'{name}: not the contract\'s policy files')
    v = root / m['v']['value']
    require(file_sha256(v) == m['v']['identity']['value_checkpoint_sha256']
            and file_sha256(v.with_name('best.json')) == m['v']['identity']['value_metadata_sha256'],
            'V: not the contract\'s value files')
    return {'champion_model_hash': bn.model_hash(ch['identity'])}


def g0_passed(root: Path, c: dict) -> bool:
    """BIGNET-B2-1 g0 (G0_PASS), the file whose SHA-256 the contract pins."""
    b = c['basis']['b2_g0']
    require(file_sha256(Path(root) / b['path']) == b['sha256'], 'the B2 g0 record changed')
    rec = read_json(root, b['path'])
    require(rec.get('verdict') == 'G0_PASS', f"BIGNET-B2-1 g0 recorded {rec.get('verdict')}")
    return True


def rapfi_spec(c: dict, rapfi_dir, root=ROOT) -> dict:
    import h7c_adjudicate as ad

    spec = ad.engine_spec(Path(root) / c['rapfi']['program'], rapfi_dir)
    require(spec['identity'] == c['rapfi']['identity'], 'the Rapfi identity differs from the R2-D4 contract')
    return spec


# --- sets P, E, P12 (draft 2) ----------------------------------------------------------------------------------------
def game_index_of(game_id: str) -> int:
    return int(str(game_id).split(':')[3])


def policy_set(rows: list[dict]) -> list[dict]:
    out = [r for r in rows if r['split'] == 'val' and not r['mask'] and r['kind'] == 'visits']
    return sorted(out, key=lambda r: (game_index_of(r['game_id']), r['ply']))


def value_set(rows: list[dict], kind: str = 'outcome') -> list[dict]:
    """Value val rows, unmasked: ``kind`` 'outcome' (set E) or 'proof' (the proof rows, descriptive)."""
    def pick(r):
        return r['label_kind'] == 'outcome' if kind == 'outcome' else r['label_kind'].startswith('proof_')
    out = [r for r in rows if r['split'] == 'val' and not r['value_mask'] and pick(r)]
    return sorted(out, key=lambda r: (game_index_of(r['game_id']), r['ply']))


def join_ply(row: dict, games: dict) -> dict:
    """The validation game's record of this position (moves, seeds, colour, route, visits, proven losses)."""
    gi = game_index_of(row['game_id'])
    g = games.get(gi)
    require(g is not None, f"{row['game_id']}: no such validation game")
    ply = int(row['ply'])
    require([list(m) for m in g['moves'][:ply]] == [list(m) for m in row['moves']],
            f"{row['game_id']} ply {ply}: the row's moves are not the game's")
    plies = {p['ply']: p for p in g['plies']}
    p = plies.get(ply)
    require(p is not None, f"{row['game_id']} ply {ply}: no engine record")
    return {'key': key_of(gi, ply), 'game_index': gi, 'game_id': row['game_id'], 'ply': ply, 'moves': row['moves'],
            'game_seed': g['game_seed'], 'color': p['color'], 'route': p['route'], 'engine_move': p['engine_move'],
            'visits': p['visits'], 'proven_loss': p['proven_loss']}


def build_p(policy_rows: list[dict], games: dict) -> list[dict]:
    from hybrid import h7c_targets as targets

    out = []
    for r in policy_set(policy_rows):
        j = join_ply(r, games)
        require(j['route'] == 'tree' and [list(v) for v in r['raw_visits']] == [list(v) for v in j['visits']],
                f"{j['key']}: the policy row's visits are not the journal's")
        dist = targets.visit_distribution(j['visits'], j['proven_loss'])
        require(dist is not None and [list(x) for x in dist] == [list(x) for x in r['target']],
                f"{j['key']}: the policy target is not visit_distribution(visits, proven losses)")
        out.append(j)
    return out


def build_e(value_rows: list[dict], games: dict, kind: str = 'outcome') -> list[dict]:
    out = []
    for r in value_set(value_rows, kind):
        j = join_ply(r, games)
        require(r['value_target'] in (-1, 0, 1), f"{j['key']}: value target {r['value_target']!r}")
        out.append({**j, 'z': int(r['value_target']), 'weight': float(r['weight']), 'label_kind': r['label_kind'],
                    'side': r['side_to_move']})
    return out


def p12(p_rows: list[dict], seed: int = seeds.P12_SEED, minimum: int = P12_MIN) -> dict:
    """Whole games of P in a seeded order until at least ``minimum`` positions (draft 2)."""
    per: dict = {}
    for r in p_rows:
        per.setdefault(r['game_index'], []).append(r)
    order = sorted(per)
    Random(seed).shuffle(order)
    chosen, n = [], 0
    for gi in order:
        if n >= minimum:
            break
        chosen.append(gi)
        n += len(per[gi])
    require(n >= minimum, f'P has only {n} positions, fewer than {minimum}')
    keep = set(chosen)
    rows = sorted((r for r in p_rows if r['game_index'] in keep), key=lambda r: (r['game_index'], r['ply']))
    return {'games': chosen, 'rows': rows}


def load_games(path: Path) -> dict:
    return {g['game_index']: g for g in read_jsonl(path)}


def build_sets(root: Path, files: dict | None = None) -> dict:
    """P, E, the value val proof rows and P12 from the B4 raw files (their SHA-256 checked first)."""
    root = Path(root)
    files = files or check_b4_files(root)
    games = load_games(root / files['validation_journal']['path'])
    vrows = read_jsonl_gz(root / files['value_rows']['path'])
    prows = read_jsonl_gz(root / files['policy_rows']['path'])
    P = build_p(prows, games)
    E = build_e(vrows, games)
    proof = build_e(vrows, games, 'proof')
    sample = p12(P)
    return {'P': P, 'E': E, 'proof': proof, 'P12': sample['rows'], 'P12_games': sample['games']}


def set_counts(sets: dict) -> dict:
    return {'P': len(sets['P']), 'E': len(sets['E']), 'E_games': len({r['game_index'] for r in sets['E']}),
            'val_games': len({r['game_index'] for r in sets['E'] + sets['proof']}),
            'proof': len(sets['proof']), 'P12': len(sets['P12']), 'P12_games': len(sets['P12_games']),
            'P12_games_order_sha256': digest(sets['P12_games']),
            'P_sha256': digest([r['key'] for r in sets['P']]), 'E_sha256': digest([r['key'] for r in sets['E']])}


def check_set_counts(counts: dict) -> None:
    require(counts['P'] == SET_P_ROWS, f"set P has {counts['P']} rows, the split record {SET_P_ROWS}")
    require(counts['E'] == SET_E_ROWS and counts['proof'] == SET_PROOF_ROWS,
            f"set E has {counts['E']} outcome / {counts['proof']} proof rows, the split record {SET_E_ROWS} / "
            f"{SET_PROOF_ROWS}")
    require(counts['val_games'] == SET_VAL_GAMES and 0 < counts['E_games'] <= SET_VAL_GAMES,
            f"the value val rows cover {counts['val_games']} games (E {counts['E_games']}), the split record "
            f"{SET_VAL_GAMES}")
    require(counts['P12'] >= P12_MIN, f"P12 has {counts['P12']} positions")


# --- training inputs (draft 3.2) -------------------------------------------------------------------------------------
def kind_counts(data: dict) -> dict:
    from hybrid.h6_value_cache import KIND_OUTCOME, KIND_PROOF

    w = data['weight'].double()
    out = {}
    for name, code in (('outcome', KIND_OUTCOME), ('proof', KIND_PROOF)):
        inside = data['kind'] == code
        out[name] = {'rows': int(inside.sum()), 'weight_sum': float(w[inside].sum())}
    out['weight_sum'] = float(w.sum())
    return out


def vw_weights(data: dict, w_proof: float = W_PROOF):
    """VW: proof rows ``w_proof``, outcome rows share the rest of the B4 weight sum equally (sum kept)."""
    import torch

    from hybrid.h6_value_cache import KIND_OUTCOME, KIND_PROOF

    k = kind_counts(data)
    n_out, n_proof = k['outcome']['rows'], k['proof']['rows']
    require(n_out > 0, 'no outcome rows')
    w_out = (k['weight_sum'] - w_proof * n_proof) / n_out
    require(w_out > 0, f'VW: the outcome weight {w_out} is not positive')
    weight = torch.where(data['kind'] == KIND_PROOF, torch.tensor(float(w_proof)),
                         torch.where(data['kind'] == KIND_OUTCOME, torch.tensor(float(w_out)),
                                     data['weight'].float())).to(torch.float32)
    return weight, {'w_proof': w_proof, 'w_outcome': w_out, 'before': k}


def vg_weights(data: dict):
    """VG: each game with an outcome row gets an equal share of the outcome weight sum, spread over its outcome rows;
    proof weights unchanged."""
    import torch

    from hybrid.h6_value_cache import KIND_OUTCOME

    out_mask = data['kind'] == KIND_OUTCOME
    w_out = float(data['weight'][out_mask].double().sum())
    games = data['game'][out_mask].tolist()
    per: dict = {}
    for g in games:
        per[g] = per.get(g, 0) + 1
    require(per, 'no outcome rows')
    share = w_out / len(per)
    weight = data['weight'].clone().to(torch.float32)
    idx = out_mask.nonzero().flatten().tolist()
    for i, g in zip(idx, games):
        weight[i] = share / per[g]
    return weight, {'outcome_weight_sum': w_out, 'games_with_outcome': len(per), 'per_game': share,
                    'rows_per_game': {'min': min(per.values()), 'max': max(per.values())}}


def train_q_map(path: Path) -> dict:
    """(game index, ply) -> Q_root of every tree ply of the B4 training journal."""
    out = {}
    with Path(path).open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            g = json.loads(line)
            for p in g['plies']:
                if p['route'] == 'tree':
                    q = q_root(p['visits'])
                    if q is not None:
                        out[(g['game_index'], p['ply'])] = q
    return out


def vq_targets(data: dict, game_ids: list, qmap: dict, lam: float = LAMBDA):
    """VQ: tree outcome rows of the cycle train -> (1 - lam) z + lam Q_root; the rest unchanged. Also the scale and
    sign checks (Q in [-1, 1]; corr(Q, z) > 0 for black and for white to move)."""
    import torch

    from hybrid.h6_value_cache import KIND_OUTCOME

    value = data['value'].clone().to(torch.float32)
    pairs = {'black': [], 'white': []}
    changed = 0
    for i in range(value.shape[0]):
        if int(data['kind'][i]) != KIND_OUTCOME:
            continue
        gi = game_index_of(game_ids[int(data['game'][i])])
        ply = int(data['ply'][i])
        q = qmap.get((gi, ply))
        if q is None:
            continue
        require(-1.0 <= q <= 1.0, f'{gi}:{ply}: Q_root {q} outside [-1, 1]')
        z = float(data['value'][i])
        pairs['black' if ply % 2 == 0 else 'white'].append((q, z))
        value[i] = (1.0 - lam) * z + lam * q
        changed += 1
    stats = {}
    for side, xs in pairs.items():
        require(len(xs) >= 2, f'VQ: fewer than two {side} tree rows')
        stats[side] = moments(xs)
        require(stats[side]['corr'] is not None and stats[side]['corr'] > 0,
                f"VQ: corr(Q_root, z) for {side} to move is {stats[side]['corr']} (sign check)")
    return value, {'lambda': lam, 'rows_changed': changed, 'scale': '[-1, 1]', 'by_side': stats}


def moments(pairs: list) -> dict:
    n = len(pairs)
    mq = sum(q for q, _ in pairs) / n
    mz = sum(z for _, z in pairs) / n
    vq = sum((q - mq) ** 2 for q, _ in pairs) / n
    vz = sum((z - mz) ** 2 for _, z in pairs) / n
    cov = sum((q - mq) * (z - mz) for q, z in pairs) / n
    corr = cov / math.sqrt(vq * vz) if vq > 0 and vz > 0 else None
    return {'rows': n, 'q_mean': mq, 'q_std': math.sqrt(vq), 'z_mean': mz, 'z_std': math.sqrt(vz), 'corr': corr}


def vl_task(moves: list) -> tuple:
    """The proof task of one B4 training game under the H6 v3 rule (``build_h6_labels._proofs_task``)."""
    s = b4.LABELS_SETTINGS
    return ([list(m) for m in moves], s['from_ply'], True, s['vct1'], LAST_N)


def vl_rows(game: dict, proofs: dict, b4_rows: list[dict]) -> tuple[list[dict], dict]:
    """The relabelled rows of one training game: ``h6_labels.game_rows`` with the new proofs; the B4 rows' probe masks
    and provenance carried over; split train. Every (game, ply) of the B4 rows exactly once."""
    import build_h6_labels as h6b
    import h7c_labels as lab

    from hybrid.h6_labels import game_rows

    s = b4.LABELS_SETTINGS
    gid = lab.game_id(game)
    by_ply = {r['ply']: r for r in b4_rows}
    require(len(by_ply) == len(b4_rows) and all(r['game_id'] == gid and r['split'] == 'train' for r in b4_rows),
            f'{gid}: B4 rows')
    first = b4_rows[0]
    budget = {'vcf_node_limit': h6b.SOLVER_NODE_LIMIT, **({'vct1': h6b.VCT1_BUDGET} if s['vct1'] else {}),
              'prove_losses': h6b.LOSS_BUDGET}
    provenance = {'engine_config_hash': first.get('engine_config_hash'), 'model_hash': first.get('model_hash'),
                  'git_commit': first.get('git_commit')}
    result = {'id': gid, 'moves': game['moves'], 'winner': game['winner'], 'real_draw': game['real_draw']}
    new = game_rows(result, source=lab.SOURCE, split='train', outcome_weight=s['outcome_weight'],
                    proof_weight=s['proof_weight'], proofs=proofs, solver_class='vcf' + ('+vct1' if s['vct1'] else ''),
                    solver_budget=budget, provenance=provenance, from_ply=s['from_ply'])
    require(sorted(r.ply for r in new) == sorted(by_ply), f'{gid}: the relabelled plies are not the B4 rows\'')
    out, changes = [], {'kind_changed': 0, 'unmasked': 0, 'masked': 0, 'probe_masked': 0}
    for row in new:
        old = by_ply[row.ply]
        d = {**row.to_dict(), 'h7c_provenance': old.get('h7c_provenance')}
        require(d['canonical_hash'] == old['canonical_hash'], f'{gid} ply {row.ply}: another position')
        if 'probe_position' in (old.get('flags') or []):
            d.update(value_mask=True, weight=0.0, flags=[*d['flags'], 'probe_position'])
            changes['probe_masked'] += 1
        changes['kind_changed'] += d['label_kind'] != old['label_kind']
        changes['unmasked'] += old['value_mask'] and not d['value_mask']
        changes['masked'] += d['value_mask'] and not old['value_mask']
        out.append(d)
    return out, changes


def vl_label_counts(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        if not r['value_mask']:
            k = f"{r['label_kind']}:{r['value_target']}"
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


# --- worker side (search) --------------------------------------------------------------------------------------------
def _clear_leaves() -> None:
    from analysis import tb_v3_bignet as bn
    from hybrid.h6_value_leaf import ValueLeaf

    for model in bn._MODELS.values():
        if isinstance(model, ValueLeaf):
            model._cache.clear()


def worker_runtime(device: str) -> dict:
    from rt30 import fast5, fast6, fast7

    from analysis import tb_v3_bignet as bn

    return {'runtime': b4._W.get('runtime'), 'fast5_installed': fast5.installed(),
            'fast6_parts': list(fast6.installed_parts()), 'fast7_parts': list(fast7.installed_parts()),
            'runtime_hash': bn.runtime_hash(RUNTIME, device)}


def search_one(t: dict) -> dict:
    """One P12 position on a fresh S1200 agent (``tb_v3_bignet.make_agent``, fast5, k 24)."""
    import h7r_vt_measure as vt
    from renju import Game

    from analysis import tb_v3_bignet as bn

    game = Game()
    for m in t['moves']:
        game.play(*m)
    agent = bn.make_agent(RUNTIME, FACTOR, t['policy'], t['value'], t['seed'], t['device'], expected=t['expected'],
                          allowed_models=frozenset([t['model_hash']]), passed=frozenset(), g0_passed=t['g0_passed'])
    started = perf_counter()
    rec = vt.search(agent, game)
    info = agent.bignet
    move = rec['engine_move']
    if tuple(move) not in set(game.legal_moves()):
        raise RuntimeError(f"STOP_ILLEGAL: {t['key']}: the engine move {move} is not legal")
    return {'key': t['key'], 'identity_sha256': t['identity_sha256'], **{k: rec[k] for k in SEARCH_KEYS},
            'seconds': round(perf_counter() - started, 4),
            'agent': {k: info[k] for k in ('runtime', 'runtime_hash', 'factor', 'budget', 'model_hash')},
            'worker': worker_runtime(t['device'])}


def _search_chunk(tasks: list[dict]) -> list[dict]:
    out = []
    for t in tasks:
        try:
            out.append(search_one(t))
        finally:
            _clear_leaves()
    return out


def search_tasks(root: Path, c: dict, rows: list[dict], device: str, identity_sha: str, g0: bool) -> list[dict]:
    from run_mcts_v8_benchmark import derive_seed

    from analysis import tb_v3_bignet as bn

    ch = c['models']['champion']
    return [{'key': r['key'], 'moves': r['moves'], 'seed': derive_seed(r['game_seed'], r['color']),
             'policy': str(Path(root) / ch['policy']), 'value': str(Path(root) / ch['value']),
             'expected': dict(ch['identity']), 'model_hash': bn.model_hash(ch['identity']), 'device': device,
             'g0_passed': g0, 'identity_sha256': identity_sha} for r in rows]


def check_search_record(rec: dict, task: dict, device_hash: str | None = None) -> None:
    require(rec.get('key') == task['key'] and rec.get('identity_sha256') == task['identity_sha256'],
            f"search {task['key']}: identity")
    a = rec.get('agent') or {}
    require(a.get('runtime') == RUNTIME and a.get('factor') == FACTOR and a.get('model_hash') == task['model_hash'],
            f"search {task['key']}: not the champion S1200 fast5 agent")
    w = rec.get('worker') or {}
    require(w.get('runtime') == RUNTIME and w.get('fast5_installed') is True and not w.get('fast6_parts')
            and not w.get('fast7_parts'), f"search {task['key']}: the worker is not a pure fast5 process")
    if device_hash is not None:
        require(a.get('runtime_hash') == device_hash and w.get('runtime_hash') == device_hash,
                f"search {task['key']}: another runtime hash")
    require(isinstance(rec.get('visits'), list) and isinstance(rec.get('proven_loss'), list),
            f"search {task['key']}: fields")


def search_summary(records: list[dict]) -> dict:
    tree = [r for r in records if r['route'] == 'tree']
    empty = [r for r in tree if target_top(r['visits'], r['proven_loss']) is None]
    secs = sorted(float(r['seconds']) for r in records)
    routes: dict = {}
    for r in records:
        routes[r['route']] = routes.get(r['route'], 0) + 1
    return {'positions': len(records), 'routes': dict(sorted(routes.items())), 'tree': len(tree),
            'tree_empty_distribution': len(empty), 'target_positions': len(tree) - len(empty),
            'seconds': {'mean': sum(secs) / len(secs) if secs else None,
                        'median': secs[len(secs) // 2] if secs else None, 'max': secs[-1] if secs else None}}


def comparable(rec: dict) -> dict:
    return {k: rec[k] for k in ('key', *SEARCH_KEYS, 'agent')}


# --- rapfi side ------------------------------------------------------------------------------------------------------
def policy_priors(path: str, rows: list[dict]) -> list[dict]:
    """``RootPolicy`` (CPU, one thread, as the engine's root policy) on every row: {move: probability}."""
    from renju import Game

    from hybrid.h4_policy import RootPolicy

    model = RootPolicy(path, device='cpu', threads=1)
    out = []
    for r in rows:
        game = Game()
        for m in r['moves']:
            game.play(*m)
        out.append(model(game))
    return out


def policy_paths(root: Path, c: dict, train: dict) -> dict:
    m = c['models']
    out = {'h3': str(Path(root) / m['h3']['policy']), 'n3': str(Path(root) / m['champion']['policy']),
           'pv': str(Path(root) / m['pv']['policy'])}
    pt = (train.get('candidates') or {}).get('pt') or {}
    if pt.get('verdict') == 'CANDIDATE':
        out['pt'] = str(Path(root) / pt['candidate']['checkpoint'])
    return out


def choices_of(sets: dict, priors_top: dict, search: dict) -> dict:
    """Every P row's moves by choice (None where a choice does not exist: no PT, not in P12, S1200 not on the tree or
    an empty distribution)."""
    p12keys = {r['key'] for r in sets['P12']}
    out = {}
    for r in sets['P']:
        k = r['key']
        ch = {f'{m}_prior': (priors_top.get(m) or {}).get(k) for m in POLICY_MODELS}
        ch['s400_target'] = target_top(r['visits'], r['proven_loss'])
        ch['s400_final'] = list(r['engine_move'])
        ch['s1200_target'] = ch['s1200_final'] = None
        if k in p12keys:
            s = search[k]
            ch['s1200_final'] = list(s['engine_move'])
            if s['route'] == 'tree':
                ch['s1200_target'] = target_top(s['visits'], s['proven_loss'])
        out[k] = ch
    return out


def observations(sets: dict, choices: dict, name: str) -> list[dict]:
    """The rows of a comparison where both moves exist and differ, with both branch keys."""
    import h7c_adjudicate as ad

    a, b, which = COMPARISONS[name]
    rows = sets['P12'] if which == 'P12' else sets['P']
    out = []
    for r in rows:
        ma, mb = choices[r['key']][a], choices[r['key']][b]
        if ma is None or mb is None or list(ma) == list(mb):
            continue
        out.append({'game_index': r['game_index'], 'key': r['key'], 'moves': r['moves'], 'move_a': list(ma),
                    'move_b': list(mb), 'key_a': ad.branch_key(r['moves'], list(ma)),
                    'key_b': ad.branch_key(r['moves'], list(mb))})
    return out


def move_branches(obs_by: dict) -> dict:
    out = {}
    for obs in obs_by.values():
        for o in obs:
            for k, m in ((o['key_a'], o['move_a']), (o['key_b'], o['move_b'])):
                out.setdefault(k, {'key': k, 'moves': o['moves'], 'move': m})
    return out


def position_branches(e_rows: list[dict]) -> dict:
    import h7r_vt_measure as vt

    return {vt.position_key(r['moves']): {'key': vt.position_key(r['moves']), 'moves': r['moves']} for r in e_rows}


def branch_tasks(table: dict, identity_sha: str, spec: dict) -> list[dict]:
    return [{**table[k], 'order': i, 'identity_sha256': identity_sha, 'spec': spec}
            for i, k in enumerate(sorted(table))]


def rapfi_pool(workers: int, threads_for_tests: bool = False):
    if threads_for_tests:
        return ThreadPoolExecutor(max_workers=1)
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))


# --- statistics (draft 4.3, 5) ---------------------------------------------------------------------------------------
def counts_for(n_games: int):
    from hybrid.h7r_r2 import multiplicities

    return multiplicities(n_games, STATS['samples'], STATS['seed'])


def limits(total: int, games: int, unresolved: int) -> list[str]:
    from fractions import Fraction

    out = []
    if total < STATS['min_observations'] or games < STATS['min_games']:
        out.append('TOO_FEW')
    if total and Fraction(unresolved, total) > Fraction(STATS['max_unresolved_share']):
        out.append('UNRESOLVED')
    return out


def base_label(stats: dict) -> str:
    """BETTER / WORSE / UNCLEAR from the 95 % intervals of the two bounds, or the first failure (TOO_FEW,
    UNRESOLVED; an undefined bootstrap reads UNCLEAR)."""
    if stats['limits']:
        return stats['limits'][0]
    cell = stats['intervals'][str(STATS['level'])]
    lo, hi = cell['lower'], cell['upper']
    if lo['undefined'] or hi['undefined'] or lo['ci'] is None or hi['ci'] is None:
        return 'UNCLEAR'
    if lo['ci'][0] > 0:
        return 'BETTER'
    if hi['ci'][1] < 0:
        return 'WORSE'
    return 'UNCLEAR'


def move_stats(obs: list[dict], outcomes: dict) -> dict:
    """``h7r_d4.selection_stats`` on the differing positions; the bootstrap over the games of ``obs``."""
    from hybrid import h7r_d4 as d4

    games = sorted({o['game_index'] for o in obs})
    if not obs:
        return {'observations': 0, 'games': 0, 'limits': ['TOO_FEW'], 'label': 'TOO_FEW'}
    stats = {'min_observations': 0, 'min_resolved': 0, 'min_resolved_games': 0, 'joint_level': STATS['level'],
             'individual_level': STATS['level']}
    s = d4.selection_stats([{k: o[k] for k in ('game_index', 'key_a', 'key_b')} for o in obs], outcomes, games,
                           counts_for(len(games)), stats)
    for k in ('label95', 'label_individual', 'upper95_descriptive', 'failures'):
        s.pop(k, None)
    s['games'] = len(games)
    s['limits'] = limits(s['observations'], len(games), s['unresolved'])
    s['label'] = base_label(s)
    return s


def _d(a: float, b: float, r: float) -> float:
    return (a - r) ** 2 - (b - r) ** 2


def value_stats(rows: list[dict], outcomes: dict, a_name: str, b_name: str) -> dict:
    """d = (v_a - r)^2 - (v_b - r)^2 on the score scale over ``rows`` (each with ``values`` on [-1, 1]); positive:
    b is closer to r. Unresolved r: d(0) and d(1) as the bounds. The bootstrap over the games of ``rows``."""
    from hybrid import h7r_d4 as d4

    rows = [r for r in rows if r['values'].get(a_name) is not None and r['values'].get(b_name) is not None]
    games = sorted({r['game_index'] for r in rows})
    if not rows:
        return {'positions': 0, 'games': 0, 'limits': ['TOO_FEW'], 'label': 'TOO_FEW'}
    index = {g: i for i, g in enumerate(games)}
    k = len(games)
    n, low, high = ([0.] * k for _ in range(3))
    unresolved = structural = resolved = 0
    sq = {a_name: 0., b_name: 0.}
    for r in rows:
        i = index[r['game_index']]
        o = outcomes[r['position_key']]
        require(o['kind'] in ('resolved', 'structural', 'unresolved'), 'unhandled position branch')
        a, b = score(r['values'][a_name]), score(r['values'][b_name])
        n[i] += 1
        if o['kind'] == 'unresolved':
            unresolved += 1
            ends = (_d(a, b, 0.0), _d(a, b, 1.0))
            low[i] += min(ends)
            high[i] += max(ends)
        else:
            require(o['score'] in (0, .5, 1), 'bad position score')
            structural += o['kind'] == 'structural'
            resolved += 1
            d = _d(a, b, o['score'])
            low[i] += d
            high[i] += d
            sq[a_name] += (a - o['score']) ** 2
            sq[b_name] += (b - o['score']) ** 2
    total = int(sum(n))
    counts = counts_for(k)
    out = {'positions': total, 'games': k, 'resolved': resolved, 'unresolved': unresolved, 'structural': structural,
           'mean_d_bounds': [sum(low) / total, sum(high) / total],
           'resolved_mse': {x: v / resolved for x, v in sq.items()} if resolved else None,
           'intervals': {str(STATS['level']): {'lower': d4.interval(d4.ratio(counts, low, n), STATS['level']),
                                               'upper': d4.interval(d4.ratio(counts, high, n), STATS['level'])}}}
    out['limits'] = limits(total, k, unresolved)
    out['label'] = base_label(out)
    return out


def estimate(s: dict) -> float | None:
    """The point estimate of a move comparison: the resolved mean delta."""
    return s.get('resolved_mean_delta')


def readable(s: dict) -> bool:
    return s.get('label') in ('BETTER', 'WORSE', 'UNCLEAR')


MOVE_NAMES = {'P1': ('VISITS_BETTER', 'VISITS_WORSE', 'VISITS_UNCLEAR'),
              'P2': ('DEEPER_BETTER', 'DEEPER_WORSE', 'DEEPER_UNCLEAR')}
VALUE_NAMES = ('CLOSER', 'FARTHER', 'UNCLEAR')


def named(label: str, names: tuple) -> str:
    return {'BETTER': names[0], 'WORSE': names[1], 'UNCLEAR': names[2]}.get(label, label)


def readings(move: dict, value: dict, mse: dict, pt_available: bool) -> dict:
    """Draft section 5 from the statistics (fixed before any result)."""
    out = {'P1': named(move['P1']['label'], MOVE_NAMES['P1']), 'P2': named(move['P2']['label'], MOVE_NAMES['P2'])}
    n3h3, pvn3 = move['P3_n3_h3'], move['P3_pv_n3']
    e = estimate(pvn3)
    valid = n3h3['label'] == 'BETTER' and readable(pvn3) and e is not None and e < 0
    out['P3'] = 'METRIC_VALID' if valid else 'METRIC_UNPROVEN'
    if not pt_available:
        out['P4'] = 'NOT_AVAILABLE'
    elif not valid:
        out['P4'] = 'NOT_READ'
    else:
        a, b = move['P4_pt_n3'], move['P4_pt_pv']
        ok = all(readable(x) and estimate(x) is not None and estimate(x) > 0 for x in (a, b))
        out['P4'] = 'PT_PROMISING' if ok else 'PT_NOT_PROMISING'
    v1 = {}
    for name in ('v', *VALUE_CANDIDATES):
        s = value.get(name)
        if s is None:
            v1[name] = {'reading': 'NOT_AVAILABLE', 'promising': False}
            continue
        r = named(s['label'], VALUE_NAMES)
        promising = name != 'v' and r == 'CLOSER' and mse.get(name) is not None and mse[name] <= mse['b1b']
        v1[name] = {'reading': r, 'promising': promising}
    out['V1'] = v1
    out['VALUE_PROMISING'] = [n for n in VALUE_CANDIDATES if v1[n]['promising']]
    out['V1_check'] = ('V_CLOSER: the Rapfi value metric over-predicts strength (V was -0.10pp in the B4 arena); a '
                       'promising candidate goes to a development arena first') if v1['v']['reading'] == 'CLOSER' \
        else 'V_NOT_CLOSER'
    return out


def mse_against_z(rows: list[dict], name: str) -> float | None:
    xs = [(r['values'][name], r['z'], r['weight']) for r in rows if r['values'].get(name) is not None]
    w = sum(x[2] for x in xs)
    return sum(x[2] * (x[0] - x[1]) ** 2 for x in xs) / w if w else None


def value_rows(sets: dict, net: dict, search: dict) -> tuple[list[dict], list[dict]]:
    """E rows with every value (network values, S400 Q, z, mixes; S1200 Q where E meets P12 on the tree) and the
    position key; ``net``: key -> {model: v}."""
    import h7r_vt_measure as vt

    rows = []
    for r in sets['E']:
        vals = dict(net.get(r['key']) or {})
        q4 = q_root(r['visits']) if r['route'] == 'tree' else None
        vals['s400_q'] = q4
        vals['z'] = float(r['z'])
        for lam in MIXES:
            vals[f'mix_{lam}'] = None if q4 is None else (1 - lam) * r['z'] + lam * q4
        s = search.get(r['key'])
        vals['s1200_q'] = q_root(s['visits']) if s is not None and s['route'] == 'tree' else None
        rows.append({'key': r['key'], 'game_index': r['game_index'], 'position_key': vt.position_key(r['moves']),
                     'z': r['z'], 'weight': r['weight'], 'side': r['side'], 'values': vals})
    return rows, [r for r in rows if r['values']['s1200_q'] is not None]


def judge_compute(sets: dict, choices: dict, net: dict, search: dict, move_outcomes: dict, pos_outcomes: dict,
                  pt_available: bool, available: tuple) -> dict:
    """Every statistic and reading of draft section 5 from the files (the judge and verify both run this)."""
    move = {name: move_stats(observations(sets, choices, name), move_outcomes) for name in COMPARISONS}
    rows, s1200_rows = value_rows(sets, net, search)
    value = {m: value_stats(rows, pos_outcomes, 'b1b', m) for m in ('v', *VALUE_CANDIDATES) if m in available}
    tree_rows = [r for r in rows if r['values']['s400_q'] is not None]
    v2 = {x: value_stats(tree_rows, pos_outcomes, 'b1b', x) for x in ('s400_q', 'z', *[f'mix_{lam}' for lam in MIXES])}
    v2['s1200'] = {x: value_stats(s1200_rows, pos_outcomes, 'b1b', x) for x in ('s1200_q', 's400_q')}
    mse = {m: mse_against_z(rows, m) for m in available}
    return {'move': move, 'value': value, 'v2': v2, 'e_mse_vs_z': mse,
            'readings': readings(move, value, mse, pt_available)}


def kendall_tau_b(xs: list, ys: list) -> float | None:
    n = len(xs)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = xs[i] - xs[j], ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / den if den else None


# --- stages ----------------------------------------------------------------------------------------------------------
def empty_runs(root: Path) -> None:
    rpath = runs_dir(root)
    left = sorted(p.relative_to(root).as_posix() for p in rpath.rglob('*')
                  if p.is_file() and p.parent.name != 'logs') if rpath.exists() else []
    require(not left, f'{RUNS} is not empty: {left[:5]}')


def smoke(root: Path, c: dict, sets: dict, device: str, spec: dict, args, log) -> dict:
    """S1200 on the first P12 positions (8 workers), 2 Rapfi move branches (S400 target of the first P rows), 2
    position branches (the first E rows); in memory only, never data. Every Rapfi branch must end resolved or
    structural: an unresolved one (timeout, engine error, ...) means Rapfi does not run here, and prepare stops."""
    import h7r_vt_measure as vt

    rows = sets['P12'][:SMOKE['positions']]
    ident = digest({'smoke': True, 'keys': [r['key'] for r in rows]})
    tasks = search_tasks(root, c, rows, device, ident, g0_passed(root, c))
    started = perf_counter()
    recs = b4.run_pool(RUNTIME, min(WORKERS, len(tasks)), _search_chunk, tasks, 'diag-smoke-s1200', log=log,
                       threads_for_tests=getattr(args, 'threads_for_tests', False))
    wall = perf_counter() - started
    from analysis import tb_v3_bignet as bn
    rhash = bn.runtime_hash(RUNTIME, device)
    by = {t['key']: t for t in tasks}
    for r in recs:
        check_search_record(r, by[r['key']], rhash)
    import h7c_adjudicate as ad

    mtable = {}
    for r in sets['P'][:SMOKE['move_branches']]:
        move = target_top(r['visits'], r['proven_loss'])
        key = ad.branch_key(r['moves'], move)
        mtable[key] = {'key': key, 'moves': r['moves'], 'move': move}
    mt = branch_tasks(mtable, ident, spec)
    pt = branch_tasks(position_branches(sets['E'][:SMOKE['position_branches']]), ident, spec)
    require(len(recs) == SMOKE['positions'] and len(mt) == SMOKE['move_branches']
            and len(pt) == SMOKE['position_branches'], 'smoke: fewer positions or branches than planned')
    policy = c['rapfi']['invalid_policy']
    started_r = perf_counter()
    m_out = [vt.validate_move(r, t, policy) for r, t in zip(vt.move_chunk(mt), mt)]
    p_out = [vt.validate_position(r, t, policy) for r, t in zip(vt.position_chunk(pt), pt)]
    smoke_branches_ok(m_out, p_out)
    secs = [float(r['seconds']) for r in recs]
    out = {'positions': len(recs), 'wall_seconds': round(wall, 1), 'seconds_mean': sum(secs) / len(secs),
           'projected_search_hours': round(len(sets['P12']) * (sum(secs) / len(secs)) / WORKERS / 3600, 2),
           'routes': search_summary(recs)['routes'], 'move_branches': [o['kind'] for o in m_out],
           'position_branches': [o['kind'] for o in p_out], 'rapfi_seconds': round(perf_counter() - started_r, 1)}
    log(f"[bignet-diag] smoke: S1200 {out['seconds_mean']:.1f} s / position, P12 projected "
        f"{out['projected_search_hours']} h", flush=True)
    return out


def smoke_branches_ok(m_out: list[dict], p_out: list[dict]) -> None:
    kinds = [o['kind'] for o in m_out + p_out]
    require(len(m_out) == SMOKE['move_branches'] and len(p_out) == SMOKE['position_branches'],
            'smoke: a branch result is missing')
    require(all(k in ('resolved', 'structural') for k in kinds),
            f'smoke: Rapfi branches {kinds} (an unresolved branch: Rapfi does not run here; see its reason)')


def prepare(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'prepare')
    device = check_device(args)
    memory = preflight(args)
    g = guard(root, args, c)
    rec = {'format': record_format('prepare'), **log_field(args, 'prepare'), 'device': device, 'memory': memory}
    try:
        bad = {k: v for k, v in seeds.conflicts(root).items() if v}
        require(not bad, f'seed conflicts: {bad}')
        b4v = b4.verify(argparse.Namespace(contract=None, stage='judge', records_only=True), root)
        require(b4v['verdict'] == 'GEN_NOT_STRONGER', f"BIGNET-B4-1 judge recorded {b4v['verdict']}")
        files = check_b4_files(root)
        checked = {'b4_judge': b4v['verdict'], 'b4_files': files, 'models': check_models(root, c),
                   'b2_g0': g0_passed(root, c)}
        spec = rapfi_spec(c, args.rapfi_dir, root)
        checked['rapfi_identity_sha256'] = digest(spec['identity'])
        sets = build_sets(root, files)
        counts = set_counts(sets)
        check_set_counts(counts)
        checked['sets'] = counts
        cache, games = b4_cache(root, files)
        _, vq = vq_targets(cache['train'], games, train_q_map(root / files['train_journal']['path']))
        checked['vq'] = vq
        empty_runs(root)
        checked['smoke'] = smoke(root, c, sets, device, spec, args, log)
        rec.update(verdict='PASS', checked=checked)
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict='STOP_RUNTIME', reason=f'{type(exc).__name__}: {exc}')
    return publish(root, 'prepare', {**rec, **stamp(sha, eid, g.check())}, log)


def b4_cache(root: Path, files: dict) -> tuple[dict, list]:
    """The B4 value cache (train and val, hashes checked) and its train game list (checked against the rows)."""
    import h7c_train_value as tv

    sl = b4_record(root, 'split')
    cdir = Path(root) / sl['cache']['dir']
    tv.check_cycle_cache(cdir, CYCLE, None, rows=Path(root) / files['value_rows']['path'])
    cache, man = tv.load_cache_splits(cdir)
    require({s: man['splits'][s]['sha256'] for s in ('train', 'val')}
            == {s: sl['cache']['splits'][s]['sha256'] for s in ('train', 'val')}, 'the B4 cache is not the split\'s')
    games = json.loads((cdir / 'train_games.json').read_text(encoding='utf-8'))
    return cache, games


def value_meta(parent_meta: dict, parent_shas: dict, result: dict, cfg_dict: dict, name: str, eid: str, git: dict,
               change: dict) -> dict:
    from hybrid import h7c_train as tr
    from model.config import ACTION_INDEX_VERSION, ENCODER_VERSION

    return {'stage': tr.VALUE_LOADER_STAGE, 'h7c_stage': tr.VALUE_STAGE, 'track': 'B', 'cycle': CYCLE,
            'policy_trained': True, 'value_trained': True, 'trunk_frozen': True, 'policy_head_frozen': True,
            'parent_h3_checkpoint_sha256': parent_meta['parent_h3_checkpoint_sha256'],
            'parent_h3_metadata_sha256': parent_meta.get('parent_h3_metadata_sha256'),
            'parent_value_checkpoint_sha256': parent_shas['value_checkpoint_sha256'],
            'frozen_state_sha256': result['frozen_state_sha256'], 'model_config': parent_meta['model_config'],
            'encoder_version': ENCODER_VERSION, 'action_index_version': ACTION_INDEX_VERSION,
            'config': cfg_dict, 'bignet_diag': {'experiment_sha256': eid, 'candidate': name, 'change': change},
            'best': result['best'], 'git': git, 'never_canonical': True}


def candidate_entry(root: Path, out: Path) -> dict:
    return {'checkpoint': f'{rel_of(root, out)}/best.pt', 'checkpoint_sha256': file_sha256(out / 'best.pt'),
            'metadata_sha256': file_sha256(out / 'best.json')}


def fresh_out(out: Path, log) -> None:
    b4.fresh_out(out, log)


def relabel_vl(root: Path, files: dict, out: Path, log) -> dict:
    """VL: the B4 training games' proofs again with the loss proofs of the last 12 plies (H6 v3 rule), the rows
    merged with the B4 masks, the B4 val rows unchanged; a new value cache whose val split must be the B4 one."""
    import build_h6_labels as h6b
    import h7c_labels as lab

    from hybrid import h6_fast
    from hybrid.h6_value_cache import build_value_cache, load_value_cache
    from hybrid.progress import Progress, run_chunks

    root = Path(root)
    rows = read_jsonl_gz(root / files['value_rows']['path'])
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'val']
    by_game: dict = {}
    for r in train:
        by_game.setdefault(r['game_id'], []).append(r)
    games = {lab.game_id(g): g for g in read_jsonl(root / files['train_journal']['path'])}
    ids = sorted(by_game, key=game_index_of)
    require(set(ids) <= set(games), 'VL: a B4 training row of no training game')
    tasks = [vl_task(games[i]['moves']) for i in ids]
    s = b4.LABELS_SETTINGS
    chunks = [tasks[i:i + h6b.PROOF_CHUNK] for i in range(0, len(tasks), h6b.PROOF_CHUNK)]
    positions = lambda chunk: sum(max(0, len(t[0]) - t[1]) for t in chunk)  # noqa: E731
    progress = Progress('diag-vl-proofs', positions(tasks), 'positions')
    previous = h6_fast.installed_mode()
    expected = h6_fast.install(s['fast'])['active']
    try:
        with ProcessPoolExecutor(max_workers=s['workers'], mp_context=get_context('spawn'), initializer=h6_fast.install,
                                 initargs=(s['fast'],)) as pool:
            parts = run_chunks(pool, h6b._proofs_chunk, chunks, progress, positions)
    finally:
        h6_fast.install(previous)
    require(all(active == expected for active, _ in parts), 'VL: a worker ran another solver mode')
    proofs = [p for _, part in parts for p in part]
    new_train, changes, cuts = [], {'kind_changed': 0, 'unmasked': 0, 'masked': 0, 'probe_masked': 0}, 0
    for gid, (proof, cut) in zip(ids, proofs):
        part, ch = vl_rows(games[gid], proof, sorted(by_game[gid], key=lambda r: r['ply']))
        new_train += part
        cuts += len(cut)
        for k in changes:
            changes[k] += ch[k]
    val_hashes = {r['canonical_hash'] for r in val if not r['value_mask']}
    old_masked = {(r['game_id'], r['ply']) for r in train if r['value_mask']}
    leak = sum(1 for r in new_train if not r['value_mask'] and (r['game_id'], r['ply']) in old_masked
               and r['canonical_hash'] in val_hashes)
    require(leak == 0, f'STOP_SPLIT: VL unmasks {leak} training positions that are in the unmasked val rows')
    ordered = new_train + sorted(val, key=lambda r: (game_index_of(r['game_id']), r['ply']))
    fresh_out(out, log)
    vpath = out / 'value_rows.jsonl.gz'
    vsha = jsonl_gz_write(vpath, ordered)
    log('[bignet-diag] VL: building the value cache', flush=True)
    cdir = out / 'value_cache'
    man = build_value_cache(vpath, cdir, workers=s['workers'])
    b4sl = b4_record(root, 'split')
    require(man['splits']['val']['sha256'] == b4sl['cache']['splits']['val']['sha256'],
            'STOP_SPLIT: the VL cache val split is not the B4 one')
    data, _ = load_value_cache(cdir, 'train', verify_hash=True)
    return {'train': data, 'record': {'rows': rel_of(root, vpath), 'rows_sha256': vsha,
                                      'cache_manifest_sha256': file_sha256(cdir / 'manifest.json'),
                                      'train_split': man['splits']['train'], 'changes': changes,
                                      'loss_budget_cuts': cuts, 'labels': vl_label_counts(new_train),
                                      'b4_labels': vl_label_counts(train)}}


def train_value_candidate(name: str, cfg, parent, parent_meta: dict, parent_shas: dict, cycle: dict, replay: dict,
                          out: Path, eid: str, git: dict, change: dict, root: Path, log) -> dict:
    import copy

    from hybrid import h7c_train as tr
    from model.checkpoint import save_checkpoint

    result = tr.train_value(cfg, parent, cycle, replay, log=log)
    dropped = result['record']['union_masking']
    require(all(v == 0 for v in dropped.values()), f'STOP_SPLIT: {name}: the trainer dropped val rows {dropped}')
    entry = {'verdict': result['record']['verdict'], 'change': change, 'result': result['record']}
    if result['state'] is not None:
        model = copy.deepcopy(parent)
        model.load_state_dict(result['state'])
        fresh_out(out, log)
        save_checkpoint(out / 'best.pt.tmp', model)
        meta = value_meta(parent_meta, parent_shas, result['record'], tr.config_dict(cfg), name, eid, git, change)
        (out / 'best.json.tmp').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
        (out / 'best.pt.tmp').replace(out / 'best.pt')
        (out / 'best.json.tmp').replace(out / 'best.json')
        entry['candidate'] = candidate_entry(root, out)
    return entry


def renjunet_cache(root: Path) -> dict:
    """The RenjuNet H3 cache, checked against the tensor SHA-256 the BIGNET-B4-1 contract pins (never committed)."""
    expected = read_json(root, b4.CONTRACT)['data']['renjunet_cache']['expected']
    return p1.check_cache(Path(root) / b4.RENJUNET_CACHE, expected)


def renjunet_eval(paths: dict, device: str, root: Path) -> dict:
    """RenjuNet val NLL and top-1 of every policy (``h3_train.evaluate``, masked; descriptive)."""
    import torch

    from h7c_train_policy import load_policy_net
    from hybrid.h3_train import H3Config, evaluate

    cache = renjunet_cache(root)
    cfg = H3Config(seed=read_json(root, POLICY_CONFIG)['seed'])
    out = {}
    for name, path in paths.items():
        model, _ = load_policy_net(Path(path), device)
        r = evaluate(model, cache['val'], cfg, torch.device(device))
        out[name] = {k: r[k] for k in ('ce', 'top1', 'top3', 'top5') if k in r}
        del model
    return out


def train_pt(root: Path, c: dict, files: dict, device: str, out: Path, eid: str, git: dict, log) -> dict:
    """PT: N3 fine-tuned on the B4 policy visits rows (train and selection val), the train-pv settings, 294 steps."""
    import torch

    from h7c_train_policy import load_policy_net
    from hybrid import h7c_train as tr
    from hybrid import h7r_p1_train as pt
    from hybrid.h3_train import H3Config, evaluate
    from model.checkpoint import save_checkpoint

    champ = c['models']['champion']
    n3_path = Path(root) / champ['policy']
    cache = renjunet_cache(root)
    base = tr.PolicyConfig.from_dict({**read_json(root, POLICY_CONFIG), 'device': device})
    rows = tr.load_policy_rows(Path(root) / files['policy_rows']['path'])
    full = {s: len(rows.get(s, [])) for s in ('train', 'val')}
    rows = {s: [r for r in rows.get(s, []) if r['kind'] == 'visits'] for s in ('train', 'val')}
    per_epoch = math.ceil(len(rows['train']) / base.batch_size)
    epochs = PT_STEPS / per_epoch
    require(max(1, round(epochs * per_epoch)) == PT_STEPS, f'PT: {epochs} epochs do not give {PT_STEPS} steps')
    cfg = tr.PolicyConfig.from_dict({**read_json(root, POLICY_CONFIG), 'device': device, 'epochs': epochs})
    replay = pt.Replay(mu=b4.POLICY_REPLAY['mu'], batch=b4.POLICY_REPLAY['batch'],
                       seed_offset=b4.POLICY_REPLAY['seed_offset'])
    parent, parent_meta = load_policy_net(n3_path, device)
    teacher, _ = load_policy_net(n3_path, device)
    train, val = tr.policy_tensors(rows['train']), tr.policy_tensors(rows['val'])
    h3_cfg = H3Config(seed=cfg.seed)
    ge = lambda m, d: evaluate(m, d, h3_cfg, torch.device(device))  # noqa: E731
    result = pt.train_policy(cfg, parent, teacher, train, val, cache['val'], ge, replay=replay,
                             replay_data=cache['train'], diag=cache['val'], log=log)
    require(result['record']['total_steps'] == PT_STEPS, f"PT ran {result['record']['total_steps']} steps")
    change = {'kinds': ['visits'], 'rows_before': full, 'rows': {s: len(rows[s]) for s in rows}, 'epochs': epochs,
              'steps': PT_STEPS}
    entry = {'verdict': result['record']['verdict'], 'change': change, 'result': result['record'], 'p1': result['p1']}
    if result['state'] is not None:
        parent.load_state_dict(result['state'])
        fresh_out(out, log)
        save_checkpoint(out / 'best.pt.tmp', parent)
        meta = {'stage': tr.POLICY_STAGE, 'track': 'B', 'cycle': CYCLE, 'policy_trained': True,
                'value_trained': False, 'config': {'channels': parent_meta['config']['channels'],
                                                   'blocks': parent_meta['config']['blocks'], **tr.config_dict(cfg)},
                'parent_checkpoint_sha256': champ['identity']['policy_checkpoint_sha256'],
                'teacher_checkpoint_sha256': champ['identity']['policy_checkpoint_sha256'],
                'policy_rows_sha256': files['policy_rows']['sha256'], 'replay': dict(b4.POLICY_REPLAY),
                'best': result['record']['best'], 'bignet_diag': {'experiment_sha256': eid, 'candidate': 'pt',
                                                                  'change': change},
                'git': git, 'never_canonical': True}
        (out / 'best.json.tmp').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
        (out / 'best.pt.tmp').replace(out / 'best.pt')
        (out / 'best.json.tmp').replace(out / 'best.json')
        entry['candidate'] = candidate_entry(root, out)
    return entry


def train_stage(args, root=ROOT, log=print) -> dict:
    """VW, VG, VL, VQ and PT (draft 3.2). Every value candidate: B1 b warm start on the B4 cycle with one change, the
    B4 selection val and the H6 v3 replay (with the B4 keep list)."""
    import h7c_train_value as tv

    from hybrid import h7c_train as tr
    from model.checkpoint import load_checkpoint
    from model.config import ModelConfig

    root = Path(root)
    c, sha, eid = begin(args, root, 'train')
    device = getattr(args, 'device', DEVICE)
    require(device in DEVICES, f'{device}: the stages run on {DEVICE}')
    g = guard(root, args, c, [record_path('prepare')])
    git = g.start['git']
    rec = {'format': record_format('train'), **log_field(args, 'train'), 'device': device, 'candidates': {}}
    try:
        files = check_b4_files(root)
        # VL's relabelling and its value cache use process pools (the cache builder's is a fork pool): both run
        # before this process touches CUDA, so no worker is forked from a CUDA process.
        vl = relabel_vl(root, files, runs_dir(root, 'train', 'vl-labels'), log)
        check_device(args)
        champ = c['models']['champion']
        parent_path = root / champ['value']
        parent_meta = json.loads(parent_path.with_name('best.json').read_text(encoding='utf-8'))
        parent_shas = {'value_checkpoint_sha256': file_sha256(parent_path),
                       'value_metadata_sha256': file_sha256(parent_path.with_name('best.json'))}
        require(parent_shas == {k: champ['identity'][k] for k in parent_shas}, 'the parent value is not B1 b')
        require(tv.replay_anchor(parent_path, parent_meta) == b4.REPLAY_ANCHOR_SHA, 'the replay anchor differs')
        cycle, games = b4_cache(root, files)
        sl = b4_record(root, 'split')
        replay, rman = tv.load_cache_splits(root / b4.REPLAY_CACHE_DIR)
        require({s: rman['splits'][s]['sha256'] for s in ('train', 'val')} == sl['replay']['cache_splits'],
                'the replay cache is not the one the B4 split read')
        keep = json.loads((root / files['replay_keep']['path']).read_text(encoding='utf-8'))
        replay['val'] = b4.ls.apply_keep(replay['val'], keep)
        cfg = tr.ValueConfig.from_dict({**read_json(root, VALUE_CONFIG), 'device': device})
        rec['inputs'] = {**parent_shas, 'cycle': kind_counts(cycle['train']),
                         'val_digests': {'cycle_val': b4.ls.val_digest(cycle['val']),
                                         'replay_val': b4.ls.val_digest(replay['val'])},
                         'config': tr.config_dict(cfg)}
        parent = load_checkpoint(parent_path, ModelConfig(**parent_meta['model_config']), device=device)
        qmap = train_q_map(root / files['train_journal']['path'])
        for name in VALUE_CANDIDATES:
            log(f'[bignet-diag] train {name}', flush=True)
            train = dict(cycle['train'])
            if name == 'vw':
                train['weight'], change = vw_weights(cycle['train'])
            elif name == 'vg':
                train['weight'], change = vg_weights(cycle['train'])
            elif name == 'vq':
                train['value'], change = vq_targets(cycle['train'], games, qmap)
            else:
                train, change = vl['train'], dict(vl['record'])
            change['train'] = kind_counts(train)
            rec['candidates'][name] = train_value_candidate(
                name, cfg, parent, parent_meta, parent_shas, {'train': train, 'val': cycle['val']},
                {'train': replay['train'], 'val': replay['val']}, runs_dir(root, 'train', name), eid, git, change,
                root, log)
        log('[bignet-diag] train pt', flush=True)
        rec['candidates']['pt'] = train_pt(root, c, files, device, runs_dir(root, 'train', 'pt'), eid, git, log)
        rec['verdict'] = 'DONE'
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict=b4.stop_of(exc), reason=f'{type(exc).__name__}: {exc}')
    return publish(root, 'train', {**rec, **stamp(sha, eid, g.check())}, log)


def search_identity(root: Path, c: dict, eid: str, sha: str, git: dict, device: str, sets: dict) -> dict:
    from analysis import tb_v3_bignet as bn

    ch = c['models']['champion']
    return {'format': 'v9-bignet-diag-search-run-v1', 'experiment_sha256': eid, 'contract_sha256': sha, 'git': git,
            'models': ch['identity'], 'runtime': RUNTIME, 'runtime_hash': bn.runtime_hash(RUNTIME, device),
            'factor': FACTOR, 'device': device, 'positions_sha256': digest([r['key'] for r in sets['P12']])}


def journal(path: Path, identity: dict) -> str:
    """The run folder's identity file (written once; a resume must match it); the identity SHA-256."""
    ipath = path / 'identity.json'
    path.mkdir(parents=True, exist_ok=True)
    if ipath.exists():
        require(json.loads(ipath.read_text(encoding='utf-8')) == as_json(identity), f'{ipath}: resume identity differs')
    else:
        require(not any(path.glob('*.jsonl')), f'{path}: journals without an identity')
        write_json_atomic(ipath, as_json(identity))
    return digest(as_json(identity))


def search_stage(args, root=ROOT, log=print) -> dict:
    """S1200 on every P12 position, resumable (an error ends the stage without a record; a rerun resumes)."""
    import h7r_vt_measure as vt

    from analysis import tb_v3_bignet as bn

    root = Path(root)
    c, sha, eid = begin(args, root, 'search')
    device = check_device(args)
    memory = preflight(args)
    g = guard(root, args, c, [record_path(s) for s in ('prepare', 'train')])
    sets = build_sets(root)
    identity = search_identity(root, c, eid, sha, g.start['git'], device, sets)
    folder = runs_dir(root, 'search')
    isha = journal(folder, identity)
    tasks = search_tasks(root, c, sets['P12'], device, isha, g0_passed(root, c))
    by = {t['key']: t for t in tasks}
    rhash = bn.runtime_hash(RUNTIME, device)
    path = folder / 's1200.jsonl'
    done = vt.base.read_journal(path, 'key', isha, set(by))
    for r in done.values():
        check_search_record(r, by[r['key']], rhash)
    todo = [t for t in tasks if t['key'] not in done]
    log(f'[bignet-diag] search: {len(tasks)} positions ({len(done)} done), S1200 {RUNTIME}', flush=True)

    def keep(rows):
        for r in rows:
            check_search_record(r, by[r['key']], rhash)
            vt.base.append_record(path, r)
            done[r['key']] = r
    started = perf_counter()
    base = {'format': record_format('search'), **log_field(args, 'search'), 'device': device, 'memory': memory,
            'identity': identity, 'identity_sha256': isha, 'journal': rel_of(root, path)}
    try:
        b4.run_pool(RUNTIME, WORKERS, _search_chunk, todo, 'diag-s1200', on_result=keep,
                    threads_for_tests=getattr(args, 'threads_for_tests', False), log=log)
    except Exception as exc:  # noqa: BLE001 - an illegal move is recorded (a rerun would repeat it); the rest resumes
        if 'STOP_ILLEGAL' not in str(exc):
            raise
        rec = {**base, 'verdict': 'STOP_ILLEGAL', 'reason': f'{type(exc).__name__}: {exc}'}
        return publish(root, 'search', {**rec, **stamp(sha, eid, g.check())}, log)
    require(set(done) == set(by), 'search: positions missing')
    wall = round(perf_counter() - started, 1)
    first = sorted(tasks, key=lambda t: (int(t['key'].split(':')[0]), int(t['key'].split(':')[1])))[:REPRODUCE]
    again = b4.run_pool(RUNTIME, min(WORKERS, len(first)), _search_chunk, first, 'diag-s1200-reproduce', log=log,
                        threads_for_tests=getattr(args, 'threads_for_tests', False))
    diff = sorted(r['key'] for r in again if as_json(comparable(r)) != as_json(comparable(done[r['key']])))
    rec = {**base, 'journal_sha256': file_sha256(path), 'wall_seconds': wall,
           'summary': search_summary([done[t['key']] for t in tasks]),
           'reproduce': {'positions': [t['key'] for t in first], 'differ': diff}}
    rec['verdict'] = 'DONE' if not diff else 'STOP_RUNTIME'
    if diff:
        rec['reason'] = f'the reproduction differs at {diff[:5]}'
    return publish(root, 'search', {**rec, **stamp(sha, eid, g.check())}, log)


def read_search(root: Path, rec: dict, sets: dict) -> dict:
    path = Path(root) / rec['journal']
    require(file_sha256(path) == rec['journal_sha256'], 'the search journal changed')
    rows = keyed(read_jsonl(path), 'the search journal')
    require(set(rows) == {r['key'] for r in sets['P12']}, 'the search journal is not P12')
    return rows


def prior_tops(root: Path, c: dict, train: dict, rows: list[dict]) -> tuple[dict, dict]:
    """The prior top-1 move of every policy on P (key -> move) and the paths used."""
    paths = policy_paths(root, c, train)
    tops = {}
    for name, path in paths.items():
        probs = policy_priors(path, rows)
        tops[name] = {r['key']: prior_top(p) for r, p in zip(rows, probs)}
    return tops, paths


def check_choices(body: dict, eid: str, records: dict, sets: dict) -> None:
    """A choices file (also one an earlier run left) belongs to this experiment and these prepare / train / search
    records, and covers set P."""
    require(body.get('experiment_sha256') == eid and body.get('records') == records,
            'choices: made for another experiment or other earlier records (move the rapfi folder aside)')
    require(set(body['choices']) == {r['key'] for r in sets['P']}, 'choices: not set P')


def rapfi_identity(eid: str, sha: str, git: dict, spec: dict, records: dict, choices_sha: str) -> dict:
    return {'format': 'v9-bignet-diag-rapfi-run-v1', 'experiment_sha256': eid, 'contract_sha256': sha, 'git': git,
            'rapfi': spec['identity'], 'records': records, 'choices_sha256': choices_sha}


def rapfi_stage(args, root=ROOT, log=print) -> dict:
    """The move choices, then every move branch and every E position branch (resumable journals; an error ends the
    stage without a record)."""
    import h7r_vt_measure as vt

    root = Path(root)
    c, sha, eid = begin(args, root, 'rapfi')
    g = guard(root, args, c, [record_path(s) for s in ('prepare', 'train', 'search')])
    sets = build_sets(root)
    train = committed_record(root, 'train', eid)
    srec = committed_record(root, 'search', eid)
    search = read_search(root, srec, sets)
    spec = rapfi_spec(c, args.rapfi_dir, root)
    folder = runs_dir(root, 'rapfi')
    folder.mkdir(parents=True, exist_ok=True)
    cpath = folder / 'choices.json'
    records = {s: file_sha256(root / record_path(s)) for s in ('prepare', 'train', 'search')}
    if not cpath.exists():
        log('[bignet-diag] rapfi: prior top-1 moves (CPU, one thread)', flush=True)
        tops, paths = prior_tops(root, c, train, sets['P'])
        write_json_atomic(cpath, {'experiment_sha256': eid, 'records': records,
                                  'paths': {k: rel_of(root, Path(v)) for k, v in paths.items()},
                                  'choices': choices_of(sets, tops, search)})
    body = json.loads(cpath.read_text(encoding='utf-8'))
    check_choices(body, eid, records, sets)
    choices = body['choices']
    csha = file_sha256(cpath)
    isha = journal(folder, rapfi_identity(eid, sha, g.start['git'], spec, records, csha))
    obs = {name: observations(sets, choices, name) for name in COMPARISONS}
    mtable, ptable = move_branches(obs), position_branches(sets['E'])
    mt, pt = branch_tasks(mtable, isha, spec), branch_tasks(ptable, isha, spec)
    mby, pby = {t['key']: t for t in mt}, {t['key']: t for t in pt}
    policy = c['rapfi']['invalid_policy']
    paths = {'move': folder / 'move_branches.jsonl', 'position': folder / 'position_branches.jsonl'}
    started = perf_counter()
    with rapfi_pool(RAPFI_WORKERS, getattr(args, 'threads_for_tests', False)) as pool:
        mdone = vt.base.read_journal(paths['move'], 'key', isha, set(mby))
        mdone = vt.base.execute(pool, vt.move_chunk, mt, paths['move'], lambda r: vt.validate_move(r, mby[r['key']],
                                policy), mdone, 'key', 'diag-move-branches', lambda _: 1)
        pdone = vt.base.read_journal(paths['position'], 'key', isha, set(pby))
        pdone = vt.base.execute(pool, vt.position_chunk, pt, paths['position'],
                                lambda r: vt.validate_position(r, pby[r['key']], policy), pdone, 'key',
                                'diag-position-branches', lambda _: 1)
    rec = {'format': record_format('rapfi'), **log_field(args, 'rapfi'), 'identity_sha256': isha,
           'rapfi_identity_sha256': digest(spec['identity']), 'choices': rel_of(root, cpath), 'choices_sha256': csha,
           'policies': body['paths'], 'observations': {k: len(v) for k, v in obs.items()},
           'branches': {'move': len(mt), 'position': len(pt)},
           'outcomes': {'move': kind_counts_of({k: vt.validate_move(r, mby[k], policy) for k, r in mdone.items()}),
                        'position': kind_counts_of({k: vt.validate_position(r, pby[k], policy)
                                                    for k, r in pdone.items()})},
           'journals': {k: {'path': rel_of(root, p), 'sha256': file_sha256(p)} for k, p in paths.items()},
           'wall_seconds': round(perf_counter() - started, 1), 'verdict': 'DONE'}
    return publish(root, 'rapfi', {**rec, **stamp(sha, eid, g.check())}, log)


def kind_counts_of(outcomes: dict) -> dict:
    return {k: sum(o['kind'] == k for o in outcomes.values()) for k in ('resolved', 'structural', 'unresolved')}


def read_outcomes(root: Path, c: dict, rec: dict, sets: dict, choices: dict) -> tuple[dict, dict]:
    """Every branch journal re-validated against the branch tasks rebuilt from the files."""
    import h7r_vt_measure as vt

    for k, j in rec['journals'].items():
        require(file_sha256(Path(root) / j['path']) == j['sha256'], f'the {k} branch journal changed')
    obs = {name: observations(sets, choices, name) for name in COMPARISONS}
    spec_stub = None
    mt = branch_tasks(move_branches(obs), rec['identity_sha256'], spec_stub)
    pt = branch_tasks(position_branches(sets['E']), rec['identity_sha256'], spec_stub)
    mby, pby = {t['key']: t for t in mt}, {t['key']: t for t in pt}
    policy = c['rapfi']['invalid_policy']
    mrec = keyed(read_jsonl(Path(root) / rec['journals']['move']['path']), 'the move branch journal')
    prec = keyed(read_jsonl(Path(root) / rec['journals']['position']['path']), 'the position branch journal')
    require(set(mrec) == set(mby) and set(prec) == set(pby), 'the branch journals do not cover the branches')
    return ({k: vt.validate_move(r, mby[k], policy) for k, r in mrec.items()},
            {k: vt.validate_position(r, pby[k], policy) for k, r in prec.items()})


def value_paths(root: Path, c: dict, train: dict) -> dict:
    m = c['models']
    out = {'b1b': str(Path(root) / m['champion']['value']), 'v': str(Path(root) / m['v']['value'])}
    for name in VALUE_CANDIDATES:
        e = (train.get('candidates') or {}).get(name) or {}
        if e.get('verdict') == 'CANDIDATE':
            out[name] = str(Path(root) / e['candidate']['checkpoint'])
    return out


def leaf(path: str, device: str):
    from hybrid.h6_value_leaf import ValueLeaf

    return ValueLeaf(path, device=device, threads=None, expected_sha256=None)


def position(moves):
    from renju import Game

    game = Game()
    for m in moves:
        game.play(*m)
    return game


def free_cuda() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def net_values(paths: dict, rows: list[dict], device: str) -> dict:
    """key -> {model: D4-averaged value on [-1, 1], side to move}."""
    out: dict = {r['key']: {} for r in rows}
    for name, path in paths.items():
        lf = leaf(path, device)
        for r in rows:
            out[r['key']][name] = float(lf(position(r['moves'])))
        del lf
        free_cuda()
    return out


def descriptive_policy(sets: dict, paths: dict, search: dict, choices: dict) -> dict:
    """Policy metrics on P (and P12 for the S1200 ones); the prior top-1 moves must be the rapfi stage's."""
    from hybrid import h7c_targets as targets

    p12keys = {r['key'] for r in sets['P12']}
    out, tops = {}, {}
    for name, path in paths.items():
        probs = policy_priors(path, sets['P'])
        acc = {'entropy': 0., 'top1_prob': 0., 'candidate_mass': 0., 'top1_outside_candidates': 0,
               'proven_loss_mass': 0., 's400_ce_in_candidates': 0., 'rows': 0}
        kl, top3, n12 = 0., 0., 0
        tops[name] = {}
        for r, p in zip(sets['P'], probs):
            top = prior_top(p)
            tops[name][r['key']] = top
            require(top == choices[r['key']][f'{name}_prior'], f"{name} {r['key']}: the prior top-1 differs from the "
                                                               f"rapfi stage's")
            cand = {(int(v[0]), int(v[1])) for v in r['visits']}
            mass = sum(p.get(m, 0.) for m in cand)
            acc['rows'] += 1
            acc['entropy'] += -sum(x * math.log(x) for x in p.values() if x > 0)
            acc['top1_prob'] += max(p.values()) if p else 0.
            acc['candidate_mass'] += mass
            acc['top1_outside_candidates'] += tuple(top) not in cand
            acc['proven_loss_mass'] += sum(p.get(_mv(m), 0.) for m in r['proven_loss'])
            dist = targets.visit_distribution(r['visits'], r['proven_loss'])
            acc['s400_ce_in_candidates'] += -sum(q * math.log(max(p.get((a, b), 0.) / mass, 1e-12))
                                                 for a, b, q in dist) if mass > 0 else 0.
            if r['key'] in p12keys and search[r['key']]['route'] == 'tree':
                s = search[r['key']]
                d12 = targets.visit_distribution(s['visits'], s['proven_loss'])
                if d12 is not None:
                    n12 += 1
                    kl += sum(q * math.log(q / max(p.get((a, b), 0.), 1e-12)) for a, b, q in d12 if q > 0)
                    top3 += sum(p.get(_mv(m), 0.) for m in top_moves(s['visits'], s['proven_loss'], 3))
        n = acc.pop('rows')
        out[name] = {k: v / n for k, v in acc.items()}
        out[name]['rows'] = n
        out[name]['p12_kl_s1200'] = kl / n12 if n12 else None
        out[name]['p12_top3_mass_s1200'] = top3 / n12 if n12 else None
        out[name]['p12_rows'] = n12
    names = sorted(tops)
    out['top1_disagreement'] = {f'{a}:{b}': sum(tops[a][k] != tops[b][k] for k in tops[a]) / len(tops[a])
                                for i, a in enumerate(names) for b in names[i + 1:]}
    return out


def descriptive_value(sets: dict, rows: list[dict], paths: dict, search: dict, device: str) -> dict:
    """Value metrics on E and the proof rows; Kendall tau of the child values against the S1200 child Q."""
    proof_net = net_values(paths, sets['proof'], device)
    out = {}
    for name in paths:
        per = {}
        for side in ('black', 'white'):
            xs = [r for r in rows if r['side'] == side]
            per[side] = {'rows': len(xs), 'mean_pred_minus_target': (sum(r['values'][name] - r['z'] for r in xs)
                                                                     / len(xs)) if xs else None}
        sat = sum(abs(r['values'][name]) > 0.95 for r in rows) / len(rows) if rows else None
        pm = [(proof_net[p['key']][name] - p['z']) ** 2 for p in sets['proof']]
        out[name] = {'by_side': per, 'saturation': sat, 'outcome_mse': mse_against_z(rows, name),
                     'proof_mse': sum(pm) / len(pm) if pm else None}
    taus: dict = {name: [] for name in paths}
    leaves = {name: leaf(path, device) for name, path in paths.items()}
    for r in sets['P12']:
        s = search[r['key']]
        kids = [v for v in s['visits'] if v[2] > 0]
        if s['route'] != 'tree' or len(kids) < 3:
            continue
        qs = [float(v[3]) for v in kids]
        for name, lf in leaves.items():
            vs = [-float(lf(position([*r['moves'], [int(v[0]), int(v[1])]]))) for v in kids]
            t = kendall_tau_b(vs, qs)
            if t is not None:
                taus[name].append(t)
    leaves.clear()
    free_cuda()
    for name in paths:
        out[name]['kendall_tau_children'] = {'positions': len(taus[name]),
                                             'mean': sum(taus[name]) / len(taus[name]) if taus[name] else None}
    return out


def judge_inputs(root: Path, c: dict, eid: str) -> dict:
    sets = build_sets(root)
    train = committed_record(root, 'train', eid)
    srec = committed_record(root, 'search', eid)
    rrec = committed_record(root, 'rapfi', eid)
    search = read_search(root, srec, sets)
    cpath = Path(root) / rrec['choices']
    require(file_sha256(cpath) == rrec['choices_sha256'], 'the choices file changed')
    choices = json.loads(cpath.read_text(encoding='utf-8'))['choices']
    mo, po = read_outcomes(root, c, rrec, sets, choices)
    return {'sets': sets, 'train': train, 'search': search, 'choices': choices, 'move_outcomes': mo,
            'position_outcomes': po, 'pt': 'pt' in policy_paths(root, c, train)}


def judge_stage(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    c, sha, eid = begin(args, root, 'judge')
    device = check_device(args)
    g = guard(root, args, c, [record_path(s) for s in STAGES[:-1]])
    rec = {'format': record_format('judge'), **log_field(args, 'judge'), 'device': device}
    try:
        check_models(root, c)
        x = judge_inputs(root, c, eid)
        vpaths = value_paths(root, c, x['train'])
        log('[bignet-diag] judge: network values on E', flush=True)
        net = net_values(vpaths, x['sets']['E'], device)
        out = runs_dir(root, 'judge')
        out.mkdir(parents=True, exist_ok=True)
        vfile = out / 'values.json.gz'
        vsha = jsonl_gz_write(vfile, [{'key': k, 'values': v} for k, v in sorted(net.items())])
        result = judge_compute(x['sets'], x['choices'], net, x['search'], x['move_outcomes'], x['position_outcomes'],
                               x['pt'], tuple(vpaths))
        rows, _ = value_rows(x['sets'], net, x['search'])
        log('[bignet-diag] judge: descriptive metrics', flush=True)
        ppaths = policy_paths(root, c, x['train'])
        rec.update(values={'path': rel_of(root, vfile), 'sha256': vsha, 'models': sorted(vpaths)},
                   **result, descriptive={'policy': descriptive_policy(x['sets'], ppaths, x['search'], x['choices']),
                                          'value': descriptive_value(x['sets'], rows, vpaths, x['search'], device),
                                          'renjunet_val': renjunet_eval(ppaths, device, root)},
                   verdict='DONE')
    except Exception as exc:  # noqa: BLE001 - recorded as the stage verdict
        rec.update(verdict='STOP_RUNTIME', reason=f'{type(exc).__name__}: {exc}')
    return publish(root, 'judge', {**rec, **stamp(sha, eid, g.check())}, log)


# --- verify ----------------------------------------------------------------------------------------------------------
def check_stamp(rec: dict, stage: str, c_sha: str | None, eid: str) -> None:
    require(rec.get('format') == record_format(stage), f'{stage}: format')
    require(rec.get('contract_id') == CONTRACT_ID and rec.get('experiment_sha256') == eid, f'{stage}: experiment')
    if c_sha is not None:
        require(rec.get('contract_file_sha256') == c_sha, f'{stage}: contract file SHA-256')
    require(rec.get('verdict') in VERDICTS[stage], f"{stage}: verdict {rec.get('verdict')!r}")
    require(isinstance(rec.get('git'), dict) and rec['git'].get('dirty') is False, f'{stage}: git state')
    if is_stop(rec['verdict']):
        require(isinstance(rec.get('reason'), str) and rec['reason'], f'{stage}: a STOP without a reason')


def recheck_readings(rec: dict) -> None:
    """The readings recomputed from the recorded statistics."""
    for name, s in rec['move'].items():
        if s.get('intervals'):
            require(s['label'] == base_label(s), f'judge: {name} label')
    for name, s in rec['value'].items():
        if s.get('intervals'):
            require(s['label'] == base_label(s), f'judge: {name} label')
    pt_available = rec['readings']['P4'] != 'NOT_AVAILABLE'
    require(as_json(readings(rec['move'], rec['value'], rec['e_mse_vs_z'], pt_available)) == as_json(rec['readings']),
            'judge: the readings do not follow from the statistics')


def verify_stage(root: Path, c: dict, eid: str, stage: str, files: bool = True) -> dict:
    root = Path(root)
    path = root / record_path(stage)
    require(path.is_file(), f'{record_path(stage)}: no record')
    rec = json.loads(path.read_text(encoding='utf-8'))
    check_stamp(rec, stage, None, eid)
    if is_stop(rec['verdict']):
        return rec
    if stage == 'prepare':
        b4.check_memory(rec, 'prepare')
        check_set_counts(rec['checked']['sets'])
        require(rec['checked']['b4_judge'] == 'GEN_NOT_STRONGER' and rec['checked']['b2_g0'] is True,
                'prepare: the earlier records')
        require(rec['checked']['rapfi_identity_sha256'] == digest(c['rapfi']['identity']), 'prepare: Rapfi identity')
        sm = rec['checked']['smoke']
        require(sm['positions'] == SMOKE['positions'] and len(sm['move_branches']) == SMOKE['move_branches']
                and len(sm['position_branches']) == SMOKE['position_branches']
                and all(k in ('resolved', 'structural') for k in sm['move_branches'] + sm['position_branches']),
                'prepare: smoke')
        if files:
            check_set_counts(set_counts(build_sets(root)))
    elif stage == 'train':
        require(set(rec['candidates']) == set(CANDIDATES), 'train: candidates')
        for name, e in rec['candidates'].items():
            require(e['verdict'] in ('CANDIDATE', 'NO_CANDIDATE'), f'train: {name} verdict')
            require((e['verdict'] == 'CANDIDATE') == ('candidate' in e), f'train: {name} candidate entry')
            if name != 'pt':
                require(all(v == 0 for v in e['result']['union_masking'].values()), f'train: {name} union masking')
            else:
                require(e['result']['total_steps'] == PT_STEPS, 'train: PT steps')
            if files and 'candidate' in e:
                p = root / e['candidate']['checkpoint']
                require(file_sha256(p) == e['candidate']['checkpoint_sha256']
                        and file_sha256(p.with_name('best.json')) == e['candidate']['metadata_sha256'],
                        f'train: {name} files')
    elif stage == 'search':
        verify_search(root, c, eid, rec, files)
    elif stage == 'rapfi':
        require(rec['rapfi_identity_sha256'] == digest(c['rapfi']['identity']), 'rapfi: Rapfi identity')
        require(set(rec['observations']) == set(COMPARISONS), 'rapfi: comparisons')
        for k in ('move', 'position'):
            require(sum(rec['outcomes'][k].values()) == rec['branches'][k], f'rapfi: {k} outcome counts')
        if files:
            sets = build_sets(root)
            cpath = root / rec['choices']
            require(file_sha256(cpath) == rec['choices_sha256'], 'rapfi: choices file')
            choices = json.loads(cpath.read_text(encoding='utf-8'))['choices']
            obs = {name: observations(sets, choices, name) for name in COMPARISONS}
            require({k: len(v) for k, v in obs.items()} == rec['observations'], 'rapfi: observations')
            records = {s: file_sha256(root / record_path(s)) for s in ('prepare', 'train', 'search')}
            check_choices(json.loads(cpath.read_text(encoding='utf-8')), eid, records, sets)
            mo, po = read_outcomes(root, c, rec, sets, choices)
            require({'move': len(mo), 'position': len(po)} == rec['branches'], 'rapfi: branch counts')
            require({'move': kind_counts_of(mo), 'position': kind_counts_of(po)} == rec['outcomes'],
                    'rapfi: outcome counts do not rebuild')
    elif stage == 'judge':
        models = rec['values']['models']
        require(models == sorted(models) and {'b1b', 'v'} <= set(models) <= set(VALUE_MODELS), 'judge: value models')
        recheck_readings(rec)
        if files:
            x = judge_inputs(root, c, eid)
            require(models == sorted(value_paths(root, c, x['train'])),
                    'judge: the value models are not the train record\'s')
            vpath = root / rec['values']['path']
            require(file_sha256(vpath) == rec['values']['sha256'], 'judge: values file')
            net = {k: r['values'] for k, r in keyed(read_jsonl_gz(vpath), 'the values file').items()}
            require(set(net) == {r['key'] for r in x['sets']['E']}
                    and all(set(v) == set(models) for v in net.values()), 'judge: the values file does not cover E')
            again = judge_compute(x['sets'], x['choices'], net, x['search'], x['move_outcomes'],
                                  x['position_outcomes'], x['pt'], tuple(rec['values']['models']))
            for k in ('move', 'value', 'v2', 'e_mse_vs_z', 'readings'):
                require(as_json(again[k]) == as_json(rec[k]), f'judge: {k} does not rebuild from the files')
    return rec


def verify_search(root: Path, c: dict, eid: str, rec: dict, files: bool) -> None:
    """The run identity against the contract, the memory floor, the reproduction; with files every journal row
    checked against its task (rebuilt from the files) and the summary rebuilt."""
    b4.check_memory(rec, 'search')
    ident = rec['identity']
    require(ident.get('experiment_sha256') == eid and ident.get('runtime') == RUNTIME and ident.get('factor') == FACTOR
            and ident.get('models') == c['models']['champion']['identity'] and ident.get('device') in DEVICES
            and rec['identity_sha256'] == digest(as_json(ident)), 'search: run identity')
    require(not rec['reproduce']['differ'] and len(rec['reproduce']['positions']) == REPRODUCE,
            'search: reproduction')
    if not files:
        return
    sets = build_sets(root)
    require(ident['positions_sha256'] == digest([r['key'] for r in sets['P12']]), 'search: not the P12 positions')
    rows = read_search(root, rec, sets)
    tasks = search_tasks(root, c, sets['P12'], ident['device'], rec['identity_sha256'], g0_passed(root, c))
    for t in tasks:
        check_search_record(rows[t['key']], t, ident['runtime_hash'])
    require(rec['reproduce']['positions'] == [t['key'] for t in sorted(
        tasks, key=lambda t: tuple(int(x) for x in t['key'].split(':')))[:REPRODUCE]], 'search: reproduced positions')
    require(as_json(search_summary([rows[r['key']] for r in sets['P12']])) == as_json(rec['summary']),
            'search: the summary does not rebuild')


def verify_prior(root: Path, c: dict, eid: str, stage: str, files: bool = True) -> None:
    for s in STAGES[:STAGES.index(stage)]:
        rec = verify_stage(root, c, eid, s, files=files)
        require(rec.get('verdict') in PASSED[s], f'{s} recorded {rec.get("verdict")}: no later stage is valid')


def verify(args, root=ROOT) -> dict:
    root = Path(root)
    c, sha, eid = load_contract(getattr(args, 'contract', None), root)
    files = not getattr(args, 'records_only', False)
    verify_prior(root, c, eid, args.stage, files)
    rec = verify_stage(root, c, eid, args.stage, files=files)
    check_stamp(rec, args.stage, sha, eid)
    return {'stage': args.stage, 'log_name': rec.get('log_name', ''), 'verdict': rec.get('verdict'), 'exit_code': 0}


STAGE_FUNCS = {'prepare': prepare, 'train': train_stage, 'search': search_stage, 'rapfi': rapfi_stage,
               'judge': judge_stage}
RAPFI_STAGES = ('prepare', 'rapfi')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for stage in STAGES:
        p = sub.add_parser(stage)
        p.add_argument('--contract', default=None)
        p.add_argument('--log-name', default=None)
        p.add_argument('--device', default=DEVICE)
        if stage in RAPFI_STAGES:
            p.add_argument('--rapfi-dir', required=True)
    pv = sub.add_parser('verify')
    pv.add_argument('--contract', default=None)
    pv.add_argument('--stage', choices=STAGES, required=True)
    pv.add_argument('--records-only', action='store_true', help='skip checks that need runs/')
    pw = sub.add_parser('write-contract')
    pw.add_argument('--output', default=None)
    args = parser.parse_args(argv)
    if args.cmd == 'write-contract':
        out = Path(args.output) if args.output else ROOT / CONTRACT
        body = contract_body(ROOT)
        p1.publish(out, body)
        print(json.dumps({'written': out.as_posix(), 'experiment_sha256': p1.experiment_sha256(body)}), flush=True)
        return 0
    try:
        if args.cmd == 'verify':
            print(json.dumps(verify(args)), flush=True)
            return 0
        rec = STAGE_FUNCS[args.cmd](args)
    except MemoryShort as exc:
        print(f'[bignet-diag] {exc}', flush=True)
        return EXIT_MEMORY
    except WorkerStall as exc:
        print(f'[bignet-diag] STOP_STALL: {exc}', flush=True)
        return EXIT_STALL
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f'[bignet-diag] STOP: {type(exc).__name__}: {exc}', flush=True)
        return 1
    print(json.dumps({'verdict': rec['verdict'], 'log_name': rec.get('log_name')}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
