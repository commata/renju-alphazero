"""V9-FAST6-1 G1 (docs/h7r/v9/V9-FAST6-1-draft.md, section 5): the E4-v2 arena replayed on TB-V3 / fast6.

Input: the arena summary (``docs/h7/h7_e4v2_arena.json``, the ADOPT of ``tb_v3.ADOPTION``) and its E run files of both
seeds, recognised by their SHA-256 in that summary (the input of the promotion replay and of fast5's G1). Per game one
agent from ``tb_v3_fast6.make_tb_v3_fast6_agent`` with the arena's seed (``derive_seed(seed, 'v8')``); the recorded
moves are played in order and at every own ply the agent chooses on the recorded history.

Compared (this tool's comparator; ``tb_v3_promotion.compare`` and ``replay_game`` stay as they are, frozen for the
finished promotion and fast5 G1 records):
    move      the chosen move = the recorded move
    decision  ``tb_v3_promotion.decision`` (route, changed, v7_move and the E4-v2 step)
    record    every field of the move record but times (``tb_v3_promotion._untimed``), except that ``tree.nn_calls``
              and ``tree.prior_fallbacks`` must be present in both records and at most the recorded value (part L
              makes fewer policy calls); both counters are then left out and the rest of ``tree`` must be equal
G1_PASS: all 200 games and 3,201 moves, 0 move, 0 decision and 0 record mismatches; else G1_FAIL. The policy call
reduction is reported only. Workers install fast6 (``tb_v3_fast6.install``) and use its factory only
(``analysis.canonical`` is not involved). CUDA only; one game per task; ``--jsonl`` resumes (a fingerprint binds this
tool, the arena, the runtime hash, the models and the device). An official run needs a clean tree.

    python -u scripts/fast6_g1.py --runs runs/h7_e4v2/e_8441.json runs/h7_e4v2/e_8442.json --workers 8 \\
        --device cuda --jsonl runs/v9/fast6/g1.jsonl --output docs/h7r/v9/V9-FAST6-1/g1.json
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import scripts.fast6_g0 as g0  # noqa: E402
from scripts.fast6_g0 import (RunChanged, append_jsonl, canonical_models, check_runtime_files,  # noqa: E402
                              check_resumed, check_unchanged, expected_worker, finish_state, git_state,
                              load_models_checked, model_files, official, read_input, read_jsonl, run_state,
                              runtime_identity, write_record)
from scripts.tb_v3_promotion import ARENA, _untimed, decision  # noqa: E402

FORMAT = 'v9-fast6-g1-v1'
COUNTERS = ('nn_calls', 'prior_fallbacks')
_WORKER: dict = {}


_ABSENT = object()


def _same(a, b) -> bool:
    """Equal values, a key absent on one side never equal to a null on the other; NaN only equals NaN."""
    if a is _ABSENT or b is _ABSENT:
        return a is b
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return type(a) is type(b) and a == b
    return a == b


def _differing(want: dict, have: dict) -> list[str]:
    return sorted(k for k in set(want) | set(have) if not _same(want.get(k, _ABSENT), have.get(k, _ABSENT)))


def _counter(value) -> bool:
    return type(value) is int and value >= 0


def compare(recorded: dict, got: dict) -> dict:
    """The comparisons of one move (the module doc): names of the fields that differ. Every key must be on both
    sides with an equal value, except the two tree counters: present on both sides, non-negative integers, and the
    replayed one at most the recorded one."""
    want, have = decision(recorded), decision(got)
    full_want = {k: v for k, v in _untimed(recorded).items() if k != 'ply'}
    full_have = {k: v for k, v in _untimed(got).items() if k != 'ply'}
    record = []
    tree_want, tree_have = full_want.pop('tree', _ABSENT), full_have.pop('tree', _ABSENT)
    if isinstance(tree_want, dict) and isinstance(tree_have, dict):
        for name in COUNTERS:
            a, b = tree_want.get(name, _ABSENT), tree_have.get(name, _ABSENT)
            if not (_counter(a) and _counter(b) and b <= a):
                record.append(f'tree.{name}')
        rest_want = {k: v for k, v in tree_want.items() if k not in COUNTERS}
        rest_have = {k: v for k, v in tree_have.items() if k not in COUNTERS}
        record += [f'tree.{k}' for k in _differing(rest_want, rest_have)]
    elif not _same(tree_want, tree_have):
        record.append('tree')
    record += _differing(full_want, full_have)
    return {'move': list(got['played']) != list(recorded['played']),
            'decision': sorted(k for k in want if not _same(want[k], have.get(k, _ABSENT))),
            'record': sorted(record)}


def _tree_counter(record: dict, name: str) -> int:
    tree = record.get('tree')
    value = tree.get(name) if isinstance(tree, dict) else None
    return value if _counter(value) else 0


def replay_game(task: dict, make_agent) -> dict:
    """Replay one recorded game: the agent chooses at every own ply, the recorded move is then played."""
    from time import perf_counter

    from renju import Game
    from scripts.run_mcts_v8_benchmark import _move_record, derive_seed

    agent = make_agent(derive_seed(task['seed'], 'v8'))
    records = {m['ply']: m for m in task['v8_moves']}
    game, started = Game(), perf_counter()
    rows = {'move': [], 'decision': [], 'record': []}
    calls = {'nn_calls_recorded': 0, 'nn_calls': 0, 'prior_fallbacks_recorded': 0, 'prior_fallbacks': 0}
    for ply, move in enumerate(task['moves']):
        recorded = records.get(ply)
        if recorded is not None:
            if list(recorded.get('played') or move) != list(move):
                raise ValueError(f"{task['key']} ply {ply}: the record's move is not the game's move")
            chosen = agent.select_move(game)
            got = _move_record(ply, 0.0, agent.diagnostics)
            if getattr(agent, 'attack_info', None):
                got['e4_attack'] = dict(agent.attack_info)
            got['played'] = list(chosen)
            diff = compare({**recorded, 'played': list(move)}, got)
            if diff['move']:
                rows['move'].append(ply)
            if diff['decision']:
                rows['decision'].append({'ply': ply, 'fields': diff['decision']})
            if diff['record']:
                rows['record'].append({'ply': ply, 'fields': diff['record']})
            for name in COUNTERS:
                calls[f'{name}_recorded'] += _tree_counter(recorded, name)
                calls[name] += _tree_counter(got, name)
        game.play(*move)
    return {'key': task['key'], 'run_sha256': task['run_sha256'], 'moves': len(records),
            'move_mismatch': rows['move'], 'decision_mismatch': rows['decision'], 'record_mismatch': rows['record'],
            **calls, 'seconds': round(perf_counter() - started, 1)}


TOOL_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this file as the process imported it


def worker_identity(models) -> dict:
    """``fast6_g0.worker_identity`` with this tool's SHA-256 and that of the G0 helpers it imported (the model
    loader and the run-state checks live there)."""
    return {**g0.worker_identity(models), 'tool_sha256': TOOL_SHA256, 'helper_sha256': g0.TOOL_SHA256}


def _init(policy_checkpoint, value_checkpoint, device) -> None:
    from analysis import tb_v3_fast6

    tb_v3_fast6.install()
    policy, leaf, models = load_models_checked(policy_checkpoint, value_checkpoint, device)
    _WORKER.update(policy=policy, leaf=leaf, policy_checkpoint=policy_checkpoint, value_checkpoint=value_checkpoint,
                   identity=worker_identity(models))


def _agent(seed: int):
    from analysis import tb_v3_fast6

    w = _WORKER
    return tb_v3_fast6.make_tb_v3_fast6_agent(w['policy'], w['leaf'], seed, w['policy_checkpoint'],
                                              w['value_checkpoint'])


def _chunk(tasks):
    return [{**replay_game(t, _agent), 'worker': _WORKER['identity']} for t in tasks]


def tasks_of(runs: list[tuple[dict, str]]) -> list[dict]:
    return [{'key': g['key'], 'seed': g['seed'], 'moves': g['moves'], 'v8_moves': g['v8_moves'], 'run_sha256': sha}
            for run, sha in runs for g in run['games']]


def summarize(rows: list[dict]) -> dict:
    out = {'games': len(rows), 'moves': sum(r['moves'] for r in rows),
           'moves_matched': sum(r['moves'] - len(r['move_mismatch']) for r in rows),
           'move_mismatches': [f"{r['key']}@{p}" for r in rows for p in r['move_mismatch']],
           'decision_mismatches': [{'key': r['key'], **d} for r in rows for d in r['decision_mismatch']],
           'record_mismatch_moves': sum(len(r['record_mismatch']) for r in rows),
           'record_mismatch_fields': sorted({f for r in rows for d in r['record_mismatch'] for f in d['fields']}),
           'seconds': round(sum(r['seconds'] for r in rows), 1)}
    for name in ('nn_calls', 'prior_fallbacks', 'nn_calls_recorded', 'prior_fallbacks_recorded'):
        out[name] = sum(r[name] for r in rows)
    out['nn_calls_ratio'] = out['nn_calls'] / out['nn_calls_recorded'] if out['nn_calls_recorded'] else None
    return out


def verdict(summary: dict, expected_games: int, expected_moves: int) -> dict:
    reasons = []
    if (summary['games'], summary['moves']) != (expected_games, expected_moves):
        reasons.append(f"{summary['games']} games / {summary['moves']} moves replayed, the arena has "
                       f'{expected_games} / {expected_moves}')
    if summary['move_mismatches']:
        reasons.append(f"{len(summary['move_mismatches'])} moves differ")
    if summary['decision_mismatches']:
        reasons.append(f"{len(summary['decision_mismatches'])} decision records differ")
    if summary['record_mismatch_moves']:
        reasons.append(f"{summary['record_mismatch_moves']} move records differ in {summary['record_mismatch_fields']}")
    return {'verdict': 'G1_FAIL' if reasons else 'G1_PASS',
            'reasons': reasons or [f'{expected_moves} / {expected_moves} moves, every decision and every record field '
                                   'but times equal (policy call counters at most the recorded ones)']}


def main(argv=None, build=None) -> int:
    """``build``: tests only (an agent builder with stand-in models, run in this process)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs', nargs='+', type=Path, required=True, help='the arena E run files')
    parser.add_argument('--arena', type=Path, default=ROOT / ARENA)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--policy-checkpoint', default=str(ROOT / 'runs/h3_policy_64x4/best.pt'))
    parser.add_argument('--value-checkpoint', default=str(ROOT / 'runs/h6_value_head_v3/best.pt'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--jsonl', type=Path, help='one line per replayed game (resume)')
    parser.add_argument('--allow-dirty', action='store_true', help='smoke runs only: the verdict is NOT_OFFICIAL')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f'{args.output} exists')
    from analysis import tb_v3, tb_v3_fast6, tb_v3_runtime
    from hybrid.progress import Progress, run_chunks
    from scripts.h7_timing import restore_fast_mode
    import summarize_h7_e4 as arena_rules

    check_runtime_files(parser)
    arena_bytes, arena_sha = read_input(args.arena)
    arena = json.loads(arena_bytes.decode('utf-8'))
    if arena_sha != tb_v3.ADOPTION['arena_sha256'] or arena.get('verdict', {}).get('decision') != 'ADOPT':
        parser.error(f'{args.arena} is not the adopting arena of {tb_v3.ENGINE_NAME}')
    device = tb_v3_runtime.device_kind(args.device)
    if build is None and device != 'cuda':
        parser.error('the arena ran its value on CUDA: the replay must too')
    git = git_state()
    if build is None and git['git_dirty'] is not False and not args.allow_dirty:
        parser.error('the tree has uncommitted changes (or git is unavailable): an official G1 needs a clean tree')
    loaded, run_sha = [], {}
    for path in args.runs:
        data, sha = read_input(path)
        run, run_sha[str(path)] = json.loads(data.decode('utf-8')), sha
        if sha not in arena['runs'].values() or run.get('arm') != arena_rules.CANDIDATE:
            parser.error(f'{path} is not a {arena_rules.CANDIDATE} run of {args.arena}')
        try:
            arena_rules.check_run(run)
        except ValueError as exc:
            parser.error(str(exc))
        loaded.append((run, sha))
    if build is None and sorted(r['seed'] for r, _ in loaded) != list(arena_rules.SEEDS):
        parser.error(f'--runs must be the E runs of both seeds {arena_rules.SEEDS}')
    tasks = tasks_of(loaded)
    try:
        models = 'stand-in' if build is not None else canonical_models(args.policy_checkpoint, args.value_checkpoint)
    except ValueError as exc:
        parser.error(str(exc))
    practice = [why for why, on in (('--allow-dirty', args.allow_dirty), ('stand-in models (tests)', build is not None),
                                    (f'device {device}', device != 'cuda')) if on]
    fp = {'format': FORMAT, 'tool_sha256': TOOL_SHA256, 'helper_sha256': g0.TOOL_SHA256, 'arena_sha256': arena_sha,
          **runtime_identity(), 'models': models, 'device': device, **git, 'practice': practice,
          'runs': sorted(sha for _, sha in loaded)}
    inputs = [Path(__file__), Path(g0.__file__), args.arena, *args.runs,
              *(() if build is not None else model_files(args.policy_checkpoint, args.value_checkpoint))]
    known = {Path(__file__): TOOL_SHA256, Path(g0.__file__): g0.TOOL_SHA256, args.arena: arena_sha, **run_sha}
    before = run_state(inputs, known)
    worker = {**expected_worker(fp, models, before['code']), 'helper_sha256': fp['helper_sha256']}
    try:
        done = read_jsonl(args.jsonl, fp, lambda r: (r['key'], r['run_sha256']))
        check_resumed(done, worker)
    except ValueError as exc:
        parser.error(str(exc))
    todo = [t for t in tasks if (t['key'], t['run_sha256']) not in done]
    print(f'[fast6-g1] {len(tasks)} games ({sum(len(t["v8_moves"]) for t in tasks)} own moves), '
          f'{len(tasks) - len(todo)} done, workers {args.workers}, device {device}', flush=True)

    def keep(_, rows):
        check_unchanged(args.jsonl, fp, before, inputs, known, rows, worker)
        for row in rows:
            row = {**row, 'fingerprint': fp}
            done[(row['key'], row['run_sha256'])] = row
            append_jsonl(args.jsonl, row)

    progress = Progress('fast6-g1', len(todo), 'games')
    try:
        if build is not None or args.workers <= 1 or not todo:
            with restore_fast_mode():
                if build is None:
                    _init(args.policy_checkpoint, args.value_checkpoint, args.device)
                else:
                    tb_v3_fast6.install()
                if build is not None:
                    _WORKER['identity'] = worker_identity('stand-in')
                for i, t in enumerate(todo):
                    keep(i, [{**replay_game(t, build or _agent), 'worker': _WORKER['identity']}])
                    progress.update(1)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'), initializer=_init,
                                     initargs=(args.policy_checkpoint, args.value_checkpoint, args.device)) as pool:
                run_chunks(pool, _chunk, [[t] for t in todo], progress, len, unit_name='games', on_result=keep)
    except RunChanged as exc:
        print(f'[fast6-g1] STOPPED: {exc.args[0]}; {args.jsonl} is voided, run again with new files', flush=True)
        return 1
    rows = [done[(t['key'], t['run_sha256'])] for t in tasks]
    summary = summarize(rows)
    result = verdict(summary, arena['arms'][arena_rules.CANDIDATE]['games'], arena['report']['e4v2_steps']['moves'])
    changed = finish_state(args.jsonl, fp, before, inputs, known)
    verdict_name, reasons = official(result['verdict'], result['reasons'], git['git_dirty'], practice + changed)
    payload = {'format': FORMAT, **git, 'fingerprint': fp, **runtime_identity(), 'engine': tb_v3.ENGINE_NAME,
               'models': models, 'device': device, 'arena_sha256': fp['arena_sha256'],
               'runs': {str(p): s for p, (_, s) in zip(args.runs, loaded)},
               'run_counts': {s: {'games': len(r['games']), 'moves': sum(len(g['v8_moves']) for g in r['games'])}
                              for r, s in loaded},
               'practice': practice + changed,
               'runtime': tb_v3_fast6.provenance(args.device) if build is None else None,
               'rules': {'compare': 'move; tb_v3_promotion.decision; every record field but times, tree.nn_calls / '
                                    'tree.prior_fallbacks present and at most the recorded value'},
               'verdict': verdict_name, 'reasons': reasons, 'tb_v3_fast6': summary, 'rows': rows}
    print(json.dumps({k: payload[k] for k in ('verdict', 'reasons')}
                     | {'summary': {k: summary[k] for k in ('games', 'moves', 'moves_matched', 'record_mismatch_moves',
                                                             'nn_calls', 'nn_calls_recorded')}}, indent=1), flush=True)
    write_record(args.output, payload)
    return 0 if verdict_name == 'G1_PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
