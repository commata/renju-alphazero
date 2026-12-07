from concurrent.futures.process import BrokenProcessPool
from functools import partial
from multiprocessing import get_context
from time import sleep

import pytest

from analysis.mcts_v8 import SearchDiagnostics
from scripts import selfplay_throughput_s400 as sweep


class FakeAgent:
    def __init__(self, seed, ready):
        self.ready = ready
        self.diagnostics = SearchDiagnostics(v8_route='stage2')

    def select_move(self, game):
        assert self.ready.value == 2, 'a game started before both workers were ready'
        return game.legal_moves()[0]


def load_fake_worker(started, ready):
    with started.get_lock():
        started.value += 1
        second = started.value == 2
    if second:
        sleep(0.25)
    with ready.get_lock():
        ready.value += 1
    return partial(FakeAgent, ready=ready)


def fail_to_load():
    raise RuntimeError('fake model load failed')


def fake_records(tasks, workers):
    return [{**task, 'truncated': False, 'game_seconds': workers,
             'plies': [{'played': [3, 4], 'seconds': float(workers)}]} for task in reversed(tasks)]


def test_default_sweep_uses_one_large_game_set_and_accepts_timing_differences():
    seen = []

    def measure(workers, tasks):
        seen.append((workers, tasks))
        return fake_records(tasks, workers), 112.0

    result = sweep.sweep(sweep.throughput.SWEEP_WORKERS, None, {'run_seed': 8800}, measure)
    assert [workers for workers, _ in seen] == [6, 8, 10, 12, 14]
    assert all(tasks == seen[0][1] for _, tasks in seen)
    assert len(seen[0][1]) == result['games'] == 112
    assert seen[0][1][-1]['game_seed'] == sweep.selfplay.game_seed(8800, 1, 111)
    assert seen[0][1][-1]['opening_seed'] == sweep.selfplay.opening_seed(8800, 1, 111)
    assert result['verdict'] == 'SWEEP_PASS'
    assert result['chosen_workers'] == 6
    assert all(row['games_per_hour'] == 3600 for row in result['rows'])


def test_cli_writes_no_throughput_on_divergence(monkeypatch, tmp_path):
    def measure(workers, tasks, model_args):
        records = fake_records(tasks, workers)
        if workers == 2:
            records[0]['plies'][0]['played'] = [4, 4]
        return records, 1.0

    monkeypatch.setattr(sweep, 'measurement_identity', lambda args: {'run_seed': 8800})
    monkeypatch.setattr(sweep, 'run_setting', measure)
    output = tmp_path / 'sweep.json'
    code = sweep.main(['--workers', '1', '2', '--policy-checkpoint', 'policy', '--value-checkpoint', 'value',
                       '--device', 'cpu', '--output', str(output)])
    report = output.read_text(encoding='utf-8')
    assert code == 1
    assert 'SWEEP_REPRO_FAIL' in report
    assert '.plies[0].played[0]' in report
    assert 'games_per_hour' not in report
    assert 'wall_seconds' not in report


def test_sweep_rejects_too_few_or_duplicate_games():
    with pytest.raises(ValueError, match='at least 112 games'):
        sweep.sweep([6, 14], 111, {}, lambda *_: pytest.fail('measurement should not start'))

    def duplicate(workers, tasks):
        records = fake_records(tasks, workers)
        records[0] = records[1]
        return records, 1.0

    with pytest.raises(ValueError, match='incomplete games'):
        sweep.sweep([2], 16, {}, duplicate)


def test_timed_games_run_after_all_spawned_workers_are_ready():
    context = get_context('spawn')
    started, ready = context.Value('i', 0), context.Value('i', 0)
    tasks = sweep.measurement_tasks(2, {})
    logs = []
    rows, wall = sweep.run_setting(2, tasks, (started, ready), load=load_fake_worker,
                                  log=lambda line, **kwargs: logs.append((line, kwargs)))
    assert started.value == ready.value == 2
    assert {row['game_index'] for row in rows} == {0, 1}
    assert all(not row['truncated'] and row['plies'] for row in rows)
    assert wall > 0
    assert '2/2 workers' in logs[0][0]
    assert '2/2 games' in logs[-1][0]
    assert all('ETA' in line and kwargs == {'flush': True} for line, kwargs in logs)


def test_worker_startup_error_reaches_the_parent():
    with pytest.raises(BrokenProcessPool):
        sweep.run_setting(1, sweep.measurement_tasks(1, {}), (), load=fail_to_load)
