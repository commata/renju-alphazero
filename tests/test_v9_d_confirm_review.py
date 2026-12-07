"""Synthetic regression cases for the V9-D-CONFIRM-1 implementation review."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.test_v9_d_confirm import ROOT, e1_position, e1_row, fake_assembled, vc


ENV = 'e' * 64
EXPERIMENT = 'a' * 64


def test_contract_pins_exact_suite_exclusion_files():
    contract, _, _ = vc.load_contract(root=ROOT)
    exclusions = contract['suites']['exclude']
    expected = {rel: vc.file_sha256(ROOT / rel) for rel in vc.suite_source_rels(ROOT)}
    assert {ref['path']: ref['sha256'] for ref in exclusions.get('sources', [])} == expected


def test_environment_digest_observes_effective_torch_threads(monkeypatch, tmp_path):
    import torch

    monkeypatch.setattr(vc, '_ENV', {})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(vc.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout=''))
    monkeypatch.setattr(torch, 'get_num_threads', lambda: 1)
    before = vc.env_digest(root=tmp_path)
    vc._ENV.clear()
    monkeypatch.setattr(torch, 'get_num_threads', lambda: 2)
    assert vc.env_digest(root=tmp_path) != before


def test_worker_checks_environment_before_search(monkeypatch):
    events = []

    def refuse_environment(_):
        raise ValueError('worker environment mismatch')

    def search(_):
        events.append('search')
        return {}

    monkeypatch.setattr(vc, 'worker_env', refuse_environment)
    monkeypatch.setattr(vc.da, '_equiv_worker', search)
    with pytest.raises(ValueError, match='environment mismatch'):
        vc._equiv_task(({}, str(ROOT), 'cpu', False, None))
    assert events == []


def test_bound_resume_handles_complete_json_without_a_final_newline(tmp_path):
    path = tmp_path / 'games.jsonl'
    binding = {'env_digest': ENV}
    first = {'key': 'a', 'binding': binding, 'env_digest': ENV, 'signature': 'sig'}
    second = {**first, 'key': 'b'}
    path.write_text(json.dumps(first), encoding='utf-8')

    def load():
        return vc.load_bound_rows(path, 'key', binding, valid_keys={'a', 'b'})

    done = load()
    with path.open('a', encoding='utf-8') as handle:
        for row in (first, second):
            if row['key'] not in done:
                handle.write(json.dumps(row) + '\n')
    assert list(load()) == ['a', 'b']


def test_arena_resume_handles_complete_json_without_a_final_newline(monkeypatch, tmp_path):
    from hybrid.h7r_openings import build_suite

    contract, sha, eid = vc.load_contract(root=ROOT)
    out = tmp_path / 'arena-record.json'
    git = {'commit': 'clean-sha', 'dirty': False}
    opening = build_suite('O1', 1, 1)['openings']
    suite = {'name': 'O1-v9c-a', 'path': 'suite.json', 'sha256': 'suite-sha'}
    monkeypatch.setattr(vc, '_begin', lambda *args: (contract, sha, eid, None, out))
    monkeypatch.setattr(vc, '_prepare_record', lambda *args: {})
    monkeypatch.setattr(vc, 'committed_record', lambda *args: {'status': 'READY'})
    monkeypatch.setattr(vc, 'stage_openings', lambda *args: (suite, opening))
    monkeypatch.setattr(vc, 'Guard', lambda *args: SimpleNamespace(start={'git': git}, check=lambda: git))
    monkeypatch.setattr(vc, 'check_stage_conditions', lambda *args: (1, ENV))

    def play(tasks):
        return [vc.play_game(t, lambda side, seed: fake_assembled(side)) for t in tasks]

    args = SimpleNamespace(cmd='arena-a', contract=None, device='cpu', skip_runtime_for_tests=True,
                           threads_for_tests=True, env_digest_for_tests=ENV, chunk_for_tests=play)
    rec = vc.arena_stage(args, root=tmp_path)
    journal = tmp_path / rec['games']['jsonl']
    journal.write_text(journal.read_text().splitlines()[0], encoding='utf-8')
    out.unlink()
    vc.arena_stage(args, root=tmp_path)
    assert len(vc.read_rows(journal)) == 2


@pytest.fixture
def synthetic_e1_build(monkeypatch, tmp_path):
    import h7r_budget2 as budget

    manifest = tmp_path / 'manifest.json'
    record = tmp_path / 'record.json'
    history = [[7, 7]]
    git = {'commit': 'clean-sha', 'dirty': False}
    contract = {
        'output': {'e1_manifest': manifest.name, 'suites': 'suites.json'},
        'inputs': {'e1_exclude': []},
        'models': {'identity': {'policy_checkpoint_sha256': 'p', 'policy_metadata_sha256': 'm'}},
        'e1': {'control_seed': 20261274},
    }

    def source(task):
        batch_seed, idx, *_ = task
        pos = {'key': 'p0', 'batch_seed': batch_seed, 'game_index': idx, 'ply': len(history),
               'history': history, 'played': [8, 8]}
        return {'game_index': idx, 'batch_seed': batch_seed, 'tree_positions': [pos], 'env_digest': ENV}

    def screen(task):
        return {**task[0], 'screen': {'status': 'PROVEN_LOSS'}, 'env_digest': ENV}

    def pool(task):
        return {**task[0], 'class': 'E1-P', 'env_digest': ENV}

    monkeypatch.setattr(vc, '_begin', lambda *args: (contract, 'contract-sha', EXPERIMENT, None, record))
    monkeypatch.setattr(vc, '_prepare_record', lambda *args: {})
    monkeypatch.setattr(vc, 'Guard', lambda *args: SimpleNamespace(start={'git': git}, check=lambda: git))
    monkeypatch.setattr(vc.da, 'check_models', lambda *args: None)
    monkeypatch.setattr(budget, 'install_and_verify_fast5', lambda: {})
    monkeypatch.setattr(vc, 'E1_BATCH_GAMES', 1)
    monkeypatch.setattr(vc, 'E1_MIN_E1P', 1)
    monkeypatch.setattr(vc, '_e1_source_task', source)
    monkeypatch.setattr(vc, '_e1_screen_task', screen)
    monkeypatch.setattr(vc, '_e1_pool_task', pool)
    monkeypatch.setattr(vc, 'check_stage_conditions', lambda *args: (1, ENV))
    args = SimpleNamespace(contract=None, device='cpu', skip_runtime_for_tests=True, threads_for_tests=True)

    def run():
        return vc.e1_build(args, root=tmp_path)

    assert run()['status'] == 'READY'
    return SimpleNamespace(run=run, manifest=manifest, record=record, history=history,
                           journals=tmp_path / vc.RUNS / 'e1-source')


def test_e1_resume_cannot_use_screen_or_pool_for_a_changed_upstream_position(synthetic_e1_build):
    case = synthetic_e1_build
    case.record.unlink()
    case.manifest.unlink()
    next(case.journals.glob('batch-*-seed*.jsonl')).unlink()
    case.history[:] = [[7, 8]]
    try:
        case.run()
    except ValueError:
        assert not case.record.exists()
    else:
        assert json.loads(case.manifest.read_text())['positions'][0]['history'] == [[7, 8]]


def test_e1_resume_after_manifest_published_but_before_record(synthetic_e1_build):
    case = synthetic_e1_build
    manifest_sha = vc.file_sha256(case.manifest)
    case.record.unlink()
    assert case.run()['manifest_sha256'] == manifest_sha


@pytest.fixture
def e1_files(tmp_path):
    pos = {**e1_position('p1'), 'truths': {'1,1': {'status': 'VCT2_CLEAR'}}}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'positions': [pos]}), encoding='utf-8')
    contract = {'output': {'e1_manifest': manifest.name}, 'engines': {
        'tested': {'engine_id': 'V9-D1', 'engine_hash': 'h1'},
        'opponent': {'engine_id': 'TB-V3', 'engine_hash': 'h2'},
    }}
    record = {'experiment_sha256': EXPERIMENT, 'manifest_sha256': vc.file_sha256(manifest),
              'workers': 6, 'env_digest': ENV, 'files': {}, 'bindings': {}}

    def write(arm, *, foreign=False, wrong_veto=False):
        stage_eid = 'b' * 64 if foreign else EXPERIMENT
        binding = vc.e1_eval_binding(stage_eid, record['manifest_sha256'], arm, contract, 6, ENV)
        if foreign:
            binding.update(manifest_sha256='another-manifest', engine_hash='another-engine')
        row = {**e1_row(pos, arm), 'binding': binding, 'env_digest': ENV}
        if wrong_veto:
            row['runs'][0]['checked'] = [[[1, 1], 'UNSAFE']]
        path = tmp_path / f'{arm}.jsonl'
        path.write_text(json.dumps(row) + '\n', encoding='utf-8')
        record['bindings'][arm] = binding
        record['files'][arm] = {'path': path.name, 'sha256': vc.file_sha256(path)}

    write('v9_d1')
    write('tb_v3')
    return SimpleNamespace(root=tmp_path, contract=contract, record=record, write=write)


def test_e1_verify_rejects_a_self_consistent_binding_from_another_experiment(e1_files):
    case = e1_files
    case.write('v9_d1', foreign=True)
    with pytest.raises(ValueError):
        vc.recompute_e1(case.root, case.contract, case.record)


def test_e1_verify_does_not_accept_no_veto_on_a_proven_clear_unsafe_move(e1_files):
    case = e1_files
    case.write('v9_d1', wrong_veto=True)
    try:
        result = vc.recompute_e1(case.root, case.contract, case.record)
    except ValueError:
        return
    assert result['gate']['verdict'] == 'FAIL'


def test_runner_retries_publication_of_a_stage_that_was_committed_locally(tmp_path):
    local = tmp_path / 'checkout'
    remote = tmp_path / 'remote.git'
    local.mkdir()

    def git(*args):
        return subprocess.check_output(['git', *args], cwd=local, text=True).strip()

    git('init', '-q', '-b', 'feat/v9')
    git('init', '-q', '--bare', str(remote))
    git('config', 'user.name', 'Review Test')
    git('config', 'user.email', 'review@example.com')
    git('remote', 'add', 'origin', str(remote))
    (local / 'src').mkdir()
    (local / 'src' / '.keep').touch()
    git('add', 'src')
    git('commit', '-qm', 'baseline')
    git('push', '-qu', 'origin', 'feat/v9')

    record = local / vc.D / 'prepare.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({'verdict': 'IDENTITY_FAIL', 'workers': 6, 'g0_manifest': None,
                                  'environment': {'digest': ENV}}), encoding='utf-8')
    git('add', str(record))
    git('commit', '-qm', 'stop record awaiting push')

    bindir = tmp_path / 'bin'
    bindir.mkdir()
    python_shim = bindir / 'python'
    python_shim.write_text('#!/bin/sh\ncase "$1" in\n'
                           '-m|scripts/check_track_b_frozen.py) exit 0 ;;\n'
                           'scripts/v9_d_confirm.py) exit 0 ;;\n'
                           f'-c) exec "{sys.executable}" "$@" ;;\n'
                           '*) exit 99 ;;\nesac\n', encoding='utf-8')
    python_shim.chmod(0o755)
    env = {**os.environ, 'PATH': f'{bindir}:{os.environ["PATH"]}'}
    subprocess.run(['bash', str(ROOT / 'scripts/v9_d_confirm_run.sh'), 'prepare'],
                   cwd=local, env=env, check=True, capture_output=True)
    assert git('--git-dir', str(remote), 'rev-parse', 'refs/heads/feat/v9') == git('rev-parse', 'HEAD')
