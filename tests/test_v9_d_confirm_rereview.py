"""Regression cases exposed by the V9-D-CONFIRM-1 review fixes."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests import test_v9_d_confirm as fixtures
from tests.test_v9_d_confirm import ROOT, e1_position, e1_row, vc
from tests.test_v9_d_confirm_review import ENV, EXPERIMENT


def e1_evidence(root, position, evaluate):
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps({'positions': [position]}), encoding='utf-8')
    contract = {'output': {'e1_manifest': manifest.name}, 'engines': {
        'tested': {'engine_id': 'V9-D1', 'engine_hash': 'h1'},
        'opponent': {'engine_id': 'TB-V3', 'engine_hash': 'h2'},
    }}
    record = {'experiment_sha256': EXPERIMENT, 'manifest_sha256': vc.file_sha256(manifest),
              'workers': 6, 'env_digest': ENV, 'files': {}, 'bindings': {}}
    for arm in ('v9_d1', 'tb_v3'):
        binding = vc.e1_eval_binding(EXPERIMENT, record['manifest_sha256'], arm, contract, 6, ENV)
        row = {**evaluate(position, arm), 'binding': binding, 'env_digest': ENV}
        path = root / f'{arm}.jsonl'
        path.write_text(json.dumps(row) + '\n', encoding='utf-8')
        record['bindings'][arm] = binding
        record['files'][arm] = {'path': path.name, 'sha256': vc.file_sha256(path)}
    return contract, record


def test_e1_verification_uses_the_truths_available_at_each_seed(tmp_path):
    import h7r_budget2 as budget

    a, b, c = (6, 6), (6, 7), (6, 8)
    position = {**e1_position('p1', 'E1-P'), 'truths': {'8,8': {'status': 'VCT2_CLEAR'}},
                'runs': [{'played': list(a)}] * 3}

    def make_agent(seed):
        first = seed == 11
        checked = ((a, 'UNSAFE'), (c, 'UNKNOWN')) if first else ()
        diag = SimpleNamespace(v8_route='tree', v8_vct2_checked=checked, v8_vct2_switched=first,
                               v8_root_visits=((a, 10, 0.0), (c, 9, 0.0), (b, 8, 0.0)),
                               v8_vct2_seconds=0, v8_vct2_nodes=0)
        return SimpleNamespace(diagnostics=diag, select_move=lambda _: c if first else b)

    def truth(_, move):
        return {'status': 'VCT2_CLEAR' if move == b else 'PROVEN_LOSS'}

    def evaluate(pos, arm):
        row = budget.evaluate_position_b2(pos, make_agent, arm, truth_fn=truth)
        assert row['runs'][0]['outcome'] == 'POOL_MISS'
        assert row['truths_added']['6,7']['status'] == 'VCT2_CLEAR'
        return row

    contract, record = e1_evidence(tmp_path, position, evaluate)
    result = vc.recompute_e1(tmp_path, contract, record)
    assert result['arms']['v9_d1']['outcomes']['E1-P']['POOL_MISS'] == 1


def test_e1_verification_rejects_overwriting_a_manifest_truth(tmp_path):
    position = {**e1_position('p1'), 'truths': {'1,1': {'status': 'VCT2_CLEAR'}}}

    def evaluate(pos, arm):
        row = e1_row(pos, arm)
        if arm == 'v9_d1':
            row['truths_added']['1,1'] = {'status': 'PROVEN_LOSS', 'computed_in_eval': True}
            row['runs'][0].update(checked=[[[1, 1], 'UNSAFE']], outcome='VETO_ON_LOSS')
        return row

    contract, record = e1_evidence(tmp_path, position, evaluate)
    with pytest.raises(ValueError):
        vc.recompute_e1(tmp_path, contract, record)


def test_runner_does_not_publish_unrelated_local_commits(tmp_path):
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
    baseline = git('rev-parse', 'HEAD')

    (local / 'src' / 'other_work.py').write_text('value = 1\n', encoding='utf-8')
    git('add', 'src/other_work.py')
    git('commit', '-qm', 'Unpublished source change')

    record = local / vc.D / 'prepare.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({'verdict': 'IDENTITY_FAIL', 'workers': 6, 'g0_manifest': None,
                                  'environment': {'digest': ENV}}), encoding='utf-8')
    git('add', str(record))
    git('commit', '-qm', 'v9 D confirm: V9-D-CONFIRM-1 prepare exit 0 (records only)')

    bindir = tmp_path / 'bin'
    bindir.mkdir()
    python_shim = bindir / 'python'
    python_shim.write_text('#!/bin/sh\ncase "$1" in\n'
                           '-m|scripts/check_track_b_frozen.py) exit 0 ;;\n'
                           f'-c) exec "{sys.executable}" "$@" ;;\n'
                           '*) exit 99 ;;\nesac\n', encoding='utf-8')
    python_shim.chmod(0o755)
    env = {**os.environ, 'PATH': f'{bindir}:{os.environ["PATH"]}'}
    subprocess.run(['bash', str(ROOT / 'scripts/v9_d_confirm_run.sh'), 'prepare'],
                   cwd=local, env=env, check=False, capture_output=True)
    assert git('--git-dir', str(remote), 'rev-parse', 'refs/heads/feat/v9') == baseline


@pytest.mark.parametrize('commits', [
    [{f'{vc.D}/stage-logs/notes/draft.log': 'local notes\n'}, fixtures.RunnerRetryTest.PREP],
    [{**fixtures.RunnerRetryTest.PREP, f'{vc.D}/stage-logs/arena-a-Ab12Cd34.log': 'local arena log\n'}],
    [{'docs/h7r/suites/O1-v9c-a.json': '{}\n'}, fixtures.RunnerRetryTest.PREP],
    [{f'{vc.D}/e1_v9d1c_manifest.json': '{}\n'}, fixtures.RunnerRetryTest.PREP],
], ids=['nested-log', 'other-stage-log', 'detached-suite', 'detached-e1-manifest'])
def test_retry_leaves_unrelated_local_files_unpublished(commits):
    base, _, published = fixtures.RunnerRetryTest()._run(commits)
    assert published == base


@pytest.fixture
def retry_repo(tmp_path):
    local, remote, bindir = (tmp_path / name for name in ('checkout', 'remote.git', 'bin'))
    local.mkdir()
    (local / 'src').mkdir()
    bindir.mkdir()

    def git(*args):
        return subprocess.check_output(['git', *args], cwd=local, text=True).strip()

    def write_json(rel, body):
        path = local / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body), encoding='utf-8')
        return path

    def published():
        return git('--git-dir', str(remote), 'rev-parse', 'refs/heads/feat/v9')

    git('init', '-q', '-b', 'feat/v9')
    git('init', '-q', '--bare', str(remote))
    git('config', 'user.name', 'Review Test')
    git('config', 'user.email', 'review@example.invalid')
    git('remote', 'add', 'origin', str(remote))
    contract, _, _ = vc.load_contract()
    contract.update(sources=[], approved=dict.fromkeys(vc.STAGES, True))
    contract_path = write_json(vc.CONTRACT, contract)
    git('add', vc.CONTRACT)
    git('commit', '-qm', 'synthetic approved contract')
    git('push', '-qu', 'origin', 'feat/v9')

    def record(stage, **fields):
        rel = contract['output'][stage]
        git_state = {'commit': git('rev-parse', 'HEAD'), 'dirty': False}
        stamp = vc.stamp(vc.file_sha256(contract_path), vc.experiment_sha256(contract), git_state)
        path = write_json(rel, {'format': vc.record_format(stage), **stamp, **fields})
        git('add', rel)
        return path

    shim = bindir / 'python'
    shim.write_text('''#!/bin/bash
set -e
case "$1" in
  -m|scripts/check_track_b_frozen.py) exit 0 ;;
  -c) exec "$REVIEW_PYTHON" "$@" ;;
  scripts/v9_d_confirm.py)
    [ "$2" = verify ]
    PYTHONPATH="$REVIEW_MODULES" "$REVIEW_PYTHON" -c '
from pathlib import Path
import sys
from types import SimpleNamespace
import v9_d_confirm as vc
vc.verify(SimpleNamespace(contract=None, stage=sys.argv[1]), root=Path.cwd())
' "$4"
    if [ -x "$AFTER_VERIFY" ]; then "$AFTER_VERIFY"; fi
    ;;
  *) exit 99 ;;
esac
''', encoding='utf-8')
    shim.chmod(0o755)

    def retry(after_verify=None):
        env = {**os.environ, 'PATH': f'{bindir}:{os.environ["PATH"]}', 'REVIEW_PYTHON': sys.executable,
               'REVIEW_MODULES': f'{ROOT / "src"}:{ROOT / "scripts"}', 'AFTER_VERIFY': str(after_verify or '')}
        return subprocess.run(['bash', str(ROOT / 'scripts/v9_d_confirm_run.sh'), 'prepare'],
                              cwd=local, env=env, check=False, capture_output=True, text=True)

    return SimpleNamespace(git=git, record=record, retry=retry, published=published, write_json=write_json)


def test_retry_does_not_publish_a_commit_added_while_verifying(retry_repo, tmp_path):
    repo = retry_repo
    base = repo.published()
    repo.record('prepare', verdict='IDENTITY_FAIL', identity={'test': False}, workers=6,
                environment={'digest': ENV}, g0_manifest=None)
    repo.git('commit', '-qm', 'prepare record awaiting publication')
    verified = repo.git('rev-parse', 'HEAD')
    hook = tmp_path / 'commit-unrelated-file'
    hook.write_text('#!/bin/sh\nset -e\ntouch src/local-notes\ngit add src/local-notes\n'
                    'git commit -qm "Unrelated local change"\n', encoding='utf-8')
    hook.chmod(0o755)

    result = repo.retry(after_verify=hook)

    assert repo.git('rev-parse', 'HEAD^') == verified, result.stdout + result.stderr
    assert repo.published() in {base, verified}, result.stdout + result.stderr


@pytest.mark.parametrize('manifest_rel', [f'{vc.D}/e1_v9d1c_manifest.json', 'scratch-e1-manifest.json'],
                         ids=['canonical', 'alternate'])
def test_retry_does_not_publish_ready_e1_with_only_an_untracked_manifest(retry_repo, manifest_rel):
    repo = retry_repo
    repo.record('prepare', verdict=None, identity={'test': True}, workers=6,
                environment={'digest': ENV}, g0_manifest={'games': 518, 'loser_plies': 7288})
    for stage in ('unit', 'equiv', 'suites'):
        repo.record(stage)
    repo.git('commit', '-qm', 'synthetic upstream prerequisites')
    repo.git('push', '-q', 'origin', 'feat/v9')
    base = repo.published()
    manifest = repo.write_json(manifest_rel, {'positions': []})
    repo.record('e1-build', status='READY', workers=6, env_digest=ENV,
                manifest_path=manifest_rel, manifest_sha256=vc.file_sha256(manifest))
    repo.git('commit', '-qm', 'READY record with the manifest left outside its commit')

    result = repo.retry()

    assert repo.published() == base, result.stdout + result.stderr


def test_retry_blocks_prepare_when_the_local_g0_manifest_is_missing(retry_repo):
    repo = retry_repo
    base = repo.published()
    repo.record('prepare', verdict=None, identity={'test': True}, workers=6, environment={'digest': ENV},
                g0_manifest={'path': f'{vc.RUNS}/g0-manifest.json', 'sha256': '0' * 64})
    repo.git('commit', '-qm', 'prepare record awaiting publication')

    result = repo.retry()

    assert repo.published() == base
    assert 'g0 manifest changed' in result.stderr
