"""Regression cases from the independent review of V9-FAST6-1."""

import json
from pathlib import Path
from random import Random

import pytest

from analysis import tb_v3, tb_v3_fast6, v9_d1_runtime
from renju import Game
from rt30 import fast6
from rt30.treecore import build
from scripts import fast6_g0 as g0, fast6_g1 as g1, fast6_g2 as g2
from scripts.h7_timing import restore_fast_mode
from tests import test_fast6 as fixtures


def test_shadow_does_not_resume_dirty_rows_as_official(tmp_path, monkeypatch):
    positions = tmp_path / 'input.json'
    positions.write_text(json.dumps({'positions': [{'id': 'position', 'moves': [[7, 7]]}]}))
    journal = tmp_path / 'resume.jsonl'
    args = ['shadow', '--positions', str(positions), '--jsonl', str(journal)]
    git = {'git_commit': 'a' * 40, 'git_dirty': True}
    monkeypatch.setattr(g0, 'git_state', lambda: dict(git))
    monkeypatch.setattr(fast6, 'available', lambda: True)
    monkeypatch.setattr(g0, 'canonical_models', lambda *_: tb_v3.MODELS)
    monkeypatch.setattr(g0, '_init_shadow', lambda *_: None)

    def chunk(tasks):
        return [{**g0.new_shadow_stats(), 'id': t['id'], 'positions': [], 'searches': 1, 'lazy_native': 1}
                for t in tasks]

    monkeypatch.setattr(g0, '_shadow_chunk', chunk)
    assert g0.main([*args, '--allow-dirty', '--positions-out', str(tmp_path / 'dirty.gz')]) == 1
    git['git_dirty'] = False
    original_rows = journal.read_text()
    try:
        result = g0.main([*args, '--positions-out', str(tmp_path / 'clean.gz')])
    except SystemExit as exc:
        assert exc.code != 0
    else:
        assert result != 0 or journal.read_text() != original_rows


def test_resume_after_torn_jsonl_tail(tmp_path):
    journal = tmp_path / 'resume.jsonl'
    fingerprint = {'tool': 'v1'}
    row = {'id': 1, 'fingerprint': fingerprint}
    g0.append_jsonl(journal, row)
    with journal.open('a') as handle:
        handle.write('{"id":')
    resumed = {**row, 'id': 2}
    g0.append_jsonl(journal, resumed)
    assert g0.read_jsonl(journal, fingerprint, lambda item: item['id']) == {1: row, 2: resumed}


def test_build_without_tree_binary_digest_is_stale(tmp_path, monkeypatch):
    manifest = tmp_path / 'build_info.json'
    manifest.write_text(json.dumps({**build._expected(), 'modules': {}}))
    monkeypatch.setattr(build, 'INFO', manifest)
    assert build.stale() is not None


@pytest.mark.skipif(not fast6.available(), reason='requires the built tree core')
def test_lazy_only_guard_rejects_partial_candidate_patch(monkeypatch):
    from search import mcts_v321

    with restore_fast_mode():
        tb_v3_fast6.install(('lazy',))
        with monkeypatch.context() as patch:
            patch.setattr(mcts_v321, '_search_candidates_v321', fast6.search_candidates)
            with pytest.raises(RuntimeError):
                tb_v3_fast6.check_bound(('lazy',))


@pytest.mark.skipif(not fast6.available(), reason='requires the built tree core')
def test_v9_d1_runtime_guard_rejects_fast6_bindings():
    with restore_fast_mode():
        tb_v3_fast6.install()
        with pytest.raises(RuntimeError):
            v9_d1_runtime.check_runtime('cuda')


def test_g0_checks_skipped_expansions_diagnostic_presence():
    from analysis.puct_value_v1 import PUCTValueStats

    tree = {'omitted': 1, 'omitted_policy_nodes': 0}
    assert 'skipped_expansions' in g0.compare_stats(PUCTValueStats(), PUCTValueStats(), tree, 'uniform')


def test_lazy_preserves_value_call_order_through_childless_reexpansion():
    calls = []

    def value(game):
        calls.append((tuple(game.history), game.to_play))
        return fixtures.fake_value(game)

    game = fixtures.random_game(Random(9), 10)
    candidates = fixtures.fake_candidates(empty_every=2)
    roots = fixtures.fake_candidates()(game, 20, 2)
    frozen, frozen_stats, lazy, lazy_stats = fixtures.both(game, roots, 400, 'policy', candidates, value=value)
    assert lazy_stats.childless_reexpansions > 0
    assert frozen_stats.value_calls == lazy_stats.value_calls > 0
    assert calls[:frozen_stats.value_calls] == calls[frozen_stats.value_calls:]
    assert frozen[0] == lazy[0]
    assert g0.compare_trees(g0.root_of(frozen[1]), g0.root_of(lazy[1]))['mismatches'] == []


@pytest.mark.parametrize('difference', ['null_field', 'non_integer_counter'])
def test_g1_rejects_unapproved_record_differences(difference):
    recorded = fixtures.G1ToolTest().record()
    actual = fixtures.G1ToolTest().record()
    if difference == 'null_field':
        recorded['tree']['optional'] = None
    else:
        actual['tree']['nn_calls'] = float('nan')
    assert g1.compare(recorded, actual)['record']


@pytest.mark.parametrize('defect', ['missing_diagnostic', 'diagnostic_field_in_fast5', 'nonfinite_time'])
def test_g2_rejects_incomplete_or_invalid_measurements(defect):
    passes, identities = fixtures.G2ToolTest().passes()
    for mode in ('lazy', 'candidates'):
        identities[mode]['diagnostic_parts'] = [mode]
        for row in passes[mode][0]:
            row['diagnostic_parts'] = [mode]
    if defect == 'missing_diagnostic':
        del passes['candidates']
    elif defect == 'diagnostic_field_in_fast5':
        passes['fast5'][0][0]['diagnostic_parts'] = ['candidates']
    else:
        passes['fast6'][0][0]['plies'][0]['seconds'] = float('nan')
    assert g2.analyze(passes, identities)['verdict'] == 'G2_FAIL'


@pytest.mark.parametrize('defect', ['unknown_arena_runs', 'candidates_counts', 'nonfinite_ratio'])
def test_certification_rejects_inconsistent_gate_evidence(defect):
    fixture = fixtures.EvidenceTest()
    fixture.setUp()
    try:
        records = fixture.records()
        if defect == 'unknown_arena_runs':
            records['g1']['runs'] = {'unrelated.json': '0' * 64}
        elif defect == 'candidates_counts':
            records['g0_candidates']['counts']['random']['items'] = 1
        else:
            records['g2']['tree_ratio'] = float('nan')
        with pytest.raises(RuntimeError):
            fixture.check(records)
    finally:
        fixture.tearDown()


def test_random_position_preserves_the_sampled_stone_count(monkeypatch):
    class ScriptedRandom(Random):
        def randint(self, low, high):
            return next(draws)

    draws = iter((8, 0, 6, 0))
    play = Game.play
    abandoned = False

    def early_win(game, *move):
        nonlocal abandoned
        play(game, *move)
        if not abandoned and len(game.history) == 4:
            game.done = abandoned = True

    monkeypatch.setattr(Game, 'play', early_win)
    assert len(g0.random_position(ScriptedRandom(3)).history) == 8


def test_g0c_alternate_parameters_cover_exactly_ten_percent(monkeypatch):
    game = Game()
    game.play(7, 7)
    monkeypatch.setattr(g0, 'random_position', lambda _: game)
    chunk_size = 500
    alternates = sum(item['kind'] == 'random_other'
                     for chunk in range(g0.RANDOM_POSITIONS // chunk_size)
                     for item in g0.random_items(chunk, chunk_size))
    assert alternates == g0.RANDOM_POSITIONS // 10


def test_shadow_does_not_resume_rows_after_inputs_changed(tmp_path, monkeypatch):
    positions = tmp_path / g0.TIMING_POSITIONS
    positions.parent.mkdir(parents=True)
    original = json.dumps({'positions': [{'id': 'position', 'moves': [[7, 7]]}]})
    positions.write_text(original)
    journal = tmp_path / 'resume.jsonl'
    args = ['shadow', '--positions', str(positions), '--jsonl', str(journal)]
    monkeypatch.setattr(g0, 'ROOT', tmp_path)
    monkeypatch.setattr(g0, 'git_state', lambda: {'git_commit': 'a' * 40, 'git_dirty': False})
    monkeypatch.setattr(g0, 'check_runtime_files', lambda _: None)
    monkeypatch.setattr(g0, 'canonical_models', lambda *_: tb_v3.MODELS)
    monkeypatch.setattr(g0, '_init_shadow', lambda *_: None)
    calls = []

    def chunk(tasks):
        calls.append(tasks)
        if len(calls) == 1:
            positions.write_text(original + '\n')
        return [{**g0.new_shadow_stats(), 'id': t['id'], 'positions': [], 'searches': 1, 'lazy_native': 1}
                for t in tasks]

    monkeypatch.setattr(g0, '_shadow_chunk', chunk)
    assert g0.main([*args, '--positions-out', str(tmp_path / 'changed.gz')]) == 1
    positions.write_text(original)
    try:
        result = g0.main([*args, '--positions-out', str(tmp_path / 'restored.gz')])
    except SystemExit as exc:
        assert exc.code != 0
    else:
        assert result != 0 or len(calls) == 2


@pytest.mark.parametrize('defect', ['missing_candidates_fingerprint', 'missing_g1_rows', 'empty_module_digest'])
def test_evidence_rejects_missing_provenance_or_rows(defect):
    fixture = fixtures.EvidenceTest()
    fixture.setUp()
    try:
        records = fixture.records()
        if defect == 'missing_candidates_fingerprint':
            record = records['g0_candidates']
            record['tool_sha256'] = record.pop('fingerprint')['tool_sha256']
        elif defect == 'missing_g1_rows':
            records['g1']['rows'] = []
        else:
            record = records['g2']
            record['tree_core_build'] = {**record['tree_core_build'], 'modules': {'_tree_core.so': None}}
        with pytest.raises(RuntimeError):
            fixture.check(records)
    finally:
        fixture.tearDown()


def test_g2_rejects_nonfinite_aggregate_from_finite_ply_times():
    passes, identities = fixtures.G2ToolTest().passes()
    for row in passes['fast5'][0]:
        row['plies'][0]['seconds'] = 1e308
    assert g2.analyze(passes, identities)['verdict'] == 'G2_FAIL'


@pytest.mark.skipif(not fast6.available(), reason='requires the built tree core')
@pytest.mark.parametrize('entry', ['assemble', 'existing_agent'])
def test_fast6_refuses_v9_d1_beyond_factories(entry):
    from analysis import v9_d1
    from tests.test_h7_timing import FACTORIES

    args = (FACTORIES['policy'], FACTORIES['leaf'], 1, 8)
    with restore_fast_mode():
        existing = v9_d1.assemble(*args)
        tb_v3_fast6.install()
        with pytest.raises(RuntimeError, match='V9-D1'):
            if entry == 'assemble':
                v9_d1.assemble(*args)
            else:
                existing.select_move(Game())


def test_resume_preserves_complete_json_without_final_newline(tmp_path):
    journal = tmp_path / 'resume.jsonl'
    fingerprint = {'tool': 'v1'}
    first = {'id': 1, 'fingerprint': fingerprint}
    second = {'id': 2, 'fingerprint': fingerprint}
    journal.write_text(json.dumps(first))

    def key(row):
        return row['id']

    before = g0.read_jsonl(journal, fingerprint, key)
    g0.append_jsonl(journal, second)
    assert g0.read_jsonl(journal, fingerprint, key) == {**before, 2: second}


def test_g0c_selected_alternate_does_not_repeat_engine_parameters(monkeypatch):
    class EnginePair(Random):
        calls = 0

        def randint(self, low, high):
            self.calls += 1
            if self.calls == 1:
                return g0.ENGINE_LIMIT
            if self.calls == 2:
                return g0.ENGINE_RADIUS
            return low

    game = Game()
    game.play(7, 7)
    monkeypatch.setattr(g0, 'random_position', lambda _: game)
    monkeypatch.setattr(g0, 'alternates', lambda _: {0})
    monkeypatch.setattr(g0, 'Random', EnginePair)
    standard, alternate = g0.random_items(0, 1)
    assert (alternate['limit'], alternate['radius']) != (standard['limit'], standard['radius'])


@pytest.mark.skipif(not fast6.available(), reason='requires the built tree core')
def test_low_level_lazy_install_rejects_stale_tree_build(monkeypatch):
    monkeypatch.setattr(build, 'stale', lambda: 'test: module digest changed')
    with restore_fast_mode(), pytest.raises(RuntimeError, match='stale'):
        fast6.install(('lazy',))


def test_shadow_fingerprint_covers_the_bytes_used_to_build_tasks(tmp_path, monkeypatch):
    positions = tmp_path / g0.TIMING_POSITIONS
    positions.parent.mkdir(parents=True)
    original = json.dumps({'positions': [{'id': 'position', 'moves': [[7, 7]]}]})
    changed = json.dumps({'positions': [{'id': 'position', 'moves': [[6, 7]]}]})
    positions.write_text(original)
    journal = tmp_path / 'resume.jsonl'
    args = ['shadow', '--positions', str(positions), '--jsonl', str(journal)]
    monkeypatch.setattr(g0, 'ROOT', tmp_path)
    monkeypatch.setattr(g0, 'git_state', lambda: {'git_commit': 'a' * 40, 'git_dirty': False})
    monkeypatch.setattr(g0, 'check_runtime_files', lambda _: None)
    monkeypatch.setattr(g0, 'canonical_models', lambda *_: tb_v3.MODELS)
    monkeypatch.setattr(g0, '_init_shadow', lambda *_: None)
    read_text = Path.read_text
    calls = []

    def read_during_replacement(path, *args, **kwargs):
        if path != positions:
            return read_text(path, *args, **kwargs)
        path.write_text(changed)
        try:
            return read_text(path, *args, **kwargs)
        finally:
            path.write_text(original)

    def chunk(tasks):
        calls.extend(t['moves'] for t in tasks)
        return [{**g0.new_shadow_stats(), 'id': t['id'], 'positions': [], 'searches': 1, 'lazy_native': 1}
                for t in tasks]

    monkeypatch.setattr(g0, '_shadow_chunk', chunk)
    with monkeypatch.context() as read_patch:
        read_patch.setattr(Path, 'read_text', read_during_replacement)
        try:
            first = g0.main([*args, '--positions-out', str(tmp_path / 'first.gz')])
        except SystemExit as exc:
            first = exc.code
    try:
        second = g0.main([*args, '--positions-out', str(tmp_path / 'second.gz')])
    except SystemExit as exc:
        second = exc.code
    assert (first != 0 or [[6, 7]] not in calls) and (second != 0 or [[7, 7]] in calls)


@pytest.mark.parametrize('defect', ['g1_fingerprint_models', 'g1_seed_game_count', 'tree_module_extension'])
def test_evidence_rejects_impossible_writer_records(defect):
    fixture = fixtures.EvidenceTest()
    fixture.setUp()
    try:
        records = fixture.records()
        g1_record = records['g1']
        g1_record['fingerprint'].update(models=g1_record['models'], device=g1_record['device'])
        if defect == 'g1_fingerprint_models':
            g1_record['fingerprint']['models'] = 'stand-in'
        elif defect == 'g1_seed_game_count':
            for row in g1_record['rows'][1:]:
                row['run_sha256'] = g1_record['fingerprint']['runs'][1]
            g1_record['rows'][0]['run_sha256'] = g1_record['fingerprint']['runs'][0]
        else:
            records['g2']['tree_core_build'] = {
                **records['g2']['tree_core_build'], 'modules': {'_tree_core.txt': 'a' * 64},
            }
        with pytest.raises(RuntimeError):
            fixture.check(records)
    finally:
        fixture.tearDown()


def test_g2_rejects_zero_diagnostic_tree_time_like_evidence_checker():
    passes, identities = fixtures.G2ToolTest().passes()
    for row in passes['lazy'][0]:
        row['plies'][0]['seconds'] = 0.0
    assert g2.analyze(passes, identities)['verdict'] == 'G2_FAIL'


@pytest.mark.skipif(not fast6.available(), reason='requires the built tree core')
def test_v9_d1_guard_requires_every_loaded_entry(monkeypatch):
    from analysis import v9_d1

    with restore_fast_mode():
        tb_v3_fast6.install()
        with monkeypatch.context() as missing_entry:
            missing_entry.delattr(v9_d1.V9D1Agent, 'select_move')
            assert not fast6.v9_d1_guarded()
