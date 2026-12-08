"""V9-D1-FREEZE (docs/h7r/v9/V9-D1-FREEZE-draft.md §5): identity, manifest, certification, factory order, F1 tool."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from analysis import track_b_guard, v9_d1, v9_d1_frozen as vf, v9_d1_runtime as vr  # noqa: E402
import check_track_b_frozen as checker  # noqa: E402
import v9_d1_freeze_replay as f1  # noqa: E402

MANIFEST = ROOT / vf.CODE_MANIFEST


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _refreeze(monkeypatch):
    """Recompute FREEZE_HASH after a constant was patched, so the check reaches the part under test."""
    monkeypatch.setattr(vf, 'FREEZE_HASH', vf.freeze_hash())


def _tmp_root(tmp_path: Path) -> Path:
    """The files ``check_identity(root)`` reads from ``root``: engine sources, adoption records, manifest and code."""
    files = list(v9_d1.SOURCES) + [vf.CODE_MANIFEST] + list(track_b_guard.read_manifest(MANIFEST))
    for a in vf.ADOPTION.values():
        files += [a['contract'], a['judge']]
    for rel in dict.fromkeys(files):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    return tmp_path


# --- identity -----------------------------------------------------------------------------------------------------

def test_identity_holds_in_this_checkout():
    vf.check_identity()
    assert vf.freeze_hash() == vf.FREEZE_HASH
    assert vf.CANONICAL is False and vf.ENGINE_ID == v9_d1.ENGINE_ID == 'V9-D1'
    assert _sha(MANIFEST) == vf.CODE_MANIFEST_SHA256


def test_constants_match_the_engine_and_tb_v3():
    from analysis import tb_v3, tb_v3_fast5

    assert vf.ENGINE_HASH == v9_d1.engine_hash()
    assert vf.TB_V3_ENGINE_HASH == tb_v3.ENGINE_HASH
    assert vf.MODELS == dict(tb_v3.MODELS)
    assert vf.CERTIFIED == {'factor': 8, 'device': 'cuda', 'fast5_runtime_hash_cuda': tb_v3_fast5.runtime_hash('cuda')}


def test_a_changed_freeze_hash_is_refused(monkeypatch):
    monkeypatch.setattr(vf, 'FREEZE_HASH', '0' * 64)
    with pytest.raises(RuntimeError, match='freeze_hash'):
        vf.check_identity()


@pytest.mark.parametrize('name, value, match', [
    ('ENGINE_HASH', '1' * 64, 'engine_hash'),
    ('TB_V3_ENGINE_HASH', '2' * 64, 'base is not TB-V3'),
    ('MODELS', {**vf.MODELS, 'value_checkpoint_sha256': '3' * 64}, 'model constants'),
    ('CODE_MANIFEST_SHA256', '4' * 64, 'frozen code manifest'),
])
def test_a_changed_constant_is_refused_even_with_a_matching_freeze_hash(monkeypatch, name, value, match):
    monkeypatch.setattr(vf, name, value)
    _refreeze(monkeypatch)
    with pytest.raises(RuntimeError, match=match):
        vf.check_identity()


def test_a_changed_adoption_verdict_is_refused(monkeypatch):
    adoption = json.loads(json.dumps(vf.ADOPTION))
    adoption['V9-D-CONFIRM-1']['verdict'] = 'NOT_CONFIRMED'
    monkeypatch.setattr(vf, 'ADOPTION', adoption)
    _refreeze(monkeypatch)
    with pytest.raises(RuntimeError, match='does not give NOT_CONFIRMED'):
        vf.check_identity()


@pytest.mark.parametrize('which', ['contract', 'judge'])
def test_a_changed_adoption_record_is_refused(tmp_path, which):
    root = _tmp_root(tmp_path)
    path = root / vf.ADOPTION['V9-D-ARENA-1'][which]
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(RuntimeError, match=f'is not the V9-D-ARENA-1 {which}'):
        vf.check_adoption(root)


def test_a_changed_engine_source_is_refused(tmp_path):
    root = _tmp_root(tmp_path)
    vf.check_identity(root)  # the copy is the frozen engine
    path = root / 'src/analysis/v9_relevance.py'
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(RuntimeError, match='engine_hash'):
        vf.check_identity(root)


def test_a_changed_manifest_is_refused(tmp_path):
    root = _tmp_root(tmp_path)
    path = root / vf.CODE_MANIFEST
    text = path.read_text(encoding='utf-8')
    path.write_text(text.replace('src/analysis/e3_arms.py\n', ''), encoding='utf-8')
    with pytest.raises(RuntimeError, match='frozen code manifest'):
        vf.check_identity(root)


def test_a_changed_manifest_file_under_alternate_root_is_refused(tmp_path):
    """Review minor 2: changing or deleting a manifest member under ``root`` must fail ``check_identity(root)``."""
    root = _tmp_root(tmp_path)
    vf.check_identity(root)
    path = root / 'src/analysis/e3_arms.py'
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(RuntimeError, match='src/analysis/e3_arms.py'):
        vf.check_identity(root)
    path.unlink()
    with pytest.raises(RuntimeError, match='src/analysis/e3_arms.py'):
        vf.check_identity(root)


def test_check_code_reports_a_changed_or_missing_file(tmp_path):
    lines = MANIFEST.read_text(encoding='utf-8').splitlines()
    body = [x for x in lines if x and not x.startswith('#')]
    digest, name = body[0].split(maxsplit=1)
    changed = tmp_path / 'changed.sha256'
    changed.write_text('\n'.join([f'{"0" * 64}  {name}'] + body[1:]) + '\n', encoding='utf-8')
    assert track_b_guard.check_code(changed) == [name]
    missing = tmp_path / 'missing.sha256'
    missing.write_text('\n'.join(body + [f'{digest}  src/analysis/no_such_file.py']) + '\n', encoding='utf-8')
    assert track_b_guard.check_code(missing) == ['src/analysis/no_such_file.py']


# --- manifest -----------------------------------------------------------------------------------------------------

def _manifest_files() -> list[str]:
    return list(track_b_guard.read_manifest(MANIFEST))


def test_manifest_holds_the_lazy_imports_and_not_the_identity_file():
    files = set(_manifest_files())
    for rel in ('src/analysis/v9_d1.py', 'src/analysis/v9_relevance.py', 'src/analysis/e3_arms.py',
                'src/analysis/tb_v3_net.py', 'src/analysis/tb_v3_fast5.py', 'src/rt30/fast5.py',
                'src/analysis/tb_v3.py', 'src/analysis/v9_d1_runtime.py', 'src/analysis/track_b_guard.py'):
        assert rel in files, rel
    assert 'src/analysis/v9_d1_frozen.py' not in files
    assert set(track_b_guard.read_manifest(ROOT / 'tests/tb_v3_frozen.sha256')) - {'src/analysis/tb_v3.py'} <= files


def _module_file(module: str) -> str | None:
    base = ROOT.joinpath('src', *module.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.is_file():
            return candidate.relative_to(ROOT).as_posix()
    return None


def imported_modules(rel: str) -> set[str]:
    """Every module a file imports, at the top or inside a function, relative imports resolved."""
    parts = list(Path(rel).relative_to('src').with_suffix('').parts)
    package = parts[:-1]
    out = set()
    for node in ast.walk(ast.parse((ROOT / rel).read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names = alias.name.split('.')
                out |= {'.'.join(names[:i]) for i in range(1, len(names) + 1)}
        elif isinstance(node, ast.ImportFrom):
            base = (package[:len(package) - (node.level - 1)] if node.level else []) + \
                (node.module.split('.') if node.module else [])
            out |= {'.'.join(base[:i]) for i in range(1, len(base) + 1)}
            out |= {'.'.join(base + [alias.name]) for alias in node.names}
    return out


def test_no_manifest_file_imports_a_repository_module_left_out_of_the_manifest():
    """The gap the freeze closed: a module imported only inside a function (``e3_arms``) was in no hash."""
    files = set(_manifest_files())
    allowed = set(checker.EXCLUDE_V9_D1)
    missing = {}
    for rel in sorted(files):
        if not rel.endswith('.py'):
            continue
        for module in imported_modules(rel):
            target = _module_file(module)
            if target and target not in files and target not in allowed:
                missing.setdefault(target, []).append(rel)
    assert missing == {}


def test_the_ast_scan_sees_imports_inside_functions():
    found = imported_modules('src/analysis/v9_d1.py')
    assert {'analysis.e3_arms', 'analysis.tb_v3_net', 'analysis.tb_v3_fast5', 'rt30.fast5'} <= found


def test_manifest_equals_the_import_closure():
    pytest.importorskip('torch')
    try:
        closure = checker.closure('v9-d1')
    except Exception as exc:  # the native build is needed for the fast4 / fast5 install
        pytest.skip(f'closure not computable here: {exc}')
    assert sorted(closure) == sorted(_manifest_files())


# --- runtime and certification ------------------------------------------------------------------------------------

def test_runtime_hash_binds_the_identity_file(tmp_path, monkeypatch):
    before = vr.runtime_hash('cuda')
    assert before != vr.runtime_hash('cpu')
    copy = tmp_path / 'v9_d1_frozen.py'
    copy.write_bytes((ROOT / 'src/analysis/v9_d1_frozen.py').read_bytes() + b' ')
    monkeypatch.setattr(vr, '_IDENTITY_FILE', copy)
    assert vr.runtime_hash('cuda') != before


@pytest.mark.parametrize('factor, device', [(8, 'cuda'), (8, 'cuda:0')])
def test_certified_scope(factor, device):
    assert vr.certification(factor, device, allow_uncertified=False) == {'certified': True, 'factor': 8,
                                                                          'device': 'cuda'}


@pytest.mark.parametrize('factor, device', [(1, 'cuda'), (8, 'cpu'), (2, 'cpu')])
def test_outside_the_certified_scope_is_refused_unless_opted_in(factor, device):
    with pytest.raises(ValueError, match='allow_uncertified=True'):
        vr.certification(factor, device, allow_uncertified=False)
    cert = vr.certification(factor, device, allow_uncertified=True)
    assert cert['certified'] is False and cert['factor'] == factor


def test_allow_uncertified_must_be_a_bool():
    with pytest.raises(TypeError):
        vr.certification(8, 'cuda', allow_uncertified=1)
    with pytest.raises(TypeError):
        vr.make_v9_d1_frozen_agent('p', 'v', 1, allow_uncertified='yes')


def _fake_factory(monkeypatch, *, models=None, runtime_fails=False):
    calls = []
    monkeypatch.setattr(vf, 'check_identity', lambda *a: calls.append('identity'))

    def loaded(p, v, device):
        calls.append(('load', p, v, device))
        return 'POLICY', 'LEAF'

    def not_this_cache(*a):
        raise AssertionError('the frozen factory must not use v9_d1._loaded (path-keyed cache)')

    def check_models(policy, leaf, p, v):
        calls.append('models')
        return dict(vf.MODELS) if models is None else models

    def check_runtime(device):
        calls.append('runtime')
        if runtime_fails:
            raise RuntimeError('runtime refused')
        return 'R' * 64

    def assemble(policy, leaf, seed, factor):
        calls.append(('assemble', policy, leaf, seed, factor))
        return SimpleNamespace()

    from analysis import tb_v3_net
    monkeypatch.setattr(vr, 'load_models', loaded)
    monkeypatch.setattr(v9_d1, '_loaded', not_this_cache)
    monkeypatch.setattr(tb_v3_net, 'check_models', check_models)
    monkeypatch.setattr(vr, 'check_runtime', check_runtime)
    monkeypatch.setattr(v9_d1, 'assemble', assemble)
    return calls


def test_factory_checks_in_order_and_records_its_identity(monkeypatch):
    calls = _fake_factory(monkeypatch)
    agent = vr.make_v9_d1_frozen_agent('p.pt', 'v.pt', 77)
    assert calls == ['identity', ('load', 'p.pt', 'v.pt', 'cuda'), 'models', 'runtime',
                     ('assemble', 'POLICY', 'LEAF', 77, 8)]
    assert agent.engine_id == 'V9-D1' and agent.engine_hash == vf.ENGINE_HASH and agent.freeze_hash == vf.FREEZE_HASH
    assert agent.models == vf.MODELS and agent.runtime_hash == 'R' * 64
    assert agent.certification == {'certified': True, 'factor': 8, 'device': 'cuda'}


def test_factory_refuses_other_models_before_the_runtime(monkeypatch):
    calls = _fake_factory(monkeypatch, models={**vf.MODELS, 'policy_checkpoint_sha256': '5' * 64})
    with pytest.raises(ValueError, match='canonical pair'):
        vr.make_v9_d1_frozen_agent('p.pt', 'v.pt', 1)
    assert 'runtime' not in calls


def test_factory_refuses_a_bad_runtime_before_assembly(monkeypatch):
    calls = _fake_factory(monkeypatch, runtime_fails=True)
    with pytest.raises(RuntimeError, match='runtime refused'):
        vr.make_v9_d1_frozen_agent('p.pt', 'v.pt', 1)
    assert not any(isinstance(c, tuple) and c[0] == 'assemble' for c in calls)


def test_factory_refuses_uncertified_scope_unless_opted_in(monkeypatch):
    calls = _fake_factory(monkeypatch)
    with pytest.raises(ValueError, match='certified at S400 on cuda only'):
        vr.make_v9_d1_frozen_agent('p.pt', 'v.pt', 1, device='cpu')
    assert not any(isinstance(c, tuple) and c[0] == 'assemble' for c in calls)
    agent = vr.make_v9_d1_frozen_agent('p.pt', 'v.pt', 1, device='cpu', factor=1, allow_uncertified=True)
    assert agent.certification == {'certified': False, 'factor': 1, 'device': 'cpu'}


def test_factory_has_no_candidate_model_path():
    import inspect

    params = inspect.signature(vr.make_v9_d1_frozen_agent).parameters
    assert 'require_canonical_models' not in params
    assert params['allow_uncertified'].default is False and params['factor'].default == 8


# --- checker ------------------------------------------------------------------------------------------------------

# --- F1 replay tool -----------------------------------------------------------------------------------------------

MOVES = [[7, 7], [0, 0], [7, 9], [0, 2], [9, 7], [0, 4], [11, 3], [0, 6]]


def _row(pair: int, colour: str, key=None, moves=MOVES, first=2) -> dict:
    tested_parity = 0 if colour == 'black' else 1
    times = [{'ply': p, 'side': 'tested' if p % 2 == tested_parity else 'opponent', 'route': 'tree',
              'd1': {'route': 'tree', 'final': moves[p]} if p % 2 == tested_parity else None}
             for p in range(first, len(moves))]
    return {'key': key or f'k{pair}{colour[0]}', 'pair': pair, 'tested_color': colour, 'seed': 1000 + pair,
            'moves': moves, 'move_times': times, 'illegal': None, 'truncated': False}


class _ScriptedAgent:
    def __init__(self, moves, wrong_at=None, route='tree'):
        self.moves, self.wrong_at, self.route = moves, wrong_at, route
        self.diagnostics = SimpleNamespace(v8_route=route)
        self.runtime_hash = 'H' * 64
        self.certification = {'certified': True, 'factor': 8, 'device': 'cuda'}
        self.calls = []

    def select_move(self, game):
        ply = len(game.history)
        self.calls.append(ply)
        return (14, 14) if ply == self.wrong_at else tuple(self.moves[ply])


def test_select_sample_takes_the_smallest_pairs_both_colours():
    rows = [_row(p, c) for p in (9, 3, 1, 7, 5, 2, 4) for c in ('white', 'black')]
    sample = f1.select_sample(rows, 5)
    assert [(r['pair'], r['tested_color']) for r in sample] == [(p, c) for p in (1, 2, 3, 4, 5)
                                                                 for c in ('black', 'white')]
    with pytest.raises(SystemExit, match='one game per colour'):
        f1.select_sample([r for r in rows if not (r['pair'] == 2 and r['tested_color'] == 'white')], 5)


def test_replay_game_calls_only_at_tested_turns_with_the_arena_seed():
    from run_mcts_v8_benchmark import derive_seed

    seeds, agents = [], []

    def make(seed):
        seeds.append(seed)
        agents.append(_ScriptedAgent(MOVES))
        return agents[-1]

    out = f1.replay_game(_row(3, 'black'), make)
    assert seeds == [derive_seed(1003, 'tested')]
    assert agents[0].calls == [2, 4, 6]
    assert out['tested_moves'] == 3 and out['mismatches'] == [] and out['routes'] == {'tree': 3}
    out = f1.replay_game(_row(3, 'white'), lambda s: _ScriptedAgent(MOVES))
    assert out['tested_moves'] == 3  # plies 3, 5, 7


def test_replay_game_detects_a_move_or_route_mismatch():
    out = f1.replay_game(_row(1, 'black'), lambda s: _ScriptedAgent(MOVES, wrong_at=4))
    assert [(m['ply'], m['replayed']) for m in out['mismatches']] == [(4, [14, 14])]
    out = f1.replay_game(_row(1, 'black'), lambda s: _ScriptedAgent(MOVES, route='stage4'))
    assert len(out['mismatches']) == 3 and out['mismatches'][0]['replayed_route'] == 'stage4'


def test_load_models_never_reuses_weights_from_other_files(tmp_path, monkeypatch):
    """Review major 1: a candidate cached by path (``v9_d1._loaded``) must not be served after the canonical files
    are restored at that path; the frozen cache only admits models loaded from canonical files."""
    from analysis import tb_v3_net
    from hybrid import h4_policy, h6_value_leaf

    vr._MODELS.clear()
    loads, files = [], {'now': dict(vf.MODELS)}
    monkeypatch.setattr(tb_v3_net, 'model_identity', lambda p, v: dict(files['now']))
    monkeypatch.setattr(h4_policy, 'RootPolicy', lambda path, threads=None: loads.append(('p', path)) or 'P')
    monkeypatch.setattr(h6_value_leaf, 'ValueLeaf',
                        lambda path, device=None, threads=None, expected_sha256=1: loads.append(('v', path)) or 'V')
    candidate = {**vf.MODELS, 'policy_checkpoint_sha256': '9' * 64}
    files['now'] = candidate
    with pytest.raises(ValueError, match='not the canonical pair'):
        vr.load_models('p.pt', 'v.pt', 'cuda')
    assert loads == [] and vr._MODELS == {}
    files['now'] = dict(vf.MODELS)
    assert vr.load_models('p.pt', 'v.pt', 'cuda') == ('P', 'V')
    assert vr.load_models('p.pt', 'v.pt', 'cuda') == ('P', 'V') and len(loads) == 2  # loaded once
    files['now'] = candidate  # the file at the path is swapped after loading: refused, cache not served
    with pytest.raises(ValueError, match='not the canonical pair'):
        vr.load_models('p.pt', 'v.pt', 'cuda')
    vr._MODELS.clear()


def test_load_models_refuses_a_file_swapped_while_loading(monkeypatch):
    from analysis import tb_v3_net
    from hybrid import h4_policy, h6_value_leaf

    vr._MODELS.clear()
    seen = iter([dict(vf.MODELS), {**vf.MODELS, 'value_checkpoint_sha256': '9' * 64}])
    monkeypatch.setattr(tb_v3_net, 'model_identity', lambda p, v: next(seen))
    monkeypatch.setattr(h4_policy, 'RootPolicy', lambda path, threads=None: 'P')
    monkeypatch.setattr(h6_value_leaf, 'ValueLeaf', lambda path, device=None, threads=None, expected_sha256=1: 'V')
    with pytest.raises(ValueError, match='changed while it was loaded'):
        vr.load_models('p.pt', 'v.pt', 'cuda')
    assert vr._MODELS == {}


def test_judge_needs_every_game_no_mismatch_one_runtime_and_certified():
    good = {'key': 'k', 'tested_moves': 3, 'mismatches': [], 'd1_diffs': 0, 'routes': {'tree': 3}, 'runtime_hash': 'H',
            'certification': {'certified': True}}
    assert f1.judge([good] * 4, 4)['verdict'] == 'F1_PASS'
    assert f1.judge([good] * 3, 4)['verdict'] == 'F1_FAIL'
    assert f1.judge([good] * 3 + [{**good, 'mismatches': [{'ply': 1}]}], 4)['verdict'] == 'F1_FAIL'
    assert f1.judge([good] * 3 + [{**good, 'runtime_hash': 'X'}], 4)['verdict'] == 'F1_FAIL'
    assert f1.judge([good] * 3 + [{**good, 'certification': {'certified': False}}], 4)['verdict'] == 'F1_FAIL'


def _write_stage(root: Path, stage: str, rows: list[dict], *, sha=None, contract=None) -> dict:
    """A stage record and its JSONL under ``root``; returns their pin (``INPUTS`` entry)."""
    jsonl = root / f'runs/h7r/V9-D-CONFIRM-1/{stage}.jsonl'
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    rel = jsonl.relative_to(root).as_posix()
    rec = {'contract_id': 'V9-D-CONFIRM-1',
           'contract_file_sha256': contract or vf.ADOPTION['V9-D-CONFIRM-1']['contract_sha256'],
           'env_digest': 'arena-env', 'games': {'jsonl': rel, 'sha256': sha or _sha(jsonl), 'games': len(rows)}}
    path = root / f1.CONFIRM / f'{stage}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec), encoding='utf-8')
    return {'record': path.relative_to(root).as_posix(), 'record_sha256': _sha(path), 'jsonl': rel,
            'jsonl_sha256': _sha(jsonl)}


def _stages(root: Path, pairs=7) -> dict:
    return {stage: _write_stage(root, stage, [_row(p, c, key=f'{stage}-{p}{c[0]}') for p in range(1, pairs + 1)
                                              for c in ('black', 'white')]) for stage in f1.STAGES}


def test_inputs_are_pinned_to_the_adopted_arena_records():
    assert set(f1.INPUTS) == set(f1.STAGES)
    for stage, pin in f1.INPUTS.items():
        rec = json.loads((ROOT / pin['record']).read_text(encoding='utf-8'))
        assert _sha(ROOT / pin['record']) == pin['record_sha256']
        assert rec['games']['jsonl'] == pin['jsonl'] and rec['games']['sha256'] == pin['jsonl_sha256']
        assert rec['contract_file_sha256'] == vf.ADOPTION['V9-D-CONFIRM-1']['contract_sha256']


def test_load_stage_refuses_games_other_than_the_recorded_ones(tmp_path):
    rows = [_row(p, c) for p in range(1, 6) for c in ('black', 'white')]
    pin = _write_stage(tmp_path, 'arena-a', rows)
    _write_stage(tmp_path, 'arena-a', rows, sha='8' * 64)  # the record now names other games
    with pytest.raises(SystemExit, match='not the pinned stage record'):
        f1.load_stage(tmp_path, 'arena-a', {'arena-a': pin})


def test_load_stage_refuses_a_replaced_record_and_jsonl_pair(tmp_path):
    """Review major 2: a consistent record + JSONL pair that is not the pinned one is refused."""
    rows = [_row(p, c) for p in range(1, 6) for c in ('black', 'white')]
    pin = _write_stage(tmp_path, 'arena-a', rows)
    other = [_row(p, c, moves=MOVES[:6]) for p in range(1, 6) for c in ('black', 'white')]
    _write_stage(tmp_path, 'arena-a', other)  # record and games replaced together, consistent with each other
    with pytest.raises(SystemExit, match='not the pinned stage record'):
        f1.load_stage(tmp_path, 'arena-a', {'arena-a': pin})
    with pytest.raises(SystemExit, match='not the pinned stage record'):
        f1.load_stage(tmp_path, 'arena-a')  # the real pins


def test_load_stage_refuses_a_record_of_another_contract(tmp_path):
    rows = [_row(p, c) for p in range(1, 6) for c in ('black', 'white')]
    pin = _write_stage(tmp_path, 'arena-a', rows, contract='a' * 64)
    with pytest.raises(SystemExit, match='adopted V9-D-CONFIRM-1 contract'):
        f1.load_stage(tmp_path, 'arena-a', {'arena-a': pin})


def _synthetic_sample() -> dict:
    return {stage: tuple((f'{stage}-{p}{c[0]}', 3) for p in range(1, f1.PAIRS_PER_SUITE + 1)
                         for c in ('black', 'white'))
            for stage in f1.STAGES}


def _args(root: Path, task, inputs, sample=None) -> SimpleNamespace:
    return SimpleNamespace(root=str(root), device='cuda', policy='p.pt', value='v.pt', out=f1.OUT, for_tests=True,
                           task_for_tests=task, inputs=inputs, sample=sample)


def _passing_run(tmp_path, monkeypatch, wrong_key=None):
    pins = _stages(tmp_path)
    sample = _synthetic_sample()
    monkeypatch.setattr(vf, 'check_identity', lambda *a: None)
    monkeypatch.setattr(f1, 'git_state', lambda root: {'commit': 'c' * 40, 'dirty': False})
    runtime = vr.runtime_hash('cuda')

    def task(item):
        row, _ = item
        wrong = 5 if row['key'] == wrong_key else None  # white: tested plies 3, 5, 7
        return {**f1.replay_game(row, lambda s: _ScriptedAgent(MOVES, wrong_at=wrong)), 'runtime_hash': runtime}

    return f1.run(_args(tmp_path, task, pins, sample)), pins, sample


def test_pinned_sample_has_twenty_distinct_games_and_361_moves():
    assert set(f1.SAMPLE) == set(f1.STAGES)
    assert len(f1.SAMPLE['arena-a']) == 10 and len(f1.SAMPLE['arena-b']) == 10
    assert sum(n for _, n in f1.SAMPLE['arena-a']) == 233
    assert sum(n for _, n in f1.SAMPLE['arena-b']) == 128
    keys = [k for s in f1.STAGES for k, _ in f1.SAMPLE[s]]
    assert len(keys) == len(set(keys)) == f1.GAMES == 20
    assert sum(n for s in f1.STAGES for _, n in f1.SAMPLE[s]) == 361


def test_load_stage_parses_the_pinned_record_bytes_and_carries_env_digest(tmp_path, monkeypatch):
    stage = 'arena-a'
    rows = [_row(p, c) for p in range(1, 6) for c in ('black', 'white')]
    pin = _write_stage(tmp_path, stage, rows)
    rec_path = tmp_path / pin['record']
    replaced_rec = json.loads(rec_path.read_text(encoding='utf-8'))
    replaced_rec['env_digest'] = 'swapped-env'
    replacement = rec_path.with_suffix('.replacement')
    replacement.write_text(json.dumps(replaced_rec), encoding='utf-8')
    read_bytes = Path.read_bytes

    def replace_after_read(path):
        data = read_bytes(path)
        if path == rec_path and replacement.exists():
            replacement.replace(rec_path)
        return data

    monkeypatch.setattr(Path, 'read_bytes', replace_after_read)
    inputs, loaded = f1.load_stage(tmp_path, stage, {stage: pin})
    assert loaded == rows and inputs['env_digest'] == 'arena-env'


def test_run_writes_the_record_once(tmp_path, monkeypatch):
    rec, pins, sample = _passing_run(tmp_path, monkeypatch)
    assert rec['verdict'] == 'F1_PASS' and rec['games'] == 20 and rec['tested_moves'] == 60
    assert rec['sample']['keys'][:2] == ['arena-a-1b', 'arena-a-1w'] and len(rec['sample']['keys']) == 20
    assert [g['key'] for g in rec['per_game']] == rec['sample']['keys']
    assert 'env_digest' not in rec['inputs']['arena-a']
    saved = json.loads((tmp_path / f1.OUT).read_text(encoding='utf-8'))
    assert saved['inputs']['arena-b']['jsonl_sha256'] == _sha(tmp_path / 'runs/h7r/V9-D-CONFIRM-1/arena-b.jsonl')
    assert saved['tool_sha256'] == f1.tool_sha256()
    f1.check_record(saved, runtime_hash=vr.runtime_hash('cuda'), pinned=pins, sample=sample)
    with pytest.raises(SystemExit, match='never overwritten'):
        f1.run(_args(tmp_path, None, pins, sample))


def test_run_refuses_sample_mismatch(tmp_path, monkeypatch):
    pins = _stages(tmp_path)
    monkeypatch.setattr(vf, 'check_identity', lambda *a: None)
    monkeypatch.setattr(f1, 'git_state', lambda root: {'commit': 'c' * 40, 'dirty': False})
    bad_count = _synthetic_sample()
    bad_count['arena-a'] = ((bad_count['arena-a'][0][0], 4),) + bad_count['arena-a'][1:]
    with pytest.raises(SystemExit, match='pinned sample'):
        f1.run(_args(tmp_path, None, pins, bad_count))
    swapped = _synthetic_sample()
    swapped['arena-b'] = (swapped['arena-b'][1], swapped['arena-b'][0]) + swapped['arena-b'][2:]
    with pytest.raises(SystemExit, match='pinned sample'):
        f1.run(_args(tmp_path, None, pins, swapped))


def test_run_fails_on_one_mismatch(tmp_path, monkeypatch):
    rec, pins, sample = _passing_run(tmp_path, monkeypatch, wrong_key='arena-b-3w')
    assert rec['verdict'] == 'F1_FAIL' and rec['mismatch_count'] == 1
    assert rec['mismatches'][0]['key'] == 'arena-b-3w' and rec['mismatches'][0]['ply'] == 5
    with pytest.raises(RuntimeError, match='format or verdict'):
        f1.check_record(rec, runtime_hash=vr.runtime_hash('cuda'), pinned=pins, sample=sample)


def _forged(rec: dict, **over) -> dict:
    out = json.loads(json.dumps(rec))
    out.update(over)
    return out


def test_checker_rechecks_every_condition_not_only_the_verdict(tmp_path, monkeypatch):
    """Review major 3: a record that says F1_PASS but has 1 game, a mismatch count, other inputs or another tool,
    runtime, sample or tree is refused."""
    rec, pins, sample = _passing_run(tmp_path, monkeypatch)
    monkeypatch.setattr(f1, 'INPUTS', pins)
    monkeypatch.setattr(f1, 'SAMPLE', sample)
    path = tmp_path / 'replay.json'
    assert checker.check_v9_d1_replay(path).startswith('pending')
    path.write_text(json.dumps(rec), encoding='utf-8')
    assert checker.check_v9_d1_replay(path) == 'F1_PASS, 20 games, 60 V9-D1 moves'
    one = _forged(rec, games=1, tested_moves=3, per_game=rec['per_game'][:1])
    one['sample'] = {**rec['sample'], 'keys': rec['sample']['keys'][:1]}
    reordered = _forged(rec, per_game=[rec['per_game'][1], rec['per_game'][0]] + rec['per_game'][2:])
    reordered['sample'] = {**rec['sample'], 'keys': [rec['sample']['keys'][1], rec['sample']['keys'][0]]
                           + rec['sample']['keys'][2:]}
    shifted_moves = _forged(rec, per_game=[{**rec['per_game'][0], 'tested_moves': 4},
                                           {**rec['per_game'][1], 'tested_moves': 2}] + rec['per_game'][2:])
    other_inputs = json.loads(json.dumps(rec['inputs']))
    other_inputs['arena-a']['jsonl_sha256'] = '0' * 64
    forged = [
        one,
        reordered,
        shifted_moves,
        _forged(rec, routes={'tree': 59}),
        _forged(rec, mismatch_count=1),
        _forged(rec, per_game=[{**rec['per_game'][0], 'mismatches': 1}] + rec['per_game'][1:]),
        _forged(rec, tested_moves=61),
        _forged(rec, per_game=[{**rec['per_game'][0], 'certified': False}] + rec['per_game'][1:]),
        _forged(rec, inputs=other_inputs),
        _forged(rec, tool_sha256='0' * 64),
        _forged(rec, runtime_hash='6' * 64),
        _forged(rec, runtime_hashes=[rec['runtime_hash'], '6' * 64]),
        _forged(rec, freeze_hash='7' * 64),
        _forged(rec, git={'commit': 'c' * 40, 'dirty': True}),
        _forged(rec, verdict='F1_FAIL'),
    ]
    for bad in forged:
        path.write_text(json.dumps(bad), encoding='utf-8')
        with pytest.raises(RuntimeError, match='not an F1_PASS'):
            checker.check_v9_d1_replay(path)


def test_run_uses_verified_env_digest_without_rereading_record(tmp_path, monkeypatch):
    pins = _stages(tmp_path)
    sample = _synthetic_sample()
    monkeypatch.setattr(vf, 'check_identity', lambda *a: None)
    monkeypatch.setattr(f1, 'git_state', lambda root: {'commit': 'c' * 40, 'dirty': False})
    runtime = vr.runtime_hash('cuda')
    rec_a = tmp_path / pins['arena-a']['record']

    def task(item):
        row, _ = item
        if rec_a.exists():  # mutate on disk after load_stage: run() must keep the verified env_digest
            rec_a.write_text(json.dumps({'env_digest': 'tests'}), encoding='utf-8')
        return {**f1.replay_game(row, lambda s: _ScriptedAgent(MOVES)), 'runtime_hash': runtime}

    rec = f1.run(_args(tmp_path, task, pins, sample))
    assert rec['verdict'] == 'F1_PASS'
    assert rec['env_equal_to_arena'] == {'arena-a': False, 'arena-b': False}


def test_checker_reports_pending_status_and_exit_zero_when_replay_missing(tmp_path, monkeypatch, capsys):
    """Review minor 1: absent F1 record prints status PENDING (not PASS) and exits 0."""
    missing = tmp_path / 'replay.json'
    real_check = checker.check_v9_d1_replay
    monkeypatch.setattr(checker, 'check_v9_d1_replay', lambda: real_check(missing))
    rc = checker.main(['--no-models'])
    out = capsys.readouterr().out
    assert rc == 0
    lines = [line for line in out.splitlines() if 'v9-d1 replay' in line]
    assert len(lines) == 1 and lines[0].startswith('PENDING  v9-d1 replay')
    assert 'pending: no F1 record' in lines[0]
    assert out.splitlines()[-1] == 'Track B frozen checks PASS'


def test_load_stage_parses_the_pinned_jsonl_bytes(tmp_path, monkeypatch):
    stage = 'arena-a'
    rows = [_row(p, c) for p in range(1, 6) for c in ('black', 'white')]
    pin = _write_stage(tmp_path, stage, rows)
    jsonl = tmp_path / pin['jsonl']
    replacement = jsonl.with_suffix('.replacement')
    replacement.write_text(''.join(json.dumps({**r, 'seed': r['seed'] + 1}) + '\n' for r in rows), encoding='utf-8')
    read_bytes = Path.read_bytes

    def replace_after_read(path):
        data = read_bytes(path)
        if path == jsonl and replacement.exists():
            replacement.replace(jsonl)
        return data

    monkeypatch.setattr(Path, 'read_bytes', replace_after_read)
    try:
        _, loaded = f1.load_stage(tmp_path, stage, {stage: pin})
    except (RuntimeError, SystemExit):
        return
    assert loaded == rows


def test_checker_rejects_twenty_games_from_outside_the_pinned_sample(tmp_path):
    runtime = vr.runtime_hash('cuda')
    keys = [f'unrelated-{i}' for i in range(f1.GAMES)]
    env = 'a' * 64
    rec = {
        'format': f1.FORMAT, 'verdict': 'F1_PASS', 'engine_id': vf.ENGINE_ID, 'engine_hash': vf.ENGINE_HASH,
        'freeze_hash': vf.FREEZE_HASH, 'code_manifest_sha256': vf.CODE_MANIFEST_SHA256,
        'identity_sha256': vr.identity_sha256(), 'runtime_hash': runtime, 'runtime_hashes': [runtime],
        'device': 'cuda', 'factor': 8, 'tool_sha256': f1.tool_sha256(), 'env_digest': env,
        'git': {**f1.git_state(ROOT), 'dirty': False},
        'inputs': {stage: {**pin, 'games': 1200} for stage, pin in f1.INPUTS.items()},
        'sample': {'keys': keys, 'rule': '5 smallest pairs per suite, both colours'},
        'per_game': [{'key': k, 'tested_moves': 1, 'mismatches': 0, 'd1_diffs': 0, 'certified': True} for k in keys],
        'games': f1.GAMES, 'tested_moves': f1.GAMES, 'routes': {'tree': f1.GAMES},
        'mismatch_count': 0, 'mismatches': [], 'd1_diffs': 0,
    }
    path = tmp_path / 'replay.json'
    path.write_text(json.dumps(rec), encoding='utf-8')
    with pytest.raises(RuntimeError, match='not an F1_PASS'):
        checker.check_v9_d1_replay(path)


def test_regression_frozen_factory_uses_canonical_policy_bytes_after_path_replacement(tmp_path, monkeypatch):
    from analysis import tb_v3_net
    from hybrid import h4_policy, h6_value_leaf
    from model.config import ModelConfig

    policy_path, value_path = tmp_path / 'policy.pt', tmp_path / 'value.pt'
    policy_path.write_bytes(b'candidate policy')
    value_path.write_bytes(b'canonical value')
    policy_path.with_suffix('.json').write_text(json.dumps({
        'policy_trained': True, 'value_trained': False, 'config': tb_v3_net.ARCHITECTURE,
    }), encoding='utf-8')
    value_path.with_name('best.json').write_text(json.dumps({
        'stage': 'H6-2a', 'value_trained': True, 'trunk_frozen': True, 'policy_head_frozen': True,
        'parent_h3_checkpoint_sha256': vf.MODELS['policy_checkpoint_sha256'],
        'model_config': tb_v3_net.ARCHITECTURE,
    }), encoding='utf-8')

    class Net:
        def __init__(self, path, config: ModelConfig, device):
            self.config = config
            self.weights = Path(path).read_bytes()

        def eval(self):
            return self

    monkeypatch.setattr(h4_policy, 'load_checkpoint', Net)
    monkeypatch.setattr(h6_value_leaf, 'load_checkpoint', Net)
    monkeypatch.setattr(v9_d1, '_MODELS', {})
    monkeypatch.setattr(vf, 'check_identity', lambda: None)
    monkeypatch.setattr(vr, 'check_runtime', lambda device: 'runtime')
    monkeypatch.setattr(v9_d1, 'assemble', lambda policy, leaf, seed, factor: SimpleNamespace(policy=policy))

    old_policy, _ = v9_d1._loaded(str(policy_path), str(value_path), 'cpu')
    assert old_policy.model.weights == b'candidate policy'
    policy_path.write_bytes(b'canonical policy')
    monkeypatch.setattr(vf, 'MODELS', tb_v3_net.model_identity(policy_path, value_path))
    try:
        agent = vr.make_v9_d1_frozen_agent(str(policy_path), str(value_path), 1, device='cpu', allow_uncertified=True)
    except (RuntimeError, ValueError):
        return
    assert agent.policy.model.weights == b'canonical policy'


def test_regression_f1_input_rejects_replacement_stage_and_matching_jsonl(tmp_path):
    rows = [_row(p, c) for p in range(5) for c in ('black', 'white')]
    _write_stage(tmp_path, 'arena-a', rows)
    with pytest.raises((RuntimeError, SystemExit)):
        f1.load_stage(tmp_path, 'arena-a')


def test_regression_f1_checker_rejects_incomplete_evidence(tmp_path):
    rec = {'engine_hash': vf.ENGINE_HASH, 'freeze_hash': vf.FREEZE_HASH,
           'code_manifest_sha256': vf.CODE_MANIFEST_SHA256, 'runtime_hash': vr.runtime_hash('cuda'),
           'verdict': 'F1_PASS', 'mismatches': [], 'games': 1, 'tested_moves': 1, 'mismatch_count': 1}
    path = tmp_path / 'replay.json'
    path.write_text(json.dumps(rec), encoding='utf-8')
    with pytest.raises(RuntimeError):
        checker.check_v9_d1_replay(path)
