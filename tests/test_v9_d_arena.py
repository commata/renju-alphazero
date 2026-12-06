"""V9-D-ARENA-1 tool (scripts/v9_d_arena.py): contract, G0 comparison, arena records, E1 gate, verdict, stages."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_p1 as p1  # noqa: E402
import v9_d_arena as va  # noqa: E402
from analysis.mcts_v8 import SearchDiagnostics  # noqa: E402
from hybrid import h7r_suite_seeds_v9 as seeds  # noqa: E402
from renju import Game  # noqa: E402

VISITS = [[[8, 8], 50, 0.1], [[9, 9], 10, 0.0]]


def rep_entry(route, recorded, *, visits=VISITS, vct=(), root=(), vct2=()):
    return {'recorded_move': list(recorded), 'seconds': 1.0,
            'diagnostics': {'v8_route': route, 'v8_root_visits': visits if route == 'tree' else [],
                            'v8_vct_checked': [list(x) for x in vct], 'v8_root_checked': [list(x) for x in root],
                            'v8_vct2_checked': [list(x) for x in vct2]}}


def d1_info_of(rep, *, base_move, kind=None, checks=(), final=None):
    d = rep['diagnostics']
    route = d['v8_route'] if d['v8_route'] != 'own_vct2' else 'tree'
    return {'route': route, 'kind': kind,
            'base': {'route': route, 'move': list(base_move), 'v7_move': None, 'v8_root_visits': d['v8_root_visits'],
                     'v8_vct_checked': d['v8_vct_checked'], 'v8_root_checked': d['v8_root_checked']},
            'check': {'checked': [{'move': list(m), 'status': s} for m, s in checks]} if kind else None,
            'final': list(final if final is not None else base_move)}


class FakeG0Agent:
    """Plays what the task says V9-D1 would: the recorded diagnostics, the D0 row's checks and final."""

    def __init__(self, task, models, *, break_at=None):
        self.task, self.models, self.break_at = task, models, break_at
        self.diagnostics = SearchDiagnostics()
        self.base = SimpleNamespace(d1_info={})

    def select_move(self, game):
        ply = len(game.history) + 1
        rep = self.task['plies'][str(ply)]
        d0 = self.task['d0'].get(str(ply))
        route = rep['diagnostics']['v8_route']
        self.diagnostics.v8_route = route
        base_move = rep['diagnostics']['v8_vct2_checked'][0][0] if route == 'tree' else rep['recorded_move']
        if d0:
            info = d1_info_of(rep, base_move=base_move, kind='tree' if route == 'tree' else 'stage',
                              checks=[(c['move'], c['status']) for c in d0['checked']], final=d0['final'])
        else:
            info = d1_info_of(rep, base_move=base_move)
        if ply == self.break_at:
            info['base']['v8_root_visits'] = [[[1, 1], 1, 0.0]]
        self.base.d1_info = info
        return tuple(info['final'])


def g0_task():
    moves = [[7, 7], [7, 8], [8, 7], [6, 8], [6, 6], [8, 8], [9, 9], [5, 5]]
    plies = {'6': rep_entry('tree', (8, 8), root=[[[8, 8], 'SAFE']], vct2=[[[8, 8], 'UNSAFE'], [[9, 9], 'SAFE']]),
             '8': rep_entry('stage2', (5, 5))}
    plies['6']['recorded_move'] = [8, 8]
    d0 = {'6': {'checked': [{'move': [8, 8], 'status': 'UNSAFE'}, {'move': [9, 9], 'status': 'SAFE'}],
                'final': [9, 9]}}
    item = {'game_key': 'S400-B::k/white', 'bundle': 'S400-B', 'seed': 5, 'loser_side': 'tested',
            'loser_color': 'white', 'factor': 8, 'model_name': 'canonical', 'policy_path': 'p.pt',
            'value_path': 'v.pt', 'model_identity': {'policy_checkpoint_sha256': 'a'}, 'opening_len': 5,
            'moves': moves}
    return {'game_key': item['game_key'], 'item': item, 'plies': plies, 'd0': d0}


class ContractTest(unittest.TestCase):
    def test_contract_schema_sources_and_experiment_sha(self):
        c = va.contract_body(ROOT)
        self.assertEqual(set(c), va.KEYS)
        self.assertEqual(c['approved'], {s: True for s in va.STAGES})
        unapproved = {**c, 'approved': {s: False for s in va.STAGES}}
        self.assertEqual(va.experiment_sha256(c), va.experiment_sha256(unapproved))
        paths = [s['path'] for s in c['sources']]
        for rel in ('scripts/v9_d_arena.py', 'src/analysis/v9_d1.py', 'src/analysis/v9_relevance.py',
                    'src/hybrid/h7r_suite_seeds_v9.py', 'tests/test_v9_d1.py', 'scripts/v9_d_arena_run.sh'):
            self.assertIn(rel, paths)
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(c['inputs']['d0']['verdict'], 'D0_PASS')
        self.assertEqual(c['inputs']['d0']['normal_jsonl']['expected_sha256'],
                         'c0f4e67aee0237d6918479b7ac1a761919f4ce50b034b9baa7afb268ff84350d')
        self.assertEqual(c['engines']['tested']['engine_id'], 'V9-D1')
        self.assertFalse(c['engines']['tested']['canonical'])
        self.assertEqual(c['arena']['stages'], {'arena-a': {'suite': 'v9-a', 'seed': 9130},
                                                'arena-b': {'suite': 'v9-b', 'seed': 9131}})
        self.assertEqual(c['arena']['stats']['bootstrap']['seed'], 20261271)
        self.assertEqual(c['e1']['control_seed'], 20261272)
        self.assertEqual(c['e1']['sources']['seeds'], list(range(202612071, 202612081)))
        self.assertEqual(c['suites']['seeds'], {'v9-a': 202612061, 'v9-b': 202612062})
        self.assertEqual(c['time']['cap'], 1.5)
        self.assertIn('docs/h7r/budget/TB-V3-BUDGET-2/e1_budget2_manifest.json', c['e1']['exclude_d4'])

    def test_seed_registry_is_sound(self):
        self.assertFalse(any(seeds.conflicts(ROOT).values()))
        self.assertEqual(dict(seeds.SUITE_ORDER), {'v9-a': 202612061, 'v9-b': 202612062})


class G0Test(unittest.TestCase):
    def test_compare_ply_cases(self):
        tree = rep_entry('tree', (8, 8), vct2=[[[8, 8], 'UNSAFE'], [[9, 9], 'SAFE']])
        d0 = {'checked': [{'move': [8, 8], 'status': 'UNSAFE'}, {'move': [9, 9], 'status': 'SAFE'}], 'final': [9, 9]}
        ok = d1_info_of(tree, base_move=(8, 8), kind='tree', checks=[((8, 8), 'UNSAFE'), ((9, 9), 'SAFE')],
                        final=(9, 9))
        self.assertEqual(va.compare_ply(6, tree, d0, (9, 9), 'tree', ok), [])
        wrong_pre = d1_info_of(tree, base_move=(9, 9), kind='tree', checks=[((8, 8), 'UNSAFE'), ((9, 9), 'SAFE')],
                               final=(9, 9))
        self.assertEqual([m['field'] for m in va.compare_ply(6, tree, d0, (9, 9), 'tree', wrong_pre)],
                         ['pre-veto move'])
        wrong_check = d1_info_of(tree, base_move=(8, 8), kind='tree', checks=[((8, 8), 'UNKNOWN')], final=(8, 8))
        self.assertEqual({m['check'] for m in va.compare_ply(6, tree, d0, (8, 8), 'tree', wrong_check)}, {'G0-b'})
        self.assertEqual(va.compare_ply(6, tree, None, (9, 9), 'tree', ok)[0]['field'], 'd0 row')
        other = rep_entry('stage2', (5, 5))
        info = d1_info_of(other, base_move=(5, 5))
        self.assertEqual(va.compare_ply(8, other, None, (5, 5), 'stage2', info), [])
        self.assertEqual(va.compare_ply(8, other, None, (4, 4), 'stage2', info)[0]['check'], 'G0-c')
        self.assertEqual(va.compare_ply(8, other, None, (5, 5), 'stage3', info)[0]['field'], 'v8_route')
        # E4 over a tree base: route own_vct2 on both sides, the pre-veto move still compared, final = recorded.
        e4 = rep_entry('own_vct2', (3, 3), vct2=[[[8, 8], 'SAFE']])
        e4['diagnostics']['v8_root_visits'] = VISITS
        e4_info = d1_info_of(e4, base_move=(8, 8), kind='tree', checks=[((8, 8), 'SAFE')], final=(8, 8))
        self.assertEqual(va.compare_ply(9, e4, None, (3, 3), 'own_vct2', e4_info), [])
        self.assertEqual(va.compare_ply(9, e4, None, (8, 8), 'tree', e4_info)[0]['field'], 'v8_route')

    def test_equiv_game_and_judgement(self):
        task = g0_task()
        ident = task['item']['model_identity']
        row = va.equiv_game(task, lambda item: FakeG0Agent(task, ident))
        self.assertEqual(row['mismatches'], [])
        self.assertEqual([p['ply'] for p in row['plies']], [6, 8])
        self.assertTrue(row['plies'][0]['ok'])
        self.assertEqual(va.judge_equiv([row], 1)['verdict'], 'G0_PASS')
        self.assertEqual(va.judge_equiv([row], 2)['verdict'], 'G0_FAIL')  # a game missing
        bad = va.equiv_game(task, lambda item: FakeG0Agent(task, ident, break_at=6))
        self.assertEqual(va.judge_equiv([bad], 1)['mismatches']['G0-a'], 1)
        other_model = va.equiv_game(task, lambda item: FakeG0Agent(task, {'x': 1}))
        self.assertEqual(va.judge_equiv([other_model], 1)['mismatches']['models'], 1)


def first_legal_agent():
    agent = SimpleNamespace(diagnostics=SimpleNamespace(v8_route='tree', v8_vct2_checked=()))
    agent.select_move = lambda game: sorted(game.legal_moves())[0]
    return agent


class ArenaRecordTest(unittest.TestCase):
    def test_play_game_records_both_s400_sides_and_summaries(self):
        import h7r_eval as cli

        suite = json.loads((ROOT / 'docs/h7r/suites/O1.json').read_text(encoding='utf-8'))
        openings = suite['openings'][:2]
        arm = va.arm_of('arena-a', 9130)
        tasks = cli.build_tasks(arm, openings)
        ctx = {'signature': 's' * 64, 'arm': arm['name']}
        games = [va.play_game({**t, 'context': ctx}, lambda s: first_legal_agent(), lambda s: first_legal_agent())
                 for t in tasks]
        by_key = {t['key']: t for t in tasks}
        for g in games:
            va.check_game(g, by_key, arm['name'], 's' * 64)
            self.assertEqual({t['engine'] for t in g['move_times'] if t['side'] == 'tested'}, {'V9-D1'})
        s = va.games_summary(games, openings)
        self.assertEqual(s['pairs'], 2)
        t = va.times_summary(games)
        self.assertEqual(set(t['by_route']), {'tested_v9_d1', 'opponent_tb_v3_s400'})
        self.assertIn('tree', t['by_route']['tested_v9_d1'])
        d = va.d_descriptive(games)
        self.assertEqual(d['stage']['moves'], 0)
        with self.assertRaises(ValueError):
            va.check_game(games[0], by_key, arm['name'], 'x' * 64)

    def test_tested_info_is_recorded_from_a_v9_d1_agent(self):
        from analysis import v9_d1

        class Base:
            candidate_limit, neighborhood_radius, name, root_vct2_check = 20, 2, 'b', False

            def __init__(self):
                self.diagnostics = SearchDiagnostics()

            def select_move(self, game):
                self.diagnostics.v8_route = 'stage2'
                return (6, 6)

        from analysis.tb_v2_value_e4v2 import E4v2AttackAgent

        agent = E4v2AttackAgent(v9_d1.V9D1Agent(Base()), attack=False)
        game = Game()
        game.play(7, 7)
        agent.select_move(game)
        info = va.tested_move_info(agent)
        self.assertEqual((info['route'], info['kind'], info['final'], info['e4']), ('stage2', None, [6, 6], False))


def table(scores, *, tested_illegal=0, opp_illegal=()):
    return {'pairs': [{'pair_score': s, 'class_id': f'c{i}'} for i, s in enumerate(scores)],
            'tested_illegal': tested_illegal, 'opponent_illegal_pairs': list(opp_illegal), 'valid': not opp_illegal}


class VerdictTest(unittest.TestCase):
    def setUp(self):
        self._stats = va.STATS
        va.STATS = {**va.STATS, 'bootstrap': {**va.STATS['bootstrap'], 'samples': 400}}

    def tearDown(self):
        va.STATS = self._stats

    def test_verdict_order(self):
        self.assertEqual(va.verdict_of('STRONGER', True, True, True), 'STRONGER')
        self.assertEqual(va.verdict_of('STRONGER', True, True, False), 'STRONGER (COST_EXCEEDED)')
        self.assertEqual(va.verdict_of('STRONGER', False, True, True), 'END_TACTICAL')
        self.assertEqual(va.verdict_of('STRONGER', True, False, True), 'END_TACTICAL')
        self.assertEqual(va.verdict_of('WEAKER', True, True, True), 'WEAKER')
        self.assertEqual(va.verdict_of('NOT_ESTABLISHED', True, False, False), 'NOT_ESTABLISHED')

    def test_judge_body(self):
        fast = {'ratio_exact': {'mean': 1.1, 'p95': 1.2}}
        slow = {'ratio_exact': {'mean': 1.6, 'p95': 1.2}}
        passed, failed = {'verdict': 'PASS'}, {'verdict': 'FAIL'}
        strong = {'O1-v9-a': table([1.0] * 40 + [0.5] * 20), 'O1-v9-b': table([1.0] * 30 + [0.5] * 30)}
        self.assertEqual(va.judge_body(strong, fast, passed)['verdict'], 'STRONGER')
        self.assertEqual(va.judge_body(strong, slow, passed)['verdict'], 'STRONGER (COST_EXCEEDED)')
        self.assertEqual(va.judge_body(strong, fast, failed)['verdict'], 'END_TACTICAL')
        illegal = {**strong, 'O1-v9-a': table([1.0] * 40 + [0.5] * 20, tested_illegal=1)}
        self.assertEqual(va.judge_body(illegal, fast, passed)['verdict'], 'END_TACTICAL')
        weak = {'O1-v9-a': table([0.0] * 40 + [0.5] * 20), 'O1-v9-b': table([0.0] * 30 + [0.5] * 30)}
        self.assertEqual(va.judge_body(weak, fast, passed)['verdict'], 'WEAKER')
        even = {'O1-v9-a': table([0.0, 1.0] * 30), 'O1-v9-b': table([0.5] * 60)}
        body = va.judge_body(even, fast, passed)
        self.assertEqual(body['verdict'], 'NOT_ESTABLISHED')
        self.assertEqual(body['units'], {'O1-v9-a': 60, 'O1-v9-b': 60})

    def test_e1_gate(self):
        def m(rescue, recall, false_veto, unsound=0):
            return {'metrics': {'rescue_rate': {'n': rescue}, 'veto_recall': {'n': recall}, 'false_veto': false_veto,
                                'unsound_witness': unsound, 'inconsistent_runs': 0}}
        self.assertEqual(va.e1_gate(m('3/5', '4/4', 0), m('2/5', '4/4', 0))['verdict'], 'PASS')
        self.assertEqual(va.e1_gate(m('2/5', '4/4', 0), m('3/5', '4/4', 0))['verdict'], 'FAIL')
        self.assertEqual(va.e1_gate(m('3/5', '4/4', 1), m('3/5', '4/4', 0))['verdict'], 'FAIL')
        self.assertEqual(va.e1_gate(m('3/5', '4/4', 0, unsound=1), m('3/5', '4/4', 0))['verdict'], 'FAIL')
        self.assertEqual(va.e1_gate(m('3/5', '0/0', 0), m('3/5', '0/0', 0))['verdict'], 'PASS')
        self.assertEqual(va.e1_gate(m('3/5', '0/0', 0), m('3/5', '1/2', 0))['verdict'], 'FAIL')
        self.assertIn('v9_d1', va.e1_gate(m('3/5', '4/4', 0), m('2/5', '4/4', 0))['compare']['rescue_rate'])


class StagesInTempRepoTest(unittest.TestCase):
    """prepare -> unit -> equiv -> suites -> arena-a in a temporary git repository with synthetic inputs.

    Every ``verify`` runs where ``scripts/v9_d_arena_run.sh`` runs it: after the stage, before its record is
    committed (and again after the commit)."""

    def _git(self, tr, *cmd):
        subprocess.run(['git', *cmd], cwd=tr, check=True, capture_output=True)

    def _commit(self, tr, msg):
        self._git(tr, 'add', '-A')
        self._git(tr, 'commit', '-q', '-m', msg)

    def test_stages(self):
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            self._git(tr, 'init', '-q')
            self._git(tr, 'config', 'user.email', 'test@example.com')
            self._git(tr, 'config', 'user.name', 'Test')
            task = g0_task()
            item = task['item']
            obs_runs, d0_runs = tr / 'runs/obs', tr / 'runs/d0'
            obs_runs.mkdir(parents=True)
            d0_runs.mkdir(parents=True)
            samples = {'bundles': {'S400-A': [], 'S400-B': [item], 'S50-A': [], 'S50-B': []}}
            (obs_runs / 'samples.json').write_text(json.dumps(samples), encoding='utf-8')
            rep = {'game_key': item['game_key'], 'whole_game_reproduced': True,
                   'plies': {p: {**e, 'matched': True, 'replayed_move': e['recorded_move']}
                             for p, e in task['plies'].items()}}
            (obs_runs / 'replay.jsonl').write_text(json.dumps(rep) + '\n', encoding='utf-8')
            normal = {'row_id': f"{item['game_key']}@6", 'd': task['d0']['6']}
            (d0_runs / 'normal.jsonl').write_text(json.dumps(normal) + '\n', encoding='utf-8')
            d0_doc, obs_doc = tr / va.D0_DOC, tr / va.OBS_DOC
            d0_doc.mkdir(parents=True)
            obs_doc.mkdir(parents=True)
            for s in ('prepare', 'unit', 'mistakes'):
                (d0_doc / f'{s}.json').write_text(json.dumps({'stage': s}), encoding='utf-8')
            (d0_doc / 'normal.json').write_text(json.dumps({
                'jsonl': 'runs/d0/normal.jsonl', 'jsonl_sha256': p1.file_sha256(d0_runs / 'normal.jsonl')}),
                encoding='utf-8')
            (d0_doc / 'report.json').write_text(json.dumps({'experiment_sha256': 'd' * 64, 'verdict': 'D0_PASS'}),
                                                encoding='utf-8')
            (obs_doc / 'prepare.json').write_text(json.dumps({
                'experiment_sha256': 'e' * 64, 'samples_path': 'runs/obs/samples.json',
                'samples_sha256': p1.file_sha256(obs_runs / 'samples.json')}), encoding='utf-8')
            (obs_doc / 'replay.json').write_text(json.dumps({
                'replay_jsonl': 'runs/obs/replay.jsonl',
                'replay_jsonl_sha256': p1.file_sha256(obs_runs / 'replay.jsonl')}), encoding='utf-8')
            for rel in va.E1_EXCLUDE:
                (tr / rel).parent.mkdir(parents=True, exist_ok=True)
                (tr / rel).write_text('{"positions": []}', encoding='utf-8')
            for name in va.SOURCE_SUITES:
                (tr / va.SUITE_DIR).mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / va.SUITE_DIR / f'{name}.json', tr / va.SUITE_DIR / f'{name}.json')
            for folder in va.CONTRACT_DIRS:
                shutil.copytree(ROOT / folder, tr / folder)
            for rel in ('docs/h7r/v9/V9-ENTRY-2.md', 'docs/h7r/v9/V9-D0-1-draft.md'):
                (tr / rel).write_text('doc\n', encoding='utf-8')
            (tr / 'dummy.py').write_text('x = 1\n', encoding='utf-8')
            c = va.contract_body(ROOT)
            c['basis'] = {k: {'path': v['path'], 'sha256': p1.file_sha256(tr / v['path'])}
                          for k, v in c['basis'].items()}
            c['inputs'] = va._inputs(tr)
            c['sources'] = [{'path': 'dummy.py', 'sha256': p1.file_sha256(tr / 'dummy.py')}]
            p1.publish(tr / va.CONTRACT, c)
            (tr / '.gitignore').write_text('runs/\n', encoding='utf-8')
            self._commit(tr, 'init')

            args = lambda **kw: SimpleNamespace(contract=None, workers=1, log_name=None, device='cpu',  # noqa: E731
                                                skip_runtime_for_tests=True, threads_for_tests=True, **kw)
            quiet = lambda *a, **k: None  # noqa: E731
            verify = lambda stage: va.verify(SimpleNamespace(contract=None, stage=stage), root=tr)  # noqa: E731

            prep = va.prepare(args(cmd='prepare'), root=tr, log=quiet)
            self.assertEqual((prep['g0_manifest']['games'], prep['g0_manifest']['checked_plies']), (1, 1))
            with self.assertRaises(ValueError):  # the previous record is not committed yet
                va.unit_stage(args(cmd='unit', test_module='tests.test_h7r_v9_stage1_seeds'), root=tr, log=quiet)
            self.assertEqual(verify('prepare')['exit_code'], 0)
            self._commit(tr, 'prepare')
            self.assertEqual(verify('prepare')['exit_code'], 0)

            unit = va.unit_stage(args(cmd='unit', test_module='tests.test_h7r_v9_stage1_seeds'), root=tr, log=quiet)
            self.assertTrue(unit['passed'])
            self._commit(tr, 'unit')

            def worker(t):
                task_, *_ = t
                return va.equiv_game(task_, lambda it: FakeG0Agent(task_, it['model_identity']))
            eq = va.equiv(args(cmd='equiv', equiv_worker_for_tests=worker), root=tr, log=quiet)
            self.assertEqual((eq['verdict'], eq['games'], eq['plies']), ('G0_PASS', 1, 2))
            self.assertEqual(verify('equiv')['verdict'], 'G0_PASS')
            self._commit(tr, 'equiv')
            self.assertEqual(verify('equiv')['verdict'], 'G0_PASS')

            su = va.suites_stage(args(cmd='suites'), root=tr, log=quiet)
            self.assertEqual({k: v['count'] for k, v in su['suites'].items()}, {'v9-a': 600, 'v9-b': 600})
            self.assertEqual(su['overlaps']['v9-a_vs_v9-b'], {'class_id': 0, 'history_id': 0})
            self.assertEqual(verify('suites')['exit_code'], 0)
            self._commit(tr, 'suites')
            self.assertEqual(verify('suites')['exit_code'], 0)
            with self.assertRaises(ValueError):  # never overwritten
                va.suites_stage(args(cmd='suites'), root=tr, log=quiet)

            # e1-build stands in as a READY record (its own tool is tested elsewhere); then arena-a with fast agents
            eid = su['experiment_sha256']
            e1 = tr / va.D / 'e1-build.json'
            e1.write_text(json.dumps({'contract_id': va.CONTRACT_ID, 'experiment_sha256': eid, 'status': 'READY'}),
                          encoding='utf-8')
            self._commit(tr, 'e1-build')

            def play(tasks):
                return [va.play_game(t, lambda s: first_legal_agent(), lambda s: first_legal_agent()) for t in tasks]
            ar = va.arena_stage(args(cmd='arena-a', chunk_for_tests=play), root=tr, log=quiet)
            self.assertEqual(ar['games']['games'], 1200)
            c_now, _, eid_now = va.load_contract(None, tr)
            with self.assertRaises(ValueError):  # judge reads committed arena records only
                va.load_arena_games(tr, c_now, eid_now, 'arena-a')
            self.assertEqual(verify('arena-a')['exit_code'], 0)  # the runner's order: before the commit
            self._commit(tr, 'arena-a')
            self.assertEqual(verify('arena-a')['exit_code'], 0)
            games, _, rec = va.load_arena_games(tr, c_now, eid_now, 'arena-a')
            self.assertEqual((len(games), rec['games']['sha256']), (1200, ar['games']['sha256']))


if __name__ == '__main__':
    unittest.main()
