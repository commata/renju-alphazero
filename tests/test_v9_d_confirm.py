"""V9-D-CONFIRM-1 tool (scripts/v9_d_confirm.py): contract, identity and assembly checks, bootstrap seed, bound
journals, G0 completeness, E1 recomputation, verdicts, and the stages in a temporary git repository."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_p1 as p1  # noqa: E402
import v9_d_arena as da  # noqa: E402
import v9_d_confirm as vc  # noqa: E402
from hybrid import h7r_suite_seeds_v9c as seeds  # noqa: E402
from tests import test_v9_d_arena as tva  # noqa: E402

ENV = 'e' * 64


def dummy_policy(game):
    return {}


def dummy_leaf(game):
    return 0.0


def real_opponent(factor: int):
    """TB-V3 as ``h7c_budget.make_budget_agent`` assembles it (no model checks; dummy callables)."""
    import h7c_budget as hb

    from analysis import tb_v2_value, tb_v3
    from analysis.mcts_v8_agent import MCTSV8Agent
    from analysis.tb_v2_value_e4v2 import E4v2AttackAgent

    base = MCTSV8Agent(seed=1, root_policy=dummy_policy, leaf_value=dummy_leaf,
                       **{**tb_v2_value.TB_V2_VALUE, **hb.budget(factor)}, **tb_v2_value.ENGINE_OPTIONS)
    return E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)


def real_tested(factor: int):
    from analysis import v9_d1

    return v9_d1.assemble(dummy_policy, dummy_leaf, 1, factor)


def fake_assembled(side: str):
    """An object with the contract S400 assembly that plays the first legal move (fast arena tests)."""
    from analysis import tb_v3, v9_d1

    cfg = vc.expected_config(side)
    attrs = {k: v for k, v in cfg.items() if not k.startswith('option:')}
    diag = SimpleNamespace(v8_route='tree', v8_vct2_checked=())
    base = SimpleNamespace(**attrs, root_vcf_table=cfg['option:root_vcf_table'], diagnostics=diag)
    inner = base
    if side == 'tested':
        inner = SimpleNamespace(base=base, d1_info={'route': 'tree', 'kind': None, 'final': None},
                                check_budget=dict(v9_d1.CHECK_BUDGET), replay_k=v9_d1.REPLAY_K,
                                max_children=v9_d1.TREE_MAX_CHILDREN, solver_cls=None)
    agent = SimpleNamespace(base=inner, attack=True, config=dict(tb_v3.ATTACK), diagnostics=diag)
    agent.select_move = lambda game: sorted(game.legal_moves())[0]
    return agent


class ContractTest(unittest.TestCase):
    def test_contract_schema_and_confirmation_values(self):
        c = vc.contract_body(ROOT)
        self.assertEqual(set(c), vc.KEYS)
        self.assertEqual(c['approved'], {s: True for s in vc.STAGES})
        self.assertEqual(vc.experiment_sha256(c), vc.experiment_sha256({**c, 'approved': {}}))
        self.assertEqual(c['arena']['stats']['bootstrap']['seed'], 20261273)
        self.assertEqual(c['arena']['stages'], {'arena-a': {'suite': 'v9c-a', 'seed': 9132},
                                                'arena-b': {'suite': 'v9c-b', 'seed': 9133}})
        self.assertEqual(c['suites']['seeds'], {'v9c-a': 202612091, 'v9c-b': 202612092})
        self.assertEqual(c['e1']['sources']['seeds'], list(range(202612101, 202612111)))
        self.assertEqual(c['e1']['control_seed'], 20261274)
        self.assertIn('O1-v9-a', c['suites']['exclude']['suites'])
        self.assertIn('O1-v9-b', c['suites']['exclude']['suites'])
        self.assertEqual(c['suites']['exclude']['contract_dirs'], list(da.CONTRACT_DIRS))
        self.assertEqual(len(c['e1']['exclude_d4']), 5)
        self.assertIn(f'{da.D}/e1_v9d1_manifest.json', c['e1']['exclude_d4'])
        self.assertEqual(c['prior']['verdict'], 'STRONGER')
        self.assertEqual(c['prior']['g0'], {'games': 518, 'loser_plies': 7288, 'checked_plies': 4904})
        self.assertEqual(c['identity']['tested_engine_hash'],
                         'e0d5cb2ce39f4192d244cd5dcafba3eccb851f9e4233e8dad0687b0a88559a68')
        self.assertEqual(len(c['identity']['prior_sources']), 31)
        self.assertEqual(set(c['identity']['seed_files']), set(vc.SEED_FILES))
        self.assertFalse(c['identity']['assembly']['tested']['root_vct2_check'])
        self.assertTrue(c['identity']['assembly']['opponent']['root_vct2_check'])
        self.assertEqual(c['identity']['assembly']['opponent']['simulations'], 400)
        paths = [s['path'] for s in c['sources']]
        self.assertEqual(len(paths), len(set(paths)))
        for rel in (*vc.NEW_SOURCES, *vc.SEED_FILES, 'scripts/v9_d_arena.py', 'src/analysis/v9_d1.py'):
            self.assertIn(rel, paths)
        self.assertEqual(set(c['verdicts']), set(vc.VERDICTS))


class SeedTest(unittest.TestCase):
    def test_registry_is_sound_on_the_repository(self):
        self.assertFalse(any(seeds.conflicts(ROOT).values()))

    def test_seed_values_reads_arrays_and_maps(self):
        body = {'timing': {'seeds': {'8': 9112}}, 'e1': {'sources': {'seeds': [202612101, 3]}}, 'seed_policy': 'x',
                'count': 202612091, 'flag': True}
        self.assertEqual(seeds.seed_values(body), {9112, 202612101, 3})

    def test_committed_json_with_a_seed_in_an_array_conflicts(self):
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            subprocess.run(['git', 'init', '-q'], cwd=tr, check=True)
            (tr / 'docs').mkdir()
            (tr / 'docs/x.json').write_text(json.dumps({'e1': {'sources': {'seeds': [202612105]}},
                                                        'timing': {'seeds': {'8': 9133}}}), encoding='utf-8')
            subprocess.run(['git', 'add', '-A'], cwd=tr, check=True)
            self.assertEqual(sorted(seeds.committed_seeds(tr)), [9133, 202612105])
            (tr / seeds.OWNER).mkdir(parents=True)
            (tr / seeds.OWNER / 'own.json').write_text(json.dumps({'seed': 9132}), encoding='utf-8')
            subprocess.run(['git', 'add', '-A'], cwd=tr, check=True)
            self.assertNotIn(9132, seeds.committed_seeds(tr))  # this contract's own folder is not a conflict
            (tr / 'docs/h7r/suites').mkdir(parents=True)
            (tr / 'docs/h7r/suites/O1-v9c-a.json').write_text(json.dumps({'seed': 202612091}), encoding='utf-8')
            (tr / 'docs/h7r/suites/O1-other.json').write_text(json.dumps({'seed': 202612092}), encoding='utf-8')
            subprocess.run(['git', 'add', '-A'], cwd=tr, check=True)
            hits = seeds.committed_seeds(tr)
            self.assertNotIn(202612091, hits)  # its own published suite, after the suites stage
            self.assertEqual(hits[202612092], ['docs/h7r/suites/O1-other.json'])


class AssemblyTest(unittest.TestCase):
    def test_real_assemblies_pass_at_s400(self):
        self.assertEqual(vc.check_assembly(real_tested(8), 'tested')['simulations'], 400)
        self.assertEqual(vc.check_assembly(real_opponent(8), 'opponent')['tactical_simulations'], 800)

    def test_factor_7_is_refused_on_either_side(self):
        with self.assertRaises(ValueError):
            vc.check_assembly(real_opponent(7), 'opponent')
        with self.assertRaises(ValueError):
            vc.check_assembly(real_tested(7), 'tested')

    def test_sides_are_not_interchangeable(self):
        with self.assertRaises(ValueError):  # the tested base has no VCT2 veto, the opponent has
            vc.check_assembly(real_opponent(8), 'tested')
        with self.assertRaises(ValueError):
            vc.check_assembly(real_tested(8), 'opponent')

    def test_factor_7_injected_into_the_normal_factory_path_is_refused_before_a_move(self):
        with mock.patch.object(da, 'make_opponent', lambda *a, **k: real_opponent(7)):
            with self.assertRaises(ValueError):
                vc.make_side('opponent', 'p', 'v', 1, 'cpu')
        played = []
        bad = real_opponent(7)
        bad.select_move = lambda game: played.append(1)
        task = {'seed': 5, 'tested_color': 1, 'opening': [], 'context': {'assembly': {
            s: vc.expected_assembly(s) for s in ('tested', 'opponent')}}, 'key': 'k', 'pair': 0, 'opening_id': 'o'}
        with self.assertRaises(ValueError):
            vc.play_game(task, lambda side, s: fake_assembled('tested') if side == 'tested' else bad)
        self.assertEqual(played, [])


def table(scores, *, opp_illegal=()):
    return {'pairs': [{'pair_score': s, 'class_id': f'c{i}'} for i, s in enumerate(scores)],
            'tested_illegal': 0, 'opponent_illegal_pairs': list(opp_illegal), 'valid': not opp_illegal}


class VerdictTest(unittest.TestCase):
    fast = {'ratio_exact': {'mean': 1.1, 'p95': 1.2}}
    slow = {'ratio_exact': {'mean': 1.6, 'p95': 1.2}}

    def test_confirmation_bootstrap_seed_is_used(self):
        # Two suites of 3 pairs scoring 1 and 4 scoring 0 (Codex review): the lower bound depends on the seed.
        tables = {'O1-v9c-a': table([1.0] * 3 + [0.0] * 4), 'O1-v9c-b': table([1.0] * 3 + [0.0] * 4)}
        strata = {n: [(p['pair_score'], 0.5, p['class_id']) for p in t['pairs']] for n, t in tables.items()}
        new = p1.stratified_bounds(strata, 20_000, 20261273, 0.025)['P']['lower_one_sided']
        old = p1.stratified_bounds(strata, 20_000, 20261271, 0.025)['P']['lower_one_sided']
        self.assertEqual((new, old), (-0.35714, -0.28571))
        body = vc.judge_body(tables, self.fast, {'verdict': 'PASS'})
        self.assertEqual(body['P']['lower_one_sided'], new)
        self.assertIn(body['verdict'], ('NOT_CONFIRMED', 'WEAKER', 'CONFIRMED'))

    def test_verdict_names_order_and_next_steps(self):
        stats = {**vc.STATS, 'bootstrap': {**vc.STATS['bootstrap'], 'samples': 400}}
        strong = {'O1-v9c-a': table([1.0] * 40 + [0.5] * 20), 'O1-v9c-b': table([1.0] * 30 + [0.5] * 30)}
        passed, failed = {'verdict': 'PASS'}, {'verdict': 'FAIL'}
        self.assertEqual(vc.judge_body(strong, self.fast, passed, stats)['verdict'], 'CONFIRMED')
        self.assertIn('freeze', vc.judge_body(strong, self.fast, passed, stats)['next_step'])
        self.assertEqual(vc.judge_body(strong, self.slow, passed, stats)['verdict'], 'CONFIRMED (COST_EXCEEDED)')
        self.assertEqual(vc.judge_body(strong, self.fast, failed, stats)['verdict'], 'END_TACTICAL')
        illegal = {**strong, 'O1-v9c-a': table([1.0] * 40 + [0.5] * 20, opp_illegal=['x'])}
        self.assertEqual(vc.judge_body(illegal, self.fast, passed, stats)['verdict'], 'END_TACTICAL')
        weak = {'O1-v9c-a': table([0.0] * 40 + [0.5] * 20), 'O1-v9c-b': table([0.0] * 30 + [0.5] * 30)}
        self.assertEqual(vc.judge_body(weak, self.fast, passed, stats)['verdict'], 'WEAKER')
        even = {'O1-v9c-a': table([0.0, 1.0] * 30), 'O1-v9c-b': table([0.5] * 60)}
        self.assertEqual(vc.judge_body(even, self.fast, passed, stats)['verdict'], 'NOT_CONFIRMED')

    def test_a_suite_without_scorable_pairs_is_invalid_not_an_exception(self):
        empty = {'O1-v9c-a': table([], opp_illegal=['x', 'y']), 'O1-v9c-b': table([1.0] * 5)}
        body = vc.judge_body(empty, self.fast, {'verdict': 'PASS'})
        self.assertEqual((body['verdict'], body['opponent_illegal_pairs']), ('INVALID_NO_PAIRS', 2))

    @unittest.skipUnless((ROOT / da.RUNS / 'arena-a.jsonl').is_file(), 'V9-D-ARENA-1 games are on the desktop only')
    def test_prior_judge_is_reproduced_with_the_prior_stats(self):
        from hybrid import h7r_eval as ev

        prior_c, _, prior_eid = da.load_contract(None, ROOT, check_sources=False)
        tables, games_all = {}, []
        for stage in ('arena-a', 'arena-b'):
            games, openings, rec = da.load_arena_games(ROOT, prior_c, prior_eid, stage)
            tables[rec['suite']['name']] = ev.pair_table(games, openings)
            games_all += games
        prior = json.loads((ROOT / da.D / 'judge.json').read_text(encoding='utf-8'))
        body = vc.judge_body(tables, da.times_summary(games_all), prior['e1_gate'], da.STATS)
        self.assertEqual(body['P'], prior['P'])
        self.assertEqual(body['reading'], 'CONFIRMED')  # STRONGER under this contract's names


class JournalTest(unittest.TestCase):
    def test_bound_rows(self):
        binding = {'stage': 'equiv', 'experiment_sha256': 'a' * 64, 'workers': 6, 'env_digest': ENV}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'x.jsonl'
            rows = [{'key': k, 'binding': binding, 'env_digest': ENV} for k in ('k1', 'k2')]
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            quiet = lambda *a, **k: None  # noqa: E731
            self.assertEqual(set(vc.load_bound_rows(path, 'key', binding, log=quiet)), {'k1', 'k2'})
            for change in ({'experiment_sha256': 'b' * 64}, {'workers': 8}, {'env_digest': 'f' * 64}):
                with self.assertRaises(ValueError):
                    vc.load_bound_rows(path, 'key', {**binding, **change}, log=quiet)
            with self.assertRaises(ValueError):  # outside the inputs
                vc.load_bound_rows(path, 'key', binding, valid_keys={'k1'}, log=quiet)
            with path.open('a', encoding='utf-8') as fh:
                fh.write('{"key": "k3", "bind')  # torn by a crash
            self.assertEqual(set(vc.load_bound_rows(path, 'key', binding, log=quiet)), {'k1', 'k2'})
            self.assertTrue(path.read_text(encoding='utf-8').endswith('\n'))  # the torn line was cut
            with path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps({'key': 'k1', 'binding': binding, 'env_digest': ENV}) + '\n')
            with self.assertRaises(ValueError):  # a key twice
                vc.load_bound_rows(path, 'key', binding, log=quiet)
            path.write_text(json.dumps({'key': 'k1', 'binding': binding, 'env_digest': 'f' * 64}) + '\n',
                            encoding='utf-8')
            with self.assertRaises(ValueError):  # computed in another worker environment
                vc.load_bound_rows(path, 'key', binding, log=quiet)

    def test_a_worker_from_another_environment_is_refused_at_write(self):
        done = {}
        with tempfile.TemporaryDirectory() as td, (Path(td) / 'x.jsonl').open('w', encoding='utf-8') as fh:
            keep = vc._bound_writer(fh, {'env_digest': ENV}, done, 'key')
            keep(None, {'key': 'a', 'env_digest': ENV})
            with self.assertRaises(ValueError):
                keep(None, {'key': 'b', 'env_digest': 'f' * 64})
        self.assertEqual(set(done), {'a'})

    def test_stage_conditions(self):
        prep = {'workers': 6, 'environment': {'digest': ENV}}
        args = SimpleNamespace(workers=6, env_digest_for_tests=ENV, skip_runtime_for_tests=True)
        self.assertEqual(vc.check_stage_conditions(args, ROOT, prep), (6, ENV))
        with self.assertRaises(ValueError):
            vc.check_stage_conditions(SimpleNamespace(**{**vars(args), 'workers': 8}), ROOT, prep)
        with self.assertRaises(ValueError):
            vc.check_stage_conditions(SimpleNamespace(**{**vars(args), 'env_digest_for_tests': 'f' * 64}), ROOT, prep)


class WorkerEnvTest(unittest.TestCase):
    def test_worker_refuses_another_environment_before_computing(self):
        self.assertEqual(vc.worker_env({'fixed': ENV, 'expected': ENV}), ENV)
        self.assertEqual(vc.worker_env(ENV), ENV)
        with self.assertRaises(ValueError):
            vc.worker_env({'fixed': 'f' * 64, 'expected': ENV})
        called = []
        with mock.patch.object(da, '_equiv_worker', lambda t: called.append(t)):
            with self.assertRaises(ValueError):
                vc._equiv_task(({}, str(ROOT), 'cpu', True, {'fixed': 'f' * 64, 'expected': ENV}))
        self.assertEqual(called, [])


class G0Test(unittest.TestCase):
    def manifest(self, task):
        return {'games': 1, 'loser_plies': 2, 'checked_plies': 1, 'tasks': [task]}

    def test_exact_completeness(self):
        task = tva.g0_task()
        ident = task['item']['model_identity']
        row = da.equiv_game(task, lambda item: tva.FakeG0Agent(task, ident))
        self.assertEqual(vc.judge_equiv([row], self.manifest(task))['verdict'], 'G0_PASS')
        self.assertEqual(vc.judge_equiv([row, row], {**self.manifest(task), 'games': 2})['verdict'], 'G0_FAIL')
        empty = {**row, 'plies': []}
        self.assertEqual(vc.judge_equiv([empty], self.manifest(task))['verdict'], 'G0_FAIL')
        self.assertEqual(vc.judge_equiv([row], {**self.manifest(task), 'loser_plies': 7288})['verdict'], 'G0_FAIL')


def e1_position(key, cls='E1-C'):
    return {'key': key, 'class': cls, 'e1_seeds': [11, 12, 13], 'truths': {}, 'history': [[7, 7]]}


def e1_row(pos, arm, *, seconds=0.1):
    runs = [{'seed': s, 'outcome': 'NO_VETO', 'pre': [1, 1], 'played': [1, 1], 'checked': [], 'switched': False,
             'children': [], 'unsound': [], 'consistent': True, 'vct2_seconds': 0.0, 'seconds': seconds}
            for s in pos['e1_seeds']]
    # As the evaluator does: the played move's truth is added when the manifest does not hold it.
    added = {} if '1,1' in pos['truths'] else {'1,1': {'status': 'VCT2_CLEAR', 'computed_in_eval': True}}
    return {'key': pos['key'], 'class': pos['class'], 'arm': arm, 'runs': runs, 'truths_added': added}


class E1Test(unittest.TestCase):
    def test_rows_must_be_of_their_arm_with_their_seeds(self):
        positions = [e1_position('p1'), e1_position('p2')]
        rows = {p['key']: e1_row(p, 'v9_d1') for p in positions}
        self.assertEqual(len(vc.check_e1_rows(rows, positions, 'v9_d1')), 2)
        with self.assertRaises(ValueError):  # the opponent's rows copied into the tested file
            vc.check_e1_rows(rows, positions, 'tb_v3')
        short = {**rows, 'p1': {**rows['p1'], 'runs': rows['p1']['runs'][:2]}}
        with self.assertRaises(ValueError):
            vc.check_e1_rows(short, positions, 'v9_d1')
        with self.assertRaises(ValueError):
            vc.check_e1_rows({'p1': rows['p1']}, positions, 'v9_d1')

    def test_verify_recomputes_from_raw_rows(self):
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            positions = [e1_position('p1'), e1_position('p2')]
            c = {'output': {'e1_manifest': 'm.json'}, 'engines': {
                'tested': {'engine_id': 'V9-D1', 'engine_hash': 'h1'}, 'opponent': {'engine_id': 'TB-V3',
                                                                                    'engine_hash': 'h2'}}}
            (tr / 'm.json').write_text(json.dumps({'positions': positions}), encoding='utf-8')
            msha = p1.file_sha256(tr / 'm.json')
            rec = {'experiment_sha256': 'a' * 64, 'manifest_sha256': msha, 'workers': 6, 'env_digest': ENV,
                   'files': {}, 'bindings': {}, 'arms': {}}
            for arm in ('v9_d1', 'tb_v3'):
                b = vc.e1_eval_binding('a' * 64, msha, arm, c, 6, ENV)
                rows = [{**e1_row(p, arm), 'binding': b, 'env_digest': ENV} for p in positions]
                (tr / f'{arm}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
                rec['files'][arm] = {'path': f'{arm}.jsonl', 'sha256': p1.file_sha256(tr / f'{arm}.jsonl')}
                rec['bindings'][arm] = b
                rec['arms'][arm] = vc.summarize_arm(rows, positions)
            again = vc.recompute_e1(tr, c, rec)
            self.assertEqual(again['gate']['verdict'], 'PASS')
            self.assertEqual(json.loads(json.dumps(again['arms'])), json.loads(json.dumps(rec['arms'])))
            # the tested file replaced by the opponent's rows: refused
            shutil.copy(tr / 'tb_v3.jsonl', tr / 'v9_d1.jsonl')
            rec['files']['v9_d1']['sha256'] = p1.file_sha256(tr / 'v9_d1.jsonl')
            with self.assertRaises(ValueError):
                vc.recompute_e1(tr, c, rec)


def e1_evidence(root: Path, position: dict, evaluate) -> tuple[dict, dict]:
    """A one-position e1-eval record and its two arm files, rows from ``evaluate(position, arm)``."""
    (root / 'm.json').write_text(json.dumps({'positions': [position]}), encoding='utf-8')
    c = {'output': {'e1_manifest': 'm.json'}, 'engines': {
        'tested': {'engine_id': 'V9-D1', 'engine_hash': 'h1'}, 'opponent': {'engine_id': 'TB-V3', 'engine_hash': 'h2'}}}
    msha = p1.file_sha256(root / 'm.json')
    rec = {'experiment_sha256': 'a' * 64, 'manifest_sha256': msha, 'workers': 6, 'env_digest': ENV,
           'files': {}, 'bindings': {}}
    for arm in ('v9_d1', 'tb_v3'):
        b = vc.e1_eval_binding('a' * 64, msha, arm, c, 6, ENV)
        (root / f'{arm}.jsonl').write_text(json.dumps({**evaluate(position, arm), 'binding': b, 'env_digest': ENV})
                                           + '\n', encoding='utf-8')
        rec['files'][arm] = {'path': f'{arm}.jsonl', 'sha256': p1.file_sha256(root / f'{arm}.jsonl')}
        rec['bindings'][arm] = b
    return c, rec


class E1TruthOrderTest(unittest.TestCase):
    """Implementation re-review 93343f1, majors 1 and 2: verify replays the evaluator's seed-ordered truths."""

    def test_a_later_seeds_truth_does_not_reach_an_earlier_run(self):
        import h7r_budget2 as budget

        a, b, c = (6, 6), (6, 7), (6, 8)
        position = {**e1_position('p1', 'E1-P'), 'truths': {'8,8': {'status': 'VCT2_CLEAR'}},
                    'runs': [{'played': list(a)}] * 3}

        def make_agent(seed):
            first = seed == 11
            diag = SimpleNamespace(v8_route='tree', v8_vct2_checked=((a, 'UNSAFE'), (c, 'UNKNOWN')) if first else (),
                                   v8_vct2_switched=first, v8_root_visits=((a, 10, 0.0), (c, 9, 0.0), (b, 8, 0.0)),
                                   v8_vct2_seconds=0, v8_vct2_nodes=0)
            return SimpleNamespace(diagnostics=diag, select_move=lambda _: c if first else b)

        def evaluate(pos, arm):  # the real evaluator: seed 11 is a POOL_MISS, seed 12 later proves b CLEAR
            return budget.evaluate_position_b2(pos, make_agent, arm, truth_fn=lambda _, m: {
                'status': 'VCT2_CLEAR' if m == b else 'PROVEN_LOSS'})

        with tempfile.TemporaryDirectory() as td:
            c_, rec = e1_evidence(Path(td), position, evaluate)
            again = vc.recompute_e1(Path(td), c_, rec)
        self.assertEqual(again['arms']['v9_d1']['outcomes']['E1-P']['POOL_MISS'], 1)

    def _refused(self, change):
        position = {**e1_position('p1'), 'truths': {'1,1': {'status': 'VCT2_CLEAR'}}}

        def evaluate(pos, arm):
            row = e1_row(pos, arm)
            if arm == 'v9_d1':
                change(row)
            return row

        with tempfile.TemporaryDirectory() as td:
            c, rec = e1_evidence(Path(td), position, evaluate)
            with self.assertRaises(ValueError):
                vc.recompute_e1(Path(td), c, rec)

    def test_truths_added_may_not_overwrite_a_manifest_truth(self):
        def overwrite(row):
            row['truths_added']['1,1'] = {'status': 'PROVEN_LOSS', 'computed_in_eval': True}
            row['runs'][0].update(checked=[[[1, 1], 'UNSAFE']], outcome='VETO_ON_LOSS')
        self._refused(overwrite)

    def test_truths_added_may_hold_only_keys_a_run_needed(self):
        self._refused(lambda row: row['truths_added'].update({'2,2': {'status': 'PROVEN_LOSS',
                                                                       'computed_in_eval': True}}))

    def test_pre_must_be_the_first_checked_move(self):
        self._refused(lambda row: row['runs'][0].update(checked=[[[2, 2], 'CLEAR']]))


class E1BuildRecordTest(unittest.TestCase):
    """Implementation review of 33a8f7e: an e1-build record is one of the two ends the tool writes."""

    def _check(self, rec, manifest=None, *, link=False):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c = {'output': {'prepare': 'prepare.json', 'e1_manifest': 'm.json'}}
            (root / 'prepare.json').write_text(json.dumps({'workers': 6, 'environment': {'digest': ENV}}),
                                               encoding='utf-8')
            if manifest is not None:
                body = root / ('real.json' if link else 'm.json')
                body.write_text(json.dumps(manifest), encoding='utf-8')
                if link:
                    (root / 'm.json').symlink_to(body)
                rec = {**rec, 'manifest_sha256': p1.file_sha256(body)}
            vc.check_e1_build_record(root, c, {'workers': 6, 'env_digest': ENV, **rec})

    READY = {'status': 'READY', 'verdict': None, 'batches_used': 2, 'e1_p_found': 5, 'e1_c_count': 1,
             'manifest_path': 'm.json'}
    MANIFEST = {'batches_used': 2, 'summary': {'classes': {'E1-P': 5, 'E1-C': 1}},
                'positions': [{'class': 'E1-P'}] * 5 + [{'class': 'E1-C'}]}
    INVALID = {'status': 'INVALID_INSUFFICIENT_E1P', 'verdict': 'INVALID_INSUFFICIENT_E1P', 'batches_used': 10,
               'e1_p_found': 4, 'e1_c_count': 0, 'manifest_path': None, 'manifest_sha256': None}

    def test_the_two_ends_pass(self):
        self._check(self.READY, self.MANIFEST)
        self._check(self.INVALID)

    def test_wrong_ends_are_refused(self):
        bad_ready = [({**self.READY, 'status': 'READYY'}, self.MANIFEST),
                     ({**self.READY, 'e1_p_found': 4}, self.MANIFEST),
                     ({**self.READY, 'manifest_path': 'other.json'}, self.MANIFEST),
                     (self.READY, {**self.MANIFEST, 'positions': self.MANIFEST['positions'][:-1]}),
                     (self.READY, {**self.MANIFEST, 'batches_used': 3}),
                     ({**self.READY, 'workers': 8}, self.MANIFEST),
                     (self.READY, None)]
        for rec, manifest in bad_ready:
            with self.subTest(rec=rec, manifest=manifest is not None), self.assertRaises(ValueError):
                self._check(rec, manifest)
        with self.assertRaises(ValueError):
            self._check(self.READY, self.MANIFEST, link=True)
        for rec in ({**self.INVALID, 'batches_used': 1}, {**self.INVALID, 'e1_p_found': 5},
                    {**self.INVALID, 'e1_p_found': -1}, {**self.INVALID, 'e1_p_found': True},
                    {**self.INVALID, 'verdict': None}, {**self.INVALID, 'manifest_path': 'm.json'}):
            with self.subTest(rec=rec), self.assertRaises(ValueError):
                self._check(rec)
        with self.assertRaises(ValueError):  # INVALID while a manifest file lies at the output path
            self._check(self.INVALID, self.MANIFEST)


class RunnerRetryTest(unittest.TestCase):
    """Implementation re-reviews of 93343f1 and 9848347: the start-up push publishes a local commit only when it is
    one stage's record commit (its record, that stage's outputs and log pairs, only added) and the record verifies."""

    def _run(self, commits, *, verify_exit: int = 0, on_verify: str = '', pre_commit=None, pre_push: str = '',
             last: str = 'prepare') -> tuple[str, str, str]:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            local, remote, bindir = tmp / 'checkout', tmp / 'remote.git', tmp / 'bin'
            local.mkdir()
            bindir.mkdir()

            def git(*args):
                return subprocess.check_output(['git', *args], cwd=local, text=True).strip()

            git('init', '-q', '-b', 'feat/v9')
            git('init', '-q', '--bare', str(remote))
            git('config', 'user.name', 'Test')
            git('config', 'user.email', 'test@example.invalid')
            git('remote', 'add', 'origin', str(remote))
            (local / 'src').mkdir()
            (local / 'src' / 'keep.py').write_text('x = 0\n', encoding='utf-8')
            git('add', '-A')
            git('commit', '-qm', 'baseline')
            git('push', '-qu', 'origin', 'feat/v9')
            base = git('rev-parse', 'HEAD')
            for files in commits:
                for rel, text in files.items():
                    (local / rel).parent.mkdir(parents=True, exist_ok=True)
                    (local / rel).write_text(text, encoding='utf-8')
                if pre_commit:
                    pre_commit(local)
                git('add', '-A')
                git('commit', '-qm', 'local commit')
            self.last_local_tip = git('rev-parse', 'HEAD')
            shim = bindir / 'python'  # verify of the tool stubbed; -c runs for real; anything else fails
            shim.write_text('#!/bin/sh\ncase "$1" in\n-m|scripts/check_track_b_frozen.py) exit 0 ;;\n'
                            f'scripts/v9_d_confirm.py) {on_verify} exit {verify_exit} ;;\n'
                            f'-c) exec "{sys.executable}" "$@" ;;\n*) exit 99 ;;\nesac\n', encoding='utf-8')
            shim.chmod(0o755)
            env = {**os.environ, 'PATH': f'{bindir}:{os.environ["PATH"]}'}
            if pre_push:
                hook = local / '.git' / 'hooks' / 'pre-push'
                hook.write_text('#!/bin/sh\nrm -- "$0"\n' + pre_push, encoding='utf-8')
                hook.chmod(0o755)
            done = subprocess.run(['bash', str(ROOT / 'scripts/v9_d_confirm_run.sh'), last], cwd=local, env=env,
                                  check=False, capture_output=True, text=True)
            self.last_output = done.stdout + done.stderr
            return base, git('rev-parse', 'HEAD'), git('--git-dir', str(remote), 'rev-parse', 'refs/heads/feat/v9')

    D = vc.D
    PREP = {f'{vc.D}/prepare.json': json.dumps({'verdict': 'IDENTITY_FAIL', 'workers': 6, 'g0_manifest': None,
                                                'environment': {'digest': ENV}})}
    SUITES = {f'{vc.D}/suites.json': '{}\n', 'docs/h7r/suites/O1-v9c-a.json': '{}\n',
              'docs/h7r/suites/O1-v9c-b.json': '{}\n', f'{vc.D}/stage-logs/suites-Ab12Cd34.log': 'log\n',
              f'{vc.D}/stage-logs/suites-Ab12Cd34.manifest.json': '{}\n'}

    def e1(self, status):
        return {f'{vc.D}/e1-build.json': json.dumps({'status': status}), f'{vc.D}/e1_v9d1c_manifest.json': '{}\n'}

    def assert_pushed(self, commits, **kw):
        _, head, published = self._run(commits, **kw)
        self.assertEqual(published, head)

    def assert_held(self, commits, **kw):
        base, _, published = self._run(commits, **kw)
        self.assertEqual(published, base)

    def test_local_record_commits_are_pushed(self):
        self.assert_pushed([self.PREP])
        self.assert_pushed([self.SUITES, self.e1('READY')])

    def test_a_commit_made_while_verifying_stops_the_push(self):
        # verify ran on a checkout that is no longer the checked tip: nothing is published
        sneak = 'echo y = 1 > src/sneak.py; git add src/sneak.py; git commit -qm sneak;'
        base, head, published = self._run([self.PREP], on_verify=sneak)
        self.assertEqual(published, base)
        self.assertNotEqual(head, self.last_local_tip)

    def test_a_commit_made_during_the_retry_push_stops_the_run(self):
        # the retry publishes the checked tip only, and no later stage is built on the moved HEAD (7th review)
        sneak = 'echo y = 1 > src/sneak.py && git add src/sneak.py && git commit -qm sneak\n'
        _, head, published = self._run([self.PREP], pre_push=sneak, last='unit')
        self.assertEqual(published, self.last_local_tip)
        self.assertNotEqual(head, self.last_local_tip)
        self.assertIn('moved while its local records were pushed', self.last_output)

    def test_a_record_commit_may_add_only_regular_files(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / 'local.json'
            target.write_text('{}', encoding='utf-8')
            ready = {f'{vc.D}/e1-build.json': json.dumps({'status': 'READY'})}
            base, _, published = self._run([ready], pre_commit=lambda local: (
                (local / vc.D / 'e1_v9d1c_manifest.json').symlink_to(target)))
        self.assertEqual(published, base)

    def test_stage_outputs_must_be_in_the_record_commit(self):
        no_suites = {k: v for k, v in self.SUITES.items() if 'O1-v9c-b' not in k}
        self.assert_held([no_suites])
        self.assert_held([{f'{vc.D}/e1-build.json': json.dumps({'status': 'READY'})}])

    def test_a_record_that_does_not_verify_is_not_pushed(self):
        self.assert_held([self.PREP], verify_exit=1)

    def test_unrelated_or_detached_files_are_not_pushed(self):
        d = vc.D
        for commits in ([{'src/other.py': 'y = 1\n'}, self.PREP],                       # a source change below
                        [{**self.PREP, 'src/keep.py': 'x = 1\n'}],                       # a source change inside
                        [{f'{d}/stage-logs/notes/draft.log': 'notes\n'}, self.PREP],     # a stray log
                        [{**self.PREP, f'{d}/stage-logs/arena-a-Ab12Cd34.log': 'log\n',  # another stage's log
                          f'{d}/stage-logs/arena-a-Ab12Cd34.manifest.json': '{}\n'}],
                        [{**self.PREP, f'{d}/stage-logs/prepare-Ab12Cd34.log': 'log\n'}],  # a log without manifest
                        [{'docs/h7r/suites/O1-v9c-a.json': '{}\n'}, self.PREP],          # a suite without suites
                        [{**self.PREP, 'docs/h7r/suites/O1-v9c-a.json': '{}\n'}],        # a suite in prepare
                        [{f'{d}/e1_v9d1c_manifest.json': '{}\n'}, self.PREP],            # a manifest alone
                        [self.e1('INVALID_INSUFFICIENT_E1P')],                            # a manifest, not READY
                        [{**self.PREP, f'{d}/unit.json': '{}\n'}]):                       # two records
            with self.subTest(files=[sorted(c) for c in commits]):
                self.assert_held(commits)


class StagesInTempRepoTest(unittest.TestCase):
    """prepare -> unit -> equiv -> suites -> arena-a in a temporary git repository (synthetic G0 inputs, the real
    prior records, fake agents with the contract assembly). Every ``verify`` runs before and after the commit."""

    def _git(self, tr, *cmd):
        subprocess.run(['git', *cmd], cwd=tr, check=True, capture_output=True)

    def _commit(self, tr, msg):
        self._git(tr, 'add', '-A')
        self._git(tr, 'commit', '-q', '-m', msg)

    def _repo(self, tr: Path) -> dict:
        self._git(tr, 'init', '-q')
        self._git(tr, 'config', 'user.email', 'test@example.com')
        self._git(tr, 'config', 'user.name', 'Test')
        task = tva.g0_task()
        item = task['item']
        obs_runs, d0_runs = tr / 'runs/obs', tr / 'runs/d0'
        obs_runs.mkdir(parents=True)
        d0_runs.mkdir(parents=True)
        (obs_runs / 'samples.json').write_text(json.dumps({'bundles': {'S400-A': [], 'S400-B': [item]}}),
                                               encoding='utf-8')
        rep = {'game_key': item['game_key'], 'whole_game_reproduced': True,
               'plies': {p: {**e, 'matched': True} for p, e in task['plies'].items()}}
        (obs_runs / 'replay.jsonl').write_text(json.dumps(rep) + '\n', encoding='utf-8')
        (d0_runs / 'normal.jsonl').write_text(json.dumps({'row_id': f"{item['game_key']}@6", 'd': task['d0']['6']})
                                              + '\n', encoding='utf-8')
        d0_doc, obs_doc = tr / da.D0_DOC, tr / da.OBS_DOC
        d0_doc.mkdir(parents=True)
        obs_doc.mkdir(parents=True)
        for s in ('prepare', 'unit', 'mistakes'):
            (d0_doc / f'{s}.json').write_text(json.dumps({'stage': s}), encoding='utf-8')
        (d0_doc / 'normal.json').write_text(json.dumps({'jsonl': 'runs/d0/normal.jsonl', 'jsonl_sha256':
                                                        p1.file_sha256(d0_runs / 'normal.jsonl')}), encoding='utf-8')
        (d0_doc / 'report.json').write_text(json.dumps({'experiment_sha256': 'd' * 64, 'verdict': 'D0_PASS'}),
                                            encoding='utf-8')
        (obs_doc / 'prepare.json').write_text(json.dumps({'experiment_sha256': 'e' * 64, 'samples_path':
                                                          'runs/obs/samples.json', 'samples_sha256':
                                                          p1.file_sha256(obs_runs / 'samples.json')}),
                                              encoding='utf-8')
        (obs_doc / 'replay.json').write_text(json.dumps({'replay_jsonl': 'runs/obs/replay.jsonl',
                                                         'replay_jsonl_sha256': p1.file_sha256(
                                                             obs_runs / 'replay.jsonl')}), encoding='utf-8')
        for rel in da.E1_EXCLUDE:
            (tr / rel).parent.mkdir(parents=True, exist_ok=True)
            (tr / rel).write_text('{"positions": []}', encoding='utf-8')
        (tr / vc.SUITE_DIR).mkdir(parents=True, exist_ok=True)
        for name in vc.SOURCE_SUITES:
            shutil.copy(ROOT / vc.SUITE_DIR / f'{name}.json', tr / vc.SUITE_DIR / f'{name}.json')
        for folder in da.CONTRACT_DIRS:
            shutil.copytree(ROOT / folder, tr / folder)
        shutil.copytree(ROOT / vc.PRIOR_DIR, tr / vc.PRIOR_DIR, ignore=shutil.ignore_patterns('stage-logs'))
        for rel in ('src/analysis/v9_d1.py', 'src/analysis/v9_relevance.py', *vc.SEED_FILES):
            (tr / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, tr / rel)
        (tr / 'dummy.py').write_text('x = 1\n', encoding='utf-8')
        c = vc.contract_body(ROOT)
        c['basis'] = {}
        c['inputs'] = {'g0': {k: v for k, v in da._inputs(tr).items() if k in ('observe', 'd0')},
                       'e1_exclude': [{'path': rel, 'sha256': p1.file_sha256(tr / rel)} for rel in vc.E1_EXCLUDE]}
        c['g0']['expected'] = {'games': 1, 'loser_plies': 2, 'checked_plies': 1}
        c['identity']['prior_sources'] = [{'path': rel, 'sha256': p1.file_sha256(tr / rel)}
                                          for rel in ('src/analysis/v9_d1.py', 'src/analysis/v9_relevance.py')]
        c['sources'] = [{'path': 'dummy.py', 'sha256': p1.file_sha256(tr / 'dummy.py')}]
        p1.publish(tr / vc.CONTRACT, c)
        (tr / '.gitignore').write_text('runs/\n', encoding='utf-8')
        self._commit(tr, 'init')
        return task

    def test_stages(self):
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            task = self._repo(tr)
            quiet = lambda *a, **k: None  # noqa: E731

            def args(**kw):
                base = dict(contract=None, workers=1, log_name=None, device='cpu', skip_runtime_for_tests=True,
                            threads_for_tests=True, env_digest_for_tests=ENV,
                            factory_for_tests=lambda side: real_tested(8) if side == 'tested' else real_opponent(8))
                return SimpleNamespace(**{**base, **kw})

            def verify(stage):
                return vc.verify(SimpleNamespace(contract=None, stage=stage), root=tr)

            # a seed-derivation file changed after approval: identity item 4 fails (prepare would record
            # IDENTITY_FAIL; a changed file pinned in the contract sources stops earlier, in load_contract)
            c_now, _, _ = vc.load_contract(None, tr)
            seed_file = tr / vc.SEED_FILES[0]
            original = seed_file.read_bytes()
            seed_file.write_bytes(original + b'\n# changed\n')
            items, _ = vc.identity_items(args(), c_now, tr)
            self.assertFalse(items['4 seed-derivation files = the prior run commits'])
            seed_file.write_bytes(original)
            items, _ = vc.identity_items(args(), c_now, tr)
            self.assertTrue(all(items.values()), items)

            prep = vc.prepare(args(cmd='prepare'), root=tr, log=quiet)
            self.assertIsNone(prep['verdict'], prep['identity'])
            self.assertEqual((prep['workers'], prep['environment']['digest']), (1, ENV))
            self.assertEqual(verify('prepare')['exit_code'], 0)
            self._commit(tr, 'prepare')
            self.assertEqual(verify('prepare')['exit_code'], 0)

            unit = vc.unit_stage(args(cmd='unit', test_modules=['tests.test_h7r_v9_stage1_seeds']), root=tr,
                                 log=quiet)
            self.assertTrue(unit['passed'])
            self._commit(tr, 'unit')

            def worker(t):
                task_, _root, _dev, _skip, cond = t
                env = vc.worker_env(cond)  # the real workers check before they compute
                row = da.equiv_game(task_, lambda it: tva.FakeG0Agent(task_, it['model_identity']))
                return {**row, 'env_digest': env}
            with self.assertRaises(ValueError):  # another worker count than prepare
                vc.equiv(args(cmd='equiv', workers=2, equiv_worker_for_tests=worker), root=tr, log=quiet)
            with self.assertRaises(ValueError):  # the environment changed since prepare
                vc.equiv(args(cmd='equiv', env_digest_for_tests='f' * 64, equiv_worker_for_tests=worker), root=tr,
                         log=quiet)
            eq = vc.equiv(args(cmd='equiv', equiv_worker_for_tests=worker), root=tr, log=quiet)
            self.assertEqual((eq['verdict'], eq['completeness']['complete']), ('G0_PASS', True))
            self.assertEqual(verify('equiv')['verdict'], 'G0_PASS')
            self._commit(tr, 'equiv')
            self.assertEqual(verify('equiv')['verdict'], 'G0_PASS')

            su = vc.suites_stage(args(cmd='suites'), root=tr, log=quiet)
            self.assertEqual({k: v['count'] for k, v in su['suites'].items()}, {'v9c-a': 600, 'v9c-b': 600})
            self.assertEqual(su['overlaps']['v9c-a_vs_v9c-b'], {'class_id': 0, 'history_id': 0})
            self.assertEqual({k: v['by_source_class_id_total'] for k, v in su['overlaps'].items()
                              if k != 'v9c-a_vs_v9c-b'}, {'v9c-a': 0, 'v9c-b': 0})
            self.assertIn(f'{vc.SUITE_DIR}/O1-v9-a.json', [s['path'] for s in su['sources']])
            self.assertEqual(verify('suites')['exit_code'], 0)
            self._commit(tr, 'suites')
            # a record whose source list misses O1-v9-a is refused, even though the rebuild would still be checked
            rec = json.loads((tr / vc.D / 'suites.json').read_text(encoding='utf-8'))
            short = {**rec, 'sources': [s for s in rec['sources'] if not s['path'].endswith('O1-v9-a.json')]}
            with self.assertRaises(ValueError):
                vc.check_suites_record(tr, short, vc.load_contract(None, tr)[0])

            eid = su['experiment_sha256']
            (tr / vc.D / 'e1-build.json').write_text(json.dumps({'contract_id': vc.CONTRACT_ID,
                                                                 'experiment_sha256': eid, 'status': 'READY'}),
                                                     encoding='utf-8')
            self._commit(tr, 'e1-build stand-in')

            def play(tasks):
                return [vc.play_game(t, lambda side, s: fake_assembled(side)) for t in tasks]
            ar = vc.arena_stage(args(cmd='arena-a', chunk_for_tests=play), root=tr, log=quiet)
            self.assertEqual((ar['games']['games'], ar['workers'], ar['env_digest']), (1200, 1, ENV))
            self.assertEqual(ar['games']['identity']['assembly'], vc.contract_body(ROOT)['identity']['assembly'])
            self.assertEqual(verify('arena-a')['exit_code'], 0)
            self._commit(tr, 'arena-a')
            self.assertEqual(verify('arena-a')['exit_code'], 0)
            del task


if __name__ == '__main__':
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    unittest.main()
