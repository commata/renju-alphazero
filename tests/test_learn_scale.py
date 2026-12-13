"""LEARN-SCALE-1 tools (scripts/learn_scale.py, analysis.tb_v3_fast6_net, hybrid.learn_scale_seeds): the parts that
run without models or a GPU. The engine stages themselves run only on the desktop (AGENTS.md 2.10)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import learn_scale as ls  # noqa: E402
from analysis import tb_v3_fast6_net as net  # noqa: E402
from hybrid import learn_scale_seeds as seeds  # noqa: E402

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

C5 = '4e28a62a4a31e462ea116a28d625a80bf2833fdcb30dccbd308b7271c2803024'
V10K = 'a' * 64
V1K = 'b' * 64


def _row(game_id, ply, split, *, kind='outcome', weight=0.1, mask=False, chash=None, target=1, flags=None):
    from hybrid.h6_labels import Row

    return Row(game_id=game_id, source='h7c-selfplay', split=split, ply=ply, moves=[], side_to_move='black',
               value_target=target, value_mask=mask, label_kind=kind, weight=weight,
               canonical_hash=chash or f'{game_id}/{ply}', flags=list(flags or []))


def _gid(seed, index):
    return f'h7c:c1:{seed}:{index}'


class SeedsTest(unittest.TestCase):
    def test_registry_has_no_conflict_in_this_checkout(self):
        bad = {k: v for k, v in seeds.conflicts(ROOT).items() if v}
        self.assertEqual(bad, {})

    def test_seed_values_and_layout(self):
        self.assertEqual(seeds.RECERT_INDICES, range(10, 70))
        self.assertEqual(seeds.arena_seeds(), {9134, 9135, 9136, 9137})
        self.assertIn(seeds.TRAIN_RUN_SEED, range(8801, 9000))
        self.assertIn(seeds.VAL_RUN_SEED, range(8801, 9000))


class ContractTest(unittest.TestCase):
    def test_contract_body_keys_approvals_sources(self):
        body = ls.contract_body(ROOT)
        self.assertEqual(set(body), ls.KEYS)
        self.assertEqual(body['approved'], {s: False for s in ls.APPROVALS})
        self.assertEqual(body['start']['value']['value_checkpoint_sha256'], C5)
        self.assertNotEqual(body['runtime']['certified_models']['value_checkpoint_sha256'], C5)
        self.assertEqual(body['stages'], ls.APPROVAL)
        self.assertIn('scripts/learn_scale.py', [r['path'] for r in body['sources']])
        self.assertEqual(body['conditions']['games'], [1000, 3000, 5000, 10000])

    def _write(self, tmp: Path, approved: dict) -> Path:
        body = ls.contract_body(ROOT)
        body['approved'] = approved
        path = tmp / 'c.json'
        path.write_text(json.dumps(body), encoding='utf-8')
        return path

    def test_load_contract_approval_order_and_stage_map(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ls, 'committed', return_value=True):
            ok = {s: s in ('prepare', 'suites', 'selfplay', 'train') for s in ls.APPROVALS}
            c, _, _ = ls.load_contract(self._write(Path(tmp), ok), ROOT, 'split')
            self.assertTrue(c['approved']['train'])
            with self.assertRaisesRegex(ValueError, 'eval .*not approved'):
                ls.load_contract(self._write(Path(tmp), ok), ROOT, 'eval')
            with self.assertRaisesRegex(ValueError, 'approved before'):
                ls.load_contract(self._write(Path(tmp), {s: s == 'arena' for s in ls.APPROVALS}), ROOT)

    def test_draft_json_keeps_every_approval_false(self):
        draft = json.loads((ROOT / ls.DRAFT_JSON).read_text(encoding='utf-8'))
        self.assertTrue(draft['approved'] and not any(draft['approved'].values()))


class FactoryTest(unittest.TestCase):
    def test_budget_is_one_merged_dictionary(self):
        from analysis import tb_v2_value

        config = net.agent_config()
        self.assertEqual((config['simulations'], config['tactical_simulations']), (400, 800))
        self.assertTrue(set(tb_v2_value.TB_V2_VALUE) & set(net.BUDGET))  # why it must be merged first

        def agent(**kwargs):
            return kwargs
        with self.assertRaises(TypeError):
            agent(**tb_v2_value.TB_V2_VALUE, **net.BUDGET)

    def test_check_allowed(self):
        net.check_allowed({'value_checkpoint_sha256': C5}, frozenset([C5]))
        for allowed in (frozenset(), frozenset(['short'])):
            with self.assertRaisesRegex(ValueError, 'no allowed'):
                net.check_allowed({'value_checkpoint_sha256': C5}, allowed)
        with self.assertRaisesRegex(ValueError, 'not an allowed model'):
            net.check_allowed({'value_checkpoint_sha256': V10K}, frozenset([C5]))

    def test_recert_entry_point_takes_only_r1_r2_and_one_sha(self):
        with mock.patch.object(net, '_build', return_value='agent') as build:
            net.make_recert_agent('r1', 'p', 'v', 1, 'cuda', value_sha256=C5)
            self.assertEqual(build.call_args.args[4], frozenset([C5]))
            for stage in ('agent', 'selfplay', 'r3', ''):
                with self.assertRaisesRegex(ValueError, 'entry point'):
                    net.make_recert_agent(stage, 'p', 'v', 1, 'cuda', value_sha256=C5)
            net.make_agent('p', 'v', 1, 'cuda', passed=frozenset([C5, V10K]))
            self.assertEqual(build.call_args.args[4], frozenset([C5, V10K]))

    def test_side_modes_need_their_worker_runtime(self):
        with mock.patch.dict(ls._W, {'runtime': 'fast6'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'fast5 agent outside'):
                ls.make_side({'mode': 'fast5', 'policy': 'p', 'value': 'v'}, 1, 'cuda')
        with mock.patch.dict(ls._W, {'runtime': 'fast5'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'fast6 agent outside'):
                ls.make_side({'mode': 'recert', 'stage': 'r1', 'policy': 'p', 'value': 'v', 'value_sha256': C5},
                             1, 'cuda')
            with self.assertRaisesRegex(ValueError, 'side mode'):
                ls.make_side({'mode': 'agent', 'policy': 'p', 'value': 'v', 'passed': [C5]}, 1, 'cuda')


class PassRecordsTest(unittest.TestCase):
    """The four refusal cases of draft section 5.4 at the record level (the factory refuses what is not passed)."""

    def _root(self, tmp, prepare, eval_=None):
        d = Path(tmp) / ls.D
        d.mkdir(parents=True)
        (d / 'prepare.json').write_text(json.dumps({'experiment_sha256': 'e', **prepare}), encoding='utf-8')
        if eval_ is not None:
            (d / 'eval.json').write_text(json.dumps({'experiment_sha256': 'e', **eval_}), encoding='utf-8')
        return Path(tmp)

    def test_no_model_before_r1_and_r2_failures(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ls, 'committed', return_value=True):
            root = self._root(tmp, {'verdict': 'STOP_RUNTIME', 'r1': {'verdict': 'FAIL'}, 'passed_models': []})
            with self.assertRaisesRegex(ValueError, 'R1 did not pass'):
                ls.passed_models(root, 'e', through='prepare')
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ls, 'committed', return_value=True):
            root = self._root(tmp, {'verdict': 'PASS', 'r1': {'verdict': 'PASS'}, 'passed_models': [C5]},
                              {'verdict': 'PASS', 'passed_models': [V10K]})
            self.assertEqual(ls.passed_models(root, 'e', through='prepare'), frozenset([C5]))
            self.assertEqual(ls.passed_models(root, 'e', through='eval'), frozenset([C5, V10K]))
            with self.assertRaisesRegex(ValueError, 'not an allowed model'):  # V1K failed or never passed R2
                net.check_allowed({'value_checkpoint_sha256': V1K}, ls.passed_models(root, 'e', through='eval'))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ls, 'committed', return_value=True):
            root = self._root(tmp, {'verdict': 'PASS', 'r1': {'verdict': 'PASS'}, 'passed_models': [C5]},
                              {'verdict': 'STOP_RUNTIME', 'passed_models': [V10K]})
            with self.assertRaisesRegex(ValueError, 'R2 did not pass'):
                ls.passed_models(root, 'e', through='eval')

    def test_uncommitted_pass_record_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ls, 'committed', return_value=False):
            root = self._root(tmp, {'verdict': 'PASS', 'r1': {'verdict': 'PASS'}, 'passed_models': [C5]})
            with self.assertRaisesRegex(ValueError, 'not committed'):
                ls.passed_models(root, 'e', through='prepare')


class SplitTest(unittest.TestCase):
    def _labelled(self):
        """Rows as h7c_labels leaves them: its salt split, then h6_labels.mask_cross_split."""
        from hybrid.h6_labels import mask_cross_split

        t, v = seeds.TRAIN_RUN_SEED, seeds.VAL_RUN_SEED
        rows = [
            _row(_gid(t, 0), 5, 'train', chash='A'),
            _row(_gid(t, 1), 5, 'val', chash='A'),                                   # salt dup, outcome
            _row(_gid(t, 2), 6, 'train', kind='proof_vcf', weight=1.0, chash='B'),
            _row(_gid(t, 3), 6, 'val', kind='proof_vcf', weight=1.0, chash='B'),      # salt dup, proof
            _row(_gid(t, 4), 7, 'val', mask=True, weight=0.0, chash='C', flags=['probe_position']),
            _row(_gid(t, 5), 8, 'val', kind='unlabelled', mask=True, weight=0.0, target=None),
            _row(_gid(t, 6), 9, 'val', mask=True, weight=0.0, chash='D', flags=['outcome_conflicts_proof']),
            _row(_gid(v, 0), 5, 'train', chash='A'),                                  # val run, in train run
            _row(_gid(v, 1), 5, 'train', chash='E'),
            _row(_gid(t, 7), 5, 'train', chash='E2'),
        ]
        mask_cross_split(rows)
        return [{'format': 'x', **r.to_dict()} for r in rows]

    def test_resplit_restores_mask_and_weight_together(self):
        rows = self._labelled()
        self.assertEqual(sum('cross_split_duplicate' in r['flags'] for r in rows), 2)
        out = ls.resplit(rows)
        by = {(r['game_id'], r['ply']): r for r in out['rows']}
        t, v = seeds.TRAIN_RUN_SEED, seeds.VAL_RUN_SEED
        self.assertEqual(out['restored'], {'proof': 1, 'outcome': 1})
        self.assertEqual((by[(_gid(t, 1), 5)]['value_mask'], by[(_gid(t, 1), 5)]['weight']), (False, 0.1))
        self.assertEqual((by[(_gid(t, 3), 6)]['value_mask'], by[(_gid(t, 3), 6)]['weight']), (False, 1.0))
        self.assertEqual(by[(_gid(t, 1), 5)]['split'], 'train')
        self.assertEqual(by[(_gid(v, 0), 5)]['split'], 'val')
        for key, flag in (((_gid(t, 4), 7), 'probe_position'), ((_gid(t, 6), 9), 'outcome_conflicts_proof')):
            self.assertEqual((by[key]['value_mask'], by[key]['weight'], by[key]['flags']), (True, 0.0, [flag]))
        self.assertTrue(by[(_gid(t, 5), 8)]['value_mask'])

    def test_resplit_refuses_other_runs_and_kinds(self):
        rows = self._labelled()
        with self.assertRaisesRegex(ValueError, 'not a LEARN-SCALE-1 run'):
            ls.resplit([{**rows[0], 'game_id': _gid(8812, 0)}])
        bad = {**rows[1], 'label_kind': 'mystery', 'flags': ['cross_split_duplicate'], 'value_mask': True}
        with self.assertRaisesRegex(ValueError, 'STOP_SPLIT'):
            ls.resplit([bad])

    def test_common_val_mask_and_condition_files(self):
        out = ls.resplit(self._labelled())['rows']
        excluded = ls.train_hashes(out) | {'E'}            # 'E': a replay train position
        n = ls.mask_common_val(out, excluded)
        self.assertEqual(n, 2)                              # val rows at A (train run) and E (replay)
        ls.check_rows(out)
        val = [r for r in out if r['split'] == 'val']
        self.assertTrue(all(r['value_mask'] for r in val if r['canonical_hash'] in excluded))
        small, big = ls.condition_rows(out, 3), ls.condition_rows(out, 10)
        self.assertEqual([r for r in small if r['split'] == 'val'], [r for r in big if r['split'] == 'val'])
        self.assertTrue(all(ls.game_index_of(r['game_id']) < 3 for r in small if r['split'] == 'train'))
        self.assertEqual(ls.mask_common_val(out, excluded), 0)   # masked once

    def test_check_rows_refuses_leakage_and_weightless_rows(self):
        from hybrid.h6_labels import LeakageError

        t, v = seeds.TRAIN_RUN_SEED, seeds.VAL_RUN_SEED
        rows = [r.to_dict() for r in (_row(_gid(t, 0), 5, 'train', chash='A'), _row(_gid(v, 0), 5, 'val', chash='A'))]
        with self.assertRaises(LeakageError):
            ls.check_rows(rows)
        with self.assertRaisesRegex(ValueError, 'without weight'):
            ls.check_rows([{**rows[0], 'weight': 0.0}])

    def test_jsonl_gz_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = ls.jsonl_gz_write(Path(tmp) / 'a.jsonl.gz', [{'x': 1}, {'y': 2}])
            b = ls.jsonl_gz_write(Path(tmp) / 'b.jsonl.gz', [{'x': 1}, {'y': 2}])
            self.assertEqual(a, b)
            self.assertEqual(ls.jsonl_gz_read(Path(tmp) / 'a.jsonl.gz'), [{'x': 1}, {'y': 2}])
            with gzip.open(Path(tmp) / 'a.jsonl.gz', 'rt') as fh:
                self.assertEqual(len(fh.read().splitlines()), 2)


class GeneratorTest(unittest.TestCase):
    def test_one_generator_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'selfplay' / 'generator.json'
            ls.check_generator(path, {'commit': 'c1', 'dirty': False})
            ls.check_generator(path, {'commit': 'c1', 'dirty': False})          # a resume on the same commit
            with self.assertRaisesRegex(ValueError, 'STOP_SOURCE: self-play started'):
                ls.check_generator(path, {'commit': 'c2', 'dirty': False})
            with self.assertRaisesRegex(ValueError, 'STOP_SOURCE: the tree is dirty'):
                ls.check_generator(path, {'commit': 'c1', 'dirty': True})


class CompareTest(unittest.TestCase):
    W = {'fast5': {'runtime': 'fast5'}, 'fast6': {'runtime': 'fast6'}}

    def _rows(self, runtime, moves=((7, 7), (7, 8))):
        return [{'game_index': i, 'runtime': runtime, 'moves': [list(m) for m in moves], 'truncated': False,
                 'plies': [{'route': 'tree', 'seconds': 1.0 if runtime == 'fast5' else 0.3}], 'game_seconds': 2.0,
                 'worker_identity': self.W[runtime]} for i in (10, 11)]

    def test_equal_games_pass_and_time_is_ignored(self):
        res = ls.compare_passes({'fast5': self._rows('fast5'), 'fast6': self._rows('fast6')},
                                {'fast5': {'runtime': 'fast5'}, 'fast6': {'runtime': 'fast6'}}, self.W,
                                'game_index', [10, 11])
        self.assertEqual(res['verdict'], 'PASS')

    def test_identity_is_checked_before_content(self):
        six = self._rows('fast6', moves=((1, 1),))
        six[0]['runtime'] = 'fast5'                      # another identity AND another content
        res = ls.compare_passes({'fast5': self._rows('fast5'), 'fast6': six},
                                {'fast5': {'runtime': 'fast5'}, 'fast6': {'runtime': 'fast6'}}, self.W,
                                'game_index', [10, 11])
        self.assertEqual((res['verdict'], res['failure']), ('FAIL', 'identity'))
        six = self._rows('fast6')
        six[1]['worker_identity'] = {'runtime': 'fast5'}
        res = ls.compare_passes({'fast5': self._rows('fast5'), 'fast6': six},
                                {'fast5': {'runtime': 'fast5'}, 'fast6': {'runtime': 'fast6'}}, self.W,
                                'game_index', [10, 11])
        self.assertEqual(res['failure'], 'identity')

    def test_content_difference_and_missing_games(self):
        res = ls.compare_passes({'fast5': self._rows('fast5'), 'fast6': self._rows('fast6', moves=((1, 1),))},
                                {'fast5': {'runtime': 'fast5'}, 'fast6': {'runtime': 'fast6'}}, self.W,
                                'game_index', [10, 11])
        self.assertEqual((res['verdict'], res['failure']), ('FAIL', 'equality'))
        res = ls.compare_passes({'fast5': self._rows('fast5'), 'fast6': self._rows('fast6')[:1]},
                                {'fast5': {'runtime': 'fast5'}, 'fast6': {'runtime': 'fast6'}}, self.W,
                                'game_index', [10, 11])
        self.assertEqual(res['failure'], 'identity')


class ArenaRulesTest(unittest.TestCase):
    def _train(self, **have):
        return {'conditions': {str(n): {'verdict': 'CANDIDATE' if have.get(f'c{n}', True) else 'NO_CANDIDATE'}
                               for n in ls.CONDITIONS}}

    def test_missing_candidate_table(self):
        self.assertEqual(ls.arena_plan('main', self._train()), {'play': True, 'tested': 10000, 'opponent': 'champion'})
        self.assertEqual(ls.arena_plan('aux', self._train())['opponent'], 1000)
        self.assertTrue(ls.arena_plan('main', self._train(c1000=False))['play'])
        self.assertEqual(ls.arena_plan('aux', self._train(c1000=False)), {'play': False, 'verdict': 'AUX_NO_CANDIDATE'})
        for arena in ('main', 'aux'):
            self.assertEqual(ls.arena_plan(arena, self._train(c10000=False))['verdict'], 'END_NO_CANDIDATE')
        self.assertEqual(ls.arena_plan('aux', self._train(c3000=False, c5000=False))['opponent'], 1000)

    def test_decide(self):
        def block(lower, upper, illegal=False):
            return {'illegal': illegal, 'bounds': {'P': {'lower_one_sided': lower, 'upper_one_sided': upper}}}
        self.assertEqual(ls.decide(block(0.01, 0.05), r3_ok=False), 'STOP_RUNTIME')
        self.assertEqual(ls.decide(block(0.01, 0.05, True), r3_ok=True), 'STOP_ILLEGAL')
        self.assertEqual(ls.decide(block(0.001, 0.05), r3_ok=True), 'STRONGER')
        self.assertEqual(ls.decide(block(-0.06, -0.021), r3_ok=True), 'WEAKER')
        self.assertEqual(ls.decide(block(-0.05, -0.02), r3_ok=True), 'NOT_ESTABLISHED')

    def test_val_digests_must_match(self):
        same = {'cycle_val': {'rows': 3, 'weight_sum': 1.0, 'sha256': 'x'}}
        ls.check_val_digests({1000: {'learn_scale': {'val_digests': same}},
                              10000: {'learn_scale': {'val_digests': same}}})
        with self.assertRaisesRegex(ValueError, 'STOP_SPLIT'):
            ls.check_val_digests({1000: {'learn_scale': {'val_digests': same}},
                                  10000: {'learn_scale': {'val_digests': {**same, 'x': 1}}}})


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TensorTest(unittest.TestCase):
    def test_apply_keep_and_digest(self):
        import torch

        data = {'value': torch.tensor([1.0, -1.0, 0.0]), 'weight': torch.tensor([0.1, 1.0, 0.1]),
                'ply': torch.tensor([5, 6, 7], dtype=torch.int16)}
        kept = ls.apply_keep(data, [True, False, True])
        self.assertEqual(kept['value'].tolist(), [1.0, 0.0])
        self.assertEqual(ls.val_digest(kept), ls.val_digest(ls.apply_keep(data, [True, False, True])))
        self.assertNotEqual(ls.val_digest(kept)['sha256'], ls.val_digest(data)['sha256'])
        with self.assertRaisesRegex(ValueError, 'one per row'):
            ls.apply_keep(data, [True])


class RunnerTest(unittest.TestCase):
    def test_runner_stages_match_the_tool_and_parse(self):
        text = (ROOT / 'scripts/learn_scale_run.sh').read_text(encoding='utf-8')
        stages = re.search(r'^STAGES=\(([^)]*)\)', text, re.M).group(1).split()
        self.assertEqual(tuple(stages), ls.STAGES)
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/learn_scale_run.sh')], check=True)
        self.assertIn('selfplay_pinned', text)


def _ident(name):
    return {'policy_checkpoint_sha256': 'p' * 64, 'policy_metadata_sha256': 'q' * 64,
            'value_checkpoint_sha256': name, 'value_metadata_sha256': 'm' * 64}


class StopTest(unittest.TestCase):
    """Review B1: nothing runs after a STOP_* record (the tool and the runner)."""

    def test_tool_refuses_a_stage_after_a_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / ls.D
            d.mkdir(parents=True)
            (d / 'eval.json').write_text(json.dumps({'verdict': 'PASS'}), encoding='utf-8')
            ls.check_not_stopped(Path(tmp), 'arena-aux')
            (d / 'arena-main.json').write_text(json.dumps({'verdict': 'STOP_RUNTIME'}), encoding='utf-8')
            for stage in ('arena-aux', 'judge'):
                with self.assertRaisesRegex(ValueError, 'arena-main recorded STOP_RUNTIME'):
                    ls.check_not_stopped(Path(tmp), stage)
            ls.check_not_stopped(Path(tmp), 'arena-main')

    def _run(self, verdicts: dict) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / ls.D
            d.mkdir(parents=True)
            for stage in ls.STAGES:
                body = {} if verdicts.get(stage) is None else {'verdict': verdicts[stage]}
                (d / f'{stage}.json').write_text(json.dumps(body), encoding='utf-8')
            script = (f'set -euo pipefail; LEARN_SCALE_SOURCE_ONLY=1 source {ROOT}/scripts/learn_scale_run.sh; '
                      'run_stage() { echo "ran $1"; }; report() { :; }; run_all judge')
            out = subprocess.run(['bash', '-c', script], cwd=tmp, capture_output=True, text=True, check=True)
            return out.stdout

    def test_runner_stops_after_an_r3_failure(self):
        out = self._run({'prepare': 'PASS', 'eval': 'PASS', 'arena-main': 'STOP_RUNTIME'})
        self.assertIn('ran arena-main', out)
        self.assertNotIn('ran arena-aux', out)
        self.assertNotIn('ran judge', out)
        self.assertIn('arena-main recorded STOP_RUNTIME', out)

    def test_runner_runs_through_without_a_stop(self):
        out = self._run({'prepare': 'PASS', 'eval': 'PASS', 'arena-main': 'NOT_ESTABLISHED',
                         'arena-aux': 'AUX_NO_CANDIDATE'})
        self.assertIn('ran judge', out)
        self.assertIn('done', out)
        out = self._run({'prepare': 'STOP_RUNTIME'})
        self.assertNotIn('ran suites', out)


class RecertVerifyTest(unittest.TestCase):
    """Review B2: R1 / R2 / R3 are recomputed from their raw files, never taken from the stored verdict."""

    def setUp(self):
        self.patches = [mock.patch.object(ls, 'selfplay_identity', side_effect=lambda seed, model, dev, git, rt, pur:
                                          {'run': seed, 'models': model, 'runtime': rt, 'purpose': pur}),
                        mock.patch.object(ls, 'expected_worker', side_effect=lambda mode, dev: {'runtime': mode})]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def _record(self, root: Path, model: dict, *, differ: bool = False) -> dict:
        import h7c_selfplay as sp

        names, passes, identities = ('fast5', 'fast6', 'fast6_w8'), {}, {}
        for n in names:
            rt = 'fast5' if n == 'fast5' else 'fast6'
            identities[n] = ls.selfplay_identity(seeds.RECERT_SEED, model, 'cuda', {}, rt, 'learn-scale-r1')
            passes[n] = [{**identities[n], 'game_index': i, 'game_seed': sp.game_seed(seeds.RECERT_SEED, ls.CYCLE, i),
                          'opening_seed': sp.opening_seed(seeds.RECERT_SEED, ls.CYCLE, i),
                          'moves': [[i, 1 if (differ and n == 'fast6' and i == 12) else 0]],
                          'worker_identity': {'runtime': rt}, 'seconds': 0.5}
                         for i in seeds.RECERT_INDICES]
        workers = {n: {'runtime': 'fast5' if n == 'fast5' else 'fast6'} for n in names}
        want = list(seeds.RECERT_INDICES)
        result = ls.compare_passes({k: passes[k] for k in ('fast5', 'fast6')}, identities, workers, 'game_index', want)
        check = {'workers': 8, **ls.compare_passes({'fast6': passes['fast6'], 'fast6_w8': passes['fast6_w8']},
                                                   identities, workers, 'game_index', want)}
        raw = root / 'r1.jsonl.gz'
        sha = ls.jsonl_gz_write(raw, ({'pass': n, **r} for n in names for r in passes[n]))
        return {'stage': 'r1', 'model': model, 'workers': {'fast5': 6, 'fast6': 6, 'fast6_w8': 8},
                'identities': identities, **result, 'worker_check': check, 'wall_seconds': {},
                'raw': {'path': 'r1.jsonl.gz', 'sha256': sha}}

    def test_recomputes_and_refuses_a_missing_or_changed_raw_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, model = Path(tmp), _ident(C5)
            rec = self._record(root, model)
            self.assertEqual(ls.recompute_recert(root, rec, 'r1', model, 'cuda', {})['verdict'], 'PASS')
            with self.assertRaisesRegex(ValueError, 'another model'):
                ls.recompute_recert(root, rec, 'r1', _ident(V10K), 'cuda', {})
            (root / 'r1.jsonl.gz').unlink()
            with self.assertRaisesRegex(ValueError, 'missing or changed'):
                ls.recompute_recert(root, rec, 'r1', model, 'cuda', {})

    def test_a_stored_pass_over_differing_games_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, model = Path(tmp), _ident(C5)
            rec = self._record(root, model, differ=True)
            self.assertEqual(rec['verdict'], 'FAIL')
            forged = {**rec, 'verdict': 'PASS', 'failure': None}
            with self.assertRaisesRegex(ValueError, 'does not recompute'):
                ls.recompute_recert(root, forged, 'r1', model, 'cuda', {})

    def test_prepare_verdict_and_workers_recompute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = {'start': {'policy': {'policy_checkpoint_sha256': 'p' * 64, 'policy_metadata_sha256': 'q' * 64},
                           'value': {'value_checkpoint_sha256': C5, 'value_metadata_sha256': 'm' * 64}}}
            r1 = {**self._record(root, _ident(C5)), 'wall_seconds': {'fast5': 9, 'fast6': 5, 'fast6_w8': 4}}
            rec = {'r1': r1, 'device': ls.DEVICE, 'git': {}, 'verdict': 'PASS', 'passed_models': [C5], 'workers': 8}
            ls.verify_prepare(root, c, rec)
            with self.assertRaisesRegex(ValueError, 'worker choice'):
                ls.verify_prepare(root, c, {**rec, 'workers': 6})
            with self.assertRaisesRegex(ValueError, "ran on 'cpu'"):   # a CPU record never certifies CUDA
                ls.verify_prepare(root, c, {**rec, 'device': 'cpu'})

    def test_r3_is_recomputed_from_the_replay_file(self):
        import h7r_eval as cli

        tasks = [{'key': f'k{i}', 'pair': i // 2} for i in range(30)]
        games = {t['key']: {'key': t['key'], 'moves': [1], 'worker_identity': {'runtime': 'fast6'}} for t in tasks}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cli, 'check_games'):
            root = Path(tmp)
            r3_keys = [t['key'] for t in tasks if t['pair'] < ls.R3_PAIRS]
            replay = [{**games[k], 'worker_identity': {'runtime': 'fast5'}} for k in r3_keys]
            replay[3] = {**replay[3], 'moves': [2]}
            sha = ls.jsonl_gz_write(root / 'r3.jsonl.gz', replay)
            r3 = {'verdict': 'PASS', 'raw': {'path': 'r3.jsonl.gz', 'sha256': sha}}
            arm = {'name': 'a', 'signature': 's'}
            self.assertEqual(ls.recompute_r3(root, arm, r3, games, tasks, 'cuda')['verdict'], 'FAIL')
            with self.assertRaisesRegex(ValueError, 'missing or changed'):
                ls.recompute_r3(root, arm, {**r3, 'raw': {**r3['raw'], 'sha256': '0' * 64}}, games, tasks, 'cuda')


class ModelIdentityTest(unittest.TestCase):
    """Review M1: the four SHA-256 of what the agent loaded must be the expected ones, on fast5 and fast6."""

    def test_fast6_side_with_other_policy_is_refused(self):
        from types import SimpleNamespace

        want = _ident(C5)
        agent = SimpleNamespace(learn_scale_models={**want, 'policy_checkpoint_sha256': 'x' * 64})
        side = {'mode': 'agent', 'policy': 'p', 'value': 'v', 'passed': [C5], 'models': want}
        with mock.patch.dict(ls._W, {'runtime': 'fast6'}, clear=True), \
                mock.patch.object(net, 'make_agent', return_value=agent):
            with self.assertRaisesRegex(ValueError, 'policy_checkpoint_sha256'):
                ls.make_side(side, 1, 'cuda')
            agent.learn_scale_models = dict(want)
            self.assertIs(ls.make_side(side, 1, 'cuda'), agent)
        with self.assertRaisesRegex(ValueError, 'without its expected'):
            ls.check_side_models({'models': None}, want)

    def test_fast5_side_checks_the_loaded_files(self):
        import h7c_budget as hb

        want = _ident(C5)
        side = {'mode': 'fast5', 'policy': 'p', 'value': 'v', 'models': want}
        with mock.patch.dict(ls._W, {'runtime': 'fast5'}, clear=True), \
                mock.patch.object(hb, 'make_budget_agent', return_value='agent'), \
                mock.patch.object(net, 'check_budget'), \
                mock.patch.object(ls, 'loaded_models', return_value={**want, 'value_metadata_sha256': 'z' * 64}):
            with self.assertRaisesRegex(ValueError, 'value_metadata_sha256'):
                ls.make_side(side, 1, 'cuda')


class ResumeTest(unittest.TestCase):
    """Review M2 / M3: a resumed condition must be this run's; an append never joins two rows."""

    def _want(self):
        return {'format': 'f', 'cycle': 1, 'config': {'epochs': 3, 'seed': 1},
                'inputs': {'config_sha256': 'c' * 64, 'parent_checkpoint_sha256': C5, 'cycle_labels_sha256': 'l',
                           'replay_labels_sha256': 'r', 'source': {'models': _ident(C5)}},
                'learn_scale': {'experiment_sha256': 'e', 'condition': 1000, 'val_digests': {'x': 1}}}

    def test_other_config_or_inputs_are_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, want = Path(tmp), self._want()
            ls.check_resumed(out, {**want, 'verdict': 'NO_CANDIDATE'}, want, 1000)
            stale = {**want, 'verdict': 'NO_CANDIDATE', 'config': {'epochs': 99, 'seed': 1}}
            with self.assertRaisesRegex(ValueError, 'another config'):
                ls.check_resumed(out, stale, want, 1000)
            stale = {**want, 'verdict': 'NO_CANDIDATE', 'inputs': {**want['inputs'], 'config_sha256': 'd' * 64}}
            with self.assertRaisesRegex(ValueError, 'another inputs'):
                ls.check_resumed(out, stale, want, 1000)
            other = {**want['learn_scale'], 'experiment_sha256': 'o'}
            stale = {**want, 'verdict': 'NO_CANDIDATE', 'learn_scale': other}
            with self.assertRaisesRegex(ValueError, 'another learn_scale'):
                ls.check_resumed(out, stale, want, 1000)

    def test_candidate_files_and_metadata_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, want = Path(tmp), self._want()
            (out / 'best.pt').write_bytes(b'pt')
            meta = {'learn_scale_condition': 1000, 'config': want['config'], 'parent_value_checkpoint_sha256': C5,
                    'training_sources': {'cycle_labels_sha256': 'l', 'replay_anchor_labels_sha256': 'r'},
                    'source_models': _ident(C5)}
            (out / 'best.json').write_text(json.dumps(meta), encoding='utf-8')
            cand = {'checkpoint_sha256': ls.file_sha256(out / 'best.pt'),
                    'metadata_sha256': ls.file_sha256(out / 'best.json')}
            rec = {**want, 'verdict': 'CANDIDATE', 'candidate': cand}
            ls.check_resumed(out, rec, want, 1000)
            with self.assertRaisesRegex(ValueError, 'not of this condition'):
                ls.check_resumed(out, rec, want, 3000)
            (out / 'best.pt').write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, "not the record's"):
                ls.check_resumed(out, rec, want, 1000)
            with self.assertRaisesRegex(ValueError, 'candidate files without'):
                ls.check_resumed(out, {**want, 'verdict': 'NO_CANDIDATE'}, want, 1000)

    def test_append_after_a_row_without_newline(self):
        import h7c_arena as ar
        import h7c_selfplay as sp

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'g.jsonl'
            path.write_text('{"game_index":0,"r":1}', encoding='utf-8')     # complete row, newline lost
            self.assertEqual(set(sp.load_finished(path, {'r': 1}, log=lambda *a, **k: None)), {0})
            ls.terminate_last_line(path)
            with path.open('a', encoding='utf-8') as fh:
                fh.write('{"game_index":1,"r":1}\n')
            self.assertEqual(set(sp.load_finished(path, {'r': 1}, log=lambda *a, **k: None)), {0, 1})
            ls.terminate_last_line(path)
            self.assertEqual(path.read_text(encoding='utf-8').count('\n'), 2)   # nothing added to a clean end
            arena = Path(tmp) / 'a.jsonl'
            arena.write_text('{"key":"k0","signature":"s"}\n{"key":"k1","signature":"s"}', encoding='utf-8')
            self.assertEqual(set(ar.load_finished(arena, {'k0', 'k1', 'k2'}, 's', log=lambda *a, **k: None)),
                             {'k0', 'k1'})
            ls.terminate_last_line(arena)
            with arena.open('a', encoding='utf-8') as fh:
                fh.write('{"key":"k2","signature":"s"}\n')
            self.assertEqual(len(ls.read_jsonl(arena)), 3)


class MinorRulesTest(unittest.TestCase):
    def test_block_reading_agrees_with_the_verdict(self):
        p = {'lower_one_sided': -0.05, 'upper_one_sided': -0.01}
        block = {'illegal': False, 'bounds': {'P': p}}
        self.assertEqual(ls.reading(p), 'NOT_ESTABLISHED')
        self.assertEqual(ls.decide(block, r3_ok=True), ls.reading(p))
        self.assertEqual(ls.reading({'lower_one_sided': -0.05, 'upper_one_sided': -0.021}), 'WEAKER')

    def test_worker_choice(self):
        ok = {'workers': 8, 'verdict': 'PASS'}
        self.assertEqual(ls.choose_workers({'worker_check': ok, 'wall_seconds': {'fast6': 10, 'fast6_w8': 8}}), 8)
        self.assertEqual(ls.choose_workers({'worker_check': ok, 'wall_seconds': {'fast6': 8, 'fast6_w8': 10}}), 6)
        bad = {'workers': 8, 'verdict': 'FAIL'}
        self.assertEqual(ls.choose_workers({'worker_check': bad, 'wall_seconds': {'fast6': 10, 'fast6_w8': 1}}), 6)
        self.assertEqual(ls.choose_workers({'worker_check': None, 'wall_seconds': {}}), 6)

    def test_no_r2_without_a_10000_candidate(self):
        train = {'conditions': {'10000': {'verdict': 'NO_CANDIDATE'},
                                '1000': {'verdict': 'CANDIDATE', 'candidate': {'checkpoint_sha256': V1K,
                                                                               'metadata_sha256': 'm' * 64}}}}
        c = {'start': {'policy': {'policy_checkpoint_sha256': 'p' * 64, 'policy_metadata_sha256': 'q' * 64}}}
        rec = {'r2': {'10000': {'verdict': 'NO_CANDIDATE'}, '1000': {'verdict': 'SKIPPED_NO_10000'}},
               'passed_models': [], 'failed': [], 'verdict': 'PASS', 'git': {}}
        with mock.patch.object(ls, 'committed_record', return_value={**train, 'workers': 6}), \
                mock.patch.object(ls, 'recompute_recert') as again:
            ls.verify_eval(Path('.'), c, 'e', rec)
            again.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'should not have been re-certified'):
                ls.verify_eval(Path('.'), c, 'e', {**rec, 'r2': {**rec['r2'], '1000': {'verdict': 'PASS'}}})


class RecertPlanTest(RecertVerifyTest):
    """Re-review Major 2: the passes and worker counts come from the contract, not from the record."""

    def test_r1_without_or_with_another_worker_check_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, model = Path(tmp), _ident(C5)
            rec = self._record(root, model)
            no_check = {**rec, 'workers': {'fast5': 6, 'fast6': 6}, 'worker_check': None}
            with self.assertRaisesRegex(ValueError, 'the contract fixes'):
                ls.recompute_recert(root, no_check, 'r1', model, 'cuda', {})
            nine = {**rec, 'workers': {'fast5': 6, 'fast6': 6, 'fast6_w9': 9},
                    'worker_check': {**rec['worker_check'], 'workers': 9}}
            with self.assertRaisesRegex(ValueError, 'the contract fixes'):
                ls.recompute_recert(root, nine, 'r1', model, 'cuda', {})
            nine_check = {**rec, 'worker_check': {**rec['worker_check'], 'workers': 9}}
            with self.assertRaisesRegex(ValueError, 'worker check'):
                ls.recompute_recert(root, nine_check, 'r1', model, 'cuda', {})

    def test_r2_takes_prepare_workers_and_two_passes(self):
        self.assertEqual(ls.recert_plan('r2', 8), {'fast5': 8, 'fast6': 8})
        with self.assertRaisesRegex(ValueError, 'r2 with 9'):
            ls.recert_plan('r2', 9)
        with tempfile.TemporaryDirectory() as tmp:
            root, model = Path(tmp), _ident(V10K)
            rec = {**self._record(root, model), 'stage': 'r2'}
            with self.assertRaisesRegex(ValueError, 'the contract fixes'):   # a third pass in an R2 record
                ls.recompute_recert(root, rec, 'r2', model, 'cuda', {}, workers=6)


class ArenaVerifyTest(unittest.TestCase):
    """Re-review Major 1: the arena's suite, identity and raw game list are checked, not taken from the record."""

    def test_game_list_duplicates_missing_and_worker(self):
        tasks = [{'key': f'k{i}'} for i in range(4)]
        rows = [{'key': f'k{i}', 'worker_identity': {'runtime': 'fast6'}} for i in range(4)]
        w = {'runtime': 'fast6'}
        self.assertEqual(set(ls.check_game_list(rows, tasks, w, 'x')), {'k0', 'k1', 'k2', 'k3'})
        with self.assertRaisesRegex(ValueError, 'twice'):
            ls.check_game_list(rows + [rows[0]], tasks, w, 'x')
        with self.assertRaisesRegex(ValueError, 'missing'):
            ls.check_game_list(rows[:3], tasks, w, 'x')
        with self.assertRaisesRegex(ValueError, 'worker'):
            ls.check_game_list(rows[:3] + [{'key': 'k3', 'worker_identity': {'runtime': 'fast5'}}], tasks, w, 'x')

    def test_suite_and_identity_must_be_the_committed_ones(self):
        c = {'start': {'policy': {'policy_checkpoint_sha256': 'p' * 64, 'policy_metadata_sha256': 'q' * 64},
                       'value': {'value_checkpoint_sha256': C5, 'value_metadata_sha256': 'm' * 64}}}
        cand = {'checkpoint_sha256': V10K, 'metadata_sha256': 'm' * 64}
        train = {'conditions': {str(n): {'verdict': 'CANDIDATE', 'candidate': cand} for n in ls.CONDITIONS}}
        suites = {'suites': {lb: {'path': ls.suite_path(lb), 'sha256': lb * 8} for lb, _ in seeds.SUITE_ORDER}}
        records = {'train': train, 'suites': suites, 'prepare': {'workers': 6}}
        ident = lambda *a: {'arena': a[1], 'suite': a[2], 'suite_sha256': a[3]['sha256']}  # noqa: E731
        arms = {lb: {'seed': sd, 'suite': suites['suites'][lb],
                     'identity': ident(None, 'main', lb, suites['suites'][lb]),
                     'name': f'arena-main_{lb}_V10000_vs_champion_S400'}
                for lb, sd in seeds.ARENA_GAME_SEEDS['main'].items()}
        rec = {'played': True, 'tested': ls.model_identity(c, {'value_checkpoint_sha256': V10K,
                                                                  'value_metadata_sha256': 'm' * 64}),
               'opponent': ls.champion(c)['identity'], 'arms': arms, 'git': {}, 'r3': {}, 'r3_ok': True,
               'block': {}, 'verdict': 'NOT_ESTABLISHED'}
        again = {'r3': {}, 'r3_ok': True, 'block': {}, 'verdict': 'NOT_ESTABLISHED'}
        with mock.patch.object(ls, 'committed_record', side_effect=lambda root, st, eid: records[st]), \
                mock.patch.object(ls, 'passed_models', return_value=frozenset([C5, V10K])), \
                mock.patch.object(ls, 'arena_identity', side_effect=ident), \
                mock.patch.object(ls, 'recompute_arena', return_value=again):
            ls.verify_arena(Path('.'), c, 'e', rec, 'main')
            other = {'path': 'docs/h7r/suites/O1-dev-a.json', 'sha256': 'f' * 64}
            bad = {**rec, 'arms': {**arms, 'ls-a': {**arms['ls-a'], 'suite': other}}}
            with self.assertRaisesRegex(ValueError, 'committed suites record'):
                ls.verify_arena(Path('.'), c, 'e', bad, 'main')
            bad = {**rec, 'arms': {**arms, 'ls-b': {**arms['ls-b'], 'identity': {'arena': 'aux'}}}}
            with self.assertRaisesRegex(ValueError, 'identity does not recompute'):
                ls.verify_arena(Path('.'), c, 'e', bad, 'main')


if __name__ == '__main__':
    unittest.main()
