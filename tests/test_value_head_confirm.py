"""VALUE-HEAD-CONFIRM-1 tools (scripts/value_head_confirm.py, hybrid.value_head_confirm_seeds, the runner): the parts
that run without the real models or a GPU. The engine stages run only on the desktop (AGENTS.md 2.10)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import value_head as vh  # noqa: E402
import value_head_confirm as vc  # noqa: E402
from hybrid import value_head_confirm_seeds as seeds  # noqa: E402
from hybrid import value_head_seeds as vhs  # noqa: E402

C5 = '4e28a62a4a31e462ea116a28d625a80bf2833fdcb30dccbd308b7271c2803024'
H8 = 'ae31c4b3'
LS = '849ec47c'


class SeedsTest(unittest.TestCase):
    def test_registry_has_no_conflict_in_this_checkout(self):
        self.assertEqual({k: v for k, v in seeds.conflicts(ROOT).items() if v}, {})

    def test_seed_values(self):
        self.assertEqual(seeds.RECERT_SEED, 8800)
        self.assertEqual(seeds.RECERT_INDICES, range(10, 70))
        self.assertEqual(seeds.ARENA_GAME_SEEDS, {'main': {'vhc-a': 9145, 'vhc-b': 9146},
                                                  'aux': {'vhc-a': 9147, 'vhc-b': 9148}})
        self.assertEqual(seeds.SUITE_ORDER, (('vhc-a', 202612161), ('vhc-b', 202612162)))
        self.assertEqual(seeds.BOOTSTRAP_SEED, 20261611)
        self.assertEqual(seeds.OWN_FILES, ('docs/h7r/suites/O1-vhc-a.json', 'docs/h7r/suites/O1-vhc-b.json'))

    def test_seeds_differ_from_value_head_1_and_learn_scale(self):
        from hybrid import learn_scale_seeds as lss

        self.assertFalse(seeds.arena_seeds() & vhs.arena_seeds())
        self.assertFalse(seeds.arena_seeds() & lss.arena_seeds())
        self.assertNotIn(seeds.BOOTSTRAP_SEED, {vhs.BOOTSTRAP_SEED, lss.BOOTSTRAP_SEED})
        self.assertFalse({s for _, s in seeds.SUITE_ORDER} & {s for _, s in vhs.SUITE_ORDER})

    def test_conflicts_checks_the_value_head_1_registry(self):
        with mock.patch.object(vhs, 'all_seeds', return_value={9145}):
            self.assertTrue(seeds.conflicts(ROOT)['value_head_1'])


class ContractTest(unittest.TestCase):
    def test_contract_body(self):
        body = vc.contract_body(ROOT)
        self.assertEqual(set(body), vc.KEYS)
        self.assertEqual(body['approved'], {s: False for s in vc.APPROVALS})
        self.assertEqual(body['stages'], vc.APPROVAL)
        self.assertEqual(body['models']['C5']['identity']['value_checkpoint_sha256'], C5)
        self.assertTrue(body['models']['h8x128']['identity']['value_checkpoint_sha256'].startswith(H8))
        self.assertTrue(body['models']['LS10000']['identity']['value_checkpoint_sha256'].startswith(LS))
        self.assertEqual(body['arena']['stats']['bootstrap']['labels'], ['vhc-a', 'vhc-b'])
        self.assertEqual([r['path'] for r in body['sources']], list(vc.SOURCES))
        self.assertEqual(body['suites']['exclude']['commit'], vc.git_out(ROOT, 'rev-parse', 'HEAD').strip())
        excluded = [r['path'] for r in body['suites']['exclude']['sources']]
        for rel in ('docs/h7r/suites/O1-vh-a.json', 'docs/h7r/suites/O1-vh-b.json', 'docs/h7r/suites/O1-ls-a.json',
                    vh.CONTRACT, vh.ls.CONTRACT):
            self.assertIn(rel, excluded)
        self.assertFalse(set(excluded) & set(seeds.OWN_FILES))

    def _write(self, tmp: Path, approved: dict, **change) -> Path:
        body = vc.contract_body(ROOT)
        body['approved'] = approved
        for k, v in change.items():
            body[k] = v
        path = tmp / 'c.json'
        path.write_text(json.dumps(body), encoding='utf-8')
        return path

    def test_load_contract_approval_order_and_stage_map(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(vc, 'committed', return_value=True):
            ok = {s: s in ('prepare', 'suites', 'recert') for s in vc.APPROVALS}
            c, _, _ = vc.load_contract(self._write(Path(tmp), ok), ROOT, 'recert')
            self.assertTrue(c['approved']['recert'])
            for stage in ('arena-main', 'arena-aux', 'judge'):
                with self.assertRaisesRegex(ValueError, 'arena .*not approved'):
                    vc.load_contract(self._write(Path(tmp), ok), ROOT, stage)
            with self.assertRaisesRegex(ValueError, 'approved before'):
                vc.load_contract(self._write(Path(tmp), {s: s == 'arena' for s in vc.APPROVALS}), ROOT)

    def _refused(self, msg: str, **change):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(vc, 'committed', return_value=True):
            with self.assertRaisesRegex(ValueError, msg):
                vc.load_contract(self._write(Path(tmp), {s: False for s in vc.APPROVALS}, **change), ROOT)

    def test_load_contract_refuses_any_changed_field(self):
        body = vc.contract_body(ROOT)
        arena = json.loads(json.dumps(body['arena']))
        arena['stats']['bootstrap']['samples'] = 2
        self._refused(r"differs from this checkout in \['arena'\]", arena=arena)
        arena = json.loads(json.dumps(body['arena']))
        arena['stats']['bootstrap']['labels'] = ['vh-a', 'vh-b']
        self._refused(r"\['arena'\]", arena=arena)
        recert = json.loads(json.dumps(body['recertification']))
        recert['games']['seed'] = 123
        self._refused(r"\['recertification'\]", recertification=recert)
        self._refused(r"\['seeds'\]", seeds={**body['seeds'], 'bootstrap': 1})
        self._refused(r"\['rules'\]", rules={**body['rules'], 'alpha_one_sided': 0.05})
        models = json.loads(json.dumps(body['models']))
        models['h8x128']['identity']['value_checkpoint_sha256'] = '0' * 64
        self._refused(r"\['models'\]", models=models)
        self._refused(r"\['draft'\]", draft={**body['draft'], 'sha256': '0' * 64})
        basis = json.loads(json.dumps(body['basis']))
        basis['learn_scale_train']['sha256'] = '0' * 64
        self._refused(r"\['basis'\]", basis=basis)

    def test_load_contract_refuses_changed_sources(self):
        body = vc.contract_body(ROOT)
        sources = [dict(r) for r in body['sources']]
        sources[0]['sha256'] = '0' * 64
        self._refused('pinned sources', sources=sources)
        self._refused('source list', sources=[])
        self._refused('source list', sources=body['sources'] + body['sources'][:1])
        self._refused('source list', sources=body['sources'][1:])


class _Repo:
    """A temporary git repository with the suite folder and every exclusion folder."""

    def __init__(self, tmp: str):
        self.root = Path(tmp)
        self.git('init', '-q')
        for folder in vc.CONTRACT_DIRS:
            self.write(f'{folder}/keep.txt', 'keep')
        for n in ('O1-old-a', 'O2', 'O1-old-record'):
            self.write(f'{vc.SUITE_DIR}/{n}.json', n)
        self.write(f'{vc.vh.D}/value-head-contract.json', 'contract')
        self.commit('base')

    def git(self, *a):
        return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], cwd=self.root, check=True,
                              capture_output=True, text=True).stdout.strip()

    def write(self, rel: str, text: str):
        f = self.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding='utf-8')

    def commit(self, msg: str) -> str:
        self.git('add', '-A')
        self.git('commit', '-qm', msg)
        return self.git('rev-parse', 'HEAD')


def _fake_suites():
    from contextlib import ExitStack

    stack = ExitStack()
    stack.enter_context(mock.patch.object(vc, 'is_opening_suite', side_effect=lambda text: 'record' not in text))
    stack.enter_context(mock.patch.object(vc, 'FIXED_SUITES', (f'{vc.SUITE_DIR}/O1-old-a.json',)))
    return stack


class ExclusionTest(unittest.TestCase):
    def test_this_checkout(self):
        """Every earlier opening suite, never a suite-stage record or this contract's own suites."""
        ex = vc.exclusion_body(ROOT)
        paths = [r['path'] for r in ex['sources']]
        self.assertTrue(set(vc.FIXED_SUITES) <= set(paths))
        self.assertFalse([p for p in paths if 'record' in p])
        for rel in ('docs/h7r/suites/O0.json', 'docs/h7r/suites/O2.json', vh.CONTRACT):
            self.assertIn(rel, paths)
        vc.check_exclusions(ROOT, ex)

    def test_pinned_at_its_commit(self):
        with tempfile.TemporaryDirectory() as tmp, _fake_suites():
            repo = _Repo(tmp)
            ex = vc.exclusion_body(repo.root)
            paths = [r['path'] for r in ex['sources']]
            self.assertEqual(paths, [f'{vc.SUITE_DIR}/O1-old-a.json', f'{vc.SUITE_DIR}/O2.json',
                                     f'{vc.vh.D}/value-head-contract.json'])
            vc.check_exclusions(repo.root, ex)
            repo.write(f'{vc.SUITE_DIR}/O1-new.json', 'new')        # a suite added after the contract: fine
            repo.write(f'{vc.SUITE_DIR}/O1-vhc-a.json', 'own')      # this contract's own suite: never listed
            repo.commit('later')
            vc.check_exclusions(repo.root, ex)

    def test_a_dropped_file_is_refused_even_after_it_is_deleted(self):
        """Codex review of fed257e (M2): O2 left out of the list, then deleted in a later commit."""
        with tempfile.TemporaryDirectory() as tmp, _fake_suites():
            repo = _Repo(tmp)
            ex = vc.exclusion_body(repo.root)
            short = {**ex, 'sources': [r for r in ex['sources'] if not r['path'].endswith('/O2.json')]}
            with self.assertRaisesRegex(ValueError, 'not the list rebuilt'):
                vc.check_exclusions(repo.root, short)
            (repo.root / vc.SUITE_DIR / 'O2.json').unlink()
            repo.commit('drop O2')
            with self.assertRaisesRegex(ValueError, 'not the list rebuilt'):
                vc.check_exclusions(repo.root, short)
            with self.assertRaisesRegex(ValueError, 'O2.json: not the exclusion file'):
                vc.check_exclusions(repo.root, ex)          # the full list now refuses too: the file is gone

    def test_duplicates_own_suites_sha_and_commit(self):
        with tempfile.TemporaryDirectory() as tmp, _fake_suites():
            repo = _Repo(tmp)
            ex = vc.exclusion_body(repo.root)
            with self.assertRaisesRegex(ValueError, 'twice'):
                vc.check_exclusions(repo.root, {**ex, 'sources': ex['sources'] + ex['sources'][:1]})
            own = {'path': seeds.OWN_FILES[0], 'sha256': '0' * 64}
            with self.assertRaisesRegex(ValueError, 'suite of this contract'):
                vc.check_exclusions(repo.root, {**ex, 'sources': ex['sources'] + [own]})
            bad = [dict(r) for r in ex['sources']]
            bad[0]['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'not the list rebuilt'):
                vc.check_exclusions(repo.root, {**ex, 'sources': bad})
            with self.assertRaisesRegex(ValueError, 'not in this checkout history'):
                vc.check_exclusions(repo.root, {**ex, 'commit': '0' * 40})
            repo.write(f'{vc.SUITE_DIR}/O1-old-a.json', 'changed')
            with self.assertRaisesRegex(ValueError, 'not the exclusion file'):
                vc.check_exclusions(repo.root, ex)
            with self.assertRaisesRegex(ValueError, 'tracked changes'):
                vc.exclusion_body(repo.root)

    def test_missing_earlier_suites(self):
        with tempfile.TemporaryDirectory() as tmp, _fake_suites():
            repo = _Repo(tmp)
            (repo.root / vc.SUITE_DIR / 'O1-old-a.json').unlink()
            repo.commit('drop')
            with self.assertRaisesRegex(ValueError, 'earlier suites missing'):
                vc.exclusion_body(repo.root)


def _tables(a_scores, b_scores):
    return {'vhc-a': {'pairs': [{'pair_score': s} for s in a_scores]},
            'vhc-b': {'pairs': [{'pair_score': s} for s in b_scores]}}


class BootstrapTest(unittest.TestCase):
    BOOT = {**vc.BOOT, 'samples': 2000}

    def test_labels_are_this_contracts(self):
        r = vc.bootstrap(_tables([1.0] * 5, [1.0] * 5), self.BOOT)
        self.assertEqual(r['units'], {'vhc-a': 5, 'vhc-b': 5})
        with self.assertRaises(ValueError):
            vc.bootstrap({'vh-a': {'pairs': []}, 'vh-b': {'pairs': []}}, self.BOOT)

    def test_p_value_formula(self):
        r = vc.bootstrap(_tables([1.0] * 5, [1.0] * 5), self.BOOT)
        self.assertEqual((r['at_or_below_zero'], r['p_value']), (0, 1 / 2001))
        r = vc.bootstrap(_tables([0.5] * 5, [0.5] * 5), self.BOOT)
        self.assertEqual((r['at_or_below_zero'], r['p_value']), (2000, 1.0))

    def test_same_draws_as_the_p1_bootstrap(self):
        import random

        import h7r_p1 as p1

        rng = random.Random(11)
        a = [rng.choice((0.0, 0.5, 1.0)) for _ in range(40)]
        b = [rng.choice((0.0, 0.5, 1.0)) for _ in range(40)]
        mine = vc.bootstrap(_tables(a, b), self.BOOT)
        ref = p1.stratified_bounds({'vhc-a': [(s, 0.5, i) for i, s in enumerate(a)],
                                    'vhc-b': [(s, 0.5, i) for i, s in enumerate(b)]},
                                   self.BOOT['samples'], self.BOOT['seed'], vc.ALPHA)['P']
        for k in ('estimate', 'lower_one_sided', 'upper_one_sided'):
            self.assertAlmostEqual(mine[k], ref[k], places=5)


def _arena(lower=None, upper=None, verdict='PLAYED'):
    if verdict != 'PLAYED':
        return {'verdict': verdict, 'block': None}
    return {'verdict': verdict, 'block': {'P': {'lower_one_sided': lower, 'upper_one_sided': upper}}}


class JudgeTest(unittest.TestCase):
    """Draft section 6.1, row by row."""

    def test_main_confirmed_then_aux(self):
        r = vc.judge(_arena(0.001, 0.05), _arena(0.002, 0.04))
        self.assertEqual((r['verdict'], r['main'], r['aux'], r['marks']), ('JUDGED', 'CONFIRMED', 'HEAD_STRONGER', []))
        self.assertIn('h8x128', r['next'])
        r = vc.judge(_arena(0.001, 0.05), _arena(0.0, 0.04))
        self.assertEqual((r['main'], r['aux'], r['marks']), ('CONFIRMED', 'HEAD_NOT_ESTABLISHED', []))
        r = vc.judge(_arena(0.001, 0.05), _arena(-0.05, -0.021))
        self.assertEqual((r['aux'], r['marks']), ('HEAD_NOT_ESTABLISHED', ['HEAD_WEAKER']))
        r = vc.judge(_arena(0.001, 0.05), _arena(-0.05, -0.02))           # boundary: not below -delta
        self.assertEqual(r['marks'], [])

    def test_main_not_confirmed(self):
        r = vc.judge(_arena(0.0, 0.03), _arena(0.01, 0.04))               # lower == 0 is not > 0
        self.assertEqual((r['main'], r['aux'], r['marks']), ('NOT_CONFIRMED', 'NOT_TESTED', []))
        self.assertIn('not used for self-play', r['next'])
        r = vc.judge(_arena(-0.06, -0.021), _arena(-0.06, -0.03))
        self.assertEqual((r['main'], r['aux'], r['marks']), ('NOT_CONFIRMED', 'NOT_TESTED', ['WEAKER']))

    def test_aux_not_available_keeps_the_main_verdict(self):
        for av in ('STOP_RUNTIME', 'STOP_ILLEGAL', 'NOT_AVAILABLE'):
            r = vc.judge(_arena(0.001, 0.05), _arena(verdict=av))
            self.assertEqual((r['verdict'], r['main'], r['aux']), ('JUDGED', 'CONFIRMED', 'NOT_AVAILABLE'))
            r = vc.judge(_arena(-0.01, 0.03), _arena(verdict=av))      # Codex review of fed257e (M3)
            self.assertEqual((r['main'], r['aux']), ('NOT_CONFIRMED', 'NOT_AVAILABLE'))

    def test_main_stop_gives_no_verdict(self):
        for mv in ('STOP_RUNTIME', 'STOP_ILLEGAL'):
            r = vc.judge(_arena(verdict=mv), _arena(verdict='NOT_AVAILABLE'))
            self.assertEqual((r['verdict'], r['main'], r['aux'], r['next']), (mv, None, 'NOT_AVAILABLE', None))

    def test_unknown_verdicts_are_refused(self):
        with self.assertRaises(ValueError):
            vc.judge(_arena(verdict='NOT_AVAILABLE'), _arena(verdict='NOT_AVAILABLE'))
        with self.assertRaises(ValueError):
            vc.judge(_arena(0.01, 0.02), _arena(verdict='END_NO_CANDIDATE'))


def _r1(ok: bool, sha: str, worker_check=None) -> dict:
    return {'verdict': 'PASS' if ok else 'FAIL', 'worker_check': worker_check,
            'model': {'value_checkpoint_sha256': sha}}


class RecertOutcomeTest(unittest.TestCase):
    def test_outcomes(self):
        wc = {'verdict': 'PASS'}
        r = vc.recert_outcome({'C5': _r1(True, 'c', wc), 'h8x128': _r1(True, 'h'), 'LS10000': _r1(True, 'l')})
        self.assertEqual(r, {'verdict': 'PASS', 'aux_available': True, 'passed_models': ['c', 'h', 'l']})
        r = vc.recert_outcome({'C5': _r1(True, 'c', wc), 'h8x128': _r1(True, 'h'), 'LS10000': _r1(False, 'l')})
        self.assertEqual(r, {'verdict': 'PASS', 'aux_available': False, 'passed_models': ['c', 'h']})
        r = vc.recert_outcome({'C5': _r1(True, 'c', {'verdict': 'FAIL'}), 'h8x128': _r1(True, 'h'),
                               'LS10000': _r1(True, 'l')})
        self.assertEqual(r, {'verdict': 'STOP_RUNTIME', 'aux_available': False, 'passed_models': []})
        r = vc.recert_outcome({'C5': _r1(True, 'c', wc), 'h8x128': _r1(False, 'h'), 'LS10000': _r1(True, 'l')})
        self.assertEqual(r['verdict'], 'STOP_RUNTIME')

    def test_plan(self):
        self.assertEqual(vc.recert_plan('C5'), {'fast5': 8, 'fast6': 8, 'fast6_w6': 6})
        self.assertEqual(vc.recert_plan('h8x128'), {'fast5': 8, 'fast6': 8})
        self.assertEqual(vc.recert_plan('LS10000'), {'fast5': 8, 'fast6': 8})


class AvailabilityTest(unittest.TestCase):
    def _avail(self, arena, recert, main=None):
        recs = {'recert': recert, 'arena-main': main}
        with mock.patch.object(vc, 'committed_record', side_effect=lambda root, s, eid: recs[s]):
            return vc.arena_availability(ROOT, 'e', arena)

    def test_cases(self):
        ok = {'verdict': 'PASS', 'aux_available': True}
        self.assertIsNone(self._avail('main', ok))
        self.assertIsNone(self._avail('aux', ok, {'verdict': 'PLAYED'}))
        self.assertIn('STOP_ILLEGAL', self._avail('aux', ok, {'verdict': 'STOP_ILLEGAL'}))
        self.assertIn('LS10000', self._avail('aux', {'verdict': 'PASS', 'aux_available': False},
                                             {'verdict': 'PLAYED'}))
        with self.assertRaisesRegex(ValueError, 'STOP_RUNTIME'):
            self._avail('main', {'verdict': 'STOP_RUNTIME', 'aux_available': False})


class ArenaBlockTest(unittest.TestCase):
    def _table(self, scores, valid=True, illegal=0):
        return {'pairs': [{'pair_score': x} for x in scores], 'valid': valid, 'tested_illegal': illegal}

    def test_illegal_or_no_pair_gives_a_stop_without_statistics(self):
        """Codex review of fed257e (M3): no valid pair used to divide by zero before the STOP was written."""
        for a in (self._table([]), self._table([1.0], valid=False), self._table([1.0], illegal=1)):
            block = vc.arena_block({'vhc-a': a, 'vhc-b': self._table([1.0, 0.5])})
            self.assertEqual(block, {'P': None, 'per_suite': None, 'illegal': True})
            self.assertEqual(vh.arena_verdict(block, True), 'STOP_ILLEGAL')
            self.assertEqual(vh.arena_verdict(block, False), 'STOP_RUNTIME')
            r = vc.judge({'verdict': vh.arena_verdict(block, True), 'block': block},
                         {'verdict': 'NOT_AVAILABLE', 'block': None})
            self.assertEqual((r['verdict'], r['main']), ('STOP_ILLEGAL', None))


class PriorTest(unittest.TestCase):
    """Codex review of fed257e (M1): every stage, the judge and verify re-check every earlier record."""

    def test_verify_prior_checks_every_earlier_stage(self):
        seen = []
        with mock.patch.object(vc, 'verify_stage', side_effect=lambda root, c, eid, s, crel=None: seen.append(s)):
            vc.verify_prior(ROOT, {}, 'e', 'judge')
        self.assertEqual(seen, list(vc.STAGES[:-1]))

    def test_judge_refuses_an_arena_record_that_does_not_recompute(self):
        def bad(root, c, eid, s, crel=None):
            if s == 'arena-main':
                raise ValueError('arena-main: R3, the block or the verdict does not recompute')
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(vc, 'load_contract', return_value=({}, 'sha', 'e')), \
                mock.patch.object(vc, 'verify_stage', side_effect=bad), \
                mock.patch.object(vc, 'committed_record') as cr:
            args = mock.Mock(contract=str(Path(tmp) / 'c.json'))
            with self.assertRaisesRegex(ValueError, 'does not recompute'):
                vc._begin(args, Path(tmp), 'judge')
            cr.assert_not_called()

    def test_verify_checks_the_priors_and_the_uncommitted_record_last(self):
        calls = []
        with mock.patch.object(vc, 'load_contract', return_value=({}, 'sha', 'e')), \
                mock.patch.object(vc, 'verify_prior', side_effect=lambda *a: calls.append(('prior', a[3]))), \
                mock.patch.object(vc, 'verify_stage', side_effect=lambda *a, **k: calls.append(
                    ('stage', a[3], k.get('committed_only'))) or {'verdict': 'PASS'}):
            vc.verify(mock.Mock(contract=None, stage='recert'), ROOT)
        self.assertEqual(calls, [('prior', 'recert'), ('stage', 'recert', False)])

    def test_verify_judge_checks_the_estimates(self):
        """Codex re-review of 8fb067e (minor): a changed estimate in the judge record is refused."""
        main, aux = _arena(0.01, 0.05), _arena(verdict='NOT_AVAILABLE')
        main['block']['P']['estimate'] = 0.03
        rec = {**vc.judge(main, aux), 'estimates': vc.judge_estimates(main, aux)}
        recs = {'arena-main': main, 'arena-aux': aux}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(vc, 'committed', return_value=True), \
                mock.patch.object(vc, 'check_stamp'), \
                mock.patch.object(vc, 'committed_record', side_effect=lambda root, s, eid: recs[s]):
            root = Path(tmp)
            (root / vc.D).mkdir(parents=True)
            path = root / vc.record_path('judge')
            path.write_text(json.dumps(rec), encoding='utf-8')
            vc.verify_stage(root, {}, 'e', 'judge')
            bad = json.loads(json.dumps(rec))
            bad['estimates']['main']['lower_one_sided'] = 0.02
            path.write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'estimates'):
                vc.verify_stage(root, {}, 'e', 'judge')

    def test_a_forged_arena_record_fails_its_own_verify(self):
        """An arena record with no games and a positive lower bound (the reviewer's reproduction) never verifies."""
        forged = {'played': True, 'tested': {}, 'opponent': {}, 'arms': {}, 'r3': {}, 'r3_ok': True,
                  'block': {'P': {'lower_one_sided': 0.05, 'upper_one_sided': 0.1}, 'illegal': False},
                  'verdict': 'PLAYED'}
        with mock.patch.object(vc, 'arena_availability', return_value=None), \
                mock.patch.object(vc, 'model_of', side_effect=lambda c, root, n: {'identity': {'n': n}}):
            with self.assertRaises(ValueError):
                vc.verify_arena(ROOT, {}, 'e', forged, 'main')


class StopTest(unittest.TestCase):
    def test_only_the_chain_blocks_later_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / vc.D).mkdir(parents=True)
            (root / vc.record_path('arena-main')).write_text(json.dumps({'verdict': 'STOP_RUNTIME'}),
                                                             encoding='utf-8')
            vc.check_not_stopped(root, 'arena-aux')
            vc.check_not_stopped(root, 'judge')
            (root / vc.record_path('recert')).write_text(json.dumps({'verdict': 'STOP_RUNTIME'}), encoding='utf-8')
            vc.check_not_stopped(root, 'recert')
            with self.assertRaisesRegex(ValueError, 'STOP_RUNTIME'):
                vc.check_not_stopped(root, 'arena-main')


def _opening(cid: str) -> dict:
    return {'class_id': cid, 'history_id': 'h' + cid, 'position_id': 'p' + cid}


class SuiteProblemsTest(unittest.TestCase):
    def test_the_two_new_suites_share_no_class(self):
        n = vc.SUITE_COUNT
        a = {'count': n, 'openings': [_opening(f'a{i}') for i in range(n)]}
        b = {'count': n, 'openings': [_opening(f'b{i}') for i in range(n)]}
        self.assertEqual(vc.suite_problems([], {'vhc-a': a, 'vhc-b': b}), [])
        b2 = {'count': n, 'openings': [_opening('a0')] + [_opening(f'b{i}') for i in range(1, n)]}
        self.assertIn('O1-vhc-a and O1-vhc-b share a class', vc.suite_problems([], {'vhc-a': a, 'vhc-b': b2}))
        a2 = {'count': n, 'openings': [_opening('a0')] * n}
        self.assertTrue(any('distinct' in p for p in vc.suite_problems([], {'vhc-a': a2, 'vhc-b': b})))


RUNNER = ROOT / 'scripts' / 'value_head_confirm_run.sh'


class RunnerTest(unittest.TestCase):
    def test_runner_stages_match_the_tool_and_parse(self):
        text = RUNNER.read_text(encoding='utf-8')
        self.assertIn('STAGES=(' + ' '.join(vc.STAGES) + ')', text)
        self.assertIn('CHAIN=(' + ' '.join(vc.CHAIN) + ')', text)
        self.assertIn('TOOL=scripts/value_head_confirm.py', text)
        self.assertIn(f'DOCS={vc.D}', text)
        for rel in seeds.OWN_FILES:
            self.assertIn(rel, text)
        self.assertNotIn('O1-vh-a', text)
        subprocess.run(['bash', '-n', str(RUNNER)], check=True)

    def _run_all(self, verdicts: dict, last='judge') -> str:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / vc.D
            docs.mkdir(parents=True)
            for s, v in verdicts.items():
                (docs / f'{s}.json').write_text(json.dumps({'verdict': v}), encoding='utf-8')
            script = (f'set -euo pipefail; VALUE_HEAD_CONFIRM_SOURCE_ONLY=1 source {RUNNER}; '
                      'run_stage() { [ -f "$DOCS/$1.json" ] || exit 7; echo "ran $1"; }; report() { true; }; '
                      f'run_all {last}')
            out = subprocess.run(['bash', '-c', script], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr + out.stdout)
            return out.stdout

    def test_goes_on_past_an_arena_stop_or_not_available(self):
        base = {'prepare': 'PASS', 'suites': '', 'recert': 'PASS'}
        out = self._run_all({**base, 'arena-main': 'STOP_RUNTIME', 'arena-aux': 'NOT_AVAILABLE',
                             'judge': 'STOP_RUNTIME'})
        self.assertIn('ran arena-aux', out)
        self.assertIn('ran judge', out)
        out = self._run_all({**base, 'arena-main': 'PLAYED', 'arena-aux': 'STOP_ILLEGAL', 'judge': 'JUDGED'})
        self.assertIn('ran judge', out)
        self.assertIn('done', out)

    def test_stops_in_the_chain(self):
        out = self._run_all({'prepare': 'PASS', 'suites': '', 'recert': 'STOP_RUNTIME'})
        self.assertNotIn('ran arena-main', out)
        out = self._run_all({'prepare': 'FAIL'})
        self.assertNotIn('ran suites', out)
        out = self._run_all({'prepare': 'PASS', 'suites': 'STOP_ILLEGAL'})
        self.assertNotIn('ran recert', out)

    def test_last_stage(self):
        out = self._run_all({'prepare': 'PASS', 'suites': '', 'recert': 'PASS'}, last='recert')
        self.assertIn('ran recert', out)
        self.assertNotIn('ran arena-main', out)


if __name__ == '__main__':
    unittest.main()
