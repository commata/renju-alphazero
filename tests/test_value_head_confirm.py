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


def _exclusion_root(tmp: str, names=('O1-old-a.json', 'O1-old-b.json')) -> tuple[Path, list]:
    root = Path(tmp)
    (root / vc.SUITE_DIR).mkdir(parents=True)
    for folder in vc.CONTRACT_DIRS:
        (root / folder).mkdir(parents=True, exist_ok=True)
    for n in names + ('O1-vhc-a.json', 'O1-vhc-b.json'):
        (root / vc.SUITE_DIR / n).write_text(n, encoding='utf-8')
    (root / vc.vh.D / 'value-head-contract.json').write_text('{}', encoding='utf-8')
    refs = [{'path': rel, 'sha256': vc.file_sha256(root / rel)} for rel in
            [f'{vc.SUITE_DIR}/{n}' for n in names] + [f'{vc.vh.D}/value-head-contract.json']]
    return root, refs


def _fake_suites():
    from contextlib import ExitStack

    stack = ExitStack()
    stack.enter_context(mock.patch.object(vc, 'committed', return_value=True))
    stack.enter_context(mock.patch.object(vc, 'is_opening_suite', side_effect=lambda p: 'record' not in p.name))
    stack.enter_context(mock.patch.object(vc, 'FIXED_SUITES', ('docs/h7r/suites/O1-old-a.json',)))
    return stack


class ExclusionTest(unittest.TestCase):
    def test_this_checkout(self):
        """Every earlier opening suite, never a suite-stage record or this contract's own suites."""
        cands = vc.exclusion_candidates(ROOT)
        self.assertTrue(set(vc.FIXED_SUITES) <= set(cands))
        self.assertFalse([c for c in cands if 'record' in c])
        for rel in ('docs/h7r/suites/O0.json', 'docs/h7r/suites/O2.json', vh.CONTRACT):
            self.assertIn(rel, cands)

    def test_records_and_missing_earlier_suites(self):
        with tempfile.TemporaryDirectory() as tmp, _fake_suites():
            root, refs = _exclusion_root(tmp, names=('O1-old-a.json', 'O1-old-record.json'))
            self.assertNotIn('docs/h7r/suites/O1-old-record.json', vc.exclusion_candidates(root))
            (root / 'docs/h7r/suites/O1-old-a.json').unlink()
            with self.assertRaisesRegex(ValueError, 'earlier suites missing'):
                vc.exclusion_candidates(root)

    def test_own_suites_are_never_exclusion_candidates(self):
        """Codex design re-review: on a later read the contract's own O1-vhc-a/b must not join the exclusion list."""
        with tempfile.TemporaryDirectory() as tmp, _fake_suites():
            root, refs = _exclusion_root(tmp)
            cands = vc.exclusion_candidates(root)
            self.assertFalse(set(cands) & set(seeds.OWN_FILES))
            vc.check_exclusions(root, refs, None)
            own = [{'path': rel, 'sha256': vc.file_sha256(root / rel)} for rel in seeds.OWN_FILES]
            with self.assertRaisesRegex(ValueError, 'suite of this contract'):
                vc.check_exclusions(root, refs + own[:1], None)

    def test_duplicates_strays_and_sha(self):
        with tempfile.TemporaryDirectory() as tmp, _fake_suites():
            root, refs = _exclusion_root(tmp)
            with self.assertRaisesRegex(ValueError, 'twice'):
                vc.check_exclusions(root, refs + refs[:1], None)
            (root / 'AGENTS.md').write_text('x', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'not suite exclusion files'):
                vc.check_exclusions(root, refs + [{'path': 'AGENTS.md', 'sha256': vc.file_sha256(root / 'AGENTS.md')}],
                                    None)
            bad = [dict(r) for r in refs]
            bad[0]['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'not the exclusion file'):
                vc.check_exclusions(root, bad, None)

    def test_a_missing_file_is_allowed_only_if_added_after_the_contract(self):
        with tempfile.TemporaryDirectory() as tmp, _fake_suites():
            root, refs = _exclusion_root(tmp)
            short = refs[1:]
            with self.assertRaisesRegex(ValueError, 'miss'):
                vc.check_exclusions(root, short, None)
            contract = root / vc.D / 'c.json'
            contract.parent.mkdir(parents=True)
            contract.write_text('{}', encoding='utf-8')
            commits = {f'{vc.D}/c.json': 'base', refs[0]['path']: 'later'}
            with mock.patch.object(vc, 'first_added', side_effect=lambda r, p: commits.get(p)), \
                    mock.patch.object(vc, 'is_ancestor', return_value=False):
                vc.check_exclusions(root, short, contract)
            with mock.patch.object(vc, 'first_added', side_effect=lambda r, p: commits.get(p)), \
                    mock.patch.object(vc, 'is_ancestor', return_value=True):
                with self.assertRaisesRegex(ValueError, 'committed before the contract'):
                    vc.check_exclusions(root, short, contract)
            same = {f'{vc.D}/c.json': 'base', refs[0]['path']: 'base'}
            with mock.patch.object(vc, 'first_added', side_effect=lambda r, p: same.get(p)), \
                    mock.patch.object(vc, 'is_ancestor', return_value=False):
                with self.assertRaisesRegex(ValueError, 'committed before the contract'):
                    vc.check_exclusions(root, short, contract)

    def test_first_added_and_is_ancestor_on_a_real_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def git(*a):
                return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], cwd=root,
                                      check=True, capture_output=True, text=True).stdout.strip()
            git('init', '-q')
            (root / 'a').write_text('1', encoding='utf-8')
            git('add', 'a')
            git('commit', '-qm', 'a')
            (root / 'b').write_text('1', encoding='utf-8')
            git('add', 'b')
            git('commit', '-qm', 'b')
            a, b = vc.first_added(root, 'a'), vc.first_added(root, 'b')
            self.assertTrue(vc.is_ancestor(root, a, b))
            self.assertFalse(vc.is_ancestor(root, b, a))
            self.assertIsNone(vc.first_added(root, 'c'))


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
            r = vc.judge(_arena(-0.01, 0.03), _arena(verdict=av))
            self.assertEqual((r['main'], r['aux']), ('NOT_CONFIRMED', 'NOT_TESTED'))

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
