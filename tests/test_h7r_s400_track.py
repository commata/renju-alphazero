"""Unit tests for the S400 self-play track tools and fixed contracts:
- src/hybrid/h7r_suite_seeds_s400.py & scripts/h7r_s400_suites.py
- scripts/h7r_budget2.py (TB-V3-BUDGET-2)
- scripts/h7r_s400_rearena.py (R3-S400-REARENA-1)
- scripts/h7r_s400_actor.py (R3-S400-ACTOR-1)

All tests use fakes/stubs and temporary git repositories (no real matches, training, or GPU runs).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import h7r_budget2 as b2  # noqa: E402
import h7r_p1 as p1  # noqa: E402
import h7r_s400_actor as actor  # noqa: E402
import h7r_s400_rearena as rearena  # noqa: E402
import h7r_s400_suites as s400_suites  # noqa: E402
from hybrid import h7r_eval as ev  # noqa: E402
from hybrid import h7r_eval_v2 as ev2  # noqa: E402
from hybrid import h7r_openings as op  # noqa: E402
from hybrid import h7r_suite_seeds_s400 as s400_seeds  # noqa: E402
from renju import BLACK, Game  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def _init_repo(tmp: Path) -> Path:
    _git(tmp, 'init')
    _git(tmp, 'config', 'user.email', 'test@example.com')
    _git(tmp, 'config', 'user.name', 'Test')
    return tmp


def _commit_all(tmp: Path, msg: str) -> str:
    _git(tmp, 'add', '-A')
    _git(tmp, 'commit', '-m', msg)
    return _git(tmp, 'rev-parse', 'HEAD')


def _write_json(path: Path, body: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + '\n', encoding='utf-8')
    return path


def _make_pair_table(openings: list[tuple[str, str]], scores: list[float], *,
                     tested_illegal: int = 0, opp_illegal_ids: list[str] | None = None) -> dict:
    opp = set(opp_illegal_ids or [])
    pairs = []
    for (oid, cid), sc in zip(openings, scores):
        if oid in opp:
            continue
        b_res = 'win' if sc == 1.0 else 'loss' if sc == 0.0 else 'win'
        w_res = 'win' if sc == 1.0 else 'loss' if sc == 0.0 else 'loss'
        pairs.append({
            'opening_id': oid, 'class_id': cid, 'black': b_res, 'white': w_res,
            'pair_score': sc, 'move_split': True, 'score_split': sc != 0.5,
        })
    return {
        'pairs': pairs,
        'opponent_illegal_pairs': sorted(opp),
        'valid': not opp,
        'tested_illegal': tested_illegal,
    }


def _short_game(opening: list[list[int]], tested_color: str, result_for_tested: str,
                tested_sec: float = 2.0, opp_sec: float = 0.5, *, illegal_tested: bool = False) -> dict:
    """Build a replay-valid terminal Renju game from an opening for budget2 judge_of tests."""
    # Use a deterministic winning sequence on empty rows far from the 3-stone opening
    g = Game()
    for r, c in opening:
        g.play(r, c)
    used = {(r, c) for r, c in opening}
    # Pick two disjoint rows far from the opening for Black and White to form 5-in-a-row
    black_row = next(r for r in (0, 1, 2, 12, 13, 14) if all((r, c) not in used for c in range(6)))
    white_row = next(r for r in (14, 13, 12, 2, 1, 0) if r != black_row and all((r, c) not in used for c in range(6)))
    b_moves = [(black_row, c) for c in range(5)]
    w_moves = [(white_row, c) for c in range(5)]
    want_black_win = (tested_color == 'black' and result_for_tested == 'win') or (
        tested_color == 'white' and result_for_tested == 'loss'
    )
    times = []
    illegal = None
    tested_side = BLACK if tested_color == 'black' else -BLACK
    bi, wi = 0, 0
    while not g.done:
        ply = len(g.history)
        side = 'tested' if g.to_play == tested_side else 'opponent'
        sec = tested_sec if side == 'tested' else opp_sec
        fac = 8 if side == 'tested' else 1
        if illegal_tested and side == 'tested':
            bad = list(opening[0])
            times.append({'ply': ply, 'side': side, 'factor': fac, 'route': 'tree', 'seconds': sec})
            illegal = {'side': 'tested', 'ply': ply, 'color': tested_color, 'move': bad, 'reason': 'occupied'}
            break
        if g.to_play == BLACK:
            if want_black_win:
                mv = b_moves[bi]
                bi += 1
            else:
                mv = (black_row + (1 if black_row < 7 else -1), bi * 2)
                while mv in used or mv[0] == white_row:
                    mv = (mv[0], mv[1] + 1)
                bi += 1
        else:
            if not want_black_win:
                mv = w_moves[wi]
                wi += 1
            else:
                mv = (white_row + (-1 if white_row > 7 else 1), wi * 2)
                while mv in used or mv[0] == black_row:
                    mv = (mv[0], mv[1] + 1)
                wi += 1
        times.append({'ply': ply, 'side': side, 'factor': fac, 'route': 'tree', 'seconds': sec})
        g.play(*mv)
        used.add(mv)
    if illegal is not None:
        res, winner = 'loss', None
    else:
        winner = g.winner
        res = 'win' if winner == tested_side else 'loss'
    return {
        'key': f'{opening}-{tested_color}', 'opening_id': '', 'tested_color': tested_color,
        'result': res, 'winner': winner, 'length': len(g.history),
        'moves': [list(m) for m in g.history], 'illegal': illegal, 'truncated': False,
        'move_times': times, 'game_seconds': round(sum(t['seconds'] for t in times), 2),
    }


class SuiteSeedsAndBuilderTest(unittest.TestCase):
    def test_s400_suite_seeds_have_zero_conflicts(self):
        self.assertEqual(s400_seeds.conflicts(), {k: [] for k in s400_seeds.conflicts()})
        self.assertEqual([x[0] for x in s400_seeds.SUITE_ORDER], ['confirm-b2', 'dev-e', 'dev-f'])
        self.assertEqual(len(s400_seeds.E1_SOURCE_SEED_LIST), 10)
        self.assertEqual(s400_seeds.E1_SOURCE_SEED_LIST[0], 202612021)
        self.assertEqual(s400_seeds.E1_SOURCE_SEED_LIST[-1], 202612030)

    def test_fixed_order_build_check_and_order_independence(self):
        with TemporaryDirectory() as td:
            tmp = _init_repo(Path(td))
            # Copy only the minimal existing suite files required by SOURCE_SUITES
            for name in s400_suites.SOURCE_SUITES:
                src = ROOT / s400_suites.SUITE_DIR / f'{name}.json'
                dst = tmp / s400_suites.SUITE_DIR / f'{name}.json'
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
            # Add a fake later REARENA and ACTOR arena contract to confirm they are ignored
            for later in ('R3-S400-REARENA-1-ARENA.json', 'R3-S400-ACTOR-ARENA-1.json'):
                _write_json(tmp / 'docs/h7r/contracts-v2' / later, {'arms': []})
            _commit_all(tmp, 'init suites')
            srcs = s400_suites.sources(tmp)
            src_paths = [s['path'] for s in srcs]
            self.assertNotIn('docs/h7r/contracts-v2/R3-S400-REARENA-1-ARENA.json', src_paths)
            self.assertNotIn('docs/h7r/contracts-v2/R3-S400-ACTOR-ARENA-1.json', src_paths)
            with mock.patch.object(s400_suites, 'COUNT', 12):
                rec = s400_suites.build(argparse.Namespace(by='budget2', skip_auth_for_tests=True),
                                        root=tmp, log=lambda *a, **k: None)
                self.assertEqual(rec['order'], ['confirm-b2', 'dev-e', 'dev-f'])
                for pair_k, ov in rec['overlaps']['pairwise'].items():
                    self.assertEqual(ov, {'class_id': 0, 'history_id': 0}, pair_k)
                checked = s400_suites.check(root=tmp, log=lambda *a, **k: None)
                self.assertTrue(checked['passed'])
                # Overwrite refusal
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    s400_suites.build(argparse.Namespace(by='actor', skip_auth_for_tests=True),
                                      root=tmp, log=lambda *a, **k: None)
                # Tampering breaks check()
                p = tmp / s400_suites.suite_path('dev-e')
                bad = json.loads(p.read_text(encoding='utf-8'))
                bad['openings'].reverse()
                p.write_text(json.dumps(bad), encoding='utf-8')
                with self.assertRaises(ValueError):
                    s400_suites.check(root=tmp, log=lambda *a, **k: None)


class Budget2Test(unittest.TestCase):
    def test_contract_body_and_sequential_approval(self):
        body = b2.contract_body(ROOT)
        self.assertEqual(body['approved'], {s: False for s in b2.STAGES})
        self.assertEqual(b2.used_seeds(ROOT), {})
        self.assertIs(body['tactical']['source_games']['root_vct2_check'], False)
        self.assertEqual(body['tactical']['source_games']['max_batches'], 10)
        self.assertEqual(body['tactical']['source_games']['batch_seeds'], list(s400_seeds.E1_SOURCE_SEED_LIST))
        eid0 = b2.experiment_sha256(body)
        with TemporaryDirectory() as td:
            tmp = _init_repo(Path(td))
            cpath = _write_json(tmp / b2.CONTRACT, body)
            _commit_all(tmp, 'fixed unapproved')
            _, _, eid = b2.load_contract(None, tmp, check_sources=False)
            self.assertEqual(eid, eid0)
            with self.assertRaisesRegex(ValueError, 'not approved'):
                b2.load_contract(None, tmp, 'prepare', check_sources=False)
            # Out-of-order approval refused
            bad = copy.deepcopy(body)
            bad['approved']['suites'] = True
            _write_json(cpath, bad)
            _commit_all(tmp, 'out of order')
            with self.assertRaisesRegex(ValueError, 'approved before'):
                b2.load_contract(None, tmp, check_sources=False)
            # In-order approval keeps experiment_sha256 invariant
            good = copy.deepcopy(body)
            good['approved']['prepare'] = True
            _write_json(cpath, good)
            commit = _commit_all(tmp, 'approve prepare')
            _, sha_ok, eid_ok = b2.load_contract(None, tmp, 'prepare', check_sources=False)
            self.assertEqual(eid_ok, eid0)
            # check_stamp verifies clean commit + approval and rejects tampering
            rec = {'format': 'h7r-budget2-prepare-v1', 'contract_id': b2.CONTRACT_ID,
                   'experiment_sha256': eid0, 'contract_file_sha256': sha_ok,
                   'git': {'commit': commit, 'dirty': False}}
            b2.check_stamp(good, eid0, rec, 'prepare', tmp)
            with self.assertRaisesRegex(ValueError, 'was not approved'):
                b2.check_stamp(good, eid0, {**rec, 'format': 'h7r-budget2-suites-v1'}, 'suites', tmp)

    def test_install_and_verify_fast5_fails_closed(self):
        from analysis import mcts_v8
        with mock.patch('h7c_arena.install_runtime', lambda: None), \
                mock.patch.object(mcts_v8, '_find_vcf_with_stats', lambda *a, **k: None):
            with self.assertRaisesRegex(ValueError, 'not bound to rt30.fast5'):
                b2.install_and_verify_fast5()

    def test_build_e1_manifest_stops_early_and_handles_insufficient_cap(self):
        def make_row(bseed, idx, ply, r, c, status):
            return {
                'key': f'b2e1:{bseed}-g{idx}-p{ply}', 'batch_seed': bseed, 'game_index': idx, 'ply': ply,
                'history': [[7, 7], [7, 8], [8, 7], [8, 8], [r, c]], 'played': [6, 6],
                'screen': {'status': status, 'lost_depth': 2 if status == 'PROVEN_LOSS' else None,
                           'nodes': 100, 'budget_exhausted': False, 'seconds': 0.1},
            }

        # Same-color consecutive ply (5 -> 7) in game 0 dropped as same_episode; ply 11 (non-consecutive) & ply 6 (other color) kept.
        # Multiple VCT2_CLEAR rows in game 10 -> at most 1 control per game!
        b1_rows = [
            make_row(202612021, 0, 5, 2, 2, 'PROVEN_LOSS'),
            make_row(202612021, 0, 7, 3, 2, 'PROVEN_LOSS'),   # dropped: same_episode (ply - 2, same color)
            make_row(202612021, 0, 11, 4, 2, 'PROVEN_LOSS'),  # kept: non-consecutive same color
            make_row(202612021, 0, 6, 5, 2, 'PROVEN_LOSS'),   # kept: opposite color
            make_row(202612021, 10, 5, 10, 2, 'VCT2_CLEAR'),
            make_row(202612021, 10, 7, 10, 3, 'VCT2_CLEAR'),  # same game 10 -> at most 1 control from game 10
            make_row(202612021, 11, 5, 10, 4, 'VCT2_CLEAR'),
            make_row(202612021, 12, 5, 10, 5, 'VCT2_CLEAR'),
        ]
        b2_rows = [make_row(202612022, i, 5, 2 + i, 4, 'PROVEN_LOSS') for i in range(3)]
        b3_rows = [make_row(202612023, 0, 5, 1, 1, 'PROVEN_LOSS')]  # should never be reached when min_e1_p=5
        calls = []

        # Return pooled results in REVERSED completion order to verify deterministic candidate-key assembly
        def fake_pool_batch(positions):
            calls.extend(p['key'] for p in positions)
            return {
                pos['key']: {**pos, 'e1_seeds': [1, 2, 3], 'runs': [], 'truths': {'6,6': {'status': 'PROVEN_LOSS'}},
                             'class': 'E1-P'}
                for pos in reversed(positions)
            }

        sel = b2.select_e1_candidates([{'batch_seed': 202612021, 'screened': b1_rows}],
                                      excluded_d4=set(), control_seed=20261232, control_count=4)
        self.assertEqual(sel['dropped']['same_episode'], 1)
        self.assertEqual([r['key'] for r in sel['losses']], [
            'b2e1:202612021-g0-p6', 'b2e1:202612021-g0-p5', 'b2e1:202612021-g0-p11',
        ])
        # Only 3 distinct games (10, 11, 12) had VCT2_CLEAR -> at most 1 control per game -> 3 controls
        self.assertEqual(len(sel['controls']), 3)
        self.assertEqual(len({(r['batch_seed'], r['game_index']) for r in sel['controls']}), 3)

        res = b2.build_e1_manifest_from_batches(
            [{'batch_seed': 202612021, 'screened': b1_rows},
             {'batch_seed': 202612022, 'screened': b2_rows},
             {'batch_seed': 202612023, 'screened': b3_rows}],
            excluded_d4=set(), pool_batch_fn=fake_pool_batch, min_e1_p=5, control_count=3,
        )
        self.assertEqual(res['status'], 'READY')
        self.assertEqual(res['batches_used'], 2)
        self.assertEqual(res['e1_p_found'], 6)
        self.assertEqual(res['e1_c_count'], 3)
        self.assertTrue(all('202612023' not in k for k in calls))
        e1p_keys = [p['key'] for p in res['manifest']['positions'] if p['class'] == 'E1-P']
        self.assertEqual(e1p_keys[:3], ['b2e1:202612021-g0-p6', 'b2e1:202612021-g0-p5', 'b2e1:202612021-g0-p11'])

        # Insufficient cap -> INVALID_INSUFFICIENT_E1P + verdict END + no manifest
        ins = b2.build_e1_manifest_from_batches(
            [{'batch_seed': 202612021, 'screened': b1_rows[:2]}],
            excluded_d4=set(), pool_batch_fn=fake_pool_batch, min_e1_p=5, control_count=3,
        )
        self.assertEqual(ins['status'], 'INVALID_INSUFFICIENT_E1P')
        self.assertEqual(ins['verdict'], 'END')
        self.assertIsNone(ins['manifest'])

    def test_evaluate_position_b2_unknown_and_timeout_count_as_fail(self):
        from e1_evaluate import summarize as e1_summarize

        pos = {
            'key': 'p0', 'class': 'E1-P', 'history': [[7, 7], [7, 8], [8, 7]],
            'e1_seeds': [101], 'runs': [{'seed': 101, 'played': [6, 6]}],
            'truths': {'6,6': {'status': 'PROVEN_LOSS'}},
        }

        class FakeAgent:
            def __init__(self, played):
                self._played = played
                self.diagnostics = SimpleNamespace(
                    v8_route='tree', v8_vct2_checked=[((6, 6), 'UNSAFE'), (tuple(played), 'SAFE')],
                    v8_vct2_switched=True, v8_root_visits=[((6, 6), 50, 0.1), (tuple(played), 20, 0.0)],
                    v8_vct2_seconds=0.01, v8_vct2_nodes=10,
                )

            def select_move(self, game):
                return tuple(self._played)

        for st, expect_outcome, expect_rescue in (
            ('UNKNOWN', 'TRUTH_UNRESOLVED', 0.0),
            ('TIMEOUT', 'TRUTH_UNRESOLVED', 0.0),
            ('VCT2_CLEAR', 'RESCUED', 1.0),
        ):
            with self.subTest(status=st):
                row = b2.evaluate_position_b2(
                    pos, lambda _seed: FakeAgent([5, 5]), 'h7c',
                    truth_fn=lambda h, m: {'status': st, 'lost_depth': None, 'nodes': 1, 'budget_exhausted': True},
                )
                self.assertEqual(row['runs'][0]['outcome'], expect_outcome)
                truths_of = {'p0': {**pos['truths'], **row['truths_added']}}
                summ = e1_summarize([row], truths_of)
                self.assertEqual(summ['metrics']['rescue_rate']['value'], expect_rescue)

    def test_judge_of_pass_and_single_gate_failures(self):
        suite = op.build_suite('O1', 12, 202612011, distinct_classes=True)
        openings = suite['openings']

        def make_games(tested_sec=2.0, opp_sec=0.5, illegal_idx=None):
            games = []
            for idx, o in enumerate(openings):
                for color in ('black', 'white'):
                    g = _short_game(o['moves'], color, 'win', tested_sec=tested_sec, opp_sec=opp_sec,
                                    illegal_tested=(illegal_idx == idx and color == 'black'))
                    g['opening_id'] = o['history_id']
                    games.append(g)
            return games

        ok_tact = {'gate': {'verdict': 'PASS'}}
        bad_tact = {'gate': {'verdict': 'FAIL'}}
        res_pass = b2.judge_of({}, make_games(), openings, ok_tact)
        self.assertEqual(res_pass['verdict'], 'PASS')
        self.assertEqual(res_pass['failed'], [])

        res_e1 = b2.judge_of({}, make_games(), openings, bad_tact)
        self.assertEqual(res_e1['verdict'], 'END')
        self.assertEqual(len(res_e1['failed']), 1)

        res_time = b2.judge_of({}, make_games(tested_sec=2.76, opp_sec=0.5), openings, ok_tact)
        self.assertEqual(res_time['verdict'], 'END')
        self.assertTrue(any('time ratios' in f for f in res_time['failed']))

        res_ill = b2.judge_of({}, make_games(illegal_idx=0), openings, ok_tact)
        self.assertEqual(res_ill['verdict'], 'END')
        self.assertTrue(any('illegal' in f for f in res_ill['failed']))


class RearenaTest(unittest.TestCase):
    def test_contract_body_arena_contract_and_unused_seeds(self):
        body = rearena.contract_body(ROOT)
        self.assertEqual(body['approved'], {s: False for s in rearena.STAGES})
        self.assertEqual(rearena.used_seeds(ROOT), {})
        ac = rearena.arena_contract_body(body, rearena.experiment_sha256(body))
        ev2.check_contract(ac, 'R3-S400-REARENA-1-ARENA.json', ROOT, check_files=False)
        self.assertEqual([(a['tested']['budget'], a['opponent']['budget'], a['seed']) for a in ac['arms']],
                         [(8, 8, 9116), (8, 8, 9117)])

    def test_decide_rearena_all_four_branches(self):
        pos_delta = {'estimate': 0.04, 'lower_one_sided': 0.01, 'upper_one_sided': 0.07}
        zero_delta = {'estimate': 0.01, 'lower_one_sided': -0.02, 'upper_one_sided': 0.04}
        p_even = {'estimate': 0.0, 'lower_one_sided': -0.02, 'upper_one_sided': 0.02}
        p_neg_wide = {'estimate': -0.015, 'lower_one_sided': -0.04, 'upper_one_sided': 0.01}
        p_weaker = {'estimate': -0.03, 'lower_one_sided': -0.05, 'upper_one_sided': -0.005}

        self.assertEqual(rearena.decide_rearena(p_even, pos_delta, illegal=True), 'INVALID_ILLEGAL')
        self.assertEqual(rearena.decide_rearena(p_even, pos_delta, illegal=False), 'CONSISTENT_WITH_MISMATCH')
        # Tightened rule: wide CI around -1.5%p without positive delta_budget lower bound -> INCONCLUSIVE!
        self.assertEqual(rearena.decide_rearena(p_neg_wide, zero_delta, illegal=False), 'INCONCLUSIVE')
        # Even with positive delta_budget, if P_S400 is still strictly < 0 -> STILL_WEAKER_AT_S400!
        self.assertEqual(rearena.decide_rearena(p_weaker, pos_delta, illegal=False), 'STILL_WEAKER_AT_S400')

    def test_compute_judge_opening_id_pairing_and_illegal_handling(self):
        n = 20
        ops_c = [(f'c{i}', f'cc{i}') for i in range(n)]
        ops_d = [(f'd{i}', f'cd{i}') for i in range(n)]
        fast_stats = {'alpha_one_sided': 0.025,
                      'bootstrap': {'samples': 1000, 'seed': 20261241, 'method': 'percentile', 'unit': 'opening pair'}}

        # Shuffled opening order in S400 still matches S50 strictly by opening_id
        s50 = {'O1-dev-c': _make_pair_table(ops_c, [0.0] * n), 'O1-dev-d': _make_pair_table(ops_d, [0.0] * n)}
        s400 = {
            'O1-dev-c': _make_pair_table(list(reversed(ops_c)), [0.5] * n),
            'O1-dev-d': _make_pair_table(list(reversed(ops_d)), [0.5] * n),
        }
        j_ok = rearena.compute_judge(s400, s50, fast_stats, expected_pairs=n)
        self.assertEqual(j_ok['decision'], 'CONSISTENT_WITH_MISMATCH')
        self.assertAlmostEqual(j_ok['bounds']['delta_budget']['estimate'], 0.5, places=4)

        # Still weaker at S400 (0.0 vs 0.0) -> STILL_WEAKER_AT_S400
        s400_w = {'O1-dev-c': _make_pair_table(ops_c, [0.0] * n), 'O1-dev-d': _make_pair_table(ops_d, [0.0] * n)}
        j_w = rearena.compute_judge(s400_w, s50, fast_stats, expected_pairs=n)
        self.assertEqual(j_w['decision'], 'STILL_WEAKER_AT_S400')

        # Opening ID mismatch raises ValueError
        bad_ops = [(f'wrong{i}', f'cc{i}') for i in range(n)]
        with self.assertRaisesRegex(ValueError, 'opening_id sets do not match'):
            rearena.compute_judge({'O1-dev-c': _make_pair_table(bad_ops, [0.5] * n), 'O1-dev-d': s400['O1-dev-d']},
                                  s50, fast_stats, expected_pairs=n)

        # Opponent illegal pair -> INVALID_ILLEGAL cleanly without crashing
        s400_ill = {
            'O1-dev-c': _make_pair_table(ops_c, [0.5] * n, opp_illegal_ids=['c0']),
            'O1-dev-d': s400['O1-dev-d'],
        }
        j_ill = rearena.compute_judge(s400_ill, s50, fast_stats, expected_pairs=n)
        self.assertEqual(j_ill['decision'], 'INVALID_ILLEGAL')
        self.assertTrue(j_ill['illegal'])


class ActorTest(unittest.TestCase):
    def test_contract_body_c5_pins_and_unused_seeds(self):
        body = actor.contract_body(ROOT)
        self.assertEqual(body['approved'], {s: False for s in actor.STAGES})
        self.assertEqual(actor.used_seeds(ROOT), {})
        self.assertEqual(body['training']['config_sha256'], actor.VALUE_CONFIG_SHA)
        self.assertEqual(body['training']['seed'], 20261025)
        self.assertEqual(body['training']['seeds_per_cycle'], 1)
        self.assertEqual(body['cycles']['labels']['probe_files'], list(actor.C5_PROBE_FILES))
        self.assertEqual(len(actor.C5_PROBE_FILES), 13)
        self.assertTrue(body['arena']['descriptive_s50']['enabled'])

    def test_verified_probe_files_rejects_drift(self):
        import h7c_labels as lab

        self.assertEqual(len(actor.verified_probe_files(ROOT)), 13)
        with mock.patch.object(lab, 'default_probe_files', lambda root: [root / p for p in actor.C5_PROBE_FILES[:-1]]):
            with self.assertRaisesRegex(ValueError, 'pinned c5 13-file list'):
                actor.verified_probe_files(ROOT)

    def test_arena_contract_body_includes_primary_s400_and_descriptive_s50(self):
        body = actor.contract_body(ROOT)
        eid = actor.experiment_sha256(body)
        with TemporaryDirectory() as td:
            tmp = Path(td)
            s_meta = {}
            for sname, sseed in (('O1-dev-e', 202612012), ('O1-dev-f', 202612013)):
                rel = actor.SUITE_PATHS[sname]
                p = _write_json(tmp / rel, op.build_suite('O1', 300, sseed, distinct_classes=True))
                s_meta[sname] = {'path': rel, 'sha256': p1.file_sha256(p)}
            srec = {'suites': s_meta}
            trec = {'verdict': 'CANDIDATE', 'candidate': {'checkpoint_sha256': '1' * 64, 'metadata_sha256': '2' * 64}}
            ac = actor.arena_contract_body(body, eid, 1, srec, trec)
            ev2.check_contract(ac, 'R3-S400-ACTOR-ARENA-1.json', tmp, check_files=False)
            self.assertEqual(
                [(a['tested']['budget'], a['opponent']['budget'], a['seed']) for a in ac['arms']],
                [(8, 8, 9118), (1, 1, 9124), (8, 8, 9119), (1, 1, 9125)],
            )

    def test_decide_cycle_uses_primary_s400_only(self):
        stronger = {'estimate': 0.04, 'lower_one_sided': 0.01, 'upper_one_sided': 0.07}
        neutral = {'estimate': 0.0, 'lower_one_sided': -0.015, 'upper_one_sided': 0.015}
        regress = {'estimate': -0.05, 'lower_one_sided': -0.08, 'upper_one_sided': -0.025}

        self.assertEqual(actor.decide_cycle(stronger, 1, illegal=True), 'STOP_ILLEGAL')
        self.assertEqual(actor.decide_cycle(stronger, 1, illegal=False), 'END_STRONGER')
        self.assertEqual(actor.decide_cycle(regress, 1, illegal=False), 'STOP_REGRESSION')
        self.assertEqual(actor.decide_cycle(neutral, 1, illegal=False), 'CONTINUE')
        self.assertEqual(actor.decide_cycle(neutral, 2, illegal=False), 'CONTINUE')
        self.assertEqual(actor.decide_cycle(neutral, 3, illegal=False), 'END_BUDGET')

    def test_next_state_progression_and_early_stops(self):
        body = actor.contract_body(ROOT)
        body['approved'] = {s: True for s in actor.STAGES}
        eid = actor.experiment_sha256(body)
        with TemporaryDirectory() as td:
            tmp = _init_repo(Path(td))
            _write_json(tmp / actor.CONTRACT, body)
            _commit_all(tmp, 'init')
            # First step is c1 selfplay
            self.assertEqual(actor.next_state(body, eid, tmp),
                             {'action': 'run', 'cycle': 1, 'step': 'selfplay', 'record': f'{actor.D}/c1/selfplay.json'})
            # Uncommitted record -> action=record
            _write_json(tmp / actor.step_record_path(1, 'selfplay'), {'experiment_sha256': eid})
            self.assertEqual(actor.next_state(body, eid, tmp)['action'], 'record')
            _commit_all(tmp, 'c1 selfplay')
            self.assertEqual(actor.next_state(body, eid, tmp)['step'], 'labels')
            # Commit labels, cache, train(NO_CANDIDATE) -> done END_NO_CANDIDATE
            for s, extra in (('labels', {}), ('cache', {}), ('train', {'verdict': 'NO_CANDIDATE'})):
                _write_json(tmp / actor.step_record_path(1, s), {'experiment_sha256': eid, **extra})
            _commit_all(tmp, 'c1 no cand')
            self.assertEqual(actor.next_state(body, eid, tmp),
                             {'action': 'done', 'cycle': 1, 'decision': 'END_NO_CANDIDATE'})
            # Replace c1 train with CANDIDATE + arena-contract + arena CONTINUE -> moves to c2 selfplay
            _write_json(tmp / actor.step_record_path(1, 'train'), {'experiment_sha256': eid, 'verdict': 'CANDIDATE'})
            _write_json(tmp / actor.step_record_path(1, 'arena-contract'), {'experiment_sha256': eid})
            _write_json(tmp / actor.step_record_path(1, 'arena'), {'experiment_sha256': eid, 'decision': 'CONTINUE'})
            _commit_all(tmp, 'c1 continue')
            self.assertEqual(actor.next_state(body, eid, tmp),
                             {'action': 'run', 'cycle': 2, 'step': 'selfplay', 'record': f'{actor.D}/c2/selfplay.json'})
            # STOP_REGRESSION at c2 stops the loop immediately
            for s, extra in (('selfplay', {}), ('labels', {}), ('cache', {}),
                             ('train', {'verdict': 'CANDIDATE'}), ('arena-contract', {}),
                             ('arena', {'decision': 'STOP_REGRESSION'})):
                _write_json(tmp / actor.step_record_path(2, s), {'experiment_sha256': eid, **extra})
            _commit_all(tmp, 'c2 regress')
            self.assertEqual(actor.next_state(body, eid, tmp),
                             {'action': 'done', 'cycle': 2, 'decision': 'STOP_REGRESSION'})


class FixedContractsOnDiskTest(unittest.TestCase):
    def test_fixed_contracts_match_current_sources_and_valid_approvals(self):
        for mod in (b2, rearena, actor):
            with self.subTest(mod.CONTRACT_ID):
                path = ROOT / mod.CONTRACT
                self.assertTrue(path.is_file(), f'{path} missing')
                on_disk = json.loads(path.read_text(encoding='utf-8'))
                fresh = mod.contract_body(ROOT)
                approved = on_disk['approved']
                self.assertEqual(list(approved), list(mod.STAGES))
                self.assertTrue(all(type(v) is bool for v in approved.values()))
                for i, s in enumerate(mod.STAGES):
                    if approved[s]:
                        self.assertTrue(all(approved[x] for x in mod.STAGES[:i]), f'{mod.CONTRACT_ID}: out-of-order {s}')
                self.assertEqual(mod.experiment_sha256(on_disk), mod.experiment_sha256(fresh))
                changed = [r['path'] for r in on_disk['sources']
                           if p1.file_sha256(ROOT / r['path']) != r['sha256']]
                self.assertEqual(changed, [])

    def test_desktop_blocks_use_feat_h7_c1_branch(self):
        import re
        docs = (
            'docs/h7r/budget/TB-V3-BUDGET-2-draft.md',
            'docs/h7r/r3/R3-S400-REARENA-1-draft.md',
            'docs/h7r/r3/R3-S400-ACTOR-1-draft.md',
        )
        for rel in docs:
            text = (ROOT / rel).read_text(encoding='utf-8')
            blocks = re.findall(r'```bash\n(.*?)```', text, flags=re.S)
            self.assertTrue(blocks, f'{rel}: no bash blocks found')
            for idx, blk in enumerate(blocks):
                self.assertIn('[ "$(git branch --show-current)" = feat/h7-c1 ]', blk, f'{rel} block {idx}')
                self.assertIn('origin feat/h7-c1', blk, f'{rel} block {idx}')
                self.assertNotIn('claude/upbeat-bell-8qncr7', blk, f'{rel} block {idx}')


if __name__ == '__main__':
    unittest.main()
