"""BIGNET-DIAG-1 tools (scripts/bignet_diag.py, hybrid.bignet_diag_seeds): the seeds, the move definitions and their
ties, the sets P / E / P12, the value-recipe weights and targets (VW, VG, VQ, VL's proof task), the move branches,
the game-cluster statistics, the reading table, the record checks and the runner. The engine, Rapfi and training
stages run only on the desktop."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'src', ROOT / 'scripts', ROOT / 'tests', ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bignet_diag as d  # noqa: E402
from hybrid import bignet_diag_seeds as seeds  # noqa: E402

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# --- synthetic B4 validation data ------------------------------------------------------------------------------------
def gid(i: int) -> str:
    return f'h7c:c1:8842:{i}'


def game(i: int, n_plies: int = 12) -> dict:
    moves = [[i % 15, k] for k in range(n_plies)]
    plies = []
    for ply in range(n_plies):
        visits = [[7, 7, 30 + ply, 0.1], [7, 8, 10, -0.2], [8, 8, 0, 0.0]]
        plies.append({'ply': ply, 'color': 'black' if ply % 2 == 0 else 'white', 'route': 'tree',
                      'engine_move': moves[ply], 'played': moves[ply], 'visits': visits, 'proven_loss': []})
    return {'game_index': i, 'game_seed': 1000 + i, 'moves': moves, 'plies': plies}


def policy_row(g: dict, ply: int, **kw) -> dict:
    from hybrid import h7c_targets as targets

    p = g['plies'][ply]
    row = {'game_id': gid(g['game_index']), 'ply': ply, 'moves': g['moves'][:ply], 'split': 'val', 'mask': False,
           'kind': 'visits', 'raw_visits': p['visits'], 'target': targets.visit_distribution(p['visits'], [])}
    row.update(kw)
    return row


def value_row(g: dict, ply: int, **kw) -> dict:
    row = {'game_id': gid(g['game_index']), 'ply': ply, 'moves': g['moves'][:ply], 'split': 'val',
           'value_mask': False, 'label_kind': 'outcome', 'value_target': 1 if ply % 2 else -1, 'weight': 0.1,
           'side_to_move': 'black' if ply % 2 == 0 else 'white'}
    row.update(kw)
    return row


class SeedTest(unittest.TestCase):
    def test_registry(self):
        self.assertEqual((seeds.P12_SEED, seeds.BOOTSTRAP_SEED, seeds.BOOTSTRAP_SAMPLES), (20262813, 20262812, 20000))
        self.assertEqual(d.STATS['seed'], seeds.BOOTSTRAP_SEED)
        self.assertEqual({k: v for k, v in seeds.conflicts(ROOT).items() if v}, {})

    def test_sources_exist(self):
        self.assertEqual([p for p in d.SOURCES if not (ROOT / p).is_file()], [])
        self.assertEqual(len(d.SOURCES), len(set(d.SOURCES)))
        self.assertEqual(d.SOURCES[:2], ('scripts/bignet_diag.py', 'src/hybrid/bignet_diag_seeds.py'))


class MoveTest(unittest.TestCase):
    def test_prior_top_ties(self):
        self.assertEqual(d.prior_top({(3, 4): 0.4, (2, 9): 0.4, (1, 1): 0.2}), [2, 9])
        self.assertEqual(d.prior_top({(3, 4): 0.4, (3, 2): 0.4}), [3, 2])
        self.assertIsNone(d.prior_top({}))

    def test_target_top(self):
        visits = [[1, 1, 10, 0.1], [2, 2, 10, 0.3], [3, 3, 12, -0.5], [0, 0, 0, 0.9]]
        self.assertEqual(d.target_top(visits, []), [3, 3])
        self.assertEqual(d.target_top(visits, [[3, 3]]), [2, 2])                 # proven loss out, then Q larger
        self.assertEqual(d.target_top([[1, 1, 5, 0.1], [0, 4, 5, 0.1]], []), [0, 4])  # then (row, col)
        self.assertIsNone(d.target_top(visits, [[1, 1], [2, 2], [3, 3]]))       # an empty distribution
        self.assertIsNone(d.target_top([[0, 0, 0, 0.5]], []))
        self.assertEqual(d.top_moves(visits, [[3, 3]], 3), [[2, 2], [1, 1]])

    def test_target_top_is_the_policy_target_argmax(self):
        from hybrid import h7c_targets as targets

        visits = [[4, 4, 7, 0.0], [5, 5, 9, 0.2], [6, 6, 9, 0.1], [7, 7, 20, 0.9]]
        losses = [[7, 7]]
        dist = targets.visit_distribution(visits, losses)
        best = max(dist, key=lambda x: x[2])[2]
        self.assertIn(d.target_top(visits, losses), [[r, c] for r, c, p in dist if p == best])

    def test_q_scale(self):
        self.assertAlmostEqual(d.q_root([[1, 1, 3, 0.5], [2, 2, 1, -1.0], [3, 3, 0, 1.0]]), 0.125)
        self.assertIsNone(d.q_root([[1, 1, 0, 0.5]]))
        self.assertEqual((d.score(-1), d.score(0), d.score(1)), (0.0, 0.5, 1.0))


class SetTest(unittest.TestCase):
    def setUp(self):
        self.games = {i: game(i) for i in range(6)}

    def test_filters(self):
        g = self.games[0]
        rows = [policy_row(g, 5), policy_row(g, 6, mask=True), policy_row(g, 7, kind='proof_one_hot'),
                policy_row(g, 8, split='train'), policy_row(self.games[1], 3)]
        self.assertEqual([(r['game_id'], r['ply']) for r in d.policy_set(rows)], [(gid(0), 5), (gid(1), 3)])
        vrows = [value_row(g, 5), value_row(g, 6, value_mask=True), value_row(g, 7, label_kind='proof_vcf'),
                 value_row(g, 8, split='train')]
        self.assertEqual([r['ply'] for r in d.value_set(vrows)], [5])
        self.assertEqual([r['ply'] for r in d.value_set(vrows, 'proof')], [7])

    def test_join_checks_the_journal(self):
        p = d.build_p([policy_row(self.games[2], 4)], self.games)
        self.assertEqual(p[0]['key'], '2:4')
        self.assertEqual(p[0]['color'], 'black')
        bad = policy_row(self.games[2], 4)
        bad['moves'] = bad['moves'][:-1] + [[14, 14]]
        with self.assertRaises(ValueError):
            d.build_p([bad], self.games)
        bad = policy_row(self.games[2], 4, target=[[7, 7, 1.0]])            # not visit_distribution(visits, losses)
        with self.assertRaises(ValueError):
            d.build_p([bad], self.games)
        with self.assertRaises(ValueError):
            d.build_p([policy_row(game(9), 4)], self.games)                    # no such validation game
        e = d.build_e([value_row(self.games[3], 6)], self.games)
        self.assertEqual((e[0]['z'], e[0]['side'], e[0]['weight']), (-1, 'black', 0.1))

    def test_counts_must_be_the_split_record(self):
        good = {'P': d.SET_P_ROWS, 'E': d.SET_E_ROWS, 'proof': d.SET_PROOF_ROWS, 'val_games': d.SET_VAL_GAMES,
                'E_games': d.SET_VAL_GAMES, 'P12': d.P12_MIN}
        d.check_set_counts(good)
        d.check_set_counts({**good, 'E_games': d.SET_VAL_GAMES - 3})        # games with proof rows only (review B1)
        for k, v in (('P', d.SET_P_ROWS - 1), ('E', d.SET_E_ROWS + 1), ('proof', d.SET_PROOF_ROWS - 1),
                     ('val_games', d.SET_VAL_GAMES - 1), ('E_games', 0), ('E_games', d.SET_VAL_GAMES + 1),
                     ('P12', d.P12_MIN - 1)):
            with self.assertRaises(ValueError):
                d.check_set_counts({**good, k: v})

    def test_p12(self):
        rows = [{'key': f'{g}:{p}', 'game_index': g, 'ply': p} for g in range(40) for p in range(g % 7 + 1)]
        a = d.p12(rows, seed=seeds.P12_SEED, minimum=50)
        b = d.p12(list(reversed(rows)), seed=seeds.P12_SEED, minimum=50)
        self.assertEqual(a, b)                                     # sorted by game index before the shuffle
        self.assertGreaterEqual(len(a['rows']), 50)
        per = {g: g % 7 + 1 for g in range(40)}
        self.assertEqual(len(a['rows']), sum(per[g] for g in a['games']))   # whole games
        self.assertLess(sum(per[g] for g in a['games'][:-1]), 50)            # the first set that reaches 50
        order = list(range(40))
        import random
        random.Random(seeds.P12_SEED).shuffle(order)
        self.assertEqual(a['games'], order[:len(a['games'])])
        self.assertNotEqual(d.p12(rows, seed=1, minimum=50)['games'], a['games'])
        with self.assertRaises(ValueError):
            d.p12(rows, minimum=10 ** 6)


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class WeightTest(unittest.TestCase):
    def data(self):
        from hybrid.h6_value_cache import KIND_OUTCOME, KIND_PROOF

        kind = [KIND_PROOF, KIND_OUTCOME, KIND_OUTCOME, KIND_PROOF, KIND_OUTCOME, KIND_OUTCOME, KIND_OUTCOME,
                KIND_PROOF]
        game_ = [0, 0, 0, 1, 2, 2, 2, 3]                            # games 1 and 3: proof rows only
        weight = [1.0 if k == KIND_PROOF else 0.1 for k in kind]
        ply = [5, 6, 7, 5, 6, 7, 8, 9]
        value = [1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
        return {'kind': torch.tensor(kind, dtype=torch.int8), 'game': torch.tensor(game_, dtype=torch.int32),
                'weight': torch.tensor(weight), 'ply': torch.tensor(ply, dtype=torch.int16),
                'value': torch.tensor(value)}

    def test_vw(self):
        data = self.data()
        w, info = d.vw_weights(data)
        self.assertAlmostEqual(float(w.double().sum()), float(data['weight'].double().sum()), places=5)
        self.assertTrue(all(abs(float(x) - 0.3) < 1e-6 for x, k in zip(w, data['kind']) if int(k) == 1))
        n_out = int((data['kind'] == 0).sum())
        self.assertAlmostEqual(info['w_outcome'], (3.5 - 0.3 * 3) / n_out)
        self.assertEqual(w.dtype, torch.float32)

    def test_vg(self):
        data = self.data()
        w, info = d.vg_weights(data)
        self.assertAlmostEqual(float(w.double().sum()), float(data['weight'].double().sum()), places=5)
        self.assertEqual(info['games_with_outcome'], 2)                     # games without outcome rows left out
        per = {}
        for x, k, g in zip(w.tolist(), data['kind'].tolist(), data['game'].tolist()):
            if k == 0:
                per[g] = per.get(g, 0.) + x
            else:
                self.assertAlmostEqual(x, 1.0)                              # proof weights unchanged
        self.assertAlmostEqual(per[0], per[2])
        self.assertAlmostEqual(per[0], 0.5 * 0.5)

    def test_vq(self):
        data = self.data()
        games = [gid(10), gid(11), gid(12), gid(13)]
        qmap = {(10, 6): 0.6, (10, 7): -0.4, (12, 6): -0.8, (12, 7): 0.2, (12, 8): -0.5, (10, 5): 0.9}
        value, info = d.vq_targets(data, games, qmap)
        self.assertAlmostEqual(float(value[1]), 0.75 * 1 + 0.25 * 0.6, places=6)
        self.assertAlmostEqual(float(value[0]), 1.0)                         # a proof row keeps its target
        self.assertEqual(info['rows_changed'], 5)
        self.assertEqual(info['scale'], '[-1, 1]')
        self.assertEqual(float(data['value'][1]), 1.0)                       # the cache tensor is not changed
        with self.assertRaises(ValueError):                                  # sign check
            d.vq_targets(data, games, {k: -v for k, v in qmap.items()})
        with self.assertRaises(ValueError):                                  # scale check
            d.vq_targets(data, games, {**qmap, (10, 6): 1.5})

    def test_train_q_map(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'train.jsonl'
            g = game(4, 6)
            g['plies'][2]['route'] = 'vcf'
            path.write_text(json.dumps(g) + '\n', encoding='utf-8')
            q = d.train_q_map(path)
        self.assertNotIn((4, 2), q)
        self.assertAlmostEqual(q[(4, 3)], (33 * 0.1 + 10 * -0.2) / 43)


class LabelTaskTest(unittest.TestCase):
    def test_vl_task_is_the_h6_v3_rule(self):
        import build_h6_labels as h6b

        moves = [[1, 1], [2, 2]]
        t = d.vl_task(moves)
        self.assertEqual(t, (moves, 5, True, False, 12))
        self.assertEqual(t[4], d.LAST_N)
        self.assertTrue(callable(h6b._proofs_chunk))
        settings = json.loads((ROOT / d.H6_REPORT).read_text(encoding='utf-8'))['settings']
        self.assertEqual((settings['prove_losses'], settings['prove_losses_last_n']), (True, d.LAST_N))
        self.assertEqual(h6b.LOSS_BUDGET, json.loads((ROOT / d.H6_REPORT).read_text(encoding='utf-8'))
                         ['summary']['prove_losses_budget'])

    def test_label_counts(self):
        rows = [{'value_mask': False, 'label_kind': 'outcome', 'value_target': 1},
                {'value_mask': True, 'label_kind': 'outcome', 'value_target': 1},
                {'value_mask': False, 'label_kind': 'proof_vcf_loss', 'value_target': -1}]
        self.assertEqual(d.vl_label_counts(rows), {'outcome:1': 1, 'proof_vcf_loss:-1': 1})


class VlRowsTest(unittest.TestCase):
    def test_merge_keeps_the_b4_masks(self):
        import h7c_labels as lab
        from renju import BLACK

        from hybrid.h6_labels import game_rows

        moves = [[7, 0], [8, 0], [7, 1], [8, 1], [7, 2], [8, 2], [7, 3], [8, 3], [7, 4]]
        g = {'cycle': 1, 'run_seed': 8841, 'game_index': 3, 'moves': moves, 'winner': BLACK, 'real_draw': False}
        result = {'id': lab.game_id(g), 'moves': moves, 'winner': BLACK, 'real_draw': False}
        old = [{**r.to_dict(), 'h7c_provenance': {'p': 1}}
               for r in game_rows(result, source=lab.SOURCE, split='train', outcome_weight=0.1, proofs={},
                                  from_ply=5)]
        old[1].update(value_mask=True, weight=0.0, flags=['cross_split_duplicate', 'probe_position'])
        new, changes = d.vl_rows(g, {}, old)
        self.assertEqual([r['ply'] for r in new], [r['ply'] for r in old])
        self.assertTrue(new[1]['value_mask'] and new[1]['weight'] == 0.0 and 'probe_position' in new[1]['flags'])
        self.assertEqual(changes['probe_masked'], 1)
        self.assertEqual(new[0]['h7c_provenance'], {'p': 1})
        self.assertEqual(new[0]['split'], 'train')
        with self.assertRaises(ValueError):
            d.vl_rows(g, {}, old[:-1] + [{**old[-1], 'ply': 99}])


def p_row(g: int, ply: int) -> dict:
    return {'key': f'{g}:{ply}', 'game_index': g, 'ply': ply, 'moves': [[g % 15, k] for k in range(ply)]}


class BranchTest(unittest.TestCase):
    def test_observations_and_dedup(self):
        rows = [p_row(1, 4), p_row(1, 5), p_row(2, 4)]
        sets = {'P': rows, 'P12': rows[:2]}
        ch = {r['key']: {c: [0, 0] for c in d.MOVE_CHOICES} for r in rows}
        ch['1:4'].update(n3_prior=[3, 3], s400_target=[4, 4], s1200_target=[4, 4], pv_prior=[4, 4])
        ch['2:4'].update(s400_target=None)                                    # no target: out of the denominator
        obs = {name: d.observations(sets, ch, name) for name in d.COMPARISONS}
        self.assertEqual([o['key'] for o in obs['P1']], ['1:4'])
        self.assertEqual(obs['P2'], [])                                       # the same move
        self.assertEqual([o['key'] for o in obs['P3_pv_n3']], ['1:4'])
        self.assertEqual(obs['P1'][0]['key_a'], obs['P3_pv_n3'][0]['key_a'])  # same (position, move), same key
        table = d.move_branches(obs)
        import h7c_adjudicate as ad                                           # [4, 4], [3, 3], [0, 0] once each
        self.assertEqual(set(table), {ad.branch_key(rows[0]['moves'], m) for m in ([4, 4], [3, 3], [0, 0])})
        tasks = d.branch_tasks(table, 'i' * 64, {'s': 1})
        self.assertEqual([t['order'] for t in tasks], [0, 1, 2])
        self.assertEqual([t['key'] for t in tasks], sorted(table))

    def test_position_keys_differ_from_move_keys(self):
        import h7c_adjudicate as ad

        rows = [{'moves': [[1, 1]]}, {'moves': [[1, 1]]}, {'moves': [[2, 2]]}]
        table = d.position_branches(rows)
        self.assertEqual(len(table), 2)
        self.assertNotIn(ad.branch_key([[1, 1]], [2, 2]), table)

    def test_choices(self):
        rows = [dict(p_row(1, 4), visits=[[7, 7, 9, 0.1], [7, 8, 3, 0.0]], proven_loss=[], engine_move=[7, 8])]
        sets = {'P': rows, 'P12': rows}
        search = {'1:4': {'route': 'tree', 'engine_move': [7, 7], 'visits': [[7, 8, 30, 0.2]], 'proven_loss': []}}
        ch = d.choices_of(sets, {'n3': {'1:4': [2, 2]}}, search)['1:4']
        self.assertEqual((ch['s400_target'], ch['s400_final'], ch['s1200_target'], ch['s1200_final']),
                         ([7, 7], [7, 8], [7, 8], [7, 7]))
        self.assertEqual((ch['n3_prior'], ch['pt_prior']), ([2, 2], None))
        search['1:4']['route'] = 'vcf'
        ch = d.choices_of(sets, {}, search)['1:4']
        self.assertEqual((ch['s1200_target'], ch['s1200_final']), (None, [7, 7]))


def obs_rows(n: int, games: int) -> list[dict]:
    return [{'game_index': i % games, 'key_a': f'a{i}', 'key_b': f'b{i}'} for i in range(n)]


def outcomes(n: int, a: float, b: float, unresolved: int = 0) -> dict:
    out = {}
    for i in range(n):
        out[f'a{i}'] = {'kind': 'unresolved', 'score': None} if i < unresolved else {'kind': 'resolved', 'score': a}
        out[f'b{i}'] = {'kind': 'resolved', 'score': b}
    return out


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class StatsTest(unittest.TestCase):
    def setUp(self):
        self.samples = mock.patch.dict(d.STATS, {'samples': 400})
        self.samples.start()
        self.addCleanup(self.samples.stop)

    def test_move_labels(self):
        self.assertEqual(d.move_stats(obs_rows(120, 40), outcomes(120, 1, 0))['label'], 'BETTER')
        self.assertEqual(d.move_stats(obs_rows(120, 40), outcomes(120, 0, 1))['label'], 'WORSE')
        o = outcomes(120, 1, 0)
        for i in range(0, 120, 2):                                       # half the rows +1, half -1 (mean 0)
            o[f'a{i}']['score'], o[f'b{i}']['score'] = 0, 1
        self.assertEqual(d.move_stats(obs_rows(120, 40), o)['label'], 'UNCLEAR')
        self.assertEqual(d.move_stats(obs_rows(99, 40), outcomes(99, 1, 0))['label'], 'TOO_FEW')
        self.assertEqual(d.move_stats(obs_rows(120, 29), outcomes(120, 1, 0))['label'], 'TOO_FEW')
        s = d.move_stats(obs_rows(120, 40), outcomes(120, 1, 0, unresolved=7))
        self.assertEqual((s['label'], s['unresolved']), ('UNRESOLVED', 7))
        self.assertEqual(d.move_stats(obs_rows(120, 40), outcomes(120, 1, 0, unresolved=6))['label'], 'BETTER')
        self.assertEqual(d.move_stats([], {})['label'], 'TOO_FEW')

    def test_bootstrap_is_over_the_games_with_rows(self):
        s = d.move_stats(obs_rows(120, 40), outcomes(120, 1, 0))
        self.assertEqual((s['games'], s['observations']), (40, 120))
        self.assertEqual(d.counts_for(40).shape, (400, 40))

    def value_rows(self, n, games, a, b, unresolved=0):
        rows = [{'game_index': i % games, 'position_key': f'p{i}', 'values': {'b1b': a, 'x': b}} for i in range(n)]
        outs = {f'p{i}': ({'kind': 'unresolved', 'score': None} if i < unresolved else {'kind': 'resolved', 'score': 1})
                for i in range(n)}
        return rows, outs

    def test_value_stats(self):
        rows, outs = self.value_rows(150, 40, 0.0, 1.0)                 # x says win (score 1), B1 b says draw
        s = d.value_stats(rows, outs, 'b1b', 'x')
        self.assertEqual(s['label'], 'BETTER')
        self.assertAlmostEqual(s['mean_d_bounds'][0], 0.25)
        self.assertEqual(d.value_stats(rows, outs, 'x', 'b1b')['label'], 'WORSE')
        rows, outs = self.value_rows(150, 40, 0.0, 1.0, unresolved=10)
        s = d.value_stats(rows, outs, 'b1b', 'x')
        self.assertEqual((s['label'], s['unresolved']), ('UNRESOLVED', 10))
        lo, hi = s['mean_d_bounds']
        self.assertLess(lo, hi)                                          # r = 0 and r = 1 at the two bounds
        self.assertEqual(d.value_stats([{'game_index': 0, 'position_key': 'p', 'values': {'b1b': 0.0, 'x': None}}],
                                       {}, 'b1b', 'x')['label'], 'TOO_FEW')


def stat(label: str, est: float | None = None) -> dict:
    return {'label': label, 'resolved_mean_delta': est}


class ReadingTest(unittest.TestCase):
    MOVE = {'P1': stat('BETTER', .1), 'P2': stat('UNCLEAR', 0), 'P2_final': stat('UNCLEAR'),
            'P2_s1200_n3': stat('UNCLEAR'), 'P3_n3_h3': stat('BETTER', .05), 'P3_pv_n3': stat('UNCLEAR', -.01),
            'P4_pt_n3': stat('UNCLEAR', .01), 'P4_pt_pv': stat('UNCLEAR', .02)}
    VALUE = {'v': stat('UNCLEAR'), 'vw': stat('BETTER'), 'vg': stat('BETTER'), 'vl': stat('WORSE'),
             'vq': stat('UNCLEAR')}
    MSE = {'b1b': .3, 'v': .31, 'vw': .29, 'vg': .32, 'vl': .2, 'vq': .3}

    def test_table(self):
        r = d.readings(self.MOVE, self.VALUE, self.MSE, True)
        self.assertEqual((r['P1'], r['P2'], r['P3'], r['P4']),
                         ('VISITS_BETTER', 'DEEPER_UNCLEAR', 'METRIC_VALID', 'PT_PROMISING'))
        self.assertEqual(r['VALUE_PROMISING'], ['vw'])                  # vg CLOSER but its MSE is above B1 b's
        self.assertEqual(r['V1']['vl']['reading'], 'FARTHER')
        self.assertEqual(r['V1_check'], 'V_NOT_CLOSER')

    def test_p3_gates_p4(self):
        for kw in ({'P3_n3_h3': stat('UNCLEAR', .05)}, {'P3_pv_n3': stat('UNCLEAR', .01)},
                   {'P3_pv_n3': stat('TOO_FEW', -.2)}, {'P3_pv_n3': stat('UNRESOLVED', -.2)}):
            r = d.readings({**self.MOVE, **kw}, self.VALUE, self.MSE, True)
            self.assertEqual((r['P3'], r['P4']), ('METRIC_UNPROVEN', 'NOT_READ'), kw)
        r = d.readings({**self.MOVE, 'P4_pt_pv': stat('UNCLEAR', -.01)}, self.VALUE, self.MSE, True)
        self.assertEqual(r['P4'], 'PT_NOT_PROMISING')
        r = d.readings({**self.MOVE, 'P4_pt_n3': stat('TOO_FEW', .3)}, self.VALUE, self.MSE, True)
        self.assertEqual(r['P4'], 'PT_NOT_PROMISING')
        self.assertEqual(d.readings(self.MOVE, self.VALUE, self.MSE, False)['P4'], 'NOT_AVAILABLE')

    def test_move_names(self):
        r = d.readings({**self.MOVE, 'P1': stat('WORSE'), 'P2': stat('TOO_FEW')}, self.VALUE, self.MSE, True)
        self.assertEqual((r['P1'], r['P2']), ('VISITS_WORSE', 'TOO_FEW'))

    def test_v_check_and_missing_candidate(self):
        value = {k: v for k, v in self.VALUE.items() if k != 'vq'}
        value['v'] = stat('BETTER')
        r = d.readings(self.MOVE, value, self.MSE, True)
        self.assertTrue(r['V1_check'].startswith('V_CLOSER'))
        self.assertFalse(r['V1']['v']['promising'])                     # V itself is never a candidate
        self.assertEqual(r['V1']['vq'], {'reading': 'NOT_AVAILABLE', 'promising': False})

    def test_base_label(self):
        def s(lo, hi, limits=()):
            return {'limits': list(limits), 'intervals': {'0.95': {'lower': {'ci': lo, 'undefined': False},
                                                                   'upper': {'ci': hi, 'undefined': False}}}}
        self.assertEqual(d.base_label(s([.01, .2], [.05, .3])), 'BETTER')
        self.assertEqual(d.base_label(s([-.3, -.2], [-.2, -.01])), 'WORSE')
        self.assertEqual(d.base_label(s([-.01, .2], [.05, .3])), 'UNCLEAR')
        self.assertEqual(d.base_label(s([.01, .2], [.05, .3], ['TOO_FEW', 'UNRESOLVED'])), 'TOO_FEW')
        cell = s([.01, .2], [.05, .3])
        cell['intervals']['0.95']['lower']['undefined'] = True
        self.assertEqual(d.base_label(cell), 'UNCLEAR')

    def test_recheck_finds_a_changed_reading(self):
        rec = {'move': self.MOVE, 'value': self.VALUE, 'e_mse_vs_z': self.MSE,
               'readings': d.readings(self.MOVE, self.VALUE, self.MSE, True)}
        d.recheck_readings(rec)
        rec['readings'] = {**rec['readings'], 'P1': 'VISITS_WORSE'}
        with self.assertRaises(ValueError):
            d.recheck_readings(rec)

    def test_mse_and_tau(self):
        rows = [{'values': {'m': .5}, 'z': 1, 'weight': .1}, {'values': {'m': -.5}, 'z': -1, 'weight': .1},
                {'values': {'m': None}, 'z': 1, 'weight': .1}]
        self.assertAlmostEqual(d.mse_against_z(rows, 'm'), .25)
        self.assertAlmostEqual(d.kendall_tau_b([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(d.kendall_tau_b([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(d.kendall_tau_b([1, 1], [2, 2]))


class RecordTest(unittest.TestCase):
    def rec(self, stage, verdict, **kw):
        return {'format': d.record_format(stage), 'contract_id': d.CONTRACT_ID, 'experiment_sha256': 'e',
                'contract_file_sha256': 'c', 'verdict': verdict, 'git': {'dirty': False}, **kw}

    def test_stamp(self):
        d.check_stamp(self.rec('search', 'DONE'), 'search', 'c', 'e')
        for bad in (self.rec('search', 'STOP_RUNTIME'), self.rec('search', 'PLAYED'), self.rec('judge', 'DONE'),
                    {**self.rec('search', 'DONE'), 'git': {'dirty': True}}):
            with self.assertRaises(ValueError):
                d.check_stamp(bad, 'search', 'c', 'e')
        d.check_stamp(self.rec('train', 'STOP_SPLIT', reason='x'), 'train', None, 'e')
        with self.assertRaises(ValueError):
            d.check_stamp(self.rec('search', 'DONE'), 'search', 'other', 'e')

    def test_tables(self):
        self.assertEqual(set(d.VERDICTS), set(d.STAGES))
        self.assertEqual(set(d.PASSED), set(d.STAGES))
        for s in d.STAGES:
            self.assertTrue(set(d.PASSED[s]) <= set(d.VERDICTS[s]))
            self.assertIn(d.APPROVAL[s], d.APPROVALS)
        self.assertEqual(d.APPROVAL['prepare'], 'prepare')

    def test_search_record_checks(self):
        task = {'key': '1:4', 'identity_sha256': 'i', 'model_hash': 'm'}
        good = {'key': '1:4', 'identity_sha256': 'i', 'visits': [], 'proven_loss': [],
                'agent': {'runtime': 'fast5', 'factor': 24, 'model_hash': 'm', 'runtime_hash': 'r'},
                'worker': {'runtime': 'fast5', 'fast5_installed': True, 'fast6_parts': [], 'fast7_parts': [],
                           'runtime_hash': 'r'}}
        d.check_search_record(good, task, 'r')
        for bad in ({'agent': {**good['agent'], 'factor': 8}}, {'worker': {**good['worker'], 'fast6_parts': ['x']}},
                    {'identity_sha256': 'j'}, {'agent': {**good['agent'], 'runtime_hash': 'q'}}):
            with self.assertRaises(ValueError):
                d.check_search_record({**good, **bad}, task, 'r')

    def test_search_summary_counts_exclusions(self):
        recs = [{'route': 'tree', 'visits': [[1, 1, 5, 0.]], 'proven_loss': [], 'seconds': 40.},
                {'route': 'tree', 'visits': [[1, 1, 5, 0.]], 'proven_loss': [[1, 1]], 'seconds': 50.},
                {'route': 'vcf', 'visits': [], 'proven_loss': [], 'seconds': 1.}]
        s = d.search_summary(recs)
        self.assertEqual((s['tree'], s['tree_empty_distribution'], s['target_positions']), (2, 1, 1))
        self.assertEqual(s['routes'], {'tree': 2, 'vcf': 1})


class ReviewFixTest(unittest.TestCase):
    """The fixes of the first code review (Antigravity, 6cb8602..0f7138e)."""

    def test_e_games_count_with_the_proof_rows(self):
        sets = {'P': [], 'E': [{'game_index': 1, 'key': '1:5'}], 'proof': [{'game_index': 2, 'key': '2:9'}],
                'P12': [], 'P12_games': []}
        c = d.set_counts(sets)
        self.assertEqual((c['E_games'], c['val_games'], c['proof']), (1, 2, 1))

    def test_smoke_needs_every_branch_resolved(self):
        ok = [{'kind': 'resolved'}, {'kind': 'structural'}]
        d.smoke_branches_ok(ok, ok)
        with self.assertRaises(ValueError):
            d.smoke_branches_ok([{'kind': 'resolved'}, {'kind': 'unresolved'}], ok)
        with self.assertRaises(ValueError):
            d.smoke_branches_ok(ok[:1], ok)

    def test_relabelling_runs_before_cuda(self):
        order = []
        args = argparse.Namespace(contract=None, log_name=None, device='cuda')
        guard = mock.Mock(start={'git': {}}, check=mock.Mock(return_value={'dirty': False}))
        stop = RuntimeError('stop here')

        def mark(name, exc=None):
            def f(*a, **k):
                order.append(name)
                if exc:
                    raise exc
                return {}
            return f
        with mock.patch.object(d, 'begin', return_value=({}, 's', 'e')), \
                mock.patch.object(d, 'guard', return_value=guard), \
                mock.patch.object(d, 'check_b4_files', side_effect=mark('files')), \
                mock.patch.object(d, 'relabel_vl', side_effect=mark('relabel')), \
                mock.patch.object(d, 'check_device', side_effect=mark('cuda', stop)), \
                mock.patch.object(d, 'publish', side_effect=lambda root, stage, rec, log: rec):
            rec = d.train_stage(args, root=ROOT, log=lambda *a, **k: None)
        self.assertEqual(order, ['files', 'relabel', 'cuda'])
        self.assertEqual(rec['verdict'], 'STOP_RUNTIME')

    def test_relabel_pool_is_spawn(self):
        text = (ROOT / 'scripts/bignet_diag.py').read_text(encoding='utf-8')
        body = text[text.index('def relabel_vl('):text.index('def train_value_candidate(')]
        self.assertIn("mp_context=get_context('spawn')", body)

    def test_journal_keys_once(self):
        self.assertEqual(set(d.keyed([{'key': 'a'}, {'key': 'b'}], 'x')), {'a', 'b'})
        with self.assertRaises(ValueError):
            d.keyed([{'key': 'a'}, {'key': 'a'}], 'x')

    def test_choices_belong_to_the_experiment(self):
        sets = {'P': [{'key': '1:4'}]}
        body = {'experiment_sha256': 'e', 'records': {'train': 't'}, 'choices': {'1:4': {}}}
        d.check_choices(body, 'e', {'train': 't'}, sets)
        for bad in ({'experiment_sha256': 'x'}, {'records': {'train': 'u'}}, {'choices': {}}):
            with self.assertRaises(ValueError):
                d.check_choices({**body, **bad}, 'e', {'train': 't'}, sets)

    def test_search_identity_records_only(self):
        champ = {'policy_checkpoint_sha256': 'p'}
        c = {'models': {'champion': {'identity': champ}}}
        ident = {'experiment_sha256': 'e', 'runtime': 'fast5', 'factor': 24, 'models': champ, 'device': 'cuda'}
        mem = {'MemTotal': d.MEM_MIN_KIB, 'MemAvailable': 1, 'SwapTotal': 0, 'SwapFree': 0, 'floor_kib': d.MEM_MIN_KIB}
        rec = {'identity': ident, 'identity_sha256': d.digest(d.as_json(ident)), 'device': 'cuda', 'memory': mem,
               'reproduce': {'differ': [], 'positions': ['k'] * d.REPRODUCE}}
        d.verify_search(ROOT, c, 'e', rec, files=False)
        for bad in ({'identity': {**ident, 'factor': 8}}, {'identity_sha256': 'x'},
                    {'memory': {**mem, 'MemTotal': d.MEM_MIN_KIB - 1}}, {'reproduce': {'differ': ['k'],
                                                                                     'positions': ['k'] * 20}}):
            with self.assertRaises(ValueError):
                d.verify_search(ROOT, c, 'e', {**rec, **bad}, files=False)


class MainExitTest(unittest.TestCase):
    def test_exit_codes(self):
        for exc, code in ((d.MemoryShort('m'), d.EXIT_MEMORY), (d.WorkerStall('s'), d.EXIT_STALL),
                          (ValueError('v'), 1)):
            with mock.patch.dict(d.STAGE_FUNCS, {'search': mock.Mock(side_effect=exc)}):
                self.assertEqual(d.main(['search']), code)
        with mock.patch.dict(d.STAGE_FUNCS, {'judge': mock.Mock(return_value={'verdict': 'DONE'})}):
            self.assertEqual(d.main(['judge']), 0)

    def test_rapfi_dir_is_required_where_rapfi_runs(self):
        with self.assertRaises(SystemExit):
            d.main(['rapfi'])
        with mock.patch.dict(d.STAGE_FUNCS, {'rapfi': mock.Mock(return_value={'verdict': 'DONE'})}) as m:
            self.assertEqual(d.main(['rapfi', '--rapfi-dir', '/x']), 0)
            self.assertEqual(m['rapfi'].call_args[0][0].rapfi_dir, '/x')

    def test_log_name(self):
        self.assertEqual(d.log_field(argparse.Namespace(log_name='train-Ab12Cd34.log'), 'train'),
                         {'log_name': 'train-Ab12Cd34.log'})
        with self.assertRaises(ValueError):
            d.log_field(argparse.Namespace(log_name='judge-x.log'), 'train')


class RunnerTest(unittest.TestCase):
    STUBS = '''
run_stage() { echo "RUN $1"; }
report() { :; }
'''
    GOOD = {'prepare': 'PASS', 'train': 'DONE', 'search': 'DONE', 'rapfi': 'DONE', 'judge': 'DONE'}

    def setUp(self):
        if shutil.which('bash') is None:
            self.skipTest('requires bash')

    def drive(self, last, verdicts):
        cases = ' '.join(f'{s}) echo {v} ;;' for s, v in verdicts.items())
        script = (f'BIGNET_DIAG_SOURCE_ONLY=1 source scripts/bignet_diag_run.sh\n{self.STUBS}\n'
                  f'field() {{ s=$(basename "$1" .json); case "$s" in {cases} *) echo PASS ;; esac ; }}\n'
                  f'run_all {last}\n')
        return subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False)

    def runs(self, r):
        return [x[4:] for x in r.stdout.split('\n') if x.startswith('RUN ')]

    def test_order_and_stops(self):
        subprocess.run(['bash', '-n', str(ROOT / 'scripts/bignet_diag_run.sh')], check=True)
        r = self.drive('judge', self.GOOD)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.runs(r), list(d.STAGES))
        self.assertEqual(self.runs(self.drive('search', self.GOOD)), list(d.STAGES[:3]))
        for stage, verdict in (('prepare', 'STOP_RUNTIME'), ('train', 'STOP_SPLIT'), ('search', 'STOP_ILLEGAL'),
                               ('rapfi', 'STOP_RUNTIME')):
            ran = d.STAGES.index(stage) + 1
            self.assertEqual(self.runs(self.drive('judge', {**self.GOOD, stage: verdict})), list(d.STAGES[:ran]))
        text = (ROOT / 'scripts/bignet_diag_run.sh').read_text(encoding='utf-8')
        self.assertIn('STAGES=(' + ' '.join(d.STAGES) + ')', text)
        self.assertIn('check_track_b_frozen.py', text)
        self.assertIn('TOOL=scripts/bignet_diag.py', text)

    def test_chain_passes_are_the_tools(self):
        text = (ROOT / 'scripts/bignet_diag_run.sh').read_text(encoding='utf-8')
        body = text[text.index('go_on() {'):text.index('# run_and_check STAGE')]
        allowed = {f'{s}:{v}' for s, vs in d.PASSED.items() for v in vs if s != 'judge'}
        line = next(x for x in body.splitlines() if 'return 0 ;;' in x)
        got = {x.strip() for x in line.split(')')[0].split('|')} - {'judge:*'}
        self.assertEqual(got, allowed)

    def test_rapfi_dir_goes_to_prepare_and_rapfi(self):
        script = ('BIGNET_DIAG_SOURCE_ONLY=1 source scripts/bignet_diag_run.sh\n'
                  'for s in prepare train search rapfi judge; do stage_args $s; '
                  'echo "$s:${#STAGE_ARGS[@]}:${STAGE_ARGS[*]-}"; done\n')
        r = subprocess.run(['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=False,
                           env={'PATH': '/usr/bin:/bin', 'RAPFI_DIR': '/e/my rapfi'})
        self.assertEqual(r.stdout.splitlines(), ['prepare:2:--rapfi-dir /e/my rapfi', 'train:0:', 'search:0:',
                                                 'rapfi:2:--rapfi-dir /e/my rapfi', 'judge:0:'])

    def test_exit_codes_stop_the_run(self):
        script = ('BIGNET_DIAG_SOURCE_ONLY=1 source scripts/bignet_diag_run.sh\n'
                  'tracked() { return 1; }\nEXPECTED_HEAD=x\n'
                  'git() { case "$1" in rev-parse) echo x ;; *) return 0 ;; esac; }\n'
                  'python() { return %d; }\ntee() { cat >/dev/null; }\nmktemp() { echo "%s/search-x.log"; }\n'
                  'RUNS=%s\nDOCS="$RUNS/docs"\nrun_stage search\n')
        for rc, word in ((2, 'STOP_MEMORY'), (3, 'STOP_STALL'), (1, 'without a record')):
            with tempfile.TemporaryDirectory() as t, self.subTest(rc=rc):
                r = subprocess.run(['bash', '-c', script % (rc, t, t)], cwd=ROOT, capture_output=True, text=True,
                                   check=False)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(word, r.stdout)


if __name__ == '__main__':
    unittest.main()
