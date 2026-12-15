import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import value_diag as vd  # noqa: E402
from model.config import ModelConfig  # noqa: E402
from model.network import PolicyValueNet  # noqa: E402


def small_model(seed=1):
    torch.manual_seed(seed)
    m = PolicyValueNet(ModelConfig(channels=8, blocks=1))
    with torch.no_grad():  # non-trivial BN statistics so the copy of running stats is tested
        bn = m.value_head[1]
        bn.running_mean.uniform_(-0.5, 0.5)
        bn.running_var.uniform_(0.5, 2.0)
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.uniform_(-0.2, 0.2)
    m.eval()
    return m


class WidenTest(unittest.TestCase):
    def test_widened_head_computes_the_same_value(self):
        parent = small_model()
        planes = torch.rand(5, 6, 15, 15)
        for channels, hidden in ((1, 64), (4, 128), (16, 128)):
            wide = vd.widen_value_head(parent, channels, hidden)
            self.assertEqual((wide.config.value_channels, wide.config.value_hidden), (channels, hidden))
            with torch.no_grad():
                a = parent.value_head(parent.trunk(planes))
                b = wide.value_head(wide.trunk(planes))
            self.assertTrue(torch.allclose(a, b, atol=1e-6), (channels, hidden))

    def test_trunk_and_policy_are_copied(self):
        parent = small_model()
        wide = vd.widen_value_head(parent, 8, 128)
        ps, ws = parent.state_dict(), wide.state_dict()
        for k, v in ps.items():
            if not k.startswith('value_head.'):
                self.assertTrue(torch.equal(v, ws[k]), k)

    def test_new_weights_can_learn(self):
        parent = small_model()
        wide = vd.widen_value_head(parent, 4, 128)
        w1 = wide.value_head[4].weight.detach()
        self.assertGreater(float(w1[64:].abs().sum()), 0)      # new hidden rows are initialised
        self.assertGreater(float(wide.value_head[0].weight.detach()[1:].abs().sum()), 0)  # new channels too

    def test_cannot_shrink(self):
        with self.assertRaises(SystemExit):
            vd.widen_value_head(small_model(), 1, 32)


class CalibrationTest(unittest.TestCase):
    def test_recovers_a_grid_point(self):
        torch.manual_seed(0)
        z = torch.randn(5000)
        t = torch.tanh(0.7 * z + 0.1)
        a, b = vd.fit_calibration(z, t, torch.ones_like(z))
        self.assertEqual((a, b), (0.7, 0.1))

    def test_identity_when_already_calibrated(self):
        z = torch.linspace(-2, 2, 101)
        self.assertEqual(vd.fit_calibration(z, torch.tanh(z), torch.ones_like(z)), (1.0, 0.0))

    def test_value_stats(self):
        v = torch.tensor([0.95, -0.5, 0.2, 0.0])
        t = torch.tensor([1.0, -1.0, -1.0, 0.0])
        s = vd.value_stats(v, t, torch.ones(4))['all']
        self.assertAlmostEqual(s['sign_acc'], 2 / 3)
        self.assertAlmostEqual(s['saturated_0.90'], 0.25)
        self.assertAlmostEqual(s['saturated_0.95'], 0.0)

    def test_edge_fit_goes_to_the_wide_grid(self):
        torch.manual_seed(0)
        z = torch.randn(5000)
        t = torch.tanh(0.25 * z + 0.4)
        cal = vd.calibrate(z, t, torch.ones_like(z))
        self.assertTrue(cal['boundary_hit'] and cal['wide_grid'])
        self.assertEqual((cal['a'], cal['b']), (0.25, 0.4))
        self.assertEqual((cal['initial_a'], cal['initial_b']), (0.5, 0.3))
        self.assertFalse(cal['wide_boundary_hit'])

    def test_inside_fit_stays(self):
        z = torch.linspace(-2, 2, 101)
        cal = vd.calibrate(z, torch.tanh(0.8 * z), torch.ones_like(z))
        self.assertEqual((cal['a'], cal['b'], cal['boundary_hit']), (0.8, 0.0, False))
        self.assertNotIn('wide_grid', cal)


def write_jsonl(path, games):
    path.write_text(''.join(json.dumps(g) + '\n' for g in games), encoding='utf-8')


class RankingTest(unittest.TestCase):
    def game(self):
        return {'game_index': 0, 'moves': [[7, 7], [7, 8], [8, 8], [6, 6]],
                'plies': [{'ply': 2, 'route': 'tree', 'proven_loss': [[0, 0]],
                           'visits': [[9, 9, 200, 0.5], [6, 6, 100, 0.2], [5, 5, 50, -0.3], [0, 0, 40, 0.9],
                                      [1, 1, 5, 0.0]]},
                          {'ply': 3, 'route': 'stage4', 'visits': []}]}

    def test_positions_filter(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'v.jsonl'
            write_jsonl(p, [self.game()])
            pos = vd.ranking_positions(p)
        self.assertEqual(len(pos), 1)
        self.assertEqual(pos[0]['prefix'], [[7, 7], [7, 8]])
        # proven loss (0,0) and the low-visit child (1,1) are out
        self.assertEqual([c['move'] for c in pos[0]['children']], [[9, 9], [6, 6], [5, 5]])

    def positions(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'v.jsonl'
            write_jsonl(p, [self.game()])
            return vd.ranking_positions(p)

    def test_perfect_and_reversed_values(self):
        pos = self.positions()
        q = {(9, 9): 0.5, (6, 6): 0.2, (5, 5): -0.3}

        def same(children):
            return [q[tuple(g.history[-1])] for g, _ in children]

        def reversed_(children):
            return [-x for x in same(children)]

        good = vd.ranking_score(pos, same)
        bad = vd.ranking_score(pos, reversed_)
        self.assertEqual(good['pairs'], 3)
        self.assertEqual((good['pairwise_acc'], good['top1_agreement']), (1.0, 1.0))
        self.assertEqual((bad['pairwise_acc'], bad['top1_agreement']), (0.0, 0.0))

    def test_margin_and_ties(self):
        pos = self.positions()
        tie = vd.ranking_score(pos, lambda ch: [0.0] * len(ch))
        self.assertEqual(tie['pairwise_acc'], 0.5)
        wide = vd.ranking_score(pos, lambda ch: [0.0] * len(ch), margin=0.6)
        self.assertEqual(wide['pairs'], 1)   # only 0.5 vs -0.3

    def test_margin_is_exact_on_stored_decimals(self):
        pos = [{'prefix': [[7, 7]], 'children': [{'move': [7, 8], 'visits': 30, 'q': 0.3},
                                                 {'move': [8, 8], 'visits': 30, 'q': 0.2}]}]
        self.assertEqual(vd.ranking_score(pos, lambda ch: [0.0] * len(ch), margin=0.1)['pairs'], 1)

    def test_children_are_played_for_the_root_mover(self):
        pos = self.positions()
        seen = []

        def spy(children):
            seen.extend((tuple(g.history[-1]), len(g.history), mover) for g, mover in children)
            return [0.0] * len(children)

        vd.ranking_score(pos, spy)
        self.assertTrue(all(n == 3 and mover == vd.replay_game([[7, 7], [7, 8]]).to_play for _, n, mover in seen))


class MistakeTest(unittest.TestCase):
    def test_gap_by_route(self):
        tasks = [{'route': 'tree', 'prefix_moves': [[7, 7]], 'm_move': [0, 0], 'safe_alternatives': [[7, 8], [8, 8]]},
                 {'route': 'stage4', 'prefix_moves': [[7, 7]], 'm_move': [7, 8], 'safe_alternatives': [[0, 0]]}]
        table = {(0, 0): -0.5, (7, 8): 0.1, (8, 8): 0.3}
        out = vd.mistake_score(tasks, lambda ch: [table[tuple(g.history[-1])] for g, _ in ch])
        self.assertEqual(out['tree'], {'tasks': 1, 'prefers_safe': 1.0, 'mean_gap': 0.8})
        self.assertEqual(out['stage']['prefers_safe'], 0.0)
        self.assertEqual(out['all']['tasks'], 2)


def sha(path):
    return vd.file_sha256(path)


class FakeRoot:
    """A minimal checkout: the LEARN-SCALE-1 records and the files they name (contents are stand-ins)."""

    def __init__(self, d: Path):
        self.root = d
        put = self.put
        put(vd.C5_VALUE_PATH, 'c5')
        put(str(Path(vd.C5_VALUE_PATH).with_name('best.json')), '{}')
        put(vd.VALUE_CONFIG_PATH, json.dumps({'epochs': 3.0, 'device': 'cuda', 'seed': 1}))
        put('runs/cache10k/manifest.json', '{}')
        put('runs/keep.json', '[]')
        c5_meta = str(Path(vd.C5_VALUE_PATH).with_name('best.json'))
        champ = {'value_checkpoint_sha256': self.sha(vd.C5_VALUE_PATH), 'value_metadata_sha256': self.sha(c5_meta)}
        put(vd.PREPARE_RECORD, json.dumps({'models': {'champion': champ}, 'replay_anchor_labels_sha256': 'anchor',
                                           'value_config_sha256': self.sha(vd.VALUE_CONFIG_PATH)}))
        conds = {str(n): {'verdict': 'NO_CANDIDATE'} for n in vd.LS_CONDITIONS}
        put(vd.TRAIN_RECORD, json.dumps({'conditions': conds}))
        keep = {'path': 'runs/keep.json', 'sha256': self.sha('runs/keep.json')}
        put(vd.SPLIT_RECORD, json.dumps({'replay_val_keep': keep, 'replay_cache_splits': {'train': 't', 'val': 'v'}}))
        put(vd.CACHE_RECORD, json.dumps({'conditions': {'10000': {
            'cache_dir': 'runs/cache10k', 'manifest_sha256': self.sha('runs/cache10k/manifest.json'),
            'labels_sha256': 'cyc'}}}))

    def put(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8')

    def sha(self, rel):
        return sha(self.root / rel)

    def probe_dir(self, name):
        return self.root / vd.OUT / 'probe' / name

    def finished_probe(self, name, candidate=True, **override):
        d = self.probe_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        want = vd.probe_want(self.root, name, vd.recipe_inputs(self.root))
        cand = None
        if candidate:
            c, h, _ = vd.PROBES[name]
            (d / 'best.pt').write_text('m', encoding='utf-8')
            (d / 'best.json').write_text(json.dumps({'probe': name, 'model_config': {'value_channels': c,
                                                                                    'value_hidden': h}}))
            cand = {'checkpoint_sha256': sha(d / 'best.pt'), 'metadata_sha256': sha(d / 'best.json')}
        verdict = 'CANDIDATE' if candidate else 'NO_CANDIDATE'
        body = {**want, 'summary': {'verdict': verdict}, 'candidate': cand,
                'record': {'verdict': verdict, 'union_masking': {'cycle_val_dropped': 0, 'replay_val_dropped': 0}},
                **override}
        (d / 'record.json').write_text(json.dumps(body), encoding='utf-8')
        return d, want


class InputIdentityTest(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.fake = FakeRoot(Path(self.tmp.name))
        self.root = self.fake.root

    def tearDown(self):
        self.tmp.cleanup()

    def test_models_checked_against_records(self):
        self.assertEqual(vd.default_models(self.root), {'C5': vd.C5_VALUE_PATH})

    def test_replaced_c5_is_refused(self):
        self.fake.put(vd.C5_VALUE_PATH, 'another compatible model')
        with self.assertRaises(SystemExit):
            vd.default_models(self.root)

    def test_changed_recipe_is_refused(self):
        self.fake.put(vd.VALUE_CONFIG_PATH, json.dumps({'epochs': 6.0}))
        with self.assertRaises(SystemExit):
            vd.recipe_inputs(self.root)

    def test_replay_manifest_is_checked(self):
        inputs = vd.recipe_inputs(self.root)
        ok = {'labels_sha256': 'anchor', 'splits': {'train': {'sha256': 't'}, 'val': {'sha256': 'v'}}}
        vd.check_replay_manifest(ok, inputs, ('train', 'val'))
        for bad in ({**ok, 'labels_sha256': 'x'}, {**ok, 'splits': {'train': {'sha256': 't'}, 'val': {'sha256': 'x'}}}):
            with self.assertRaises(SystemExit):
                vd.check_replay_manifest(bad, inputs, ('train', 'val'))

    def test_finished_probe_is_used(self):
        self.fake.finished_probe('h8x128')
        self.fake.finished_probe('h4x128', candidate=False)
        models = vd.default_models(self.root)
        self.assertIn('P-h8x128', models)
        self.assertNotIn('P-h4x128', models)

    def test_probe_of_another_config_is_refused(self):
        d, want = self.fake.finished_probe('h8x128', config={**vd.probe_config(self.root, 'h8x128'), 'epochs': 123})
        with self.assertRaises(SystemExit):
            vd.check_probe(d, want)

    def test_old_format_is_refused(self):
        d, want = self.fake.finished_probe('h8x128', format='old')
        with self.assertRaises(SystemExit):
            vd.check_probe(d, want)

    def test_bad_verdicts_are_refused(self):
        masking = {'cycle_val_dropped': 0, 'replay_val_dropped': 0}
        for summary, record in (({}, {'verdict': 'CANDIDATE', 'union_masking': masking}),
                                ({'verdict': 'STOP_ERROR'}, {'verdict': 'STOP_ERROR', 'union_masking': masking}),
                                ({'verdict': 'NO_CANDIDATE'}, {'verdict': 'CANDIDATE', 'union_masking': masking}),
                                ({'verdict': 'CANDIDATE'}, {'verdict': 'CANDIDATE',
                                                            'union_masking': {**masking, 'replay_val_dropped': 1}}),
                                ({'verdict': 'CANDIDATE'}, {'verdict': 'CANDIDATE',
                                                            'union_masking': {'cycle_val_dropped': 0}})):
            d, want = self.fake.finished_probe('h8x128', summary=summary, record=record)
            with self.assertRaises(SystemExit, msg=(summary, record)):
                vd.check_probe(d, want)

    def test_candidate_without_model_is_refused(self):
        d, want = self.fake.finished_probe('h8x128')
        (d / 'best.pt').unlink()
        with self.assertRaises(SystemExit):
            vd.default_models(self.root)

    def test_model_left_without_candidate_is_refused(self):
        d, want = self.fake.finished_probe('h8x128', candidate=False)
        (d / 'best.pt').write_text('stale', encoding='utf-8')
        with self.assertRaises(SystemExit):
            vd.check_probe(d, want)

    def test_model_without_record_is_refused(self):
        d = self.fake.probe_dir('h16x128')
        d.mkdir(parents=True)
        (d / 'best.pt').write_text('m', encoding='utf-8')
        with self.assertRaises(SystemExit):
            vd.default_models(self.root)

    def test_mistake_set_count_and_sha(self):
        self.fake.put('runs/m.json', json.dumps({'m_tasks': [{'x': 1}] * 3}))
        rec = {'manifest_path': 'runs/m.json', 'manifest_sha256': self.fake.sha('runs/m.json'),
               'summary': {'m_total': 3}}
        self.fake.put(vd.M_RECORD, json.dumps(rec))
        tasks, info = vd.load_mistakes(self.root)
        self.assertEqual(info['m_total'], 3)
        self.fake.put(vd.M_RECORD, json.dumps({**rec, 'summary': {'m_total': 179}}))
        with self.assertRaises(SystemExit):
            vd.load_mistakes(self.root)
        self.fake.put('runs/m.json', json.dumps({'m_tasks': []}))
        with self.assertRaises(SystemExit):
            vd.load_mistakes(self.root)


def fake_result(cyc, rep, pair):
    return {'metrics': {'cycle_val': {'calibrated': {'all': {'weighted_mse': cyc}}},
                        'replay_val': {'calibrated': {'all': {'weighted_mse': rep}}}},
            'ranking': {'pairwise_acc': pair}}


ALL_CAND = {n: 'CANDIDATE' for n in vd.PROBES}


def probes(**rows):
    """Results for all four probes: the given ones, the others neutral (equal to LS10000)."""
    out = {f'P-{n}': fake_result(0.30, 0.577, 0.70) for n in vd.PROBES}
    out.update({f'P-{k.replace("_", "-")}': v for k, v in rows.items()})
    return out


class DecideTest(unittest.TestCase):
    def base(self):
        return {'C5': fake_result(0.32, 0.577, 0.70), 'LS10000': fake_result(0.30, 0.577, 0.70)}

    def test_head(self):
        m = {**self.base(), **probes(h8x128=fake_result(0.29, 0.570, 0.73), h1x64_e2=fake_result(0.29, 0.576, 0.70))}
        self.assertEqual(vd.decide(m, ALL_CAND)['next'], 'VALUE-HEAD-1')

    def test_epochs_as_good_as_head(self):
        m = {**self.base(), **probes(h8x128=fake_result(0.29, 0.570, 0.73), h1x64_e2=fake_result(0.29, 0.571, 0.725))}
        self.assertEqual(vd.decide(m, ALL_CAND)['next'], 'TRAINING_AMOUNT')

    def test_alignment(self):
        m = {'C5': fake_result(0.32, 0.577, 0.72), 'LS10000': fake_result(0.30, 0.577, 0.70), **probes()}
        d = vd.decide(m, ALL_CAND)
        self.assertEqual((d['next'], d['model']), ('ALIGNMENT', 'LS10000'))

    def test_target_otherwise(self):
        m = {**self.base(), **probes(h8x128=fake_result(0.30, 0.576, 0.705))}
        self.assertEqual(vd.decide(m, ALL_CAND)['next'], 'VALUE-TARGET-1')

    def test_partial_runs_give_no_decision(self):
        self.assertIsNone(vd.decide(self.base(), {}))
        good = {**self.base(), 'P-h8x128': fake_result(0.29, 0.570, 0.73)}
        self.assertIsNone(vd.decide(good, {'h8x128': 'CANDIDATE'}))
        m = {**self.base(), **probes()}
        self.assertIsNone(vd.decide({k: v for k, v in m.items() if k != 'LS10000'}, ALL_CAND))
        self.assertIsNone(vd.decide(m, {**ALL_CAND, 'h4x128': 'STOP_ERROR'}))

    def test_verdicts_must_match_the_models(self):
        m = {**self.base(), **probes()}
        self.assertIsNone(vd.decide(m, {**ALL_CAND, 'h4x128': 'NO_CANDIDATE'}))   # a model for a NO_CANDIDATE probe
        del m['P-h16x128']
        self.assertIsNone(vd.decide(m, ALL_CAND))                                  # a CANDIDATE probe without model

    def test_no_candidate_epochs_head_needs_only_its_thresholds(self):
        m = {**self.base(), **probes(h8x128=fake_result(0.29, 0.570, 0.73))}
        del m['P-h1x64-e2']
        d = vd.decide(m, {**ALL_CAND, 'h1x64-e2': 'NO_CANDIDATE'})
        self.assertEqual((d['next'], d['epoch_gains']), ('VALUE-HEAD-1', None))


class ChildValueTest(unittest.TestCase):
    def test_sign_is_the_parent_movers_view(self):
        model = small_model()
        values_of = vd.child_value_fn(model, 'cpu')
        game = vd.replay_game([[7, 7]])
        mover = game.to_play
        child = vd.child_game(game, [7, 8])
        from hybrid.h6_gate import d4_average
        from hybrid.h6_value_train import value_forward
        from model.encoding import encode_game

        with torch.no_grad():
            leaf = float(d4_average(lambda x: value_forward(model, x), 'cpu')(encode_game(child)[None])[0])
        self.assertAlmostEqual(values_of([(child, mover)])[0], -leaf, places=5)

    def test_terminal_child_gets_its_result(self):
        moves = [[7, 7], [0, 0], [7, 8], [0, 2], [7, 9], [0, 4], [7, 10], [0, 6]]
        game = vd.replay_game(moves)
        mover = game.to_play
        child = vd.child_game(game, [7, 11])
        self.assertTrue(child.done)
        self.assertEqual(vd.child_value_fn(small_model(), 'cpu')([(child, mover)]), [1.0])


if __name__ == '__main__':
    unittest.main()
