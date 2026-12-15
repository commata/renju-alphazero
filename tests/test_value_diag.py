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
        self.assertAlmostEqual(s['saturated'], 0.25)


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
