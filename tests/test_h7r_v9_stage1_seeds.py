"""Seed conflict tests for v9 stage 1 contracts (src/hybrid/h7r_v9_stage1_seeds.py)."""
from pathlib import Path
import unittest

from hybrid import h7r_v9_stage1_seeds as s1

ROOT = Path(__file__).resolve().parents[1]


class V9Stage1SeedsTest(unittest.TestCase):
    def test_zero_conflicts_across_all_registries_and_committed_docs(self):
        c = s1.conflicts(ROOT)
        self.assertEqual(c, {k: [] for k in c})

    def test_four_distinct_seeds_and_replay_offset(self):
        self.assertEqual(len(s1.SEEDS), 4)
        self.assertNotIn(s1.P2A_REPLAY_SEED, s1.SEEDS)
        self.assertEqual(s1.P2A_REPLAY_SEED, s1.P2A_TRAIN_SEED + 1000003)

    def test_never_training_run_seeds(self):
        import h7c_selfplay as sp

        for seed in (*s1.SEEDS, s1.P2A_REPLAY_SEED):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, 'training runs use'):
                    sp.check_seeds(seed, 2, [0])


if __name__ == '__main__':
    unittest.main()
