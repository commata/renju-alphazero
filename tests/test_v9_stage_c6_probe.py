"""The V9-OBSERVE-1 stage-route probe (scripts/v9_stage_c6_probe.py) on a hand-made stage4 position."""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import v9_stage_c6_probe as probe  # noqa: E402

# Black's open three on row 7 (White to move: V8-A stage 4); White blocks at (7, 10).
TASK = {'game_key': 'S400-A::k', 'bundle': 'S400-A', 'route': 'stage4', 'cause': 'C6',
        'moves': [[7, 7], [0, 0], [7, 8], [0, 2], [7, 9], [7, 10]], 'ply': 6,
        'safe_alternatives': [[7, 6]], 'v8_vct_checked': [[[7, 10], 'SAFE']]}
SMALL = (('L1', {'node_limit': 2000, 'call_limit': 200, 'node_budget': 5000}),
         ('L2', {'node_limit': 2000, 'call_limit': 500, 'node_budget': 20000}))


class StageC6ProbeTest(unittest.TestCase):
    def test_tiers_and_no_detection(self):
        r = probe.probe(TASK, fast5=False, ladder=SMALL)
        self.assertEqual(r['m_tier'], 'forced')
        self.assertEqual(r['best_alt_tier'], 'forced')
        self.assertIsNone(r['detected_at'])
        self.assertEqual(r['rescue'], 'not_detected')

    def test_replacement_uses_the_detecting_budget(self):
        calls = []

        def fake(game, move, budget):
            calls.append((tuple(move), budget['node_budget']))
            lost = tuple(move) == (7, 10) and budget['node_budget'] >= 20000
            return ('UNSAFE', 10) if lost else ('SAFE', 3)

        with mock.patch('analysis.e3_arms.selective_status', fake):
            r = probe.probe(TASK, fast5=False, ladder=SMALL)
        self.assertEqual(r['detected_at'], 'L2')
        self.assertEqual(r['rescue'], 'picked_safe')
        self.assertEqual(r['picked_tier'], 'forced')
        self.assertEqual(calls, [((7, 10), 5000), ((7, 10), 20000), ((7, 6), 20000)])
        s = probe.summarize([r])
        self.assertEqual(s['S400-A stage4 C6']['rescue'], {'picked_safe(forced)': 1})


if __name__ == '__main__':
    unittest.main()
