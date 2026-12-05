"""CPU-only unit tests for scripts/h7r_s400_policy_gate.py (R3-S400-POLICY-GATE-1 / P2a)."""
from __future__ import annotations

import unittest

import h7r_p1 as p1
import h7r_s400_policy_gate as pg


def _eval_summary(*, p_minus_h3=0.025, p_minus_h3_low=0.005, p_minus_l1=0.015,
                  h3_guard=0.50, p_guard=0.49,
                  rescue_p=1.0, rescue_h3=1.0, veto_p=1.0, veto_h3=1.0,
                  false_veto_p=0.0, false_veto_h3=0.0, unsound_p=0):
    return {
        'models': {
            'H3': {'renjunet_val_top1': h3_guard},
            'L1': {'renjunet_val_top1': h3_guard - 0.005},
            'P': {'renjunet_val_top1': p_guard},
        },
        'bootstrap': {
            'visits_val': {
                'P_minus_H3': {'diff': p_minus_h3, 'ci95_low': p_minus_h3_low},
                'P_minus_L1': {'diff': p_minus_l1, 'ci95_low': 0.001},
            },
        },
        'e1': {
            'candidate': {'metrics': {
                'rescue_rate': {'value': rescue_p},
                'veto_recall': {'value': veto_p},
                'false_veto': {'value': false_veto_p},
                'unsound_witness': unsound_p,
            }},
            'baseline': {'metrics': {
                'rescue_rate': {'value': rescue_h3},
                'veto_recall': {'value': veto_h3},
                'false_veto': {'value': false_veto_h3},
                'unsound_witness': 0,
            }},
        },
    }


class PolicyGateDecisionTest(unittest.TestCase):
    def test_no_candidate_fails_gate(self):
        d = pg.judge_gate('NO_CANDIDATE', None)
        self.assertEqual(d['verdict'], 'FAIL')
        self.assertEqual(d['reason'], 'NO_CANDIDATE')
        self.assertEqual(d['items'], {'G1': False, 'G2': False, 'G3': False, 'G4': False})

    def test_all_four_gates_pass_and_boundaries(self):
        # Exact passing boundary
        ok = pg.judge_gate('CANDIDATE', _eval_summary(
            p_minus_h3=0.02, p_minus_h3_low=0.0001, p_minus_l1=0.01,
            h3_guard=0.50, p_guard=0.48,
        ))
        self.assertEqual(ok['verdict'], 'PASS')
        self.assertEqual(ok['failed'], [])

        # G1 fails when diff < 0.02 OR ci95_low <= 0
        self.assertEqual(pg.judge_gate('CANDIDATE', _eval_summary(p_minus_h3=0.0199))['failed'], ['G1'])
        self.assertEqual(pg.judge_gate('CANDIDATE', _eval_summary(p_minus_h3_low=0.0))['failed'], ['G1'])

        # G2 fails when P - L1 < 0.01
        self.assertEqual(pg.judge_gate('CANDIDATE', _eval_summary(p_minus_l1=0.0099))['failed'], ['G2'])

        # G3 fails when RenjuNet val top-1 drop > 0.02
        self.assertEqual(pg.judge_gate('CANDIDATE', _eval_summary(h3_guard=0.50, p_guard=0.479))['failed'], ['G3'])

        # G4 fails on any E1 regression or unsound witness
        self.assertEqual(pg.judge_gate('CANDIDATE', _eval_summary(rescue_p=0.9, rescue_h3=1.0))['failed'], ['G4'])
        self.assertEqual(pg.judge_gate('CANDIDATE', _eval_summary(veto_p=0.9, veto_h3=1.0))['failed'], ['G4'])
        self.assertEqual(pg.judge_gate('CANDIDATE', _eval_summary(false_veto_p=0.05, false_veto_h3=0.0))['failed'], ['G4'])
        self.assertEqual(pg.judge_gate('CANDIDATE', _eval_summary(unsound_p=1))['failed'], ['G4'])

    def test_game_level_bootstrap_determinism(self):
        a = {f'c1:g{i}': (8 if i % 2 == 0 else 6, 10) for i in range(40)}
        b = {f'c1:g{i}': (7 if i % 2 == 0 else 5, 10) for i in range(40)}
        r1 = pg.game_level_diff_bootstrap(a, b, 1000, 20261264)
        r2 = pg.game_level_diff_bootstrap(a, b, 1000, 20261264)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1['diff'], 0.1, places=5)
        self.assertGreater(r1['ci95_low'], 0.0)

    def test_fixed_contract_loads_and_approval_invariance(self):
        c, _, eid = pg.load_contract(None, pg.ROOT)
        self.assertEqual(c['status'], 'fixed')
        self.assertEqual(eid, '1b025ba2eb097acb21105d8e6ee51c97b813d93560efa6ac70ced857d03c957c')
        self.assertEqual(c['approved'], {s: True for s in pg.STAGES})
        # Guard expects c['sources'] to be a list of {'path', 'sha256'} dicts
        self.assertIsInstance(c['sources'], list)
        self.assertEqual([r['path'] for r in c['sources']], list(pg.SOURCES))
        c2 = {**c, 'approved': {s: False for s in pg.STAGES}}
        self.assertEqual(pg.experiment_sha256(c2), eid)
        for st in pg.STAGES:
            _, _, eid_s = pg.load_contract(None, pg.ROOT, stage=st)
            self.assertEqual(eid_s, eid)
        draft_path = pg.ROOT / pg.D / 'policy-gate-contract.draft.json'
        for st in pg.STAGES:
            with self.assertRaisesRegex(ValueError, 'is not approved'):
                pg.load_contract(draft_path, pg.ROOT, stage=st)

    def test_guard_accepts_the_fixed_contract(self):
        # Regression (49d1120): a dict-shaped ``sources`` made h7r_p1.Guard fail before any stage could run.
        c, _, _ = pg.load_contract(None, pg.ROOT)
        saved = p1.git_state
        p1.git_state = lambda root: {'commit': 'test', 'dirty': False}
        try:
            guard = p1.Guard(pg.ROOT, pg.contract_path(None, pg.ROOT), c, [])
            self.assertEqual(sorted(guard.start['sources']), sorted(r['path'] for r in c['sources']))
            self.assertEqual(guard.check(), {'commit': 'test', 'dirty': False})
        finally:
            p1.git_state = saved

if __name__ == '__main__':
    unittest.main()
