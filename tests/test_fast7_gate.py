"""CPU unit tests of V9-FAST7-1 step 2: the runtime modules' identity and checks, the evidence rules and the gate
tool's verdict functions. CUDA, the models and the desktop gates themselves are not exercised here."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:
    import torch
except ImportError:  # the torch-free CI job
    torch = None


def _built() -> bool:
    try:
        from rt30.solvercore import build
        return build.stale() is None
    except Exception:  # noqa: BLE001
        return False


@unittest.skipIf(torch is None, 'requires torch')
class EvidenceRules(unittest.TestCase):
    def setUp(self):
        from analysis import tb_v3_fast7_evidence as ev
        self.ev = ev

    def test_speed_verdict_thresholds(self):
        v = self.ev.speed_verdict
        self.assertEqual(v(1.15), 'SPEED_PASS')
        self.assertEqual(v(1.1499), 'SPEED_MARGINAL')
        self.assertEqual(v(1.05), 'SPEED_MARGINAL')
        self.assertEqual(v(1.0499), 'SPEED_LOW')
        for bad in (0, -1, float('nan'), float('inf'), None, 'x'):
            with self.assertRaises(ValueError):
                v(bad)

    def test_seeds_are_the_benchmark_formula(self):
        from run_mcts_v8_benchmark import derive_seed
        for d in self.ev.derived_seeds(range(88, 92)):
            self.assertEqual(d['game_seed'], derive_seed(8800, 'h7c', 1, d['index']))
            self.assertEqual(d['opening_seed'], derive_seed(8800, 'h7c-opening', 1, d['index']))

    def test_prior_chain(self):
        self.assertEqual(self.ev.PRIOR['diff'], ())
        self.assertEqual(set(self.ev.PRIOR['g1']), {'g0g', 'g0c'})
        self.assertEqual(tuple(self.ev.PRIOR['g2']), ('g1',))
        for name, before in self.ev.PRIOR.items():
            for b in before:
                self.assertIn(b, self.ev.GATES)
                self.assertLess(self.ev.GATES.index(b), self.ev.GATES.index(name))

    def test_unknown_gate_and_missing_records(self):
        with self.assertRaises(ValueError):
            self.ev.verify_record('g9', {}, ROOT, {}, lambda e: None)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                self.ev.check_fast7_evidence(Path(d))
            with self.assertRaises(RuntimeError):
                self.ev.check_fast7g_evidence(Path(d))
            with self.assertRaises(RuntimeError):
                self.ev.check_fast7g_adoption(Path(d))

    def test_parts_ok(self):
        from rt30.fast7 import PARTS
        good = {p: {'native': 3, 'handled': 0} for p in PARTS}
        self.assertTrue(self.ev._parts_ok(good))
        zero = copy.deepcopy(good)
        zero['mask']['native'] = 0
        self.assertFalse(self.ev._parts_ok(zero))
        self.assertTrue(self.ev._parts_ok(zero, need_native=False))
        missing = dict(good)
        del missing['order']
        self.assertFalse(self.ev._parts_ok(missing))


@unittest.skipIf(torch is None or not _built(), 'requires torch and the built solver core')
class RuntimeModules(unittest.TestCase):
    def test_sources_match_checkout(self):
        from analysis import tb_v3_fast7, tb_v3_fast7g
        for table in (tb_v3_fast7.FAST7_SOURCES, tb_v3_fast7g.FAST7G_SOURCES):
            for rel, sha in table.items():
                self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), sha, rel)

    def test_hashes_differ_by_runtime_and_mode(self):
        from analysis import tb_v3_fast7_evidence as ev
        h = ev.runtime_hashes()
        self.assertEqual(set(h), {'fast6', 'fast6g', 'fast7', 'fast7_shadow', 'fast7g', 'fast7g_shadow'})
        self.assertEqual(len(set(h.values())), len(h))
        self.assertTrue(all(len(v) == 64 for v in h.values()))

    def test_bad_mode(self):
        from analysis import tb_v3_fast7
        with self.assertRaises(ValueError):
            tb_v3_fast7.runtime_hash('cpu', 'off')


@unittest.skipIf(torch is None or not _built(), 'requires torch and the built solver core')
class GateTool(unittest.TestCase):
    def setUp(self):
        import fast7_gate as gate
        self.gate = gate

    def test_parser(self):
        p = self.gate.parser()
        for cmd in ('diff', 'g0', 'g0g', 'g0c', 'g1', 'g2', 'verify'):
            self.assertIn(cmd, p.format_help())

    def test_edges_all_ok(self):
        edges = self.gate._edges()
        self.assertTrue(edges)
        self.assertTrue(all(v == 'ok' for v in edges.values()), edges)

    def test_differ_finds_a_mismatch_and_a_board_change(self):
        from renju import Game
        d = self.gate.Differ()
        g = Game()
        g.play(7, 7)
        d.position(g, 'start')
        self.assertTrue(all(c['mismatches'] == 0 for c in d.parts.values()), d.parts)
        d.compare('order', g.board, lambda: [(1, 1)], lambda: [(1, 2)], 'forced')
        self.assertEqual(d.parts['order']['mismatches'], 1)
        d.compare('order', g.board, lambda: 1, lambda: 1.0, 'type')
        self.assertEqual(d.parts['order']['mismatches'], 2)
        d.compare('order', g.board, lambda: (_ for _ in ()).throw(ValueError('a')),
                  lambda: (_ for _ in ()).throw(ValueError('a')), 'same error')
        self.assertEqual(d.parts['order']['mismatches'], 2)
        board = [[0] * 15 for _ in range(15)]

        def mutate():
            board[0][0] = 1
            return 0
        d.compare('board_key', board, mutate, lambda: 0, 'mutates')
        self.assertEqual(d.parts['board_key']['board_changed'], 1)

    def _raw(self, d: Path, rows) -> tuple[Path, str]:
        data = gzip.compress('\n'.join(json.dumps(r) for r in rows).encode('utf-8'))
        path = d / 'g2.jsonl.gz'
        path.write_bytes(data)
        return path, hashlib.sha256(data).hexdigest()

    def test_diff_games_reads_and_checks_raw(self):
        seeds = {s['index']: s for s in self.gate._ev().derived_seeds(range(5, 25))}
        rows = []
        for i in range(5, 25):
            for _ in range(2):  # two passes of the same game
                rows.append({'game_index': i, 'game_seed': seeds[i]['game_seed'],
                             'opening_seed': seeds[i]['opening_seed'], 'moves': [[7, 7], [i % 15, 0]]})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            path, sha = self._raw(tmp, rows)
            games = self.gate._diff_games(path, sha)
            self.assertEqual(len(games), 10)
            self.assertEqual(games[0], [[7, 7], [10, 0]])
            with self.assertRaises(ValueError):
                self.gate._diff_games(path, '0' * 64)
            bad = copy.deepcopy(rows)
            bad[11]['game_seed'] += 1  # game 10, second pass
            with self.assertRaises(ValueError):
                self.gate._diff_games(*self._raw(tmp, bad))
            bad = copy.deepcopy(rows)
            bad[12]['moves'] = [[7, 7]]  # game 11 passes disagree
            with self.assertRaises(ValueError):
                self.gate._diff_games(*self._raw(tmp, bad))
            short = [r for r in rows if r['game_index'] != 19]
            with self.assertRaises(ValueError):
                self.gate._diff_games(*self._raw(tmp, short))

    def _shadow_rows(self, graph: bool):
        from rt30.fast7 import PARTS
        rows = []
        for i in self.gate.G0_INDICES:
            r = {'game_index': i, 'truncated': False, 'plies': 40, 'worker': {'w': 1}, 'pid': 100 + i % 2,
                 'shadow': {p: {'compared': 5, 'mismatched': 0} for p in PARTS},
                 'fast7_counts': {p: {'native': 5, 'handled': 0} for p in PARTS}}
            if graph:
                r['graph'] = {'calls': 30, 'cache_hits': 10, 'shadow_comparisons': 20, 'graph_replays': 20,
                              'shadow_mismatches': 0, 'shadow_invalid': 0}
            rows.append(r)
        return rows

    def test_shadow_verdict(self):
        for name in ('g0', 'g0g'):
            rows = self._shadow_rows(name == 'g0g')
            self.assertEqual(self.gate.shadow_verdict(name, rows, {'w': 1})['verdict'], 'G0_PASS')
            bad = copy.deepcopy(rows)
            bad[3]['shadow']['patterns']['mismatched'] = 1
            self.assertEqual(self.gate.shadow_verdict(name, bad, {'w': 1})['verdict'], 'G0_FAIL')
            self.assertEqual(self.gate.shadow_verdict(name, rows[:-1], {'w': 1})['verdict'], 'G0_FAIL')
            self.assertEqual(self.gate.shadow_verdict(name, rows, {'w': 2})['verdict'], 'G0_FAIL')
            none = copy.deepcopy(rows)
            for r in none:
                r['fast7_counts']['mask']['native'] = 0
            self.assertEqual(self.gate.shadow_verdict(name, none, {'w': 1})['verdict'], 'G0_FAIL')
        rows = self._shadow_rows(True)
        rows[0]['graph']['graph_replays'] = 19
        self.assertEqual(self.gate.shadow_verdict('g0g', rows, {'w': 1})['verdict'], 'G0_FAIL')

    def _paired(self, indices):
        seeds = {s['index']: s for s in self.gate._ev().derived_seeds(indices)}
        games = []
        for i in indices:
            row = {'game_index': i, 'game_seed': seeds[i]['game_seed'], 'opening_seed': seeds[i]['opening_seed'],
                   'truncated': False, 'plies': [{'move': [7, 7]}, {'move': [7, 8]}], 'winner': 1, 'k': 'v'}
            games.append({'row': row, 'worker': {'w': 1},
                          'counters': [{'nn_calls': 3, 'prior_fallbacks': 0}, {'nn_calls': 4, 'prior_fallbacks': 0}]})
        return games

    def test_compare_passes(self):
        idx = list(self.gate.G0C_INDICES)
        base = self._paired(idx)
        passes = {'fast6': base, 'fast7': copy.deepcopy(base)}
        ident = {'fast6': {'k': 'v'}, 'fast7': {'k': 'v'}}
        workers = {'fast6': {'w': 1}, 'fast7': {'w': 1}}
        _, reasons = self.gate.compare_passes(passes, ident, workers, idx)
        self.assertEqual(reasons, [])
        moved = copy.deepcopy(passes)
        moved['fast7'][2]['row']['plies'][1]['move'] = [6, 6]
        _, reasons = self.gate.compare_passes(moved, ident, workers, idx)
        self.assertTrue(any('differ from fast6' in r for r in reasons), reasons)
        counted = copy.deepcopy(passes)
        counted['fast7'][4]['counters'][0]['nn_calls'] = 5
        _, reasons = self.gate.compare_passes(counted, ident, workers, idx)
        self.assertTrue(reasons)
        seeded = copy.deepcopy(passes)
        seeded['fast7'][0]['row']['game_seed'] += 1
        _, reasons = self.gate.compare_passes(seeded, ident, workers, idx)
        self.assertTrue(any('seed_mismatch' in r for r in reasons), reasons)
        _, reasons = self.gate.compare_passes({'fast6': base, 'fast7': base[:-1]}, ident, workers, idx)
        self.assertTrue(any('complete' in r for r in reasons), reasons)


if __name__ == '__main__':
    unittest.main()
