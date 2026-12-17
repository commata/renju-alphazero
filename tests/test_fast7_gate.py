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
from unittest import mock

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

    def test_prior_closure(self):
        c = self.ev.prior_closure
        self.assertEqual(c('diff'), ())
        self.assertEqual(c('g0'), ('diff',))
        self.assertEqual(c('g0c'), ('diff', 'g0'))
        self.assertEqual(c('g1'), ('diff', 'g0', 'g0g', 'g0c'))
        self.assertEqual(c('g2'), ('diff', 'g0', 'g0g', 'g0c', 'g1'))

    def test_canonical_sha_is_json_order_free(self):
        a = self.ev.canonical_sha256({'b': (1, 2), 'a': {'y': 1, 'x': None}})
        b = self.ev.canonical_sha256(json.loads(json.dumps({'a': {'x': None, 'y': 1}, 'b': [1, 2]})))
        self.assertEqual(a, b)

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
        from rt30.fast7 import PARTS
        seeds = {s['index']: s for s in self.gate._ev().derived_seeds(indices)}
        games = []
        for i in indices:
            row = {'game_index': i, 'game_seed': seeds[i]['game_seed'], 'opening_seed': seeds[i]['opening_seed'],
                   'truncated': False, 'plies': [{'move': [7, 7]}, {'move': [7, 8]}], 'winner': 1, 'k': 'v'}
            games.append({'row': row, 'worker': {'w': 1}, 'pid': str(100 + i % 2), 'graph_replays': 0,
                          'fast7_counts': {p: {'native': 2, 'handled': 0} for p in PARTS},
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

    # --- Codex review of fa4e129 -----------------------------------------------------------------------------------

    def test_check_prior_verifies_the_whole_chain(self):
        """B1: G0-c reads diff and g0; g0 is checked against the diff record just read; the new record names g0."""
        import argparse

        ev = self.gate._ev()
        calls = []

        def fake_verify(name, record, root, hashes, prior_of):
            for earlier in ev.PRIOR[name]:
                if not (prior_of(earlier) or {}).get('sha256') == record['prior'][earlier]:
                    raise RuntimeError(f'{name}: {earlier} not linked')
            calls.append(name)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            paths, shas = {}, {}
            for name in ('diff', 'g0', 'g0g', 'g0c', 'g1'):
                body = {'name': name, 'prior': {e: shas[e] for e in ev.PRIOR[name]}}
                paths[name] = tmp / f'{name}.json'
                paths[name].write_bytes(json.dumps(body).encode())
                shas[name] = hashlib.sha256(paths[name].read_bytes()).hexdigest()
            parser = self.gate.parser()
            for gate, want in (('g0c', ['diff', 'g0']), ('g1', ['diff', 'g0', 'g0g', 'g0c']),
                               ('g2', ['diff', 'g0', 'g0g', 'g0c', 'g1'])):
                calls.clear()
                args = argparse.Namespace(**{f'{e}_record': paths[e] for e in ev.prior_closure(gate)},
                                          **{f'{e}_raw': tmp / 'raw' for e in ev.RAW_GATES})
                c = {'ident': {'runtime_hashes': {}}, 'inputs': []}
                with mock.patch.object(ev, 'verify_record', fake_verify), \
                        mock.patch.object(ev, 'verify_raw', lambda *a: None):
                    self.gate.check_prior(parser, args, c, gate)
                self.assertEqual(calls, want)
                self.assertEqual(set(c['prior']), set(ev.PRIOR[gate]))
                self.assertTrue(all(c['prior'][e]['sha256'] == shas[e] for e in ev.PRIOR[gate]))
            bad = argparse.Namespace(diff_record=paths['g0'], g0_record=paths['g0'])
            with mock.patch.object(ev, 'verify_record', fake_verify), self.assertRaises(SystemExit):
                self.gate.check_prior(parser, bad, {'ident': {'runtime_hashes': {}}, 'inputs': []}, 'g0c')

    def test_g2_game_one_check_two_agents(self):
        """B2: one runtime check at the start of a game, the two agents built without repeating it."""
        import h7c_selfplay

        gate = self.gate
        order = []

        def check():
            order.append('check')
            gate._W['checks'] += 1

        def build(seed):
            order.append('agent')
            gate._W['agents'] += 1
            return object()

        def play(task, make_agent):
            make_agent(1)
            make_agent(2)
            return {'game_index': 10}

        gate._W.clear()
        gate._W.update(agents=0, checks=0, identity={'w': 1})
        zero = {'fast7_counts': {}, 'graph_replays': 0}
        with mock.patch.object(gate, 'runtime_check', check), mock.patch.object(gate, 'build_s400', build), \
                mock.patch.object(h7c_selfplay, 'play_game', play), mock.patch.object(gate, 'snapshot', dict), \
                mock.patch.object(gate, 'since', lambda b: zero), mock.patch.object(gate, '_STARTED', 'fast7g'):
            g = gate._g2_game({})
        self.assertEqual((g['checks'], g['agents']), (1, 2))
        self.assertEqual(order, ['check', 'agent', 'agent'])

    def _g2_passes(self, checks=1, agents=2):
        passes = {}
        for mode in ('fast6', 'fast6g', 'fast7g'):
            games = self._paired(list(self.gate.G2_INDICES))
            for g in games:
                g['row']['game_seconds'] = 1.0
                for ply in g['row']['plies']:
                    ply.update(route='tree', seconds=0.1)
                g.update(checks=checks, agents=agents, graph_replays=3)
            passes[mode] = games
        return passes

    def test_g2_analyze_wants_one_check_and_two_agents(self):
        ident = {m: {'k': 'v'} for m in ('fast6', 'fast6g', 'fast7g')}
        workers = {m: {'w': 1} for m in ident}
        walls = {'fast6': 10.0, 'fast6g': 8.0, 'fast7g': 6.0}
        ok = self.gate.g2_analyze(self._g2_passes(), walls, ident, workers, 2)
        self.assertEqual(ok['verdict'], 'G2_PASS', ok['reasons'])
        self.assertAlmostEqual(ok['speedup'], 8.0 / 6.0)
        self.assertEqual(ok['passes']['fast7g']['runtime_checks']['agents_per_game'], 2)
        bad = self.gate.g2_analyze(self._g2_passes(checks=2), walls, ident, workers, 2)
        self.assertEqual(bad['verdict'], 'G2_FAIL')

    def _g0c_record(self):
        """A G0-c record body as cmd_g0c builds it, its workers the contract's (``expected_worker``)."""
        from analysis import tb_v3
        from rt30.fast7 import PARTS

        ev = self.gate._ev()
        idx = list(self.gate.G0C_INDICES)
        passes = {'fast6': self._paired(idx), 'fast7': self._paired(idx)}
        hashes = {'fast6': 'a' * 64, 'fast7': 'b' * 64}
        record = {'git_commit': 'c' * 40, 'tool_sha256': 'd' * 64, 'models': dict(tb_v3.MODELS),
                  'tree_core_build': {'loaded': 'e' * 64}, 'solver_core_build': {'loaded': 'f' * 64},
                  'worker_code': {'sources': {'x': '1' * 64}, 'vcf_core_file': '2' * 64}}
        with mock.patch.object(ev, '_git_blob_sha256', lambda *a: '3' * 64):
            workers = {m: ev.expected_worker(record, m, hashes, ROOT) for m in passes}
        for m in passes:
            for g in passes[m]:
                g['worker'] = workers[m]
        ident = {m: {'k': 'v'} for m in passes}
        out, reasons = self.gate.compare_passes(passes, ident, workers, idx)
        self.assertEqual(reasons, [])
        record.update(passes=out, identities=ident, worker_identities=workers,
                      fast7_counts={p: {'native': 20, 'handled': 0} for p in PARTS})
        return record, passes, hashes

    def _paired_check(self, record, hashes):
        ev = self.gate._ev()
        with mock.patch.object(ev, '_git_blob_sha256', lambda *a: '3' * 64):
            ev._paired('g0c', record, ev.G0C_PASSES, ev.G0C_GAMES, hashes, ROOT)

    def test_paired_rederives_equality_from_entries(self):
        """M3: the evidence compares the per-game SHA-256 itself, not the stored difference lists."""
        record, _, hashes = self._g0c_record()
        self._paired_check(record, hashes)
        for field in ('content_sha256', 'counters_sha256', 'worker_sha256'):
            bad = copy.deepcopy(record)
            bad['passes']['fast7']['games'][3][field] = '0' * 64
            with self.assertRaises(RuntimeError):
                self._paired_check(bad, hashes)
        bad = copy.deepcopy(record)
        del bad['passes']['fast6']['games'][0]
        with self.assertRaises(RuntimeError):
            self._paired_check(bad, hashes)
        bad = copy.deepcopy(record)
        bad['passes']['fast7']['games'][0]['identity_sha256'] = self.gate._ev().identity_sha256({'k': 'cpu'}, ['k'])
        with self.assertRaises(RuntimeError):
            self._paired_check(bad, hashes)

    def test_adoption_needs_real_raw_sha(self):
        ev = self.gate._ev()
        g2 = {'speed_verdict': 'SPEED_PASS', 'speedup': 1.3}
        base = {'format': ev.ADOPTION_FORMAT, 'g2_sha256': 'a' * 64, 'speed_verdict': 'SPEED_PASS', 'speedup': 1.3,
                'decision': 'adopt', 'decided_by': 'rule'}

        def run(raw_of_records, raw_verified):
            records = {'g2': {**g2, 'raw': {'sha256': raw_of_records}}, 'g0c': {'raw': {'sha256': raw_of_records}},
                       'g1': {'raw': {'sha256': raw_of_records}},
                       'adoption': {**base, 'raw_verified': raw_verified}}
            with mock.patch.object(ev, '_load', lambda root, name, rel: records[name]), \
                    mock.patch.object(ev, '_sha', lambda path: 'a' * 64):
                return ev.check_fast7g_adoption(ROOT)

        self.assertEqual(run('b' * 64, {g: 'b' * 64 for g in ev.RAW_GATES})['decided_by'], 'rule')
        with self.assertRaises(RuntimeError):
            run(None, {g: None for g in ev.RAW_GATES})
        with self.assertRaises(RuntimeError):
            run('b' * 64, {g: 'c' * 64 for g in ev.RAW_GATES})

    def test_worker_identity_is_rebuilt_from_the_contract(self):
        """M3 (re-review): a worker on another environment or binary fails, even with its identity in the record."""
        record, passes, hashes = self._g0c_record()
        for path, value in ((('environment',), {'device': 'cpu'}), (('solver_core_loaded',), '9' * 64),
                            (('loaded',), '9' * 64), (('fast7_mode',), 'shadow'), (('models',), {'p': 'x'})):
            bad = copy.deepcopy(record)
            bad['worker_identities']['fast7'][path[0]] = value
            for e in bad['passes']['fast7']['games']:   # the games agree with the forged identity
                e['worker_sha256'] = self.gate._ev().canonical_sha256(bad['worker_identities']['fast7'])
            with self.assertRaises(RuntimeError, msg=path):
                self._paired_check(bad, hashes)

    def test_verify_raw_rebuilds_entries(self):
        ev = self.gate._ev()
        record, passes, _ = self._g0c_record()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'g0c.jsonl.gz'
            record['raw'] = {'file': str(path), 'sha256': self.gate.write_raw(path, self.gate.raw_lines(passes))}
            record = json.loads(json.dumps(record))   # as the committed record reads
            ev.verify_raw('g0c', record, path)
            changed = copy.deepcopy(record)
            changed['passes']['fast7']['games'][0]['plies'] += 1
            with self.assertRaises(RuntimeError):
                ev.verify_raw('g0c', changed, path)
            moved = copy.deepcopy(passes)
            moved['fast7'][1]['row']['plies'][0]['move'] = [6, 6]
            other = Path(tmp) / 'other.jsonl.gz'
            sha = self.gate.write_raw(other, self.gate.raw_lines(moved))
            with self.assertRaises(RuntimeError):   # the record's entries are not those of the changed games
                ev.verify_raw('g0c', {**record, 'raw': {'sha256': sha}}, other)
            with self.assertRaises(RuntimeError):   # not the file the record names
                ev.verify_raw('g0c', record, other)
            with self.assertRaises(ValueError):
                ev.verify_raw('g0', record, path)
            # an identity field of one raw game differs (the content without identity is the same)
            forged = copy.deepcopy(passes)
            forged['fast7'][2]['row']['k'] = 'cpu'
            sha = self.gate.write_raw(Path(tmp) / 'forged.jsonl.gz', self.gate.raw_lines(forged))
            with self.assertRaises(RuntimeError):
                ev.verify_raw('g0c', {**record, 'raw': {'sha256': sha}}, Path(tmp) / 'forged.jsonl.gz')
            # M3 (re-review): the passes and games come from the contract, not from the file
            for lines in ([], self.gate.raw_lines(passes)[:-1],
                          self.gate.raw_lines(passes) + self.gate.raw_lines(passes)[:1],
                          self.gate.raw_lines({'fast6': passes['fast6']}),
                          self.gate.raw_lines({**passes, 'fast6g': passes['fast6']})):
                bad = Path(tmp) / 'bad.jsonl.gz'
                bad.unlink(missing_ok=True)
                sha = self.gate.write_raw(bad, lines)
                with self.assertRaises(RuntimeError):
                    ev.verify_raw('g0c', {**record, 'raw': {'sha256': sha}}, bad)
                empty_passes = {**record, 'raw': {'sha256': sha}, 'passes': {}}
                with self.assertRaises(RuntimeError):
                    ev.verify_raw('g2', empty_passes, bad)

    def test_verify_raw_g1_rejects_missing_and_duplicate_games(self):
        from analysis.tb_v3_fast6_evidence import G1_RUNS, g1_keys

        ev = self.gate._ev()
        from rt30.fast7 import PARTS

        results = {m: [{'key': k, 'run_sha256': sha, 'moves': 1, 'pid': '7', 'worker': {'pass': m},
                        'graph_replays': 5 if m == 'fast7g' else 0,
                        'fast7_counts': {p: {'native': 1, 'handled': 0} for p in PARTS},
                        'records': [{'ply': 1, 'route': 'book', 'played': [7, 7]}]}
                       for sha in sorted(G1_RUNS) for k in sorted(g1_keys(sha))] for m in ('fast6', 'fast7g')}
        rows = [{'key': a['key'], 'run_sha256': a['run_sha256'], 'moves': 1, 'fast6': ev.g1_entry(a),
                 'fast7g': ev.g1_entry(b)} for a, b in zip(results['fast6'], results['fast7g'])]
        with tempfile.TemporaryDirectory() as tmp:
            def check(lines):
                path = Path(tmp) / f'g1-{len(lines)}-{id(lines)}.jsonl.gz'
                sha = self.gate.write_raw(path, lines)
                ev.verify_raw('g1', {'raw': {'sha256': sha}, 'summary': {'rows': rows}}, path)

            good = [{'pass': m, **r} for m in results for r in results[m]]
            check(good)
            replays = copy.deepcopy(good)
            replays[-1]['graph_replays'] = 0          # a fast7g game: 0 replays in the raw file, 5 in the record
            counts = copy.deepcopy(good)
            counts[-1]['fast7_counts']['order']['native'] = 0
            for bad in ([], good[:-1], good[:-1] + good[:1], good + [{**good[0], 'pass': 'fast7'}], replays, counts):
                with self.assertRaises(RuntimeError):
                    check(bad)


if __name__ == '__main__':
    unittest.main()
