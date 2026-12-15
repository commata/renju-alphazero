"""T-014 / fast8 8a skeleton: the reference server and proxies return exactly what the in-process callables return."""
from __future__ import annotations

import os
import random
import tempfile
import threading
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None

from renju import Game

AUTH = b'fast8-test'


def random_games(n: int, seed: int, max_plies: int = 40) -> list[Game]:
    rng = random.Random(seed)
    games = []
    for _ in range(n):
        game = Game()
        for _ in range(rng.randrange(0, max_plies)):
            legal = game.legal_moves()
            if not legal or game.done:
                break
            game.play(*rng.choice(legal))
        games.append(game)
    return games


def stand_ins(seed: int = 0):
    """A real ``RootPolicy`` and ``ValueLeaf`` (their own ``__call__``) over random-weight networks, no files."""
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_gate import d4_average
    from hybrid.h6_value_leaf import ValueLeaf
    from hybrid.h6_value_train import value_forward
    from model.network import PolicyValueNet

    torch.manual_seed(seed)
    pnet, vnet = PolicyValueNet().eval(), PolicyValueNet().eval()
    policy = RootPolicy.__new__(RootPolicy)
    policy.model, policy.device, policy.checkpoint, policy.meta = pnet, 'cpu', 'stand-in-policy', {}
    policy.calls, policy.seconds = 0, 0.0
    leaf = ValueLeaf.__new__(ValueLeaf)
    leaf.model, leaf.device, leaf.checkpoint, leaf.sha256, leaf.meta = vnet, 'cpu', 'stand-in-value', 'f' * 64, {}
    leaf._fn = d4_average(lambda planes: value_forward(vnet, planes), 'cpu')
    leaf._cache, leaf.calls, leaf.cache_hits, leaf.seconds = {}, 0, 0, 0.0
    return policy, leaf


class _ServerCase(unittest.TestCase):
    """A reference server over the stand-ins in a thread of this process."""

    def setUp(self):
        from infer.server import ReferenceBackend, start_thread_server

        self.tmp = tempfile.TemporaryDirectory()
        self.address = os.path.join(self.tmp.name, 'fast8.sock')
        self.policy, self.leaf = stand_ins()
        identity = {'models': {'value_checkpoint_sha256': 'f' * 64}, 'policy_checkpoint': 'stand-in-policy',
                    'value_checkpoint': 'stand-in-value', 'value_sha256': 'f' * 64}
        self.server, self.thread = start_thread_server(ReferenceBackend(self.policy, self.leaf, identity),
                                                       self.address, AUTH)

    def tearDown(self):
        self.server.stop()
        self.thread.join(5)
        self.tmp.cleanup()

    def channel(self, game_id):
        from infer.proxy import Channel

        return Channel(self.address, AUTH, game_id, timeout=30)

    def proxies(self, game_id, trace=None):
        from infer.proxy import PolicyProxy, ValueProxy

        ch = self.channel(game_id)
        return (PolicyProxy(ch, checkpoint='stand-in-policy', trace=trace),
                ValueProxy(ch, checkpoint='stand-in-value', sha256='f' * 64, trace=trace))


@unittest.skipIf(torch is None, 'requires torch')
class ReferenceServerTest(_ServerCase):

    def test_bit_exact_policy_and_value(self):
        pp, vp = self.proxies('g0')
        for game in random_games(25, seed=1):
            direct_p, proxy_p = self.policy(game), pp(game)
            self.assertEqual(list(direct_p.items()), list(proxy_p.items()))   # same moves, order, floats
            direct_v, proxy_v = self.leaf(game), vp(game)
            self.assertEqual(direct_v, proxy_v)
            self.assertIs(type(proxy_v), float)

    def test_value_cache_and_counters_follow_value_leaf(self):
        from hybrid import h6_value_leaf
        from infer import proxy

        self.assertEqual(proxy.CACHE_LIMIT, h6_value_leaf.CACHE_LIMIT)
        _, vp = self.proxies('g1')
        games = random_games(6, seed=2)
        for game in games + games[:3]:
            self.assertEqual(self.leaf(game), vp(game))
        self.assertEqual((vp.calls, vp.cache_hits), (self.leaf.calls, self.leaf.cache_hits))
        self.assertEqual(vp.requests, vp.calls - vp.cache_hits)

    def test_no_legal_move_sends_nothing(self):
        pp, _ = self.proxies('g2')
        game = Game()
        for move in [(7, 7), (0, 0), (7, 8), (0, 2), (7, 9), (0, 4), (7, 10), (0, 6), (7, 11)]:
            game.play(*move)
        self.assertTrue(game.done)
        self.assertEqual(pp(game), self.policy(game))
        self.assertEqual(pp.requests, 0)
        self.assertEqual(pp.channel.seq, 0)

    def test_threads_with_own_channels(self):
        games = random_games(12, seed=3)
        want = [(list(self.policy(g).items()), self.leaf(g)) for g in games]
        got, errors = {}, []

        def run(k):
            try:
                pp, vp = self.proxies(f't{k}')
                got[k] = [(list(pp(g).items()), vp(g)) for g in games]
            except Exception as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=run, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(errors, [])
        for k in range(4):
            self.assertEqual(got[k], want)

    def test_hello_and_server_errors(self):
        from infer.protocol import ServerError

        ch = self.channel('g3')
        self.assertEqual(ch.hello()['mode'], 'reference')
        with self.assertRaises(ServerError):
            ch.request('p', b'\x00' * 10)
        with self.assertRaises(ServerError):
            ch.request('x', b'\x00' * 1350)
        with self.assertRaises(ServerError):       # a policy request whose legal plane is empty
            ch.request('p', b'\x00' * 1350)


class FakeConn:
    def __init__(self, reply=None, ready=True):
        self.reply, self.ready, self.sent = reply, ready, []

    def send(self, message):
        self.sent.append(message)

    def poll(self, timeout):
        return self.ready

    def recv(self):
        return self.reply(self.sent[-1]) if callable(self.reply) else self.reply

    def close(self):
        pass


class ChannelFailureTest(unittest.TestCase):
    def test_timeout_mismatch_and_closed_connection_stop_the_run(self):
        from infer.proxy import Channel
        from infer.protocol import ServerLost

        with self.assertRaises(ServerLost):
            Channel(None, b'', 'g', connection=FakeConn(ready=False)).request('hello')
        with self.assertRaises(ServerLost):
            Channel(None, b'', 'g', connection=FakeConn(reply=(('g', 99), {}))).request('hello')

        def closed(_):
            raise EOFError

        with self.assertRaises(ServerLost):
            Channel(None, b'', 'g', connection=FakeConn(reply=closed)).request('hello')
        ch = Channel(None, b'', 'g', connection=FakeConn(reply=lambda m: (m[1], {'ok': 1})))
        self.assertEqual(ch.request('hello'), {'ok': 1})
        self.assertEqual(ch.request('hello'), {'ok': 1})
        self.assertEqual(ch.seq, 2)


class FactoryTest(unittest.TestCase):
    def test_build_runs_s400(self):
        from infer.factory import build

        agent = build(lambda game: {}, lambda game: 0.0, seed=7)
        base = getattr(agent, 'base', agent)
        self.assertEqual((base.simulations, base.tactical_simulations), (400, 800))

    def test_identity_checks(self):
        from infer.factory import MODEL_KEYS, check_identity

        expected = {k: c * 64 for k, c in zip(MODEL_KEYS, 'abcd')}
        good = {'mode': 'reference', 'device': 'cuda', 'models': dict(expected),
                'value_sha256': expected['value_checkpoint_sha256']}
        allowed = frozenset([expected['value_checkpoint_sha256']])
        self.assertEqual(check_identity(good, expected=expected, allowed=allowed, device='cuda'), expected)
        bad = [
            dict(good, mode='batched'),
            dict(good, device='cpu'),
            dict(good, value_sha256='e' * 64),
            dict(good, models=None),
            dict(good, models={k: v for k, v in expected.items() if k != 'policy_metadata_sha256'}),
            dict(good, models=dict(expected, policy_checkpoint_sha256='e' * 64)),
            dict(good, models=dict(expected, value_metadata_sha256='e' * 64)),
            {k: v for k, v in good.items() if k != 'device'},
        ]
        for identity in bad:
            with self.assertRaises(ValueError, msg=identity):
                check_identity(identity, expected=expected, allowed=allowed, device='cuda')
        with self.assertRaises(ValueError):          # the expected value model must itself be allowed
            check_identity(good, expected=expected, allowed=frozenset(['e' * 64]), device='cuda')
        with self.assertRaises(ValueError):          # expected must name all four hashes
            check_identity(good, expected={k: v for k, v in expected.items() if k != 'policy_metadata_sha256'},
                           allowed=allowed, device='cuda')


@unittest.skipIf(torch is None, 'requires torch')
class ProtocolTest(unittest.TestCase):
    def test_planes_round_trip_without_numpy(self):
        from infer.protocol import bytes_to_planes, planes_to_bytes
        from model.encoding import encode_game

        real = torch.Tensor.numpy

        def no_numpy(*_a, **_k):
            raise RuntimeError('Numpy is not available')

        torch.Tensor.numpy = no_numpy
        try:
            for game in random_games(10, seed=4):
                planes = encode_game(game)
                self.assertTrue(torch.equal(bytes_to_planes(planes_to_bytes(planes)), planes))
        finally:
            torch.Tensor.numpy = real

    def test_sender_refuses_values_other_than_0_1(self):
        from infer.protocol import planes_to_bytes
        from model.encoding import encode_game

        planes = encode_game(Game())
        for bad in (2.0, 0.5, -1.0):
            p = planes.clone()
            p[0, 0, 0] = bad
            with self.assertRaises(ValueError):
                planes_to_bytes(p)


@unittest.skipIf(torch is None, 'requires torch')
class AgentMoveTest(_ServerCase):
    """One S400 engine move on proxies equals the move on the in-process callables, with the same trace."""

    def test_same_move_and_trace(self):
        from infer.factory import build
        from infer.proxy import Traced

        game = random_games(1, seed=11, max_plies=1)[0]
        for move in [(7, 7), (6, 8), (8, 8), (6, 6), (6, 7)]:
            if not game.done and move in game.legal_moves():
                game.play(*move)
        ref_trace, proxy_trace = [], []
        ref = build(Traced(self.policy, 'p', ref_trace), Traced(self.leaf, 'v', ref_trace), seed=5)
        pp, vp = self.proxies('agent', trace=proxy_trace)
        fast = build(pp, vp, seed=5)
        from copy import deepcopy

        self.assertEqual(ref.select_move(deepcopy(game)), fast.select_move(deepcopy(game)))
        self.assertEqual(ref_trace, proxy_trace)
        self.assertGreater(len(proxy_trace), 0)


if __name__ == '__main__':
    unittest.main()
