"""fast8 "lite" bench 6 (docs/h7r/v9/V9-FAST8-PLAN.md section 12; T-015). Run only on an idle desktop (AGENTS.md 2.2).

The lite step keeps every worker as it is today and changes only how the two network calls run inside it:
the value (already on CUDA, eager) is replayed from a CUDA Graph, and the policy (today on the CPU) runs on the GPU
from a CUDA Graph, followed by ``masked_softmax`` on the GPU. No server, no IPC, no game threads.

    equiv       on random positions: (1) the value through a CUDA Graph of ``ValueLeaf._fn`` against today's eager
                call, bit for bit (if every value is identical, the value half of lite keeps the same moves);
                (2) the policy on the GPU (eager and graph) against today's CPU policy: max difference, top-move
                changes, and whether GPU eager and GPU graph agree bit for bit; (3) single-process latency of the
                four paths.
    contention  P worker processes (default 1, 2, 4, 8) call the networks at the same time, as the 8 self-play
                workers do, first the way they do today (policy on the CPU, value eager on CUDA), then the lite way.
                Per-call latency (p50, p99) per kind and the total call rate, so that the lite gain can be checked
                under the GPU sharing of the real run. The policy:value call mix follows T-012 (about 39 : 61).

Settings follow production on purpose: torch flags are left at their defaults (the self-play workers set none),
``CUBLAS_WORKSPACE_CONFIG`` is not set, and models load as ``tb_v3_fast6_net`` loads them (``RootPolicy`` and
``ValueLeaf`` with ``threads=1``). A run on random weights or off CUDA is ``smoke`` evidence: on the CPU the "graph"
path is the eager path, so only the code is exercised. Any failed check or worker writes no file.

    python scripts/fast8_lite_bench.py equiv --policy P.pt --value V.pt --device cuda --out e.json
    python scripts/fast8_lite_bench.py contention --policy P.pt --value V.pt --device cuda --out c.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

POLICY_SHARE = 0.39   # T-012: 31,844 policy calls vs about 50,000 value forwards (tree route, 10 games)


class BenchError(RuntimeError):
    """The bench did not measure what it claims: no result is written."""


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flags(torch) -> dict:
    cudnn = torch.backends.cudnn
    return {'cudnn.benchmark': cudnn.benchmark, 'cudnn.deterministic': cudnn.deterministic,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'matmul.allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn.allow_tf32': cudnn.allow_tf32}


def environment(torch, device: str) -> dict:
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version.split()[0],
           'device': device, 'threads': torch.get_num_threads(), 'flags': flags(torch)}
    if device.startswith('cuda') and torch.cuda.is_available():
        env.update(device_name=torch.cuda.get_device_name(0), cudnn=torch.backends.cudnn.version())
    return env


def evidence(random_models: bool, device: str) -> str:
    return 'desktop' if (not random_models and device.startswith('cuda')) else 'smoke'


def positions(n: int, seed: int, max_plies: int = 60):
    """``n`` (planes [6,15,15] float32 CPU, legal mask [225] bool) from random games."""
    from model.encoding import encode_game
    from model.masking import legal_moves_to_mask
    from renju import Game

    rng = random.Random(seed)
    out = []
    while len(out) < n:
        game = Game()
        for _ in range(rng.randrange(1, max_plies)):
            legal = game.legal_moves()
            if game.done or not legal:
                break
            game.play(*rng.choice(legal))
        legal = game.legal_moves()
        if legal:
            mask = legal_moves_to_mask(legal)
            out.append((encode_game(game, mask), mask))
    return out


class Models:
    """Today's callables (``policy_cpu``, ``value_eager``) and the lite ones (``policy_gpu``, ``value_graph``), each
    taking one position's planes [6,15,15] (and the mask for the policy) and returning a CPU tensor."""

    def __init__(self, torch, *, policy=None, value=None, random_models=False, seed=8801, device='cuda'):
        from hybrid.h6_gate import d4_average
        from hybrid.h6_value_train import value_forward
        from model.config import BOARD_SIZE, INPUT_PLANE_NAMES

        self.torch, self.device = torch, device
        if random_models:
            from model.config import ModelConfig
            from model.network import PolicyValueNet

            torch.manual_seed(seed)
            pnet = PolicyValueNet(ModelConfig(channels=64, blocks=4)).eval()
            vnet = PolicyValueNet(ModelConfig(channels=64, blocks=4)).eval().to(device)
            self.value_fn = d4_average(lambda planes: value_forward(vnet, planes), device)
            self.record = {'random_models': True, 'seed': seed}
        else:
            from hybrid.h4_policy import RootPolicy
            from hybrid.h6_value_leaf import ValueLeaf

            rp = RootPolicy(policy, threads=1)                                   # as tb_v3_fast6_net.loaded()
            leaf = ValueLeaf(value, device=device, threads=1, expected_sha256=None)
            pnet, self.value_fn = rp.model, leaf._fn
            self.record = {'random_models': False, 'policy': str(policy), 'policy_sha256': sha256(policy),
                           'value': str(value), 'value_sha256': leaf.sha256}
        self.pnet_cpu = pnet
        self.pnet_gpu = copy.deepcopy(pnet).to(device).eval()
        shape = (1, len(INPUT_PLANE_NAMES), BOARD_SIZE, BOARD_SIZE)
        self.graphs = device.startswith('cuda')
        self.xv = torch.zeros(shape, dtype=torch.float32, device=device)
        self.xp = torch.zeros(shape, dtype=torch.float32, device=device)
        if self.graphs:
            self.gv, self.ov = self._capture(lambda: self.value_fn(self.xv))
            self.gp, self.op = self._capture(lambda: self.pnet_gpu.policy_head(self.pnet_gpu.trunk(self.xp)))

    def _capture(self, body):
        torch = self.torch
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            out = body()
        return graph, out

    # today ------------------------------------------------------------------------------------------------
    def value_eager(self, planes):
        """``ValueLeaf.__call__`` without the cache: one D4 request, eager."""
        with self.torch.inference_mode():
            return self.value_fn(planes.unsqueeze(0).to(self.device)).cpu()

    def policy_cpu(self, planes, mask):
        """``policy_probabilities``: trunk + policy head on the CPU, ``masked_softmax``."""
        from model.masking import masked_softmax

        with self.torch.inference_mode():
            logits = self.pnet_cpu.policy_head(self.pnet_cpu.trunk(planes.unsqueeze(0)))
            return masked_softmax(logits, mask.unsqueeze(0))[0]

    # lite -------------------------------------------------------------------------------------------------
    def value_graph(self, planes):
        if not self.graphs:
            return self.value_eager(planes)
        with self.torch.inference_mode():
            self.xv.copy_(planes.unsqueeze(0))
            self.gv.replay()
            return self.ov.cpu()

    def policy_gpu(self, planes, mask, graph=True):
        from model.masking import masked_softmax

        with self.torch.inference_mode():
            if graph and self.graphs:
                self.xp.copy_(planes.unsqueeze(0))
                self.gp.replay()
                logits = self.op
            else:
                logits = self.pnet_gpu.policy_head(self.pnet_gpu.trunk(planes.unsqueeze(0).to(self.device)))
            return masked_softmax(logits, mask.unsqueeze(0).to(self.device))[0].cpu()


def _bits_equal(torch, a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


def _lat(samples: list[float]) -> dict:
    s = sorted(samples)
    return {'n': len(s), 'p50_us': statistics.median(s) * 1e6, 'p99_us': s[int(0.99 * (len(s) - 1))] * 1e6,
            'mean_us': statistics.fmean(s) * 1e6}


def bench_equiv(args) -> dict:
    import torch

    if args.positions < 1 or args.calls < 1:
        raise SystemExit('--positions and --calls must be at least 1')
    torch.set_num_threads(1)
    m = Models(torch, policy=args.policy, value=args.value, random_models=args.random_models, device=args.device)
    pool = positions(args.positions, args.seed)
    v_same = v_run = p_gpu_same = argmax_changes = 0
    v_max = p_max = 0.0
    for planes, mask in pool:
        ve, vg = m.value_eager(planes), m.value_graph(planes)
        v_same += _bits_equal(torch, ve, vg)
        v_run += _bits_equal(torch, vg, m.value_graph(planes)) and _bits_equal(torch, ve, m.value_eager(planes))
        v_max = max(v_max, float((ve.double() - vg.double()).abs().max()))
        pc, pe, pg = m.policy_cpu(planes, mask), m.policy_gpu(planes, mask, graph=False), m.policy_gpu(planes, mask)
        p_gpu_same += _bits_equal(torch, pe, pg)
        p_max = max(p_max, float((pc.double() - pg.double()).abs().max()))
        argmax_changes += int(int(pc.argmax()) != int(pg.argmax()))
    n = len(pool)
    if n != args.positions:
        raise BenchError(f'compared {n} positions, wanted {args.positions}')
    latency = {}
    for name, call in (('policy_cpu_today', lambda p, k: m.policy_cpu(p, k)),
                       ('policy_gpu_lite', lambda p, k: m.policy_gpu(p, k)),
                       ('value_eager_today', lambda p, k: m.value_eager(p)),
                       ('value_graph_lite', lambda p, k: m.value_graph(p))):
        for i in range(10):
            call(*pool[i % n])
        samples = []
        for i in range(args.calls):
            planes, mask = pool[i % n]
            started = time.perf_counter()
            call(planes, mask)
            samples.append(time.perf_counter() - started)
        latency[name] = _lat(samples)
    return {'bench': 'lite-equiv', 'evidence': evidence(args.random_models, args.device), 'models': m.record,
            'graphs': m.graphs, 'positions': n, 'seed': args.seed,
            'value': {'graph_vs_eager_identical': v_same, 'compared': n, 'all_identical': v_same == n,
                      'run_to_run_identical': v_run, 'max_abs_diff': v_max},
            'policy': {'gpu_graph_vs_gpu_eager_identical': p_gpu_same, 'compared': n,
                       'max_abs_diff_vs_cpu': p_max, 'argmax_changes_vs_cpu': argmax_changes},
            'latency': latency, 'environment': environment(torch, args.device)}


def _worker(rank, conf, barrier, queue):
    """One self-play-like process: today's calls, then the lite calls, each phase started together."""
    try:
        import torch

        torch.set_num_threads(1)
        m = Models(torch, policy=conf['policy'], value=conf['value'], random_models=conf['random_models'],
                   device=conf['device'])
        pool = positions(32, conf['seed'] + rank)
        rng = random.Random(conf['seed'] * 100 + rank)
        kinds = ['p' if rng.random() < POLICY_SHARE else 'v' for _ in range(conf['calls'])]
        out = {}
        for phase, pcall, vcall in (('today', m.policy_cpu, m.value_eager), ('lite', m.policy_gpu, m.value_graph)):
            for i in range(10):
                planes, mask = pool[i % len(pool)]
                pcall(planes, mask)
                vcall(planes)
            barrier.wait(600)
            lat = {'p': [], 'v': []}
            started = time.perf_counter()
            for i, kind in enumerate(kinds):
                planes, mask = pool[i % len(pool)]
                t0 = time.perf_counter()
                if kind == 'p':
                    pcall(planes, mask)
                else:
                    vcall(planes)
                lat[kind].append(time.perf_counter() - t0)
            out[phase] = {'wall': time.perf_counter() - started, 'p': lat['p'], 'v': lat['v']}
        queue.put((rank, 'ok', out))
    except BaseException as exc:  # noqa: BLE001 - reported by the parent
        barrier.abort()
        queue.put((rank, 'error', repr(exc)))


def contention_round(procs: int, conf: dict) -> dict:
    import multiprocessing as mp
    import queue as queue_mod

    ctx = mp.get_context('spawn')
    barrier, queue = ctx.Barrier(procs), ctx.Queue()
    workers = [ctx.Process(target=_worker, args=(r, conf, barrier, queue), daemon=True) for r in range(procs)]
    for w in workers:
        w.start()
    results, errors = {}, []
    try:
        for _ in range(procs):
            try:
                rank, status, payload = queue.get(timeout=1800)
            except queue_mod.Empty:
                raise BenchError(f'procs={procs}: a worker did not report') from None
            (results.__setitem__(rank, payload) if status == 'ok' else errors.append(payload))
    finally:
        for w in workers:
            w.join(30)
            if w.is_alive():
                w.terminate()
    if errors:
        raise BenchError(f'procs={procs}: {len(errors)} worker(s) failed: {errors[0]}')
    if sorted(results) != list(range(procs)) or any(w.exitcode != 0 for w in workers):
        codes = [w.exitcode for w in workers]
        raise BenchError(f'procs={procs}: workers {sorted(results)} reported, exit codes {codes}')
    row = {'procs': procs}
    for phase in ('today', 'lite'):
        p = [x for r in results.values() for x in r[phase]['p']]
        v = [x for r in results.values() for x in r[phase]['v']]
        if len(p) + len(v) != procs * conf['calls'] or not p or not v:
            raise BenchError(f'procs={procs} {phase}: {len(p) + len(v)} calls timed, wanted {procs * conf["calls"]}')
        wall = max(r[phase]['wall'] for r in results.values())
        row[phase] = {'policy': _lat(p), 'value': _lat(v), 'calls_per_s': (len(p) + len(v)) / wall,
                      'mean_call_us': (sum(p) + sum(v)) / (len(p) + len(v)) * 1e6}
    row['lite_speedup_per_call'] = row['today']['mean_call_us'] / row['lite']['mean_call_us']
    return row


def bench_contention(args) -> dict:
    procs = [int(s) for s in args.procs.split(',')]
    if args.calls < 1 or not procs or min(procs) < 1:
        raise SystemExit('--procs and --calls must be positive')
    conf = {'policy': args.policy, 'value': args.value, 'random_models': args.random_models,
            'device': args.device, 'seed': args.seed, 'calls': args.calls}
    rows = [contention_round(p, conf) for p in procs]
    import torch

    return {'bench': 'lite-contention', 'evidence': evidence(args.random_models, args.device),
            'policy_share': POLICY_SHARE, 'calls_per_proc': args.calls, 'rows': rows,
            'models': {'policy_sha256': sha256(args.policy), 'value_sha256': sha256(args.value)}
            if not args.random_models else {'random_models': True},
            'environment': environment(torch, args.device)}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('equiv', 'contention'):
        s = sub.add_parser(name)
        s.add_argument('--policy')
        s.add_argument('--value')
        s.add_argument('--random-models', action='store_true')
        s.add_argument('--device', default='cuda')
        s.add_argument('--seed', type=int, default=8811)
        s.add_argument('--out', required=True)
    sub.choices['equiv'].add_argument('--positions', type=int, default=256)
    sub.choices['equiv'].add_argument('--calls', type=int, default=2000)
    sub.choices['contention'].add_argument('--procs', default='1,2,4,8')
    sub.choices['contention'].add_argument('--calls', type=int, default=3000, help='timed calls per process and phase')
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if not args.random_models and not (args.policy and args.value):
        raise SystemExit('give --policy and --value, or --random-models')
    report = {'equiv': bench_equiv, 'contention': bench_contention}[args.cmd](args)
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    if args.cmd == 'equiv':
        summary = {k: report[k] for k in ('value', 'policy')}
        summary['latency_p50_us'] = {k: round(v['p50_us']) for k, v in report['latency'].items()}
    else:
        summary = [{'procs': r['procs'], 'today_us': round(r['today']['mean_call_us']),
                    'lite_us': round(r['lite']['mean_call_us']), 'speedup': round(r['lite_speedup_per_call'], 2)}
                   for r in report['rows']]
    print(json.dumps({'bench': report['bench'], 'evidence': report['evidence'], 'summary': summary}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
