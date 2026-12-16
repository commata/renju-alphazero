"""fast8 pre-benchmarks (docs/h7r/v9/V9-FAST8-PLAN.md section 7; T-014). Run only on an idle desktop (AGENTS.md 2.2).

    slot        bench 4: fixed-batch determinism of the final outputs. Gate 1 run-to-run, gate 2 independence from
                the other rows, gate 3 slot position, for the policy (trunk + policy head, then ``masked_softmax``
                on the real row only) and the D4 value (8 rows per request, mean), each through the eager path and,
                with ``--graphs``, through the CUDA Graph path too. Every gate records how many comparisons it made
                and fails when it made fewer than required. Plan 3.6: path A needs every gate of every checked path.
    throughput  bench 1: by batch size, eager vs CUDA Graphs, two levels: ``forward`` (trunk + head only) and
                ``request`` (what the server does per batch: policy rows plus ``masked_softmax`` per row; value
                requests with D4 expansion and mean). Real models, or random 64ch 4-block / 128ch 10-block.
    ipc         bench 2: round trip of a 1350-byte request through ``infer.server`` with K concurrent game threads
                (echo backend: transport only), with the server as a thread of this process and as a separate
                process. Any failed request or thread fails the bench: no partial numbers are written.

Evidence level: a run on random weights or off CUDA is ``smoke`` (``evidence``); only real models on CUDA give
``desktop`` evidence, the only kind the plan's path-A decision may use. Every sub-command writes one JSON (``--out``)
with the settings (torch, CUDA, cuDNN, device name, deterministic flags) next to the numbers. Models load by path as
LEARN-SCALE-1 loads them (``RootPolicy``, ``ValueLeaf`` with ``expected_sha256=None``); their SHA-256 are recorded.

    PYTHONPATH=src python scripts/fast8_bench.py slot --policy P.pt --value V.pt --device cuda --graphs --out s.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import statistics
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # before the first CUDA call (plan 3.4)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

AUTH = b'fast8-bench'


class BenchError(RuntimeError):
    """The bench did not measure what it claims (too few comparisons, a failed thread): no result is written."""


def deterministic(torch) -> dict:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {'use_deterministic_algorithms': True, 'cudnn.deterministic': True, 'cudnn.benchmark': False,
            'allow_tf32': False, 'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


def environment(torch, device: str) -> dict:
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version.split()[0],
           'device': device, 'threads': torch.get_num_threads()}
    if device.startswith('cuda') and torch.cuda.is_available():
        env.update(device_name=torch.cuda.get_device_name(0), cudnn=torch.backends.cudnn.version(),
                   capability=list(torch.cuda.get_device_capability(0)))
    return env


def evidence(args) -> str:
    return 'desktop' if (not args.random_models and args.device.startswith('cuda')) else 'smoke'


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_models(args, torch):
    """(policy net, value net, record): eval-mode ``PolicyValueNet`` on ``args.device``."""
    from model.network import PolicyValueNet

    if args.random_models:
        from model.config import ModelConfig

        torch.manual_seed(args.seed)
        cfg = ModelConfig(channels=args.channels, blocks=args.blocks)
        pnet, vnet = PolicyValueNet(cfg).eval(), PolicyValueNet(cfg).eval()
        record = {'random_models': True, 'channels': args.channels, 'blocks': args.blocks, 'seed': args.seed}
        return pnet.to(args.device), vnet.to(args.device), record
    from hybrid.h4_policy import RootPolicy
    from hybrid.h6_value_leaf import ValueLeaf

    policy = RootPolicy(args.policy, threads=None)
    leaf = ValueLeaf(args.value, device='cpu', threads=None, expected_sha256=None)
    record = {'random_models': False, 'policy': str(args.policy), 'policy_sha256': sha256(args.policy),
              'value': str(args.value), 'value_sha256': leaf.sha256}
    return policy.model.to(args.device).eval(), leaf.model.to(args.device).eval(), record


def positions(n: int, seed: int, max_plies: int = 60):
    """``n`` encoded positions (planes [6,15,15] float32 on the CPU, legal mask [225] bool) from random games."""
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


# --- the two batch functions the server would run, eager or captured -----------------------------------------

def policy_fn(net):
    def fn(x):
        return net.policy_head(net.trunk(x))
    return fn


def value_fn(torch, net, device):
    """D4 value of [R,6,15,15] requests: 8 rows each, ``h6_gate.d4_average``'s expansion and mean."""
    from hybrid.h3_train import d4_tables
    from hybrid.h6_value_train import augment_planes, value_forward

    _, src = d4_tables(device)

    def fn(x):
        r = x.shape[0]
        moved = augment_planes(x.repeat_interleave(8, dim=0), torch.arange(8, device=device).repeat(r), src)
        return value_forward(net, moved).reshape(r, 8).mean(1)
    return fn


class Runner:
    """Fixed-batch runner: ``eager`` calls ``fn`` each time; ``graph`` replays one CUDA Graph captured on a static
    input of ``size`` rows. ``run(x_cpu)`` copies the input in and the output out (a new CPU tensor, the same copy
    for both modes); ``load`` + ``compute`` time the network alone on a device-resident input."""

    def __init__(self, torch, fn, size: int, device: str, mode: str):
        from model.config import BOARD_SIZE, INPUT_PLANE_NAMES

        self.torch, self.fn, self.mode, self.device = torch, fn, mode, device
        self.x = torch.zeros((size, len(INPUT_PLANE_NAMES), BOARD_SIZE, BOARD_SIZE), dtype=torch.float32,
                             device=device)
        if mode == 'graph':
            if not device.startswith('cuda'):
                raise ValueError('CUDA Graphs need a CUDA device')
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.inference_mode(), torch.cuda.stream(stream):
                for _ in range(3):
                    fn(self.x)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self.graph):
                self.out = fn(self.x)
        elif mode != 'eager':
            raise ValueError(mode)

    def load(self, x_cpu) -> None:
        with self.torch.inference_mode():
            self.x.copy_(x_cpu)

    def compute(self):
        """The network on the resident input; the output stays on the device (graph: the static buffer)."""
        with self.torch.inference_mode():
            if self.mode == 'graph':
                self.graph.replay()
                return self.out
            return self.fn(self.x)

    def run(self, x_cpu):
        self.load(x_cpu)
        out = self.compute()
        # One device-to-host copy in both modes. On a CPU device (eager only) ``.cpu()`` is a no-op and ``fn``
        # already returned a fresh tensor; a graph never runs on the CPU.
        return out.cpu() if out.device.type != 'cpu' else out.clone()


def stack(torch, rows):
    """List of planes (or None for a zero row) -> [B,6,15,15] CPU tensor."""
    from model.config import BOARD_SIZE, INPUT_PLANE_NAMES

    x = torch.zeros((len(rows), len(INPUT_PLANE_NAMES), BOARD_SIZE, BOARD_SIZE), dtype=torch.float32)
    for i, planes in enumerate(rows):
        if planes is not None:
            x[i] = planes
    return x


def masked_row(logits_row, mask):
    """The real row only, as ``policy_probabilities`` applies it (CPU, [1,225])."""
    from model.masking import masked_softmax

    return masked_softmax(logits_row.unsqueeze(0), mask.unsqueeze(0))[0]


def max_diff(a, b) -> float:
    return float((a.double() - b.double()).abs().max())


# --- bench 4 -------------------------------------------------------------------------------------------------

def check_slot_args(args) -> None:
    for name in ('positions', 'trials'):
        if getattr(args, name) < 1:
            raise SystemExit(f'--{name} must be at least 1')
    for name in ('batch', 'value_batch'):
        if getattr(args, name) < 2:
            raise SystemExit(f'--{name.replace("_", "-")} must be at least 2 (a slot test needs other rows)')
    if args.graphs and not args.device.startswith('cuda'):
        raise SystemExit('--graphs needs --device cuda')


def bench_slot(args) -> dict:
    import torch

    check_slot_args(args)
    flags = deterministic(torch)
    pnet, vnet, models = load_models(args, torch)
    pool = positions(args.positions + max(args.batch, args.value_batch), args.seed)
    targets, others = pool[:args.positions], pool[args.positions:]
    rng = random.Random(args.seed + 1)
    pnet_cpu = copy.deepcopy(pnet).cpu()                          # today's policy: CPU, batch 1
    reference_value = Runner(torch, value_fn(torch, vnet, args.device), 1, args.device, 'eager')   # today: D4 B=8
    modes = ['eager'] + (['graph'] if args.graphs else [])

    def filler(size):
        return [rng.choice(others)[0] for _ in range(size)]

    result = {}
    for kind, size in (('policy', args.batch), ('value', args.value_batch)):
        fn = policy_fn(pnet) if kind == 'policy' else value_fn(torch, vnet, args.device)
        required = {'run_to_run': args.positions, 'other_rows': args.positions * args.trials,
                    'slot_position': args.positions * size}
        for mode in modes:
            runner = Runner(torch, fn, size, args.device, mode)
            gates = {k: True for k in required}
            count = {k: 0 for k in required}
            worst = {k: 0.0 for k in required}
            vs_reference, argmax_changes = 0.0, 0
            for planes, mask in targets:
                def out(rows, slot, _mask=mask, _kind=kind, _runner=runner):
                    y = _runner.run(stack(torch, rows))
                    return masked_row(y[slot], _mask) if _kind == 'policy' else y[slot:slot + 1]

                base_rows = [planes] + [None] * (size - 1)
                first = out(base_rows, 0)
                checks = [('run_to_run', out(base_rows, 0))]
                checks += [('other_rows', out([planes] + filler(size - 1), 0)) for _ in range(args.trials)]
                for slot in range(size):
                    rows = filler(size)
                    rows[slot] = planes
                    checks.append(('slot_position', out(rows, slot)))
                for gate, got in checks:
                    count[gate] += 1
                    if not torch.equal(got, first):
                        gates[gate] = False
                        worst[gate] = max(worst[gate], max_diff(got, first))
                if kind == 'policy':
                    with torch.inference_mode():
                        reference = masked_row(policy_fn(pnet_cpu)(stack(torch, [planes]))[0], mask)
                    argmax_changes += int(int(first.argmax()) != int(reference.argmax()))
                else:
                    reference = reference_value.run(stack(torch, [planes]))
                vs_reference = max(vs_reference, max_diff(first, reference))
            short = {k: (count[k], required[k]) for k in required if count[k] < required[k]}
            if short:
                raise BenchError(f'{kind}/{mode}: too few comparisons {short}')
            entry = {'batch_rows': size * (8 if kind == 'value' else 1), 'requests_per_batch': size,
                     'gates': gates, 'comparisons': count, 'max_abs_diff': worst, 'path_a': all(gates.values()),
                     'max_abs_diff_vs_reference': vs_reference}
            if kind == 'policy':
                entry['argmax_changes_vs_reference'] = argmax_changes
            result[f'{kind}/{mode}'] = entry
    return {'bench': 'slot', 'evidence': evidence(args), 'flags': flags, 'models': models,
            'positions': args.positions, 'trials': args.trials, 'seed': args.seed, 'modes': modes,
            'result': result, 'path_a': all(r['path_a'] for r in result.values())}


# --- bench 1 -------------------------------------------------------------------------------------------------

def timed(torch, step, iters: int, device: str) -> float:
    sync = torch.cuda.synchronize if device.startswith('cuda') else (lambda: None)
    for _ in range(3):
        step()
    sync()
    started = time.perf_counter()
    for _ in range(iters):
        step()
    sync()
    return (time.perf_counter() - started) / iters


def bench_throughput(args) -> dict:
    import torch

    if args.iters < 1:
        raise SystemExit('--iters must be at least 1')
    sizes = [int(s) for s in args.sizes.split(',')]
    if not sizes or min(sizes) < 1:
        raise SystemExit('--sizes must be positive integers')
    flags = deterministic(torch)
    pnet, vnet, models = load_models(args, torch)
    modes = ['eager'] + (['graph'] if args.device.startswith('cuda') else [])
    pool = positions(max(sizes), args.seed)
    rows_out = []
    for size in sizes:
        x = stack(torch, [p for p, _ in pool[:size]])
        masks = [m for _, m in pool[:size]]
        if args.device.startswith('cuda'):
            x = x.pin_memory()
        for mode in modes:
            # trunk + head on `size` network rows: 'compute' = network alone on a resident input,
            # 'forward_transfer' = host-to-device copy + network + device-to-host copy
            for head, net in (('policy', pnet), ('value', vnet)):
                body = policy_fn(net) if head == 'policy' else (lambda t, _n=net: _n.value_head(_n.trunk(t)))
                runner = Runner(torch, body, size, args.device, mode)
                runner.load(x)
                for level, step in (('compute', runner.compute), ('forward_transfer', lambda _r=runner: _r.run(x))):
                    seconds = timed(torch, step, args.iters, args.device)
                    rows_out.append({'level': level, 'head': head, 'mode': mode, 'batch_rows': size,
                                     'ms_per_batch': seconds * 1e3, 'rows_per_s': size / seconds})
            # request: the server's work for `size` policy requests / `size` value requests (8 rows each)
            prunner = Runner(torch, policy_fn(pnet), size, args.device, mode)

            def policy_request(_r=prunner):
                logits = _r.run(x)
                return [masked_row(logits[i], masks[i]) for i in range(size)]

            seconds = timed(torch, policy_request, args.iters, args.device)
            rows_out.append({'level': 'request', 'head': 'policy', 'mode': mode, 'requests': size,
                             'batch_rows': size, 'ms_per_batch': seconds * 1e3, 'requests_per_s': size / seconds})
            vrunner = Runner(torch, value_fn(torch, vnet, args.device), size, args.device, mode)
            seconds = timed(torch, lambda _r=vrunner: _r.run(x), args.iters, args.device)
            rows_out.append({'level': 'request', 'head': 'value', 'mode': mode, 'requests': size,
                             'batch_rows': size * 8, 'ms_per_batch': seconds * 1e3,
                             'requests_per_s': size / seconds})
    return {'bench': 'throughput', 'evidence': evidence(args), 'flags': flags, 'models': models,
            'iters': args.iters, 'rows': rows_out}


# --- bench 2 -------------------------------------------------------------------------------------------------

def _wait_for_socket(path: str, proc=None, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not os.path.exists(path):
        if proc is not None and not proc.is_alive():
            raise BenchError(f'the server process exited with {proc.exitcode}')
        if time.monotonic() > deadline:
            raise BenchError('the server did not start')
        time.sleep(0.01)


def ipc_round(k: int, requests: int, server: str) -> dict:
    """One configuration: ``k`` game threads, ``requests`` each; the server as a thread or a separate process."""
    import multiprocessing as mp
    import tempfile

    from infer.protocol import PLANES_BYTES
    from infer.proxy import Channel
    from infer.server import EchoBackend, echo_server_main, start_thread_server

    payload = bytes(PLANES_BYTES)
    # Every thread connects and sends one warm-up request of each kind (the server process imports and builds its
    # backend lazily), then all wait at the barrier: the timed part starts only when every connection is ready.
    ready = threading.Barrier(k + 1)
    samples: list[float] = []
    errors: list[BaseException] = []
    lock = threading.Lock()
    with tempfile.TemporaryDirectory() as tmp:
        address = os.path.join(tmp, 'bench.sock')
        proc = srv = sthread = None
        if server == 'process':
            proc = mp.get_context('spawn').Process(target=echo_server_main, args=(address, AUTH), daemon=True)
            proc.start()
            _wait_for_socket(address, proc)
        else:
            srv, sthread = start_thread_server(EchoBackend(), address, AUTH)

        def game(g):
            ch = None
            try:
                ch = Channel(address, AUTH, f'g{g}', timeout=60)
                ch.request('p', payload)
                ch.request('v', payload)
                ready.wait(600)
                mine = []
                for i in range(requests):
                    started = time.perf_counter()
                    ch.request('v' if i % 2 else 'p', payload)
                    mine.append(time.perf_counter() - started)
                with lock:
                    samples.extend(mine)
            except BaseException as exc:  # noqa: BLE001 - reported by the main thread
                ready.abort()
                with lock:
                    errors.append(exc)
            finally:
                if ch is not None:
                    ch.close()

        threads = [threading.Thread(target=game, args=(g,), daemon=True) for g in range(k)]
        init_started = time.perf_counter()
        init = wall = None
        try:
            for t in threads:
                t.start()
            try:
                ready.wait(600)
                started = time.perf_counter()
                init = started - init_started
            except threading.BrokenBarrierError:
                pass  # a thread failed before the timed part; its error is reported below
            for t in threads:
                t.join(600)
            if init is not None:
                wall = time.perf_counter() - started
        finally:
            if srv is not None:
                srv.stop()
                sthread.join(10)
            if proc is not None:
                proc.terminate()
                proc.join(10)
        if any(t.is_alive() for t in threads):
            raise BenchError(f'{server} k={k}: a game thread did not finish')
        if sthread is not None and sthread.is_alive():
            raise BenchError(f'{server} k={k}: the server thread did not stop')
        if proc is not None and proc.is_alive():
            raise BenchError(f'{server} k={k}: the server process did not stop')
    if errors:
        raise BenchError(f'{server} k={k}: {len(errors)} game thread(s) failed: {errors[0]!r}')
    if wall is None:
        raise BenchError(f'{server} k={k}: the threads never reached the timed part')
    if len(samples) != k * requests:
        raise BenchError(f'{server} k={k}: {len(samples)} requests answered, wanted {k * requests}')
    samples.sort()
    return {'server': server, 'threads': k, 'requests': len(samples), 'init_seconds': init,
            'warmup_requests_per_thread': 2,
            'rtt_us_p50': statistics.median(samples) * 1e6,
            'rtt_us_p99': samples[int(0.99 * (len(samples) - 1))] * 1e6,
            'requests_per_s': len(samples) / wall}


def bench_ipc(args) -> dict:
    from infer.protocol import PLANES_BYTES

    ks = [int(s) for s in args.threads.split(',')]
    if args.requests < 1 or not ks or min(ks) < 1:
        raise SystemExit('--threads and --requests must be positive')
    servers = ['thread', 'process'] if args.server == 'both' else [args.server]
    rows = [ipc_round(k, args.requests, server) for server in servers for k in ks]
    return {'bench': 'ipc', 'evidence': 'smoke' if args.smoke else 'desktop', 'payload_bytes': PLANES_BYTES,
            'rows': rows, 'note': 'game threads share one process; the desktop 8a run adds worker processes'}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('slot', 'throughput'):
        s = sub.add_parser(name)
        s.add_argument('--policy')
        s.add_argument('--value')
        s.add_argument('--random-models', action='store_true')
        s.add_argument('--channels', type=int, default=64)
        s.add_argument('--blocks', type=int, default=4)
        s.add_argument('--device', default='cuda')
        s.add_argument('--seed', type=int, default=8801)
        s.add_argument('--out', required=True)
    slot = sub.choices['slot']
    slot.add_argument('--positions', type=int, default=32)
    slot.add_argument('--trials', type=int, default=8)
    slot.add_argument('--batch', type=int, default=64, help='policy rows per batch')
    slot.add_argument('--value-batch', type=int, default=8, help='value requests per batch (8 rows each)')
    slot.add_argument('--graphs', action='store_true', help='also check the CUDA Graph path (CUDA only)')
    tp = sub.choices['throughput']
    tp.add_argument('--sizes', default='1,8,16,32,64,128,256')
    tp.add_argument('--iters', type=int, default=200)
    ipc = sub.add_parser('ipc')
    ipc.add_argument('--threads', default='1,4,8,16')
    ipc.add_argument('--requests', type=int, default=2000)
    ipc.add_argument('--server', choices=('thread', 'process', 'both'), default='both')
    ipc.add_argument('--smoke', action='store_true', help='mark the record as a smoke run (cloud, tests)')
    ipc.add_argument('--out', required=True)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.cmd in ('slot', 'throughput') and not args.random_models and not (args.policy and args.value):
        raise SystemExit('give --policy and --value, or --random-models')
    report = {'slot': bench_slot, 'throughput': bench_throughput, 'ipc': bench_ipc}[args.cmd](args)
    if args.cmd != 'ipc':
        import torch

        report['environment'] = environment(torch, args.device)
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    summary = report.get('path_a', report.get('rows', [])[:2])
    print(json.dumps({'bench': report['bench'], 'evidence': report['evidence'], 'summary': summary}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
