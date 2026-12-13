"""fast8 pre-benchmarks (docs/h7r/v9/V9-FAST8-PLAN.md section 7; T-014). Run only on an idle desktop (AGENTS.md 2.2).

    slot        bench 4: fixed-batch determinism of the real models' final outputs. Gate 1 run-to-run, gate 2
                independence from the other rows, gate 3 slot position, for the policy (trunk + policy head, then
                ``masked_softmax`` on the real row only) and the D4 value (8 rows per request, mean). Plan 3.6:
                all three must hold (path A) or 8b stops. Also reports the batched-vs-reference difference.
    throughput  bench 1: rows / s and ms / batch by batch size, eager vs CUDA Graphs, for the real models and
                for random-weight 64ch 4-block and 128ch 10-block networks.
    ipc         bench 2: round trip of a 1350-byte request through ``infer.server`` with K concurrent game
                threads (an echo backend: transport only).

Every sub-command writes one JSON (``--out``) with the settings (torch, CUDA, cuDNN, device name, deterministic
flags) next to the numbers. Models load by path exactly as LEARN-SCALE-1 loads them (``RootPolicy`` and
``ValueLeaf`` with ``expected_sha256=None``) and their SHA-256 are recorded; ``--random-models`` uses random
weights instead (smoke tests, the large-network comparison).

    PYTHONPATH=src python scripts/fast8_bench.py slot --policy P.pt --value V.pt --device cuda --out slot.json
"""
from __future__ import annotations

import argparse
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
    record = {'policy': str(args.policy), 'policy_sha256': sha256(args.policy), 'value': str(args.value),
              'value_sha256': leaf.sha256}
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


# --- bench 4 -------------------------------------------------------------------------------------------------

def policy_rows(torch, net, device, rows):
    """Logits of a fixed batch (list of planes or None for a zero row) -> [B,225] on the CPU."""
    from model.config import BOARD_SIZE, INPUT_PLANE_NAMES

    x = torch.zeros((len(rows), len(INPUT_PLANE_NAMES), BOARD_SIZE, BOARD_SIZE), dtype=torch.float32)
    for i, planes in enumerate(rows):
        if planes is not None:
            x[i] = planes
    with torch.inference_mode():
        return net.policy_head(net.trunk(x.to(device))).cpu()


def policy_final(torch, logits_row, mask):
    """The real row only: ``masked_softmax`` as ``policy_probabilities`` applies it (CPU, [1,225])."""
    from model.masking import masked_softmax

    return masked_softmax(logits_row.unsqueeze(0), mask.unsqueeze(0))[0]


def value_requests(torch, net, device, requests):
    """D4 value of a fixed batch of requests (planes or None) -> [R] on the CPU, 8 rows per request."""
    from hybrid.h3_train import d4_tables
    from hybrid.h6_value_train import augment_planes, value_forward
    from model.config import BOARD_SIZE, INPUT_PLANE_NAMES

    x = torch.zeros((len(requests), len(INPUT_PLANE_NAMES), BOARD_SIZE, BOARD_SIZE), dtype=torch.float32)
    for i, planes in enumerate(requests):
        if planes is not None:
            x[i] = planes
    x = x.to(device)
    _, src = d4_tables(device)
    with torch.inference_mode():
        moved = augment_planes(x.repeat_interleave(8, dim=0), torch.arange(8, device=device).repeat(len(requests)), src)
        return value_forward(net, moved).reshape(len(requests), 8).mean(1).cpu()


def max_diff(a, b) -> float:
    return float((a.double() - b.double()).abs().max())


def bench_slot(args) -> dict:
    import torch

    flags = deterministic(torch)
    pnet, vnet, models = load_models(args, torch)
    pool = positions(args.positions + max(args.batch, args.value_batch), args.seed)
    targets, others = pool[:args.positions], pool[args.positions:]
    rng = random.Random(args.seed + 1)
    import copy

    pnet_cpu = copy.deepcopy(pnet).cpu()   # today's policy: CPU, batch 1

    def filler(size):
        return [rng.choice(others)[0] for _ in range(size)]

    result = {}
    for kind, size in (('policy', args.batch), ('value', args.value_batch)):
        gates = {'run_to_run': True, 'other_rows': True, 'slot_position': True}
        worst = {k: 0.0 for k in gates}
        vs_reference = 0.0
        argmax_changes = 0
        for planes, mask in targets:
            if kind == 'policy':
                def out(rows, slot, _p=planes, _m=mask):
                    return policy_final(torch, policy_rows(torch, pnet, args.device, rows)[slot], _m)
                reference = policy_final(torch, policy_rows(torch, pnet_cpu, 'cpu', [planes])[0], mask)
            else:
                def out(rows, slot):
                    return value_requests(torch, vnet, args.device, rows)[slot:slot + 1]
                reference = value_requests(torch, vnet, args.device, [planes])   # today's D4 batch of 8 rows
            base_rows = [planes] + [None] * (size - 1)
            first = out(base_rows, 0)
            checks = [('run_to_run', out(base_rows, 0))]
            for _ in range(args.trials):
                checks.append(('other_rows', out([planes] + filler(size - 1), 0)))
            for slot in range(size):
                rows = filler(size)
                rows[slot] = planes
                checks.append(('slot_position', out(rows, slot)))
            for gate, got in checks:
                if not torch.equal(got, first):
                    gates[gate] = False
                    worst[gate] = max(worst[gate], max_diff(got, first))
            vs_reference = max(vs_reference, max_diff(first, reference))
            if kind == 'policy':
                argmax_changes += int(int(first.argmax()) != int(reference.argmax()))
        result[kind] = {'batch_rows': size * (8 if kind == 'value' else 1), 'requests_per_batch': size,
                        'gates': gates, 'max_abs_diff': worst, 'path_a': all(gates.values()),
                        'max_abs_diff_vs_reference': vs_reference,
                        **({'argmax_changes_vs_reference': argmax_changes} if kind == 'policy' else {})}
    return {'bench': 'slot', 'flags': flags, 'models': models, 'positions': args.positions, 'trials': args.trials,
            'seed': args.seed, 'result': result, 'path_a': all(r['path_a'] for r in result.values())}


# --- bench 1 -------------------------------------------------------------------------------------------------

def timed(torch, fn, iters: int, device: str) -> float:
    sync = torch.cuda.synchronize if device.startswith('cuda') else (lambda: None)
    for _ in range(3):
        fn()
    sync()
    started = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - started) / iters


def bench_throughput(args) -> dict:
    import torch

    flags = deterministic(torch)
    pnet, vnet, models = load_models(args, torch)
    sizes = [int(s) for s in args.sizes.split(',')]
    modes = ['eager'] + (['graph'] if args.device.startswith('cuda') else [])
    rows_out = []
    for head, net in (('policy', pnet), ('value', vnet)):
        for size in sizes:
            for mode in modes:
                x_host = torch.randint(0, 2, (size, 6, 15, 15), dtype=torch.uint8)
                if args.device.startswith('cuda'):
                    x_host = x_host.pin_memory()
                x_dev = torch.empty((size, 6, 15, 15), dtype=torch.float32, device=args.device)

                def forward(_net=net, _head=head):
                    trunk = _net.trunk(x_dev)
                    return _net.policy_head(trunk) if _head == 'policy' else _net.value_head(trunk)

                with torch.inference_mode():
                    if mode == 'graph':
                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            for _ in range(3):
                                forward()
                        torch.cuda.current_stream().wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            out = forward()

                        def step(_g=graph, _o=out, _x=x_host):
                            x_dev.copy_(_x, non_blocking=True)
                            _g.replay()
                            return _o.cpu()
                    else:
                        def step(_x=x_host):
                            x_dev.copy_(_x, non_blocking=True)
                            return forward().cpu()
                    seconds = timed(torch, step, args.iters, args.device)
                rows_out.append({'head': head, 'mode': mode, 'batch_rows': size, 'ms_per_batch': seconds * 1e3,
                                 'rows_per_s': size / seconds})
    return {'bench': 'throughput', 'flags': flags, 'models': models, 'iters': args.iters, 'rows': rows_out}


# --- bench 2 -------------------------------------------------------------------------------------------------

class EchoBackend:
    """Transport only: answers a policy request with 225 floats and a value request with a float."""

    mode = 'echo'
    identity = {'mode': 'echo'}

    def evaluate(self, kind, planes_bytes):
        from infer.protocol import bytes_to_planes

        bytes_to_planes(planes_bytes)   # the decode the real server does
        return [0.0] * 225 if kind == 'p' else 0.0


def bench_ipc(args) -> dict:
    import tempfile

    from infer.protocol import PLANES_BYTES
    from infer.proxy import Channel
    from infer.server import start_thread_server

    out = []
    payload = bytes(PLANES_BYTES)
    for k in [int(s) for s in args.threads.split(',')]:
        with tempfile.TemporaryDirectory() as tmp:
            address = os.path.join(tmp, 'bench.sock')
            server, thread = start_thread_server(EchoBackend(), address, b'fast8-bench')
            samples: list[float] = []
            lock = threading.Lock()

            def game(g, _address=address):
                ch = Channel(_address, b'fast8-bench', f'g{g}', timeout=60)
                mine = []
                for i in range(args.requests):
                    started = time.perf_counter()
                    ch.request('v' if i % 2 else 'p', payload)
                    mine.append(time.perf_counter() - started)
                ch.close()
                with lock:
                    samples.extend(mine)

            threads = [threading.Thread(target=game, args=(g,)) for g in range(k)]
            started = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.perf_counter() - started
            server.stop()
            thread.join(5)
        samples.sort()
        out.append({'threads': k, 'requests': len(samples), 'rtt_us_p50': statistics.median(samples) * 1e6,
                    'rtt_us_p99': samples[int(0.99 * (len(samples) - 1))] * 1e6,
                    'requests_per_s': len(samples) / wall})
    return {'bench': 'ipc', 'payload_bytes': PLANES_BYTES, 'rows': out,
            'note': 'one process, game threads and the server share the GIL; the desktop run adds worker processes'}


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
    tp = sub.choices['throughput']
    tp.add_argument('--sizes', default='1,8,16,32,64,128,256')
    tp.add_argument('--iters', type=int, default=200)
    ipc = sub.add_parser('ipc')
    ipc.add_argument('--threads', default='1,4,8,16')
    ipc.add_argument('--requests', type=int, default=2000)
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
    print(json.dumps({'bench': report['bench'], 'summary': summary}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
