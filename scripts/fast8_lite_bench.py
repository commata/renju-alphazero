"""fast8 "lite" bench 6 (docs/h7r/v9/V9-FAST8-PLAN.md section 12; T-015). Run only on an idle desktop (AGENTS.md 2.2).

The lite step keeps every worker as it is today and changes only how the two network calls run inside it:
the value (already on CUDA, eager) is replayed from a CUDA Graph, and the policy (today on the CPU) runs on the GPU
from a CUDA Graph, followed by ``masked_softmax`` on the GPU. No server, no IPC, no game threads.

    equiv       on random positions: (1) the value through a CUDA Graph of ``ValueLeaf._fn`` against today's eager
                call, bit for bit (if every value is identical, the value half of lite keeps the same moves);
                (2) the policy on the GPU (eager and graph) against today's CPU policy: max difference, top-move
                changes, and whether GPU eager and GPU graph agree bit for bit, with the production TF32 default
                and with TF32 off (the control for the TF32 explanation of the policy difference); (3) single-process
                latency of each path, plus GPU policy logits without ``masked_softmax`` (what masking costs).
    contention  P worker processes (default 1, 2, 4, 8) call the networks at the same time, as the 8 self-play
                workers do, in four configurations one after the other (``CONFIGS``): today (policy on the CPU,
                value eager on CUDA), lite-V (value graph only), lite-V+P, and lite-V+P with TF32 off for the policy.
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
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

INTERPRETATION = ('latencies cover the network call only (encoded input in, CPU tensor out): no legal-move generation, '
                  'encoding, dict conversion, value cache or search work; contention is a saturated load test. '
                  'Neither is a self-play speed-up; equiv on random positions is evidence, not a same-move proof.')
POLICY_SHARE = 0.39   # T-012: 31,844 policy calls vs about 50,000 value forwards (tree route, 10 games)
# contention configurations, run in this order (policy call, value call)
CONFIGS = (('today', 'policy_cpu', 'value_eager'),          # fast6 now: CPU policy, eager CUDA value
           ('lite_v', 'policy_cpu', 'value_graph'),         # lite-V: value from a CUDA Graph only (A-class candidate)
           ('lite_vp', 'policy_gpu', 'value_graph'),        # lite-V+P: policy graph on the GPU too (B-class)
           ('lite_vp_fp32', 'policy_gpu_fp32', 'value_graph'))   # lite-V+P with the policy graph captured without TF32
PHASES = tuple(c[0] for c in CONFIGS)


class BenchError(RuntimeError):
    """The bench did not measure what it claims: no result is written."""


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flags(torch) -> dict:
    cudnn = torch.backends.cudnn
    return {'cudnn.benchmark': cudnn.benchmark, 'cudnn.deterministic': cudnn.deterministic,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'matmul.allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn.allow_tf32': cudnn.allow_tf32,
            'float32_matmul_precision': torch.get_float32_matmul_precision()}


def environment(torch, device: str) -> dict:
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version.split()[0],
           'device': device, 'threads': torch.get_num_threads(), 'flags': flags(torch),
           'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),   # read only, never set
           'NVIDIA_TF32_OVERRIDE': os.environ.get('NVIDIA_TF32_OVERRIDE')}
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
            self.record = {'random_models': False, 'policy': str(policy), 'value': str(value),
                           'policy_checkpoint_sha256': sha256(policy),
                           'policy_metadata_sha256': sha256(Path(policy).with_suffix('.json')),
                           'value_checkpoint_sha256': leaf.sha256,
                           'value_metadata_sha256': sha256(Path(value).with_name('best.json'))}
        self.pnet_cpu = pnet
        self.pnet_gpu = copy.deepcopy(pnet).to(device).eval()
        shape = (1, len(INPUT_PLANE_NAMES), BOARD_SIZE, BOARD_SIZE)
        self.graphs = device.startswith('cuda')
        self.xv = torch.zeros(shape, dtype=torch.float32, device=device)
        self.xp = torch.zeros(shape, dtype=torch.float32, device=device)
        if self.graphs:
            self.gv, self.ov = self._capture(lambda: self.value_fn(self.xv))
            self.gp, self.op = self._capture(lambda: self.pnet_gpu.policy_head(self.pnet_gpu.trunk(self.xp)))
            probe = positions(4, seed + 1)
            flags_before, values_before = flags(torch), self._value_probe(probe)
            with self._fp32():   # the same policy graph with TF32 off (captured kernels keep that math mode)
                self.gp32, self.op32 = self._capture(
                    lambda: self.pnet_gpu.policy_head(self.pnet_gpu.trunk(self.xp)))
            values_after = self._value_probe(probe)
            same = all(_bits_equal(torch, a[k], b[k]) for a, b in zip(values_before, values_after) for k in (0, 1))
            self.tf32_guard = {'flags_before': flags_before, 'flags_after': flags(torch), 'probe_positions': 4,
                               'value_unchanged_by_fp32_capture': same}
            if not same or flags(torch) != flags_before:
                raise BenchError(f'the TF32-off policy capture changed the value or the flags: {self.tf32_guard}')
        else:
            self.tf32_guard = None

    def _fp32(self):
        """TF32 off for the block. Used twice: capturing the TF32-off policy graph, and each TF32-off eager policy
        call of ``equiv``. Restores the cuDNN flag and the float32 matmul precision string (which also covers
        ``medium``), then checks every flag is back; the value graph is captured before, with production defaults."""
        import contextlib

        torch = self.torch

        @contextlib.contextmanager
        def block():
            before = flags(torch)
            cudnn_tf32, precision = torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                yield
            finally:
                torch.backends.cudnn.allow_tf32 = cudnn_tf32
                torch.set_float32_matmul_precision(precision)
            if flags(torch) != before:
                raise BenchError(f'torch flags not restored after the TF32-off block: {before} -> {flags(torch)}')
        return block()

    def _value_probe(self, probe):
        return [(self.value_eager(planes), self.value_graph(planes)) for planes, _ in probe]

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

    def policy_logits(self, planes, graph=True, tf32=True):
        """GPU trunk + policy head only (still on the device)."""
        with self.torch.inference_mode():
            if graph and self.graphs:
                self.xp.copy_(planes.unsqueeze(0))
                (self.gp if tf32 else self.gp32).replay()
                return self.op if tf32 else self.op32
            if tf32:
                return self.pnet_gpu.policy_head(self.pnet_gpu.trunk(planes.unsqueeze(0).to(self.device)))
            with self._fp32():
                return self.pnet_gpu.policy_head(self.pnet_gpu.trunk(planes.unsqueeze(0).to(self.device)))

    def policy_gpu(self, planes, mask, graph=True, tf32=True):
        from model.masking import masked_softmax

        logits = self.policy_logits(planes, graph, tf32)
        with self.torch.inference_mode():
            return masked_softmax(logits, mask.unsqueeze(0).to(self.device))[0].cpu()

    def policy_gpu_fp32(self, planes, mask):
        return self.policy_gpu(planes, mask, tf32=False)

    def policy_logits_only(self, planes, mask):
        """Graph logits copied to the CPU, no ``masked_softmax``: what the masking (and its syncs) costs."""
        return self.policy_logits(planes).cpu()[0]


def check_value(torch, v, where: str) -> None:
    """A value output must be one finite float32 in [-1, 1]: a NaN on both paths is not 'identical'."""
    if v.dtype != torch.float32 or tuple(v.shape) != (1,) or not bool(torch.isfinite(v).all()) \
            or not -1.0 <= float(v[0]) <= 1.0:
        raise BenchError(f'{where}: invalid value output {v!r}')


def check_policy(torch, probs, mask, where: str) -> None:
    """A policy output must be finite, non-negative, sum to 1, and put zero on every illegal move."""
    if tuple(probs.shape) != (mask.numel(),) or not bool(torch.isfinite(probs).all()) or bool((probs < 0).any()) \
            or abs(float(probs.double().sum()) - 1.0) > 1e-4 or bool((probs[~mask] != 0).any()):
        raise BenchError(f'{where}: invalid policy output')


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
    v_same = v_run = p_gpu_same = argmax_changes = pf_same = pf_argmax = 0
    v_max = p_max = pf_max = 0.0
    for i, (planes, mask) in enumerate(pool):
        ve, vg, ve2, vg2 = m.value_eager(planes), m.value_graph(planes), m.value_eager(planes), m.value_graph(planes)
        for name, v in (('value eager', ve), ('value graph', vg), ('value eager again', ve2),
                        ('value graph again', vg2)):
            check_value(torch, v, f'position {i} {name}')
        v_same += _bits_equal(torch, ve, vg)
        v_run += _bits_equal(torch, vg, vg2) and _bits_equal(torch, ve, ve2)
        v_max = max(v_max, float((ve.double() - vg.double()).abs().max()))
        pc, pe, pg = m.policy_cpu(planes, mask), m.policy_gpu(planes, mask, graph=False), m.policy_gpu(planes, mask)
        for name, pr in (('policy cpu', pc), ('policy gpu eager', pe), ('policy gpu graph', pg)):
            check_policy(torch, pr, mask, f'position {i} {name}')
        p_gpu_same += _bits_equal(torch, pe, pg)
        pf_e, pf_g = m.policy_gpu(planes, mask, graph=False, tf32=False), m.policy_gpu_fp32(planes, mask)
        for name, pr in (('policy gpu fp32 eager', pf_e), ('policy gpu fp32 graph', pf_g)):
            check_policy(torch, pr, mask, f'position {i} {name}')
        pf_same += _bits_equal(torch, pf_e, pf_g)
        pf_max = max(pf_max, float((pc.double() - pf_g.double()).abs().max()))
        pf_argmax += int(int(pc.argmax()) != int(pf_g.argmax()))
        p_max = max(p_max, float((pc.double() - pg.double()).abs().max()))
        argmax_changes += int(int(pc.argmax()) != int(pg.argmax()))
    n = len(pool)
    if n != args.positions:
        raise BenchError(f'compared {n} positions, wanted {args.positions}')
    latency = {}
    for name, call in (('policy_cpu_today', lambda p, k: m.policy_cpu(p, k)),
                       ('policy_gpu_lite', lambda p, k: m.policy_gpu(p, k)),
                       ('policy_gpu_fp32_lite', lambda p, k: m.policy_gpu_fp32(p, k)),
                       ('policy_logits_only', lambda p, k: m.policy_logits_only(p, k)),
                       ('value_eager_today', lambda p, k: m.value_eager(p)),
                       ('value_graph_lite', lambda p, k: m.value_graph(p))):
        for i in range(10):
            call(*pool[i % n])
        samples, outputs = [], []
        for i in range(args.calls):
            planes, mask = pool[i % n]
            started = time.perf_counter()
            outputs.append(call(planes, mask))
            samples.append(time.perf_counter() - started)
        for i, result in enumerate(outputs):   # validated after the clock stops, so checks cost no time
            if name == 'policy_logits_only':
                if tuple(result.shape) != (pool[i % n][1].numel(),) or not bool(torch.isfinite(result).all()):
                    raise BenchError(f'{name} timed call {i}: invalid logits')
            elif name.startswith('policy'):
                check_policy(torch, result, pool[i % n][1], f'{name} timed call {i}')
            else:
                check_value(torch, result, f'{name} timed call {i}')
        latency[name] = _lat(samples)
    return {'bench': 'lite-equiv', 'evidence': evidence(args.random_models, args.device), 'models': m.record,
            'graphs': m.graphs, 'positions': n, 'seed': args.seed, 'tf32_guard': m.tf32_guard,
            'value': {'graph_vs_eager_identical': v_same, 'compared': n, 'run_to_run_identical': v_run,
                      'all_identical': v_same == n and v_run == n, 'max_abs_diff': v_max},
            'policy': {'gpu_graph_vs_gpu_eager_identical': p_gpu_same, 'compared': n,
                       'max_abs_diff_vs_cpu': p_max, 'argmax_changes_vs_cpu': argmax_changes,
                       'tf32_off': {'gpu_graph_vs_gpu_eager_identical': pf_same, 'max_abs_diff_vs_cpu': pf_max,
                                    'argmax_changes_vs_cpu': pf_argmax}},
            'latency': latency, 'environment': environment(torch, args.device), 'interpretation': INTERPRETATION}


def _worker(rank, conf, barrier, queue):
    """One self-play-like process. Phases never overlap: today warm-up, barrier, today timed, barrier, lite warm-up,
    barrier, lite timed, barrier. Times are ``time.monotonic`` (system-wide on Linux) so the parent can check it."""
    try:
        import torch

        torch.set_num_threads(1)
        m = Models(torch, policy=conf['policy'], value=conf['value'], random_models=conf['random_models'],
                   device=conf['device'])
        pool = positions(32, conf['seed'] + rank)
        rng = random.Random(conf['seed'] * 100 + rank)
        kinds = ['p' if rng.random() < POLICY_SHARE else 'v' for _ in range(conf['calls'])]
        out = {'record': m.record, 'flags': flags(torch), 'threads': torch.get_num_threads(),
               'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}
        for phase, pname, vname in CONFIGS:
            pcall, vcall = getattr(m, pname), getattr(m, vname)
            warmup_start = time.monotonic()
            for i in range(10):
                planes, mask = pool[i % len(pool)]
                check_policy(torch, pcall(planes, mask), mask, f'rank {rank} {phase} warm-up policy')
                check_value(torch, vcall(planes), f'rank {rank} {phase} warm-up value')
            barrier.wait(600)
            if conf.get('test_nan_after') and phase == 'lite_vp':   # tests only: break the value inside the timing
                vcall = _nan_after(vcall, conf['test_nan_after'])
            lat = {'p': [], 'v': []}
            outputs = []
            start = time.monotonic()
            for i, kind in enumerate(kinds):
                planes, mask = pool[i % len(pool)]
                t0 = time.perf_counter()
                outputs.append(pcall(planes, mask) if kind == 'p' else vcall(planes))
                lat[kind].append(time.perf_counter() - t0)
            if conf.get('test_delay') and rank == 0 and phase == 'today':
                time.sleep(conf['test_delay'])   # tests only: a slow worker must not let the others start lite
            end = time.monotonic()
            barrier.wait(600)
            for i, (kind, result) in enumerate(zip(kinds, outputs)):   # after the phase: no cost in the timing
                if kind == 'p':
                    check_policy(torch, result, pool[i % len(pool)][1], f'rank {rank} {phase} timed call {i}')
                else:
                    check_value(torch, result, f'rank {rank} {phase} timed call {i}')
            out[phase] = {'warmup_start': warmup_start, 'start': start, 'end': end, 'p': lat['p'], 'v': lat['v']}
        queue.put((rank, 'ok', out))
    except BaseException as exc:  # noqa: BLE001 - reported by the parent
        barrier.abort()
        queue.put((rank, 'error', repr(exc)))


def _nan_after(call, n: int):
    count = [0]

    def wrapped(planes):
        count[0] += 1
        out = call(planes)
        return out * float('nan') if count[0] > n else out
    return wrapped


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
    setup = {k: results[0][k] for k in ('record', 'flags', 'threads', 'CUBLAS_WORKSPACE_CONFIG')}
    for rank, r in results.items():
        if {k: r[k] for k in setup} != setup:
            raise BenchError(f'procs={procs}: worker {rank} loaded other models or settings than worker 0')
    for before, after in zip(PHASES, PHASES[1:]):
        if min(r[after]['warmup_start'] for r in results.values()) < max(r[before]['end'] for r in results.values()):
            raise BenchError(f'procs={procs}: the {after} warm-up started before every worker finished {before}')
    row = {'procs': procs, 'workers': setup, 'phases_separated': True}
    for phase in PHASES:
        p = [x for r in results.values() for x in r[phase]['p']]
        v = [x for r in results.values() for x in r[phase]['v']]
        if len(p) + len(v) != procs * conf['calls'] or not p or not v:
            raise BenchError(f'procs={procs} {phase}: {len(p) + len(v)} calls timed, wanted {procs * conf["calls"]}')
        span = max(r[phase]['end'] for r in results.values()) - min(r[phase]['start'] for r in results.values())
        row[phase] = {'policy': _lat(p), 'value': _lat(v), 'span_s': span, 'calls_per_s': (len(p) + len(v)) / span,
                      'mean_call_us': (sum(p) + sum(v)) / (len(p) + len(v)) * 1e6}
    row['speedup_per_call'] = {ph: row['today']['mean_call_us'] / row[ph]['mean_call_us'] for ph in PHASES[1:]}
    return row


def bench_contention(args) -> dict:
    procs = [int(s) for s in args.procs.split(',')]
    if args.calls < 1 or not procs or min(procs) < 1:
        raise SystemExit('--procs and --calls must be positive')
    conf = {'policy': args.policy, 'value': args.value, 'random_models': args.random_models,
            'device': args.device, 'seed': args.seed, 'calls': args.calls, 'test_delay': args.test_delay,
            'test_nan_after': args.test_nan_after}
    rows = [contention_round(p, conf) for p in procs]
    for row in rows[1:]:
        if row['workers'] != rows[0]['workers']:
            raise BenchError(f"procs={row['procs']}: other models or settings than procs={rows[0]['procs']}")
    import torch

    return {'bench': 'lite-contention', 'evidence': evidence(args.random_models, args.device),
            'policy_share': POLICY_SHARE, 'calls_per_proc': args.calls, 'rows': rows,
            'models': rows[0]['workers']['record'], 'environment': environment(torch, args.device),
            'interpretation': INTERPRETATION}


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
    sub.choices['contention'].add_argument('--test-delay', type=float, default=0.0, help=argparse.SUPPRESS)
    sub.choices['contention'].add_argument('--test-nan-after', type=int, default=0, help=argparse.SUPPRESS)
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
        summary = [{'procs': r['procs'], **{f'{ph}_us': round(r[ph]['mean_call_us']) for ph in PHASES}}
                   for r in report['rows']]
    print(json.dumps({'bench': report['bench'], 'evidence': report['evidence'], 'summary': summary}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
