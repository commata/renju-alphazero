"""VALUE-DIAG-1: offline diagnostics of the LEARN-SCALE-1 value heads, and an offline value-head capacity probe.

Not an experiment contract and not an engine: it only reads LEARN-SCALE-1 outputs under ``runs/`` and writes its own
outputs under ``runs/h7r/VALUE-DIAG-1`` (models trained on RenjuNet-derived data: never committed). Its summary
(``summary.json``) holds aggregates only and may be committed. No search is run; no frozen file is touched.

Questions it answers (docs/h7r/v9/LEARN-SCALE-1-result.md section 9):

* ``metrics``  per model: common cycle val and replay val weighted MSE, sign accuracy, saturation, mean bias, and the
  same after a two-parameter calibration ``tanh(a z + b)`` of the pre-tanh output ``z`` fitted on cycle *train* rows.
  A gain that disappears after calibration is a calibration gain, not a ranking gain.
* ``ranking``  per model, on the tree plies of the LEARN-SCALE-1 validation self-play run: do the value head's child
  values order the root children the way the S400 search did (pairwise accuracy over child pairs whose search Q
  differs by at least ``--margin``, and top-1 agreement with the most visited child)?
  The stored child Q (``mcts_v8``: ``value_sum`` is added from the view of the player who just moved into the child)
  is from the root mover's view, so it is compared with ``-V(child)`` (the leaf value is from the side to move).
* ``mistakes`` per model, on the V9-D0-1 mistake set M (``runs/h7r/V9-D0-1/manifest.json``, ``m_tasks``): does the
  value prefer the best safe alternative over the mistake move (rate and mean gap; tree and stage routes apart)?
* ``probe``    the capacity probe: the C5 value head widened function-preservingly (the widened head computes the same
  value as C5 before training) to ``value_channels x value_hidden`` and trained with the unchanged LEARN-SCALE-1
  recipe (``configs/h7c/c1_value.json``, condition 10000 cache + replay anchor, same selection), plus the current
  head with twice the epochs. The probe models then go through ``metrics``, ``ranking`` and ``mistakes``.

Usage on the desktop (main checkout, no active run, one GPU):

    python -u scripts/value_diag.py probe       # the four probe trainings (each is resumable: a finished one is kept)
    python -u scripts/value_diag.py diagnose    # metrics + ranking + mistakes on every model; writes summary.json
    python -u scripts/value_diag.py all         # both, in that order
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FORMAT = 'value-diag-1-v1'
OUT = 'runs/h7r/VALUE-DIAG-1'
LS_RUNS = 'runs/h7r/LEARN-SCALE-1'
C5_VALUE_PATH = 'runs/h7c/c5/value/best.pt'
VALUE_CONFIG_PATH = 'configs/h7c/c1_value.json'
REPLAY_CACHE_DIR = 'data/tactical/h6/value_cache_v3'
LS_CONDITIONS = (1000, 3000, 5000, 10000)
PROBE_CONDITION = 10000
M_MANIFEST = 'runs/h7r/V9-D0-1/manifest.json'
VALIDATION_JSONL = f'{LS_RUNS}/selfplay/validation.jsonl'
SPLIT_RECORD = 'docs/h7r/v9/LEARN-SCALE-1/split.json'
CACHE_RECORD = 'docs/h7r/v9/LEARN-SCALE-1/cache.json'
SELFPLAY_RECORD = 'docs/h7r/v9/LEARN-SCALE-1/selfplay.json'
# name -> (value_channels, value_hidden, epochs multiplier)
PROBES = {'h1x64-e2': (1, 64, 2.0), 'h4x128': (4, 128, 1.0), 'h8x128': (8, 128, 1.0), 'h16x128': (16, 128, 1.0)}
SATURATION = 0.9
CAL_A = [round(0.5 + 0.05 * i, 2) for i in range(21)]        # 0.50 .. 1.50
CAL_B = [round(-0.3 + 0.02 * i, 2) for i in range(31)]       # -0.30 .. 0.30
CAL_ROWS = 200_000
MIN_VISITS = 20
MARGIN = 0.10


def require(ok: bool, message: str) -> None:
    if not ok:
        raise SystemExit(f'[value-diag] {message}')


def log(*parts) -> None:
    print('[value-diag]', *parts, flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def cond_dir(n: int) -> str:
    return f'{LS_RUNS}/cond_{n}'


# --- models -----------------------------------------------------------------------------------------------------------

def default_models(root: Path) -> dict[str, str]:
    """C5, the four LEARN-SCALE-1 candidates and every finished probe model, by name -> value checkpoint path."""
    models = {'C5': C5_VALUE_PATH}
    for n in LS_CONDITIONS:
        models[f'LS{n}'] = f'{cond_dir(n)}/value/best.pt'
    for name in PROBES:
        p = f'{OUT}/probe/{name}/best.pt'
        if (root / p).is_file():
            models[f'P-{name}'] = p
    return models


def load_value_model(path: Path, device: str):
    from model.checkpoint import load_checkpoint
    from model.config import ModelConfig

    meta = json.loads(Path(path).with_name('best.json').read_text(encoding='utf-8'))
    model = load_checkpoint(path, ModelConfig(**meta['model_config']), device=device)
    model.eval()
    return model


def widen_value_head(parent, channels: int, hidden: int):
    """A copy of ``parent`` whose value head has ``channels`` 1x1 channels and ``hidden`` units and computes the same
    value as the parent's head (eval mode): new channels feed the old hidden units with zero weights, new hidden
    units feed the output with zero weights. New weights keep PyTorch's default initialisation so they can learn."""
    import torch

    from model.network import PolicyValueNet

    old = parent.config
    require(channels >= old.value_channels and hidden >= old.value_hidden, 'the probe can only widen the head')
    cfg = type(old)(**{**asdict(old), 'value_channels': channels, 'value_hidden': hidden})
    torch.manual_seed(0)
    model = PolicyValueNet(cfg).to(next(parent.parameters()).device)
    state = model.state_dict()
    src = parent.state_dict()
    for k, v in src.items():
        if not k.startswith('value_head.'):
            state[k] = v.clone()
    c0, h0, area = old.value_channels, old.value_hidden, 15 * 15
    with torch.no_grad():
        state['value_head.0.weight'][:c0] = src['value_head.0.weight']
        for name in ('weight', 'bias', 'running_mean', 'running_var'):
            state[f'value_head.1.{name}'][:c0] = src[f'value_head.1.{name}']
        state['value_head.1.num_batches_tracked'] = src['value_head.1.num_batches_tracked'].clone()
        w1 = state['value_head.4.weight']          # [hidden, channels * 225], channel-major flatten
        w1[:h0, :] = 0.0
        w1[:h0, :c0 * area] = src['value_head.4.weight']
        state['value_head.4.bias'][:h0] = src['value_head.4.bias']
        w2 = state['value_head.6.weight']          # [1, hidden]
        w2[:, h0:] = 0.0
        w2[:, :h0] = src['value_head.6.weight']
        state['value_head.6.bias'][:] = src['value_head.6.bias']
    model.load_state_dict(state)
    model.eval()
    return model


# --- data -------------------------------------------------------------------------------------------------------------

def load_sets(root: Path, splits=('val',)) -> dict:
    """The common cycle sets (condition 10000 cache: every condition has the same val, LEARN-SCALE-1 STOP_SPLIT check)
    and the replay val with the split record's keep list."""
    import torch

    import h7c_train_value as tv
    from hybrid.h7c_train import select_rows

    split_rec = json.loads((root / SPLIT_RECORD).read_text(encoding='utf-8'))
    cache_rec = json.loads((root / CACHE_RECORD).read_text(encoding='utf-8'))
    cmeta = cache_rec['conditions'][str(PROBE_CONDITION)]
    cache = root / cmeta['cache_dir']
    require(file_sha256(cache / 'manifest.json') == cmeta['manifest_sha256'], f'{cache}: manifest changed')
    cycle, _ = tv.load_cache_splits(cache, splits=splits)
    replay, _ = tv.load_cache_splits(root / REPLAY_CACHE_DIR, splits=('val',))
    kp = root / split_rec['replay_val_keep']['path']
    require(file_sha256(kp) == split_rec['replay_val_keep']['sha256'], 'the replay val keep list changed')
    keep = json.loads(kp.read_text(encoding='utf-8'))
    require(len(keep) == int(replay['val']['value'].shape[0]), 'the keep list is not one per replay val row')
    out = {f'cycle_{s}': cycle[s] for s in splits}
    out['replay_val'] = select_rows(replay['val'], torch.tensor(keep, dtype=torch.bool))
    return out


def pre_tanh(model, data: dict, device: str, *, rows: int = 0, seed: int = 0, batch_size: int = 4096):
    """Pre-tanh value outputs ``z`` (trunk and head in eval mode) with their targets, weights and kinds."""
    import torch

    from hybrid.h6_value_cache import planes_from_value_cache

    n = int(data['value'].shape[0])
    order = torch.arange(n)
    if rows and rows < n:
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:rows].sort().values
    head = model.value_head[:-1]
    zs = []
    with torch.no_grad():
        for start in range(0, order.shape[0], batch_size):
            index = order[start:start + batch_size]
            planes, _, _ = planes_from_value_cache(data, index, device)
            zs.append(head(model.trunk(planes)).squeeze(1).float().cpu())
    z = torch.cat(zs) if zs else torch.zeros(0)
    return z, data['value'][order].float(), data['weight'][order].float(), data['kind'][order]


# --- metrics ----------------------------------------------------------------------------------------------------------

def value_stats(v, t, w, kind=None) -> dict:
    """Weighted MSE, sign accuracy on nonzero targets, saturation, mean value and mean target (and per kind)."""
    from hybrid.h6_value_cache import KIND_OUTCOME, KIND_PROOF

    def one(mask):
        m = int(mask.sum())
        if not m:
            return {'states': 0}
        vv, tt, ww = v[mask], t[mask], w[mask]
        nz = tt != 0
        return {'states': m, 'weighted_mse': float((ww * (vv - tt).square()).sum() / ww.sum()),
                'sign_acc': float(((vv > 0) == (tt > 0))[nz].float().mean()) if bool(nz.any()) else None,
                'saturated': float((vv.abs() > SATURATION).float().mean()),
                'mean_value': float(vv.mean()), 'mean_target': float(tt.mean())}

    import torch

    every = torch.ones_like(t, dtype=torch.bool)
    out = {'all': one(every)}
    if kind is not None:
        out['proof'] = one(kind == KIND_PROOF)
        out['outcome'] = one(kind == KIND_OUTCOME)
    return out


def fit_calibration(z, t, w) -> tuple[float, float]:
    """``(a, b)`` on the fixed grid minimising the weighted MSE of ``tanh(a z + b)`` (first one on a tie)."""
    import torch

    best = None
    for a in CAL_A:
        for b in CAL_B:
            loss = float((w * (torch.tanh(a * z + b) - t).square()).sum() / w.sum())
            if best is None or loss < best[0] - 1e-12:
                best = (loss, a, b)
    return best[1], best[2]


def model_metrics(model, sets: dict, device: str) -> dict:
    import torch

    zt, tt, wt, _ = pre_tanh(model, sets['cycle_train'], device, rows=CAL_ROWS)
    a, b = fit_calibration(zt, tt, wt)
    out = {'calibration': {'a': a, 'b': b, 'fit_rows': int(zt.shape[0]), 'fit_on': 'cycle train (cond 10000)'}}
    for name in ('cycle_val', 'replay_val'):
        z, t, w, kind = pre_tanh(model, sets[name], device)
        out[name] = {'raw': value_stats(torch.tanh(z), t, w, kind),
                     'calibrated': value_stats(torch.tanh(a * z + b), t, w, kind)}
    return out


# --- ranking and mistakes ---------------------------------------------------------------------------------------------

def child_value_fn(model, device: str):
    """``-V_D4(child)`` from the parent mover's view for a list of child games; terminal children get their result."""
    import torch

    from hybrid.h6_gate import d4_average
    from hybrid.h6_value_train import value_forward
    from model.encoding import encode_game

    fn = d4_average(lambda planes: value_forward(model, planes), device)

    def values(children: list) -> list[float]:
        out = [None] * len(children)
        live = []
        for i, (game, mover) in enumerate(children):
            if game.done:
                out[i] = 0.0 if game.winner is None else (1.0 if game.winner == mover else -1.0)
            else:
                live.append(i)
        for start in range(0, len(live), 256):
            idx = live[start:start + 256]
            planes = torch.stack([encode_game(children[i][0]) for i in idx]).to(device)
            with torch.no_grad():
                v = fn(planes).float().cpu().tolist()
            for i, x in zip(idx, v):
                out[i] = -x
        return out
    return values


def replay_game(moves):
    from renju import Game

    game = Game()
    for r, c in moves:
        game.play(int(r), int(c))
    return game


def child_game(game, move):
    child = copy.deepcopy(game)
    child.play(int(move[0]), int(move[1]))
    return child


def ranking_positions(path: Path, *, min_visits: int = MIN_VISITS, limit: int = 0) -> list[dict]:
    """Tree plies of the validation run with at least two eligible root children (visits >= ``min_visits``, not
    proven losing): the prefix, and each child's move, visits and stored Q (root mover's view)."""
    out = []
    with Path(path).open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            g = json.loads(line)
            for p in g['plies']:
                if p.get('route') != 'tree' or not p.get('visits'):
                    continue
                lost = {tuple(m) for m in p.get('proven_loss') or []}
                kids = [{'move': [r, c], 'visits': n, 'q': q} for r, c, n, q in p['visits']
                        if n >= min_visits and (r, c) not in lost]
                if len(kids) >= 2:
                    out.append({'game_index': g['game_index'], 'ply': p['ply'], 'prefix': g['moves'][:p['ply']],
                                'children': kids})
                    if limit and len(out) >= limit:
                        return out
    return out


def ranking_score(positions: list[dict], values_of, *, margin: float = MARGIN) -> dict:
    """Pairwise accuracy (child pairs with |dQ| >= margin; a value tie counts half) and top-1 agreement."""
    pairs = correct = top1 = 0
    started = perf_counter()
    for k, pos in enumerate(positions):
        game = replay_game(pos['prefix'])
        mover = game.to_play
        kids = pos['children']
        vals = values_of([(child_game(game, ch['move']), mover) for ch in kids])
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                dq = kids[i]['q'] - kids[j]['q']
                if abs(dq) < margin:
                    continue
                dv = vals[i] - vals[j]
                pairs += 1
                correct += 1.0 if dv * dq > 0 else 0.5 if dv == 0 else 0.0
        most = max(range(len(kids)), key=lambda i: (kids[i]['visits'], kids[i]['q']))
        top1 += int(max(range(len(kids)), key=lambda i: vals[i]) == most)
        if (k + 1) % 2000 == 0:
            log(f'ranking {k + 1}/{len(positions)} ({perf_counter() - started:.0f}s)')
    return {'positions': len(positions), 'pairs': pairs, 'pairwise_acc': correct / pairs if pairs else None,
            'top1_agreement': top1 / len(positions) if positions else None, 'margin': margin}


def mistake_tasks(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return [t for t in data['m_tasks'] if t.get('safe_alternatives')]


def mistake_score(tasks: list[dict], values_of) -> dict:
    """Per route group: the rate of tasks where the best safe alternative has a higher value than the mistake move,
    and the mean gap ``max V(safe) - V(mistake)`` (mover's view)."""
    groups: dict[str, list[float]] = {}
    for t in tasks:
        game = replay_game(t['prefix_moves'])
        mover = game.to_play
        moves = [t['m_move']] + list(t['safe_alternatives'])
        vals = values_of([(child_game(game, m), mover) for m in moves])
        gap = max(vals[1:]) - vals[0]
        group = 'tree' if t.get('route') == 'tree' else 'stage'
        for g in (group, 'all'):
            groups.setdefault(g, []).append(gap)
    return {g: {'tasks': len(v), 'prefers_safe': sum(x > 0 for x in v) / len(v), 'mean_gap': sum(v) / len(v)}
            for g, v in sorted(groups.items())}


# --- probe ------------------------------------------------------------------------------------------------------------

def probe(args, root: Path) -> dict:
    """Train the probe heads (condition 10000 cache + replay anchor, unchanged recipe and selection)."""
    import torch  # noqa: F401

    import h7c_train_value as tv
    from hybrid import h7c_train as tr
    from model.checkpoint import save_checkpoint

    cache_rec = json.loads((root / CACHE_RECORD).read_text(encoding='utf-8'))
    cmeta = cache_rec['conditions'][str(PROBE_CONDITION)]
    cache = root / cmeta['cache_dir']
    require(file_sha256(cache / 'manifest.json') == cmeta['manifest_sha256'], f'{cache}: manifest changed')
    cycle, _ = tv.load_cache_splits(cache)
    replay, _ = tv.load_cache_splits(root / REPLAY_CACHE_DIR)
    sets = load_sets(root, splits=())
    replay['val'] = sets['replay_val']
    base_cfg = json.loads((root / VALUE_CONFIG_PATH).read_text(encoding='utf-8'))
    parent = load_value_model(root / C5_VALUE_PATH, args.device)
    names = args.only or list(PROBES)
    out = {}
    for name in names:
        channels, hidden, mult = PROBES[name]
        d = root / OUT / 'probe' / name
        if (d / 'record.json').is_file():
            log(f'probe {name}: done, kept')
            out[name] = json.loads((d / 'record.json').read_text(encoding='utf-8'))['summary']
            continue
        cfg = tr.ValueConfig.from_dict({**base_cfg, 'epochs': base_cfg['epochs'] * mult, 'device': args.device})
        model = widen_value_head(parent, channels, hidden) if (channels, hidden) != (1, 64) else copy.deepcopy(parent)
        log(f'probe {name}: value head {channels}x{hidden}, epochs {cfg.epochs}')
        started = perf_counter()
        result = tr.train_value(cfg, model, cycle, replay, log=print)
        rec = result['record']
        summary = {'value_channels': channels, 'value_hidden': hidden, 'epochs': cfg.epochs,
                   'params': sum(p.numel() for p in model.value_head.parameters()), 'verdict': rec['verdict'],
                   'parent_val': {k: rec['parent_val'][k] for k in ('cycle_wmse', 'replay_wmse')},
                   'best': None if rec['best'] is None else
                   {k: rec['best'][k] for k in ('step', 'cycle_wmse', 'replay_wmse', 'objective')},
                   'last': {k: rec['evaluations'][-1][k] for k in ('step', 'cycle_wmse', 'replay_wmse', 'eligible')},
                   'total_steps': rec['total_steps'], 'seconds': round(perf_counter() - started, 1)}
        d.mkdir(parents=True, exist_ok=True)
        if result['state'] is not None:
            model.load_state_dict(result['state'])
            save_checkpoint(d / 'best.pt', model)
            meta = {'stage': 'value-diag-1-probe', 'probe': name, 'model_config': asdict(model.config),
                    'parent_value_checkpoint_sha256': file_sha256(root / C5_VALUE_PATH), 'config': asdict(cfg),
                    'cycle_cache_manifest_sha256': cmeta['manifest_sha256'], 'never_canonical': True}
            (d / 'best.json').write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
        (d / 'record.json').write_text(json.dumps({'format': FORMAT, 'summary': summary, 'record': rec}, indent=1,
                                                  default=str) + '\n', encoding='utf-8')
        log(f'probe {name}: {summary["verdict"]}, best {summary["best"]}')
        out[name] = summary
    return out


# --- driver -----------------------------------------------------------------------------------------------------------

def diagnose(args, root: Path) -> dict:
    models = default_models(root)
    if args.models:
        models = {k: v for k, v in models.items() if k in set(args.models)}
    missing = [k for k, v in models.items() if not (root / v).is_file()]
    require(not missing, f'missing value checkpoints: {missing}')
    sp = json.loads((root / SELFPLAY_RECORD).read_text(encoding='utf-8'))['runs']['validation']
    require(file_sha256(root / VALIDATION_JSONL) == sp['jsonl_sha256'],
            'the validation self-play file is not the one in the LEARN-SCALE-1 selfplay record')
    sets = load_sets(root, splits=('train', 'val'))
    positions = ranking_positions(root / VALIDATION_JSONL, limit=args.max_positions)
    tasks = mistake_tasks(root / M_MANIFEST) if (root / M_MANIFEST).is_file() else []
    log(f'{len(models)} models, {len(positions)} ranking positions, {len(tasks)} mistake tasks')
    results = {}
    for name, path in models.items():
        started = perf_counter()
        model = load_value_model(root / path, args.device)
        values_of = child_value_fn(model, args.device)
        results[name] = {'path': path, 'checkpoint_sha256': file_sha256(root / path),
                         'value_head': [model.config.value_channels, model.config.value_hidden],
                         'metrics': model_metrics(model, sets, args.device),
                         'ranking': ranking_score(positions, values_of),
                         'mistakes': mistake_score(tasks, values_of) if tasks else None}
        log(f'{name}: done in {perf_counter() - started:.0f}s')
    probes = {}
    for name in PROBES:
        p = root / OUT / 'probe' / name / 'record.json'
        if p.is_file():
            probes[name] = json.loads(p.read_text(encoding='utf-8'))['summary']
    summary = {'format': FORMAT, 'inputs': {'validation_jsonl_sha256': file_sha256(root / VALIDATION_JSONL),
                                            'm_manifest_sha256': file_sha256(root / M_MANIFEST) if tasks else None,
                                            'split_record_sha256': file_sha256(root / SPLIT_RECORD)},
               'settings': {'min_visits': MIN_VISITS, 'margin': MARGIN, 'saturation': SATURATION,
                            'calibration_grid': [CAL_A[0], CAL_A[-1], CAL_B[0], CAL_B[-1]]},
               'models': results, 'probes': probes}
    out = root / OUT / 'summary.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    log(f'wrote {out}')
    print_table(summary)
    return summary


def print_table(summary: dict) -> None:
    head = f"{'model':<14}{'cyc':>8}{'cyc*':>8}{'rep':>8}{'rep*':>8}{'sat':>7}{'pair':>7}{'top1':>7}{'M-safe':>8}"
    print(head, flush=True)
    for name, r in summary['models'].items():
        m = r['metrics']
        f = lambda x: '-' if x is None else f'{x:.4f}'  # noqa: E731
        ms = (r.get('mistakes') or {}).get('all', {}).get('prefers_safe')
        print(f"{name:<14}{f(m['cycle_val']['raw']['all']['weighted_mse']):>8}"
              f"{f(m['cycle_val']['calibrated']['all']['weighted_mse']):>8}"
              f"{f(m['replay_val']['raw']['all']['weighted_mse']):>8}"
              f"{f(m['replay_val']['calibrated']['all']['weighted_mse']):>8}"
              f"{m['cycle_val']['raw']['all']['saturated']:>7.3f}"
              f"{f(r['ranking']['pairwise_acc']):>7}{f(r['ranking']['top1_agreement']):>7}{f(ms):>8}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('probe', 'diagnose', 'all'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--only', nargs='*', choices=list(PROBES), help='probe: only these probe heads')
    ap.add_argument('--models', nargs='*', help='diagnose: only these model names')
    ap.add_argument('--max-positions', type=int, default=0, help='diagnose: cap on ranking positions (0: all)')
    ap.add_argument('--root', default=str(ROOT))
    args = ap.parse_args(argv)
    root = Path(args.root)
    if args.command in ('probe', 'all'):
        probe(args, root)
    if args.command in ('diagnose', 'all'):
        diagnose(args, root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
