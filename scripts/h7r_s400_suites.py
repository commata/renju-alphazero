"""Fixed-order O1 opening suites for the S400 track (TB-V3-BUDGET-2 and R3-S400-ACTOR-1).

Builds and checks three class-distinct O1 suites of 300 openings each in one immutable order:
    1. O1-confirm-b2 (seed 202612011)
    2. O1-dev-e      (seed 202612012, excluding O1-confirm-b2)
    3. O1-dev-f      (seed 202612013, excluding O1-confirm-b2 and O1-dev-e)

All three also exclude every symmetry class from all prior H7-R suites (O0, O1, O2, O1-confirm-main,
O1-confirm-anchor, O1-dev-a..d) and every prior committed v1/v2 evaluation contract. Because the build order
is fixed and independent of which S400 contract executes first, TB-V3-BUDGET-2 and R3-S400-ACTOR-1 always
produce byte-identical suites.

    build  create all three suites and docs/h7r/suites/O1-s400-suites-record.json (never overwrites);
           requires an approved ``suites`` stage on either TB-V3-BUDGET-2 or R3-S400-ACTOR-1
    check  recompute all three suites from the recorded sources and verify exact equality and zero overlap
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / 'src', ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import h7r_dev_suites as ds  # noqa: E402
import h7r_p1 as p1  # noqa: E402
from hybrid import h7r_openings as op  # noqa: E402
from hybrid import h7r_suite_seeds_s400 as seeds  # noqa: E402

FORMAT = 'h7r-s400-suites-v1'
SUITE_DIR = ds.SUITE_DIR
SOURCE_SUITES = (*ds.SOURCE_SUITES, 'O1-dev-a', 'O1-dev-b', 'O1-dev-c', 'O1-dev-d')
SUITES = seeds.SUITE_ORDER
COUNT = 300
RULE = 'O1'
RECORD = f'{SUITE_DIR}/O1-s400-suites-record.json'
IGNORED_LATER_PREFIXES = ('R3-S400-ACTOR-ARENA-', 'R3-S400-REARENA-1-ARENA')
require = ds.require


def suite_path(label: str) -> str:
    return f'{SUITE_DIR}/O1-{label}.json'


def sources(root=ROOT) -> list[dict]:
    """All prior suites and evaluation contracts (excluding later S400-ACTOR arena contracts)."""
    root = Path(root)
    rels = [f'{SUITE_DIR}/{name}.json' for name in SOURCE_SUITES]
    for folder in ds.CONTRACT_DIRS:
        if (root / folder).exists():
            for path in sorted((root / folder).glob('*.json')):
                if path.name.startswith(IGNORED_LATER_PREFIXES):
                    continue
                rels.append(path.relative_to(root).as_posix())
    return [ds.source(root, rel) for rel in rels]


def build_suites(srcs: list[dict]) -> dict:
    """Deterministic fixed-order generation: confirm-b2 -> dev-e -> dev-f."""
    base = ds.excluded_classes(srcs)
    out, extra = {}, set()
    for label, seed in SUITES:
        require(seed in seeds.SUITE_SEEDS, f'{seed}: not a registered {seeds.POLICY} suite seed')
        body = op.build_suite(RULE, COUNT, seed, exclude_classes=base | extra, distinct_classes=True)
        body['seed_policy'] = seeds.POLICY
        out[label] = body
        extra |= {o['class_id'] for o in body['openings']}
    return {'suites': out, 'base_classes': base}


def overlaps(srcs: list[dict], suites: dict) -> dict:
    three = [m for s in srcs for m in s['moves'] if len(m) == 3]
    out = {}
    for label, body in suites.items():
        out[label] = {
            'by_source': op.overlap(body['openings'], {s['path']: s['moves'] for s in srcs if s['moves']}),
            'prefix_of_3_move_openings': op.prefix_overlap(body['openings'], three),
        }
    labels = [label for label, _ in SUITES]
    pairwise = {}
    for i, a in enumerate(labels):
        ca = {o['class_id'] for o in suites[a]['openings']}
        ha = {o['history_id'] for o in suites[a]['openings']}
        for b in labels[i + 1:]:
            cb = {o['class_id'] for o in suites[b]['openings']}
            hb = {o['history_id'] for o in suites[b]['openings']}
            pairwise[f'{a}_vs_{b}'] = {'class_id': len(ca & cb), 'history_id': len(ha & hb)}
    out['pairwise'] = pairwise
    return out


def checks(record_overlaps: dict, suites: dict) -> list[str]:
    bad = []
    for label, _ in SUITES:
        body = suites[label]
        if body['count'] != COUNT or len({o['class_id'] for o in body['openings']}) != COUNT:
            bad.append(f'O1-{label}: not {COUNT} distinct symmetry classes')
        for src_path, counts in record_overlaps[label]['by_source'].items():
            if counts['class_id'] != 0:
                bad.append(f'O1-{label} shares {counts["class_id"]} class_id(s) with {src_path}')
    for pair_key, counts in record_overlaps['pairwise'].items():
        if counts['class_id'] != 0 or counts['history_id'] != 0:
            bad.append(f'{pair_key}: overlap {counts}')
    c = seeds.conflicts()
    if any(c.values()):
        bad.append(f'seed registry conflicts: {c}')
    return bad


def _verify_authorization(by: str, root: Path) -> dict:
    """Verify that the authorizing contract has committed prepare and approved.suites == True."""
    if by == 'budget2':
        import h7r_budget2 as mod
    elif by == 'actor':
        import h7r_s400_actor as mod
    else:
        raise ValueError(f'unknown --by contract {by!r}')
    c, sha, eid = mod.load_contract(None, root, 'suites')
    mod.committed_record(root, c['output']['prepare'], 'prepare record', eid)
    return {'contract_id': c['contract_id'], 'contract_file_sha256': sha, 'experiment_sha256': eid}


def build(args, root=ROOT, log=print) -> dict:
    root = Path(root)
    auth = None if getattr(args, 'skip_auth_for_tests', False) else _verify_authorization(args.by, root)
    git = p1.git_state(root)
    for path in (root / RECORD, *(root / suite_path(label) for label, _ in SUITES)):
        require(not path.exists(), f'{path}: already exists (never overwritten; run check instead)')
    srcs = sources(root)
    built = build_suites(srcs)
    ov = overlaps(srcs, built['suites'])
    bad = checks(ov, built['suites'])
    require(not bad, f'suite checks failed: {bad}')
    suite_meta = {}
    for label, seed in SUITES:
        rel = suite_path(label)
        p1.publish(root / rel, built['suites'][label])
        suite_meta[label] = {
            'path': rel,
            'sha256': p1.file_sha256(root / rel),
            'seed': seed,
            'count': built['suites'][label]['count'],
            'distinct_classes': built['suites'][label]['distinct']['class_id'],
        }
    record = {
        'format': FORMAT,
        'seed_policy': seeds.POLICY,
        'order': [label for label, _ in SUITES],
        'authorized_by': auth,
        'git': git,
        'sources': [{'path': s['path'], 'sha256': s['sha256']} for s in srcs],
        'excluded_base_classes': len(built['base_classes']),
        'suites': suite_meta,
        'overlaps': ov,
    }
    p1.publish(root / RECORD, record)
    log(f'[s400-suites] built {list(suite_meta)} -> {RECORD}', flush=True)
    return record


def check(args=None, root=ROOT, log=print) -> dict:
    root = Path(root)
    rec_path = root / RECORD
    require(rec_path.is_file(), f'{RECORD}: missing')
    rec = json.loads(rec_path.read_text(encoding='utf-8'))
    require(rec.get('format') == FORMAT and rec.get('seed_policy') == seeds.POLICY,
            f'{RECORD}: unexpected format or seed_policy')
    require(rec.get('order') == [label for label, _ in SUITES], f'{RECORD}: unexpected suite order')
    srcs = []
    for ref in rec['sources']:
        actual = p1.file_sha256(root / ref['path'])
        require(actual == ref['sha256'], f"{ref['path']} changed since the build")
        srcs.append(ds.source(root, ref['path']))
    rebuilt = build_suites(srcs)
    ov = overlaps(srcs, rebuilt['suites'])
    bad = checks(ov, rebuilt['suites'])
    require(not bad, f'suite check failed: {bad}')
    for label, seed in SUITES:
        rel = suite_path(label)
        path = root / rel
        require(path.is_file(), f'{rel}: missing')
        actual_sha = p1.file_sha256(path)
        require(actual_sha == rec['suites'][label]['sha256'], f'{rel}: sha256 mismatch vs record')
        disk = json.loads(path.read_text(encoding='utf-8'))
        op.check_suite(disk)
        require(disk == rebuilt['suites'][label], f'{rel}: content differs from deterministic rebuild')
        require(disk['seed'] == seed, f'{rel}: seed mismatch')
    log(f'[s400-suites] check PASS ({len(SUITES)} suites verified)', flush=True)
    return {'passed': True, 'record_sha256': p1.file_sha256(rec_path), 'suites': rec['suites']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p_build = sub.add_parser('build')
    p_build.add_argument('--by', choices=('budget2', 'actor'), required=True)
    sub.add_parser('check')
    args = parser.parse_args()
    out = build(args) if args.cmd == 'build' else check(args)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
