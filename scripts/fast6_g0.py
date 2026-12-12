"""V9-FAST6-1 G0 (docs/h7r/v9/V9-FAST6-1-draft.md, section 5): the comparison rules, the shadow run and the
candidate differential.

The rules (shared by the unit tests, G0-a, and the shadow run, G0-b):
    tree    walk both trees from the root along the same paths. A node present in both must have the same move,
            player_just_moved, prior, visits and value_sum (floats bit for bit). Where both are expanded, the child
            lists (moves in order) must be equal and the walk goes on below. Where only the frozen node is expanded,
            it is an allowed omission when the node is not the root, has one visit, the lazy node has no children,
            and every frozen child has 0 visits; the walk stops there. Anything else is a mismatch.
    stats   simulations, root_prior, value_calls, exact_leaves, terminal_leaves, black / white leaves and value sums
            equal (floats bit for bit); value_seconds (elapsed time) and the lazy-only fields not compared;
            nn_calls(frozen) - nn_calls(lazy) = policy calls the omitted expansions made (an omitted node with
            children, under the policy prior: one call each; an empty candidate list makes none);
            prior_fallbacks(lazy) <= prior_fallbacks(frozen); skipped_expansions = allowed omissions.

shadow (G0-b, desktop, real models): a TB-V3 / fast5 process (fast6 not installed). Each position of
``docs/h7/h7_timing_positions.json`` is played once by the arena-budget agent (``tb_v3_fast5``) and once by the S400
agent (``h7c_budget.make_budget_agent(8, ...)``). Every tree search runs the frozen loop (whose answer the agent
gets) and the lazy loop with the counted native generator injected (``puct_value_lazy._search_lazy``), compared by
the rules above; per search the counted calls must equal the lazy loop's non-root expansions (deferred plus
childless re-expansions; 0 is allowed), and over the run at least one call must be answered by the native code
itself. Every candidate call of the frozen loop is also answered by the native code on the same state and compared;
those positions are written (deduplicated, sorted, gzip) as G0-c's tree input, with their SHA-256 in the record.

candidates (G0-c, CPU, no model): 200,000 random positions, the corpus files, and G0-b's tree positions (their
SHA-256 must be the one in the G0-b record). Random position ``i`` has its own generator seeded by (8707, i), so the
sample does not depend on chunks or workers: it draws its stratum once (5-150 stones with the side to play by a coin,
a quarter with crowded black shapes) and then plays to exactly that count, a move that would end the game being put
back and another drawn (no stratum is redrawn). Exactly a tenth of the indices, drawn in advance, are also compared
at another (limit, radius). Per position the native result (``rt30.fast6.search_candidates``), the frozen function
with the fast modes off and the frozen function in a fast5 process must be the same list.

    python -u scripts/fast6_g0.py shadow --workers 8 --device cuda --positions-out runs/v9/fast6/g0_tree.jsonl.gz \
        --jsonl runs/v9/fast6/g0_shadow.jsonl --output docs/h7r/v9/V9-FAST6-1/g0_shadow.json
    python -u scripts/fast6_g0.py candidates --workers 8 --tree-positions runs/v9/fast6/g0_tree.jsonl.gz \
        --shadow-record docs/h7r/v9/V9-FAST6-1/g0_shadow.json --output docs/h7r/v9/V9-FAST6-1/g0_candidates.json
Official runs: a clean tree, the default inputs and sizes, the canonical models on CUDA, the fast6 sources and a fresh
tree core build checked before the run, and nothing of them (git state, tool, inputs, runtime identity) changed by
its end. Any other run (``--allow-dirty``, ``--stand-in``, ``--stride``, ``--limit``, other inputs or sizes) is a
practice run: verdict NOT_OFFICIAL and exit code 1. Resume rows carry the run's fingerprint, git state and practice
reasons included, so a practice row never counts in an official run.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import ctypes
import gzip
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SHADOW_FORMAT = 'v9-fast6-g0-shadow-v1'
CANDIDATES_FORMAT = 'v9-fast6-g0-candidates-v1'
SEED = 8707  # as h7_timing / fast5 G0: agent seeds and random positions derive from it (no game is trained on)
RANDOM_POSITIONS = 200_000
RANDOM_CHUNK = 500  # random index i is in chunk i // RANDOM_CHUNK (the sample itself does not depend on it)
ALTERNATE_LIMITS, ALTERNATE_RADII = (1, 40), (0, 3)
ENGINE_LIMIT, ENGINE_RADIUS = 20, 2
C_LONG_MAX = 2 ** (8 * ctypes.sizeof(ctypes.c_long) - 1) - 1  # the C side reads limit / radius as a long
TIMING_POSITIONS = 'docs/h7/h7_timing_positions.json'
CORPUS = ('docs/h7/h7_timing_positions.json', 'docs/h7/h7_e4v2_costtest_positions.json')
BUDGETS = ('arena', 's400')
MAX_STORED = 20
_WORKER: dict = {}
TOOL_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # this file as the process imported it

STAT_FIELDS = ('simulations', 'value_calls', 'exact_leaves', 'terminal_leaves', 'black_leaves', 'black_value_sum',
               'white_leaves', 'white_value_sum')
NODE_FIELDS = ('move', 'player_just_moved', 'prior', 'visits', 'value_sum')


def _bits(value):
    """A value with floats replaced by their IEEE-754 bytes (so 0.0 and -0.0 differ, as they must here)."""
    if isinstance(value, float):
        return struct.pack('<d', value)
    if isinstance(value, dict):
        return {k: _bits(v) for k, v in value.items()}
    return value


def compare_trees(frozen_root, lazy_root) -> dict:
    """Walk both trees (see the module doc): {'nodes', 'omitted', 'omitted_policy_nodes', 'mismatches'}."""
    out = {'nodes': 0, 'omitted': 0, 'omitted_policy_nodes': 0, 'mismatches': []}
    stack = [(frozen_root, lazy_root, ())]
    while stack:
        a, b, path = stack.pop()
        out['nodes'] += 1
        diff = [f for f in NODE_FIELDS if _bits(getattr(a, f)) != _bits(getattr(b, f))]
        if diff:
            out['mismatches'].append({'path': list(path), 'fields': diff})
            continue
        if a.expanded and b.expanded:
            if [c.move for c in a.children] != [c.move for c in b.children]:
                out['mismatches'].append({'path': list(path), 'fields': ['children']})
                continue
            stack.extend((ca, cb, path + (ca.move,)) for ca, cb in zip(a.children, b.children))
        elif a.expanded:
            if a.parent is None or a.visits != 1 or b.children or any(c.visits for c in a.children):
                out['mismatches'].append({'path': list(path), 'fields': ['omission']})
                continue
            out['omitted'] += 1
            out['omitted_policy_nodes'] += bool(a.children)
        elif b.expanded or a.children or b.children:
            out['mismatches'].append({'path': list(path), 'fields': ['expanded']})
    return out


def compare_stats(frozen, lazy, tree: dict, prior: str) -> list[str]:
    """Names of the failed stats checks (empty when the stats agree under the rules above)."""
    bad = [f for f in STAT_FIELDS if _bits(getattr(frozen, f)) != _bits(getattr(lazy, f))]
    if _bits(frozen.root_prior) != _bits(lazy.root_prior):
        bad.append('root_prior')
    saved = tree['omitted_policy_nodes'] if prior == 'policy' else 0
    if frozen.nn_calls - lazy.nn_calls != saved:
        bad.append('nn_calls')
    if lazy.prior_fallbacks > frozen.prior_fallbacks:
        bad.append('prior_fallbacks')
    if getattr(lazy, 'skipped_expansions', None) != tree['omitted']:
        bad.append('skipped_expansions')
    return bad


def root_of(children):
    """The root node of a search, from the root children it returned."""
    return children[0].parent


# --- shared record helpers (G0 / G1 / G2) -------------------------------------------------------------------------

def encode(moves) -> str:
    """A move list as hex bytes (row * 15 + col per move)."""
    return bytes(r * 15 + c for r, c in moves).hex()


def decode(text: str) -> list[tuple[int, int]]:
    return [divmod(b, 15) for b in bytes.fromhex(text)]


def replay(moves):
    from renju import Game

    game = Game()
    for move in moves:
        game.play(*move)
    return game


def runtime_identity() -> dict:
    """What every fast6 gate record carries about the runtime under test (``check_fast6_evidence`` reads it)."""
    from analysis import tb_v3, tb_v3_fast5, tb_v3_fast6
    from rt30 import fast6
    from rt30.treecore import build
    info = build.build_info() or {}
    return {'engine_hash': tb_v3.ENGINE_HASH, 'runtime_hash': tb_v3_fast6.runtime_hash('cuda'),
            'fast5_runtime_hash': tb_v3_fast5.runtime_hash('cuda'), 'fast6_sources': tb_v3_fast6.FAST6_SOURCES,
            'tree_core_build': {'sources': info.get('sources'), 'modules': info.get('modules'),
                                'loaded': fast6.LOADED_SHA256,  # the binary as this process loaded it
                                'python': info.get('python'), 'compiler': info.get('compiler_version')}}


def git_state() -> dict:
    from scripts.run_mcts_v8_benchmark import _git_commit, _git_dirty

    return {'git_commit': _git_commit(), 'git_dirty': _git_dirty()}


def canonical_models(policy_checkpoint, value_checkpoint) -> dict:
    """The four SHA-256 of the model pair (keyed as ``tb_v3.MODELS``); ValueError unless they are the canonical ones."""
    from analysis import tb_v3, tb_v3_net

    models = tb_v3_net.model_identity(policy_checkpoint, value_checkpoint)
    if models != tb_v3.MODELS:
        raise ValueError(f'the fast6 gates run the canonical models (tb_v3.MODELS), not {models}')
    return models


def read_jsonl(path: Path | None, fingerprint: dict, key) -> dict:
    """Rows of a resume file by ``key(row)``. Only a torn last line (no newline after it and not a whole JSON row)
    is skipped: that task runs again and ``append_jsonl`` cuts the piece off first; a whole last row without its
    newline counts. A damaged line before it, a row of another fingerprint, two different rows under one key, or a
    void marker (``void_journal``: something the run depends on changed while it ran) are refused (ValueError)."""
    done = {}
    if path is not None and void_mark(path).exists():
        raise ValueError(f'{path} was voided ({void_mark(path).read_text(encoding="utf-8").strip()}); use another file')
    if path is None or not path.exists():
        return done
    text = path.read_text(encoding='utf-8')
    lines = text.split('\n')
    for number, line in enumerate(lines, 1):
        if not line:
            if number != len(lines):
                raise ValueError(f'{path}:{number}: an empty line inside the file')
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):  # torn: no newline after it
                continue
            raise ValueError(f'{path}:{number}: a damaged line inside the file') from None
        if isinstance(row, dict) and row.get('void'):
            raise ValueError(f'{path}:{number}: this resume file was voided ({row.get("reasons")}); use another file')
        if not isinstance(row, dict) or row.get('fingerprint') != fingerprint:
            raise ValueError(f'{path} has rows of another run (fingerprint); use another file')
        k = key(row)
        if k in done and done[k] != row:
            raise ValueError(f'{path}:{number}: two different rows for {k!r}')
        done[k] = row
    return done


def _repair_tail(path: Path) -> None:
    """A last line without its newline: a whole JSON row gets its newline, a torn piece is cut off. Only the last
    byte is read unless the tail needs repair."""
    with path.open('rb') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            return
        handle.seek(-1, 2)
        if handle.read(1) == b'\n':
            return
        data = path.read_bytes()
    start = data.rfind(b'\n') + 1
    try:
        json.loads(data[start:])
    except ValueError:
        with path.open('r+b') as handle:
            handle.truncate(start)
    else:
        with path.open('ab') as handle:
            handle.write(b'\n')


def append_jsonl(path: Path | None, row: dict) -> None:
    """One row and its newline; the tail is repaired first (``_repair_tail``: a run stopped mid-write)."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _repair_tail(path)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row) + '\n')
        handle.flush()


def write_record(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(payload, indent=1) + '\n')


def official(verdict: str, reasons: list, dirty, practice=()) -> tuple[str, list]:
    """The verdict of an official run, or NOT_OFFICIAL with the reasons (a dirty tree, any practice reason)."""
    extra = list(practice)
    if dirty is not False:
        extra.insert(0, 'dirty tree or no git')
    if extra:
        return 'NOT_OFFICIAL', reasons + [f'practice run: {why}' for why in extra]
    return verdict, reasons


def check_runtime_files(parser) -> None:
    """The fast6 sources and a fresh tree core of them, before a gate starts (``tb_v3_fast6``'s own checks)."""
    from analysis import tb_v3_fast6
    from rt30 import fast6

    if not fast6.available():
        parser.error('python -m rt30.treecore.build first (run in src/)')
    try:
        tb_v3_fast6.check_sources()
        tb_v3_fast6.check_build()
    except RuntimeError as exc:
        parser.error(str(exc))


def read_input(path) -> tuple[bytes, str]:
    """An input file read once: its bytes (the tool builds its work from these) and their SHA-256 (what the
    fingerprint and the run state name), so the two cannot come from different contents."""
    data = Path(path).read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def run_state(paths, known: dict | None = None) -> dict:
    """What must not change between the start and the end of an official run: git, the runtime identity, the tree
    core file on disk, the SHA-256 of the tool and of each input file. ``known`` gives the SHA-256 of an input as
    it was read for the work (``read_input``): a file changed after that read differs at the next check."""
    from rt30.treecore import build
    from scripts.run_mcts_v8_benchmark import file_sha256

    known = {str(k): v for k, v in (known or {}).items()}
    return {**git_state(), 'runtime': runtime_identity(), 'tree_core_file': file_sha256(build.module_path()),
            'code': code_identity(),
            'files': {str(p): known[str(p)] if str(p) in known else
                      (file_sha256(Path(p)) if Path(p).is_file() else None) for p in paths}}


def changed_during(before: dict, after: dict) -> list[str]:
    return [f'{key} changed during the run' for key in before if before[key] != after.get(key)]


def model_files(policy_checkpoint, value_checkpoint) -> list[Path]:
    """The four files of the model pair (``tb_v3_net.model_identity``): each policy / value ``.pt`` and its JSON."""
    policy, value = Path(policy_checkpoint), Path(value_checkpoint)
    return [policy, policy.with_suffix('.json'), value, value.with_name('best.json')]


class RunChanged(RuntimeError):
    """Something an official run depends on changed while it ran; its resume file is voided."""


def void_mark(path: Path) -> Path:
    return path.with_name(path.name + '.void')


def void_journal(path: Path | None, fingerprint: dict, reasons: list[str]) -> None:
    """Mark a resume file as never to be resumed: first a ``<file>.void`` file (whole, or not at all, so a stop
    while marking cannot leave a piece ``read_jsonl`` would take for a torn row), then a marker row in the file.
    ``read_jsonl`` refuses the file when either is there."""
    if path is None:
        return
    mark = void_mark(path)
    mark.parent.mkdir(parents=True, exist_ok=True)
    temporary = mark.with_name(mark.name + '.tmp')
    temporary.write_text(json.dumps(reasons) + '\n', encoding='utf-8')
    temporary.replace(mark)
    append_jsonl(path, {'void': True, 'fingerprint': fingerprint, 'reasons': reasons})


def check_unchanged(path: Path | None, fingerprint: dict, before: dict, inputs, known=None, rows=(),
                    worker=None) -> None:
    """Before rows are kept: each row ran in a worker on the expected identity (``worker``: the runtime hash, the
    loaded tree core, the code on disk at the worker's start, the tools and the models it loaded) and the files on
    disk are still those of ``before``; otherwise the resume file is voided (RunChanged). ``known`` is not used: the
    state taken now always reads the disk (only ``before`` is built from the bytes the work was made of)."""
    changed = [] if worker is None else [f"a worker ran on {row.get('worker')}, not {worker}"
                                         for row in rows if row.get('worker') != worker][:1]
    changed += _changed_now(before, inputs)
    if changed:
        void_journal(path, fingerprint, changed)
        raise RunChanged(changed)


def finish_state(path: Path | None, fingerprint: dict, before: dict, inputs, known=None) -> list[str]:
    """The run state at the end, read from the disk (``known`` is not used, as in ``check_unchanged``); a change
    voids the resume file too."""
    changed = _changed_now(before, inputs)
    if changed:
        void_journal(path, fingerprint, changed)
    return changed


def _changed_now(before: dict, inputs) -> list[str]:
    """``changed_during`` against the state read now; a state that cannot be read (a file of the runtime, the
    code or the build gone) counts as a change, so the resume file is voided before the error is reported."""
    try:
        now = run_state(inputs)
    except Exception as exc:  # noqa: BLE001 - any failure to read the state voids the run
        return [f'the run state could not be read: {type(exc).__name__}: {exc}']
    return changed_during(before, now)


_CODE: dict = {}


def code_identity() -> dict:
    """The runtime code on disk: the SHA-256 of every fast5 and fast6 source, of the two runtime identity files and
    of the native VCF core module file. A worker reads it once when it starts (``worker_identity``); the run state
    reads it at every check."""
    from analysis import tb_v3_fast5, tb_v3_fast6
    from rt30 import fast5
    from scripts.run_mcts_v8_benchmark import file_sha256

    paths = sorted({*tb_v3_fast5.FAST5_SOURCES, *tb_v3_fast6.FAST6_SOURCES, 'src/analysis/tb_v3_fast5.py',
                    'src/analysis/tb_v3_fast6.py'})
    vcf = getattr(fast5._native, '__file__', None)
    return {'sources': {p: file_sha256(ROOT / p) for p in paths}, 'vcf_core_file': file_sha256(vcf) if vcf else None}


def worker_identity(models) -> dict:
    """What a worker ran on, read in the worker: the fast6 runtime hash, the tree core binary it loaded, the
    runtime code on disk when it started (``code_identity``, read once per process), this tool as it imported it,
    and the models (``load_models_checked``; 'stand-in' for tests)."""
    from analysis import tb_v3_fast6
    from rt30 import fast6

    if not _CODE:
        _CODE.update(code_identity())
    return {'runtime_hash': tb_v3_fast6.runtime_hash('cuda'), 'loaded': fast6.LOADED_SHA256, 'code': dict(_CODE),
            'tool_sha256': TOOL_SHA256, 'models': models}


def expected_worker(fingerprint: dict, models, code: dict) -> dict:
    """``code``: ``code_identity()`` as the parent read it at the start."""
    return {'runtime_hash': fingerprint['runtime_hash'], 'loaded': fingerprint['tree_core_build']['loaded'],
            'code': code, 'tool_sha256': fingerprint['tool_sha256'], 'models': models}


def check_resumed(done: dict, worker: dict) -> None:
    """Rows taken from a resume file ran in workers on the expected identity too (ValueError otherwise)."""
    for key, row in done.items():
        if row.get('worker') != worker:
            raise ValueError(f'resumed row {key!r} ran in a worker on {row.get("worker")}, not {worker}; '
                             'use another file')


def _link_chain(path) -> list:
    """Every symbolic link the kernel follows to reach the path, in order: its name, device, inode, status-change
    time and target. Components are taken left to right as path resolution does: a link is expanded where it is
    met and a later ``..`` leaves the directory the link led to (not the lexical parent). A link swapped and put
    back changes its inode or its status-change time, as a file does."""
    out, hops = [], 0
    pending = list(Path(os.path.join(os.getcwd(), path)).parts[1:])  # no lexical '..' folding
    current = '/'
    while pending:
        name = pending.pop(0)
        if name in ('', '.'):
            continue
        if name == '..':
            current = os.path.dirname(current) or '/'
            continue
        step = os.path.join(current, name)
        try:
            st = os.lstat(step)
        except OSError:
            out.append((step, None))
            current = step
            continue
        if st.st_mode & 0o170000 != 0o120000:
            current = step
            continue
        hops += 1
        if hops > 40:
            raise RuntimeError(f'too many symbolic links under {path}')
        target = os.readlink(step)
        out.append((step, st.st_dev, st.st_ino, st.st_ctime_ns, target))
        parts = list(Path(target).parts)
        if os.path.isabs(target):
            current, parts = '/', parts[1:]
        pending = parts + pending
    return out


def _model_stats(policy_checkpoint, value_checkpoint) -> list:
    """Device, inode, size, modification time and status-change time (ns) of the four model files, and the same
    for every symbolic link on their paths (``_link_chain``). A write changes the size or the times; a replacement
    changes the inode; putting a file or a link back by rename or link changes that inode's status-change time,
    which a user cannot set. A metadata change (access time restored with utime, a hard link added or removed,
    permissions, extended attributes) moves the status-change time too, so it is refused as well."""
    out = []
    for path in model_files(policy_checkpoint, value_checkpoint):
        try:
            st = path.stat()
            out.append((str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        except OSError:
            out.append((str(path), None))
        out.append(_link_chain(path))
    return out


def load_models_checked(policy_checkpoint, value_checkpoint, device):
    """Load the model pair. The four files' SHA-256 and their stat (``_model_stats``, with the status-change time)
    are read just before and just after the load and must agree: a file written, replaced, or replaced and put
    back during the load is refused, so the reported SHA-256 are those of the bytes the loaders read. (The loaders
    are frozen and read by path. Swapping a parent directory and putting it back is outside this check.)"""
    from analysis import tb_v3_net
    from scripts import run_mcts_v8_benchmark as benchmark

    stats = _model_stats(policy_checkpoint, value_checkpoint)
    before = tb_v3_net.model_identity(policy_checkpoint, value_checkpoint)
    policy, leaf = benchmark.load_policy(policy_checkpoint), benchmark.load_value(value_checkpoint, device)
    if (tb_v3_net.model_identity(policy_checkpoint, value_checkpoint) != before
            or _model_stats(policy_checkpoint, value_checkpoint) != stats):
        raise RuntimeError('a model file was written or replaced while the worker loaded it')
    return policy, leaf, before


# --- G0-b: the shadow run -----------------------------------------------------------------------------------------

def new_shadow_stats() -> dict:
    return {'searches': 0, 'simulations': 0, 'move_mismatch': 0, 'tree_mismatch': 0, 'stats_mismatch': 0,
            'counter_mismatch': 0, 'candidate_mismatch': 0, 'frozen_candidate_calls': 0, 'frozen_calls_native': 0,
            'frozen_calls_fallback': 0, 'lazy_candidate_calls': 0, 'lazy_native': 0, 'lazy_fallback': 0,
            'omitted': 0, 'omitted_policy_nodes': 0, 'nn_calls_frozen': 0, 'nn_calls_lazy': 0, 'value_calls': 0,
            'mismatch_count': 0, 'mismatches': [], 'positions': set()}


SHADOW_COUNTS = [k for k in new_shadow_stats() if k not in ('mismatches', 'positions')]


def _problem(acc, item) -> None:
    acc['mismatch_count'] += 1
    if len(acc['mismatches']) < MAX_STORED:
        acc['mismatches'].append(item)


def shadow_search(acc: dict):
    """A stand-in for ``analysis.mcts_v8.search_tree_puct_value``: the frozen loop answers; the lazy loop with the
    counted native generator runs on the same input and is compared (the contract's section 5, G0-b)."""
    from analysis import puct_value_v1
    from analysis.puct_value_lazy import PUCTLazyStats, _search_lazy
    from analysis.puct_value_v1 import PUCTValueStats
    from rt30 import fast6

    def search(game, root_moves, simulations, *, c_puct, prior, policy=None, leaf_value=None, candidate_limit,
               neighborhood_radius, priority_top_k, random=None, stats=None):
        frozen_stats = stats if stats is not None else PUCTValueStats()
        lazy_stats = PUCTLazyStats(**asdict(frozen_stats))  # the same counters before this search
        nn_before, value_before = frozen_stats.nn_calls, frozen_stats.value_calls
        where = encode(game.history)

        def recorder(state, limit, radius):
            out = fast6.FROZEN_CANDIDATES(state, limit, radius)
            native = fast6.candidates_native(state, limit, radius)
            acc['frozen_candidate_calls'] += 1
            acc['frozen_calls_fallback' if native is None else 'frozen_calls_native'] += 1
            if native is not None and native != out:
                acc['candidate_mismatch'] += 1
                _problem(acc, {'kind': 'candidates', 'moves': encode(state.history), 'limit': limit,
                               'radius': radius, 'frozen': out, 'native': native})
            if type(limit) is int and type(radius) is int:
                acc['positions'].add((encode(state.history), limit, radius))
            return out

        saved = puct_value_v1._search_candidates_v321
        puct_value_v1._search_candidates_v321 = recorder
        try:
            chosen, children = fast6.FROZEN_SEARCH(
                game, root_moves, simulations, c_puct=c_puct, prior=prior, policy=policy, leaf_value=leaf_value,
                candidate_limit=candidate_limit, neighborhood_radius=neighborhood_radius,
                priority_top_k=priority_top_k, random=random, stats=frozen_stats)
        finally:
            puct_value_v1._search_candidates_v321 = saved
        counter = {'calls': 0, 'native': 0, 'fallback': 0}

        def counted(state, limit, radius):
            counter['calls'] += 1
            native = fast6.candidates_native(state, limit, radius)
            if native is None:
                counter['fallback'] += 1
                return fast6.FROZEN_CANDIDATES(state, limit, radius)
            counter['native'] += 1
            return native

        lazy_move, lazy_children = _search_lazy(
            game, root_moves, simulations, c_puct=c_puct, prior=prior, policy=policy, leaf_value=leaf_value,
            candidate_limit=candidate_limit, neighborhood_radius=neighborhood_radius, stats=lazy_stats,
            candidates=counted)
        tree = compare_trees(root_of(children), root_of(lazy_children))
        bad = compare_stats(frozen_stats, lazy_stats, tree, prior)
        expansions = lazy_stats.deferred_expansions + lazy_stats.childless_reexpansions
        acc['searches'] += 1
        acc['simulations'] += simulations
        acc['lazy_candidate_calls'] += counter['calls']
        acc['lazy_native'] += counter['native']
        acc['lazy_fallback'] += counter['fallback']
        acc['omitted'] += tree['omitted']
        acc['omitted_policy_nodes'] += tree['omitted_policy_nodes']
        acc['nn_calls_frozen'] += frozen_stats.nn_calls - nn_before
        acc['nn_calls_lazy'] += lazy_stats.nn_calls - nn_before
        acc['value_calls'] += frozen_stats.value_calls - value_before
        if lazy_move != chosen:
            acc['move_mismatch'] += 1
            _problem(acc, {'kind': 'move', 'moves': where, 'frozen': chosen, 'lazy': lazy_move})
        if tree['mismatches']:
            acc['tree_mismatch'] += 1
            _problem(acc, {'kind': 'tree', 'moves': where, 'simulations': simulations,
                           'first': tree['mismatches'][:5]})
        if bad:
            acc['stats_mismatch'] += 1
            _problem(acc, {'kind': 'stats', 'moves': where, 'fields': bad})
        if counter['calls'] != expansions:
            acc['counter_mismatch'] += 1
            _problem(acc, {'kind': 'counter', 'moves': where, 'calls': counter['calls'], 'expansions': expansions})
        return chosen, children

    return search


def _check_clean(when: str) -> None:
    from rt30 import fast6

    if not fast6.frozen_bindings() or fast6.installed_parts():
        raise RuntimeError(f'fast6 G0-b: the frozen bindings are not in place {when}')


def make_s400_agent(seed: int):
    """S400 (``h7c_budget.budget(8)``) on the worker's models, the budget checked."""
    w = _WORKER
    if w['stand_in']:
        from analysis import tb_v2_value, tb_v3
        from analysis.mcts_v8_agent import MCTSV8Agent
        from analysis.tb_v2_value_e4v2 import E4v2AttackAgent
        from h7c_budget import budget

        base = MCTSV8Agent(seed=seed, root_policy=w['policy'], leaf_value=w['leaf'],
                           **{**tb_v2_value.TB_V2_VALUE, **budget(8)}, **tb_v2_value.ENGINE_OPTIONS)
        agent = E4v2AttackAgent(base, attack=True, config=tb_v3.ATTACK)
    else:
        import h7c_arena as ar
        from h7c_budget import make_budget_agent

        # make_budget_agent takes its models from h7c_arena's per-process cache (``_loaded``), which would load
        # the files again by path. Put the worker's checked models there first, so the S400 agent runs on the
        # models the worker identity names, and confirm it does.
        ar._MODELS[('p', w['policy_checkpoint'])] = w['policy']
        ar._MODELS[('v', w['value_checkpoint'], w['device'])] = w['leaf']
        agent = make_budget_agent(8, w['policy_checkpoint'], w['value_checkpoint'], seed, w['device'])
        base = getattr(agent, 'base', agent)
        if base.root_policy is not w['policy'] or base.leaf_value is not w['leaf']:
            raise RuntimeError('the S400 agent does not run on the models the worker checked')
    check_budget(agent, 400, 800)
    return agent


def check_budget(agent, simulations: int, tactical: int) -> None:
    base = getattr(agent, 'base', agent)
    got = (getattr(base, 'simulations', None), getattr(base, 'tactical_simulations', None))
    if got != (simulations, tactical):
        raise RuntimeError(f'the agent runs {got} simulations, wanted ({simulations}, {tactical})')


def _init_shadow(policy_checkpoint, value_checkpoint, device, stand_in) -> None:
    from analysis import tb_v2_runtime, tb_v3_fast5

    tb_v2_runtime.install()
    tb_v3_fast5.install()
    _check_clean('after the worker start')
    _WORKER.update(policy_checkpoint=policy_checkpoint, value_checkpoint=value_checkpoint, device=device,
                   stand_in=stand_in)
    if stand_in:
        from tests.test_h7_timing import FACTORIES
        _WORKER.update(policy=FACTORIES['policy'], leaf=FACTORIES['leaf'], identity=worker_identity('stand-in'))
    else:
        policy, leaf, models = load_models_checked(policy_checkpoint, value_checkpoint, device)
        _WORKER.update(policy=policy, leaf=leaf, identity=worker_identity(models))


def shadow_task(task: dict) -> dict:
    from analysis import mcts_v8, tb_v3_fast5, tb_v3_runtime
    from scripts.run_mcts_v8_benchmark import derive_seed

    w, acc = _WORKER, new_shadow_stats()
    _check_clean('before a position')
    saved = mcts_v8.search_tree_puct_value
    mcts_v8.search_tree_puct_value = shadow_search(acc)
    try:
        for budget in task['budgets']:
            game = replay(task['moves'])
            seed = derive_seed(SEED, 'fast6-g0', task['id'], budget)
            if budget == 's400':
                agent = make_s400_agent(seed)
            elif w['stand_in']:
                agent = tb_v3_runtime._build(w['policy'], w['leaf'], seed)
            else:
                agent = tb_v3_fast5.make_tb_v3_fast5_agent(w['policy'], w['leaf'], seed, w['policy_checkpoint'],
                                                           w['value_checkpoint'])
            if not game.done:
                agent.select_move(game)
    finally:
        mcts_v8.search_tree_puct_value = saved
    _check_clean('after a position')
    positions = sorted(acc.pop('positions'))
    return {'id': task['id'], **acc, 'positions': [list(p) for p in positions], 'worker': w['identity']}


def _shadow_chunk(tasks):
    return [shadow_task(t) for t in tasks]


def summarize_shadow(rows: list[dict]) -> dict:
    total = {k: sum(r[k] for r in rows) for k in SHADOW_COUNTS}
    reasons = [f'{total[k]} {k}' for k in ('move_mismatch', 'tree_mismatch', 'stats_mismatch', 'counter_mismatch',
                                           'candidate_mismatch') if total[k]]
    if not total['searches']:
        reasons.append('no tree search ran')
    if not total['lazy_native']:
        reasons.append('the native generator answered no candidate call of the lazy loop')
    return {'positions': len(rows), **total, 'verdict': 'G0B_FAIL' if reasons else 'G0B_PASS',
            'reasons': reasons or ['every tree search and candidate call agreed']}


def write_positions(path: Path, rows: list[dict]) -> tuple[str, int]:
    """G0-c's tree input: the distinct (moves, limit, radius) of every frozen candidate call, sorted, gzip with a
    zero timestamp; returns its SHA-256 and the count."""
    items = sorted({tuple(p) for r in rows for p in r['positions']})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'xb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as handle:
        for moves, limit, radius in items:
            handle.write((json.dumps({'m': moves, 'limit': limit, 'radius': radius}) + '\n').encode())
    return hashlib.sha256(path.read_bytes()).hexdigest(), len(items)


def run_shadow(args, parser) -> int:
    from analysis import tb_v3_runtime
    from hybrid.progress import Progress, run_chunks
    from scripts.h7_timing import restore_fast_mode
    from scripts.run_mcts_v8_benchmark import file_sha256

    check_runtime_files(parser)
    if args.positions_out.exists():
        parser.error(f'{args.positions_out} exists')
    device = tb_v3_runtime.device_kind(args.device)
    if device != 'cuda' and not args.stand_in:
        parser.error('G0-b runs the value on CUDA')
    git = git_state()
    if git['git_dirty'] is not False and not args.allow_dirty:
        parser.error('the tree has uncommitted changes (or git is unavailable): an official G0-b needs a clean tree')
    if args.stride < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--stride and --limit are at least 1')
    positions_bytes, positions_sha = read_input(args.positions)
    every = json.loads(positions_bytes.decode('utf-8'))['positions']
    positions = every[::args.stride][:args.limit]
    tasks = [{'id': p['id'], 'moves': p['moves'], 'budgets': list(BUDGETS)} for p in positions]
    if len({t['id'] for t in tasks}) != len(tasks):
        parser.error(f'{args.positions} has repeated position ids')
    try:
        models = 'stand-in' if args.stand_in else canonical_models(args.policy_checkpoint, args.value_checkpoint)
    except ValueError as exc:
        parser.error(str(exc))
    practice = [why for why, on in (
        ('--allow-dirty', args.allow_dirty), ('--stand-in models', args.stand_in),
        (f'device {device}', device != 'cuda'), (f'--stride {args.stride}', args.stride != 1),
        (f'--limit {args.limit}', args.limit is not None),
        ('positions other than ' + TIMING_POSITIONS,
         positions_sha != file_sha256(ROOT / TIMING_POSITIONS))) if on]
    fp = {'format': SHADOW_FORMAT, 'tool_sha256': TOOL_SHA256, **runtime_identity(),
          'positions_sha256': positions_sha, 'stride': args.stride, 'limit': args.limit,
          'budgets': list(BUDGETS), 'seed': SEED, 'stand_in': args.stand_in, 'models': models,
          'device': device, **git, 'practice': practice}
    inputs = [Path(__file__), args.positions,
              *(() if args.stand_in else model_files(args.policy_checkpoint, args.value_checkpoint))]
    known = {Path(__file__): TOOL_SHA256, args.positions: positions_sha}
    before = run_state(inputs, known)
    worker = expected_worker(fp, models, before['code'])
    try:
        done = read_jsonl(args.jsonl, fp, lambda r: r['id'])
        check_resumed(done, worker)
    except ValueError as exc:
        parser.error(str(exc))
    todo = [t for t in tasks if t['id'] not in done]
    print(f'[fast6-g0b] {len(tasks)} positions x {len(BUDGETS)} budgets, {len(tasks) - len(todo)} done, '
          f'workers {args.workers}', flush=True)

    def keep(_, rows):
        check_unchanged(args.jsonl, fp, before, inputs, known, rows, worker)
        for row in rows:
            row = {**row, 'fingerprint': fp}
            done[row['id']] = row
            if row['mismatch_count']:
                print(f"[fast6-g0b] MISMATCH at {row['id']}: {row['mismatch_count']}", flush=True)
            append_jsonl(args.jsonl, row)

    progress = Progress('fast6-g0b', len(todo), 'positions')
    init = (args.policy_checkpoint, args.value_checkpoint, args.device, args.stand_in)
    try:
        if args.workers > 1 and todo:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn'),
                                     initializer=_init_shadow, initargs=init) as pool:
                run_chunks(pool, _shadow_chunk, [[t] for t in todo], progress, len, unit_name='positions',
                           on_result=keep)
        else:
            with restore_fast_mode():
                _init_shadow(*init)
                for i, t in enumerate(todo):
                    keep(i, _shadow_chunk([t]))
                    progress.update(1)
    except RunChanged as exc:
        print(f'[fast6-g0b] STOPPED: {exc.args[0]}; {args.jsonl} is voided, run again with new files', flush=True)
        return 1
    rows = [done[t['id']] for t in tasks]
    result = summarize_shadow(rows)
    sha, count = write_positions(args.positions_out, rows)
    changed = finish_state(args.jsonl, fp, before, inputs, known)
    verdict, reasons = official(result['verdict'], result['reasons'], git['git_dirty'], practice + changed)
    payload = {'format': SHADOW_FORMAT, **git, 'fingerprint': fp, **runtime_identity(), **result,
               'verdict': verdict, 'reasons': reasons, 'practice': practice + changed,
               'positions_in_input': len(every),
               'tree_positions': {'file': str(args.positions_out), 'sha256': sha, 'count': count},
               'mismatch_rows': [m for r in rows for m in r['mismatches']][:50],
               'per_position': [{k: r[k] for k in ('id', 'searches', 'lazy_candidate_calls', 'mismatch_count')}
                                for r in rows]}
    print(json.dumps({k: payload[k] for k in ('verdict', 'reasons', 'searches', 'lazy_native', 'lazy_fallback',
                                              'tree_positions')}, indent=1), flush=True)
    write_record(args.output, payload)
    return 0 if verdict == 'G0B_PASS' else 1


# --- G0-c: the candidate differential -----------------------------------------------------------------------------

def random_position(rng: Random):
    """An unfinished position of the stratum drawn first: 5-150 stones, each count equally likely (so black and white
    to play alike: an even count is black to play), a quarter with crowded black shapes. The stratum is drawn once;
    a move that would end the game (a five, or no legal move left) is put back and another drawn, and only a dead
    end restarts the same stratum."""
    from renju import EMPTY, SIZE, WHITE, Game
    from search.mcts import _is_legal_for_player

    crowded = rng.random() < 0.25
    stones = rng.randint(5, 150)
    while True:
        game = Game()
        game.play(SIZE // 2, SIZE // 2)
        while len(game.history) < stones:
            player = game.to_play
            moves = []
            if crowded and player == WHITE and rng.random() < 0.6:
                moves = [(r, c) for r in (0, 1, 13, 14) for c in range(SIZE) if game.board[r][c] == EMPTY]
            elif rng.random() < 0.8:
                r0, c0 = rng.choice(game.history)
                near = [(r0 + dr, c0 + dc) for dr in range(-2, 3) for dc in range(-2, 3)
                        if 0 <= r0 + dr < SIZE and 0 <= c0 + dc < SIZE and game.board[r0 + dr][c0 + dc] == EMPTY]
                moves = [m for m in near if _is_legal_for_player(game, player, m)]
            if not _play_unfinished(game, rng, moves) and not _play_unfinished(game, rng, None):
                break
        if not game.done and len(game.history) == stones:
            return game


def _play_unfinished(game, rng: Random, moves) -> bool:
    """Play a random move of ``moves`` (None: every legal move) that leaves the game unfinished; False if none."""
    pool = list(game.legal_moves() if moves is None else moves)
    while pool:
        move = pool.pop(rng.randrange(len(pool)))
        game.play(*move)
        if not game.done:
            return True
        game.undo()
    return False


_ALTERNATES: dict = {}


def alternates(count: int = RANDOM_POSITIONS) -> frozenset:
    """The random indices also compared at another (limit, radius): exactly a tenth, drawn in advance."""
    from scripts.run_mcts_v8_benchmark import derive_seed

    if count not in _ALTERNATES:
        rng = Random(derive_seed(SEED, 'fast6-g0c-alternates', count))
        _ALTERNATES[count] = frozenset(rng.sample(range(count), count // 10))
    return _ALTERNATES[count]


def random_items(chunk: int, count: int, total: int = RANDOM_POSITIONS) -> list[dict]:
    """Random positions ``chunk * RANDOM_CHUNK`` onwards (``count`` of them) of a sample of ``total``."""
    from scripts.run_mcts_v8_benchmark import derive_seed

    others = alternates(total)
    out = []
    for i in range(chunk * RANDOM_CHUNK, chunk * RANDOM_CHUNK + count):
        rng = Random(derive_seed(SEED, 'fast6-g0c', i))
        game = random_position(rng)
        out.append({'kind': 'random', 'i': i, 'm': encode(game.history), 'limit': ENGINE_LIMIT,
                    'radius': ENGINE_RADIUS})
        if i in others:
            out.append({'kind': 'random_other', 'i': i, 'm': encode(game.history), **alternate_arguments(rng)})
    return out


def alternate_arguments(rng: Random) -> dict:
    """Another (limit, radius) than the engine's: drawn from ``ALTERNATE_LIMITS`` x ``ALTERNATE_RADII``, the engine
    pair drawn again."""
    while True:
        limit, radius = rng.randint(*ALTERNATE_LIMITS), rng.randint(*ALTERNATE_RADII)
        if (limit, radius) != (ENGINE_LIMIT, ENGINE_RADIUS):
            return {'limit': limit, 'radius': radius}


def native_declines(game, limit, radius) -> str:
    """Why the frozen function answers a position the native code does not take (the contract's section 1.2):
    'exceptional' for a finished game, the initial position or unusual arguments, 'fallback' for the rest
    (too few local legal moves)."""
    if (game.done or game._is_initial_position() or type(limit) is not int or type(radius) is not int
            or not 1 <= limit <= 225 or not 0 <= radius <= C_LONG_MAX or not any(any(row) for row in game.board)):
        return 'exceptional'
    return 'fallback'


def compare_items(items: list[dict]) -> dict:
    """The native result and the frozen function, fast modes off and in a fast5 process, on every item."""
    from analysis import tb_v3_fast5
    from hybrid.h6_fast import install, installed_mode
    from rt30 import fast5, fast6

    if installed_mode() != 'off' or fast5.installed() or fast6.installed_parts():
        raise RuntimeError('G0-c: a chunk starts with the fast modes off')
    games = [replay(decode(it['m'])) for it in items]
    native = [fast6.candidates_native(g, it['limit'], it['radius']) for g, it in zip(games, items)]
    wrapped = [fast6.search_candidates(g, it['limit'], it['radius']) for g, it in zip(games, items)]
    off = [fast6.FROZEN_CANDIDATES(g, it['limit'], it['radius']) for g, it in zip(games, items)]
    tb_v3_fast5.install()
    try:
        bound = [fast6.FROZEN_CANDIDATES(g, it['limit'], it['radius']) for g, it in zip(games, items)]
    finally:
        fast5.uninstall()
        install('off')
    out = {'counts': {}, 'mismatch_count': 0, 'mismatches': []}
    for g, it, n, w, a, b in zip(games, items, native, wrapped, off, bound):
        c = out['counts'].setdefault(it['kind'], {'items': 0, 'native': 0, 'fallback': 0, 'exceptional': 0,
                                                  'mismatches': 0})
        c['items'] += 1
        c['native' if n is not None else native_declines(g, it['limit'], it['radius'])] += 1
        if not (w == a == b and (n is None or n == a)):
            c['mismatches'] += 1
            out['mismatch_count'] += 1
            if len(out['mismatches']) < MAX_STORED:
                out['mismatches'].append({**it, 'native': n, 'wrapped': w, 'frozen_off': a, 'frozen_fast5': b})
    return out


def candidates_task(task: dict) -> dict:
    identity = worker_identity(None)  # the code on disk read before this process computes anything
    if task['kind'] == 'random':
        items = random_items(task['chunk'], task['count'], task['total'])
    else:
        items = task['items']
    return {'key': task['key'], **compare_items(items), 'worker': identity}


def _candidates_chunk(tasks):
    return [candidates_task(t) for t in tasks]


def candidate_tasks(args, tree_items: list[dict], corpus: dict | None = None) -> list[dict]:
    """The chunks of work; ``corpus`` maps each corpus path to its positions as read with ``read_input``."""
    tasks = []
    per = RANDOM_CHUNK
    for chunk in range((args.random + per - 1) // per):
        tasks.append({'key': f'random:{chunk}', 'kind': 'random', 'chunk': chunk, 'total': args.random,
                      'count': min(per, args.random - chunk * per)})
    for path in args.corpus:
        ps = (corpus or {}).get(str(path))
        if ps is None:
            ps = json.loads(Path(path).read_text(encoding='utf-8'))['positions']
        items = [{'kind': 'corpus', 'm': encode(p['moves']), 'limit': ENGINE_LIMIT, 'radius': ENGINE_RADIUS}
                 for p in ps]
        for i in range(0, len(items), per):
            tasks.append({'key': f'corpus:{Path(path).name}:{i}', 'kind': 'items', 'items': items[i:i + per]})
    for i in range(0, len(tree_items), per):
        tasks.append({'key': f'tree:{i}', 'kind': 'items', 'items': tree_items[i:i + per]})
    return tasks


def summarize_candidates(rows: list[dict], random_count: int, tree_count: int, shadow_ok: list[str],
                         corpus_count: int | None = None) -> dict:
    counts: dict = {}
    for r in rows:
        for kind, c in r['counts'].items():
            t = counts.setdefault(kind, {k: 0 for k in c})
            for k, v in c.items():
                t[k] += v
    mismatches = sum(r['mismatch_count'] for r in rows)
    reasons = list(shadow_ok)
    if mismatches:
        reasons.append(f'{mismatches} positions differ')
    if counts.get('random', {}).get('items', 0) != random_count:
        reasons.append(f"{counts.get('random', {}).get('items', 0)} random positions compared, wanted {random_count}")
    if counts.get('tree', {}).get('items', 0) != tree_count:
        reasons.append(f"{counts.get('tree', {}).get('items', 0)} tree positions compared, wanted {tree_count}")
    other = counts.get('random_other', {}).get('items', 0)
    if other != len(alternates(random_count)):
        reasons.append(f'{other} alternate comparisons, wanted {len(alternates(random_count))}')
    if corpus_count is not None and counts.get('corpus', {}).get('items', 0) != corpus_count:
        reasons.append(f"{counts.get('corpus', {}).get('items', 0)} corpus positions compared, wanted {corpus_count}")
    if not sum(c['native'] for c in counts.values()):
        reasons.append('the native generator answered no position')
    return {'counts': counts, 'mismatches': mismatches, 'verdict': 'G0C_FAIL' if reasons else 'G0C_PASS',
            'reasons': reasons or ['every position gave the same list three ways']}


def run_candidates(args, parser) -> int:
    from hybrid.progress import Progress, run_chunks
    from scripts.h7_timing import restore_fast_mode
    from scripts.run_mcts_v8_benchmark import file_sha256

    check_runtime_files(parser)
    git = git_state()
    if git['git_dirty'] is not False and not args.allow_dirty:
        parser.error('the tree has uncommitted changes (or git is unavailable): an official G0-c needs a clean tree')
    if args.random < 0:
        parser.error('--random is at least 0')
    shadow_bytes, shadow_sha = read_input(args.shadow_record)
    shadow = json.loads(shadow_bytes.decode('utf-8'))
    tree_bytes, tree_sha = read_input(args.tree_positions)
    problems = []
    if shadow.get('format') != SHADOW_FORMAT:
        parser.error(f'{args.shadow_record} is not a G0-b record')
    if shadow['tree_positions']['sha256'] != tree_sha:
        parser.error(f'{args.tree_positions} is not the tree input the G0-b record names (SHA-256)')
    if shadow.get('runtime_hash') != runtime_identity()['runtime_hash']:
        problems.append('the G0-b record was made on another fast6 runtime hash')
    if shadow.get('verdict') != 'G0B_PASS':
        problems.append(f"the G0-b record's verdict is {shadow.get('verdict')}")
    tree_items = [{'kind': 'tree', **json.loads(line)}
                  for line in gzip.decompress(tree_bytes).decode('utf-8').splitlines() if line.strip()]
    if len(tree_items) != shadow['tree_positions'].get('count'):
        problems.append(f"{len(tree_items)} tree positions read, the G0-b record names "
                        f"{shadow['tree_positions'].get('count')}")
    corpus, corpus_sha = {}, {}
    for path in args.corpus:
        data, corpus_sha[str(path)] = read_input(path)
        corpus[str(path)] = json.loads(data.decode('utf-8'))['positions']
    corpus_count = sum(len(ps) for ps in corpus.values())
    tasks = candidate_tasks(args, tree_items, corpus)
    practice = [why for why, on in (
        ('--allow-dirty', args.allow_dirty), (f'--random {args.random}', args.random != RANDOM_POSITIONS),
        ('a corpus other than ' + ', '.join(CORPUS),
         sorted(corpus_sha.values()) != sorted(file_sha256(ROOT / p) for p in CORPUS))) if on]
    fp = {'format': CANDIDATES_FORMAT, 'tool_sha256': TOOL_SHA256, **runtime_identity(),
          'random': args.random, 'random_chunk': RANDOM_CHUNK, 'seed': SEED,
          'corpus_sha256': corpus_sha, 'tree_positions_sha256': tree_sha,
          'shadow_record_sha256': shadow_sha, **git, 'practice': practice}
    inputs = [Path(__file__), args.tree_positions, args.shadow_record, *args.corpus]
    known = {Path(__file__): TOOL_SHA256, args.tree_positions: tree_sha, args.shadow_record: shadow_sha,
             **corpus_sha}
    before = run_state(inputs, known)
    worker = expected_worker(fp, None, before['code'])
    try:
        done = read_jsonl(args.jsonl, fp, lambda r: r['key'])
        check_resumed(done, worker)
    except ValueError as exc:
        parser.error(str(exc))
    todo = [t for t in tasks if t['key'] not in done]
    print(f'[fast6-g0c] {len(tasks)} chunks ({args.random} random, {len(tree_items)} tree positions, corpus '
          f'{len(args.corpus)} files), {len(tasks) - len(todo)} done, workers {args.workers}', flush=True)

    def keep(_, rows):
        check_unchanged(args.jsonl, fp, before, inputs, known, rows, worker)
        for row in rows:
            row = {**row, 'fingerprint': fp}
            done[row['key']] = row
            if row['mismatch_count']:
                print(f"[fast6-g0c] MISMATCH in {row['key']}: {row['mismatch_count']}", flush=True)
            append_jsonl(args.jsonl, row)

    progress = Progress('fast6-g0c', len(todo), 'chunks')
    try:
        with restore_fast_mode():
            from hybrid.h6_fast import install
            install('off')
            if args.workers > 1 and todo:
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
                    run_chunks(pool, _candidates_chunk, [[t] for t in todo], progress, len, unit_name='chunks',
                               on_result=keep)
            else:
                for i, t in enumerate(todo):
                    keep(i, _candidates_chunk([t]))
                    progress.update(1)
    except RunChanged as exc:
        print(f'[fast6-g0c] STOPPED: {exc.args[0]}; {args.jsonl} is voided, run again with new files', flush=True)
        return 1
    rows = [done[t['key']] for t in tasks]
    result = summarize_candidates(rows, args.random, len(tree_items), problems, corpus_count)
    changed = finish_state(args.jsonl, fp, before, inputs, known)
    verdict, reasons = official(result['verdict'], result['reasons'], git['git_dirty'], practice + changed)
    payload = {'format': CANDIDATES_FORMAT, **git, 'fingerprint': fp, **runtime_identity(), **result,
               'verdict': verdict, 'reasons': reasons, 'practice': practice + changed,
               'inputs': {'tree_positions_sha256': tree_sha, 'tree_positions': len(tree_items),
                          'shadow_record_sha256': shadow_sha,
                          'corpus_sha256': corpus_sha, 'corpus_positions': corpus_count, 'random': args.random,
                          'random_alternates': len(alternates(args.random))},
               'mismatch_rows': [m for r in rows for m in r['mismatches']][:50]}
    print(json.dumps({k: payload[k] for k in ('verdict', 'reasons', 'counts')}, indent=1), flush=True)
    write_record(args.output, payload)
    return 0 if verdict == 'G0C_PASS' else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    shadow = sub.add_parser('shadow', help='G0-b (desktop, real models)')
    shadow.add_argument('--positions', type=Path, default=ROOT / TIMING_POSITIONS)
    shadow.add_argument('--limit', type=int, help='first N positions (smoke runs)')
    shadow.add_argument('--stride', type=int, default=1, help='every N-th position (smoke runs)')
    shadow.add_argument('--device', default='cuda')
    shadow.add_argument('--policy-checkpoint', default=str(ROOT / 'runs/h3_policy_64x4/best.pt'))
    shadow.add_argument('--value-checkpoint', default=str(ROOT / 'runs/h6_value_head_v3/best.pt'))
    shadow.add_argument('--stand-in', action='store_true', help='torch-free test models (smoke only)')
    shadow.add_argument('--positions-out', type=Path, required=True, help="G0-c's tree input (a fresh .jsonl.gz)")
    cand = sub.add_parser('candidates', help='G0-c (CPU, no model)')
    cand.add_argument('--tree-positions', type=Path, required=True)
    cand.add_argument('--shadow-record', type=Path, required=True)
    cand.add_argument('--corpus', nargs='*', type=Path, default=[ROOT / p for p in CORPUS])
    cand.add_argument('--random', type=int, default=RANDOM_POSITIONS)
    for p in (shadow, cand):
        p.add_argument('--workers', type=int, default=1)
        p.add_argument('--allow-dirty', action='store_true', help='smoke runs only: the verdict is NOT_OFFICIAL')
        p.add_argument('--jsonl', type=Path, help='one line per finished task (resume)')
        p.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f'{args.output} exists')
    return run_shadow(args, parser) if args.command == 'shadow' else run_candidates(args, parser)


if __name__ == '__main__':
    raise SystemExit(main())
