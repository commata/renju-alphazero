/* The frozen tree candidate generator in C (fast6 part C, V9-FAST6-1; docs/h7r/v9/V9-FAST6-1-draft.md §1.2).
 *
 * candidates(board, to_play, limit, radius) -> list of (row, col) | None
 *   board    the game's board: 15 lists of 15 ints (-1, 0, 1), read once, never written
 *   None     "fall back": the caller runs the frozen Python function instead. Returned when the board or the
 *            arguments are not the usual ones (not 15 x 15 ints in {-1, 0, 1}, to_play not +/-1, limit < 1,
 *            radius < 0, no stone on the board) and when the local pool holds fewer than max(2 * limit, limit)
 *            moves legal for to_play (search.mcts_v3._local_legal_candidates would then add game.legal_moves()).
 * The same steps as search.mcts_v321._search_candidates_v321, in order:
 *   1. the empty cells within Chebyshev distance ``radius`` of a stone (mcts_v3._neighborhood_pool);
 *   2. sorted by search.mcts._move_score (-score, centre distance, row, col);
 *   3. the first max(2 * limit, limit) legal for to_play (black: the frozen native forbidden classifier of
 *      rt30/native/forbidden.c, included below; white: any empty cell);
 *   4. sorted by mcts_v321._v321_move_key (-priority, *move_score) and cut to ``limit``.
 * The priority (mcts_v321._v321_priority_score) is ported line by line: _fast_pattern_features_for_move,
 * _fast_winning_extensions_in_direction (the frozen function, not the rt30.fast_extensions rewrite; both give the
 * same set), _fast_open_three_in_direction, _black_overline_at, _run_info, _is_winning_run and
 * mcts_v32._local_components. Integers only; both sort keys end in (row, col), so the order is total and does not
 * depend on the sort algorithm or on Python's set order. The board changes the Python code makes and undoes are
 * made on a private copy here. Nothing is cached across calls.
 *
 * move_keys(board, to_play, moves) -> list of ((-score, centre, row, col), (-priority, -score, centre, row, col))
 *   the two sort keys of every move (empty cells), for the G0 differential tests.
 * tables() -> (centre distance per cell, radius-2 cells (cell, distance) per cell), checked against
 *   search.mcts._CENTER_DISTANCE and _LOCAL_SCORE_CELLS by the tests.
 */
#include "../native/forbidden.c"

#include <stdlib.h>

#define WHITE (-1)
#define NO_PRIORITY (-1000000000)

static int CENTER[CELLS];
static int LOCAL[CELLS][25][2];  /* (cell, Chebyshev distance), in search.mcts._build_local_score_cells order */
static int N_LOCAL[CELLS];

static void build_tables(void) {
    for (int r = 0; r < SIZE; r++)
        for (int c = 0; c < SIZE; c++) {
            int p = r * SIZE + c, n = 0;
            CENTER[p] = abs(r - SIZE / 2) + abs(c - SIZE / 2);
            for (int rr = r - 2 > 0 ? r - 2 : 0; rr < (r + 3 < SIZE ? r + 3 : SIZE); rr++)
                for (int cc = c - 2 > 0 ? c - 2 : 0; cc < (c + 3 < SIZE ? c + 3 : SIZE); cc++) {
                    int dr = abs(rr - r), dc = abs(cc - c);
                    LOCAL[p][n][0] = rr * SIZE + cc;
                    LOCAL[p][n][1] = dr > dc ? dr : dc;
                    n++;
                }
            N_LOCAL[p] = n;
        }
}

/* mcts_v321._is_winning_run */
static int winning_run(int player, int length) { return player == BLACK ? length == 5 : length >= 5; }

/* mcts._is_legal_for_player for an empty cell: rules.forbidden_reason(board, row, col) is None for black. */
static int legal_for(signed char *b, int player, int p) {
    if (b[p] != EMPTY) return 0;
    if (player != BLACK) return 1;
    Counts k;
    axis_counts_local(b, p, &k);
    if (quiet_counts(&k)) return 1;
    b[p] = BLACK;
    int reason = classify(b, p, &k);
    b[p] = EMPTY;
    return reason == 0;
}

/* mcts_v321._run_info: the length of the run through p on axis a, and whether it contains ``anchor``. */
static int run_info(const signed char *b, int p, int a, int anchor, int *contains) {
    int color = b[p], count = 1, r0 = p / SIZE, c0 = p % SIZE;
    *contains = p == anchor;
    for (int sign = -1; sign <= 1; sign += 2) {
        int r = r0 + sign * DR[a], c = c0 + sign * DC[a];
        while (inside(r, c) && b[r * SIZE + c] == color) {
            count++;
            if (r * SIZE + c == anchor) *contains = 1;
            r += sign * DR[a];
            c += sign * DC[a];
        }
    }
    return count;
}

/* len(mcts_v321._fast_winning_extensions_in_direction(board, player, anchor, dr, dc)): each step is a
 * different cell, so the set's size is the number of qualifying steps. */
static int winning_extensions(signed char *b, int player, int anchor, int a) {
    int row = anchor / SIZE, col = anchor % SIZE, n = 0;
    for (int step = -4; step <= 4; step++) {
        if (step == 0) continue;
        int rr = row + step * DR[a], cc = col + step * DC[a];
        if (!inside(rr, cc) || b[rr * SIZE + cc] != EMPTY) continue;
        int q = rr * SIZE + cc, contains;
        b[q] = (signed char)player;
        int length = run_info(b, q, a, anchor, &contains);
        b[q] = EMPTY;
        if (contains && winning_run(player, length)) n++;
    }
    return n;
}

/* mcts_v321._black_overline_at */
static int black_overline_at(const signed char *b, int p) {
    for (int v = 0; v < 4; v++)
        if (run_length(b, p, v) >= 6) return 1;
    return 0;
}

/* mcts_v321._fast_open_three_in_direction */
static int open_three_in_direction(signed char *b, int player, int anchor, int a) {
    int row = anchor / SIZE, col = anchor % SIZE;
    for (int step = -4; step <= 4; step++) {
        if (step == 0) continue;
        int rr = row + step * DR[a], cc = col + step * DC[a];
        if (!inside(rr, cc) || b[rr * SIZE + cc] != EMPTY) continue;
        int q = rr * SIZE + cc, found = 0;
        b[q] = (signed char)player;
        do {
            int wins = 0;
            for (int v = 0; v < 4 && !wins; v++) wins = winning_run(player, run_length(b, q, v));
            if (wins) break;
            if (player == BLACK && black_overline_at(b, q)) break;
            int contains;
            run_info(b, q, a, anchor, &contains);
            if (!contains) break;
            found = winning_extensions(b, player, anchor, a) >= 2;
        } while (0);
        b[q] = EMPTY;
        if (found) return 1;
    }
    return 0;
}

/* mcts_v32.PatternFeatures */
typedef struct { int legal, immediate_win, max_run, four_directions, open_three_directions, has_four_three; } Features;

/* mcts_v321._fast_pattern_features_for_move for an empty cell p. */
static Features pattern_features(signed char *b, int player, int p, int assume_legal) {
    Features f = {0, 0, 0, 0, 0, 0};
    if (b[p] != EMPTY) return f;
    if (!assume_legal && player == BLACK && !legal_for(b, BLACK, p)) return f;
    b[p] = (signed char)player;
    int max_run = 0, immediate = 0;
    for (int a = 0; a < 4; a++) {
        int length = run_length(b, p, a);
        if (length > max_run) max_run = length;
        if (winning_run(player, length)) immediate = 1;
    }
    f.legal = 1;
    f.max_run = max_run;
    if (immediate) {
        f.immediate_win = 1;
        b[p] = EMPTY;
        return f;
    }
    int four[4], three[4];
    for (int a = 0; a < 4; a++) {
        four[a] = winning_extensions(b, player, p, a) > 0;
        three[a] = open_three_in_direction(b, player, p, a);
        f.four_directions += four[a];
        f.open_three_directions += three[a];
    }
    for (int x = 0; x < 4; x++)
        for (int y = 0; y < 4; y++)
            if (four[x] && three[y] && x != y) f.has_four_three = 1;
    b[p] = EMPTY;
    return f;
}

/* mcts._move_score's score part (the key is (-score, centre, row, col)). */
static int move_score(const signed char *b, int to_play, int p) {
    int score = 0;
    for (int i = 0; i < N_LOCAL[p]; i++) {
        int stone = b[LOCAL[p][i][0]], distance = LOCAL[p][i][1];
        if (stone == EMPTY) continue;
        if (distance == 1) score += stone == to_play ? 6 : 5;
        else if (distance == 2) score += stone == to_play ? 2 : 1;
    }
    return score;
}

/* mcts_v321._v321_priority_score with player = to_play. */
static int priority_score(signed char *b, int player, int p) {
    int opponent = -player;
    Features own = pattern_features(b, player, p, 1);
    if (!own.legal) return NO_PRIORITY;
    Features opp = pattern_features(b, opponent, p, opponent == WHITE);
    int attack = 0, defense = 0;
    for (int i = 0; i < N_LOCAL[p]; i++) {
        int stone = b[LOCAL[p][i][0]], distance = LOCAL[p][i][1], value;
        if (stone == EMPTY) continue;
        if (distance == 1) value = 6;
        else if (distance == 2) value = 2;
        else continue;
        if (stone == player) attack += value;
        else defense += value;
    }
    int score;
    if (player == BLACK) {
        score = attack * 14 + defense * 9;
        if (own.immediate_win) score += 10000;
        if (opp.immediate_win) score += 9000;
        if (own.has_four_three) score += 1800;
        if (own.four_directions) score += 1300;
        if (opp.four_directions) score += 1100;
        if (own.open_three_directions) score += 600;
        return score;
    }
    score = attack * 10 + defense * 14;
    if (own.immediate_win) score += 10000 + own.max_run * 10;
    if (opp.immediate_win) score += 9000;
    if (own.four_directions >= 2) score += 1800;
    if (opp.has_four_three) score += 1500;
    if (opp.four_directions) score += 1400;
    if (own.four_directions) score += 1200;
    if (own.open_three_directions >= 2) score += 900;
    if (opp.open_three_directions) score += 700;
    if (own.open_three_directions) score += 500;
    return score;
}

typedef struct { int k[5]; int p; } Keyed;  /* a sort key (compared in order) and its cell */

static int compare_keyed(const void *x, const void *y) {
    const Keyed *a = x, *b = y;
    for (int i = 0; i < 5; i++)
        if (a->k[i] != b->k[i]) return a->k[i] < b->k[i] ? -1 : 1;
    return 0;
}

/* Read the board: 1 when it is 15 x 15 ints in {-1, 0, 1}, 0 when not (the caller falls back), -1 on an error
 * other than a type or range problem. */
static int read_board_soft(PyObject *board, signed char *out) {
    if (!PyList_CheckExact(board) || PyList_GET_SIZE(board) != SIZE) return 0;
    for (int r = 0; r < SIZE; r++) {
        PyObject *row = PyList_GET_ITEM(board, r);
        if (!PyList_CheckExact(row) || PyList_GET_SIZE(row) != SIZE) return 0;
        for (int c = 0; c < SIZE; c++) {
            PyObject *item = PyList_GET_ITEM(row, c);
            if (!PyLong_CheckExact(item)) return 0;
            int overflow;
            long v = PyLong_AsLongAndOverflow(item, &overflow);
            if (v == -1 && PyErr_Occurred()) return -1;
            if (overflow || v < -1 || v > 1) return 0;
            out[r * SIZE + c] = (signed char)v;
        }
    }
    return 1;
}

/* An exact int argument: 1 with *out set, 0 when not an int or out of the long range (fall back), -1 on error. */
static int read_int(PyObject *value, long *out) {
    if (!PyLong_CheckExact(value)) return 0;
    int overflow;
    *out = PyLong_AsLongAndOverflow(value, &overflow);
    if (*out == -1 && PyErr_Occurred()) return -1;
    return !overflow;
}

static PyObject *cell_tuple(int p) { return Py_BuildValue("(ii)", p / SIZE, p % SIZE); }

static PyObject *candidates(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "candidates(board, to_play, limit, radius)");
        return NULL;
    }
    signed char b[CELLS];
    long to_play = 0, limit = 0, radius = 0;
    int ok = read_board_soft(args[0], b);
    if (ok == 1) ok = read_int(args[1], &to_play);
    if (ok == 1) ok = read_int(args[2], &limit);
    if (ok == 1) ok = read_int(args[3], &radius);
    if (ok < 0) return NULL;
    if (!ok || (to_play != BLACK && to_play != WHITE) || limit < 1 || radius < 0) Py_RETURN_NONE;
    if (limit > CELLS) Py_RETURN_NONE;  /* max(limit * 2, limit) > 225 legal moves: cannot be filled */
    long prefilter = 2 * limit;         /* max(limit * 2, limit) for limit >= 1 */
    if (radius > SIZE) radius = SIZE;   /* the same clipped pool; keeps r + radius in range */

    /* 1. the pool */
    unsigned char in_pool[CELLS] = {0};
    int stones = 0;
    for (int p = 0; p < CELLS; p++) {
        if (b[p] == EMPTY) continue;
        stones++;
        int r = p / SIZE, c = p % SIZE;
        long r0 = r - radius > 0 ? r - radius : 0, r1 = r + radius < SIZE - 1 ? r + radius : SIZE - 1;
        long c0 = c - radius > 0 ? c - radius : 0, c1 = c + radius < SIZE - 1 ? c + radius : SIZE - 1;
        for (long rr = r0; rr <= r1; rr++)
            for (long cc = c0; cc <= c1; cc++)
                if (b[rr * SIZE + cc] == EMPTY) in_pool[rr * SIZE + cc] = 1;
    }
    if (!stones) Py_RETURN_NONE;  /* the centre-window pool of an empty board: left to Python */

    /* 2. sorted by _move_score */
    Keyed pool[CELLS];
    int n = 0;
    for (int p = 0; p < CELLS; p++) {
        if (!in_pool[p]) continue;
        pool[n].k[0] = -move_score(b, (int)to_play, p);
        pool[n].k[1] = CENTER[p];
        pool[n].k[2] = p / SIZE;
        pool[n].k[3] = p % SIZE;
        pool[n].k[4] = 0;
        pool[n].p = p;
        n++;
    }
    qsort(pool, (size_t)n, sizeof(Keyed), compare_keyed);

    /* 3. the first ``prefilter`` legal moves */
    Keyed chosen[CELLS];
    int m = 0;
    for (int i = 0; i < n && m < prefilter; i++) {
        if (!legal_for(b, (int)to_play, pool[i].p)) continue;
        chosen[m].p = pool[i].p;
        chosen[m].k[1] = pool[i].k[0];
        chosen[m].k[2] = pool[i].k[1];
        chosen[m].k[3] = pool[i].k[2];
        chosen[m].k[4] = pool[i].k[3];
        m++;
    }
    if (m < prefilter) Py_RETURN_NONE;  /* _local_legal_candidates would add game.legal_moves() */

    /* 4. sorted by _v321_move_key, cut to ``limit`` */
    for (int i = 0; i < m; i++) chosen[i].k[0] = -priority_score(b, (int)to_play, chosen[i].p);
    qsort(chosen, (size_t)m, sizeof(Keyed), compare_keyed);
    int keep = m < limit ? m : (int)limit;
    PyObject *list = PyList_New(keep);
    if (!list) return NULL;
    for (int i = 0; i < keep; i++) {
        PyObject *t = cell_tuple(chosen[i].p);
        if (!t) { Py_DECREF(list); return NULL; }
        PyList_SET_ITEM(list, i, t);
    }
    return list;
}

static PyObject *move_keys(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "move_keys(board, to_play, moves)");
        return NULL;
    }
    signed char b[CELLS];
    long to_play = 0;
    int ok = read_board_soft(args[0], b);
    if (ok == 1) ok = read_int(args[1], &to_play);
    if (ok < 0) return NULL;
    if (!ok || (to_play != BLACK && to_play != WHITE)) {
        PyErr_SetString(PyExc_ValueError, "move_keys needs a 15 x 15 board of -1 / 0 / 1 and to_play +/-1");
        return NULL;
    }
    PyObject *moves = PySequence_Fast(args[2], "moves must be a sequence of (row, col)");
    if (!moves) return NULL;
    Py_ssize_t count = PySequence_Fast_GET_SIZE(moves);
    PyObject *out = PyList_New(count);
    if (!out) { Py_DECREF(moves); return NULL; }
    for (Py_ssize_t i = 0; i < count; i++) {
        int r, c;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(moves, i), "ii", &r, &c)) goto fail;
        if (!inside(r, c) || b[r * SIZE + c] != EMPTY) {
            PyErr_SetString(PyExc_ValueError, "move_keys: every move must be an empty cell on the board");
            goto fail;
        }
        int p = r * SIZE + c, score = move_score(b, (int)to_play, p);
        PyObject *item = Py_BuildValue("((iiii)(iiiii))", -score, CENTER[p], r, c,
                                       -priority_score(b, (int)to_play, p), -score, CENTER[p], r, c);
        if (!item) goto fail;
        PyList_SET_ITEM(out, i, item);
    }
    Py_DECREF(moves);
    return out;
fail:
    Py_DECREF(moves);
    Py_DECREF(out);
    return NULL;
}

static PyObject *tables(PyObject *self, PyObject *unused) {
    PyObject *centre = PyTuple_New(CELLS), *local = PyTuple_New(CELLS), *out = NULL;
    if (!centre || !local) goto done;
    for (int p = 0; p < CELLS; p++) {
        PyObject *v = PyLong_FromLong(CENTER[p]), *cells = PyTuple_New(N_LOCAL[p]);
        if (!v || !cells) { Py_XDECREF(v); Py_XDECREF(cells); goto done; }
        PyTuple_SET_ITEM(centre, p, v);
        PyTuple_SET_ITEM(local, p, cells);
        for (int i = 0; i < N_LOCAL[p]; i++) {
            PyObject *t = Py_BuildValue("(ii)", LOCAL[p][i][0], LOCAL[p][i][1]);
            if (!t) goto done;
            PyTuple_SET_ITEM(cells, i, t);
        }
    }
    out = PyTuple_Pack(2, centre, local);
done:
    Py_XDECREF(centre);
    Py_XDECREF(local);
    return out;
}

static PyMethodDef tree_methods[] = {
    {"candidates", (PyCFunction)(void (*)(void))candidates, METH_FASTCALL,
     "search.mcts_v321._search_candidates_v321 on the board, exact, or None: fall back to it."},
    {"move_keys", (PyCFunction)(void (*)(void))move_keys, METH_FASTCALL,
     "the _move_score and _v321_move_key of each move, for the differential tests."},
    {"tables", (PyCFunction)tables, METH_NOARGS, "the constant tables, for the tests."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef tree_module = {PyModuleDef_HEAD_INIT, "_tree_core", NULL, -1, tree_methods};

PyMODINIT_FUNC PyInit__tree_core(void) {
    build_lines();
    build_tables();
    return PyModule_Create(&tree_module);
}
