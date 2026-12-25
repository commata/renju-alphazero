/* The stage-1 solver helpers in C (fast7, V9-FAST7-1; docs/h7r/v9/V9-FAST7-1-draft.md sections 1-2).
 *
 * Every function is a line-by-line port of one frozen Python function and returns what it returns. The Python
 * wrappers of ``rt30.fast7`` check the inputs first (the contract's section 2); a function here raises on an input
 * outside the ported domain and never calls the Python original.
 *
 * order(board, legal, last) -> list            analysis.threats.ordered_moves after ``game.legal_moves()``:
 *     ``legal`` sorted by (near > 2, near, Chebyshev distance to ``last``, move), where near is the Chebyshev
 *     distance to the nearest stone; ``last`` is (row, col) or None (then the first stone in row-major order).
 *     With no stone on the board ``legal`` itself is returned. The items are ``legal``'s own objects.
 * pattern(board, player, row, col) -> tuple     search.mcts_v321._fast_pattern_features_for_move on an empty
 *     cell whose legality the wrapper settled (``assume_legal``): (immediate_win, max_run, four_directions,
 *     open_three_directions, has_four_three). The functions below the copy mark are copied unchanged from the
 *     frozen fast6 tree core (rt30/treecore/tree_core.c), which ports them line by line.
 * winning_points(board, player) -> list         search.tactics.winning_points, sorted (row, col).
 * board_key(board) -> tuple                     analysis.threats._board_key: tuple(tuple(row) for row in board).
 * legal_black(board) -> list                    renju.rules.legal_black_points: row-major empty cells that the
 *     frozen native forbidden classifier (rt30/native/forbidden.c, included below) lets black play.
 * mask_indices(moves) -> list | None            the index list of model.masking.legal_moves_to_mask
 *     (row * 15 + col); None when ``moves`` is not a list or tuple of (int, int) tuples on the board, so that
 *     the wrapper computes it in Python with the original's exceptions.
 *
 * The board is read into a private copy (15 x 15 ints in {-1, 0, 1}, else TypeError / ValueError); nothing is
 * written back, nothing is cached across calls. Integers only.
 */
#include "../native/forbidden.c"

#include <stdlib.h>

#define WHITE (-1)

/* ---- copied unchanged from rt30/treecore/tree_core.c (fast6, frozen) ---- */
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
/* ---- end of the copy ---- */

/* The board as 15 x 15 exact ints in {-1, 0, 1}; 0 with ``out`` filled, -1 with an exception set. */
static int read_board_strict(PyObject *board, signed char *out) {
    if (!PyList_CheckExact(board) || PyList_GET_SIZE(board) != SIZE) {
        PyErr_SetString(PyExc_TypeError, "fast7: board must be a 15 x 15 list of lists");
        return -1;
    }
    for (int r = 0; r < SIZE; r++) {
        PyObject *row = PyList_GET_ITEM(board, r);
        if (!PyList_CheckExact(row) || PyList_GET_SIZE(row) != SIZE) {
            PyErr_SetString(PyExc_TypeError, "fast7: board rows must be lists of 15 ints");
            return -1;
        }
        for (int c = 0; c < SIZE; c++) {
            PyObject *item = PyList_GET_ITEM(row, c);
            if (!PyLong_CheckExact(item)) {
                PyErr_SetString(PyExc_TypeError, "fast7: board cells must be ints");
                return -1;
            }
            int overflow;
            long v = PyLong_AsLongAndOverflow(item, &overflow);
            if (v == -1 && PyErr_Occurred()) return -1;
            if (overflow || v < -1 || v > 1) {
                PyErr_SetString(PyExc_ValueError, "fast7: board cells must be -1, 0 or 1");
                return -1;
            }
            out[r * SIZE + c] = (signed char)v;
        }
    }
    return 0;
}

/* An exact int player +/-1; 0 with *out set, -1 with an exception set. */
static int read_player(PyObject *value, int *out) {
    if (!PyLong_CheckExact(value)) {
        PyErr_SetString(PyExc_TypeError, "fast7: player must be an int");
        return -1;
    }
    int overflow;
    long v = PyLong_AsLongAndOverflow(value, &overflow);
    if (v == -1 && PyErr_Occurred()) return -1;
    if (overflow || (v != BLACK && v != WHITE)) {
        PyErr_SetString(PyExc_ValueError, "fast7: player must be BLACK (1) or WHITE (-1)");
        return -1;
    }
    *out = (int)v;
    return 0;
}

/* An exact (int, int) tuple: 1 with *r, *c set, 0 when it is not one or out of the C int range, -1 on error. */
static int read_pair(PyObject *item, long *r, long *c) {
    if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 2) return 0;
    PyObject *a = PyTuple_GET_ITEM(item, 0), *b = PyTuple_GET_ITEM(item, 1);
    if (!PyLong_CheckExact(a) || !PyLong_CheckExact(b)) return 0;
    int o1, o2;
    *r = PyLong_AsLongAndOverflow(a, &o1);
    if (*r == -1 && PyErr_Occurred()) return -1;
    *c = PyLong_AsLongAndOverflow(b, &o2);
    if (*c == -1 && PyErr_Occurred()) return -1;
    return !o1 && !o2 && *r > -1000000 && *r < 1000000 && *c > -1000000 && *c < 1000000;
}

static long absl(long x) { return x < 0 ? -x : x; }
static long cheb(long r0, long c0, long r1, long c1) {
    long dr = absl(r0 - r1), dc = absl(c0 - c1);
    return dr > dc ? dr : dc;
}

typedef struct { long k[6]; Py_ssize_t i; } OrderKey;  /* (near > 2, near, last, row, col, input index) */

static int compare_order(const void *x, const void *y) {
    const OrderKey *a = x, *b = y;
    for (int i = 0; i < 6; i++)
        if (a->k[i] != b->k[i]) return a->k[i] < b->k[i] ? -1 : 1;
    return 0;
}

static PyObject *order(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "order(board, legal, last)");
        return NULL;
    }
    signed char b[CELLS];
    if (read_board_strict(args[0], b) < 0) return NULL;
    PyObject *legal = args[1];
    if (!PyList_CheckExact(legal)) {
        PyErr_SetString(PyExc_TypeError, "fast7: order needs the list game.legal_moves() returned");
        return NULL;
    }
    int stones[CELLS], n_stones = 0;
    for (int p = 0; p < CELLS; p++)
        if (b[p] != EMPTY) stones[n_stones++] = p;
    if (!n_stones) return Py_NewRef(legal);  /* ``if not stones: return legal`` */
    long last_r, last_c;
    if (args[2] == Py_None) {
        last_r = stones[0] / SIZE;
        last_c = stones[0] % SIZE;
    } else {
        int ok = read_pair(args[2], &last_r, &last_c);
        if (ok < 0) return NULL;
        if (!ok) {
            PyErr_SetString(PyExc_TypeError, "fast7: the last move must be an (int, int) tuple");
            return NULL;
        }
    }
    Py_ssize_t n = PyList_GET_SIZE(legal);
    OrderKey *keys = PyMem_Malloc((size_t)(n > 0 ? n : 1) * sizeof(OrderKey));
    if (!keys) return PyErr_NoMemory();
    for (Py_ssize_t i = 0; i < n; i++) {
        long r, c;
        int ok = read_pair(PyList_GET_ITEM(legal, i), &r, &c);
        if (ok <= 0) {
            PyMem_Free(keys);
            if (!ok) PyErr_SetString(PyExc_TypeError, "fast7: legal moves must be (int, int) tuples");
            return NULL;
        }
        long near = -1;
        for (int s = 0; s < n_stones; s++) {
            long d = cheb(r, c, stones[s] / SIZE, stones[s] % SIZE);
            if (near < 0 || d < near) near = d;
        }
        keys[i].k[0] = near > 2;
        keys[i].k[1] = near;
        keys[i].k[2] = cheb(r, c, last_r, last_c);
        keys[i].k[3] = r;
        keys[i].k[4] = c;
        keys[i].k[5] = (long)i;  /* sorted() is stable: equal keys keep the input order */
        keys[i].i = i;
    }
    qsort(keys, (size_t)n, sizeof(OrderKey), compare_order);
    PyObject *out = PyList_New(n);
    if (!out) { PyMem_Free(keys); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++)
        PyList_SET_ITEM(out, i, Py_NewRef(PyList_GET_ITEM(legal, keys[i].i)));
    PyMem_Free(keys);
    return out;
}

static PyObject *pattern(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "pattern(board, player, row, col)");
        return NULL;
    }
    signed char b[CELLS];
    int player;
    if (read_board_strict(args[0], b) < 0 || read_player(args[1], &player) < 0) return NULL;
    long r = PyLong_AsLong(args[2]), c = PyLong_AsLong(args[3]);
    if ((r == -1 || c == -1) && PyErr_Occurred()) return NULL;
    if (r < 0 || r >= SIZE || c < 0 || c >= SIZE || b[r * SIZE + c] != EMPTY) {
        PyErr_SetString(PyExc_ValueError, "fast7: pattern needs an empty cell on the board");
        return NULL;
    }
    Features f = pattern_features(b, player, (int)(r * SIZE + c), 1);
    return Py_BuildValue("(OiiiO)", f.immediate_win ? Py_True : Py_False, f.max_run, f.four_directions,
                         f.open_three_directions, f.has_four_three ? Py_True : Py_False);
}

static PyObject *winning_points_c(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "winning_points(board, player)");
        return NULL;
    }
    signed char b[CELLS];
    int player;
    if (read_board_strict(args[0], b) < 0 || read_player(args[1], &player) < 0) return NULL;
    unsigned char candidate[CELLS] = {0};
    for (int row = 0; row < SIZE; row++)
        for (int col = 0; col < SIZE; col++)
            for (int a = 0; a < 4; a++) {
                int er = row + 4 * DR[a], ec = col + 4 * DC[a];
                if (!inside(er, ec)) continue;  /* the window must lie on the board */
                int empty = -1, count = 0, broke = 0;
                for (int i = 0; i < 5; i++) {
                    int p = (row + i * DR[a]) * SIZE + col + i * DC[a];
                    if (b[p] == player) count++;
                    else if (b[p] == EMPTY && empty < 0) empty = p;
                    else { broke = 1; break; }
                }
                if (!broke && count == 4 && empty >= 0) candidate[empty] = 1;
            }
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    for (int p = 0; p < CELLS; p++) {  /* row-major = sorted((row, col)) */
        if (!candidate[p]) continue;
        b[p] = (signed char)player;
        int five = 0;
        for (int a = 0; a < 4 && !five; a++) five = winning_run(player, run_length(b, p, a));
        b[p] = EMPTY;
        if (!five) continue;
        PyObject *t = Py_BuildValue("(ii)", p / SIZE, p % SIZE);
        if (!t || PyList_Append(out, t) < 0) { Py_XDECREF(t); Py_DECREF(out); return NULL; }
        Py_DECREF(t);
    }
    return out;
}

static PyObject *board_key(PyObject *self, PyObject *board) {
    PyObject *rows = PySequence_List(board);  /* iterates like ``for row in game.board`` */
    if (!rows) return NULL;
    Py_ssize_t n = PyList_GET_SIZE(rows);
    PyObject *out = PyTuple_New(n);
    if (!out) { Py_DECREF(rows); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *t = PySequence_Tuple(PyList_GET_ITEM(rows, i));
        if (!t) { Py_DECREF(rows); Py_DECREF(out); return NULL; }
        PyTuple_SET_ITEM(out, i, t);
    }
    Py_DECREF(rows);
    return out;
}

static PyObject *legal_black(PyObject *self, PyObject *board) {
    signed char b[CELLS];
    if (read_board_strict(board, b) < 0) return NULL;
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    for (int p = 0; p < CELLS; p++) {
        if (!legal_for(b, BLACK, p)) continue;  /* empty, and quiet or not forbidden */
        PyObject *t = Py_BuildValue("(ii)", p / SIZE, p % SIZE);
        if (!t || PyList_Append(out, t) < 0) { Py_XDECREF(t); Py_DECREF(out); return NULL; }
        Py_DECREF(t);
    }
    return out;
}

static PyObject *mask_indices(PyObject *self, PyObject *moves) {
    if (!PyList_CheckExact(moves) && !PyTuple_CheckExact(moves)) Py_RETURN_NONE;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(moves);
    PyObject **items = PySequence_Fast_ITEMS(moves);
    PyObject *out = PyList_New(n);
    if (!out) return NULL;
    for (Py_ssize_t i = 0; i < n; i++) {
        long r, c;
        int ok = read_pair(items[i], &r, &c);
        if (ok < 0) { Py_DECREF(out); return NULL; }
        if (!ok || r < 0 || r >= SIZE || c < 0 || c >= SIZE) { Py_DECREF(out); Py_RETURN_NONE; }
        PyObject *v = PyLong_FromLong(r * SIZE + c);
        if (!v) { Py_DECREF(out); return NULL; }
        PyList_SET_ITEM(out, i, v);
    }
    return out;
}

static PyMethodDef solver_methods[] = {
    {"order", (PyCFunction)(void (*)(void))order, METH_FASTCALL, "analysis.threats.ordered_moves's sort, exact."},
    {"pattern", (PyCFunction)(void (*)(void))pattern, METH_FASTCALL,
     "search.mcts_v321._fast_pattern_features_for_move on a settled empty cell, exact."},
    {"winning_points", (PyCFunction)(void (*)(void))winning_points_c, METH_FASTCALL,
     "search.tactics.winning_points, exact."},
    {"board_key", (PyCFunction)board_key, METH_O, "analysis.threats._board_key, exact."},
    {"legal_black", (PyCFunction)legal_black, METH_O, "renju.rules.legal_black_points, exact."},
    {"mask_indices", (PyCFunction)mask_indices, METH_O,
     "the indices of model.masking.legal_moves_to_mask, or None: compute them in Python."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef solver_module = {PyModuleDef_HEAD_INIT, "_solver_core", NULL, -1, solver_methods};

PyMODINIT_FUNC PyInit__solver_core(void) {
    build_lines();
    return PyModule_Create(&solver_module);
}
