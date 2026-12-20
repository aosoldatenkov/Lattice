#!/usr/bin/env python3

"""Steps 7 and 8: Kähler-type chambers (the Kähler cones of birational models of X) at the cusps of C.

  7  chamber_d20(): the arrangement of the MBM hyperplanes at the cusp of type D_20 in explicit coordinates, and
     a chamber K with this cusp traced by lattice.vinberg.arrangement: K is a simplex with one cusp;
  8  cusp_chambers(): for a cusp e of each of the 18 classes, a Kähler-type chamber K_e with this cusp, a simplex
     with 22 facets (found in the half-space model at e: a cell of the affine arrangement of the vectors of norm
     2 and 4 of N_e, chosen by a flag rule, and a lemma on the chambers over small cells); an estimate of the number
     of the chambers at the cusp."""

import collections
import math
import time
from fractions import Fraction

import flint as fl
import numpy as np

from lattice import imat
from lattice.vinberg.arrangement import Arrangement, ArrangementChamber, local_cone, whitney_samples
from lattice.vinberg.coxeter import WallDiagram

from setting import Setup, cusp_frame, cusp_lattice
from util import I64, check, div, short_vectors, type_string


# =====================================================================================================================
# Step 7: a Kähler-type chamber at the D_20 cusp
# =====================================================================================================================

def cusp_coordinates(S: Setup, e: np.ndarray):
    """The coordinates at a cusp e of C with e^perp / e = D_20(-1): (Y, f) with Y the 20 vectors Y_1, ..., Y_20 of
    R + R / 2 (rows of Fractions) and f in R, such that (Y_i, Y_j) = -delta_ij, (Y_i, e) = (Y_i, f) = 0,
    (e, f) = 1, (f, f) = 0, and R = <e, f> + D_20(-1), D_20 = {sum c_i Y_i : c in Z^20, sum c_i even}. With
    y_i = (Y_i, x) and s = (f, x) for (x, e) = 1 (so x = f - sum y_i Y_i + s e, (x, x) = 2 s - |y|^2), the walls of C
    through e are y_1 >= 0 (a root of square -4), y_(i+1) >= y_i and y_19 + y_20 <= 1 (square -2): the alcove of
    the affine Weyl group of type B~_20; its vertex y = 0 is the isotropic vector f (which is not in the closure
    of C: see cusp_chambers)."""
    G, W, gw = S.G, S.walls, S.gram_walls
    through = [i for i in range(len(W)) if int(W[i] @ G @ e) == 0]
    first = [i for i in through if gw[i, i] == -4]
    assert len(through) == 21 and len(first) == 1, "not a cusp of type D_20"
    chain, rest = [first[0]], set(through) - {first[0]}
    while True:  # the chain of the diagram from the wall of square -4 to the fork
        nb = [j for j in rest if gw[chain[-1], j] != 0]
        if len(nb) != 1:
            break
        chain.append(nb[0])
        rest.discard(nb[0])
    assert len(chain) == 19 and len(nb) == 2 and rest == set(nb)
    Y = [Fraction(1, 2) * W[chain[0]].astype(object)]
    for k in range(1, 19):
        Y.append(Y[-1] + W[chain[k]].astype(object))
    Go, eo = G.astype(object), e.astype(object)
    for leaf in nb:  # y_20 - y_19 is the leaf of the fork for which the vertex y = 0 of the alcove is a cusp f in R
        Yl = np.array(Y + [Y[18] + W[leaf].astype(object)], dtype=object)
        other = W[[j for j in nb if j != leaf][0]].astype(object)
        dual, a = S.R.dual_vec(imat([int(x) for x in e]))
        assert a == 1
        f = np.array([int(x) for x in dual], dtype=object)
        f = f + (Yl @ Go @ f) @ Yl
        f = f - Fraction(int(f @ Go @ f), 2) * eo
        if all(Fraction(x).denominator == 1 for x in f) and (other == eo - Yl[18] - Yl[19]).all():
            return Yl, np.array([int(x) for x in f], dtype=object), chain + [leaf, [j for j in nb if j != leaf][0]]
    raise RuntimeError("no integral complementary cusp")


def inequality(a, alpha, beta) -> str:
    """sum a_i y_i + alpha + beta s >= 0 in a readable form."""
    pos = [(i + 1, c) for i, c in enumerate(a) if c > 0]
    neg = [(i + 1, -c) for i, c in enumerate(a) if c < 0]
    if beta:
        (pos if beta > 0 else neg).append(("s", abs(beta)))
    side = lambda terms, const: " + ".join(([str(const)] if const > 0 or not terms else [])  # noqa: E731
                                           + [("" if c == 1 else f"{c} ") + (f"y_{i}" if i != "s" else "s")
                                              for i, c in terms])
    return f"{side(pos, alpha)} >= {side(neg, -alpha)}"


def chamber_d20(S: Setup, e) -> dict:
    """A chamber K of the MBM arrangement (the Kähler cone of a birational model X_K of X) with the cusp e of type
    D_20, and the arrangement near this cusp.

    In the coordinates of cusp_coordinates, the hyperplanes of the arrangement through e are (k an integer)
        y_i +- y_j = k (square -2),   y_i = k (roots of square -4),
        y_i = k + 1/2,   +- y_i +- y_j +- y_k +- y_l = k for i < j < k < l (square -4, not roots),
    and the chambers with the cusp e correspond to the cells of this affine arrangement in R^20; those in C are the
    cells in the alcove 0 < y_1 < ... < y_20, y_19 + y_20 < 1. The cell Delta at the vertex y = 0 of the alcove
    containing the points with y_1 << y_2 << ... << y_20 is the simplex
        0 < y_1 < y_2 < y_3,   y_l > y_(l-1) + y_(l-2) + y_(l-3) (l = 4, ..., 20),   y_20 < 1/2
    (these inequalities imply y_i + y_j + y_k < y_l for i < j < k < l and |y_i| < 1/2, hence all the others). Let K
    be the chamber containing the points over Delta close to the cusp (s >> 0). Claim: K is the simplex
        K = {y in Delta, s >= 2},
    with the 22 facets: the 21 facets through e and the hyperplane of f - 2 e (square -4, not a root), and with the
    22 vertices: e and the points over the vertices of Delta with s = 2. Proof: r = u + a e + b f with u in D_20,
    b >= 1 and (r, r) = -d has 2 b (r, x) = |u - b y|^2 - b^2 |y|^2 - d + 2 b^2 s, which for s >= 2 is at least
    |u - b y|^2 - |b y|^2 + (4 b^2 - d) >= 0: indeed |y_i| <= 1/2 on Delta, so 0 is a vector of Z^20 nearest to y,
    |u - b y| >= |b y| for b = 1, and for b >= 2: 4 b^2 - d - b^2 |y|^2 > 0 as |y|^2 < 1.
    Here the claim is confirmed by tracing K with lattice.vinberg.arrangement, which does not use it."""
    print("\nStep 7. A Kähler-type chamber at the D_20 cusp")
    res = {}
    R, G = S.R, S.G.astype(object)
    e = I64(e)
    eo = e.astype(object)
    Y, f, order = cusp_coordinates(S, e)
    gram = Y @ G @ Y.T
    basis = [2 * Y[0]] + [Y[i + 1] - Y[i] for i in range(19)] + [eo, f]
    check("coordinates at the cusp: (Y_i, Y_j) = -delta_ij, <e, f> = U orthogonal to the Y_i, and R = U + D_20(-1) "
          "with D_20 = {sum c_i Y_i : sum c_i even}",
          all(gram[i, j] == (-1 if i == j else 0) for i in range(20) for j in range(20))
          and not (Y @ G @ eo).any() and not (Y @ G @ f).any() and (int(eo @ G @ f), int(f @ G @ f)) == (1, 0)
          and all(Fraction(x).denominator == 1 for row in basis for x in row)
          and abs(int(fl.fmpz_mat([[int(x) for x in row] for row in basis]).det())) == 1)
    res["e"], res["f"] = e.tolist(), [int(x) for x in f]
    res["Y"] = [[str(x) for x in row] for row in Y]

    def coordinates(r):
        """r = sum a_i Y_i + alpha e + beta f: (a, alpha, beta), so that (r, x) = sum a_i y_i + alpha + beta s."""
        r = np.array([int(t) for t in r], dtype=object)
        return [int(-t) for t in Y @ G @ r], int(r @ G @ f), int(r @ G @ eo)

    walls = [tuple(int(x) for x in S.walls[i]) for i in order]
    expected_walls = [inequality(*coordinates(w)) for w in walls]
    check("the walls of C through e: y_1 >= 0, y_(i+1) >= y_i, y_19 + y_20 <= 1 (the alcove of B~_20)",
          expected_walls == ["2 y_1 >= 0"] + [f"y_{i + 1} >= y_{i}" for i in range(1, 20)] + ["1 >= y_19 + y_20"])

    # --- the affine arrangement at the cusp ---
    arr = Arrangement(R, [2, 4])
    Wc, _ = arr.cusp_classes(e)
    WG = Wc.astype(np.int64) @ S.G
    assert not (WG @ e).any()
    Y2 = I64([[int(2 * t) for t in row] for row in Y])
    coeff = -(WG @ Y2.T) // 2  # the coefficients a_i of the Y_i (integers)
    divs = np.gcd.reduce(WG, axis=1)
    shapes = collections.Counter((int((a * a).sum()), tuple(sorted(abs(int(t)) for t in a if t)), int(d))
                                 for a, d in zip(coeff, divs))
    res["classes of hyperplanes through e"] = {str(k): v for k, v in sorted(shapes.items())}
    check("the vectors of square -2 and -4 of e^perp modulo e: 760 of the form +-Y_i +- Y_j, 77520 of the form "
          "+-Y_i +- Y_j +- Y_k +- Y_l, 40 of the form +-2 Y_i",
          shapes == {(2, (1, 1), 1): 760, (4, (1, 1, 1, 1), 1): 77520, (4, (2,), 2): 40})
    odd = I64([int(t) for t in 2 * Y[19] + eo])
    check("2 Y_i + k e is a root (divisibility 2) iff k is even", div(R, odd) == 1 and div(R, odd + e) == 2)

    # --- the chamber ---
    facets = [2 * Y[0], Y[1] - Y[0], Y[2] - Y[1]] + [Y[i] - Y[i - 1] - Y[i - 2] - Y[i - 3] for i in range(3, 20)]
    facets += [eo - 2 * Y[19], f - 2 * eo]
    facets = [tuple(int(t) for t in r) for r in facets]
    # The base point: y_i = 2^i / 2^22, s = 5, in the horoball (x, x) > 4 (x, e)^2 of the cusp
    p = 2 ** 22 * (f + 5 * eo) - sum(2 ** (i + 1) * Y[i] for i in range(20))
    p = tuple(int(t) for t in 2 * p)
    t0 = time.time()
    K = ArrangementChamber(arr, p, tuple(int(t) for t in e))
    K.run()
    print(f"    traced in {time.time() - t0:.0f} s: {len(K.vertices)} vertices, {len(K.facets)} facets")
    check("the base point y_i = 2^(i-22), s = 5 lies over Delta, in the horoball of e and inside C",
          arr.in_horoball(p, e) and all(int(t) > 0 for t in S.walls.astype(object) @ G @ np.array(p, dtype=object))
          and all(int(np.array(r, dtype=object) @ G @ np.array(p, dtype=object)) > 0 for r in facets[:-1]))
    check("the trace of K is closed, and the cone of its facets has exactly the vertices found (double description)",
          K.closed and K.check())
    check("K is the simplex {y in Delta, s >= 2}: 22 facets (the 21 through e and f - 2 e), 22 simple vertices",
          set(K.facets) == set(facets) and len(K.vertices) == 22
          and all(len(rec["facets"]) == 21 and len(rec["neighbours"]) == 21 for rec in K.vertices.values()))
    check("K lies in C, and e is its only cusp",
          all(int(t) >= 0 for v in K.vertices for t in S.walls.astype(object) @ G @ np.array(v, dtype=object))
          and K.cusps == [tuple(int(t) for t in e)])
    wall_set = {tuple(int(t) for t in w) for w in S.walls}
    print("    The facets of K (s = (f, x), y_i = (Y_i, x) for (x, e) = 1), with the opposite vertices: the square of "
          "the primitive vector\n    and the number of the hyperplanes of the arrangement through it")
    print("     #  facet                                  square  kind                 opposite vertex: square, "
          "hyperplanes")
    res["facets"] = []
    for k, r in enumerate(facets):
        ro = np.array(r, dtype=object)
        sq, d = int(ro @ G @ ro), div(R, I64(r))
        kind = ("wall of C, divisorial" if sq == -2 else "wall of C, root") if r in wall_set else \
            ("root" if d == 2 else "not a root")
        opposite = [v for v, rec in K.vertices.items() if r not in rec["facets"]]
        assert len(opposite) == 1
        v = opposite[0]
        vo = np.array(v, dtype=object)
        ve = int(vo @ G @ eo)
        ys = [Fraction(int(t), ve) for t in Y @ G @ vo] if ve else None
        row = {"facet": list(r), "inequality": inequality(*coordinates(r)), "square": sq, "divisibility": d,
               "kind": kind, "opposite vertex": list(v), "square of the vertex": int(vo @ G @ vo),
               "hyperplanes through the vertex": K.vertices[v]["count"],
               "y of the vertex": [str(t) for t in ys] if ys else None,
               "s of the vertex": str(Fraction(int(vo @ G @ f), ve)) if ve else None}
        res["facets"].append(row)
        print(f"    {k + 1:>2}  {row['inequality']:<38} {sq:>5}   {kind:<21} {row['square of the vertex']:>12}, "
              f"{row['hyperplanes through the vertex']}" + (" (the cusp e: classes)" if not ve else ""))
    check("the finite vertices of K lie over the vertices of Delta with s = 2",
          all(x["s of the vertex"] in ("2", None) for x in res["facets"]))
    kinds = collections.Counter(x["kind"] for x in res["facets"])
    res["kinds of facets"] = dict(kinds)
    check("2 facets of K are divisorial (walls of C of square -2); the other 20 have square -4 (1 wall of C)",
          kinds == {"wall of C, divisorial": 2, "wall of C, root": 1, "not a root": 19})
    res["chamber"] = K.to_dict()
    print("    => the birational model X_K with this Kähler cone has a simplicial nef cone with 22 extremal rays:\n"
          "       the isotropic class e (the unique Lagrangian fibration of X_K, e^perp / e = D_20(-1)) and 21 big "
          "and nef classes;\n       2 of its 22 facets are divisorial contractions, the other 20 are flopping "
          "contractions (MBM classes of square -4)")
    return res


# =====================================================================================================================
# Step 8: a Kähler-type chamber at every cusp
# =====================================================================================================================

FLAG_BASE = 16      # the ratio of the consecutive coordinates of the flag points of cusp_chambers()
CUSP_SAMPLES = 10   # the samples of the Whitney number w_20 at each cusp
# w_20 for the hyperplanes u^perp, u of norm 2 and 4 in N_e: (mean, standard error) of 2000 samples (a separate run)
CUSP_ESTIMATES = {
    "D_20": (1.083e+66, 3.5e+64),
    "3 A_1 + A_17": (1.314e+65, 5.1e+63),
    "D_12 + E_8": (3.925e+65, 1.8e+64),
    "D_4 + D_16": (9.325e+64, 6e+63),
    "D_8 + D_12": (2.245e+65, 7.2e+63),
    "A_15 + D_5": (1.725e+65, 6.3e+63),
    "D_4 + 2 D_8": (1.632e+65, 6.2e+63),
    "D_4 + 2 E_8": (9.577e+64, 6.2e+63),
    "A_3 + A_11 + E_6": (1.394e+65, 4.5e+63),
    "2 A_7 + D_5": (1.204e+65, 3.8e+63),
    "3 A_1 + D_10 + E_7": (1.356e+65, 5.3e+63),
    "D_6 + 2 E_7": (1.953e+65, 7.4e+63),
    "3 E_6": (1.276e+65, 4.5e+63),
    "2 A_1 + 2 A_9": (1.302e+65, 4.5e+63),
    "2 A_1 + 3 D_6": (1.293e+65, 4.9e+63),
    "4 A_5": (1.093e+65, 3.4e+63),
    "5 D_4": (1.228e+65, 4.4e+63),
    "A_11 + D_7": (1.371e+65, 5.1e+63),
}


def weyl_order(types) -> int:
    """The order of the Weyl group of the given types, e.g. ["B_3", "A_17"]."""
    exceptional = {("E", 6): 51840, ("E", 7): 2903040, ("E", 8): 696729600, ("F", 4): 1152, ("G", 2): 12}
    order = 1
    for t in types:
        letter, n = t[0], int(t.split("_")[1])
        order *= {"A": math.factorial(n + 1), "B": 2 ** n * math.factorial(n), "C": 2 ** n * math.factorial(n),
                  "D": 2 ** (n - 1) * math.factorial(n)}.get(letter) or exceptional[(letter, n)]
    return order


def alcove_vertex(S: Setup, e):
    """(f, through, at): an isotropic f in R with (e, f) = 1 and (f, w) >= 0 for the walls w of C through the cusp
    e (their indices: through), found from any such f by the reflections in these walls; at: the indices of the
    walls through e orthogonal to f."""
    e, G, W = I64(e), S.G, S.walls
    through = [int(i) for i in np.flatnonzero(W @ G @ e == 0)]
    f, _ = cusp_frame(S, e)
    moved = True
    while moved:
        moved = False
        for i in through:
            c = int(f @ G @ W[i])
            if c < 0:
                f = f - (2 * c // int(S.gram_walls[i, i])) * W[i]
                moved = True
    return f, through, [i for i in through if int(f @ G @ W[i]) == 0]


def flag_point(S: Setup, e, f, at, base: int = FLAG_BASE):
    """(p, order): the walls w_1, ..., w_n (their indices: order) of the list at (the walls of C through e and f,
    linearly independent) in the order described below, and the integer vector p proportional to
    4 base^n (f + 5 e) + q, where q in <e, f>^perp has (q, w_k) = base^(k-1).

    The order: the connected components of the Coxeter diagram of the walls by the smallest index; in a component
    the walls in the breadth-first order from the wall with the smallest (valency, square, index), the neighbours
    by the index; and the whole list reversed."""
    gw = S.gram_walls
    rest, order = sorted(at), []
    while rest:
        nb = {i: [j for j in rest if j != i and gw[i, j] != 0] for i in rest}
        comp, stack = {rest[0]}, [rest[0]]
        while stack:
            for j in nb[stack.pop()]:
                if j not in comp:
                    comp.add(j)
                    stack.append(j)
        start = min(comp, key=lambda i: (len(nb[i]), int(gw[i, i]), i))
        queue, seen = [start], {start}
        while queue:
            i = queue.pop(0)
            order.append(i)
            for j in nb[i]:
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
        rest = [i for i in rest if i not in comp]
    order.reverse()
    n = len(order)
    W = S.walls[order].astype(object)
    inv = fl.fmpq_mat(fl.fmpz_mat(S.gram_walls[np.ix_(order, order)].tolist())).inv()
    coef = [sum(base ** i * inv[i, j] for i in range(n)) for j in range(n)]
    den = math.lcm(*[int(c.q) for c in coef])
    q = sum((int(c.p) * (den // int(c.q))) * W[j] for j, c in enumerate(coef))
    p = 4 * base ** n * den * (I64(f).astype(object) + 5 * I64(e).astype(object)) + q
    return tuple(int(t) for t in p), order


def cusp_chamber(S: Setup, arr: Arrangement, diagram: WallDiagram, e, trace: bool = False,
                 samples: int = CUSP_SAMPLES) -> dict:
    """The chamber K_e of cusp_chambers() at the cusp e of C: its description and the conditions of the lemma
    (the keys 'ok ...'), without the checks."""
    G, Gi = S.G.astype(object), S.G
    e = I64(e)
    eo = e.astype(object)
    f, through, at = alcove_vertex(S, e)
    fo = f.astype(object)
    res = {"cusp": e.tolist(), "f": f.tolist(), "walls through e and f": type_string(diagram.type(at))}
    res["ok vertex"] = (len(at) == 20 and fl.fmpz_mat(S.walls[at].tolist()).rank() == 20
                        and bool((S.walls[through] @ Gi @ f >= 0).all()) and not bool((S.walls @ Gi @ f >= 0).all()))
    res["order of the Weyl group"] = weyl_order(diagram.type(at))
    p, order = flag_point(S, e, f, at)
    po = np.array(p, dtype=object)
    res["base point"], res["order of the walls"] = list(p), order
    res["ok point"] = arr.in_horoball(p, e) and all(int(t) > 0 for t in S.walls.astype(object) @ G @ po)
    # --- the cell: the cone at the cusp ---
    candidates = arr.cusp_vectors(e, p)
    facets, rays, _ = local_cone(arr, candidates, p, tuple(int(t) for t in e))
    res["classes of hyperplanes through e"] = len(candidates)
    r0 = fo - 2 * eo
    vertices, norms = [], []
    for d in rays:
        do = np.array(d, dtype=object)
        x = do - int(r0 @ G @ do) * eo
        g = math.gcd(*[int(t) for t in x])
        x = x // g
        xe = int(x @ G @ eo)
        vertices.append(tuple(int(t) for t in x))
        norms.append(Fraction(4) - Fraction(int(x @ G @ x), xe * xe) if xe > 0 else None)
    res["ok lemma"] = (all(int(t) >= 0 for t in candidates @ (G @ fo)) and None not in norms
                       and max(norms) <= Fraction(3, 2))
    res["largest |y|^2 at the vertices"] = str(max(norms)) if None not in norms else None
    WG = S.walls.astype(object) @ G
    res["ok inside"] = all(int(t) >= 0 for v in vertices for t in WG @ np.array(v, dtype=object))
    res["vertices"] = [e.tolist()] + [list(v) for v in vertices]
    res["squares of the vertices"] = [0] + [int(np.array(v, dtype=object) @ G @ np.array(v, dtype=object))
                                            for v in vertices]
    all_facets = list(facets) + [tuple(int(t) for t in r0)]
    wall_set = {tuple(int(t) for t in w) for w in S.walls}
    kinds = collections.Counter()
    for r in all_facets:
        ro = np.array(r, dtype=object)
        sq, d = int(ro @ G @ ro), div(S.R, I64(r))
        kinds[("wall of C, divisorial" if sq == -2 else "wall of C, root") if r in wall_set else
              ("root" if d == 2 or sq == -2 else "not a root")] += 1
    res["facets"], res["kinds of facets"] = [list(r) for r in all_facets], dict(kinds)
    res["simplex"] = len(facets) == 21 and len(rays) == 21
    # --- the number of the cells at the vertex f of the alcove ---
    N, _ = cusp_lattice(S, e)
    V = np.concatenate([short_vectors(N, 2), short_vectors(N, 4)])
    H = V[V[np.arange(len(V)), (V != 0).argmax(axis=1)] > 0] @ I64(N.A.tolist())
    res["hyperplanes through e and f"] = len(H)
    if samples:
        x = whitney_samples(H, 20, samples, seed=len(H))
        res["sampled w_20 (mean, standard error)"] = [float(x.mean()), float(x.std() / math.sqrt(samples))]
    if trace:
        K = ArrangementChamber(arr, p, tuple(int(t) for t in e))
        K.run()
        res["ok trace"] = (K.closed and K.check() and set(K.facets) == set(all_facets)
                           and set(K.vertices) == set(vertices) | {tuple(int(t) for t in e)}
                           and K.cusps == [tuple(int(t) for t in e)])
        res["hyperplanes through the vertices"] = [K.vertices[v]["count"] for v in vertices]
    return res


def cusp_chambers(S: Setup, cusp_list, trace: bool = False) -> dict:
    """A Kähler-type chamber K_e with the cusp e, for a cusp e of each of the 18 classes; the chambers at a cusp.

    The half-space model at a cusp e. Let f be isotropic with (e, f) = 1, so that R = <e, f> + N, N = N_e (negative
    definite; | | is its norm with the sign changed, y.u its product with the sign changed). The points of the
    future cone are x = f + s e - y up to scaling, y in N x R, with (x, x) = 2 s - |y|^2 > 0. For
    r = a e + b f + u (u in N) of square -d: (r, x) = a + b s + u.y, a = (|u|^2 - d) / (2 b) if b != 0, and
        (r, x) = (b / 2) (|y + u / b|^2 + (x, x) - d / b^2):
    the hyperplanes with b = 0 are 'vertical' (u.y = -a: the affine arrangement A_e in N x R of the hyperplanes
    u.y = k, k in Z, for all the u of norm 2 and 4 of N), and the others are hemispheres of radius sqrt(d) / b
    centred at the points -u / b (for b = 1, d = 4: all the points of N). The chambers with the cusp e are
        K(D) = {y in the cell D of A_e, x above the hemispheres},
    and those in C correspond to the cells D in the alcove P_e of the walls of C through e (a product of simplices:
    the affine diagram of step 5). So there are finitely many of them, as many as the cells of A_e in P_e.

    Lemma. Let D be a cell of A_e with 0 in its closure and |y|^2 <= 3/2 on D. Then K(D) = {y in D, s >= 2}: the
    cone over D with the apex e, cut by the hyperplane of r_0 = f - 2 e (square -4, not a root); e is its only
    cusp, and its other vertices lie over the vertices of D.
    Proof. |u.y| <= 1 on D for the u of norm 2 and 4 (the hyperplanes u.y = 0, +-1 do not meet D), so
    |y + u|^2 - |y|^2 = |u|^2 + 2 u.y >= 0 for these u, and for |u|^2 >= 6 as well, as |y| <= |u| / 2. Hence for
    b = 1: 2 (r, x) >= 2 s - d >= 0 if s >= 2, and for b >= 2: (2 / b) (r, x) >= 2 s - 3/2 - 1 > 0. No hyperplane
    of the arrangement meets {y in D, s > 2}, and s = 2 is the hyperplane of r_0. On it (x, x) = 4 - |y|^2 > 0.

    The chambers K_e. The walls of C through e always contain 20 linearly independent walls through an isotropic
    f as above (alcove_vertex: a vertex of P_e in N; f is not in the closure of C). Let D_e be the cell of the
    point y of the alcove with the products base^(k-1) (up to a small factor) with these walls, in the order of
    flag_point: a 'lexicographic' cell at the vertex. The conditions of the lemma are verified at the vertices of
    D_e (the cone at e is computed by local_cone), so K_e = K(D_e) is known. In all the 18 cases D_e is a simplex:
    K_e is a simplex with 22 facets and 22 vertices, as the chamber of chamber_d20 (which belongs to another cell
    at the same vertex f of the alcove of the D_20 cusp). Other orders of the walls and smaller bases often give
    cells with more facets (up to 28) and hundreds of vertices. With trace=True the chambers are also traced by
    ArrangementChamber, which does not use the lemma (about half a minute for each cusp): the same facets and
    vertices are found. The finite vertices have squares from 4 (the vertex f + 2 e over y = 0, on all the
    hyperplanes u^perp and on that of f - 2 e) to 2 * 10^10.

    The number of the chambers at e. The cells of A_e with 0 in the closure are the regions of the central
    arrangement of the hyperplanes u^perp, u of norm 2 and 4 in N (34000 to 39000 hyperplanes in R^20); the Weyl
    group of the 20 walls acts freely on them, and those in P_e are the regions in one Weyl chamber. Their number
    is (w_0 + ... + w_20) / |Weyl| >= 2 w_20 / |Weyl| (Zaslavsky), and w_20 is estimated by whitney_samples as in
    step 10: a separate run with 2000 samples for each class is recorded in CUSP_ESTIMATES and used in the table
    (w_20 = 10^65 to 10^66, with standard errors of 3 to 7%; w_18 / w_20 is about 0.004), and a few samples are
    taken here for comparison (the order of magnitude only). These are the chambers at one vertex of the alcove,
    a part of the chambers at the cusp; the birational models they give are pairwise non-isomorphic up to the
    stabilizer of e in Gamma_C, of order at most 2880."""
    print("\nStep 8. A Kähler-type chamber at every cusp")
    res = {"cusps": []}
    arr = Arrangement(S.R, [2, 4])
    diagram = WallDiagram(S.R, [tuple(int(x) for x in w) for w in S.walls])
    print("    The columns: the roots of N_e; the walls of C through e and the vertex f of the alcove; the vectors of "
          "norm 2 and 4 of N_e;\n    the facets of K_e: divisorial (walls of C of square -2) + walls of C of square "
          "-4 + other vectors of square -4;\n    its vertices; the largest |y|^2 at the vertices; the estimated "
          "number 2 w_20 / |Weyl| of the chambers in C at the edge (e, f):\n    from the recorded run, and from "
          f"{CUSP_SAMPLES} samples taken here")
    print("     #  roots of N_e         walls at f           vectors  facets       vertices  |y|^2    chambers")
    t0 = time.time()
    for n, c in enumerate(cusp_list):
        row = cusp_chamber(S, arr, diagram, c["vector"], trace)
        row["roots of N_e"] = c["roots of N_e"]
        weyl = row["order of the Weyl group"]
        w20 = CUSP_ESTIMATES[c["roots of N_e"]]
        row["w_20, 2000 samples (mean, standard error)"] = list(w20)
        row["chambers in C at the edge (e, f), estimated"] = 2 * w20[0] / weyl
        here = 2 * row.get("sampled w_20 (mean, standard error)", [0])[0] / weyl
        res["cusps"].append(row)
        k = row["kinds of facets"]
        print(f"    {n + 1:2d}  {c['roots of N_e']:20s} {row['walls through e and f']:20s} "
              f"{row['classes of hyperplanes through e']:6d}   {k.get('wall of C, divisorial', 0)} + "
              f"{k.get('wall of C, root', 0)} + {k.get('not a root', 0):2d}   {len(row['vertices']):6d}    "
              f"{float(Fraction(row['largest |y|^2 at the vertices'] or 0)):.3f}    "
              f"{row['chambers in C at the edge (e, f), estimated']:.1e} ({here:.0e})")
    rows = res["cusps"]
    print(f"    ({time.time() - t0:.0f} s)")
    check("at every cusp e: an isotropic f with (e, f) = 1 on 20 independent walls of C through e, non-negative on "
          "the others through e, and not in the closure of C", all(r["ok vertex"] for r in rows))
    check("the flag points lie inside C and in the horoballs of the cusps", all(r["ok point"] for r in rows))
    check("the cells D_e: f lies in the closure and |y|^2 <= 3/2 at the vertices, so K_e = {y in D_e, s >= 2} "
          "(lemma)", all(r["ok lemma"] for r in rows))
    check("every K_e is a simplex: the 21 facets through e and that of f - 2 e; 22 vertices, e the only cusp",
          all(r["simplex"] and len(r["facets"]) == 22 and len(r["vertices"]) == 22
              and r["squares of the vertices"].count(0) == 1 for r in rows))
    check("every K_e lies in C; its facets of square -2 are walls of C, and no other root is a facet",
          all(r["ok inside"] and "root" not in r["kinds of facets"] for r in rows))
    divisorial = sorted({r["kinds of facets"].get("wall of C, divisorial", 0) for r in rows})
    check(f"K_e has 1 or 2 divisorial facets (found: {divisorial}); the others are flopping walls of square -4",
          set(divisorial) <= {1, 2})
    if trace:
        check("the traces of the chambers K_e (ArrangementChamber) give the same facets and vertices",
              all(r["ok trace"] for r in rows))
    res["simplices"] = sum(r["simplex"] for r in rows)
    print("    => at every cusp e of C there is a birational model of X whose nef cone is a simplex with 22 extremal "
          "rays:\n       the class e of its Lagrangian fibration and 21 big and nef classes; its 1 or 2 divisorial "
          "facets are walls of C,\n       the other facets are flopping contractions (MBM classes of square -4)")
    return res
