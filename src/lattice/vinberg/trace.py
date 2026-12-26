"""Edge tracing: the fundamental chamber of a reflective lattice, found and certified in one pass.

Let L be a lattice of signature (1, n - 1) and C a chamber of its reflection group W. No mirror of W crosses
an edge of C in a relative interior point: near such a point, C is the wedge of the n - 2 walls through the
edge times a line along it, and a mirror transversal to the edge would cut the interior of C. So an edge of
C, followed from one of its ends, ends exactly at the first mirror crossing its line, or at the ideal point
of its line if no mirror crosses it before. If C has finite volume, its 1-skeleton (the finite and ideal
vertices and the edges) is finite and connected, so following all the edges from one vertex finds every
vertex, every edge and every wall of C (each wall contains a vertex), and the result is correct by
construction.

The walls of C at a new vertex are found locally (they need not be the mirrors found crossing the edge):
  - at a finite vertex q, the roots orthogonal to q form a finite root system R_q of rank n - 1
    (walls.point_roots); the walls of C at q are its simple roots for the chamber of R_q containing
    C. If F are the walls of C along the incoming segment and u points from q back along it, this is the
    chamber containing u + eps y, where y in span(F) has (y, w) = 1 for w in F (_local_walls);
  - at an ideal vertex z (a cusp), the roots through z form an affine root system; the walls of C at z
    are the walls of its chamber containing C, found by Vinberg's acceptance criterion among the roots
    through z, closest to a point m of the incoming segment first, with the walls F through m as the
    walls at the base point (_cusp_local_walls). In each class of parallel roots (cusp_root_classes),
    only the closest one can be accepted.
A finite vertex has exactly n - 1 walls and n - 1 edges, obtained by dropping one wall. At a cusp, the walls
form an affine diagram with k components and n - 2 + k nodes, and the edges are obtained by dropping one
node from each component.

Following an edge (_trace_ray) from a point a in the direction u, i.e. along x(t) = a + t u, t > 0:
  - if a known wall crosses the line inside hyperbolic space, the first such point b is a candidate end,
    and the segment (a, b) is checked with edge_crossing_roots: the edge ends at the first root crossing
    it, or at b;
  - otherwise, if the ideal end of the line is rational (an isotropic vector z), (a, z) is checked in the
    same way, and the edge ends at the first crossing, or at the cusp z;
  - otherwise (an irrational ideal point; then a is finite, and the plane of the edge is anisotropic), walk
    along Conway's river of the plane: the positive vectors on its bank ahead of a approach the ideal point
    (one period of the river shifted by its automorphism), and the segments between them are checked one
    after the other (overlapping, so that no point is missed) until a crossing is found; for a chamber of
    finite volume this terminates. The bank vectors have small norms and consecutive ones are close, so
    every segment costs about the same (_river). The walk is bounded: one period of a translation of the line which
    extends to an automorphism of L decides it (see trace_ray).

The starting vertex is found by descending from a base point p (with a chamber at p): from a point q in the
relative interior of a face, follow a generic direction inside the face to the first mirror, which lies on a
face of higher codimension, until a vertex is reached.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import struct
import tempfile
import time
from array import array
import multiprocessing
import multiprocessing.connection
import pickle
from collections import deque
from concurrent.futures import Future
from functools import cached_property
from fractions import Fraction
from itertools import product
from typing import Dict, List, Tuple
import numpy as np
import flint as fl
from lattice._matrix import IMat, imat, imat2flz, nrows
from lattice.lattice import Lattice
from lattice.enumeration import SearchBudgetExceeded, root_search_budget, set_root_search_budget
from lattice.vinberg.walls import cusp_walls, point_roots
from lattice.binary import BinLattice
from lattice._matrix import inv2x2
from lattice.vinberg.edges import edge_crossing_roots, lll_negative_definite, edge_cpp, fits_int64
from lattice.vinberg.coxeter import WallDiagram


class InfiniteGeodesic(RuntimeError):
    """No mirror crosses the geodesic of a rational anisotropic plane through a point a of the closed chamber: the
    chamber contains a whole geodesic with irrational ends, so it has infinite volume and the lattice is not
    reflective. Raised by trace_ray when the walk along the river covers a whole period of the stabilizer of the
    plane (see _river) without a crossing. Attributes: a, u (the point and direction), basis (of the binary lattice
    M = Pi cap L), g (the 2 x 2 matrix of the translation, acting on rows of coordinates in basis; g + identity on
    Pi^perp is in O(L)), k (the power of the fundamental automorphism of M)."""

    def __init__(self, a, u, basis, g, k):
        self.a, self.u, self.basis, self.g, self.k = a, u, basis, g, k
        super().__init__(f"No mirror crosses the geodesic through {_key(a)} in the direction {_key(u)}: the chamber "
                         f"has infinite volume, and the lattice is not reflective (one period of the stabilizer of "
                         f"the plane, the {k}-th power of its fundamental automorphism, was checked)")


def _prim(v) -> IMat:
    v = imat([int(x) for x in v])
    g = math.gcd(*[int(x) for x in v])
    return v // g if g > 1 else v


def _key(v) -> Tuple[int, ...]:
    return tuple(int(x) for x in v)


def _rank(rows) -> int:
    return imat2flz(imat(rows)).rank() if len(rows) else 0


def _simple_roots(L: Lattice, roots: List[IMat], direction: IMat) -> List[IMat]:
    """The simple roots of the finite root system roots for the chamber containing direction, which must
    be orthogonal to none of them: the positive roots by increasing (direction, r), kept if linearly
    independent of those kept before."""
    if not roots:
        return []
    R = np.array([[int(x) for x in r] for r in roots], dtype=object)
    p = R @ (np.array(L.A.tolist(), dtype=object) @ np.array([int(x) for x in direction], dtype=object))
    if any(x == 0 for x in p):
        raise ValueError("The direction is orthogonal to a root")
    order = sorted((i for i in range(len(roots)) if p[i] > 0), key=lambda i: p[i])
    simple = []
    for i in order:
        if _rank(simple + [roots[i]]) > len(simple):
            simple.append(roots[i])
    return simple


def _dual_in_span(L: Lattice, F: List[IMat]) -> IMat:
    """An integral vector y in the span of F with (y, w) equal to the same positive integer for all w in F."""
    if not F:
        return imat([0] * L.rank)
    G = fl.fmpq_mat(imat2flz(L.batch_prod(imat(F), imat(F))))
    c = G.solve(fl.fmpq_mat(len(F), 1, [1] * len(F)))
    den = math.lcm(*[int(c[i, 0].q) for i in range(len(F))])
    coeffs = imat([int(c[i, 0] * den) for i in range(len(F))])
    return coeffs @ imat(F)


def _local_walls(L: Lattice, q: IMat, F: List[IMat], u: IMat) -> List[IMat]:
    """The walls of the chamber at the finite point q, given the walls F of the chamber along the incoming
    segment (all of them pass through q) and the direction u (orthogonal to q and F) from q back along it."""
    roots = point_roots(L, q)
    y = _dual_in_span(L, F)
    A = np.array(L.A.tolist(), dtype=object)
    R = np.array([[int(x) for x in r] for r in roots], dtype=object)
    pu = R @ (A @ np.array([int(x) for x in u], dtype=object)) if len(roots) else []
    py = R @ (A @ np.array([int(x) for x in y], dtype=object)) if len(roots) else []
    # dir = K u + y with K so large that the sign of (dir, r) is that of (u, r) when it is nonzero; the roots
    # orthogonal to u are orthogonal to the incoming segment, hence in span(F), and (y, r) != 0 for them
    K = 1
    for a, b in zip(pu, py):
        if a != 0:
            K = max(K, abs(b) // abs(a) + 1)
        elif b == 0:
            raise ValueError("A root is orthogonal to the incoming segment but not in the span of its walls")
    walls = _simple_roots(L, roots, K * u + y)
    keys = {_key(w) for w in walls}
    if not all(_key(w) in keys for w in F):
        raise RuntimeError("The local walls do not contain the walls of the incoming segment")
    return walls


def _next_walls(L: Lattice, W: List[IMat], a: IMat, end: IMat, end_roots: List[IMat]) -> List[IMat]:
    """The walls at the finite end of an edge with walls W, followed from a: W and the one more simple root
    alpha of the root system at end. In the ordering of _local_walls, dir = K u + y with u = (end, end) a -
    (a, end) end and K large, (dir, r) = K (end, end) (r, a) + (y, r) for the roots r through end, so alpha is
    the root through end with the smallest (r, a) > 0, then the smallest (y, r): all these roots are among
    end_roots (the roots through end crossing the line of the edge, from the edge search)."""
    if not end_roots:
        raise RuntimeError("No root through the end of an edge")
    y = _dual_in_span(L, W)
    R = np.array([[int(x) for x in r] for r in end_roots], dtype=object)
    RA = R @ np.array(L.A.tolist(), dtype=object)
    pa = RA @ np.array([int(x) for x in a], dtype=object)
    py = RA @ np.array([int(x) for x in y], dtype=object)
    alpha = end_roots[min(range(len(end_roots)), key=lambda i: (pa[i], py[i]))]
    if not all(L.product(alpha, w) >= 0 for w in W):
        raise RuntimeError("The new wall at a vertex makes an obtuse angle with the walls of the edge")
    return list(W) + [alpha]


def _cusp_local_walls(L: Lattice, z: IMat, F: List[IMat], m: IMat) -> List[IMat]:
    """The walls of the chamber at the cusp z, given a finite point m on the incoming segment (from m to z)
    and the walls F of the chamber through m: Vinberg's acceptance among the roots through z, with base
    point m and base walls F."""
    A = np.array(L.A.tolist(), dtype=object)
    cands = cusp_walls(L, z, m)
    if cands:
        C = np.array([[int(x) for x in r] for r in cands], dtype=object)
        CA = C @ A
        pm = CA @ np.array([int(x) for x in m], dtype=object)
        norms = (CA * C).sum(axis=1)
        keep = [k for k in range(len(cands)) if pm[k] > 0]
        keep.sort(key=lambda k: Fraction(int(pm[k]) ** 2, -int(norms[k])))
    else:
        keep = []
    # The products of the candidates with the base walls F at once, and with the accepted ones as they come
    # (only a few candidates are accepted)
    Fm = np.array([[int(x) for x in w] for w in F], dtype=object).reshape(len(F), L.rank)
    PF = (CA[keep] @ Fm.T) if keep and len(F) else np.zeros((len(keep), 0), dtype=object)
    accepted_idx = []
    for i in range(len(keep)):
        if not (PF[i] >= 0).all():
            continue
        row = CA[keep[i]]
        if all(row @ C[keep[j]] >= 0 for j in accepted_idx):
            accepted_idx.append(i)
    accepted = list(F) + [cands[keep[i]] for i in accepted_idx]
    if _rank(accepted) != L.rank - 1:
        raise RuntimeError(f"The roots through the cusp {_key(z)} have rank {_rank(accepted)} < {L.rank - 1}: "
                           f"the chamber has infinite volume")
    return accepted


def _components(L: Lattice, walls: List[IMat]) -> List[List[int]]:
    """The connected components of the Coxeter diagram of the walls (edges: nonzero products)."""
    k = len(walls)
    G = L.batch_prod(imat(walls), imat(walls))
    seen, comps = set(), []
    for i in range(k):
        if i in seen:
            continue
        comp, stack = [], [i]
        seen.add(i)
        while stack:
            j = stack.pop()
            comp.append(j)
            for l in range(k):
                if l not in seen and G[j, l] != 0:
                    seen.add(l)
                    stack.append(l)
        comps.append(sorted(comp))
    return comps


# --- the work on edges, vertices and cusps (run in the main process or in worker processes) ---

def _crossing(L: Lattice, a: IMat, b: IMat, found) -> Tuple[IMat, bool, List[IMat]]:
    """The first crossing point of the segment (a, b) from the result of edge_crossing_roots, with all the
    roots crossing there (the result lists all the roots crossing the segment, sorted by position)."""
    r, t0 = found[0]
    A, B = L.product(r, a), L.product(r, b)
    return _prim(-B * a + A * b), False, [r for r, t in found if t == t0]


def trace_ray(L: Lattice, a: IMat, u: IMat, walls: List[IMat], complement: IMat = None,
              max_steps: int = None, use_cpp: bool = True) -> Tuple[IMat, bool, List[IMat]]:
    """Follows x(t) = a + t u, t > 0, from the point a (finite or ideal, in the closure of the chamber) to the
    first mirror, or to the ideal end of the line; walls are known walls, used to predict the end (the result
    does not depend on them). Returns (end, ideal, end_roots), where end_roots are all the roots through a
    finite end with (r, a) > 0 (None for an ideal end). complement is an optional LLL-reduced basis of the
    orthogonal complement of the line in L.

    For an irrational ideal end, the walk along the river is bounded: the stabilizer of the plane contains a
    translation g of the line with g + identity on Pi^perp in O(L) (see _river), so the set of mirrors crossing the
    line is invariant under g, and checking the segment (a, g(a)] decides the whole line. If no mirror crosses it,
    InfiniteGeodesic is raised (the chamber has infinite volume). From a vertex of the chamber this cannot happen:
    the mirror of a wall at a not containing the line crosses it at a, so its image crosses it at g(a), and the
    edge ends at g(a) at the latest. max_steps optionally bounds the number of bank vectors further."""
    p, c, q = L.square(a), L.product(a, u), L.square(u)
    # The candidate end from the known walls not through a: (w, a) + t (w, u) = 0 with t > 0
    best = None
    if walls:
        W = np.array([[int(x) for x in w] for w in walls], dtype=object)
        WA = W @ np.array(L.A.tolist(), dtype=object)
        pa = WA @ np.array([int(x) for x in a], dtype=object)
        pu = WA @ np.array([int(x) for x in u], dtype=object)
        for wa, wu in zip(pa, pu):
            if wa > 0 and wu < 0:
                t = Fraction(int(wa), -int(wu))
                if best is None or t < best:
                    best = t
    if best is not None:
        b = _prim(best.denominator * a + best.numerator * u)
        if L.square(b) > 0:
            found = edge_crossing_roots(L, a, b, include_end=True, complement=complement, use_cpp=use_cpp)
            # The crossings come first, then the roots through b (t = None)
            if found and found[0][1] is not None:
                return _crossing(L, a, b, found)
            return b, False, [r for r, t in found if t is None]
    # The ideal end of the line: (a + t u)^2 = p + 2 t c + t^2 q = 0 for the root t_inf > 0. From a finite
    # point, u is orthogonal to a, so q < 0; from a cusp, u is the other isotropic vector of the plane
    # (q = 0), and the ideal end is u itself
    if q > 0:
        raise RuntimeError("The direction of a ray must not be timelike")
    if q == 0:
        z, disc = u, None
    else:
        disc = c * c - p * q
        s = math.isqrt(disc)
        # t_inf = (c + sqrt(disc)) / (-q)
        z = _prim((-q) * a + (c + s) * u) if s * s == disc else None
    if z is not None:
        found = edge_crossing_roots(L, a, z, complement=complement, use_cpp=use_cpp)
        if found:
            return _crossing(L, a, z, found)
        return z, True, None
    # Irrational ideal end (then a is finite): walk along Conway's river of the plane, through the positive
    # vectors on its bank ahead of a, and check overlapping segments between them
    if p <= 0:
        raise RuntimeError("Irrational ideal end from an ideal point")
    river = _river(L, a, u)
    position = river["position"]
    points = [a]
    for b in river["points"]:
        points.append(b)
        if len(points) >= 3:
            # (points[-3], b) contains points[-2] in its interior; the previous segment ended at points[-2], so the
            # segments checked so far cover the open interval (a, b)
            start = points[-3]
            found = edge_crossing_roots(L, start, b, complement=complement, use_cpp=use_cpp)
            if found:
                return _crossing(L, start, b, found)
            if position(b) > river["period_end"]:
                raise InfiniteGeodesic(a, u, river["basis"], river["g"], river["k"])
        if max_steps is not None and len(points) > max_steps:
            break
    raise RuntimeError(f"No mirror found along the ray from {_key(a)} after {max_steps} steps")


def _plane_period(L: Lattice, basis: IMat, eps: np.ndarray, max_k: int = 10 ** 6) -> int:
    """The smallest k >= 1 such that eps^k + identity on Pi^perp preserves L, for an automorphism eps of the binary
    lattice M with the given basis (acting on rows of coordinates): eps^k must act trivially on the projection of L
    to Pi modulo M, i.e. on the glue group L / (M + M^perp), whose order is the index of M + M^perp in L. The
    projection of e_i has the coordinates c_i = (e_i A P^T) G^-1 (P the basis, G = P A P^T), and the condition is
    c_i eps^k = c_i modulo Z^2."""
    P = np.array([[int(x) for x in r] for r in basis], dtype=object)
    A = np.array(L.A.tolist(), dtype=object)
    G = P @ A @ P.T
    g00, g01, g11 = int(G[0, 0]), int(G[0, 1]), int(G[1, 1])
    det = g00 * g11 - g01 * g01
    # det G^-1 = [[g11, -g01], [-g01, g00]], so det * c_i is integral; work modulo D = |det|
    C = (A @ P.T) @ np.array([[g11, -g01], [-g01, g00]], dtype=object)
    D = abs(det)
    C = C % D
    E = np.array([[1, 0], [0, 1]], dtype=object)
    e = np.array([[int(x) for x in r] for r in eps], dtype=object)
    for k in range(1, max_k + 1):
        E = (E @ e) % D
        if not ((C @ (E - np.eye(2, dtype=int).astype(object))) % D).any():
            return k
    raise RuntimeError(f"The period of the plane exceeds {max_k}")


def _river(L: Lattice, a: IMat, u: IMat) -> dict:
    """The walk along Conway's river of the plane Pi = <a, u> (anisotropic, of signature (1, 1), with u orthogonal
    to a), and the bound for it. Returns a dictionary with:
        points: the positive vectors on the bank of the river, in the order of their positions t along a + t u,
            from the first one with t > 0 towards the ideal end (t -> t_inf), oriented with (x, a) > 0;
        position: the function x -> t;
        g, k, basis: the translation g = eps^k of the binary lattice M = Pi cap L (with this basis), eps its
            fundamental automorphism in the direction of the walk, and k the smallest power such that g + identity
            on Pi^perp is in O(L) (see _plane_period);
        period_end: the position of g(a).

    The bank vectors of one period of the river (BinLattice.river), shifted by the powers of its automorphism
    S, are all the bank vectors; their positions are monotonic along the river. Consecutive ones are close
    (one edge of the river) and have small norms (the values on the bank are bounded by the discriminant), so
    the segments between them are short: the cost of edge_crossing_roots does not grow along the walk."""
    basis = L.saturate([a, u])
    G = L.batch_prod(basis, basis)
    B = BinLattice(G[0, 0], G[1, 1], G[0, 1])
    if B.shift is None:
        raise RuntimeError("The plane of an edge with an irrational end has no periodic river")
    period = []
    for edge in B.river[:-1]:
        if not period or edge.e != period[-1]:
            period.append(edge.e)
    S = imat(B.shift)
    S_inv, _ = inv2x2(B.shift)
    p, q = L.square(a), L.square(u)

    def point(v):
        x = imat([int(c) for c in v]) @ basis
        return x if L.product(x, a) > 0 else -x

    def position(x):
        # x = alpha a + beta u with alpha = (x, a) / (a, a), beta = (x, u) / (u, u); t = beta / alpha
        return Fraction(L.product(x, u) * p, L.product(x, a) * q)

    def shifted(k):
        T = imat([[1, 0], [0, 1]])
        for _ in range(abs(k)):
            T = T @ (S if k > 0 else S_inv)
        return [point(imat(list(e)) @ T) for e in period]

    # The direction of the walk: the positions increase along the river with S, or with S^-1
    t0 = [position(x) for x in shifted(0)]
    t1 = [position(x) for x in shifted(1)]
    step = 1 if t1[0] > t0[0] else -1
    order = (lambda xs: xs) if step == 1 else (lambda xs: xs[::-1])

    # The translation in the direction of the walk: eps = S^step, made proper and preserving the future cone (the
    # sign does not change the positions); its power g = eps^k extends to L by the identity on Pi^perp
    eps = np.array([[int(x) for x in r] for r in (S if step == 1 else imat(S_inv))], dtype=object)
    if eps[0, 0] * eps[1, 1] - eps[0, 1] * eps[1, 0] != 1:
        eps = eps @ eps
    Bm = np.array([[int(x) for x in r] for r in basis], dtype=object)
    Am = np.array(L.A.tolist(), dtype=object)
    # The coordinates of a (a vector of M) in the basis: P P^T c = P a
    Pq = fl.fmpq_mat([[int(x) for x in r] for r in basis])
    sol = (Pq * Pq.transpose()).solve(Pq * fl.fmpq_mat([[int(x)] for x in a]))
    if any(x.q != 1 for x in sol.entries()):
        raise RuntimeError("The start of a ray is not a vector of the binary lattice of its plane")
    a_coords = np.array([int(x) for x in sol.entries()], dtype=object)
    if (a_coords @ eps @ Bm) @ Am @ np.array([int(x) for x in a], dtype=object) < 0:
        eps = -eps
    k = _plane_period(L, basis, eps)
    g = _power(eps, k)
    ga = imat([int(x) for x in a_coords @ g @ Bm])

    def points():
        # Go back to a period starting at a position <= 0, then walk forward from the first point with t > 0
        j = 0
        while position(order(shifted(j))[0]) > 0:
            j -= step
        # The last bank vector of a period can be the first one of the next period: skip repetitions, which would
        # break the overlapping of the segments in trace_ray
        last = position(a)
        while True:
            for x in order(shifted(j)):
                t = position(x)
                if t > last:
                    last = t
                    yield _prim(x)
            j += step

    return {"points": points(), "position": position, "g": g, "k": k, "basis": basis, "period_end": position(ga)}


def _power(M: np.ndarray, k: int) -> np.ndarray:
    """M^k for an object array, by squaring."""
    R = np.array([[1, 0], [0, 1]], dtype=object)
    while k:
        if k & 1:
            R = R @ M
        M = M @ M
        k >>= 1
    return R


def _kernel(L: Lattice, C: IMat, u: IMat) -> IMat:
    """An LLL-reduced basis of {y in span_Z(C) : (y, u) = 0} (C a basis of a negative definite sublattice)."""
    g = imat2flz(L.batch_prod(C, imat([u.tolist()])))  # the column ((c_i, u))
    _, T = g.hnf(transform=True)
    # T g = (gcd, 0, ..., 0)^T, so the rows 2, 3, ... of T span the kernel of g
    K = imat([[int(x) for x in row] for row in T.tolist()[1:]]).reshape(-1, nrows(C)) @ C
    return lll_negative_definite(L, K)


def finite_vertex_edges(L: Lattice, v: IMat, S: List[IMat]) -> Tuple[IMat, List[Tuple[int, IMat]]]:
    """The edges at the finite vertex v with walls S: an LLL-reduced basis C of L cap v^perp (negative
    definite), and the pairs (j, u_j), u_j the direction of the edge without the wall S[j]: u_j = x C with
    x M = e_j, M = (C, S), so that (u_j, S[i]) = 0 for i != j and (u_j, S[j]) > 0."""
    C = lll_negative_definite(L, L.complement([v]))
    Minv = fl.fmpq_mat(imat2flz(L.batch_prod(C, imat([w.tolist() for w in S])))).inv()
    result = []
    for j in range(len(S)):
        row = [Minv[j, i] for i in range(len(S))]
        den = math.lcm(*[int(x.q) for x in row])
        result.append((j, _prim(imat([int(x * den) for x in row]) @ C)))
    return C, result


def cusp_edges(L: Lattice, z: IMat, S: List[IMat]) -> List[Tuple[Tuple[int, ...], IMat]]:
    """The edges at the cusp z with walls S, as pairs (dropped, u): dropped are the positions in S of one wall
    from each component of the Coxeter diagram of S, and u is the other isotropic vector of the plane of the
    edge, oriented into the chamber (the edge is the segment (z, u))."""
    result = []
    comps = cusp_components(L, z, S)
    for dropped in product(*comps):
        rest = [S[i] for i in range(len(S)) if i not in dropped]
        result.append((tuple(dropped), _cusp_direction(L, z, rest, [S[i] for i in dropped])))
    return result


def cusp_components(L: Lattice, z: IMat, S: List[IMat]) -> List[List[int]]:
    """The components of the Coxeter diagram of the walls S at the cusp z (lists of positions in S), checked to form
    an affine diagram of rank n - 2: every component is affine (its Gram matrix is singular, of corank 1), and there
    are n - 2 + k walls for k components; a missing wall would leave an elliptic component (the rank of S would still
    be n - 1) and wrong edges. The edges at z drop one wall from each component."""
    comps = _components(L, S)
    G = imat2flz(L.batch_prod(imat(S), imat(S)))
    for comp in comps:
        if fl.fmpz_mat([[G[i, j] for j in comp] for i in comp]).rank() != len(comp) - 1:
            raise RuntimeError(f"The walls at the cusp {_key(z)} do not form an affine diagram")
    if len(S) - len(comps) != L.rank - 2:
        raise RuntimeError(f"The walls at the cusp {_key(z)} do not form an affine diagram of rank n - 2")
    return comps


def _cusp_direction(L: Lattice, z: IMat, W: List[IMat], D: List[IMat]) -> IMat:
    """The other isotropic vector of the plane of the edge with walls W at the cusp z, oriented into the chamber
    by the dropped walls D."""
    plane = L.complement(W)
    if nrows(plane) != 2:
        raise RuntimeError("The plane of an edge at a cusp is not of rank 2")
    # For b independent of z, (s z + t b)^2 = 0 for (s, t) = (-(b, b), 2 (z, b)); then (u, z) = 2 (z, b)^2 > 0
    b = next(imat([int(x) for x in b]) for b in plane if _rank([z, b]) == 2)
    u = _prim(-L.square(b) * z + 2 * L.product(z, b) * b)
    if not all(L.product(u, d) > 0 for d in D):
        raise RuntimeError("Inconsistent orientation of an edge at a cusp")
    return u


def _edge_direction(L: Lattice, a: IMat, W: List[IMat], D: List[IMat]) -> Tuple[IMat, IMat]:
    """The direction of the edge with walls W at the vertex a (finite or a cusp), oriented into the chamber by the
    other walls D at a; for a finite a, also an LLL-reduced basis of L cap a^perp (else None)."""
    if L.square(a) > 0:
        C, edges = finite_vertex_edges(L, a, list(W) + list(D))
        return edges[-1][1], C
    return _cusp_direction(L, a, W, D), None


def _task_edge(L, max_steps, a, edge_walls, dropped, walls, cpp=True):
    """Traces the edge with walls edge_walls at the vertex a (dropped: the other walls at a); returns (end, ideal,
    new wall at a finite end or None, error). With cpp, the direction and the edge are computed in C++
    (edge_cpp.edge_direction, edge_cpp.trace_edge), except for an irrational ideal end (the walk along the river,
    whose segments are still searched in C++) or if a value might overflow 64/128 bits. If a consistency check
    fails in C++ (the searches there use floating point), the edge is traced again in Python only, and error is
    the message of C++ (else None)."""
    u = C = None
    if cpp and edge_cpp is not None and fits_int64(a, *edge_walls, *dropped, *walls):
        try:
            A, ew = L.A.tolist(), [list(w) for w in edge_walls]
            u = edge_cpp.edge_direction(A, list(a), ew, [list(w) for w in dropped])
            code, end, alpha = edge_cpp.trace_edge(A, int(L.exp), list(a), u, [list(w) for w in walls], ew)
            if code == 0:
                return tuple(end), False, tuple(alpha), None
            if code == 1:
                return tuple(end), True, None, None
        except OverflowError:
            pass
        except SearchBudgetExceeded:
            raise
        except RuntimeError as e:
            return _task_edge(L, max_steps, a, edge_walls, dropped, walls, cpp=False)[:3] + (str(e),)
    a = imat(list(a))
    W = [imat(list(w)) for w in edge_walls]
    if u is None:
        u, C = _edge_direction(L, a, W, [imat(list(w)) for w in dropped])
    else:
        u = imat(list(u))
    complement = _kernel(L, C, u) if C is not None else None  # else computed per search
    try:
        end, ideal, end_roots = trace_ray(L, a, u, [imat(list(w)) for w in walls], complement, max_steps,
                                          use_cpp=cpp)
    except InfiniteGeodesic as e:
        # The mirror of the dropped wall crosses the line at a, so its translate crosses it at g(a) (see trace_ray)
        raise RuntimeError(f"Internal error: no mirror crosses one period of the line of an edge ({e})") from e
    if ideal:
        return _key(end), True, None, None
    alpha = _next_walls(L, W, a, end, end_roots)[-1]
    return _key(end), False, _key(alpha), None


def _task_cusp(L, z, edge_walls, m, cpp=True, drops=True):
    """The walls at a new cusp (reached along an edge with walls edge_walls from the finite point m) and its
    edges: (walls, [dropped], error), dropped the positions in walls of the walls not containing the edge (with
    drops=False, the components of the diagram instead, of which the edges are the products). With cpp, computed in
    C++ (edge_cpp.cusp_walls), except if a value might overflow 64/128 bits; if a consistency check fails in C++,
    the cusp is computed again in Python, and error is the message of C++ (else None)."""
    if cpp and edge_cpp is not None and fits_int64(z, m, *edge_walls):
        try:
            walls, comps = edge_cpp.cusp_walls(L.A.tolist(), int(L.exp), list(z), list(m),
                                               [list(w) for w in edge_walls])
            return [tuple(w) for w in walls], list(product(*comps)) if drops else [list(c) for c in comps], None
        except OverflowError:
            pass
        except SearchBudgetExceeded:
            raise
        except RuntimeError as e:
            return _task_cusp(L, z, edge_walls, m, cpp=False, drops=drops)[:2] + (str(e),)
    z, m = imat(list(z)), imat(list(m))
    S = _cusp_local_walls(L, z, [imat(list(w)) for w in edge_walls], m)
    if not drops:
        return [_key(w) for w in S], cusp_components(L, z, S), None
    return [_key(w) for w in S], [d for d, _ in cusp_edges(L, z, S)], None


_WORKER = {}


def _init_worker(gram, max_steps, cpp=True, budget=...):
    """Sets up a worker process (or this process, for _InlineExecutor). budget: the root search budget of the main
    process (None: no budget), which a worker started by fork has already; by default it is left as it is."""
    _WORKER["L"] = Lattice(len(gram), gram)
    _WORKER["max_steps"] = max_steps
    _WORKER["cpp"] = cpp
    if budget is not ... and budget != root_search_budget():
        set_root_search_budget(budget)


def _run_task(kind, args):
    L = _WORKER["L"]
    if kind == "edge":
        return _task_edge(L, _WORKER["max_steps"], *args, cpp=_WORKER["cpp"])
    if kind == "cusp components":
        return _task_cusp(L, *args, cpp=_WORKER["cpp"], drops=False)
    return _task_cusp(L, *args, cpp=_WORKER["cpp"])


def _worker_main(conn, initargs, inherited):
    """A worker process of _WorkerPool: runs the tasks (kind, args) received from conn with _run_task, and sends
    back (True, result) or (False, exception). Ends when the pool closes its end of the pipe."""
    for c in inherited:  # the ends of the pipes of the other workers, copied by fork: with them open here, those
        c.close()        # workers would not see the end of the main process
    try:
        _init_worker(*initargs)
        while True:
            try:
                kind, args = conn.recv()
            except EOFError:
                return
            try:
                reply = (True, _run_task(kind, args))
            except Exception as e:
                reply = (False, e)
            try:
                conn.send(reply)
            except (BrokenPipeError, EOFError):
                return
            except Exception as e:  # a result or an exception which cannot be pickled
                conn.send((False, RuntimeError(f"{type(e).__name__}: {e} (sending the result of a {kind} task)")))
    except KeyboardInterrupt:
        pass


class _WorkerPool:
    """The worker processes of ChamberTracer. Unlike ProcessPoolExecutor, the pool can be closed at any moment
    without waiting for the tasks in progress, so that the limits of the tracer act at once: every worker has its
    own pipe and no queue or lock is shared, so killing a worker cannot block anything. (A worker of a
    ProcessPoolExecutor killed while it writes a result leaves a partial message in the queue shared by all, on
    which the executor waits forever.)

    submit() returns a Future; the results are received, and the futures set, only in wait(). A worker has at most
    two tasks at a time: one is sent to a free worker whatever its size (the worker is reading), and a second one
    behind it only if it is small enough to fit in the buffer of the pipe, so that a send never blocks while the
    worker itself waits to send a large result. The second task keeps the worker busy while the main process
    handles the results."""

    AHEAD = 1 << 14   # the largest pickled task sent to a busy worker

    def __init__(self, workers: int, *initargs):
        ctx = multiprocessing.get_context()
        fork = ctx.get_start_method() == "fork"
        self._workers = []      # [process, connection, the futures of its tasks, in the order sent]
        self._queue = deque()   # (future, pickled task) not sent yet
        self._closed = False
        try:
            for _ in range(workers):
                mine, theirs = ctx.Pipe()
                inherited = [w[1] for w in self._workers] + [mine] if fork else []
                process = ctx.Process(target=_worker_main, args=(theirs, initargs, inherited), daemon=True)
                process.start()
                theirs.close()
                self._workers.append([process, mine, deque()])
        except BaseException:
            self.shutdown()
            raise

    def submit(self, fn, kind, args) -> Future:
        """Queues the task _run_task(kind, args) (fn, as for an executor, must be _run_task)."""
        if fn is not _run_task:
            raise ValueError("_WorkerPool only runs _run_task")
        future = Future()
        self._queue.append((future, pickle.dumps((kind, args), pickle.HIGHEST_PROTOCOL)))
        self._send()
        return future

    def _send(self):
        """Sends the queued tasks to the free workers, then a second task to the busy ones."""
        for depth in (0, 1):
            for worker in self._workers:
                if not self._queue:
                    return
                if len(worker[2]) == depth and (depth == 0 or len(self._queue[0][1]) <= self.AHEAD):
                    future, data = self._queue.popleft()
                    try:
                        worker[1].send_bytes(data)
                    except (BrokenPipeError, OSError) as e:
                        raise RuntimeError("A worker process of the tracer has died (killed, or out of memory?)") from e
                    worker[2].append(future)

    def wait(self, timeout: float = None):
        """Waits until a result has arrived (at most timeout seconds), and sets the futures of the results
        received so far."""
        busy = {worker[1]: worker for worker in self._workers if worker[2]}
        if not busy:
            return
        for conn in multiprocessing.connection.wait(list(busy), timeout):
            try:
                ok, value = conn.recv()
            except (EOFError, OSError) as e:
                raise RuntimeError("A worker process of the tracer has died (killed, or out of memory?)") from e
            future = busy[conn][2].popleft()
            if ok:
                future.set_result(value)
            else:
                future.set_exception(value)
        self._send()

    def shutdown(self, wait=True, cancel_futures=True):
        """Kills the workers, whatever they are doing; the futures not set are cancelled."""
        if self._closed:
            return
        self._closed = True
        for process, conn, futures in self._workers:
            try:
                process.kill()
            except Exception:
                pass
            conn.close()
            for future in futures:
                future.cancel()
        for future, _ in self._queue:
            future.cancel()
        self._queue.clear()
        for process, _, _ in self._workers:
            process.join()


class _InlineExecutor:
    """A stand-in for ProcessPoolExecutor running the tasks immediately in this process."""

    def __init__(self, gram, max_steps, cpp=True, budget=...):
        _init_worker(gram, max_steps, cpp, budget)

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as e:
            future.set_exception(e)
        return future

    def wait(self, timeout=None):
        pass

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def _bits(mask: int):
    """The positions of the set bits of mask, increasing."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _edge_hash(E: int) -> int:
    """A 64-bit hash of the wall mask of an edge, for the parity check of ChamberTracer._check."""
    return int.from_bytes(hashlib.blake2b(E.to_bytes((E.bit_length() + 7) // 8, "little"), digest_size=8).digest(),
                          "little")


class _Predictors:
    """Chooses the known walls sent with an edge task. They only predict the end of the edge (see trace_ray), and
    sending all of them costs a time proportional to their number for every edge (and the C++ path is lost for
    all the edges as soon as one wall does not fit in 64 bits). With more than limit walls (None: no limit), only
    the walls of the start vertex are sent, and the walls which share a known vertex with every wall of the edge:
    the walls of the end are among these, if the end or its neighbours on the faces through the edge are known."""

    def __init__(self, limit: int = None):
        self.limit = limit
        self.adjacent: List[int] = []  # for each wall, the mask of the walls sharing a known vertex with it

    def add_vertex(self, S: int):
        """Records a vertex with the wall mask S."""
        if S.bit_length() > len(self.adjacent):
            self.adjacent.extend([0] * (S.bit_length() - len(self.adjacent)))
        for i in _bits(S):
            self.adjacent[i] |= S

    def select(self, wall_keys: list, S: int, E: int) -> list:
        """The walls to send with the edge with the wall mask E from the vertex with the wall mask S."""
        if self.limit is None or len(wall_keys) <= self.limit:
            return list(wall_keys)
        near = None
        for i in _bits(E):
            near = self.adjacent[i] if near is None else near & self.adjacent[i]
        chosen = list(_bits(S)) + list(_bits((near or 0) & ~S))
        return [wall_keys[i] for i in chosen[:self.limit]]


class _CuspEdges:
    """The edges at a cusp, as the sequence of the masks of their dropped walls: one wall from each component of
    the diagram of the cusp, in the order of itertools.product over the components (as cusp_edges). Only the
    components are stored (lists of wall indices): a cusp can have thousands of edges (12288 for a cusp with 27
    walls of U + 7 A_2), and a mask takes one bit for every known wall."""
    __slots__ = ("comps", "size")

    def __init__(self, comps):
        self.comps = [tuple(int(i) for i in comp) for comp in comps]
        self.size = math.prod(len(comp) for comp in self.comps)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, j: int) -> int:
        if not 0 <= j < self.size:
            raise IndexError(j)
        D = 0
        for comp in reversed(self.comps):
            j, r = divmod(j, len(comp))
            D |= 1 << comp[r]
        return D

    def __iter__(self):
        for dropped in product(*self.comps):
            yield sum(1 << i for i in dropped)

    def position(self, D: int):
        """The position of the mask D of dropped walls, or None if it is not one wall from each component."""
        if D.bit_count() != len(self.comps):
            return None
        j = 0
        for comp in self.comps:
            hit = [r for r, i in enumerate(comp) if D >> i & 1]
            if len(hit) != 1:
                return None
            j = j * len(comp) + hit[0]
        return j


_SHIFT = 24  # a queue entry is (vertex id << _SHIFT) | j


class ChamberTracer:
    """Traces the 1-skeleton of a chamber of the reflection group of L (signature (1, n - 1)); see the module
    docstring. After run(), the attributes are:
        walls: the walls (roots, oriented towards the chamber);
        vertices: {vector key: {"vector", "walls" (frozenset of indices in walls), "ideal" (bool)}};
        edges: {frozenset of wall indices: [the keys of its two ends]}.
    vertices and edges are built on first access from the compact registries kept during the traversal.

    With cpp (the default), the edges are traced by the C++ module edge_cpp when possible (see _task_edge).
    With threads > 1, the edges and the new cusps are processed by a pool of worker processes (_WorkerPool): the
    main process only keeps the registries and the queue. The order in which the edges are traced does not change
    the result (the known walls only predict the ends, which are certified by the searches), but it changes how soon
    the walls are found: order="random" (the default; reproducible from seed) takes a random edge of the queue,
    "dfs" the last one and "bfs" the first one. With the random order, the explored part grows in all directions
    and reaches the distant walls early: all the walls of I_{1,19} after 2-4 thousand edges of 292340 (the
    depth-first order: more than 40000, breadth-first: 19000).

    cpp_errors lists the edges (start, walls, dropped walls) and the cusps (cusp, walls of the incoming edge, point
    on it) on which a consistency check failed in C++, computed again in Python. If a task fails, its input is
    saved to a JSON file named in the error, to reproduce it.

    diagram is the WallDiagram of the walls found so far (their Gram matrix and Coxeter diagram), with the same
    indices as walls. It is built when it is first used, and extended at each later use: the traversal itself does
    not need it, and the Gram matrix of k walls has k^2 entries (several GB for 10^4 walls). With symmetry (needs
    pynauty), the symmetry group of the known walls (coxeter.py) is reported with the progress whenever the number
    of walls has changed, and returned in the result under "symmetry" (a ChamberSymmetry; the symmetry group of the
    chamber, since the walls are then complete). With more than symmetry_max_walls walls (default 1000; None: no
    bound) the symmetries are not computed by run(), since their cost grows faster than the square of the number
    of walls (3000 walls: 25 s and 3 GB); symmetries() still computes them on request.

    The limits. The traversal stops as soon as
        max_walls walls are known (e.g. all the walls, to certify the chamber by orbits, see vinberg.orbits; the
            walls of the last vertex are all kept, so there can be a few more),
        more than max_vertices vertices and cusps are known, or
        max_seconds seconds have passed since the start of run().
    run() then returns the walls found so far, the vertices and cusps found so far, "edges": None,
    "complete": False and the reason under "stopped": "max_walls", "max_vertices", "max_seconds", "callback" (see
    run) or "search_budget" (a root search listed more vectors than enumeration.root_search_budget()). The
    consistency checks are skipped. A complete run has "complete": True and "stopped": None. With threads > 1,
    the worker processes are killed at the stop, without waiting for their edges (see _WorkerPool), so the limits
    act at once. With threads = 1 they are checked between two edges, and the descent to the start vertex is not
    interrupted in either case. The memory of a single search is only bounded by the search budget: for a lattice
    which may not be reflective, also run the process itself with a memory limit.

    task_walls (default 256) bounds the number of known walls sent with an edge to predict its end: up to that many
    walls all of them are sent, beyond only the walls close to the edge (see _Predictors); None sends all the walls
    always. The result does not depend on it.

    With walls_file, the walls found so far are saved there (JSON, with the Gram matrix, base, chamber and seed;
    see load_walls) at each progress report where their number has changed, and at the end: e.g. to certify the
    chamber by orbits (vinberg.orbits) from a partial run.

    The registries are compact, for chambers with millions of edges: a vertex is an id, with its vector packed
    in 64-bit integers when possible, its walls and its traced edges as bit masks; an edge is not stored, but
    marked at both ends when traced, and the queue holds pairs (vertex id, edge at the vertex) in an array of
    64-bit integers. An edge at a finite vertex is labeled by the index of the wall it does not contain, an edge
    at a cusp by its position in the list of the edges of the cusp."""

    def __init__(self, L: Lattice, base: List[int] | IMat = None, chamber: List[int] | IMat = None,
                 max_vertices: int = None, max_steps: int = None, seed: int = 0, threads: int = 1, cpp: bool = True,
                 symmetry: bool = False, walls_file: str = None, order: str = "random", max_walls: int = None,
                 max_seconds: float = None, symmetry_max_walls: int = 1000, task_walls: int = 256):
        if L.signature[0] != 1 or L.signature[1] == 0:
            raise ValueError("The lattice should be of signature (1, n) with n > 0")
        self.L = L
        self.n = L.rank
        self.walls: List[IMat] = []
        self.wall_index: Dict[Tuple[int, ...], int] = {}
        self.wall_keys: List[Tuple[int, ...]] = []  # the walls as tuples, for the tasks
        # The vertices: their ids by packed vector, and by id the packed vector, the mask of the walls, whether
        # it is a cusp and the mask of the traced edges (dropped walls at a finite vertex, positions at a cusp)
        self._ids: Dict[bytes | tuple, int] = {}
        self._keys: List[bytes | tuple] = []
        self._walls: List[int] = []
        self._ideal = bytearray()
        self._done: List[int] = []
        self._drops: Dict[int, _CuspEdges] = {}      # cusp id -> the masks of the dropped walls of its edges
        # The tree of the traversal: for each vertex, the vertex from which it was first reached and the label of
        # that edge there (-1 for the start), to reconstruct paths (see path)
        self._parent = array("q")
        self._parent_edge = array("q")
        self._parity = 0                              # the XOR of the hashes of the edges at all the vertices
        self._local = 0                               # the number of (vertex, edge at it) pairs
        self._cusps = 0
        self._fmt = f"<{self.n}q"
        self.max_vertices = max_vertices
        self.max_walls = max_walls
        self.max_seconds = max_seconds
        self.symmetry_max_walls = symmetry_max_walls
        self._predictors = _Predictors(task_walls)
        self.max_steps = max_steps
        self.threads = threads
        self.cpp = cpp
        self.cpp_errors: List[dict] = []
        self._diagram = None
        self.symmetry = symmetry
        if symmetry:
            from lattice.vinberg import coxeter
            if coxeter.pynauty is None:
                raise ImportError("symmetry=True needs pynauty (pip install pynauty, or lattice[symmetry])")
        self.rng = random.Random(seed)
        if order not in ("random", "dfs", "bfs"):
            raise ValueError("order should be 'random', 'dfs' or 'bfs'")
        self.order = order
        self.seed = seed
        self.walls_file = walls_file
        if base is None:
            from lattice.vinberg.algorithm import default_base
            base = default_base(L)
        self.base = _prim(base)
        if L.square(self.base) <= 0:
            raise ValueError("The base point must have a positive square")
        self.chamber = imat([int(x) for x in chamber]) if chamber is not None else None

    def _add_walls(self, walls) -> int:
        mask = 0
        for w in walls:
            k = _key(w)
            if k not in self.wall_index:
                self.wall_index[k] = len(self.walls)
                self.walls.append(imat(list(k)))
                self.wall_keys.append(k)
            mask |= 1 << self.wall_index[k]
        return mask

    @property
    def diagram(self) -> WallDiagram:
        """The WallDiagram of the walls found so far, built or extended on access."""
        if self._diagram is None:
            self._diagram = WallDiagram(self.L)
        if len(self._diagram) < len(self.wall_keys):
            self._diagram.add(self.wall_keys[len(self._diagram):])
        return self._diagram

    def save_walls(self, path: str = None):
        """Writes the walls found so far to path (default: walls_file), atomically; see load_walls."""
        path = path or self.walls_file
        data = {"gram": [[int(x) for x in row] for row in self.L.A.tolist()], "base": [int(x) for x in self.base],
                "chamber": [int(x) for x in self.chamber] if self.chamber is not None else None, "seed": self.seed,
                "walls": [list(k) for k in self.wall_keys]}
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)

    def symmetries(self):
        """The symmetries in O(L) of the polyhedron of the walls found so far (coxeter.WallDiagram.symmetries), or
        None while they do not span the space."""
        D = self.diagram
        if D.rank() < self.n:
            return None
        return D.symmetries(self.base)

    def _symmetries_allowed(self) -> bool:
        return self.symmetry_max_walls is None or len(self.walls) <= self.symmetry_max_walls

    def _report_symmetries(self, start: float, S=None):
        if not self._symmetries_allowed():
            print(f"[{time.perf_counter() - start:.0f} s] symmetries not computed: more than "
                  f"{self.symmetry_max_walls} walls (symmetry_max_walls)", flush=True)
            return
        if S is None:
            S = self.symmetries()
        if S is not None:
            sizes = sorted((len(o) for o in S.wall_orbits), reverse=True)
            # The sizes with multiplicities: [168, 42], [3 x 5, 1 x 2]
            counts = [(d, sizes.count(d)) for d in sorted(set(sizes), reverse=True)]
            listed = ", ".join(f"{d}" if c == 1 else f"{d} x {c}" for d, c in counts)
            print(f"[{time.perf_counter() - start:.0f} s] symmetries of the {len(self.walls)} walls: order {S.order}, "
                  f"{len(sizes)} orbits of walls [{listed}]", flush=True)

    def _pack(self, v) -> bytes | tuple:
        try:
            return struct.pack(self._fmt, *v)
        except struct.error:
            return tuple(int(x) for x in v)

    def _vector(self, vid: int) -> Tuple[int, ...]:
        k = self._keys[vid]
        return struct.unpack(self._fmt, k) if isinstance(k, bytes) else k

    def _local_edges(self, vid: int):
        """The edges at a vertex: pairs (j, wall mask of the edge)."""
        S = self._walls[vid]
        if self._ideal[vid]:
            return [(j, S & ~D) for j, D in enumerate(self._drops[vid])]
        return [(i, S & ~(1 << i)) for i in _bits(S)]

    def _register(self, key, walls, ideal: bool, drops=None, reached=(), parent=None) -> int:
        """Registers a new vertex with its walls (for a cusp, with its edges, a _CuspEdges);
        the edges by which it was reached (wall masks) are marked, the others are returned to be queued. parent:
        (vertex id, wall mask) of the edge by which it was first reached."""
        vid = len(self._keys)
        if parent is None:
            self._parent.append(-1)
            self._parent_edge.append(-1)
        else:
            self._parent.append(parent[0])
            self._parent_edge.append(self._edge_label(*parent))
        self._ids[key] = vid
        self._keys.append(key)
        self._walls.append(self._add_walls(walls))
        self._predictors.add_vertex(self._walls[vid])
        self._ideal.append(ideal)
        self._done.append(0)
        if ideal:
            self._cusps += 1
            self._drops[vid] = drops
        elif self._walls[vid].bit_count() != self.n - 1:
            raise RuntimeError("A finite vertex does not have n - 1 walls")
        edges = self._local_edges(vid)
        self._local += len(edges)
        for _, E in edges:
            self._parity ^= _edge_hash(E)
        for E in reached:
            self._mark(vid, E)
        return [vid << _SHIFT | j for j, _ in edges if not self._done[vid] >> j & 1]

    def _mark(self, vid: int, E: int):
        """Marks the edge with the wall mask E at the vertex as traced; it must be an edge at the vertex."""
        self._done[vid] |= 1 << self._edge_label(vid, E)

    def _edge_label(self, vid: int, E: int) -> int:
        """The label at the vertex of its edge with the wall mask E (the index of the wall it does not contain at a
        finite vertex, its position at a cusp); it must be an edge at the vertex."""
        S = self._walls[vid]
        if E & ~S:
            raise RuntimeError("An edge ends at a vertex not containing its walls")
        if self._ideal[vid]:
            j = self._drops[vid].position(S & ~E)
            if j is None:
                raise RuntimeError("An edge ends at a cusp which does not have it")
        else:
            rest = S & ~E
            if rest.bit_count() != 1:
                raise RuntimeError("An edge ends at a finite vertex which does not have it")
            j = rest.bit_length() - 1
        return j

    def path(self, vid: int) -> Tuple[List[int], List[int]]:
        """The path from the start vertex to the vertex vid in the tree of the traversal: the vertex ids, from the
        start to vid, and the wall masks of the edges between consecutive ones."""
        vids, masks = [vid], []
        while self._parent[vids[-1]] >= 0:
            child, parent = vids[-1], self._parent[vids[-1]]
            j = self._parent_edge[child]
            D = self._drops[parent][j] if self._ideal[parent] else 1 << j
            masks.append(self._walls[parent] & ~D)
            vids.append(parent)
        return vids[::-1], masks[::-1]

    def _descend(self) -> Tuple[Tuple[int, ...], List[IMat], bool]:
        """Descends from the base point to a vertex of the chamber (see the module docstring); returns the
        vertex, its walls and whether it is ideal."""
        L = self.L
        q = self.base
        roots = point_roots(L, q)
        if roots:
            direction = self.chamber
            if direction is None:
                while True:
                    direction = imat([self.rng.randint(1, 10 ** 6) for _ in range(self.n)])
                    if all(L.product(direction, r) != 0 for r in roots):
                        break
            F = _simple_roots(L, roots, direction)
        else:
            F = []
        while _rank(F) < self.n - 1:
            # A generic direction in the face through q: orthogonal to q and F, short (the cost of the
            # searches along the ray grows with the size of the vectors), so from an LLL-reduced basis of the
            # complement (negative definite) with small coefficients; a choice orthogonal to a root at the
            # end of the ray (not generic) is replaced by another one
            basis = lll_negative_definite(L, L.complement(F + [q]))
            for attempt in range(100):
                u = sum((self.rng.randint(-3, 3) * imat([int(x) for x in b]) for b in basis), imat([0] * self.n))
                if not any(u):
                    continue
                end, ideal, _ = trace_ray(L, q, u, F, max_steps=self.max_steps)
                try:
                    if ideal:
                        return end, _cusp_local_walls(L, end, F, q), True
                    back = L.square(end) * q - L.product(q, end) * end
                    F, q = _local_walls(L, end, F, _prim(back)), end
                    break
                except ValueError:
                    continue
            else:
                raise RuntimeError("No generic direction found in the descent")
        return q, F, False

    # --- the traversal ---

    def run(self, progress: bool = False, progress_interval: float = 10, callback=None,
            callback_interval: float = 10) -> dict:
        """Traces the chamber; returns a summary dictionary (also stored in self.result). callback(tracer), if given,
        is called every callback_interval seconds, between two edges (e.g. to look for non-reflectivity certificates,
        see vinberg.nonreflective); if it returns True, the traversal stops (as with the limits: "complete": False,
        "stopped": "callback")."""
        L = self.L
        start = last = time.perf_counter()
        gram = [[int(x) for x in row] for row in L.A.tolist()]
        budget = root_search_budget()
        if self.threads > 1:
            executor = _WorkerPool(self.threads, gram, self.max_steps, self.cpp, budget)
        else:
            executor = _InlineExecutor(gram, self.max_steps, self.cpp, budget)
        pending = {}                 # future -> (kind, data)
        waiting_parent = {}          # new cusp key -> (vertex id, wall mask) of the first edge reaching it
        waiting = {}                 # new cusp key -> the wall masks of the edges reaching it, while its walls
        queue = array("q")           # the edges to trace, (vertex id << _SHIFT) | j
        head = 0                     # with order="bfs", the first entry not yet taken
        order_rng = random.Random(f"order {self.seed}")
        traced = 0
        reported = 0                 # the number of walls at the last report of the symmetries
        stopped = None               # the reason, if the traversal is stopped before its end
        window = 4 * max(self.threads, 1)

        def limit():
            """The limit which is reached, if any."""
            if self.max_walls is not None and len(self.walls) >= self.max_walls:
                return "max_walls"
            if self.max_vertices is not None and len(self._keys) > self.max_vertices:
                return "max_vertices"
            if self.max_seconds is not None and time.perf_counter() - start >= self.max_seconds:
                return "max_seconds"
            return None

        def submit(kind, args, data):
            pending[executor.submit(_run_task, kind, args)] = (kind, data, args)

        def take() -> int:
            """The next edge to trace: a random entry of the queue (moved from the end), the last one, or the first."""
            nonlocal head
            if self.order == "random":
                i = order_rng.randrange(len(queue))
                entry = queue[i]
                queue[i] = queue[-1]
                queue.pop()
                return entry
            if self.order == "dfs":
                return queue.pop()
            entry = queue[head]
            head += 1
            if head == len(queue) or (head >= 1 << 20 and 2 * head >= len(queue)):
                del queue[:head]
                head = 0
            return entry

        def failed(kind, args, error):
            """Saves the input of a failed task (to reproduce it with _task_edge or _task_cusp) and raises."""
            fd, path = tempfile.mkstemp(prefix="trace_failure_", suffix=".json")
            with open(fd, "w") as f:
                json.dump({"kind": kind, "gram": gram, "exp": int(L.exp), "max_steps": self.max_steps,
                           "args": args, "error": repr(error)}, f)
            raise RuntimeError(f"{error} (in a {kind} task; its input is saved in {path})") from error

        def end_reached(vid, E, end, ideal, alpha):
            """The edge with wall mask E traced from the vertex vid ends at end: marked at both ends, and a new
            finite vertex is registered (a new cusp is computed by a task)."""
            self._mark(vid, E)
            key = self._pack(end)
            if key in self._ids:
                w = self._ids[key]
                if w == vid:
                    raise RuntimeError("An edge ends at its start")
                self._mark(w, E)
            elif key in waiting:
                waiting[key].append(E)
            elif ideal:
                waiting[key] = [E]
                waiting_parent[key] = (vid, E)
                a = self._vector(vid)
                m = a if not self._ideal[vid] else tuple(x + y for x, y in zip(a, end))
                submit("cusp components", (tuple(end), [self.wall_keys[i] for i in _bits(E)], m), key)
            else:
                queue.extend(self._register(key, [self.wall_keys[i] for i in _bits(E)] + [alpha], False,
                                            reached=[E], parent=(vid, E)))

        def new_cusp(key, walls, comps, reached=(), parent=None):
            """Registers a cusp with its walls and the components of its diagram (positions in walls), which give
            its edges."""
            self._add_walls(walls)
            S = [self.wall_index[_key(w)] for w in walls]
            edges = _CuspEdges([[S[i] for i in comp] for comp in comps])
            queue.extend(self._register(key, walls, True, drops=edges, reached=reached, parent=parent))

        # The start vertex (in this process)
        v, walls, ideal = self._descend()
        first = _key(v)
        if ideal:
            new_cusp(self._pack(first), [_key(w) for w in walls], cusp_components(L, v, walls))
        else:
            queue.extend(self._register(self._pack(first), [_key(w) for w in walls], False))
        try:
            last_callback = time.perf_counter()
            while len(queue) > head or pending:
                stopped = limit()
                if stopped:
                    break
                if callback is not None and time.perf_counter() - last_callback >= callback_interval:
                    last_callback = time.perf_counter()
                    if callback(self):
                        stopped = "callback"
                        break
                while len(queue) > head and len(pending) < window:
                    entry = take()
                    vid, j = entry >> _SHIFT, entry & ((1 << _SHIFT) - 1)
                    if self._done[vid] >> j & 1:
                        continue  # traced from its other end
                    D = self._drops[vid][j] if self._ideal[vid] else 1 << j
                    E = self._walls[vid] & ~D
                    args = (self._vector(vid), [self.wall_keys[i] for i in _bits(E)],
                            [self.wall_keys[i] for i in _bits(D)],
                            self._predictors.select(self.wall_keys, self._walls[vid], E))
                    submit("edge", args, (vid, E))
                if not pending:
                    break
                timeout = None
                if self.max_seconds is not None:
                    timeout = max(0.0, start + self.max_seconds - time.perf_counter())
                executor.wait(timeout)
                for future in [f for f in pending if f.done()]:  # in the order of submission (reproducible)
                    # The walls and the vertices are counted after every result: a cusp can bring many walls
                    stopped = limit()
                    if stopped:
                        break
                    kind, data, args = pending.pop(future)
                    try:
                        result = future.result()
                    except SearchBudgetExceeded as e:
                        stopped = "search_budget"
                        if progress:
                            print(f"A root search exceeded its budget in a {kind} task ({e})", flush=True)
                        break
                    except Exception as e:
                        failed(kind, args, e)
                    if kind == "edge":
                        traced += 1
                        end, ideal, alpha, error = result
                        if error is not None:
                            self.cpp_errors.append({"start": args[0], "walls": args[1], "dropped": args[2],
                                                    "error": error})
                            if progress:
                                print(f"C++ failed on an edge ({error}), traced again in Python", flush=True)
                        end_reached(*data, end, ideal, alpha)
                    else:
                        walls, comps, error = result
                        if error is not None:
                            self.cpp_errors.append({"cusp": args[0], "walls": args[1], "point": args[2],
                                                    "error": error})
                            if progress:
                                print(f"C++ failed on a cusp ({error}), computed again in Python", flush=True)
                        new_cusp(data, walls, comps, reached=waiting.pop(data), parent=waiting_parent.pop(data))
                if stopped:
                    break
                now = time.perf_counter()
                if progress and now - last >= progress_interval:
                    last = now
                    print(f"[{now - start:.0f} s] {len(self.walls)} walls, {len(self._keys) - self._cusps} vertices, "
                          f"{self._cusps} cusps, {traced} edges traced, {len(queue) - head + len(pending)} in the queue",
                          flush=True)
                    if len(self.walls) != reported:
                        reported = len(self.walls)
                        if self.walls_file:
                            self.save_walls()
                        if self.symmetry:
                            self._report_symmetries(start)
        finally:
            executor.shutdown()  # the workers are killed: the edges in progress are not waited for
        if not stopped:
            self._check()
        if self.walls_file:
            self.save_walls()
        self.result = {"walls": self.walls, "vertices": len(self._keys) - self._cusps, "cusps": self._cusps,
                       "edges": None if stopped else self._local // 2, "traced": traced, "complete": not stopped,
                       "stopped": stopped, "cpp_errors": len(self.cpp_errors), "start": first,
                       "seconds": round(time.perf_counter() - start, 3)}
        if progress and stopped:
            print(f"[{self.result['seconds']:.0f} s] stopped at {len(self.walls)} walls ({stopped}): "
                  f"{self.result['vertices']} vertices, {self.result['cusps']} cusps, {traced} edges traced so far",
                  flush=True)
        elif progress:
            print(f"[{self.result['seconds']:.0f} s] done: {len(self.walls)} walls, {self.result['vertices']} vertices, "
                  f"{self.result['cusps']} cusps, {self.result['edges']} edges", flush=True)
        if self.symmetry:
            self.result["symmetry"] = self.symmetries() if self._symmetries_allowed() else None
            if progress:
                self._report_symmetries(start, self.result["symmetry"])
        return self.result

    def _check(self):
        """Consistency of the 1-skeleton: every edge at every vertex has been traced from it or ends at it (the
        ends were checked to contain the walls of the edge when marked), and every wall set of an edge occurs at
        an even number of vertices (the XOR of their hashes is 0): with the tracing, at exactly two, generically,
        so that the edges traced from both ends agree."""
        for vid in range(len(self._keys)):
            full = (1 << len(self._drops[vid])) - 1 if self._ideal[vid] else self._walls[vid]
            if self._done[vid] != full:
                raise RuntimeError("An edge at a vertex has not been traced")
        if self._parity != 0 or self._local % 2:
            raise RuntimeError("The edges at the vertices do not pair up")

    @cached_property
    def vertices(self) -> Dict[Tuple[int, ...], dict]:
        return {self._vector(vid): {"vector": imat(list(self._vector(vid))), "walls": frozenset(_bits(self._walls[vid])),
                                    "ideal": bool(self._ideal[vid])} for vid in range(len(self._keys))}

    @cached_property
    def edges(self) -> Dict[frozenset, list]:
        ends = {}
        for vid in range(len(self._keys)):
            for _, E in self._local_edges(vid):
                ends.setdefault(E, []).append(self._vector(vid))
        return {frozenset(_bits(E)): e for E, e in ends.items()}


def load_walls(path: str) -> dict:
    """Reads a file written by ChamberTracer.save_walls: {"gram", "base", "chamber", "seed", "walls"}."""
    with open(path) as f:
        return json.load(f)


def trace_chamber(L: Lattice, base: List[int] | IMat = None, chamber: List[int] | IMat = None,
                  progress: bool = False, threads: int = 1, max_walls: int = None, **kwargs) -> dict:
    """Finds the walls of a chamber of the reflection group of L by edge tracing, with its vertices, cusps and
    edges (see the module docstring); the result is certified by construction. base is the starting point
    and chamber a vector choosing the chamber at it (as in Vinberg); threads > 1 traces the edges in parallel
    worker processes. With max_walls, the tracing stops once that many walls are found (the result is then not
    certified: "complete": False; see ChamberTracer). Returns the summary of ChamberTracer.run(), with the tracer
    itself under "tracer"."""
    tracer = ChamberTracer(L, base=base, chamber=chamber, threads=threads, max_walls=max_walls, **kwargs)
    result = tracer.run(progress=progress)
    result["tracer"] = tracer
    return result
