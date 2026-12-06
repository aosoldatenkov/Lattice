"""Chambers of the arrangement of the hyperplanes orthogonal to the vectors of given squares.

Let L be a lattice of signature (1, n) and S a set of vectors of L of negative square, closed under r -> -r and
under the isometries of L: here the vectors r with -(r, r) in a given list of norms, primitive unless stated
otherwise, and possibly satisfying a further condition select (for instance: the roots; the vectors of
divisibility 1). The hyperplanes r^perp, r in S, form a locally finite arrangement in the hyperbolic space of L, and
its chambers are the connected components of the complement. For the roots these are the chambers of the reflection
group (see trace.py, orbits.py); for the MBM classes of a hyperkähler manifold X with NS(X) = L they are the
Kähler-type chambers, i.e. the images of the Kähler cones of the birational models of X under the Hodge monodromy
group (Amerik-Verbitsky). A chamber of a general arrangement has no symmetry to exploit, and its vertices have
large coordinates, so the methods are different from those of the Coxeter case.

A chamber K is given by a point p inside it: all the vectors are oriented by (r, p) > 0. The trace of K
(ArrangementChamber) starts from a vertex of K and follows its edges, as trace.py does for a Coxeter polytope:

  - The vectors of S through a finite vertex v are the short vectors of the negative definite lattice v^perp
    (Arrangement.through). The vectors of S orthogonal to a cusp e are r = w + k e, k in Z, where w lifts a vector
    of N = e^perp / e with the same square; for a given w only the one with the smallest (r, p) > 0 can bound K
    (Arrangement.cusp_vectors). In both cases K coincides near the vertex with the cone
        {x : (r, x) >= 0 for these r}.

  - The facets and the extremal rays of this cone modulo v (local_cone): starting from a few of its facets (those
    through the edge that led to the vertex), compute the generators of the cone of the known facets by the
    double description method (cdd, exact). If some r is negative on a generator d, then the first hyperplane
    crossed by the ray p + t d, t > 0, is a new facet; repeat. In the end no r is negative on a generator, so the
    cone of the known facets is the cone of all of them. Only facets are ever added (up to ties, removed in the
    end), so the double description stays small even when thousands of hyperplanes pass through the vertex.

  - The other end of the edge spanned by an extremal ray: the edge is followed in steps of bounded hyperbolic
    length, each searched for the hyperplanes meeting it by edges.segment_vectors (a search whose cost does not
    depend on the size of the coordinates), up to the first crossing: this point is the next vertex. No hyperplane
    with (r, e) != 0 meets the horoball {x : (x, x) > max(norms) (x, e)^2} of a cusp e: for (x, e) = 1 and
    (r, e) = k != 0, (r, x) k >= k^2 (x, x) / 2 - d / 2 with d = -(r, r) (the minimum over the vectors r with this
    k and d), so an edge that enters the horoball of the ideal end of its line ends in this cusp, and an
    edge from a cusp is searched from the boundary of the horoball on.

The 1-skeleton of a polytope of finite volume is connected, so the trace finds all the vertices of K, and every
facet of K passes through a vertex; hence the result is the complete description of K. The cones, the crossing
points and all the conditions on the vectors are computed exactly; the enumerations of the vectors are
Fincke-Pohst searches in floating point with margins, as elsewhere in the library.
The trace terminates iff K has finitely many vertices (e.g. if S contains the roots of a reflective lattice).
Its cost is dominated by the searches along the edges, and by the double descriptions at the vertices where K has
many more facets than n: a cone with n + k facets can have about binomial(n / 2 + k, k) extremal rays, so such
chambers (in rank 22: those through a point taken at random, with 20 to 30 extra facets at a vertex) are out of reach.

The number of chambers at a point. The chambers whose closures contain a point x are the regions of the central
arrangement of the hyperplanes through x (Arrangement.through), and by Zaslavsky's theorem their number is
w_0 + w_1 + ... + w_r, where r is the rank of the arrangement and w_j is the j-th Whitney number: the absolute value
of the coefficient of t^(r - j) in the characteristic polynomial, equal to the number of the sets of j hyperplanes
without broken circuits (NBC sets) for any linear order of the hyperplanes. A set s_1 < ... < s_j is NBC iff every s_i
is the smallest element of the flat spanned by s_i, ..., s_j; so the NBC sets form a tree: the children of a set S
spanning the flat X correspond to the flats Y covering X that are spanned by X and an element smaller than
min(S), the new element being the smallest one of Y. whitney_numbers walks this tree, and whitney_samples
estimates the number of its nodes of a given level by Knuth's method (random descents with importance sampling),
which works for thousands of hyperplanes, where the tree has 10^50 nodes and more. Useful consequences of the
theorem: a central arrangement has 2 (w_0 + w_2 + ...) = 2 (w_1 + w_3 + ...) regions, and at least 2 (1 + w_2) of
them (the number of the regions of its section by a generic 3-space), where w_2 is the sum of m - 1 over the flats
of codimension 2, m being the number of the hyperplanes through the flat.
"""
from __future__ import annotations
import collections
import math
import time
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import flint as fl
from lattice._matrix import imat
from lattice.lattice import Lattice
from lattice.enumeration import FPSearch
from lattice.roots import cone_structure
from lattice.vinberg.edges import lll_negative_definite, segment_vectors, _selector

Vector = Tuple[int, ...]


def _primitive(v) -> Vector:
    v = [int(x) for x in v]
    g = math.gcd(*v)
    if g == 0:
        raise ValueError("zero vector")
    return tuple(x // g for x in v)


def _rank(rows) -> int:
    return fl.fmpz_mat([[int(x) for x in r] for r in rows]).rank() if len(rows) else 0


def _obj(v) -> np.ndarray:
    return np.array([int(x) for x in v], dtype=object)


class Arrangement:
    """The arrangement of the hyperplanes r^perp for the vectors r of L (of signature (1, n)) with -(r, r) in norms
    (positive integers), primitive unless primitive=False, and with select(L, R) true if select is given: it
    receives a matrix R whose rows have the right squares and returns a mask of its rows. select must be invariant
    under r -> -r and under the isometries of L."""

    def __init__(self, L: Lattice, norms: Sequence[int], select=None, primitive: bool = True):
        if L.signature[0] != 1:
            raise ValueError("The lattice must be of signature (1, n)")
        self.L = L
        self.norms = sorted({int(d) for d in norms})
        if not self.norms or self.norms[0] <= 0:
            raise ValueError("norms must be positive integers")
        self.select, self.primitive = select, primitive
        self.mask = _selector(L, self.norms, select, primitive)
        self.G = np.array(L.A.tolist(), dtype=object)
        self.rank = L.rank

    def product(self, x, y) -> int:
        return int(_obj(x) @ self.G @ _obj(y))

    def contains(self, R) -> np.ndarray:
        """The mask of the rows of R that are vectors of the arrangement."""
        R = np.array(R, dtype=object).reshape(-1, self.rank)
        return self.mask(self.L, R) if len(R) else np.zeros(0, dtype=bool)

    def _short(self, basis) -> np.ndarray:
        """The combinations of the rows of basis (spanning a negative definite lattice) with -(r, r) between the
        smallest and the largest norm, as rows (both signs)."""
        if len(basis) == 0:
            return np.zeros((0, self.rank), dtype=object)
        basis = lll_negative_definite(self.L, basis)
        Q = -np.array(self.L.batch_prod(basis, basis).tolist(), dtype=float)
        X = FPSearch(Q, np.zeros(len(Q)), self.norms[0] - 0.5, self.norms[-1] + 0.5).search_all()
        if not len(X):
            return np.zeros((0, self.rank), dtype=object)
        return np.array(X, dtype=object).reshape(-1, len(Q)) @ np.array(basis.tolist(), dtype=object)

    def through(self, v) -> np.ndarray:
        """The vectors of the arrangement orthogonal to the finite point v ((v, v) > 0), as rows (both signs)."""
        if self.product(v, v) <= 0:
            raise ValueError("v must have positive square")
        R = self._short(self.L.complement([imat([int(x) for x in v])]))
        return R[self.mask(self.L, R)] if len(R) else R

    def cusp_classes(self, e) -> Tuple[np.ndarray, np.ndarray]:
        """The vectors of the arrangement orthogonal to the primitive isotropic vector e are r = w + k e, k in Z,
        where w lifts a vector u of N = e^perp / e with -(u, u) in norms. Returns (W, period): the lifts w (rows,
        both signs of u) of all these u, and for each of them a period of the set of the k with w + k e in the
        arrangement (twice the generator of (u, N): the transvections of L along e shift k by the products of u
        with the vectors of even square of N)."""
        L = self.L
        e = imat([int(x) for x in e])
        if L.square(e) != 0 or math.gcd(*[int(x) for x in e]) != 1:
            raise ValueError("e must be a primitive isotropic vector")
        basis = L.subquotient(L.complement([e]))
        W = self._short(basis)
        if not len(W):
            return W, np.zeros(0, dtype=np.int64)
        B = np.array(basis.tolist(), dtype=object)
        bits = [max((abs(int(x)).bit_length() for x in M.ravel()), default=0) for M in (self.G, B)]
        try:  # the products in 64 bits when the entries are small (the usual case: thousands of short vectors)
            Wi = W.astype(np.int64)
            small = int(np.abs(Wi).max()).bit_length() * 2 + sum(bits) + 2 * self.rank.bit_length() < 62
        except OverflowError:
            small = False
        if small:
            WG = Wi @ self.G.astype(np.int64)
            keep = np.isin(-(WG * Wi).sum(axis=1), self.norms)
            period = 2 * np.gcd.reduce(WG[keep] @ B.astype(np.int64).T, axis=1)
            return W[keep], period.astype(object)
        sq = -((W @ self.G) * W).sum(axis=1)
        W = W[np.array([int(x) in self.norms for x in sq], dtype=bool)]
        products = W @ self.G @ B.T
        period = np.array([2 * math.gcd(*[int(x) for x in row]) for row in products], dtype=object)
        return W, period

    def cusp_vectors(self, e, p) -> np.ndarray:
        """For each class w + Z e of the vectors orthogonal to the cusp e (cusp_classes), the vector r of the
        arrangement in it with the smallest (r, p) > 0, where p is a point of the future cone ((e, p) > 0): the
        hyperplanes through e that can bound the chamber of p. Returns them as rows."""
        W, period = self.cusp_classes(e)
        eo, Gp = _obj(e), self.G @ _obj(p)
        ep = int(eo @ Gp)
        if ep <= 0:
            raise ValueError("(e, p) must be positive")
        if not len(W):
            return W
        k0 = np.array([(-int(x)) // ep + 1 for x in W @ Gp], dtype=object)  # the smallest k with (w + k e, p) > 0
        found = []
        todo = np.arange(len(W))
        j = 0
        while len(todo):
            R = W[todo] + (k0[todo] + j)[:, None] * eo[None, :]
            valid = self.mask(self.L, R)
            found.append(R[valid])
            todo = todo[~valid]
            j += 1
            todo = todo[np.array([int(x) > j for x in period[todo]], dtype=bool)] if len(todo) else todo
        return np.concatenate(found)

    def orient(self, R: np.ndarray, p) -> np.ndarray:
        """The rows r of R with (r, p) > 0. Raises ValueError if p lies on one of the hyperplanes."""
        if not len(R):
            return R
        P = R @ (self.G @ _obj(p))
        if any(int(x) == 0 for x in P):
            raise ValueError("The base point lies on a hyperplane of the arrangement")
        return R[np.array([int(x) > 0 for x in P], dtype=bool)]

    def first_crossing(self, a, b, step: float = 0.25) -> Optional[Tuple[Fraction, np.ndarray]]:
        """The first hyperplanes met on the way from the finite point a to the finite point b, not counting those
        through a: (tau, vectors) with tau in (0, 1] the smallest value such that (1 - tau) a + tau b lies on a
        hyperplane r^perp with (r, a) > 0, and these r (as rows); None if there are none."""
        R, A, B = segment_vectors(self.L, a, b, self.norms, self.select, self.primitive, step, through_a=False)
        if not len(R):
            return None
        near = range(len(R))
        try:  # an approximate selection of the smallest tau = A / (A - B), then exact comparisons
            tau = A.astype(float) / (A - B).astype(float)
            near = np.flatnonzero(tau <= tau.min() * (1 + 1e-9))
        except OverflowError:
            pass
        exact = [Fraction(int(A[i]), int(A[i]) - int(B[i])) for i in near]
        best = min(exact)
        return best, R[[i for i, t in zip(near, exact) if t == best]]

    def in_horoball(self, x, e) -> bool:
        """Whether the point x lies in the open horoball (x, x) > max(norms) (x, e)^2 of the cusp e, which no
        hyperplane r^perp with (r, e) != 0 meets."""
        return self.product(x, x) > self.norms[-1] * self.product(x, e) ** 2

    def visible(self, p, x, step: float = 0.25) -> bool:
        """Whether no hyperplane of the arrangement separates the finite point p from x strictly, i.e. x (a finite
        point or a cusp) lies in the closure of the chamber of p (p must lie inside a chamber for this conclusion).
        The cost grows with the hyperbolic distance from p to x (to the horoball of x for a cusp)."""
        po, xo = _obj(p), _obj(x)
        if self.product(p, p) <= 0 or self.product(p, x) <= 0:
            raise ValueError("p must be a finite point and x a point of the closed future cone")
        xx = self.product(x, x)
        if xx < 0:
            raise ValueError("x must lie in the closed future cone")
        if xx == 0:
            # The hyperplanes not through the cusp do not meet its horoball: go from p to a point p + t x inside it
            if self.in_horoball(p, x):
                return True
            px = self.product(p, x)
            t = Fraction(self.norms[-1] * px * px - self.product(p, p), 2 * px) + 1
            xo = t.denominator * po + t.numerator * xo
        if _rank([po, xo]) < 2:
            return True
        # (r, p) > 0 > (r, x): the hyperplanes through p are left out, those through x do not separate
        R, _, _ = segment_vectors(self.L, imat(list(po)), imat(list(xo)), self.norms, self.select, self.primitive, step,
                                  through_a=False, through_b=False)
        return len(R) == 0


def local_cone(arr: Arrangement, candidates: np.ndarray, p, v, initial=()) -> Tuple[List[Vector], List[Vector],
                                                                                 List[List[int]]]:
    """The cone {x : (r, x) >= 0 for the rows r of candidates}, where all the candidates are orthogonal to v and
    positive on the point p, and the cone modulo v is pointed (v is a vertex of the chamber of p cut out by the
    candidates near v). Returns (facets, rays, incidence): the candidates defining the facets, the generators of the
    extremal rays modulo v (primitive integer vectors, defined up to adding multiples of v), and for each ray the
    indices of the facets containing it. initial: candidates known or expected to be facets (any candidates will
    do: those that are not facets are discarded). Raises ValueError if v is not a vertex.

    The method is described in the module docstring: the generators of the cone of the known facets are computed by
    cone_structure; for a generator d on which some candidate is negative, the candidates r minimizing
    (r, p) / |(r, d)| over (r, d) < 0 (the first hyperplanes met by the ray from p in the direction d) are added."""
    n = arr.rank
    v = _primitive(v)
    C = np.array(candidates, dtype=object).reshape(-1, n)
    CG = C @ arr.G
    try:  # for the products in 64 bits
        CGi = CG.astype(np.int64)
        bits = int(np.abs(CGi).max()).bit_length() if CGi.size else 0
    except OverflowError:
        CGi, bits = None, 64
    P = CG @ _obj(p)
    if any(int(x) <= 0 for x in P):
        raise ValueError("The candidates must be positive on the base point")
    if any(int(x) != 0 for x in CG @ _obj(v)):
        raise ValueError("The candidates must be orthogonal to the vertex")
    Pf = P.astype(float) if max((abs(int(x)).bit_length() for x in P), default=0) < 1000 else None
    known = {tuple(int(x) for x in r) for r in initial}
    if known and not known <= {tuple(int(x) for x in r) for r in C}:
        raise ValueError("The initial facets must be among the candidates")
    while True:
        facets = sorted(known)
        if facets:
            cone = cone_structure([list(r) for r in facets], arr.L.A)
            rays, lin, incidence = _integer_rays(cone["rays"]), set(cone["lin_set"]), cone["incidence"]
        else:
            rays = [tuple(int(i == j) for j in range(n)) for i in range(n)]
            lin, incidence = set(range(n)), [set() for _ in range(n)]
        new = set()
        for k, d in enumerate(rays):
            for sign in ((1, -1) if k in lin else (1,)):
                if bits + max(abs(x) for x in d).bit_length() + n.bit_length() < 62:
                    values = sign * (CGi @ np.array(d, dtype=np.int64))
                else:
                    values = sign * (CG @ _obj(d))
                negative = np.flatnonzero(values < 0)
                if not len(negative):
                    continue
                # The first hyperplanes met by the ray p + t d: an approximate selection, then exact comparisons
                near = negative
                if Pf is not None:
                    ratio = Pf[negative] / (-values[negative].astype(float))
                    near = negative[ratio <= ratio.min() * (1 + 1e-9)]
                exact = [Fraction(int(P[i]), -int(values[i])) for i in near]
                best = min(exact)
                new.update(tuple(int(x) for x in C[i]) for i, t in zip(near, exact) if t == best)
        if new <= known:
            break
        known |= new
    if len(lin) != 1 or _rank([rays[next(iter(lin))], v]) != 1:
        raise ValueError(f"Not a vertex: the hyperplanes through it meet in a subspace of dimension {len(lin)}")
    extremal = [k for k in range(len(rays)) if k not in lin]
    # A known facet is a facet of the cone iff the extremal rays in it span, with v, a subspace of dimension n - 1
    index = {}
    for i, r in enumerate(facets):
        inside = [rays[k] for k in extremal if i in incidence[k]]
        if len(inside) >= n - 2 and _rank(inside + [v]) == n - 1:
            index[i] = len(index)
    return ([facets[i] for i in index], [rays[k] for k in extremal],
            [sorted(index[i] for i in incidence[k] if i in index) for k in extremal])


def _integer_rays(rays) -> List[Vector]:
    """The primitive integer vectors proportional to the generators returned by cone_structure."""
    out = []
    for r in rays:
        entries = [r[0, j] for j in range(r.ncols())]
        den = math.lcm(*[int(x.q) for x in entries])
        out.append(_primitive([int(x.p) * (den // int(x.q)) for x in entries]))
    return out


class ArrangementChamber:
    """The chamber of the arrangement arr containing the point p (an integer vector of positive square on no
    hyperplane of the arrangement), traced from its vertex start (a finite vertex, or a cusp: a primitive isotropic
    vector); see the module docstring. run() processes the vertices; when it returns True (closed), all the
    vertices are known, and:

    vertices: {vertex: record}, the vertices as primitive integer vectors (the isotropic ones are the cusps), with
        the records (dicts) of the keys
            facets: the facets through the vertex (vectors r of the arrangement with (r, p) > 0),
            rays: the generators of the edges at the vertex, modulo the vertex,
            incidence: for each ray, the indices (in facets) of the facets containing the edge,
            neighbours: for each ray, the vertex at the other end of the edge,
            count: the number of the hyperplanes of the arrangement through a finite vertex, and of the classes of
                parallel hyperplanes through a cusp;
    facets, cusps, edges: the summary of the chamber (properties)."""

    STEP = 0.25       # the hyperbolic length of the pieces of the edges
    MAX_PIECES = 400  # per edge: an edge that long does not end (the chamber is not of finite volume)

    def __init__(self, arr: Arrangement, p, start, check_start: bool = True, verbose: bool = False):
        self.arr = arr
        self.p = tuple(int(x) for x in p)
        if arr.product(p, p) <= 0:
            raise ValueError("The base point must have positive square")
        start = _primitive(start)
        if arr.product(start, start) < 0 or arr.product(start, p) <= 0:
            raise ValueError("The starting vertex must lie in the closed future cone of the base point")
        if check_start and not arr.visible(p, start, self.STEP):
            raise ValueError("The starting vertex is not in the closure of the chamber of the base point")
        self.verbose = verbose
        self.vertices: Dict[Vector, dict] = {}
        self._pending: Dict[Vector, dict] = {start: {"initial": set(), "neighbours": set()}}
        self._queue = collections.deque([start])
        self._t0 = time.time()

    # --- the result ---

    @property
    def closed(self) -> bool:
        """Whether all the vertices have been processed: the description of the chamber is complete."""
        return not self._queue

    @property
    def facets(self) -> List[Vector]:
        return sorted({r for rec in self.vertices.values() for r in rec["facets"]})

    @property
    def cusps(self) -> List[Vector]:
        return [v for v in self.vertices if self.arr.product(v, v) == 0]

    @property
    def edges(self) -> List[Tuple[Vector, Vector]]:
        return sorted({tuple(sorted((v, w))) for v, rec in self.vertices.items() for w in rec["neighbours"]})

    def to_dict(self) -> dict:
        """The chamber in a JSON-friendly form: the lists of the vertices and of the facets, and for each vertex the
        indices of its facets and of its neighbours."""
        vertices, facets = list(self.vertices), self.facets
        vi, fi = {v: i for i, v in enumerate(vertices)}, {r: i for i, r in enumerate(facets)}
        return {"gram": self.arr.L.A.tolist(), "norms": self.arr.norms, "base": list(self.p), "closed": self.closed,
                "vertices": [list(v) for v in vertices], "facets": [list(r) for r in facets],
                "squares": [self.arr.product(v, v) for v in vertices],
                "counts": [self.vertices[v]["count"] for v in vertices],
                "incidence": [sorted(fi[r] for r in self.vertices[v]["facets"]) for v in vertices],
                "neighbours": [sorted(vi[w] for w in self.vertices[v]["neighbours"] if w in vi) for v in vertices]}

    def check(self) -> bool:
        """An independent check of a closed trace: the cone of the facets found, computed in one run of the double
        description method, is pointed, and its extremal rays are exactly the vertices found. (Feasible for a
        moderate number of facets; the trace itself does not depend on it.)"""
        if not self.closed:
            return False
        cone = cone_structure([list(r) for r in self.facets], self.arr.L.A)
        return not cone["lin_set"] and set(_integer_rays(cone["rays"])) == set(self.vertices)

    # --- the trace ---

    def run(self, max_vertices: Optional[int] = None, max_time: Optional[float] = None) -> bool:
        """Processes the vertices until all are done, or max_vertices are known, or max_time seconds have passed;
        returns whether the trace is closed. It can be called again to continue."""
        t0 = time.time()
        while self._queue:
            if max_vertices is not None and len(self.vertices) >= max_vertices:
                break
            if max_time is not None and time.time() - t0 > max_time:
                break
            self._step()
        return self.closed

    def _step(self):
        arr = self.arr
        v = self._queue.popleft()
        info = self._pending.pop(v)
        square = arr.product(v, v)
        if square > 0:
            candidates = arr.orient(arr.through(v), self.p)
        else:
            candidates = arr.cusp_vectors(v, self.p)
        facets, rays, incidence = local_cone(arr, candidates, self.p, v, info["initial"])
        neighbours = []
        for d, inc in zip(rays, incidence):
            # The edge to a vertex processed earlier (which listed v as its neighbour) is not followed again
            back = [u for u in info["neighbours"] if _rank([d, v, u]) == 2]
            if back:
                neighbours.append(back[0])
                continue
            w = self._edge_end(v, square, d)
            if w in self.vertices:
                raise RuntimeError("Inconsistent trace: an edge leads to a vertex that has no edge back")
            if w not in self._pending:
                self._pending[w] = {"initial": set(), "neighbours": set()}
                self._queue.append(w)
            self._pending[w]["initial"] |= {facets[i] for i in inc}
            self._pending[w]["neighbours"].add(v)
            neighbours.append(w)
        if len(set(neighbours)) != len(neighbours) or not info["neighbours"] <= set(neighbours):
            raise RuntimeError("Inconsistent trace: the edges at a vertex do not match those of its neighbours")
        self.vertices[v] = {"facets": facets, "rays": rays, "incidence": incidence, "neighbours": neighbours,
                            "count": len(candidates)}
        if self.verbose:
            print(f"vertex {len(self.vertices)} (+{len(self._queue)} pending): square {square}, "
                  f"{len(candidates)} hyperplanes, {len(facets)} facets, {len(rays)} edges; "
                  f"{time.time() - self._t0:.0f} s", flush=True)

    def _edge_end(self, v: Vector, square: int, d: Vector) -> Vector:
        """The other end of the edge of the chamber at the vertex v spanned by v and d."""
        arr = self.arr
        vo, do = _obj(v), _obj(d)
        if square == 0:
            # The line from the cusp v to the cusp far: its points far + s v, s > 0, at the distance |log(s / s')| / 2
            # from each other. (x, x) = 2 s c > max(norms) c^2 = max(norms) (x, v)^2 in the horoball of v
            dv = arr.product(d, v)
            if dv <= 0:
                raise RuntimeError("An edge at a cusp does not point into the future cone")
            far = _primitive(2 * dv * do - arr.product(d, d) * vo)
            uo = _obj(far)
            start = Fraction(arr.norms[-1] * arr.product(far, v) // 2 + 1)
            a, previous = _primitive(uo + start.numerator * vo), start

            def parameter(k):
                s = float(start) * math.exp(-2 * k * self.STEP)
                s = Fraction(s).limit_denominator(64 * max(1, math.ceil(1 / s)))
                return s if 0 < s < previous else None

            def point(s):
                return _primitive(s.denominator * uo + s.numerator * vo)
        else:
            # The ray v + t u, 0 < t < t*, u the projection of d to v^perp, t* = sqrt((v, v) / -(u, u)): its point at
            # the distance s from v has t = t* tanh(s)
            uo = _obj(_primitive(square * do - arr.product(d, v) * vo))
            q = -int(uo @ arr.G @ uo)
            root = math.isqrt(square * q)
            far = _primitive(q * vo + root * uo) if root * root == square * q else None  # the rational ideal end
            tstar = math.sqrt(square / q)
            a, previous = v, Fraction(0)
            den = [64 * max(1, math.ceil(1 / tstar))]

            def parameter(k):
                t = Fraction(tstar * math.tanh(k * self.STEP)).limit_denominator(den[0])
                if t <= previous or t * t * q >= square:
                    den[0] *= 2  # too coarse an approximation this close to the end of the ray
                    return None
                return t

            def point(t):
                return _primitive(t.denominator * vo + t.numerator * uo)
        for k in range(1, self.MAX_PIECES):
            s = parameter(k)
            if s is None:
                continue
            b = point(s)
            crossing = arr.first_crossing(a, b, 2 * self.STEP)
            if crossing is not None:
                tau = crossing[0]
                return _primitive((tau.denominator - tau.numerator) * _obj(a) + tau.numerator * _obj(b))
            if far is not None and arr.in_horoball(b, far):
                return far
            a, previous = b, s
        raise RuntimeError("An edge does not end: the chamber does not have finite volume")


def arrangement_chamber(L: Lattice, norms: Sequence[int], p, start, select=None, primitive: bool = True,
                        max_vertices: Optional[int] = None, verbose: bool = False) -> ArrangementChamber:
    """The chamber, containing the point p, of the arrangement of the hyperplanes orthogonal to the vectors of L with
    -(r, r) in norms (see Arrangement), traced from its vertex start (see ArrangementChamber). Check the attribute
    closed of the result if max_vertices is given."""
    chamber = ArrangementChamber(Arrangement(L, norms, select, primitive), p, start, verbose=verbose)
    chamber.run(max_vertices=max_vertices)
    return chamber


# ---------------------------------------------------------------------------------------------------------------
# The number of chambers at a point: the Whitney numbers of a central arrangement

PRIME = 2 ** 31 - 1     # products of two residues fit in int64


def _mod_inverse(a: np.ndarray, p: int) -> np.ndarray:
    """The inverses modulo p of the entries of a (nonzero residues), by a tree of products and one inversion."""
    if not len(a):
        return a.copy()
    levels = [a]
    while len(levels[-1]) > 1:
        x = levels[-1]
        if len(x) & 1:
            x = np.append(x, 1)
        levels.append(x[0::2] * x[1::2] % p)
    inv = np.array([pow(int(levels[-1][0]), p - 2, p)], dtype=np.int64)
    for x in reversed(levels[:-1]):
        size = len(x)
        if size & 1:
            x = np.append(x, 1)
        y = np.empty(len(x), dtype=np.int64)
        y[0::2] = inv * x[1::2] % p
        y[1::2] = inv * x[0::2] % p
        inv = y[:size]
    return inv


class _Flats:
    """The rows of an integer matrix modulo a prime p, as the elements of a matroid ordered by their indices.

    A node of the NBC tree is kept as the matrix A of the elements smaller than all the chosen ones, reduced
    modulo the flat X spanned by the chosen ones; the flats covering X and spanned by such an element are the
    projective classes of the rows of A, found by hashing: (A h) / (the first nonzero entry) for two random h."""

    def __init__(self, rows, prime: int, rng: np.random.Generator):
        try:
            M = np.array([[int(x) % prime for x in r] for r in rows], dtype=np.int64)
        except TypeError:
            raise ValueError("rows: a matrix of integers is expected") from None
        if M.ndim != 2 or not M.size:
            raise ValueError("rows: a nonempty matrix is expected")
        if not (2 < prime < 2 ** 31) or pow(2, prime - 1, prime) != 1:
            raise ValueError("prime: an odd prime below 2^31 is expected")
        if not M.any(axis=1).all():
            raise ValueError("rows: a zero row")
        self.M, self.p = M, prime
        self.h = rng.integers(1, prime, size=(2, M.shape[1]))

    def classes(self, A: np.ndarray) -> np.ndarray:
        """The indices of the first rows of the projective classes of the rows of A, in the increasing order."""
        if not len(A):
            return np.zeros(0, dtype=np.int64)
        p = self.p
        lead = A[np.arange(len(A)), (A != 0).argmax(axis=1)]
        if not lead.all():
            raise ArithmeticError("an element in the span of larger ones: change the prime")
        inv = _mod_inverse(lead, p)
        keys = [(A * h[None, :] % p).sum(axis=1) % p * inv % p for h in self.h]
        _, idx = np.unique(keys[0] * (1 << 31) + keys[1], return_index=True)
        return np.sort(idx)

    def below(self, A: np.ndarray, s: int) -> np.ndarray:
        """The rows of A before the row s, reduced modulo this row."""
        p = self.p
        v = A[s]
        c = int(np.flatnonzero(v)[0])
        v = v * pow(int(v[c]), p - 2, p) % p
        B = A[:s]
        return (B - B[:, c:c + 1] * v[None, :]) % p


def whitney_numbers(rows, prime: int = PRIME) -> List[int]:
    """The Whitney numbers w_0 = 1, w_1, ..., w_r of the central arrangement of the hyperplanes orthogonal to the
    rows of an integer matrix (proportional rows give the same hyperplane), r being its rank: w_j is the number of
    the NBC sets of j hyperplanes. Their sum is the number of the regions of the arrangement.

    All the NBC sets are visited, so this is for small arrangements. The linear algebra is done modulo the prime,
    and the flats are compared by hashing: the result is that of the arrangement over Q unless the prime divides
    one of finitely many minors of the matrix (compare the results for two primes if in doubt)."""
    F = _Flats(rows, prime, np.random.default_rng(0))
    w = [0] * (F.M.shape[1] + 1)

    def visit(A, level):
        w[level] += 1
        for s in F.classes(A):
            visit(F.below(A, int(s)), level + 1)

    visit(F.M, 0)
    while not w[-1]:
        w.pop()
    return w


def _binomial(x: np.ndarray, k: int) -> np.ndarray:
    c = np.ones(len(x))
    for m in range(1, k + 1):
        c = c * np.maximum(x - m + 1, 0) / m
    return c


def whitney_samples(rows, level: int, samples: int, seed: int = 0, prime: int = PRIME) -> np.ndarray:
    """Independent unbiased estimates of the Whitney number w_level of the central arrangement of the hyperplanes
    orthogonal to the rows (see whitney_numbers): their mean estimates w_level, with the standard error
    std / sqrt(samples).

    Each sample is a random descent in the tree of the NBC sets, for a random order of the hyperplanes (Knuth's
    estimator): with r elements still to choose, the child number i (in the order of the new elements) of a node
    with d children is taken with the probability binomial(i, r - 1) / binomial(d, r), and the estimate is the
    product of the inverse probabilities times the number of the children of the last node. For the top level
    (the rank of the arrangement) the last node has one child, unless the smallest hyperplane has been chosen, so
    the probabilities are binomial(i - 1, r - 2) / binomial(d - 1, r - 1) there. These are proportional to the
    numbers of the descendants in an arrangement in general position (where the estimate is exact); otherwise the
    distribution of the estimates has a heavy tail, so look at the standard error, and compare the estimates of
    the consecutive levels with sum (-1)^j w_j = 0."""
    if level < 0 or samples < 1:
        raise ValueError("level >= 0 and samples >= 1 are expected")
    rng = np.random.default_rng(seed)
    F = _Flats(rows, prime, rng)
    rank = _rank(rows)
    if level == 0 or level > rank:
        return np.full(samples, float(level == 0))
    top = int(level == rank)
    out = np.zeros(samples)
    for k in range(samples):
        A = F.M[rng.permutation(len(F.M))]
        idx = F.classes(A)
        weight = 1.0
        for r in range(level, 1, -1):
            q = _binomial(np.arange(len(idx), dtype=float) - top, r - 1 - top)
            q[:top] = 0
            total = q.sum()
            if not total:
                weight = 0.0
                break
            i = int(rng.choice(len(idx), p=q / total))
            weight *= total / q[i]
            A = F.below(A, int(idx[i]))
            idx = F.classes(A)
        out[k] = weight * len(idx)
    return out
