"""The roots whose mirrors cross a given edge (or segment) in hyperbolic space.

Let L be a lattice of signature (1, n), and a, b non-proportional vectors of L in the closed future light
cone ((a, a), (b, b) >= 0, (a, b) > 0), the endpoints (finite or ideal) of a segment of the geodesic in the
plane Pi = <a, b>. The mirror of a root r crosses the open segment iff (r, a) and (r, b) have opposite signs.

Write r = r_Pi + r_N with r_N in N = Pi^perp, which is negative definite. The products with Pi only depend
on r_Pi, which is determined by A = (r, a) and B = (r, b). With p = (a, a), q = (b, b), c = (a, b) and the
crossing point x = |B| a + A b (for A > 0 > B),
    (r_Pi, r_Pi) = -(x, x) / (c^2 - p q),
and (r, r) <= (r_Pi, r_Pi) since (r_N, r_N) <= 0. So the roots crossing the segment, oriented by A > 0 > B,
have (A, B) in the lattice Lambda = {((y, a), (y, b)) : y in L} with
    0 < (x, x) <= 2 exp(L) (c^2 - p q),
a finite set (for p, q >= 0 the region is bounded in the quadrant A > 0 > B: if p, q > 0 it is bounded by
an ellipse; if q = 0, then B^2 p <= 2 exp c^2 and A <= exp c / |B|; if p = q = 0, then A |B| <= exp c).

For each such (A, B), take y in L with ((y, a), (y, b)) = (A, B). The roots with these products are
r = y + z with z in L cap N, and (r, r) = (r_Pi, r_Pi) + (y_N + z, y_N + z), where y_N is the projection of
y to N. So z runs over a Fincke-Pohst search in L cap N centered at -y_N, with
-(y_N + z, y_N + z) <= 2 exp + (r_Pi, r_Pi); the candidates are then checked with Lattice.is_root.

The search for roots is not run for L as it stands, but for each divisor k of exp(L) in the sublattice
L_k = {x in L : (x, L) in k Z}, which contains the roots r with (r, L) = k Z, and with k <= -(r, r) <= 2k
(_crossing_roots): the vectors of L with -(r, r) <= 2 exp(L) for a given (A, B) are about
(2 exp(L))^((n - 2) / 2) in number, and almost none of them is a root.

To find roots crossing an edge from a vertex a towards a vector b outside the light cone (e.g. during the
search for walls), pass a point of the edge in the light cone instead of b, such as k a + b for k large
enough that (k a + b, k a + b) >= 0: the result consists of the roots crossing the edge between a and it.

The number of the pairs (A, B) above grows with c^2 - p q, i.e. with the size of the coordinates of a and b, not
with the length of the segment: the search is fast for the vertices of a Coxeter polytope of a reflective lattice,
but not for points with large coordinates (such as the vertices of the chambers of a general arrangement, see
lattice.vinberg.arrangement). segment_vectors() is a search whose cost depends on the hyperbolic length only.
Let a, b be finite points, m a point of the segment [a, b], m^ = m / sqrt((m, m)), and
    H = max(sinh^2 d(m, a), sinh^2 d(m, b)),   sinh^2 d(m, x) = (m, x)^2 / ((m, m) (x, x)) - 1.
If the hyperplane of r, (r, r) = -d, meets the segment in a point x, then (r, m^)^2 = d sinh^2 d(m, r^perp) <= d H.
For mu > 1 the quadratic form
    Q_mu(r) = -(r, r) + mu (r, m^)^2
is positive definite (it is -(r, r) on m^perp and (mu - 1)(m, m) on m), so these r satisfy
    d <= Q_mu(r) <= d (1 + mu H),
and they are found by one Fincke-Pohst search in L for the form Q_mu (reduced exactly by LLL, then enumerated in
floating point with a margin; the vectors found are filtered exactly). The ellipsoid is a slab around m^perp, thin
for a short segment; mu = (1 + n H) / ((n - 1) H), n = rank(L), minimizes its volume. The search lists the vectors
of all the squares in the slab, so its cost grows fast with the length: longer segments are subdivided.
"""
from __future__ import annotations
import math
from fractions import Fraction
from functools import lru_cache
from typing import List, Sequence, Tuple
import numpy as np
import flint as fl
from lattice._matrix import IMat, imat, imat_zero, imat_diag, imat2flz, flz2imat, nrows
from lattice.lattice import Lattice
from lattice.enumeration import FPSearch, _budget_arg
try:
    from lattice import edge_cpp
except ImportError:  # the C++ extension is not built
    edge_cpp = None


def lll_negative_definite(L: Lattice, B: IMat) -> IMat:
    """An LLL-reduced basis of the negative definite sublattice of L spanned by the rows of the basis B
    (exact: FLINT's LLL on the Gram matrix, without constructing a Lattice)."""
    if nrows(B) == 0:
        return B
    G = imat2flz(L.batch_prod(B, B))
    _, T = (-G).lll(rep='gram', transform=True)
    # Python ints: numpy products of fmpz entries are much slower
    R = imat([[int(x) for x in row] for row in T.tolist()]) @ imat([[int(x) for x in row] for row in B])
    return imat([[int(x) for x in row] for row in R])


def _ceil_div(x: Fraction | int, y: Fraction | int) -> int:
    q = Fraction(x) / Fraction(y)
    return -((-q.numerator) // q.denominator)


_INT64 = 2 ** 63


def fits_int64(*vectors) -> bool:
    """Whether all the entries of the vectors fit in 64 bits (the arguments of the C++ module edge_cpp; beyond, the
    conversion fails, and the Python implementation is used)."""
    return all(-_INT64 <= int(x) < _INT64 for v in vectors for x in v)


def edge_crossing_roots(L: Lattice, a: IMat, b: IMat, include_end: bool = False,
                        complement: IMat = None, use_cpp: bool = True) -> List[Tuple[IMat, Fraction | None]]:
    """All the roots of L whose mirrors cross the open segment between a and b (see the module docstring),
    oriented so that (r, a) > 0 > (r, b), as pairs (root, t) sorted by t = (r, a) / |(r, b)|: the crossing
    point is proportional to a + t b, so t increases from a to b.

    With include_end=True (b finite), if no root crosses the open segment, the roots through b with the smallest
    (r, a) > 0 are returned instead, as pairs (root, None): they have B = 0, and (x, x) = A^2 q <= 2 exp D
    bounds A, which is scanned upwards until roots are found. complement is an optional LLL-reduced basis of
    L cap N (N the orthogonal complement of a and b), to avoid recomputing it.

    By default the search runs in C++ (edge_cpp.crossing_roots, the same algorithm with 64-bit integers and
    checked 128-bit intermediate values; it computes the complement itself), and falls back to this Python
    implementation if a value might overflow; use_cpp=False uses Python directly (the reference)."""
    a, b = imat([int(x) for x in a]), imat([int(x) for x in b])
    if use_cpp and edge_cpp is not None and fits_int64(a, b):
        try:
            found = edge_cpp.crossing_roots(L.A.tolist(), int(L.exp), [int(x) for x in a], [int(x) for x in b],
                                            include_end)
        except OverflowError:
            found = None
        if found is not None:
            roots = [(imat(r), None if B == 0 else Fraction(A, -B)) for r, A, B in found]
            return sorted(roots, key=lambda x: (x[1] is None, x[1] or 0))
    return _crossing_roots(L, a, b, include_end, complement)


def norm_mask(L: Lattice, R: np.ndarray, norms: Sequence[int], primitive: bool = True) -> np.ndarray:
    """The mask of the rows r of R with -(r, r) in norms (and primitive, if primitive=True)."""
    R = np.asarray(R)
    if len(R) == 0:
        return np.zeros(0, dtype=bool)
    A = np.array(L.A.tolist(), dtype=object)
    allowed = [-int(d) for d in norms]
    try:  # in 64 bits if the squares cannot overflow
        Ri = R.astype(np.int64)
        bits = 2 * int(np.abs(Ri).max()).bit_length() + max(abs(int(x)) for x in A.ravel()).bit_length()
        if bits + 2 * L.rank.bit_length() >= 62:
            Ri = None
    except OverflowError:
        Ri = None
    if Ri is not None:
        mask = np.isin(np.einsum('ij,ij->i', Ri @ A.astype(np.int64), Ri), allowed)
        return mask & (np.gcd.reduce(Ri, axis=1) == 1) if primitive else mask
    sq = ((R @ A) * R).sum(axis=1)
    return np.array([int(sq[i]) in allowed and (not primitive or math.gcd(*[int(x) for x in R[i]]) == 1)
                     for i in range(len(R))], dtype=bool)


def _selector(L: Lattice, norms: Sequence[int], select, primitive: bool):
    """The mask function of the vectors of the arrangement: -(r, r) in norms, primitive (if primitive=True), and
    select(L, R) (a mask of the rows of R) if select is given."""
    def mask(L, R):
        m = norm_mask(L, R, norms, primitive)
        if select is not None and m.any():
            m[m] &= np.asarray(select(L, R[m]), dtype=bool)
        return m
    return mask


def edge_crossing_vectors(L: Lattice, a: IMat, b: IMat, norms: Sequence[int], select=None, primitive: bool = True,
                          complement: IMat = None) -> List[Tuple[IMat, Fraction]]:
    """All the vectors r of L with -(r, r) in norms (positive integers) whose orthogonal hyperplanes cross the open
    segment between a and b, oriented so that (r, a) > 0 > (r, b): pairs (r, t) sorted by t = (r, a) / |(r, b)| (the
    crossing point is proportional to a + t b). This is edge_crossing_roots with the roots replaced by the vectors
    of the given norms (not necessarily roots: e.g. the MBM classes of a hyperkähler manifold): the same search
    (see the module docstring) with the bound 2 exp(L) on -(r, r) replaced by max(norms), and the norms of the
    complement part restricted to those giving a norm of the list.

    Only primitive vectors are returned unless primitive=False; select(L, R) may restrict the vectors further (it
    receives a matrix R whose rows have the right norms, and returns a mask). a and b lie in the closed future light
    cone and are not proportional; complement is as in edge_crossing_roots."""
    norms = sorted({int(d) for d in norms})
    if not norms or norms[0] <= 0:
        raise ValueError("norms must be positive integers")
    a, b = imat([int(x) for x in a]), imat([int(x) for x in b])
    found = _crossing_vectors(L, a, b, norms[-1], norms[0], _selector(L, norms, select, primitive), False, complement)
    return found


def segment_points(L: Lattice, a: IMat, b: IMat, step: float = 0.25) -> List[IMat]:
    """Points a = x_0, x_1, ..., x_k = b of the segment [a, b] between two finite points of the future cone
    ((a, a), (b, b), (a, b) > 0), in this order, with consecutive points at hyperbolic distance about step: the
    intermediate points are rational approximations of the points of the subdivision into equal pieces."""
    a, b = imat([int(x) for x in a]), imat([int(x) for x in b])
    p, q, c = L.square(a), L.square(b), L.product(a, b)
    if p <= 0 or q <= 0 or c <= 0:
        raise ValueError("a and b must be finite points of the future cone")
    if c * c == p * q:
        return [a]
    # cosh(l) = c / sqrt(p q), computed as acosh(1 + x) with x = (c^2 - p q) / (sqrt(p q) (c + sqrt(p q)))
    root = math.sqrt(p * q)
    length = math.acosh(1.0 + float(Fraction(c * c - p * q)) / (root * (c + root)))
    pieces = max(1, math.ceil(length / step))
    points = [a]
    for k in range(1, pieces):
        # The point at distance s from a is proportional to sinh(l - s) a / |a| + sinh(s) b / |b|
        s = length * k / pieces
        ratio = math.sinh(s) * math.sqrt(p) / (math.sinh(length - s) * math.sqrt(q))
        fr = Fraction(ratio).limit_denominator(max(64, 64 * math.ceil(1 / ratio)))
        if fr > 0:
            x = fr.denominator * a + fr.numerator * b
            x = x // math.gcd(*[int(t) for t in x])
            if L.product(x, points[-1]) ** 2 != L.square(x) * L.square(points[-1]):
                points.append(x)
    if L.product(b, points[-1]) ** 2 == q * L.square(points[-1]):  # the last intermediate point is b itself
        points.pop()
    return points + [b]


def segment_vectors(L: Lattice, a: IMat, b: IMat, norms: Sequence[int], select=None, primitive: bool = True,
                    step: float = 0.25, through_a: bool = True, through_b: bool = True
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All the vectors r of L with -(r, r) in norms (positive integers) whose orthogonal hyperplanes meet the closed
    segment [a, b] between two finite points of the future cone without containing it, oriented so that
    (r, a) >= 0 >= (r, b). Returns (R, A, B): the vectors as the rows of R (Python integers), A = (r, a) and
    B = (r, b). The hyperplane meets the segment in the point |B| a + A b; it passes through a iff A = 0, through b
    iff B = 0, and separates a and b iff A > 0 > B. With through_a=False the hyperplanes through a are left out
    (this is much faster if there are many of them and they are not needed); likewise for through_b.

    This is the search in a slab described in the module docstring: unlike edge_crossing_vectors, its cost does not
    depend on the size of the coordinates of a and b, only on the length of the segment, which is subdivided into
    pieces of length about step. primitive and select are as in edge_crossing_vectors."""
    norms = sorted({int(d) for d in norms})
    if not norms or norms[0] <= 0:
        raise ValueError("norms must be positive integers")
    points = segment_points(L, a, b, step)
    if len(points) < 2:
        raise ValueError("a and b must not be proportional")
    n = L.rank
    G = np.array(L.A.tolist(), dtype=object)
    Ga, Gb = (G @ np.array([int(x) for x in v], dtype=object) for v in (points[0], points[-1]))
    pieces = [_slab_vectors(L, G, x, y, norms, Ga, Gb, through_a, through_b) for x, y in zip(points, points[1:])]
    R = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    if len(pieces) > 1 and len(R):  # a hyperplane through a point of the subdivision is found in two pieces
        R = np.array(sorted({tuple(int(t) for t in r) for r in R}), dtype=object).reshape(-1, n)
    if len(R):
        R = R[_selector(L, norms, select, primitive)(L, R)]
    return R, R @ Ga, R @ Gb


def _slab_vectors(L: Lattice, G: np.ndarray, x: IMat, y: IMat, norms: List[int], Ga: np.ndarray, Gb: np.ndarray,
                  through_a: bool, through_b: bool) -> np.ndarray:
    """The vectors r of L with -(r, r) in norms whose hyperplanes meet the segment [x, y] of two distinct finite
    points, with A = (r, a) >= 0 >= B = (r, b) not both zero (A > 0 unless through_a, B < 0 unless through_b), where
    Ga, Gb are the vectors G a, G b for the ends a, b of a segment containing [x, y]; as rows of Python integers.
    One Fincke-Pohst search for the form Q_mu of the module docstring; G is the Gram matrix of L with Python
    integers."""
    n = L.rank
    empty = np.zeros((0, n), dtype=object)
    x = np.array([int(t) for t in x], dtype=object)
    y = np.array([int(t) for t in y], dtype=object)
    Gx, Gy = G @ x, G @ y
    p, q = int(x @ Gx), int(y @ Gy)
    # m: a rational point near the midpoint |y| x + |x| y of the segment (any point of the segment would do)
    ratio = Fraction(math.sqrt(q / p)).limit_denominator(64)
    if ratio <= 0:
        ratio = Fraction(1, 64)
    m = ratio.numerator * x + ratio.denominator * y
    m = m // math.gcd(*[int(t) for t in m])
    Gm = G @ m
    mm = int(m @ Gm)
    H = max(Fraction(int(x @ Gm) ** 2, mm * p), Fraction(int(y @ Gm) ** 2, mm * q)) - 1
    if H <= 0:
        raise ValueError("a and b must not be proportional")
    mu = max(Fraction((1 + n * float(H)) / ((n - 1) * float(H))).limit_denominator(1000), Fraction(1001, 1000))
    # scale * Q_mu, an integer positive definite matrix, and the basis T reducing it
    scale = mu.denominator * mm
    Q = mu.numerator * np.outer(Gm, Gm) - scale * G
    _, T = fl.fmpz_mat([[int(t) for t in row] for row in Q]).lll(rep='gram', transform=True)
    T = np.array([[int(t) for t in row] for row in T.tolist()], dtype=object)
    Qf = np.array([[float(Fraction(int(t), scale)) for t in row] for row in T @ Q @ T.T])
    # d <= Q_mu(r) <= d (1 + mu H) for the vectors wanted; the margins cover the rounding of the floating point search
    bound = float(norms[-1] * (1 + mu * H))
    sol = FPSearch(Qf, np.zeros(n), norms[0] - 0.5, bound * (1 + 1e-9) + 1e-9).search_all()
    if not len(sol):
        return empty
    sol = np.array(sol, dtype=np.int64).reshape(-1, n)
    size = int(np.abs(sol).max()).bit_length() + n.bit_length()

    def products(M):
        """sol @ M for an integer matrix or vector M (Python integers), in 64 bits if this cannot overflow."""
        if max(abs(int(t)) for t in M.ravel()).bit_length() + size < 62:
            return sol @ M.astype(np.int64)
        return sol.astype(object) @ M

    # (r, r) in the reduced basis: its Gram matrix is small, since the basis is reduced for a majorant of -( , )
    sq = -(products(T @ G @ T.T) * sol).sum(axis=1)
    sol = sol[np.isin(sq.astype(np.int64), norms) if sq.dtype != object else
              np.array([int(t) in norms for t in sq], dtype=bool)]
    if not len(sol):
        return empty
    X, Y = products(T @ Gx), products(T @ Gy)
    sol = sol[np.array((X >= 0) & (Y <= 0) | (X <= 0) & (Y >= 0), dtype=bool)]  # meets [x, y]
    if not len(sol):
        return empty
    A, B = products(T @ Ga), products(T @ Gb)
    keep = (A >= 0) & (B <= 0) & ((A > 0) | (B < 0))
    if not through_a:
        keep = keep & (A > 0)
    if not through_b:
        keep = keep & (B < 0)
    return sol[np.array(keep, dtype=bool)].astype(object) @ T


def divisors(n: int) -> List[int]:
    """The positive divisors of n > 0, in increasing order."""
    result = [1]
    for p, e in fl.fmpz(n).factor():
        result = [d * int(p) ** i for d in result for i in range(e + 1)]
    return sorted(result)


@lru_cache(maxsize=64)
def _div_sublattice(gram: tuple, k: int) -> IMat:
    L = Lattice(len(gram), [list(row) for row in gram])
    basis, _ = Lattice.fibre_product(L.A, k * imat_diag([1] * L.rank))
    H = imat2flz(imat([[int(x) for x in row] for row in basis])).hnf()
    return imat([[int(x) for x in row] for row in H.tolist()])


def div_sublattice(L: Lattice, k: int) -> IMat:
    """A basis (in Hermite normal form, cached) of L_k = {x in L : (x, L) in k Z} = L cap k L^vee: the roots r of
    L with (r, L) = k Z lie in it, and have -(r, r) = k or 2k (see walls.point_roots)."""
    if k == 1:
        return imat_diag([1] * L.rank)
    return _div_sublattice(tuple(tuple(int(x) for x in row) for row in L.A.tolist()), int(k))


class _PlaneSearch:
    """The search of the module docstring for the segment (a, b), in the sublattice S = L_div of L (see
    div_sublattice; L itself for div = 1): the vectors r of S with min_norm <= -(r, r) <= max_norm and
    mask(L, R) true (R the matrix of the candidates), by their products A = (r, a) and B = (r, b). Lambda is the
    image of S, the lifts y are taken in S, and z runs over S cap N. complement is an LLL-reduced basis of
    L cap N, or None."""

    def __init__(self, L: Lattice, a: IMat, b: IMat, max_norm: int, min_norm: int, mask, complement: IMat,
                 div: int = 1):
        self.L, self.max_norm, self.min_norm, self.mask = L, max_norm, min_norm, mask
        p, q, c = L.square(a), L.square(b), L.product(a, b)
        if p < 0 or q < 0 or c <= 0:
            raise ValueError("a and b must lie in the closed future light cone")
        D = c * c - p * q  # -det of the Gram matrix of Pi, positive
        if D <= 0:
            raise ValueError("a and b must not be proportional")
        self.p, self.q, self.c, self.D = p, q, c, D
        n = L.rank
        sub = div_sublattice(L, div) if div > 1 else None
        # Lambda: the image of S under y -> ((y, a), (y, b)), with a basis in the form
        # (B, A) = s (b1, a1) + t (0, a2) and lifts of the basis vectors to S
        images = L.A_fl * imat2flz(imat([b.tolist(), a.tolist()])).transpose()  # rows ((e_i, b), (e_i, a))
        if sub is not None:
            images = imat2flz(sub) * images
        H, T = images.hnf(transform=True)
        b1, a1, a2 = int(H[0, 0]), int(H[0, 1]), int(H[1, 1])
        g1, g2 = flz2imat(T)[0], flz2imat(T)[1]
        if sub is not None:
            g1, g2 = g1 @ sub, g2 @ sub
        if b1 < 0:
            b1, a1, g1 = -b1, -a1, -g1
        if a2 < 0:
            a2, g2 = -a2, -g2
        self.b1, self.a1, self.a2, self.g1, self.g2 = b1, a1, a2, g1, g2
        # The complement N cap S in an LLL-reduced basis (it is negative definite, so the reduction is exact),
        # its Gram matrix and inverse (for the projections)
        if complement is not None:
            Nb = imat(complement).reshape(-1, n) if n > 2 else imat_zero(0, n)
        else:
            Nb = plane_complement(L, a, b)
        if sub is not None and n > 2:
            # The x with (x Nb, e_i) in div Z for all i
            C, _ = Lattice.fibre_product(Nb @ L.A, div * imat_diag([1] * n))
            Nb = lll_negative_definite(L, imat([[int(x) for x in row] for row in C]) @ Nb)
        self.Nb = Nb
        GN = L.batch_prod(Nb, Nb)
        self.GN_inv = fl.fmpq_mat(imat2flz(GN)).inv() if n > 2 else None
        self.Q = np.array(-GN, dtype=float) if n > 2 else None
        self.bound = max_norm * D  # on (x, x) = A^2 q + 2 A |B| c + B^2 p
        # The roots through b have B = 0, A = t a2 with t >= 1 and A^2 q <= bound
        self.t_max = math.isqrt(self.bound // q) // a2 if q > 0 else 0

    def _lifts(self, y: IMat, x2: int) -> List[IMat]:
        return _promote(self.L, y, Fraction(-x2, self.D), self.Nb, self.GN_inv, self.Q, self.max_norm,
                        self.min_norm, self.mask)

    def crossing(self) -> List[Tuple[IMat, int, int]]:
        """The vectors with A > 0 > B, as triples (r, A, B)."""
        p, q, c, bound, b1, a1, a2 = self.p, self.q, self.c, self.bound, self.b1, self.a1, self.a2
        result = []
        s = -1
        while True:
            B = s * b1
            absB = -B
            # Even A = 1 violates the bound from here on (the left side increases with |B|)
            if q + 2 * absB * c + absB * absB * p > bound:
                break
            # The A > 0 with A^2 q + 2 A |B| c <= bound - B^2 p, in the progression s a1 + a2 Z
            rest = bound - absB * absB * p
            if q > 0:
                # A <= (-|B| c + sqrt(|B|^2 c^2 + q rest)) / q
                A_max = (math.isqrt(absB * absB * c * c + q * rest) - absB * c) // q
            else:
                A_max = rest // (2 * absB * c)
            if A_max >= 1:
                t_min = _ceil_div(1 - s * a1, a2)
                t_max = (A_max - s * a1) // a2
                for t in range(t_min, t_max + 1):
                    A = s * a1 + t * a2
                    y = s * self.g1 + t * self.g2
                    x2 = A * A * q + 2 * A * absB * c + absB * absB * p
                    result.extend((r, A, B) for r in self._lifts(y, x2))
            s -= 1
        # The vectors found have (r, a) = A > 0 > (r, b) = B by construction (the lifts y + z with z in N keep
        # the products), and distinct (A, B) or z give distinct vectors
        return result

    def end(self, t: int) -> List[IMat]:
        """The vectors through b (B = 0) with A = t a2, 1 <= t <= t_max."""
        A = t * self.a2
        return self._lifts(t * self.g2, A * A * self.q)


def plane_complement(L: Lattice, a: IMat, b: IMat) -> IMat:
    """An LLL-reduced basis of L cap N, N the orthogonal complement of a and b."""
    if L.rank == 2:
        return imat_zero(0, 2)
    Nb = L.complement([a, b])
    if nrows(Nb) != L.rank - 2:
        raise ValueError("Error constructing the orthogonal complement of the edge")
    return lll_negative_definite(L, Nb)


def _crossing_vectors(L: Lattice, a: IMat, b: IMat, max_norm: int, min_norm: int, mask, include_end: bool,
                      complement: IMat) -> List[Tuple[IMat, Fraction | None]]:
    """The search of edge_crossing_vectors: the vectors r with min_norm <= -(r, r) <= max_norm,
    (r, a) > 0 > (r, b) and mask(L, R) true (R the matrix of the candidates), as pairs (r, t) sorted by t. With
    max_norm = 2 exp(L), min_norm = 0 and mask = _root_mask these are the roots crossing the segment, found
    without the divisibility of the roots (the reference for _crossing_roots); with include_end and no such
    vector, the vectors through b with the smallest (r, a) > 0, as pairs (r, None)."""
    if include_end and L.square(b) <= 0:
        raise ValueError("include_end requires a finite end b")
    S = _PlaneSearch(L, a, b, max_norm, min_norm, mask, complement)
    roots = sorted(((r, Fraction(A, -B)) for r, A, B in S.crossing()), key=lambda x: x[1])
    if include_end and not roots:
        for t in range(1, S.t_max + 1):
            found = S.end(t)
            if found:
                roots.extend((r, None) for r in found)
                break
    return roots


def _div_root_mask(k: int):
    """The mask of the roots r with (r, L) = k Z among the rows of R (then -(r, r) is k or 2k)."""
    def mask(L, R):
        RA = R @ np.array(L.A.tolist(), dtype=object)
        norms = (RA * R).sum(axis=1)
        out = np.zeros(len(R), dtype=bool)
        for i in range(len(R)):
            # -(r, r) in {k, 2k} divides 2 (r, L) = 2k Z; twice a root can pass these tests
            out[i] = (-int(norms[i]) in (k, 2 * k) and math.gcd(*[int(x) for x in RA[i]]) == k
                      and math.gcd(*[int(x) for x in R[i]]) == 1)
        return out
    return mask


def _crossing_roots(L: Lattice, a: IMat, b: IMat, include_end: bool,
                    complement: IMat) -> List[Tuple[IMat, Fraction | None]]:
    """The search of edge_crossing_roots, divisor by divisor: a root r with (r, L) = k Z, k | exp(L), lies in
    L_k = {x : (x, L) in k Z} and has -(r, r) = k or 2k, so for each k the search of the module docstring runs in
    L_k with the bounds k <= -(r, r) <= 2k (_PlaneSearch): the pairs (A, B) lie in the image of L_k and satisfy
    (x, x) <= 2k (c^2 - p q), and z runs over L_k cap N. Searching all the vectors of L with -(r, r) <= 2 exp(L)
    instead (_crossing_vectors) lists about (2 exp(L))^((n - 2) / 2) vectors for each pair, most of them not roots.

    With include_end and no crossing root, the roots through b with the smallest A = (r, a) > 0: the values of A
    are scanned upwards for all the k together (for a given k there may be no root through b at all)."""
    if include_end and L.square(b) <= 0:
        raise ValueError("include_end requires a finite end b")
    if complement is None:
        complement = plane_complement(L, a, b)
    searches = [_PlaneSearch(L, a, b, 2 * k, k, _div_root_mask(k), complement, div=k) for k in divisors(L.exp)]
    roots = sorted(((r, Fraction(A, -B)) for S in searches for r, A, B in S.crossing()), key=lambda x: x[1])
    if include_end and not roots:
        nxt = {i: 1 for i, S in enumerate(searches) if S.t_max >= 1}
        while nxt and not roots:
            A = min(t * searches[i].a2 for i, t in nxt.items())
            for i in [i for i, t in nxt.items() if t * searches[i].a2 == A]:
                roots.extend((r, None) for r in searches[i].end(nxt[i]))
                nxt[i] += 1
                if nxt[i] > searches[i].t_max:
                    del nxt[i]
    return roots


def _promote(L, y, r_pi2, Nb, GN_inv, Q, max_norm, min_norm=0, mask=None) -> List[IMat]:
    """The vectors r = y + z, z in L cap N (basis Nb), with min_norm <= -(r, r) <= max_norm and mask(L, R) true
    (by default the roots); r_pi2 is the square of the projection of y to the orthogonal complement of N."""
    if mask is None:
        mask = _root_mask
    if GN_inv is None:
        return [y] if mask(L, np.array([[int(x) for x in y]], dtype=object))[0] else []
    # The coordinates of the projection of y to N in the basis Nb: (y, Nb) GN^{-1}. Subtracting the nearest
    # vector of L cap N from y does not change the coset y + (L cap N), and brings the center of the
    # search into [-1/2, 1/2]^(n-2): the lift y itself can be large (it comes from an HNF transformation),
    # and a large center would overflow the coordinates of FPSearch and lose precision
    yN = fl.fmpq_mat(imat2flz(imat([L.batch_prod(imat([y]), Nb)[0].tolist()]))) * GN_inv
    coords = [Fraction(int(yN[0, i].p), int(yN[0, i].q)) for i in range(yN.ncols())]
    nearest = [math.floor(x + Fraction(1, 2)) for x in coords]
    y = y - imat(nearest) @ Nb
    center = [float(x - k) for x, k in zip(coords, nearest)]
    # -(y_N + z)^2 = (r_Pi, r_Pi) - (r, r) <= max_norm + (r_Pi, r_Pi); its values lie in (r_Pi, r_Pi) + Z, so the
    # bound keeps a margin of 0.5 from them, and the lower bound -0.5 admits z = -y_N
    ubound = float(max_norm + r_pi2) + 0.5
    if ubound < 0:
        return []
    ks = FPSearch(Q, np.array(center), max(float(min_norm + r_pi2), 0.0) - 0.5, ubound).search_all(_budget_arg())
    if not ks:
        return []
    R = np.array([int(x) for x in y], dtype=object) + np.array(ks, dtype=object) @ np.array(Nb.tolist(), dtype=object)
    return [imat([int(x) for x in R[i]]) for i in np.nonzero(mask(L, R))[0]]


def _root_mask(L: Lattice, R: np.ndarray) -> np.ndarray:
    """Lattice.is_root for the rows of R at once: r is primitive, (r, r) != 0, and (r, r) divides 2 (r, e_i)."""
    RA = R @ np.array(L.A.tolist(), dtype=object)
    norms = (RA * R).sum(axis=1)
    mask = np.zeros(len(R), dtype=bool)
    for i in range(len(R)):
        nr = int(norms[i])
        if nr == 0 or math.gcd(*[int(x) for x in R[i]]) != 1:
            continue
        mask[i] = all((2 * int(x)) % nr == 0 for x in RA[i])
    return mask
