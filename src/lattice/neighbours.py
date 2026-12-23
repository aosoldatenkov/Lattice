"""Lattices in a given genus: the construction of a representative, Kneser's neighbours, the isometry test for
definite lattices and the enumeration of the classes of a genus.

Representative of a genus
-------------------------
A genus (see lattice.genus) is given by the signature and by the p-adic symbols, and genus_representative() finds
a lattice with these invariants, in two steps.

1. The rational quadratic space. All lattices of a genus span isomorphic rational quadratic spaces, and by the
   Hasse-Minkowski theorem a rational space is determined by the signature, by the class of the determinant modulo
   squares and by the Hasse invariants prod_{i < j} (a_i, a_j)_p at all primes p, for a diagonalization
   <a_1, ..., a_n> (here (a, b)_p is the Hilbert symbol). The invariants of the genus are read off from the p-adic
   symbols, and a diagonal lattice with the same invariants is found by a search over the forms with small
   entries.

2. The local structure. A lattice N of the same rational space is changed at one prime p at a time: passing to a
   sublattice or to an overlattice of index p changes N tensor Z_p only. The lattices N' with N' tensor Z_q =
   N tensor Z_q for all q != p are joined to N by chains of such steps, so a search over the chains finds a lattice
   with the required p-adic symbol. Two lattices with the same p-adic symbol have the same sublattices and
   overlattices up to isomorphism over Z_p, so the search keeps one lattice for each p-adic symbol. It is
   restricted to the lattices with v_p(det) <= max(v_p(det N), v_p(det of the genus)), plus 2 for p = 2, which is
   enough:
     * p odd: all maximal integral Z_p-lattices of a quadratic space are isomorphic [O'Meara, Introduction to
       quadratic forms, 91:2], so a maximal overlattice of N contains a lattice with the required symbol, and a
       chain of sublattices of index p leads to it;
     * p = 2: the same holds for the maximal even lattices, and every lattice contains an even one with index
       at most 2 (which accounts for the 2).
   The lattices are taken in the order of increasing v_p(det), so the search first goes up to a maximal lattice.

The search of step 2 goes over all sublattices of index p of the lattices it keeps, (p^n - 1) / (p - 1) of each,
so it is meant for small ranks and small primes.

Neighbours
----------
Let p be a prime not dividing det L. Two lattices L, L' of the same rational space are p-neighbours [Kneser,
Klassenzahlen definiter quadratischer Formen, 1957] if L cap L' has index p in both. The neighbours of L in its
genus are the lattices L(v) = L_v + Z v / p, where L_v = {x in L : (x, v) = 0 mod p} and v in L, not in pL, has
(v, v) = 0 mod p^2; see neighbours(). For n >= 3, if L tensor Q_p is isotropic, the classes joined to L by chains
of p-neighbours fill the spinor genus of L, possibly together with one more spinor genus (strong approximation
for the spin group), and a genus usually consists of a single spinor genus.

Isometry of definite lattices
-----------------------------
For a positive definite lattice L, define the sublattices 0 = H_0 < H_1 < ... < H_k = L and the sets S_i:
S_{i+1} is the set of the vectors of the smallest norm among the vectors of L not in H_i, and H_{i+1} is spanned
by H_i and S_{i+1}. The union S of the sets S_i is finite, invariant under O(L), and spans L, so O(L) is the
group of the permutations of S preserving all products (u, v), and two lattices are isometric iff there is a
bijection of their sets S preserving the products. Both are found by nauty (pynauty): the complete graph on S
with the vertices colored by the norms and the edges by the products has a canonical form, which is the same for
isometric lattices only, and an automorphism group. The colors of the edges are encoded in the bits of several
layers of copies of S, as in lattice.vinberg.coxeter.

The set S is small also for a lattice with successive minima of very different sizes, such as <1, 1, 1, 1000>
(it is then {±e_i}), and it is found without listing all vectors up to the largest norm: the vectors not in the
rational span of H_i are searched for by their projections to its orthogonal complement.

The classes of a genus
----------------------
genus_classes() starts from one lattice and adds the neighbours of the lattices found, up to isometry. The result
is certified by the mass formula (Genus.mass): the sum of 1 / |O(L)| over all classes of the genus is the mass, so
the list is complete when the sum over the classes found reaches it. If the neighbours at one prime do not
reach the mass, the next primes are used.
"""
from __future__ import annotations
import heapq
from fractions import Fraction
from itertools import combinations_with_replacement, count, islice, product
from math import prod
from typing import Dict, Iterator, List, Tuple
import numpy as np
import flint as fl
from sympy.ntheory import factorint, divisors, nextprime
from sympy.functions.combinatorial.numbers import legendre_symbol
from lattice._matrix import IMat, imat, imat_diag, imat2flz
from lattice.lattice import Lattice
from lattice.genus import Genus, ComPAdic, Com2Adic, _sign2
from lattice.enumeration import FPSearch

try:
    import pynauty
except ImportError:  # the isometry test needs pynauty; the rest of the module works without it
    pynauty = None


def _valuation(a: int, p: int) -> Tuple[int, int]:
    """Returns (v, u) with a = p^v u and u not divisible by p, for a nonzero integer a."""
    v = 0
    while a % p == 0:
        a //= p
        v += 1
    return v, a


def hilbert_symbol(a: int, b: int, p: int) -> int:
    """The Hilbert symbol (a, b)_p of nonzero integers a, b at a prime p: +1 if a x^2 + b y^2 = z^2 has a nonzero
    solution over Q_p, and -1 otherwise. For a = p^α u and b = p^β v with p-adic units u, v [Serre, A Course in
    Arithmetic, Ch. III, Thm. 1]:
      (a, b)_p = (-1)^{α β (p - 1) / 2} (u / p)^β (v / p)^α                       for p odd,
      (a, b)_2 = (-1)^{ε(u) ε(v) + α ω(v) + β ω(u)}, ε(u) = (u - 1) / 2, ω(u) = (u^2 - 1) / 8."""
    if a == 0 or b == 0:
        raise ValueError("The Hilbert symbol is defined for nonzero numbers")
    al, u = _valuation(a, p)
    be, v = _valuation(b, p)
    if p == 2:
        eps_u, eps_v = (u - 1) // 2, (v - 1) // 2
        om_u, om_v = (u * u - 1) // 8, (v * v - 1) // 8
        return -1 if (eps_u * eps_v + al * om_v + be * om_u) % 2 else 1
    s = -1 if al % 2 and be % 2 and p % 4 == 3 else 1
    if be % 2:
        s *= legendre_symbol(u % p, p)
    if al % 2:
        s *= legendre_symbol(v % p, p)
    return s


def _hasse(diag: List[int], p: int) -> int:
    """The Hasse invariant prod_{i < j} (a_i, a_j)_p of the diagonal form <a_1, ..., a_n>."""
    return prod(hilbert_symbol(diag[i], diag[j], p) for i in range(len(diag)) for j in range(i + 1, len(diag)))


def _local_diagonal(p: int, sym: Dict[int, ComPAdic | Com2Adic]) -> List[int]:
    """A diagonal form over Q_p isomorphic to the forms with the p-adic symbol sym (over Z_p, when all the
    constituents are of type I). A constituent of scale q = p^e, dimension n and sign ε gives:
      * p odd: q <1, ..., 1, u>, where u = 1 for ε = 1 and u is a non-residue mod p for ε = -1;
      * p = 2, type I, oddity t: q <1, ..., 1, a, b, c> with odd a, b, c such that the sum of the entries is t
        mod 8 and (2 / abc) = ε (at most n entries differ from 1, and three of them suffice);
      * p = 2, type II: q times a sum of hyperbolic planes [[0, 1], [1, 0]], rationally <1, -1>, and for ε = -1
        of one form [[2, 1], [1, 2]], rationally <2, 6>."""
    diag = []
    for e, c in sym.items():
        q = p ** e
        if p > 2:
            u = 1 if c.sign == 1 else next(x for x in range(2, p) if legendre_symbol(x, p) == -1)
            diag += [q] * (c.dim - 1) + [q * u]
        elif c.type == 'I':
            k = min(c.dim, 3)
            units = next(u for u in product((1, 3, 5, 7), repeat=k)
                         if (sum(u) + c.dim - k - c.tr) % 8 == 0 and _sign2(prod(u)) == c.sign)
            diag += [q] * (c.dim - k) + [q * u for u in units]
        else:
            diag += [q, -q] * (c.dim // 2 - (c.sign == -1)) + ([2 * q, 6 * q] if c.sign == -1 else [])
    return diag


def _proj_points(k: int, p: int) -> Iterator[List[int]]:
    """The points of the projective space of F_p^k: the vectors whose first nonzero coordinate is 1."""
    for i in range(k):
        for tail in product(range(p), repeat=k - i - 1):
            yield [0] * i + [1] + list(tail)


def _kernel_mod(A: IMat, p: int) -> List[List[int]]:
    """A basis of the kernel of the symmetric matrix A modulo p, as vectors with entries in [0, p)."""
    n = len(A)
    M = [[int(x) % p for x in row] for row in A.tolist()]
    pivots = []
    for c in range(n):
        r = len(pivots)
        i = next((i for i in range(r, n) if M[i][c]), None)
        if i is None:
            continue
        M[r], M[i] = M[i], M[r]
        inv = pow(M[r][c], -1, p)
        M[r] = [x * inv % p for x in M[r]]
        for j in range(n):
            if j != r and M[j][c]:
                f = M[j][c]
                M[j] = [(x - f * y) % p for x, y in zip(M[j], M[r])]
        pivots.append(c)
    basis = []
    for f in [c for c in range(n) if c not in pivots]:
        v = [0] * n
        v[f] = 1
        for i, c in enumerate(pivots):
            v[c] = -M[i][f] % p
        basis.append(v)
    return basis


def sublattices(A: IMat, p: int) -> Iterator[IMat]:
    """The Gram matrices of the sublattices of index p of the lattice with Gram matrix A: the kernels
    {x : sum_j w_j x_j = 0 mod p} of the nonzero linear maps to F_p, one for each point w of the projective space.
    For w_i = 1 and w_j = 0, j < i, the kernel has the basis p e_i and e_j - w_j e_i, j != i."""
    n = len(A)
    for w in _proj_points(n, p):
        i = w.index(1)
        B = imat_diag([1] * n)
        B[i, i] = p
        for j in range(i + 1, n):
            B[j, i] = -w[j]
        yield B @ A @ B.T


def overlattices(A: IMat, p: int) -> Iterator[IMat]:
    """The Gram matrices of the integral overlattices of index p of the lattice N with Gram matrix A: the
    lattices N + Z v / p, where v runs over the points of the projective space of N / pN with (v, N) in p Z,
    i.e. v A = 0 mod p, and (v, v) = 0 mod p^2 (given the first condition, (v, v) mod p^2 is determined by v
    mod p). For v_i = 1, a basis is obtained by replacing e_i by v / p."""
    n = len(A)
    K = _kernel_mod(A, p)
    for c in _proj_points(len(K), p):
        v = [sum(x * row[j] for x, row in zip(c, K)) % p for j in range(n)]
        i = next(j for j in range(n) if v[j])
        inv = pow(v[i], -1, p)
        v = imat([x * inv % p for x in v])
        w = v @ A
        s = int(w @ v)
        if s % (p * p):
            continue
        B = A.copy()
        B[i, :] = w // p
        B[:, i] = w // p
        B[i, i] = s // (p * p)
        yield B


def change_at_prime(A: IMat, p: int, target: Dict[int, ComPAdic | Com2Adic]) -> IMat:
    """Returns the Gram matrix of a lattice with the p-adic symbol target that is obtained from the lattice with
    Gram matrix A by passing to sublattices and overlattices of index p (so it coincides with that lattice at
    all primes other than p); see the module docstring. Raises ValueError if there is no such lattice, i.e. if
    no form with the symbol target is isomorphic to A over Q_p."""
    v_target = sum(e * c.dim for e, c in target.items())
    v0, _ = _valuation(int(imat2flz(A).det()), p)
    sym = Genus.symbol(A, p, v0)
    if Genus.same_symbol(p, sym, target):
        return A
    bound = max(v0, v_target) + (2 if p == 2 else 0)
    seen = [sym]
    heap = [(v0, 0, A)]
    while heap:
        v, _, M = heapq.heappop(heap)
        steps = [(v - 2, overlattices(M, p))] + ([(v + 2, sublattices(M, p))] if v + 2 <= bound else [])
        for w, lattices in steps:
            for N in lattices:
                sym = Genus.symbol(N, p, w)
                if Genus.same_symbol(p, sym, target):
                    return N
                if not any(Genus.same_symbol(p, sym, s) for s in seen):
                    seen.append(sym)
                    heapq.heappush(heap, (w, len(seen), N))
    raise ValueError(f"There is no lattice with the given {p}-adic symbol in this rational quadratic space")


def _factorizations(m: int, k: int, lo: int = 1) -> Iterator[Tuple[int, ...]]:
    """The nondecreasing k-tuples of integers >= lo with the product m."""
    if k == 0:
        if m == 1:
            yield ()
        return
    if k == 1:
        if m >= lo:
            yield (m,)
        return
    for a in divisors(m):
        if a >= lo and a ** k <= m:
            for rest in _factorizations(m // a, k - 1, a):
                yield (a,) + rest


def _diagonal_lattices(G: Genus) -> Iterator[List[int]]:
    """The diagonal forms with the signature and the determinant of G, the negative entries first."""
    n_pos, n_neg = G.signature
    for a in divisors(abs(G.det)):
        for neg in _factorizations(a, n_neg):
            for pos in _factorizations(abs(G.det) // a, n_pos):
                yield [-x for x in neg] + list(pos)


def _rational_form(G: Genus) -> List[int]:
    """A diagonal form <a_1, ..., a_n> over Z with the signature of G, isomorphic over Q to the lattices of G:
    the first one, in the order of increasing max |a_i|, i < n, that has the Hasse invariants of G at all
    primes; a_n is the squarefree number that gives the determinant of G modulo squares."""
    n_pos, n_neg = G.signature
    d = G.det
    hasse = {p: _hasse(_local_diagonal(p, G.local_symbol(p)), p) for p in factorint(2 * abs(d))}
    # The sign of the last entry: positive unless the form is negative definite
    k_neg, k_pos, last = (n_neg, n_pos - 1, 1) if n_pos > 0 else (n_neg - 1, 0, -1)
    for bound in count(1):
        for neg in combinations_with_replacement(range(1, bound + 1), k_neg):
            for pos in combinations_with_replacement(range(1, bound + 1), k_pos):
                if k_neg + k_pos > 0 and max(neg + pos) < bound:
                    continue
                m = abs(d) * prod(neg) * prod(pos)
                diag = [-x for x in neg] + list(pos) + [last * prod(p for p, e in factorint(m).items() if e % 2)]
                if all(_hasse(diag, p) == hasse.get(p, 1) for p in factorint(2 * m)):
                    return diag
                if k_neg + k_pos == 0:
                    raise ValueError("There is no such lattice of rank 1")


def genus_representative(G: Genus, max_diagonal: int = 1000) -> Lattice:
    """Returns a lattice of the genus G (of any signature), with an LLL-reduced Gram matrix.

    First the diagonal lattices with the determinant of G are tried (at most max_diagonal of them), so that a
    genus containing a diagonal lattice is represented by one. Otherwise the lattice is constructed from a
    diagonal lattice of the same rational quadratic space by changing it at the primes dividing twice its
    determinant, one prime at a time; see the module docstring."""
    n = G.rank
    for diag in islice(_diagonal_lattices(G), max_diagonal):
        L = Lattice(n, imat_diag(diag))
        if Genus(L) == G:
            return L
    diag = _rational_form(G)
    A = imat_diag(diag)
    for p in sorted(factorint(2 * abs(prod(diag)) * abs(G.det))):
        A = change_at_prime(A, p, G.local_symbol(p))
    L = Lattice(n, A)
    L = Lattice(n, [[int(x) for x in row] for row in L.lll().tolist()])
    if Genus(L) != G:
        raise RuntimeError("The constructed lattice is not in the genus")
    return L


# ---------------------------------------------------------------------------------------------
# Neighbours
# ---------------------------------------------------------------------------------------------

def _neighbour_grams(A: IMat, p: int) -> Iterator[IMat]:
    """The Gram matrices of the p-neighbours of the lattice with Gram matrix A in its genus; see neighbours()."""
    n = len(A)
    if int(imat2flz(A).det()) % p == 0:
        raise ValueError(f"{p} divides the determinant")
    odd = any(A[i, i] % 2 for i in range(n))
    for point in _proj_points(n, p):
        v = imat(point)
        w = v @ A
        norm = int(w @ v)
        if norm % (p if p > 2 else 4):
            continue
        # L_v, the kernel of the map x -> (x, v) mod p, which is nonzero: p does not divide the determinant
        i = next(k for k in range(n) if w[k] % p)
        inv = pow(int(w[i]), -1, p)
        B = imat_diag([1] * n)
        B[i, i] = p
        for k in range(i + 1, n):
            B[k, i] = -(int(w[k]) * inv % p)
        if p > 2:
            # v + p t e_i has the norm (v, v) + 2 p t (v, e_i) mod p^2
            lifts = [v + p * (-(norm // p) * pow(2 * int(w[i]), -1, p) % p) * imat_diag([1] * n)[i]]
        else:
            lifts = [v, v + 2 * imat_diag([1] * n)[i]]
        for x in lifts:
            # A basis of L_v + Z x / p, multiplied by p
            H = fl.fmpz_mat((p * B).tolist() + [x.tolist()]).hnf()
            T = imat([[int(H[r, c]) for c in range(n)] for r in range(n)])
            N = (T @ A @ T.T) // (p * p)
            if p > 2 or any(N[k, k] % 2 for k in range(n)) == odd:
                yield N


def neighbours(L: Lattice, p: int) -> Iterator[Lattice]:
    """The p-neighbours of L in the genus of L, for a prime p not dividing det L (ValueError otherwise), with
    LLL-reduced Gram matrices. They are not reduced up to isometry: some of them can be isometric to each other
    or to L.

    For p odd, there is one neighbour L(v) = L_v + Z v / p for every isotropic line of L / pL: the line is
    spanned by v with (v, v) = 0 mod p, and v is changed by an element of pL to have (v, v) = 0 mod p^2; the
    lattice L(v) does not depend on the choices. For p = 2, the classes v of L / 2L with (v, v) = 0 mod 4 give
    two integral lattices each, L_v + Z v / 2 and L_v + Z (v / 2 + u) with (u, v) odd; those of the parity of L
    are in the genus of L (an even L has one such neighbour for every class)."""
    for N in _neighbour_grams(L.A, p):
        M = Lattice(L.rank, N)
        yield Lattice(L.rank, [[int(x) for x in row] for row in M.lll().tolist()])


# ---------------------------------------------------------------------------------------------
# Isometry of definite lattices
# ---------------------------------------------------------------------------------------------

def _search(A: np.ndarray, center: np.ndarray, bound: float, limit: int) -> np.ndarray:
    """The integer vectors x with (x + center) A (x + center)^T <= bound, as the rows of an array; ValueError if
    there are more than limit of them."""
    n = len(A)
    found = FPSearch(A, center, -1.0, bound).batch_search(limit + 1)
    if len(found) > limit:
        raise ValueError(f"More than {limit} vectors in the search for the short vectors of a lattice")
    return np.array([[int(x) for x in v] for v in found], dtype=np.int64).reshape(len(found), n)


def _in_span(H: np.ndarray, X: np.ndarray) -> np.ndarray:
    """For a matrix H in the row Hermite normal form with linearly independent rows, returns the boolean array
    telling which rows of X are in the lattice spanned by the rows of H."""
    X = X.copy()
    inside = np.ones(len(X), dtype=bool)
    for row in H:
        j = int(np.nonzero(row)[0][0])
        inside &= X[:, j] % row[j] == 0
        X -= np.outer(X[:, j] // row[j], row)
    return inside & ~X.any(axis=1)


def _essential_vectors(gram: List[List[int]], limit: int) -> List[Tuple[int, np.ndarray]]:
    """The sets S_1, S_2, ... of the module docstring for the positive definite Gram matrix gram, as the list of
    pairs (norm, the vectors as the rows of an array): S_{i+1} consists of the vectors of the smallest norm among
    the vectors not in the lattice H_i spanned by S_1, ..., S_i.

    Let K be the saturation of H_i, of rank r, and take a basis of L that extends a basis of K. A vector of L is
    x = k + c with k in K and c in the span C of the other n - r basis vectors, and
        (x, x) = |k + pr(c)|^2 + |c - pr(c)|^2,
    where pr is the orthogonal projection to K tensor Q. The norm u of a basis vector not in H_i is an upper
    bound for the smallest norm. The vectors of norm at most u not in H_i are the vectors k in K, not in H_i,
    with |k|^2 <= u (if H_i != K), and the vectors with c != 0: the c with |c - pr(c)|^2 <= u, in the lattice
    of rank n - r with the Gram matrix of the projections, and for each of them the k with |k + pr(c)|^2 <=
    u - |c - pr(c)|^2. The searches are in floating point, with the bounds slightly enlarged, and the norms are
    then computed exactly."""
    n = len(gram)
    G = np.array(gram, dtype=np.int64)
    H = np.zeros((0, n), dtype=np.int64)  # the Hermite normal form of the vectors found
    levels = []
    while len(H) < n or abs(round(np.prod(np.diag(H).astype(float)))) != 1:
        r = len(H)
        if r == 0:
            u = int(G.diagonal().min())
            X = _search(G.astype(float), np.zeros(n), u + 0.5, limit)
            X = X[X.any(axis=1)]
        else:
            # A basis of Z^n whose first r vectors span the saturation K of H (as in Lattice.saturate)
            _, T = fl.fmpz_mat(H.tolist()).transpose().hnf(transform=True)
            U = np.array(T.inv().numer_denom()[0].transpose().tolist(), dtype=object).astype(np.int64)
            GK, T = fl.fmpz_mat((U[:r] @ G @ U[:r].T).tolist()).lll(rep='gram', transform=True)
            UK = np.array(T.tolist(), dtype=object).astype(np.int64) @ U[:r]
            GK = np.array(GK.tolist(), dtype=object).astype(np.int64)
            UC = U[r:]
            outside = UK[~_in_span(H, UK)]
            bounds = [int(v @ G @ v) for v in outside]
            if r < n:
                # pr(c) = P k in the basis of K; the basis of C is reduced modulo K
                P = np.linalg.solve(GK.astype(float), (UC @ G @ UK.T).astype(float).T).T
                UC = UC - np.rint(P).astype(np.int64) @ UK
                P = P - np.rint(P)
                bounds += [int(v @ G @ v) for v in UC]
            u = min(bounds)
            eps = 1e-6 * (1 + u)
            parts = []
            if len(outside):
                X = _search(GK.astype(float), np.zeros(r), u + eps, limit) @ UK
                parts.append(X[~_in_span(H, X)])
            if r < n:
                GC = (UC @ G @ UC.T).astype(float) - P @ GK.astype(float) @ P.T
                for c in _search(GC, np.zeros(n - r), u + eps, limit):
                    if c.any():
                        rest = u - float(c @ GC @ c) + 2 * eps
                        parts.append(_search(GK.astype(float), c @ P, rest, limit) @ UK + c @ UC)
            X = np.concatenate(parts)
        norms = np.einsum('ij,jk,ik->i', X, G, X)
        b = int(norms.min())
        X = X[norms == b]
        levels.append((b, X))
        if sum(len(v) for _, v in levels) > limit:
            raise ValueError(f"More than {limit} vectors in the canonical form of a lattice")
        hnf = fl.fmpz_mat(H.tolist() + X.tolist()).hnf()
        H = np.array(hnf.tolist(), dtype=object).astype(np.int64)[:hnf.rank()]
    return levels


class _CanonicalForm:
    """The canonical form of the positive definite lattice with Gram matrix A (see the module docstring):
    gram is an LLL-reduced Gram matrix (a list of lists of ints), vectors the set S in its basis (a numpy
    array, a vector per row), key a hashable object that is the same for isometric lattices only, and
    aut_order() the order of O(L). Raises ValueError if a search for the short vectors gives more than
    max_vectors vectors."""

    def __init__(self, A: IMat, max_vectors: int = 100000):
        if pynauty is None:
            raise ImportError("The isometry test needs pynauty (pip install pynauty, or lattice[symmetry])")
        n = len(A)
        M = imat2flz(A).lll(rep='gram')
        self.gram = [[int(x) for x in row] for row in M.tolist()]
        levels = _essential_vectors(self.gram, max_vectors)
        G = np.array(self.gram, dtype=np.int64)
        self.vectors = np.concatenate([X for _, X in levels])
        norms = np.concatenate([np.full(len(X), b, dtype=np.int64) for b, X in levels])
        N = len(self.vectors)
        P = self.vectors @ G @ self.vectors.T
        np.fill_diagonal(P, 0)
        values = sorted(set(P.flatten().tolist()) - {0})
        code = np.where(P != 0, np.searchsorted(np.array(values, dtype=np.int64), P) + 1, 0)
        layers = max(1, len(values).bit_length())
        adj = {}
        for layer in range(layers):
            bit = (code >> layer) & 1
            for i in range(N):
                adj[i + layer * N] = (np.nonzero(bit[i])[0] + layer * N).tolist() + \
                    ([i + (layer + 1) * N] if layer + 1 < layers else [])
        cells = [set((np.nonzero(norms == b)[0] + layer * N).tolist()) for layer in range(layers) for b, _ in levels]
        self._size = N
        self._graph = pynauty.Graph(layers * N, directed=False, adjacency_dict=adj, vertex_coloring=cells)
        self.key = (n, tuple(values), tuple((b, len(X)) for b, X in levels), pynauty.certificate(self._graph))
        self._order = None

    def aut_order(self) -> int:
        if self._order is None:
            gens, size1, size2, _, _ = pynauty.autgrp(self._graph)
            if size2 == 0:
                # nauty keeps the order as a float, which is an exact integer below 10^10
                self._order = int(round(size1))
            else:
                from sympy.combinatorics import Permutation, PermutationGroup
                self._order = int(PermutationGroup([Permutation(list(g[:self._size])) for g in gens]).order())
        return self._order


def _positive_gram(L: Lattice) -> Tuple[IMat, int]:
    """Returns (A, 1) for a positive definite lattice and (-A, -1) for a negative definite one, where A is the
    Gram matrix; raises ValueError for an indefinite lattice."""
    if L.signature == (L.rank, 0):
        return L.A, 1
    if L.signature == (0, L.rank):
        return -L.A, -1
    raise ValueError("The lattice is not definite")


def is_isometric(L: Lattice, M: Lattice) -> bool:
    """Checks whether two definite lattices are isometric (ValueError for indefinite lattices)."""
    (A, s), (B, t) = _positive_gram(L), _positive_gram(M)
    if L.rank != M.rank or s != t or L.disc != M.disc:
        return False
    return _CanonicalForm(A).key == _CanonicalForm(B).key


def aut_order(L: Lattice) -> int:
    """The order of the group O(L) of isometries of a definite lattice L (ValueError for an indefinite one)."""
    return _CanonicalForm(_positive_gram(L)[0]).aut_order()


# ---------------------------------------------------------------------------------------------
# The classes of a genus
# ---------------------------------------------------------------------------------------------

def genus_classes(G: Genus | Lattice, p: int = None, check_mass: bool = True, max_primes: int = 10) -> List[Lattice]:
    """Returns representatives of the isometry classes of the lattices of a genus of definite lattices, one for
    each class, with LLL-reduced Gram matrices, in the order they are found. G is the genus, or a lattice of
    the genus, which is then the first one of the list (LLL-reduced).

    The classes are found from one lattice by passing to the neighbours; see the module docstring. With
    check_mass (the default), the search stops when the sum of 1 / |O(L)| over the classes found is the mass
    of the genus, which certifies that the list is complete. It uses the p-neighbours for the primes p not
    dividing the determinant in increasing order (p odd for the ranks up to 4, where the lattices can be
    anisotropic at 2), at most max_primes of them, each time until no new classes appear; RuntimeError if the
    mass is not reached. With p given, only the p-neighbours are used. Without check_mass, the result is the
    set of classes joined to the first lattice by the neighbours at one prime, which is not certified to be
    the whole genus.

    Raises ValueError for an indefinite genus."""
    L = G if isinstance(G, Lattice) else genus_representative(G)
    G = Genus(L) if isinstance(G, Lattice) else G
    A, sign = _positive_gram(L)
    n = L.rank
    first = _CanonicalForm(A)
    classes = {first.key: first}
    if n == 1:
        return [Lattice(1, [[sign * first.gram[0][0]]])]
    mass = G.mass() if check_mass else None
    found = Fraction(1, first.aut_order()) if check_mass else None
    if p is not None:
        primes = [p]
    else:
        primes, q = [], (2 if n <= 4 else 1)
        while len(primes) < (max_primes if check_mass else 1):
            q = nextprime(q)
            if L.disc % q:
                primes.append(q)
    for q in primes:
        if check_mass and found == mass:
            break
        queue = list(classes.values())
        while queue and not (check_mass and found == mass):
            form = queue.pop(0)
            for N in _neighbour_grams(imat(form.gram), q):
                new = _CanonicalForm(N)
                if new.key in classes:
                    continue
                classes[new.key] = new
                queue.append(new)
                if check_mass:
                    found += Fraction(1, new.aut_order())
                    if found >= mass:
                        break
    if check_mass and found != mass:
        raise RuntimeError(f"Found {len(classes)} classes of mass {found}, but the mass of the genus is {mass}")
    return [Lattice(n, [[sign * x for x in row] for row in form.gram]) for form in classes.values()]
