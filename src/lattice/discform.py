"""The discriminant form of a lattice, its isotropic subgroups and integral (or even) overlattices."""
from __future__ import annotations
import math
from typing import Iterator, List, Set, Tuple
import flint as fl
import numpy as np
from lattice._matrix import IMat, imat, imat_zero, imat2flz, flz2imat
from lattice.lattice import Lattice


class DiscForm:
    """The discriminant group A_L = L^∨/L of a lattice L with the bilinear form
    b: A_L x A_L -> Q/Z induced by the form of L, and for an even lattice also the quadratic
    form q: A_L -> Q/2Z, q(u) = (u, u) mod 2Z.

    Let P * A * R = D be the Smith normal form of the Gram matrix A (P, R in GL(n, Z),
    D = diag(d_1, ..., d_n) with d_1 | ... | d_n), and let f_1, ..., f_n be the basis of L
    given by the columns of R. The vectors v_i = f_i / d_i form a basis of L^∨, since
    A^{-1} = R D^{-1} P and the columns of A^{-1} span L^∨. Thus L is spanned by the d_i v_i,
    and A_L = ⊕ Z/d_i with generators v_i. Elements of A_L are written as coordinate
    vectors in the generators v_i with d_i > 1.

    Isotropy is taken with respect to one of two forms, chosen by the argument form of
    list_iso, iter_max_isospaces, list_max_isospaces and overlattice:
      - form="b" (the default): u is isotropic if b(u, u) = 0 in Q/Z; the isotropic subgroups
        H correspond to the integral (but not necessarily even) overlattices of L, via
        H -> the preimage of H in L^∨;
      - form="q" (even lattices only): u is isotropic if q(u) = 0 in Q/2Z; the isotropic
        subgroups correspond to the even overlattices (Nikulin, Prop. 1.4.1).
    The maximal subgroups differ: an even overlattice may be contained in a larger odd one, so
    that its subgroup is maximal for q but not for b (e.g. D_4 = A_1^4 + <(1, 1, 1, 1)> in Z^4);
    the even overlattices are found with form="q", not by filtering those of form="b".

    Attributes:
        rank: the rank n of L.
        A: the Gram matrix of L^∨ in the basis v_1, ..., v_n, as a flint.fmpq_mat.
        dual: the vectors v_1, ..., v_n in the standard basis e_1, ..., e_n of L (rows), as a flint.fmpq_mat.
        embedding: the embedding L -> L^∨: the coordinates of e_1, ..., e_n in the basis v_1, ..., v_n
            (rows: e_j = sum_i embedding[j, i] v_i, i.e. embedding = (D R^{-1})^T), as an IMat.
        D: the diagonal matrix of the Smith normal form, as an IMat.
        ord: the orders d_i > 1 of the nontrivial generators of A_L.
        Ared: the matrix of b on the nontrivial generators, with entries reduced to [0, 1).
        Aq: for an even lattice, the matrix of q on the nontrivial generators: q(g_i) reduced to
            [0, 2) on the diagonal, b(g_i, g_j) reduced to [0, 1) off it, so that
            q(u) = u Aq u^T mod 2 (the off-diagonal entries enter twice); None for an odd lattice.
        iso, iso_q: the lists of the nonzero isotropic elements for b and for q, filled by
            list_iso(form="b") and list_iso(form="q"), or None.
        even: True if L is even.
    """

    def __init__(self, L: Lattice):
        L._compute_snf()
        R, D = L._snf_R, L._snf_D
        # The columns of Dual are the vectors v_i = R e_i / d_i
        Dual = fl.fmpq_mat(R) * fl.fmpq_mat(D).inv()
        self.A = Dual.transpose() * L.A_fl * Dual
        self.D = flz2imat(D)
        self.dual = Dual.transpose()
        # e_j = sum_i (D R^{-1})_{ij} v_i, since the matrix with the columns v_i is R D^{-1}
        E, _ = (fl.fmpq_mat(D) * fl.fmpq_mat(R).inv()).numer_denom()
        self.embedding = flz2imat(E.transpose())
        self.rank = L.rank
        self.even = not L.parity
        self._init_A_red()
        self.iso = None
        self.iso_q = None

    def _init_A_red(self) -> None:
        """Computes the orders of the nontrivial generators and the reduced form Ared on them."""
        # The invariant factors are increasing, so the trivial ones (d_i = 1) come first
        i0 = min([self.rank] + [i for i in range(self.rank) if self.D[i, i] > 1])
        self.ord = [int(self.D[i, i]) for i in range(i0, self.rank)]

        def reduce(x, mod=1):
            return fl.fmpq(x.numer() % (mod * x.denom()), x.denom())
        rows = self.A.tolist()[i0:]
        self.Ared = fl.fmpq_mat([[reduce(x) for x in l[i0:]] for l in rows])
        self.Aq = fl.fmpq_mat([[reduce(x, 2 if i == j else 1) for j, x in enumerate(l[i0:])]
                               for i, l in enumerate(rows)]) if self.even else None

    def _check_form(self, form: str) -> None:
        if form not in ("b", "q"):
            raise ValueError(f"form must be 'b' or 'q', not {form!r}")
        if form == "q" and not self.even:
            raise ValueError("The quadratic form q (mod 2Z) is only defined for an even lattice")

    def _integral_form(self, form: str = "b") -> Tuple[int, int, np.ndarray]:
        """(N, M, B): the common denominator N of the entries of Ared (or Aq), the modulus M of the isotropy test
        (N for b, 2N for q), and the integer matrix B = N Ared (or N Aq), so that b(u, v) = u B v^T / N mod 1, and
        b(u, u) = u B u^T / N mod 1 or q(u) = u B u^T / N mod 2, i.e. u is isotropic iff u B u^T = 0 mod M (int64
        if the products fit, else Python ints)."""
        self._check_form(form)
        F = self.Aq if form == "q" else self.Ared
        N = math.lcm(1, *[int(x.denom()) for x in F.entries()])
        m = len(self.ord)
        dtype = np.int64 if 2 * m * N * max(self.ord + [1]) < 2 ** 62 else object
        B = np.array([[int(F[i, j] * N) for j in range(m)] for i in range(m)], dtype=dtype).reshape(m, m)
        return N, (2 * N if form == "q" else N), B

    def b(self, u, v) -> fl.fmpq:
        """b(u, v) in [0, 1), for elements u, v of A_L given by their coordinates in the nontrivial generators."""
        x = (fl.fmpq_mat([list(u)]) * self.Ared * fl.fmpq_mat([list(v)]).transpose())[0, 0]
        return fl.fmpq(x.numer() % x.denom(), x.denom())

    def q(self, u) -> fl.fmpq:
        """q(u) in [0, 2), for an element u of A_L given by its coordinates in the nontrivial generators (even
        lattices only)."""
        self._check_form("q")
        x = (fl.fmpq_mat([list(u)]) * self.Aq * fl.fmpq_mat([list(u)]).transpose())[0, 0]
        return fl.fmpq(x.numer() % (2 * x.denom()), x.denom())

    def _iso(self, form: str) -> List[List[int]]:
        cached = self.iso_q if form == "q" else self.iso
        return cached if cached is not None else self.list_iso(form)

    def list_iso(self, form: str = "b") -> List[List[int]]:
        """Lists the nonzero isotropic elements u of A_L, i.e. those with b(u, u) = 0 in Q/Z
        (form="b") or q(u) = 0 in Q/2Z (form="q", even lattices), as coordinate vectors with
        0 <= u_i < d_i, in lexicographic order. The result is cached in self.iso (self.iso_q).
        The search runs over the whole group (vectorized), so it is only practical for groups of
        moderate size."""
        self._check_form(form)
        m = len(self.ord)
        if m == 0:
            iso = []
        else:
            N, M, B = self._integral_form(form)
            # All the elements, in lexicographic order (the first coordinate varies slowest)
            U = np.indices(self.ord).reshape(m, -1).T.astype(B.dtype)
            # u B u^T mod M: N b(u, u) mod N, or N q(u) mod 2N, as the off-diagonal terms appear twice
            isotropic = (((U @ B) % M) * U).sum(axis=1) % M == 0
            isotropic[0] = False
            iso = [[int(x) for x in u] for u in U[isotropic]]
        if form == "q":
            self.iso_q = iso
        else:
            self.iso = iso
        return iso

    def list_max_isospaces(self, form: str = "b") -> List[Set[int]]:
        """Lists the maximal isotropic subgroups H of A_L (for b, or for q with form="q"),
        sorted. Each subgroup is returned as the set of indices in self.iso (self.iso_q) of its
        nonzero elements. If A_L has no nonzero isotropic elements (so that L has no proper
        integral, or even, overlattices), returns []. See iter_max_isospaces for the search, and
        to get the subgroups as they are found."""
        return sorted(self.iter_max_isospaces(form), key=sorted)

    def iter_max_isospaces(self, form: str = "b") -> Iterator[Set[int]]:
        """Yields the maximal isotropic subgroups H of A_L (for b, or for q with form="q") one
        by one, as they are found (in the order of the search, not sorted), each as the set of
        indices in self.iso (self.iso_q) of its nonzero elements. Nothing is yielded if A_L has
        no nonzero isotropic elements.

        The candidates at an isotropic subgroup H are the isotropic v orthogonal to H
        (b(v, H) = 0 in Q/Z) and not in H; then <H, v> is isotropic (q(h + k v) = q(h) +
        k^2 q(v) + 2 k b(h, v), and the same for b), and H is maximal iff
        there are none. A maximal M containing H consists of H and candidates, so the
        candidates orthogonal to all the candidates (forced) are in M, else M could be
        extended by them. The search, from H = 0, adds the forced candidates, then branches
        on candidates v: the branch of v excludes the candidates branched on before it (as in
        the Bron-Kerbosch algorithm for maximal cliques), and is cut if <H, v> or the forced
        candidates contain an excluded one (the candidates w with <H, w> = <H, x> for an
        excluded x are skipped at once). With a pivot p among the candidates, M contains p or a
        candidate not orthogonal to p (else M + p would be isotropic), so only these are
        branched on. Every maximal subgroup is found exactly once: in the branch of the first
        of them it contains."""
        self._check_form(form)
        iso_list = self._iso(form)
        d = len(iso_list)
        if d == 0:
            return
        N, _, B = self._integral_form(form)
        m = len(self.ord)
        ords = np.array(self.ord, dtype=B.dtype)
        strides = np.array([math.prod(self.ord[i + 1:]) for i in range(m)], dtype=B.dtype)
        iso = np.array(iso_list, dtype=B.dtype).reshape(d, m)
        codes = (iso @ strides).astype(np.int64)
        index = np.full(math.prod(self.ord), -1, dtype=np.int64)       # code -> index in self.iso
        index[codes] = np.arange(d)
        G = (iso @ B) % N                       # b(u, w) = G[u] w^T / N mod 1

        def extend(H, in_H, i):
            """<H, v> for v = iso_list[i]: the union of the cosets H + k v, k < o the order of v modulo H; also
            the indices in self.iso of its elements outside H, and of the generators of <H, v> modulo H (the cosets
            with gcd(k, o) = 1)."""
            v = iso[i]
            cosets, w = [H], v % ords
            while not in_H[int(w @ strides)]:
                cosets.append((H + w) % ords)
                w = (w + v) % ords
            H2 = np.concatenate(cosets)
            o = len(cosets)
            gens = np.concatenate([cosets[k] for k in range(1, o) if math.gcd(k, o) == 1])
            return H2, index[(H2[len(H):] @ strides).astype(np.int64)], index[(gens @ strides).astype(np.int64)]

        def search(H, in_H, orth, excluded):
            # in_H: the mask of the elements of H (by code); orth: of the isotropic elements orthogonal to H
            while True:
                C = np.flatnonzero(orth & ~in_H[codes])
                if not len(C):
                    yield {int(i) for i in index[(H @ strides).astype(np.int64)] if i >= 0}
                    return
                O = (G[C] @ iso[C].T) % N == 0      # orthogonality among the candidates
                forced = C[O.all(axis=1)]
                if not len(forced):
                    break
                if excluded[forced].any():
                    return                          # no maximal subgroup avoids them
                for i in forced:
                    if not in_H[codes[i]]:
                        H, new, _ = extend(H, in_H, i)
                        in_H[codes[new]] = True
                        orth = orth & ((G @ iso[i]) % N == 0)
            # The pivot p: a maximal M contains p or a candidate not orthogonal to p (else M + p is isotropic), so
            # only these are branched on; p minimizes their number (p excluded: only the latter)
            free = ~excluded[C]
            counts = (~O & free).sum(axis=1) + free
            p = int(np.argmin(counts))
            branch = C[(~O[p] | (np.arange(len(C)) == p)) & free]
            excluded = excluded.copy()
            # dead: the candidates w with <H, w> = <H, x> for an excluded x (so <H, w> contains x)
            dead = excluded.copy()
            for x in C[excluded[C]]:
                dead[extend(H, in_H, x)[2]] = True
            for i in branch:
                if not dead[i]:
                    H2, new, gens = extend(H, in_H, i)
                    if not excluded[new].any():
                        in_H2 = in_H.copy()
                        in_H2[codes[new]] = True
                        yield from search(H2, in_H2, orth & ((G @ iso[i]) % N == 0), excluded)
                    excluded[i] = True
                    dead[gens] = True

        in_H = np.zeros(len(index), dtype=bool)
        in_H[0] = True
        yield from search(np.zeros((1, m), dtype=B.dtype), in_H, np.ones(d, dtype=bool), np.zeros(d, dtype=bool))

    def automorphisms(self, max_nodes: int = 10 ** 6) -> List[IMat]:
        """The orthogonal group O(A_L) of the discriminant form: the automorphisms of the group A_L preserving the
        quadratic form q(u) = (u, u) mod 2Z if L is even, and the bilinear form b (with b(u, u) = (u, u) mod Z) if L
        is odd. Each is returned as the m x m integer matrix U whose rows are the images of the generators g_1, ...,
        g_m of A_L (in the coordinates of the generators), so that it maps u to u U (mod the orders d_i); the
        identity is included, and for m = 0 the result is [the 0 x 0 matrix].

        The images of the generators are chosen one at a time (backtracking): the image of g_j has order dividing
        d_j, the same value of q (or b(u, u)) as g_j, and the same products b with the images of g_1, ..., g_(j-1);
        such a map is a homomorphism preserving the form, and it is kept if it is bijective. The search runs over
        the whole group, so it is only practical for small groups; it stops with RuntimeError after max_nodes
        partial maps."""
        m = len(self.ord)
        if m == 0:
            return [imat_zero(0, 0)]
        i0 = self.rank - m
        Q = fl.fmpq_mat([[self.A[i0 + i, i0 + j] for j in range(m)] for i in range(m)])
        N = math.lcm(1, *[int(x.denom()) for x in Q.entries()])
        B = np.array([[int(Q[i, j] * N) for j in range(m)] for i in range(m)], dtype=object)
        ords = np.array(self.ord, dtype=object)
        # All the elements, and their values: q(u) = u B u^T / N mod 2 (mod 1 for an odd lattice), b(u, v) mod 1
        U = np.indices(self.ord).reshape(m, -1).T.astype(object)
        mod_q = 2 * N if self.even else N
        q_values = ((U @ B) * U).sum(axis=1) % mod_q
        UB = U @ B
        g_q = [int(B[j, j]) % mod_q for j in range(m)]
        candidates = [np.flatnonzero(((U * self.ord[j]) % ords == 0).all(axis=1) & (q_values == g_q[j]))
                      for j in range(m)]
        result, nodes = [], 0

        def extend(images):
            nonlocal nodes
            nodes += 1
            if nodes > max_nodes:
                raise RuntimeError(f"The search for the automorphisms of the discriminant form exceeds {max_nodes} "
                                   f"partial maps")
            j = len(images)
            if j == m:
                M = U[images]
                image = (U @ M) % ords
                if len({tuple(r) for r in image.tolist()}) == len(U):        # bijective
                    result.append(imat([[int(x) for x in r] for r in M.tolist()]))
                return
            for c in candidates[j]:
                if all((UB[c] @ U[images[i]]) % N == B[j, i] % N for i in range(j)):
                    extend(images + [c])
        extend([])
        return result

    def overlattice(self, iso_gens: List[int] | Set[int], embedding: bool = False,
                    form: str = "b") -> Lattice | Tuple[Lattice, IMat]:
        """Returns the overlattice M of L generated by L and the isotropic elements with the
        given indices in self.iso (self.iso_q with form="q"; M is then even), as a lattice in a
        new basis. With embedding=True, returns the pair (M, E), where the rows of E are the
        coordinates of the standard basis vectors e_1, ..., e_n of L in the basis of M (so that
        E A_M E^T = A_L). Raises ValueError if these elements are not pairwise orthogonal, i.e.
        the overlattice is not integral."""
        self._check_form(form)
        iso_list = self._iso(form)
        # The generators in the coordinates of the basis v_i of L^∨: the elements of A_L,
        # padded by zeros for the trivial generators, and the basis d_i v_i of L
        n0 = self.rank - len(self.ord)
        gens = [[0] * n0 + iso_list[i] for i in sorted(iso_gens)] + self.D.tolist()
        basis = imat2flz(Lattice.image(imat(gens)))
        A, denom = (basis * self.A * basis.transpose()).numer_denom()
        if denom != 1:
            raise ValueError("The isotropic elements must be pairwise orthogonal.")
        M = Lattice(self.rank, A.tolist())
        if not embedding:
            return M
        # The coordinates X of e_j in the basis of M: X basis = embedding, integral since L is in M
        X, denom = (fl.fmpq_mat(imat2flz(self.embedding)) * fl.fmpq_mat(basis).inv()).numer_denom()
        assert denom == 1
        return M, flz2imat(X)
