#!/usr/bin/env python3

"""The hyperkähler manifold X of OG10 type with NS(X) = R = D_20(-1) + U (see docs/Bibliography/OG10/description.md).

Notation: L = U^3 + E_8(-1)^2 + A_2(-1) is the second cohomology of OG10 with the BBF form, R = D_20(-1) + U the
reflective lattice of rank 22, T = A_2(2) its orthogonal complement in L (embeddings.py), C the fundamental chamber
of the reflection group W of R with its 210 walls, and Sym(C) the group of its symmetries, O^+(R) = W x| Sym(C)
(the certificate of reflective_tests.CertBorcherds22).

The facts used (Mongardi-Onorati = [MO], Markman's survey = [M], Vinberg, The two most algebraic K3 surfaces = [V]):
  - Mon^2(X) = O^+(L) (Onorati; [MO], Thm. 1.7);
  - the MBM classes (wall divisors) of X are the primitive D in NS(X) with (D^2, div_L(D)) = (-2, 1), (-4, 1),
    (-6, 3), (-24, 3); the first and the third kinds are divisorial ([MO], Prop. 3.1 and 5.4);
  - a Hodge isometry in Mon^2 is induced by a birational map iff it preserves the fundamental exceptional chamber
    (the chamber of the divisorial classes), and by an automorphism iff it preserves the Kähler cone ([M], Thm. 1.3
    and 6.18); the Kähler cone is a chamber of the hyperplanes orthogonal to the MBM classes.
T has rank 2, so the Hodge isometries of T are the rotations SO(T) = mu_6, which act on the symplectic form sigma by
a character, and the Hodge isometries of L in Mon^2 are the pairs (g, h), g in O^+(R), h in SO(T), preserving
L (i.e. the glue subgroup L / (R + T) of A_R + A_T).

Steps (the numbers of the implementation outline):
  0  setup(): the chamber C from the certificate, the overlattice L of R + T;
  1  hodge_monodromy(): O(T), the actions on A_R and on A_T, the pairs (g, h) extending to L, the subgroups of
     Sym(C) of the elements acting on A_R by even permutations (Gamma_C) and trivially (the symplectic ones);
  2  mbm_orbits(): the MBM classes of NS(X) are the vectors of R of square -2 and -4; their orbits;
  5  automorphisms(): the conjugacy classes of Sym(C) and their fixed subspaces; Aut of every birational model;
  6  birational(): the configuration of the walls, the stabilizer W_4 x| Sym(C) of the fundamental exceptional
     chamber, and Bir(X);
  7  cusps(): the cusps of C, the lattices e^perp / e, the orbits of the isotropic classes under Bir(X);
  4, 7  chamber_d20(): the arrangement of the MBM hyperplanes at the cusp of type D_20 and a chamber K with this
     cusp (a Kähler cone), traced by lattice.vinberg.arrangement: K is a simplex with one cusp.
Two further questions:
  8  models(): the number of the birational models of X up to isomorphism: bounds from the chambers at the centre
     of C, with the exact Whitney numbers w_2, w_3 of their arrangement;
  9  known_constructions(): no birational model of X is a moduli space of sheaves on a K3 surface or the
     intermediate Jacobian fibration of a smooth cubic fourfold ([LSV] = Laza-Saccà-Voisin, [B] = Bottini); the
     cubic fourfolds with ADE singularities whose periods the cusps give.
The chambers at all the cusps:
  10 fibrations(): any two cusps of C are separated by an MBM hyperplane, so a Kähler-type chamber has at most one
     cusp: every birational model of X has at most one Lagrangian fibration;
  11 cusp_chambers(): for a cusp e of each of the 18 classes, a Kähler-type chamber K_e with this cusp, a simplex
     with 22 facets; an estimate of the number of the chambers at the cusp.
The centre of C:
  12 centre_lattice(): the lattice c^perp in R of the centre c of C is the orthogonal complement in the Leech
     lattice of a sublattice of rank 3 fixed by L_3(4).2; its isometry group is Sym(C) x {+-1}.
Run from any directory; the results are printed and saved to output/OG10/og10.json. Options: --trace: the chambers
of step 11 are also traced by lattice.vinberg.arrangement (about half a minute for each of them); --ordered:
step 10 tests all the ordered pairs (a representative, a cusp).
"""

import collections
import json
import math
import os
import sys
import time
from fractions import Fraction
from itertools import product

import flint as fl
import numpy as np

from lattice import (A_lat, D_lat, E_lat, U_lat, DiscForm, FPSearch, Genus, Lattice, imat, simple_roots)
from lattice.vinberg.coxeter import WallDiagram
from lattice.vinberg.arrangement import Arrangement, ArrangementChamber, local_cone, whitney_samples
from lattice.vinberg.edges import edge_crossing_vectors, lll_negative_definite

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from embeddings import OG10_lat, disc_element, disc_coordinates  # noqa: E402

CERT = os.path.join(HERE, "..", "output", "Reflective", "D20U_cert.json")
OUT = os.path.join(HERE, "..", "output", "OG10")

CHECKS = []


def check(name: str, ok: bool) -> bool:
    """Prints and records the result of a verification."""
    CHECKS.append((name, bool(ok)))
    print(f"    [{'ok' if ok else 'FAILED'}] {name}")
    return bool(ok)


def I64(M) -> np.ndarray:
    return np.array(M, dtype=np.int64)


# --- Permutations of a small set (the images in O(A_R) = S_3) ---

def p_mul(a, b):
    """First a, then b (the elements act on the right, as the matrices act on row vectors)."""
    return tuple(b[i] for i in a)


def p_inv(a):
    r = [0] * len(a)
    for i, x in enumerate(a):
        r[x] = i
    return tuple(r)


def p_sign(a) -> int:
    return (-1) ** sum(1 for i in range(len(a)) for j in range(i) if a[j] > a[i])


def p_closure(gens, n):
    """The subgroup of S_n generated by gens, as a sorted list of tuples."""
    one = tuple(range(n))
    seen, queue = {one}, [one]
    while queue:
        x = queue.pop()
        for g in gens:
            y = p_mul(x, g)
            if y not in seen:
                seen.add(y)
                queue.append(y)
    return sorted(seen)


def s3_name(group) -> str:
    """The name of a subgroup of S_3."""
    return {1: "1", 2: "Z/2 (odd)", 3: "A_3", 6: "S_3"}[len(group)]


# --- Elements of Sym(C): the permutation of the walls, the matrix (on row vectors) and the image in O(A_R) ---

class Elt:
    __slots__ = ("perm", "mat", "img")

    def __init__(self, perm, mat, img):
        self.perm, self.mat, self.img = tuple(perm), mat, tuple(img)

    def __mul__(self, other: "Elt") -> "Elt":
        """First self, then other."""
        return Elt(p_mul(self.perm, other.perm), self.mat @ other.mat, p_mul(self.img, other.img))

    def inv(self) -> "Elt":
        M, d = fl.fmpz_mat(self.mat.tolist()).inv().numer_denom()
        assert d == 1
        return Elt(p_inv(self.perm), I64(M.tolist()), p_inv(self.img))


def kernel_generators(gens, key):
    """Schreier generators of the subgroup {g : key(g.img) = key(1)} of the group generated by gens (key is constant
    on the cosets of the subgroup), without repetitions, and the index of the subgroup."""
    one = Elt(range(len(gens[0].perm)), np.eye(gens[0].mat.shape[0], dtype=np.int64), range(len(gens[0].img)))
    transversal = {key(one.img): one}
    queue = [one]
    while queue:
        t = queue.pop()
        for s in gens:
            u = t * s
            if key(u.img) not in transversal:
                transversal[key(u.img)] = u
                queue.append(u)
    result = {}
    for t in transversal.values():
        for s in gens:
            u = t * s
            g = u * transversal[key(u.img)].inv()
            if g.perm != one.perm:
                result.setdefault(g.perm, g)
    return list(result.values()), len(transversal)


def group_order(perms) -> int:
    from sympy.combinatorics import Permutation, PermutationGroup
    return int(PermutationGroup([Permutation(list(p)) for p in perms]).order())


def perm_orbits(k: int, perms):
    """The orbits on range(k) of the group generated by the permutations."""
    parent = list(range(k))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for p in perms:
        for i in range(k):
            a, b = find(i), find(p[i])
            if a != b:
                parent[max(a, b)] = min(a, b)
    orbits = collections.defaultdict(list)
    for i in range(k):
        orbits[find(i)].append(i)
    return sorted(orbits.values())


def orbit_stabilizer(v, gens, n_img: int = 3):
    """The orbit of the vector v under the group generated by gens (acting on row vectors), and the image in S_3
    of the stabilizer of v: the images of the Schreier generators t_p s t_q^(-1) of the stabilizer (p in the orbit,
    s a generator, q = p s, t_p the element of the transversal) generate it.
    Returns (the size of the orbit, the image of the stabilizer as a list of permutations)."""
    v = tuple(int(x) for x in v)
    img = {v: tuple(range(n_img))}
    frontier, stab = [v], set()
    while frontier:
        V = I64(frontier)
        new = []
        for g in gens:
            for p, q in zip(frontier, (V @ g.mat).tolist()):
                q = tuple(q)
                x = p_mul(img[p], g.img)
                if q not in img:
                    img[q] = x
                    new.append(q)
                else:
                    stab.add(p_mul(x, p_inv(img[q])))
        frontier = new
    return len(img), p_closure(stab, n_img)


# --- Discriminant groups ---

def cls(x) -> tuple:
    """The class of a rational vector modulo the integer ones."""
    return tuple(fl.fmpq(int(y.p) % int(y.q), int(y.q)) for y in x)


def nonzero_classes(L: Lattice):
    """The nonzero elements of L^∨ / L as rational vectors modulo Z^n (for small groups), sorted."""
    Ainv = L.A_fl.inv()
    n = L.rank
    gens = {cls([Ainv[i, j] for j in range(n)]) for i in range(n)}
    zero = cls([fl.fmpq(0)] * n)
    seen, queue = {zero}, [zero]
    while queue:
        x = queue.pop()
        for g in gens:
            y = cls([a + b for a, b in zip(x, g)])
            if y not in seen:
                seen.add(y)
                queue.append(y)
    seen.discard(zero)
    return sorted(seen)


def class_action(classes, M) -> tuple:
    """The permutation of the classes induced by the matrix M acting on row vectors."""
    Mq = fl.fmpq_mat(fl.fmpz_mat(I64(M).tolist()))
    return tuple(classes.index(cls((fl.fmpq_mat([list(c)]) * Mq).entries())) for c in classes)


def reflection(L: Lattice, r) -> np.ndarray:
    """The matrix (on row vectors) of the reflection in the root r: v -> v - 2 (v, r) / (r, r) r."""
    r = I64(r)
    G = I64(L.A.tolist())
    c = 2 * (G @ r)
    n = int(r @ G @ r)
    assert all(int(x) % n == 0 for x in c)
    return np.eye(L.rank, dtype=np.int64) - np.outer(c // n, r)


def div(L: Lattice, v) -> int:
    """The divisibility of v in L: the positive generator of (v, L)."""
    return math.gcd(*[int(x) for x in I64(L.A.tolist()) @ I64(v)])


# =====================================================================================================================
# Step 0: setup
# =====================================================================================================================

class Setup:
    """The lattices R, T, L and the chamber C.

    R: the lattice D_20(-1) + U; G its Gram matrix; walls: the 210 walls of C (rows), C = {x : (x, w) >= 0};
    gram_walls: their Gram matrix; i2, i4: the indices of the walls of square -2 and -4;
    reps: the representatives of the orbits of Sym(C) on the vertices of C (the certificate);
    T: the lattice A_2(2); L: the overlattice of R + T isomorphic to the OG10 lattice, in a basis of its own;
    E: the coordinates of the basis of R + T in the basis of L (rows), Einv its inverse (the basis of L in the
    coordinates of R + T: rational vectors)."""

    def __init__(self, cert: str = CERT):
        if not os.path.exists(cert):
            raise FileNotFoundError(f"{os.path.normpath(cert)} not found: run CertBorcherds22() of "
                                    f"reflective_tests.py (from experiments/) to trace and certify the chamber")
        with open(cert) as f:
            data = json.load(f)
        self.R = D_lat(20)(-1) + U_lat()
        if self.R.A.tolist() != data["gram"]:
            raise ValueError("The certificate is not that of D_20(-1) + U in the basis of the simple roots")
        self.G = I64(data["gram"])
        self.walls = I64(data["walls"])
        self.base = I64(data["base"])
        self.gram_walls = self.walls @ self.G @ self.walls.T
        norms = np.diag(self.gram_walls)
        self.i2 = [int(i) for i in np.flatnonzero(norms == -2)]
        self.i4 = [int(i) for i in np.flatnonzero(norms == -4)]
        self.order = int(data["group"]["order"])
        self.raw_generators = [(tuple(g["perm"]), I64(g["matrix"])) for g in data["group"]["generators"]]
        self.reps = data["representatives"]
        self.counts = data["counts"]
        self.T = Lattice(2, [[4, -2], [-2, 4]])
        self.L, self.E = self._glue()
        self.Einv = fl.fmpq_mat(fl.fmpz_mat(self.E.tolist())).inv()
        # The centre of C: the sum of the walls, fixed by Sym(C)
        c = self.walls.sum(axis=0)
        self.centre = c // math.gcd(*[int(x) for x in c])

    def _glue(self):
        """The even overlattice of R + T in the genus of the OG10 lattice in which R and T are primitive: the first
        of the 6 glue subgroups (they form one orbit of O(A_R), see embeddings.py, and O(R) -> O(A_R) is onto, so the
        choice only changes the embedding by an isometry of R). Returns (L, E)."""
        D = DiscForm(self.R + self.T)
        genus = Genus(OG10_lat())
        found = []
        for s in D.iter_max_isospaces("q"):
            if (len(s) + 1) ** 2 * 3 != math.prod(D.ord):
                continue
            M, E = D.overlattice(s, embedding=True, form="q")
            if Genus(M) == genus and Lattice.index(E[:22]) == 1 and Lattice.index(E[22:]) == 1:
                found.append((sorted(D.iso_q[i] for i in s), M, E))
        if not found:
            raise RuntimeError("No overlattice of R + T is in the genus of the OG10 lattice")
        _, M, E = min(found, key=lambda t: t[0])
        self.n_glue = len(found)
        return M, I64([[int(x) for x in row] for row in E])

    def extends(self, g, h) -> bool:
        """Whether the isometry g + h of R + T (matrices on row vectors) preserves L."""
        B = np.zeros((24, 24), dtype=np.int64)
        B[:22, :22], B[22:, 22:] = I64(g), I64(h)
        X = self.Einv * fl.fmpq_mat(fl.fmpz_mat(B.tolist())) * fl.fmpq_mat(fl.fmpz_mat(self.E.tolist()))
        return all(x.q == 1 for x in X.entries())

    def in_cone(self, g) -> bool:
        """Whether the isometry g of R preserves the future cone (that of C)."""
        return int(self.centre @ I64(g) @ self.G @ self.centre) > 0

    def is_isometry(self, g) -> bool:
        g = I64(g)
        return bool((g @ self.G @ g.T == self.G).all())


def setup() -> Setup:
    print("Step 0. Setup")
    S = Setup()
    print(f"    R = D_20(-1) + U: {S.R.info().splitlines()[0]}")
    print(f"    C: {len(S.walls)} walls ({len(S.i2)} of square -2, {len(S.i4)} of square -4), "
          f"{S.counts['vertices']} vertices, {S.counts['cusps']} cusps, {S.counts['orbits']} orbits of vertices; "
          f"|Sym(C)| = {S.order}")
    check("42 walls of square -2 and 168 of square -4, |Sym(C)| = 241920",
          (len(S.i2), len(S.i4), S.order) == (42, 168, 241920))
    check("the walls of square -4 are roots (divisibility 2), those of square -2 have divisibility 1",
          all(div(S.R, S.walls[i]) == 2 for i in S.i4) and all(div(S.R, S.walls[i]) == 1 for i in S.i2))
    check("the centre of C (the sum of the walls) is fixed by Sym(C) and lies inside C",
          all((S.centre @ M == S.centre).all() for _, M in S.raw_generators)
          and bool((S.walls @ S.G @ S.centre > 0).all()))
    print(f"    T = A_2(2); L: {S.L.info().splitlines()[0]} ({S.n_glue} glue subgroups, the first one is used)")
    check("L is in the genus of U^3 + E_8(-1)^2 + A_2(-1) (one class), R and T are primitive in L",
          Genus(S.L) == Genus(OG10_lat()))
    return S


# =====================================================================================================================
# Step 1: the Hodge monodromy group
# =====================================================================================================================

def isometries_T(T: Lattice):
    """O(T) for T positive definite of rank 2: the pairs of images of the basis vectors."""
    A = I64(T.A.tolist())
    bound = int(max(A[0, 0], A[1, 1]))
    vecs = [np.array(v, dtype=np.int64) for v in product(range(-bound, bound + 1), repeat=2)]
    by_norm = collections.defaultdict(list)
    for v in vecs:
        by_norm[int(v @ A @ v)].append(v)
    return [np.array([u, v]) for u in by_norm[int(A[0, 0])] for v in by_norm[int(A[1, 1])]
            if int(u @ A @ v) == int(A[0, 1])]


def hodge_monodromy(S: Setup) -> dict:
    """The Hodge isometries of L in Mon^2 = O^+(L).

    A_R = (Z/2)^2 with the three nonzero elements u_0, u_1, u_2 of q = 1 mod 2, so O(A_R) = S_3. The glue subgroup
    L / (R + T) is the graph of an isomorphism of A_R onto the 2-torsion A_T[2] of A_T = (Z/2)^2 + Z/3, and
    A_L = Z/3 is the 3-torsion of A_T. So g + h (g in O(R), h in O(T)) preserves L iff the permutations of the
    u_i induced by g and (through the glue) by h coincide. The rotations SO(T) = mu_6 (the Hodge isometries of T)
    induce A_3, with the kernel {1, -1}, and the reflections of T induce the transpositions. Hence:
      - g in O^+(R) is the restriction of a Hodge isometry in O^+(L) = Mon^2 iff it acts on A_R by an even
        permutation, and then for two elements h, -h of SO(T);
      - iota = id_R + (-id_T) is a Hodge isometry in Mon^2 acting trivially on NS(X) and by -1 on sigma. It
        preserves every Kähler-type chamber, so by the Torelli theorem ([M], Thm. 1.3) it is induced by an
        automorphism (a non-symplectic involution) of every birational model of X: Aut is never trivial;
      - the group of the Hodge isometries in Mon^2 is {(g, h)} = <iota> x Gamma, where Gamma is the group of the
        g in O^+(R) even on A_R (take the h of order 1 or 3); g is symplectic (h = 1 is possible) iff g is trivial
        on A_R."""
    print("\nStep 1. The Hodge monodromy group")
    res = {}
    AR = nonzero_classes(S.R)
    AT = nonzero_classes(S.T)
    AT2 = [c for c in AT if all((2 * x).q == 1 for x in c)]
    check("A_R = (Z/2)^2 (3 nonzero elements), A_T of order 12 with 3 elements of order 2",
          (len(AR), len(AT), len(AT2)) == (3, 11, 3))
    # q on A_R: u G u^T mod 2
    Gq = fl.fmpq_mat(S.R.A_fl)
    qR = [(fl.fmpq_mat([list(u)]) * Gq * fl.fmpq_mat([list(u)]).transpose())[0, 0] for u in AR]
    check("q(u) = 1 mod 2 for the three nonzero elements u of A_R (so q_R is anisotropic and O(A_R) = S_3)",
          all(x.q == 1 and int(x.p) % 2 == 1 for x in qR))
    # The glue: the classes of the basis vectors of L modulo R + T
    glue = {cls([S.Einv[i, j] for j in range(24)]) for i in range(24)}
    glue |= {cls([a + b for a, b in zip(x, y)]) for x in glue for y in glue}
    glue = {(c[:22], c[22:]) for c in glue if any(x != 0 for x in c)}
    beta = {AR.index(a): AT2.index(t) for a, t in glue if a in AR and t in AT2}
    check("L / (R + T) is the graph of a bijection of the nonzero elements of A_R and of A_T[2]",
          len(glue) == 3 and sorted(beta) == [0, 1, 2] and sorted(beta.values()) == [0, 1, 2])
    beta_inv = {t: a for a, t in beta.items()}

    def phi(h):
        """The permutation of the u_i induced by h in O(T) through the glue."""
        p = class_action(AT2, h)
        return tuple(beta_inv[p[beta[i]]] for i in range(3))

    # O(T) and the rotations
    OT = isometries_T(S.T)
    SOT = [h for h in OT if round(np.linalg.det(h)) == 1]
    rho = next(h for h in SOT if all(not (np.linalg.matrix_power(h, k) == np.eye(2, dtype=np.int64)).all()
                                     for k in (1, 2, 3)))
    powers = [np.linalg.matrix_power(rho, k) for k in range(6)]
    check("|O(T)| = 12, SO(T) is cyclic of order 6", len(OT) == 12 and len(SOT) == 6
          and len({tuple(p.ravel()) for p in powers}) == 6)
    check("SO(T) induces A_3 on A_R with the kernel {1, -1}; the reflections of T induce the transpositions",
          all(p_sign(phi(h)) == 1 for h in SOT)
          and all(p_sign(phi(h)) == -1 for h in OT if round(np.linalg.det(h)) == -1)
          and [k for k in range(6) if phi(powers[k]) == (0, 1, 2)] == [0, 3]
          and (powers[3] == -np.eye(2, dtype=np.int64)).all())
    res["rho"] = rho.tolist()
    res["phi(rho)"] = phi(rho)

    # The generators of Sym(C) with their images in O(A_R)
    gens = [Elt(perm, M, class_action(AR, M)) for perm, M in S.raw_generators]
    image = p_closure([g.img for g in gens], 3)
    check("Sym(C) -> O(A_R) = S_3 is onto (so O(R) -> O(A_R) is onto)", len(image) == 6)
    # g + h preserves L iff the permutations agree: checked directly on the generators and all h in O(T)
    check("g + h preserves L iff g and h induce the same permutation of A_R (generators of Sym(C), all h in O(T))",
          all(S.extends(g.mat, h) == (g.img == phi(h)) for g in gens for h in OT))
    iota = (np.eye(22, dtype=np.int64), -np.eye(2, dtype=np.int64))
    check("iota = id_R + (-id_T) preserves L", S.extends(*iota))
    # Reflections
    r2, r4 = S.walls[S.i2[0]], S.walls[S.i4[0]]
    s2, s4 = reflection(S.R, r2), reflection(S.R, r4)
    check("the reflections in the (-2)-walls act trivially on A_R; those in the (-4)-walls by transpositions",
          all(class_action(AR, reflection(S.R, S.walls[i])) == (0, 1, 2) for i in S.i2)
          and all(p_sign(class_action(AR, reflection(S.R, S.walls[i]))) == -1 for i in S.i4))
    check("a (-2)-reflection extends to L with h = 1; a (-4)-reflection only with reflections of T",
          S.extends(s2, np.eye(2, dtype=np.int64)) and not any(S.extends(s4, h) for h in SOT)
          and sum(S.extends(s4, h) for h in OT) == 2)
    # The class of r / 2 for the (-4)-walls
    half = [AR.index(cls([fl.fmpq(int(x), 2) for x in S.walls[i]])) for i in S.i4]
    res["classes of the (-4)-walls"] = sorted(collections.Counter(half).values())
    check("the (-4)-walls r fall into 3 classes of 56 by r / 2 in A_R", res["classes of the (-4)-walls"] == [56] * 3)
    S.wall_class = dict(zip(S.i4, half))

    # The subgroups Gamma_C (even on A_R) and Sym_0(C) (trivial on A_R)
    even, index_even = kernel_generators(gens, p_sign)
    triv, index_triv = kernel_generators(gens, lambda img: img)
    order_even, order_triv = group_order([g.perm for g in even]), group_order([g.perm for g in triv])
    print(f"    Gamma_C = {{g in Sym(C) even on A_R}}: order {order_even}, {len(even)} generators; "
          f"Sym_0(C) = {{g trivial on A_R}}: order {order_triv}, {len(triv)} generators")
    check("|Gamma_C| = 120960 and |Sym_0(C)| = 40320", (order_even, order_triv) == (120960, 40320)
          and (index_even, index_triv) == (2, 6))
    S.AR, S.phi, S.OT, S.SOT, S.rho, S.powers = AR, phi, OT, SOT, rho, powers
    S.gens, S.even, S.triv = gens, even, triv
    S.odd = next(g for g in gens if p_sign(g.img) == -1)

    def fixed_rank(group):
        rows = [row for g in group for row in (g.mat - np.eye(22, dtype=np.int64)).T.tolist()]
        return 22 - fl.fmpz_mat(rows).rank()
    res["ranks of the fixed sublattices of Sym(C), Gamma_C, Sym_0(C)"] = [fixed_rank(x) for x in (gens, even, triv)]
    check("the vectors of R fixed by Sym(C), by Gamma_C and by Sym_0(C) are the multiples of the centre of C",
          res["ranks of the fixed sublattices of Sym(C), Gamma_C, Sym_0(C)"] == [1, 1, 1])
    res.update({"|Sym(C)|": S.order, "|Gamma_C|": order_even, "|Sym_0(C)|": order_triv,
                "image of Sym(C) in O(A_R)": s3_name(image)})
    print("    => the Hodge isometries in Mon^2(X) are the pairs (g, h), g in O^+(R) even on A_R, h in SO(T) = mu_6\n"
          "       inducing the same permutation of A_R: the group <iota> x {g in O^+(R) even on A_R};\n"
          "       iota is a non-symplectic involution in Aut of every birational model of X.")
    return res


def lift(S: Setup, g):
    """The rotation h = rho^k of T, k in {0, 2, 4} (of order 1 or 3), such that g + h preserves L, for g in O(R) even
    on A_R; returns (h, k). The other lift is -h = rho^(k + 3); h acts on sigma by zeta_6^(+-k)."""
    img = class_action(S.AR, g)
    k = next(k for k in (0, 2, 4) if S.phi(S.powers[k]) == img)
    return S.powers[k], k


# =====================================================================================================================
# Step 2: the MBM classes in NS(X) and their orbits
# =====================================================================================================================

def glue_orbits(D: DiscForm, D1: DiscForm, D2: DiscForm, subspaces):
    """The orbits of O(A_1) x O(A_2) on the given isotropic subgroups of A_1 + A_2 (sets of indices in D.iso_q),
    D = DiscForm(L_1 + L_2), D_i = DiscForm(L_i); as lists of positions in subspaces."""
    k = D1.rank
    groups = [frozenset(disc_element(D, D.iso_q[i]) for i in s) for s in subspaces]
    index = {H: t for t, H in enumerate(groups)}

    def act(Di, U, x):
        c = disc_coordinates(Di, x)
        image = [sum(c[i] * int(U[i, j]) for i in range(len(c))) % d for j, d in enumerate(Di.ord)]
        return disc_element(Di, image)
    perms = []
    for U1 in D1.automorphisms():
        for U2 in D2.automorphisms():
            perms.append([index[frozenset(act(D1, U1, x[:k]) + act(D2, U2, x[k:]) for x in H)] for H in groups])
    return perm_orbits(len(groups), perms)


def vectors_through(S: Setup, point, norm: int) -> np.ndarray:
    """The vectors of R of square -norm orthogonal to the point (of positive square), as rows (both signs)."""
    B = lll_negative_definite(S.R, S.R.complement([imat([int(x) for x in point])]))
    Bn = I64([[int(x) for x in row] for row in B])
    Q = -(Bn @ S.G @ Bn.T)
    X = FPSearch(Q.astype(float).tolist(), [0.0] * len(Bn), norm - 0.5, norm + 0.5).search_all()
    if not len(X):
        return np.zeros((0, S.R.rank), dtype=np.int64)
    X = I64(X) @ Bn
    assert ((X @ S.G * X).sum(axis=1) == -norm).all()
    return X


def complement_lattice(S: Setup, r) -> Lattice:
    K = S.R.complement([imat([int(x) for x in r])])
    Kn = I64([[int(x) for x in row] for row in K])
    return Lattice(len(Kn), (Kn @ S.G @ Kn.T).tolist())


def mbm_orbits(S: Setup) -> dict:
    """The MBM classes in NS(X) = R and their orbits.

    Every primitive vector of R has divisibility 1 in L (L -> R^∨ is onto, as the glue subgroup maps onto A_R), so
    by [MO], Prop. 5.4 the MBM classes in NS(X) are the vectors of R of square -2 (divisorial) and of square -4
    (they are primitive, R being even). The vectors of square -4 are the (-4)-roots of R (divisibility 2 in R) and
    the others (divisibility 1 in R), which are not roots.

    Non-roots. Let r be primitive with (r, r) = -4 and div_R(r) = 1, K = r^perp. Then R / (<r> + K) = Z/4 maps
    isomorphically onto A_<r> = Z/4 with q = -1/4, so it is the graph of an embedding gamma of A_<r> into A_K with
    q(gamma(x)) = -q(x), and A_R = gamma(A_<r>)^perp. As <-1/4> is nondegenerate, A_K = <1/4> + q_R: the genus of K
    is that of <4> + D_20(-1), which has one class, and O(K) -> O(A_K) is onto (Nikulin, Thm. 1.13.3 and 1.14.2:
    K is indefinite of rank 21 >= l(A_K) + 2). So the O(R)-orbits of such r, up to sign, are the orbits of
    O(A_<r>) x O(A_K) on the glue subgroups of <-4> + K giving R (Nikulin, Prop. 1.15.1); they are counted here.
    Then the orbits of O^+(R) and of Gamma (its elements even on A_R) are compared using explicit elements:
    -s_x in O^+(R) for x in K with (x, x) = 2 maps r to -r, and the reflection in a (-4)-root in K fixes r and is
    odd on A_R.

    Roots. O^+(R) = W x| Sym(C), and every root is W-equivalent to a wall of C; two walls are W-equivalent iff they
    are joined by a path of edges with odd labels in the Coxeter diagram. So the orbits of O^+(R) on the roots (up
    to sign; r and -r are swapped by the reflection in r) are the classes of the walls of C under Sym(C) and the
    odd edges. Such an orbit is one orbit of Gamma iff the stabilizer of the wall in O^+(R) has an element odd on
    A_R: for a (-2)-wall, the reflection in a (-4)-wall orthogonal to it; for a (-4)-wall r, an element of its
    stabilizer in Sym(C)."""
    print("\nStep 2. The MBM classes in NS(X) and their orbits")
    res = {}
    R, G = S.R, S.G
    check("every primitive vector of R has divisibility 1 in L (L -> R^∨ is onto)",
          Lattice.index(imat(S.E[:22].tolist()) @ S.L.A) == 1)
    print("    => the MBM classes in NS(X) are all the vectors of R of square -2 (divisorial) and of square -4")

    # --- the non-root (-4)-vectors ---
    r = I64([0] * 20 + [1, -2])
    K = complement_lattice(S, r)
    K0 = Lattice(1, [[4]]) + D_lat(20)(-1)
    print(f"    r = e - 2f in U: square {int(r @ G @ r)}, divisibility {div(R, r)}; K = r^perp: genus {Genus(K).str()}")
    check("K = r^perp is in the genus of <4> + D_20(-1)", Genus(K) == Genus(K0))
    Sr = Lattice(1, [[-4]])
    D, D1, D2 = DiscForm(Sr + K), DiscForm(Sr), DiscForm(K)
    genus = Genus(R)
    found = []
    for s in D.iter_max_isospaces("q"):
        if (len(s) + 1) ** 2 * R.disc != math.prod(D.ord):
            continue
        M, E = D.overlattice(s, embedding=True, form="q")
        if Genus(M) == genus and Lattice.index(E[:1]) == 1 and Lattice.index(E[1:]) == 1:
            found.append(s)
    orbits = glue_orbits(D, D1, D2, found)
    print(f"    glue subgroups of <-4> + K giving R: {len(found)}, in {len(orbits)} orbit(s) of O(A_<r>) x O(A_K) "
          f"(|O(A_K)| = {len(D2.automorphisms())})")
    res["orbits of O(R) on the non-root (-4)-vectors"] = len(orbits)
    # -s_x with x in K of square 2: x = (e + 2f) + d, d the first simple root of D_20
    x = I64([1] + [0] * 19 + [1, 2])
    sx = np.eye(22, dtype=np.int64) - np.outer(G @ x, x)
    g = -sx
    ok = (int(x @ G @ x) == 2 and int(x @ G @ r) == 0 and S.is_isometry(g) and S.in_cone(g)
          and (r @ g == -r).all())
    check("-s_x in O^+(R) maps r to -r (x in r^perp of square 2): O(R) r = O^+(R) r", ok)
    # A (-4)-root in K: t = 2 eps_1 in D_20, in the coordinates of the simple roots
    from lattice.catalogue import _D_roots
    c, d = fl.fmpz_mat(_D_roots(20).tolist()).transpose().solve(fl.fmpz_mat([[2]] + [[0]] * 19)).numer_denom()
    t = I64([int(y) // int(d) for y in c.entries()] + [0, 0])
    st = reflection(R, t)
    ok = (int(t @ G @ t) == -4 and int(t @ G @ r) == 0 and S.is_isometry(st) and S.in_cone(st)
          and (r @ st == r).all() and p_sign(class_action(S.AR, st)) == -1)
    check("the reflection in a (-4)-root of r^perp fixes r and is odd on A_R: O^+(R) r = Gamma r", ok)
    res["orbits of Gamma on the non-root (-4)-vectors"] = len(orbits) if ok else None

    # --- the roots ---
    labels = WallDiagram(R, [tuple(int(x) for x in w) for w in S.walls]).labels()
    odd_edges = [(i, j) for (i, j), lab in labels.items() if lab == 3]
    perms = [g.perm for g in S.gens]
    k = len(S.walls)
    odd_perms = [[j if a == i else i if a == j else a for a in range(k)] for i, j in odd_edges]
    root_orbits = perm_orbits(k, perms + odd_perms)
    sym_orbits = perm_orbits(k, perms)
    res["roots"] = []
    for o in root_orbits:
        norm = int(S.gram_walls[o[0], o[0]])
        i = o[0]
        if norm == -2:
            odd_stab = any(S.gram_walls[i, j] == 0 for j in S.i4)
            how = "a (-4)-wall is orthogonal to it"
        else:
            _, stab = orbit_stabilizer(S.walls[i], S.gens)
            odd_stab = any(p_sign(p) == -1 for p in stab)
            how = f"the image in O(A_R) of its stabilizer in Sym(C) is {s3_name(stab)}"
        res["roots"].append({"square": norm, "walls": len(o),
                             "orbits of Sym(C) on these walls": sum(1 for x in sym_orbits if x[0] in o),
                             "one orbit of Gamma": bool(odd_stab)})
        print(f"    roots of square {norm}: one orbit of O^+(R) ({len(o)} walls of C); "
              f"{'one orbit' if odd_stab else 'possibly two orbits'} of Gamma ({how})")
    check("the roots form 2 orbits of O^+(R): square -2 and square -4",
          sorted((x["square"], x["walls"]) for x in res["roots"]) == [(-4, 168), (-2, 42)])
    print(f"    => the MBM classes in NS(X) form {len(root_orbits) + len(orbits)} orbits of O^+(R): the (-2)-vectors, "
          f"the (-4)-roots,\n       and the (-4)-vectors of divisibility 1 in R (the orbit of e - 2f in U)")

    # --- the non-root (-4)-vectors through the centre of C ---
    X = vectors_through(S, S.centre, 4)
    S.centre4 = X
    X2 = vectors_through(S, S.centre, 2)
    divs = collections.Counter(div(R, v) for v in X)
    index = {tuple(v): i for i, v in enumerate(X.tolist())}
    orbs = perm_orbits(len(X), [[index[tuple(v)] for v in (X @ g.mat).tolist()] for g in S.gens])
    kgenus = Genus(K0)
    same = all(Genus(complement_lattice(S, X[o[0]])) == kgenus for o in orbs)
    print(f"    vectors orthogonal to the centre of C: {len(X2)} of square -2, {len(X)} of square -4 "
          f"(divisibilities {dict(divs)}), in {len(orbs)} orbits of Sym(C) of sizes {sorted(len(o) for o in orbs)}")
    check("their complements are in the genus of <4> + D_20(-1)", same)
    res["(-4)-vectors through the centre of C"] = {"number": len(X), "orbits of Sym(C)": sorted(len(o) for o in orbs)}
    print(f"    => {len(X) // 2} MBM hyperplanes pass through the centre of C, the only point fixed by Gamma_C (and "
          f"by Sym_0(C)):\n       no Kähler-type chamber is invariant under Gamma_C or Sym_0(C), and C is cut into a "
          f"very large number\n       of Kähler-type chambers")
    return res


# =====================================================================================================================
# Step 6: the birational automorphisms
# =====================================================================================================================

def birational(S: Setup) -> dict:
    """The stabilizer of the fundamental exceptional chamber FE (the chamber of the (-2)-roots containing C) and
    Bir(X).

    The labels of the Coxeter diagram between a (-2)-wall and a (-4)-wall are even, so by [V] (Proposition of
    section 1.1) W = W_2 x| W_4, where W_4 is the Coxeter group generated by the reflections s_i in the 168
    (-4)-walls of C and W_2 is the normal closure of the reflections in the (-2)-walls: the group generated by all
    the (-2)-reflections of R. Hence FE is the union of the w C, w in W_4, and its stabilizer in O^+(R) is
    G = W_4 x| Sym(C). By [M], Thm. 6.18, the image of Bir(X) in O^+(NS) consists of the elements of G which
    extend to Hodge isometries: G_even = {g in G even on A_R} (step 1), of index 2 in G as the s_i are odd, and
        Bir(X) = <iota> x G_even,     G_even = <Gamma_C, s_i tau>,
    (Bir(X) is identified with its image in O(H^2(X, Z)): for the OG10 type the action of Aut on H^2 is faithful by
    Mongardi-Wandel, Automorphisms of O'Grady's manifolds acting trivially on cohomology, and a birational map
    acting trivially on H^2 preserves the Kähler cone, so it is an automorphism),
    where tau is an element of Sym(C) odd on A_R and i runs over representatives of the orbits of Gamma_C on the
    (-4)-walls (c (s_i tau) c^(-1) = s_(c i) tau (tau^(-1) c tau c^(-1)) for c in Gamma_C). The symplectic
    birational automorphisms are the elements of G trivial on A_R."""
    print("\nStep 6. The birational automorphisms")
    res = {}
    Gw, i2, i4 = S.gram_walls, S.i2, S.i4
    k = len(S.walls)
    for name, a, b in (("(-2), (-2)", i2, i2), ("(-2), (-4)", i2, i4), ("(-4), (-4)", i4, i4)):
        sub = Gw[np.ix_(a, b)]
        rows = {tuple(sorted(collections.Counter(row.tolist()).items())) for row in sub}
        res[f"products of the walls {name}"] = sorted(collections.Counter(sub.ravel().tolist()).items())
        print(f"    products of the walls of squares {name}, in each row: "
              + "; ".join(", ".join(f"{v}: {n}" for v, n in row) for row in rows))
    check("the labels between the (-2)-walls and the (-4)-walls are even (2 and 4): W = W_2 x| W_4",
          set(Gw[np.ix_(i2, i4)].ravel().tolist()) == {0, 2})
    sub = Gw[np.ix_(i4, i4)]
    check("no two (-4)-walls are orthogonal; each meets 40 others at the angle pi/3 (product 2), and is parallel "
          "(4) or ultraparallel (6, 8) to the remaining 127",
          set(sub.ravel().tolist()) == {-4, 2, 4, 6, 8} and all((row == 2).sum() == 40 for row in sub))
    res["W_4"] = {"generators": 168, "relations (s_i s_j)^3": int((sub == 2).sum()) // 2}
    print(f"    W_4 = <s_1, ..., s_168 | s_i^2, (s_i s_j)^3 for the {res['W_4']['relations (s_i s_j)^3']} pairs with "
          f"product 2>: an infinite Coxeter group")

    # --- the projective plane of order 4 ---
    A = (Gw[np.ix_(i2, i2)] == 1).astype(np.int64)
    A2 = A @ A
    # the two parts: the vertices at even distance from the first one
    part = [0] + [j for j in range(1, 42) if A2[0, j] > 0]
    other = [j for j in range(42) if j not in part]
    plane = (len(part) == 21 and (A.sum(axis=1) == 5).all() and not A[np.ix_(part, part)].any()
             and not A[np.ix_(other, other)].any()
             and all(A2[a, b] == 1 for a in part for b in part if a != b)
             and all(A2[a, b] == 1 for a in other for b in other if a != b))
    check("the (-2)-walls form the incidence graph of a projective plane of order 4 (21 points, 21 lines, 5 points "
          "on a line, two points on one line): P^2(F_4)", plane)
    points, lines = [i2[j] for j in part], [i2[j] for j in other]
    try:
        import pynauty
        graph = pynauty.Graph(42, adjacency_dict={a: [b for b in range(42) if A[a, b]] for a in range(42)})
        aut = pynauty.autgrp(graph)
        aut_order = int(round(aut[1] * 10 ** aut[2]))
    except ImportError:
        aut_order = None
    pos = {w: j for j, w in enumerate(i2)}
    restricted = [[pos[g.perm[w]] for w in i2] for g in S.gens]
    check("Sym(C) acts faithfully on the (-2)-walls, as the full automorphism group of the incidence graph: "
          "Sym(C) = PGammaL_3(4).2 = M_21.D_12 (the collineations and the correlations of P^2(F_4))",
          group_order(restricted) == S.order and aut_order in (None, S.order))
    res["|Aut of the incidence graph|"] = aut_order
    swaps = [any(g.perm[w] in lines for w in points) for g in S.gens]
    # hyperovals
    hyper = True
    incident = {(p, l) for p in points for l in lines if Gw[p, l] == 1}
    for w in i4:
        P = [p for p in points if Gw[w, p] == 2]
        Lw = [l for l in lines if Gw[w, l] == 2]
        hyper &= (len(P) == 6 and len(Lw) == 6
                  and all(sum((p, l) in incident for p in P) in (0, 2) for l in lines)
                  and all(sum((p, l) in incident for l in Lw) in (0, 2) for p in points))
    check("each (-4)-wall meets 6 points and 6 lines (product 2) and is orthogonal to the other 30 (-2)-walls; the 6 "
          "points form a hyperoval (no 3 on a line), the 6 lines a dual hyperoval", hyper)
    ovals = {frozenset(p for p in points if Gw[w, p] == 2) for w in i4}
    res["hyperovals"] = len(ovals)
    check("the 168 (-4)-walls correspond to the 168 hyperovals of P^2(F_4)", len(ovals) == 168)
    # the class in A_R against the collineations and correlations
    coll = [g for g, sw in zip(S.gens, swaps) if not sw]
    print(f"    generators of Sym(C): {len(coll)} collineations, {len(S.gens) - len(coll)} correlations; their images "
          f"in O(A_R): {[('corr ' if sw else 'coll ') + str(g.img) for g, sw in zip(S.gens, swaps)]}")

    for name, group in (("Gamma_C", S.even), ("Sym_0(C)", S.triv)):
        res[f"{name} contains correlations"] = any(g.perm[points[0]] in lines for g in group)
        print(f"    {name} contains correlations: {res[f'{name} contains correlations']}")
    # --- the orbits on the walls ---
    for name, gens in (("Sym(C)", S.gens), ("Gamma_C", S.even), ("Sym_0(C)", S.triv)):
        orbs = perm_orbits(k, [g.perm for g in gens])
        sizes = sorted((int(Gw[o[0], o[0]]), len(o)) for o in orbs)
        res[f"orbits of {name} on the walls"] = sizes
        print(f"    orbits of {name} on the walls (square, size): {sizes}")

    # --- generators of Bir(X) ---
    orbs4 = [o for o in perm_orbits(k, [g.perm for g in S.even]) if o[0] in i4]
    one2 = np.eye(2, dtype=np.int64)
    gens = [{"name": "iota", "g": np.eye(22, dtype=np.int64), "h": -one2, "k": 3}]
    for n, g in enumerate(S.even):
        h, kk = lift(S, g.mat)
        gens.append({"name": f"c_{n}", "g": g.mat, "h": h, "k": kk})
    for o in orbs4:
        g = reflection(S.R, S.walls[o[0]]) @ S.odd.mat
        h, kk = lift(S, g)
        gens.append({"name": f"s_{o[0]} tau", "g": g, "h": h, "k": kk})
    ok = all(S.is_isometry(x["g"]) and S.in_cone(x["g"]) and S.extends(x["g"], x["h"]) for x in gens)
    check(f"the {len(gens)} generators of Bir(X) (iota, {len(S.even)} of Gamma_C, {len(orbs4)} of the form s_i tau) "
          f"are in O^+(R) and extend to Hodge isometries of L", ok)
    chars = sorted({x["k"] for x in gens})
    res["characters on sigma (exponents of zeta_6)"] = chars
    check("Bir(X) acts on sigma through all of mu_6 (iota by -1, Gamma_C through mu_3)",
          math.gcd(6, *chars) == 1 and any(x["k"] in (2, 4) for x in gens[1:1 + len(S.even)]))
    infinite = bool((sub == 4).any())
    res["Bir(X)"] = "Z/2 x (W_4 x| Sym(C))_even, infinite"
    print(f"    => Bir(X) = <iota> x (W_4 x| Sym(C))_even, W_4 the Coxeter group above, Sym(C) = M_21.D_12 of order "
          f"{S.order};\n       it is infinite (W_4 contains parallel mirrors: {infinite}), and its finite part "
          f"<iota> x Gamma_C has order {2 * 120960};\n       the symplectic birational automorphisms: "
          f"(W_4 x| Sym(C))_0, the elements trivial on A_R (index 3 in the even ones)")
    res["generators"] = [{"name": x["name"], "g": x["g"].tolist(), "h": x["h"].tolist(), "k": x["k"]} for x in gens]
    return res


# =====================================================================================================================
# Step 7: the cusps
# =====================================================================================================================

# The root systems of the orthogonal complements of D_4 in the Niemeier lattices with roots: D_4 lies in one component
# of the root system, and D_n -> D_(n-4) (D_1 = 0, D_2 = 2 A_1, D_3 = A_3), E_6 -> 0, E_7 -> 3 A_1, E_8 -> D_4
NIEMEIER_D4 = {
    "D4^6": ["5 D_4"], "A5^4 D4": ["4 A_5"], "A7^2 D5^2": ["2 A_7 + D_5"], "D6^4": ["2 A_1 + 3 D_6"],
    "A9^2 D6": ["2 A_1 + 2 A_9"], "E6^4": ["3 E_6"], "A11 D7 E6": ["A_11 + D_7", "A_3 + A_11 + E_6"],
    "D8^3": ["D_4 + 2 D_8"], "A15 D9": ["A_15 + D_5"], "D10 E7^2": ["3 A_1 + D_10 + E_7", "D_6 + 2 E_7"],
    "A17 E7": ["3 A_1 + A_17"], "D12^2": ["D_8 + D_12"], "D16 E8": ["D_12 + E_8", "D_4 + D_16"],
    "E8^3": ["D_4 + 2 E_8"], "D24": ["D_20"],
}


def type_string(types) -> str:
    """["A_1", "A_1", "D_6"] -> "2 A_1 + D_6" (sorted by the letter and the rank)."""
    count = collections.Counter(types)
    keys = sorted(count, key=lambda t: (t.replace("~", "")[0], int(t.split("_")[1]), "~" in t))
    return " + ".join((f"{count[t]} " if count[t] > 1 else "") + t for t in keys) if keys else "0"


def cusp_lattice(S: Setup, e):
    """N = e^perp / e for a primitive isotropic e in R: (the lattice N in an LLL-reduced basis, the vectors of
    e^perp lifting its basis)."""
    e = imat([int(x) for x in e])
    Q = S.R.subquotient(S.R.complement([e]))
    Q = lll_negative_definite(S.R, Q)
    Qn = I64([[int(x) for x in row] for row in Q])
    return Lattice(len(Qn), (Qn @ S.G @ Qn.T).tolist()), Qn


def short_vectors(N: Lattice, norm: int) -> np.ndarray:
    """The vectors of square -norm of the negative definite lattice N (rows, both signs)."""
    X = FPSearch((-I64(N.A.tolist())).astype(float).tolist(), [0.0] * N.rank, norm - 0.5, norm + 0.5).search_all()
    return I64(X) if len(X) else np.zeros((0, N.rank), dtype=np.int64)


def root_type(N: Lattice, roots: np.ndarray):
    """The type of the root system formed by the given roots (all the vectors of square -2) of N, and its rank."""
    if not len(roots):
        return "0", 0
    simple = simple_roots(N, [imat(r.tolist()) for r in roots])
    D = WallDiagram(N, [tuple(int(x) for x in r) for r in simple])
    return type_string(D.type()), len(simple)


def cusps(S: Setup) -> dict:
    """The cusps of C (the primitive isotropic e in the closure of C) and the isotropic classes of NS(X).

    The cusps of C up to Sym(C) are the orbits of O^+(R) on the primitive isotropic vectors of the closed future
    cone. For such e, div_R(e) = 1 (else e^perp / e would be even unimodular of rank 20), so R = U + N_e,
    N_e = e^perp / e in the genus of D_20(-1). The lattices of this genus are the orthogonal complements of D_4 in
    the Niemeier lattices (q_{D_20} = -q_{D_4}), which gives the list NIEMEIER_D4 of 18 root systems.

    Movable isotropic classes. A primitive isotropic class in the closure of FE (the movable cone) is W_4-equivalent
    to a cusp of C, and the stabilizer of a cusp e of C in G = W_4 x| Sym(C) is generated by the reflections in the
    (-4)-walls through e and by the stabilizer of e in Sym(C). So the orbit of e under G is one orbit of
    Bir(X) (of G_even) iff a (-4)-wall passes through e or the stabilizer of e in Sym(C) has an element odd on A_R,
    and splits into two orbits otherwise. By [MO], Thm. 2.2 each such class gives a Lagrangian fibration over P^5 of
    a birational model of X.

    The period. div_L(e) = 1 and M_e = e^perp_L / e is in the genus of U^2 + E_8(-1)^2 + A_2(-1), the primitive
    cohomology of a cubic fourfold (with the sign changed), with the algebraic part N_e and the transcendental part
    T. N_e always contains vectors of square -2 (the 'short roots' of the nodal cubics), so the period never is that
    of a smooth cubic fourfold; NS(X) contains no class of divisibility 3 in L, in particular none of square -6.

    The cusps of the Kähler-type chambers. A chamber K in C of the arrangement of the MBM hyperplanes is convex, so a
    cusp e of C lies in the closure of a chamber whose closure contains the centre c of C iff no hyperplane of the
    arrangement separates c and e strictly. The number of the separating hyperplanes (edge_crossing_vectors) only
    depends on the orbit of e, as c is fixed by Sym(C). It is positive for all the orbits: the chambers at the centre
    of C are compact, and the corresponding birational models of X have no nef isotropic class, i.e. no Lagrangian
    fibration. (The chamber of chamber_d20() has exactly one cusp.)"""
    print("\nStep 7. The cusps of C and the isotropic classes")
    res = {"cusps": []}
    R, G = S.R, S.G
    diagram = WallDiagram(R, [tuple(int(x) for x in w) for w in S.walls])
    genus_N = Genus(D_lat(20)(-1))
    genus_M = Genus(U_lat() * 2 + E_lat(8)(-1) * 2 + A_lat(2)(-1))
    reps = [r for r in S.reps if r["ideal"]]
    ok_orbit = ok_genus = ok_period = True
    n_bir = n_gamma = 0
    print("    The columns: the size of the orbit of Sym(C); the affine diagram of the walls of C through e; the roots "
          "(square -2) of\n    N_e = e^perp / e; the Niemeier lattice N_e + D_4 lies in; the rank of the roots; the "
          "number of the vectors of square -4 of N_e\n    (of them roots of R); the image in O(A_R) of the stabilizer "
          "of e in Sym(C); the numbers of the orbits of Gamma_C and of\n    Bir(X) in the orbit")
    print("     #  orbit   walls through e          roots of N_e         Niemeier    rk  (-4)-vectors  stabilizer "
          "orbits")
    for n, rep in enumerate(reps):
        e = I64(rep["vector"])
        size, stab = orbit_stabilizer(e, S.gens)
        ok_orbit &= size == rep["orbit"] and int(e @ G @ e) == 0 and div(R, e) == 1
        N, Qn = cusp_lattice(S, e)
        ok_genus &= N.rank == 20 and Genus(N) == genus_N
        roots = short_vectors(N, 2)
        rtype, rrank = root_type(N, roots)
        v4 = short_vectors(N, 4)
        GN = I64(N.A.tolist())
        n4_roots = int(sum(1 for v in v4 if math.gcd(*[int(x) for x in GN @ v]) == 2))
        affine = type_string(diagram.type(rep["walls"]))
        niemeier = next((name for name, types in NIEMEIER_D4.items() if rtype in types), "?")
        through4 = [i for i in rep["walls"] if i in S.i4]
        odd_stab = any(p_sign(p) == -1 for p in stab)
        gamma_orbits = 1 if odd_stab else 2
        bir_orbits = 1 if (odd_stab or through4) else 2
        n_gamma += gamma_orbits
        n_bir += bir_orbits
        # The period lattice M_e = e^perp / e in L
        eL = np.concatenate([e, [0, 0]]) @ S.E
        Me = S.L.subquotient(S.L.complement([imat(eL.tolist())]))
        Mn = I64([[int(x) for x in row] for row in Me])
        M = Lattice(len(Mn), (Mn @ I64(S.L.A.tolist()) @ Mn.T).tolist())
        ok_period &= math.gcd(*[int(x) for x in I64(S.L.A.tolist()) @ eL]) == 1 and Genus(M) == genus_M
        separating = len(edge_crossing_vectors(R, imat(S.centre.tolist()), imat(e.tolist()), [2, 4]))
        res["cusps"].append({"vector": e.tolist(), "orbit": size, "walls": affine,
                             "MBM hyperplanes separating it from the centre": separating,
                             "(-4)-walls through it": len(through4), "roots of N_e": rtype,
                             "Niemeier lattice": niemeier, "number of roots": len(roots), "rank of the roots": rrank,
                             "(-4)-vectors of N_e": len(v4), "of them roots of R": n4_roots,
                             "stabilizer in O(A_R)": s3_name(stab), "orbits of Gamma_C": gamma_orbits,
                             "orbits of Bir(X)": bir_orbits})
        print(f"    {n + 1:2d} {size:6d}   {affine:24s} {rtype:20s} {niemeier:11s} {rrank:2d}  {len(v4):6d} "
              f"({n4_roots:2d})   {s3_name(stab):10s} {gamma_orbits} / {bir_orbits}")
    check("the orbits have the sizes of the certificate; the cusps are isotropic of divisibility 1 in R", ok_orbit)
    check("N_e = e^perp / e is in the genus of D_20(-1) for every cusp (R = U + N_e)", ok_genus)
    found = sorted(c["roots of N_e"] for c in res["cusps"])
    expected = sorted(t for types in NIEMEIER_D4.values() for t in types)
    check("the root systems of the N_e are those of the complements of D_4 in the 15 Niemeier lattices containing "
          "D_4 (18 classes of pairs)", found == expected)
    if found != expected:
        print(f"      found:    {found}\n      expected: {expected}")
    check("div_L(e) = 1 and e^perp_L / e is in the genus of U^2 + E_8(-1)^2 + A_2(-1) for every cusp", ok_period)
    check("every N_e contains vectors of square -2 (no cusp gives the period of a smooth cubic fourfold)",
          all(c["number of roots"] > 0 for c in res["cusps"]))
    total = sum(c["orbit"] for c in res["cusps"])
    check("the orbits contain all the cusps of C", total == S.counts["cusps"])
    separating = sorted(c["MBM hyperplanes separating it from the centre"] for c in res["cusps"])
    res["MBM hyperplanes separating the cusps from the centre (min, max)"] = [separating[0], separating[-1]]
    check(f"every cusp of C is separated from the centre of C by MBM hyperplanes (from {separating[0]} to "
          f"{separating[-1]} of them)", separating[0] > 0)
    res.update({"orbits of Sym(C) on the cusps of C": len(reps), "orbits of Gamma_C on the cusps of C": n_gamma,
                "orbits of Bir(X) on the movable primitive isotropic classes": n_bir})
    print(f"    => {len(reps)} orbits of O^+(R) on the primitive isotropic classes ({total} cusps of C); "
          f"{n_gamma} orbits of Gamma_C on the cusps of C;\n       {n_bir} orbits of Bir(X) on the primitive "
          f"isotropic classes in the closure of the movable cone:\n       the Lagrangian fibrations of the birational "
          f"models of X up to Bir(X);\n       the Kähler-type chambers whose closure contains the centre of C have no "
          f"cusps: these birational models have no Lagrangian fibration")
    return res


# =====================================================================================================================
# Step 5: the automorphisms
# =====================================================================================================================

def sym_elements(S: Setup):
    """All the elements of Sym(C), generated from S.gens: (P, M, img, classes). P[i] is the permutation of the 42
    walls of square -2 (in the order of S.i2; the action on them is faithful), M[i] the matrix (on row vectors),
    img[i] the index in classes of the permutation of the nonzero elements of A_R, classes = the elements of S_3."""
    pos = {w: j for j, w in enumerate(S.i2)}
    gp = [np.array([pos[g.perm[w]] for w in S.i2], dtype=np.uint8) for g in S.gens]
    gm = [g.mat for g in S.gens]
    s3 = p_closure([g.img for g in S.gens], 3)
    s3i = {x: i for i, x in enumerate(s3)}
    mul = I64([[s3i[p_mul(a, b)] for b in s3] for a in s3])
    gi = [s3i[g.img] for g in S.gens]
    one = np.arange(len(pos), dtype=np.uint8)
    ids = {one.tobytes(): 0}
    perms, mats, imgs = [one], [np.eye(22, dtype=np.int64)], [s3i[(0, 1, 2)]]
    frontier = [0]
    while frontier:
        P, M = np.array([perms[i] for i in frontier]), np.array([mats[i] for i in frontier])
        new = []
        for k in range(len(gp)):
            for i, q, m in zip(frontier, gp[k][P], M @ gm[k]):  # first the element, then the generator
                key = q.tobytes()
                if key not in ids:
                    ids[key] = len(perms)
                    new.append(len(perms))
                    perms.append(q)
                    mats.append(m)
                    imgs.append(int(mul[imgs[i], gi[k]]))
        frontier = new
    return np.array(perms), np.array(mats), np.array(imgs), s3, ids, gp


def conjugacy_classes(P: np.ndarray, ids: dict, gp) -> np.ndarray:
    """The conjugacy classes of the group of the permutations P (rows; ids: bytes -> index) generated by gp: for each
    element, the smallest index of an element of its class."""
    parent = np.arange(len(P))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for g in gp:
        conj = g[P[:, np.argsort(g)]]  # g^-1, then the element, then g
        for i, row in enumerate(conj):
            a, b = find(i), find(ids[row.tobytes()])
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(len(P))])


def automorphisms(S: Setup) -> dict:
    """Aut(X') for all the birational models X' of X.

    By the Torelli theorem ([M], Thm. 1.3), Aut(X') is the group of the Hodge isometries (g, h) in Mon^2 with g
    preserving the Kähler cone K of X' (the map Aut -> O(H^2) is injective for the OG10 type: Mongardi-Wandel,
    Thm. 2.1). The Kähler cones of the birational models are, up to Bir(X), the chambers K in C of the hyperplanes
    orthogonal to the MBM classes: the vectors of square -2 and -4 (step 2). If g K = K, then g C = C, so g lies in
    the finite group Sym(C) and fixes a point in the interior of K: the fixed subspace Fix(g) is contained in no
    hyperplane r^perp of the arrangement. Conversely, if no r is orthogonal to Fix(g), then a generic point of
    Fix(g) near the centre c of C lies inside a chamber K, and g K = K. Fix(g) contains c, so r is one of the
    vectors of square -2 or -4 orthogonal to c: there are none of square -2 and 20832 of square -4 (step 2).
    The condition is invariant under conjugation, so it is tested on the conjugacy classes of Sym(C)."""
    print("\nStep 5. The automorphisms")
    res = {}
    P, M, img, s3, ids, gp = sym_elements(S)
    check("the elements of Sym(C) are enumerated (241920 of them, faithfully on the walls of square -2)",
          len(P) == S.order)
    cl = conjugacy_classes(P, ids, gp)
    reps = sorted(set(cl.tolist()))
    sizes = collections.Counter(cl.tolist())
    one = np.eye(22, dtype=np.int64)
    rows = []
    for r in reps:
        g = M[r]
        order = math.lcm(*[len(c) for c in perm_orbits(P.shape[1], [tuple(int(x) for x in P[r])])])
        ns, rk = fl.fmpz_mat((g - one).T.tolist()).nullspace()
        fix = I64([[int(ns[i, j]) for i in range(22)] for j in range(rk)])
        assert (fix @ g == fix).all()
        orth = int(((S.centre4 @ S.G @ fix.T) == 0).all(axis=1).sum())
        rows.append({"order": order, "size": sizes[r], "rank of Fix": rk, "image in O(A_R)": list(s3[img[r]]),
                     "sign": p_sign(s3[img[r]]), "MBM classes orthogonal to Fix": orth})
    rows.sort(key=lambda x: (x["order"], x["size"], x["rank of Fix"]))
    res["conjugacy classes of Sym(C)"] = rows
    print(f"    Sym(C) has {len(rows)} conjugacy classes:\n"
          f"    {'order':>5} {'size':>6} {'rk Fix':>6} {'on A_R':>10} {'sign':>4} {'MBM classes orthogonal to Fix':>30}"
          )
    for x in rows:
        print(f"    {x['order']:>5} {x['size']:>6} {x['rank of Fix']:>6} {str(tuple(x['image in O(A_R)'])):>10} "
              f"{x['sign']:>+4} {x['MBM classes orthogonal to Fix']:>30}")
    check("the classes are closed under conjugation: the sizes add up to |Sym(C)| and divide it",
          sum(x["size"] for x in rows) == S.order and all(S.order % x["size"] == 0 for x in rows))
    trivial = [x for x in rows if x["order"] == 1]
    stab = [x for x in rows if x["order"] > 1 and x["MBM classes orthogonal to Fix"] == 0]
    check("the fixed subspace of every non-trivial element of Sym(C) lies in the hyperplane of an MBM class of "
          "square -4 through the centre of C", len(trivial) == 1 and not stab)
    res["Aut"] = "Z/2, generated by iota, for every birational model"
    print("    => no non-trivial element of Sym(C) preserves a chamber of the MBM arrangement: every such chamber has\n"
          "       trivial stabilizer in O^+(R), and Aut(X') = <iota> = Z/2 for every birational model X' of X\n"
          "       (iota = id on NS, -1 on T: a non-symplectic involution acting trivially on NS; no symplectic\n"
          "       automorphisms). Gamma_C acts freely on the chambers in C: each isomorphism class of birational\n"
          f"       models of X corresponds to {S.order // 2} chambers in C.")
    return res


# =====================================================================================================================
# Steps 4 and 7 (second part): a Kähler-type chamber at the D_20 cusp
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
    print("\nSteps 4 and 7 (second part). A Kähler-type chamber at the D_20 cusp")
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

# =====================================================================================================================
# Step 8: the number of the birational models
# =====================================================================================================================
SAMPLES = {2: 100, 3: 300, 18: 100, 19: 100, 20: 300, 21: 300}      # the Whitney numbers sampled in models()
SCHREIER = 120      # the Schreier generators of the stabilizer of a hyperplane used in rank3_flats()


def up_to_sign(V: np.ndarray) -> np.ndarray:
    """The rows with the signs chosen so that the first nonzero entry is positive."""
    V = V.copy()
    V[V[np.arange(len(V)), (V != 0).argmax(axis=1)] < 0] *= -1
    return V


def row_keys(A: np.ndarray) -> np.ndarray:
    A = np.ascontiguousarray(A)
    return A.view(np.dtype((np.void, A.dtype.itemsize * A.shape[1]))).ravel()


def row_permutations(H: np.ndarray, mats) -> list:
    """The permutations of the rows of H (vectors up to sign) induced by the matrices acting on row vectors."""
    keys = row_keys(H)
    order = np.argsort(keys)
    perms = []
    for M in mats:
        img = row_keys(up_to_sign(H @ M))
        pos = np.searchsorted(keys[order], img)
        assert (keys[order][pos] == img).all()
        perms.append(order[pos])
    return perms


def orbit_labels(perms, n: int) -> np.ndarray:
    """The orbits on range(n) of the group generated by the permutations (numpy arrays): the label of a point is
    the smallest point of its orbit."""
    lab = np.arange(n)
    while True:
        new = lab[lab]
        for p in perms:
            np.minimum(new, new[p], out=new)
        if (new == lab).all():
            return lab
        lab = new


def stabilizer_permutations(x: int, perms, limit: int = SCHREIER, seed: int = 0):
    """(generators, the size of the orbit of x): Schreier generators t_y g t_z^(-1) (z = g(y), t_y the element of
    the transversal mapping x to y) of the stabilizer of the point x in the group generated by the permutations;
    if there are more than limit of them, a random subset, which generates a subgroup of the stabilizer."""
    n = len(perms[0])
    trans, queue, found = {x: np.arange(n)}, [x], {}
    while queue:
        y = queue.pop(0)
        for g in perms:
            z, t = int(g[y]), g[trans[y]]            # first t_y, then g
            if z not in trans:
                trans[z] = t
                queue.append(z)
                continue
            inv = np.empty(n, dtype=np.int64)
            inv[trans[z]] = np.arange(n)
            s = inv[t]
            if (s != np.arange(n)).any():
                found.setdefault(s.tobytes(), s)
    gens = list(found.values())
    if len(gens) > limit:
        gens = [gens[i] for i in np.random.default_rng(seed).choice(len(gens), limit, replace=False)]
    return gens, len(trans)


def flats_over(H: np.ndarray, h0: int, h1: int):
    """The flats of rank 3 of the central arrangement of the hyperplanes orthogonal to the rows of H containing the
    flat Y of the rows h0, h1 (independent): (labels, the label of Y), the label of a row being the number of the
    flat it spans with Y (Y itself for the rows of Y). The rows are reduced modulo Y exactly (two coordinates are
    eliminated) and compared up to proportionality."""
    a, b = H[h0], H[h1]
    i = int(np.flatnonzero(a)[0])
    minors = a[i] * b - a * b[i]
    j = int(np.flatnonzero(minors)[0])
    V = int(minors[j]) * H - np.outer(H[:, i] * b[j] - H[:, j] * b[i], a) - np.outer(a[i] * H[:, j] - a[j] * H[:, i], b)
    assert not V[:, i].any() and not V[:, j].any()
    zero = ~V.any(axis=1)
    g = np.gcd.reduce(V, axis=1)
    g[zero] = 1
    lab = np.unique(up_to_sign(V // g[:, None]), axis=0, return_inverse=True)[1].ravel()
    assert len(set(lab[zero].tolist())) == 1
    return lab, int(lab[zero][0])


def flag_types(H: np.ndarray, P: np.ndarray, h0: int, h1: int):
    """For the flag (the hyperplane h0, the flat Y of rank 2 of h0 and h1) of the arrangement of the rows of H with
    the matrix P of the absolute values of their products: the number m_Y of the hyperplanes of Y, and for the
    flats Z of rank 3 containing Y the different rows (m, p, p2, k, k2) with their multiplicities: m is the number
    of the hyperplanes of Z, p and p2 the numbers of their pairs with |product| <= 1 and = 2, and k, k2 the numbers
    of such pairs with the hyperplane h0."""
    lab, y = flats_over(H, h0, h1)
    Y, rest = np.flatnonzero(lab == y), np.flatnonzero(lab != y)
    labs, n = lab[rest], int(lab.max()) + 1
    size = np.bincount(labs, minlength=n)
    PY = P[np.ix_(Y, rest)]                                         # the pairs (a hyperplane of Y, another one)
    p2 = np.bincount(labs, weights=(PY == 2).sum(axis=0), minlength=n)
    p = np.bincount(labs, weights=(PY <= 1).sum(axis=0), minlength=n)
    k2 = np.bincount(labs, weights=P[h0, rest] == 2, minlength=n)
    k = np.bincount(labs, weights=P[h0, rest] <= 1, minlength=n)
    o = np.argsort(labs, kind="stable")                             # the pairs outside Y
    rs, ls = rest[o], labs[o]
    for d in range(1, int(size.max())):
        same = ls[:-d] == ls[d:]
        products = P[rs[:-d][same], rs[d:][same]]
        p2 += np.bincount(ls[:-d][same], weights=products == 2, minlength=n)
        p += np.bincount(ls[:-d][same], weights=products <= 1, minlength=n)
    inside = P[np.ix_(Y, Y)][np.triu_indices(len(Y), 1)]            # the pairs in Y
    with_h0 = P[h0, Y[Y != h0]]
    rows = np.stack([size + len(Y), p + (inside <= 1).sum(), p2 + (inside == 2).sum(),
                     k + (with_h0 <= 1).sum(), k2 + (with_h0 == 2).sum()], axis=1).astype(np.int64)
    types, mult = np.unique(rows[np.arange(n) != y], axis=0, return_counts=True)
    return len(Y), types.tolist(), mult.tolist()


def rank3_flats(S: Setup, H: np.ndarray) -> dict:
    """The flats of rank 3 of the arrangement A_c of the hyperplanes orthogonal to the rows of H (the vectors of
    square -4 orthogonal to the centre of C, up to sign), counted exactly with the help of Sym(C).

    Sym(C) permutes the hyperplanes. Let h0 run over representatives of its orbits, and h1 over representatives of
    the orbits on the other hyperplanes of a subgroup K of the stabilizer of h0 (generated by some Schreier
    generators): the ordered pairs of different hyperplanes are the images of the pairs (h0, h1), each of which
    represents |orbit of h0| |K h1| of them. A flag (a hyperplane H_0, a flat Y of rank 2 in it) is given by
    m_Y - 1 such pairs, m_Y being the number of the hyperplanes containing Y, so (h0, h1) represents
    |orbit of h0| |K h1| / (m_Y - 1) flags. For each of the pairs the flats Z of rank 3 containing Y are found
    (flats_over). A flat Z of rank 3 lies in m_Z n(H_0) flags, summed over its hyperplanes H_0, where n(H_0) is the
    number of the flats of rank 2 between Z and H_0: the other hyperplanes of Z with |product with H_0| <= 1 give
    one of them each, and those with |product| = 2 are paired (models(): a flat of rank 2 lies in 2 or 3
    hyperplanes). So the number of the flats Z of a given type is the sum of 1 / (m_Z n(h0)) over the flags.

    The Möbius function of a flat Z of rank 3 with m hyperplanes, p pairs of them with |product| <= 1 and p2 pairs
    with |product| = 2 is mu(Z) = -(1 - m + p + 2 p2 / 3): the flats of rank 2 containing Z are the p pairs
    (mu = 1) and the p2 / 3 triples (mu = 2). The number of the independent triples of hyperplanes of Z is
    binomial(m, 3) - p2 / 3.

    Returns {"flags": the number of the pairs (h0, h1), "orbits": the sizes of the orbits of Sym(C) on the
    hyperplanes, "w_2": the number w_2 = sum of |mu(Y)| found from the flags, "types": {(m, p, p2): the number of
    the flats of rank 3 of this type}} (the numbers are Fractions: they must be integers)."""
    N = len(H)
    P = np.empty((N, N), dtype=np.int8)
    GH = H @ S.G
    for i in range(0, N, 1000):
        P[i:i + 1000] = np.abs(H[i:i + 1000] @ GH.T)
    perms = row_permutations(H, [M for _, M in S.raw_generators])
    lab = orbit_labels(perms, N)
    sizes = np.bincount(lab, minlength=N)
    types, w2, flags = collections.Counter(), Fraction(0), 0
    for h0 in np.flatnonzero(lab == np.arange(N)).tolist():
        gens, size = stabilizer_permutations(h0, perms)
        assert size == sizes[h0]
        lab2 = orbit_labels(gens, N) if gens else np.arange(N)
        sizes2 = np.bincount(lab2, minlength=N)
        for h1 in np.flatnonzero(lab2 == np.arange(N)).tolist():
            if h1 == h0:
                continue
            flags += 1
            m_Y, rows, mult = flag_types(H, P, h0, h1)
            weight = Fraction(int(sizes[h0]) * int(sizes2[h1]), m_Y - 1)
            w2 += weight * Fraction(m_Y - 1, m_Y)               # a flat Y lies in m_Y flags, |mu(Y)| = m_Y - 1
            for (m, p, p2, k, k2), n in zip(rows, mult):
                types[(m, p, p2)] += weight * n / (m * (k + Fraction(k2, 2)))
    return {"flags": flags, "orbits": sorted(sizes[sizes > 0].tolist()), "w_2": w2, "types": dict(types)}


def models(S: Setup) -> dict:
    """The number of the birational models of X up to isomorphism.

    The birational models X' of X correspond to the Kähler-type chambers in the movable cone (the chambers of the
    MBM hyperplanes), and X' = X'' iff the chambers are in one orbit of Bir(X) ([M], Thm. 1.3). Every orbit meets
    C, two chambers in C are in one orbit iff they are in one orbit of Gamma_C, and Gamma_C acts freely on them
    (step 5). So the number of the models is exactly n_C / |Gamma_C| = n_C / 120960, where n_C is the number of
    the chambers in C. It is finite: C has finite volume, and at a cusp the hyperplanes through it cut the compact
    section of C by a horosphere into finitely many pieces (the others do not meet the horoball).

    Lower bounds: the chambers whose closures contain the centre c of C. They are the regions of the central
    arrangement A_c of the N = 10416 hyperplanes r^perp, r of square -4 orthogonal to c (step 2), in R^21, and by
    Zaslavsky's theorem their number is N_c = w_0 + ... + w_21 = 2 (w_20 + w_18 + ...), w_j being the Whitney
    numbers of A_c (see lattice.vinberg.arrangement). These chambers are compact (step 7): their models have no
    Lagrangian fibrations.
      - Exactly: two of the vectors r, r' span a negative definite lattice P, so |(r, r')| <= 3, and 3 is
        excluded, as r -+ r' would have square -2. P is primitive in R (an overlattice of index 2 would contain
        r / 2, r' / 2 or (r + r') / 2, of square -1, -2 or -3: R is even and has no vector of square -2 orthogonal
        to c), so the flat of codimension 2 lies in the 2 hyperplanes if (r, r') = 0, +-1, and in 3 of them if
        (r, r') = +-2 (the third one is r -+ r'). Hence w_2 = P_0 + P_1 + 2 P_2 / 3, where P_k is the number of
        the pairs of hyperplanes with |(r, r')| = k. The flats of rank 3 are counted by rank3_flats (the orbits
        of Sym(C) on the flags): they have 3, 4, 5 or 6 hyperplanes, and w_3 = sum |mu(Z)| = 175718769240. The
        section of A_c by a generic k-space has the Whitney numbers w_0, ..., w_(k-1) and the last one given by
        sum (-1)^j w_j = 0, and it has at most N_c regions; k = 3, 4 give N_c >= 2 (1 + w_2) and
        N_c >= 2 (w_1 + w_3).
      - A_c is not free: the characteristic polynomial t^21 - w_1 t^20 + w_2 t^19 - ... of a free arrangement
        has the roots d_1, ..., d_21 in Z (Terao), but real roots would give
        w_1^2 - 2 w_2 = sum d_i^2 >= w_1^2 / 21. In particular A_c is not a reflection arrangement.
      - Statistically: w_18, ..., w_21 are estimated by whitney_samples (random descents in the tree of the NBC
        sets; the estimates are unbiased, with heavy tails), which gives N_c up to the terms w_16 + w_14 + ... of
        relative size 10^-4. The method is tested here on w_2 and w_3, known exactly, and on the relation
        w_21 - w_20 + w_19 - ... = 0. A separate run with 40000 samples for each level gave
        w_21 = 1.351(11), w_20 = 1.358(11) * 10^58, w_19 = 1.651(9) * 10^56, w_18 = 1.082(5) * 10^54,
        w_17 = 4.94(2) * 10^51, w_16 = 1.765(5) * 10^49 (w_21 - w_20 + w_19 - ... = 1.0(1.6) * 10^56), so
        N_c = 2.73(2) * 10^58 and N_c / 120960 = 2.3 * 10^53. For comparison, 10416 hyperplanes in general
        position in R^21 have 2 (binomial(10415, 20) + binomial(10415, 19) + ...) = 1.8 * 10^62 regions.
    This counts only a part of the chambers in C (e.g. not those with cusps, as the chamber of step 4), so the
    result is a lower bound for the number of the models; no upper bound of comparable size is computed."""
    print("\nStep 8. The number of the birational models")
    res = {}
    X = S.centre4
    H = X[X[np.arange(len(X)), (X != 0).argmax(axis=1)] > 0]
    N, order = len(H), S.order // 2
    GH = H @ S.G
    counts = np.zeros(5, dtype=np.int64)
    for k in range(0, N, 1000):
        counts += np.bincount(np.abs(H[k:k + 1000] @ GH.T).ravel(), minlength=5)[:5]
    counts[4] -= N
    P0, P1, P2, P3, P4 = (int(x) // 2 for x in counts)
    check(f"the {N} hyperplanes through the centre of C span R^21; the products of their vectors are 0, +-1, +-2",
          2 * N == len(X) and fl.fmpz_mat(H.tolist()).rank() == 21 and (P3, P4) == (0, 0)
          and P0 + P1 + P2 == N * (N - 1) // 2 and P2 % 3 == 0)
    w2 = P0 + P1 + 2 * P2 // 3
    print(f"    pairs of hyperplanes with |(r, r')| = 0, 1, 2: {P0}, {P1}, {P2}; w_2 = {w2}")
    check("the characteristic polynomial of A_c has non-real roots (w_1^2 - 2 w_2 < w_1^2 / 21): A_c is not free",
          21 * (N * N - 2 * w2) < N * N)
    # The flats of rank 3 and w_3
    flats = rank3_flats(S, H)
    integral = flats["w_2"].denominator == 1 and all(n.denominator == 1 and p2 % 3 == 0
                                                     for (m, p, p2), n in flats["types"].items())
    table = [{"hyperplanes": m, "pairs with |product| <= 1": p, "pairs with |product| = 2": p2, "flats": int(n),
              "|mu|": 1 - m + p + 2 * p2 // 3, "independent triples": math.comb(m, 3) - p2 // 3}
             for (m, p, p2), n in sorted(flats["types"].items())] if integral else []
    w3 = sum(row["flats"] * row["|mu|"] for row in table)
    triples = sum(row["flats"] * row["independent triples"] for row in table)
    print(f"    orbits of Sym(C) on the hyperplanes: {flats['orbits']}; {flats['flags']} representatives of the "
          f"flags\n    flats of rank 3 (hyperplanes, pairs with |product| <= 1, pairs with |product| = 2):")
    for row in table:
        print(f"      ({row['hyperplanes']}, {row['pairs with |product| <= 1']}, {row['pairs with |product| = 2']}): "
              f"{row['flats']} flats, |mu| = {row['|mu|']}")
    check("the count of the flags is exact (integers), and it gives the same w_2",
          integral and flats["w_2"] == w2 and sum(flats["orbits"]) == N)
    check("the independent triples of hyperplanes in the flats of rank 3: binomial(N, 3) - P_2 / 3 in all",
          integral and triples == math.comb(N, 3) - P2 // 3)
    check("the flats of rank 3 have 3, 4, 5 or 6 hyperplanes, and w_3 = 175718769240",
          [(row["hyperplanes"], row["|mu|"]) for row in table] == [(3, 1), (4, 2), (5, 4), (6, 6)]
          and w3 == 175718769240)
    bound3, bound = 2 * (1 + w2), 2 * (N + w3)
    res.update({"hyperplanes through the centre": N, "pairs with |product| = 0, 1, 2": [P0, P1, P2], "w_2": w2,
                "orbits of Sym(C) on the hyperplanes": flats["orbits"], "flags": flats["flags"],
                "flats of rank 3": table, "number of the flats of rank 3": sum(row["flats"] for row in table),
                "w_3": w3, "chambers at the centre, at least (generic 3-space)": bound3,
                "chambers at the centre, at least": bound, "models, at least": -(-bound // order)})
    print(f"    w_3 = {w3}\n    => at least 2 (w_1 + w_3) = {bound} chambers at the centre of C (2 (1 + w_2) = {bound3}"
          f"), and at least\n       {-(-bound // order)} birational models of X up to isomorphism")
    est = {}
    for level, samples in sorted(SAMPLES.items()):
        x = whitney_samples(H, level, samples, seed=level)
        est[level] = (float(x.mean()), float(x.std() / math.sqrt(samples)))
        print(f"    w_{level:<2d} = {est[level][0]:.3e} +- {est[level][1]:.1e}  ({samples} samples)")
    res["sampled Whitney numbers (mean, standard error)"] = {str(k): list(v) for k, v in est.items()}
    check("the sampled w_2 and w_3 agree with the exact ones (within 1% and 4 standard errors)",
          all(abs(est[k][0] - w) <= min(0.01 * w, 4 * est[k][1]) for k, w in ((2, w2), (3, w3))))
    euler = est[21][0] - est[20][0] + est[19][0] - est[18][0]
    error = math.sqrt(sum(est[k][1] ** 2 for k in (18, 19, 20, 21)))
    check("the sampled w_21 - w_20 + w_19 - w_18 vanishes within 3 standard errors", abs(euler) <= 3 * error)
    total = 2 * (est[20][0] + est[18][0])
    error = 2 * math.sqrt(est[20][1] ** 2 + est[18][1] ** 2)
    generic = 2 * sum(math.comb(N - 1, j) for j in range(21))
    res.update({"chambers at the centre, estimated": total, "standard error": error,
                "regions of 10416 hyperplanes in general position": float(generic),
                "models with a chamber at the centre, estimated": total / order})
    print(f"    => about {total:.1e} (+- {error:.0e}) chambers at the centre of C (general position: {generic:.1e}):\n"
          f"       about {total / order:.0e} birational models of X up to isomorphism have Kähler cones with the "
          f"centre of C in the closure;\n       the number of all the models is n_C / {order}, n_C >= this number of "
          f"chambers")
    return res


# =====================================================================================================================
# Step 9: the known constructions
# =====================================================================================================================
def known_constructions(S: Setup, cusp_list) -> dict:
    """Is a birational model of X one of the known manifolds of OG10 type?

    A birational map of hyperkähler manifolds induces a Hodge isometry of H^2 preserving the divisibilities, so the
    following properties of NS do not depend on the model.

    (a) Moduli spaces. Let X' be the symplectic resolution of a moduli space M_v(S, H) of sheaves on a K3 surface
    (v = 2 w, w^2 = 2: O'Grady's examples; [MO], Thm. 1.1, Ex. 1.3 and 1.4), or of Bridgeland stable objects of the
    class 2 lambda_0 in the Kuznetsov component of a smooth cubic fourfold V (Li-Pertusi-Zhao; [MO], Sect. 6.2).
    The class of the exceptional divisor is algebraic of square -6 and divisibility 3 ([MO], Ex. 1.3 and the proof
    of Prop. 6.4). A primitive class of NS(X) = R has divisibility 1 in L (step 2; simply: its divisibility in L
    divides that in R, which divides the exponent 2 of A_R). So no birational model of X is such a resolution, nor
       - the manifold M~_S(0, 2H, -4), which is birational to the component of the moduli space of atomic sheaves
         on a manifold of K3^[2] type studied in [B], Thm. 1.3 (for any K3 surface S of degree 2);
       - a twisted intermediate Jacobian fibration X_V^t of a smooth cubic fourfold V: it is birational to the
         manifold of Li-Pertusi-Zhao ([MO], Sect. 6.2; NS contains U(3) = <T, b>, [MO], Lemma 6.2).

    (b) The intermediate Jacobian fibration J(V) -> P^5 of a smooth cubic fourfold V ([LSV], Main Theorem, for a
    general V; Saccà for every smooth V, see [MO], Sect. 6.1). NS(J(V)) contains U = <Theta, b>, b the class of the
    fibration ([MO], Lemma 6.2), and U^perp is Hodge isometric to H^4(V, Z)_prim with the sign changed (the
    untwisted counterpart of [MO], Cor. 6.5; [LSV] states that the transcendental cohomology of J(V) contains that
    of V). If a birational model of X were J(V), then b would be a primitive isotropic class in the closure of the
    movable cone: up to Bir(X), one of the cusps e of C (step 7), and the lattice of the algebraic classes of
    H^4(V, Z)_prim would be U^perp = e^perp / e = N_e with the sign changed. Every N_e contains vectors of square -2,
    but the primitive algebraic lattice of a smooth cubic fourfold has no vectors of square 2 (the periods of the
    smooth cubics avoid the hyperplanes of the 'short roots', the divisor C_6 of the nodal cubics: Voisin, Laza,
    Looijenga; the result is not in the bibliography folder). So no birational model of X is J(V) with V smooth.
    The same excludes the moduli component of [B] over the variety of lines F(V), expected to be birational to J(V).

    (c) Singular cubics. For each of the 18 classes of cusps, M_e = e^perp_L / e is isometric to H^4(V, Z)_prim(-1)
    with the algebraic part N_e and the transcendental part T, and N_e has no vectors of square -6 and divisibility
    3 (the 'long roots', the divisor C_2 of the determinantal cubic). By Laza's description of the image of the
    period map (not in the folder), such a period is that of a unique cubic fourfold V_e with ADE singularities, of
    the types of the root system of N_e; its total Milnor number is 18, 19 or 20, and 20 is the maximum for a
    cubic fourfold with a period (the rank of the algebraic part). So the Lagrangian fibration of the models of X
    at the cusp e is expected to be a compactification of the intermediate Jacobian fibration of the hyperplane
    sections of V_e, and X is a limit of the manifolds of [LSV]; this is a prediction of the Hodge structures, not
    a proven statement."""
    print("\nStep 9. The known constructions")
    res = {}
    detR, detT = abs(int(fl.fmpz_mat(S.R.A.tolist()).det())), abs(int(fl.fmpz_mat(S.T.A.tolist()).det()))
    check("|A_R| = 4 is prime to 3: no primitive class of NS(X) has divisibility 3 in L (while |A_T| = 12)",
          (detR, detT) == (4, 12))
    res["an algebraic class of divisibility 3"] = False
    print("    => no birational model of X is a resolution of a moduli space of sheaves on a K3 surface or of objects "
          "of the\n       Kuznetsov component of a cubic fourfold (these have an algebraic class of square -6 and "
          "divisibility 3):\n       neither O'Grady's examples, nor the model of Bottini's Thm. 1.3, nor a twisted "
          "intermediate Jacobian fibration")
    check("for every isotropic class e of the movable cone, e^perp / e has vectors of square -2: U^perp is not the "
          "primitive algebraic lattice of a smooth cubic fourfold for any U in NS(X)",
          len(cusp_list) == 18 and all(c["number of roots"] > 0 for c in cusp_list))
    res["the intermediate Jacobian fibration of a smooth cubic fourfold"] = False
    print("    => no birational model of X is the Laza-Saccà-Voisin compactification J(V) of a smooth cubic fourfold V")
    table = [{"cusp": c["vector"], "singularities of the cubic fourfold": c["roots of N_e"],
              "total Milnor number": c["rank of the roots"], "orbits of Bir(X)": c["orbits of Bir(X)"]}
             for c in cusp_list]
    check("the root systems of the N_e have ranks 18, 19, 20 (the total Milnor numbers of the cubics V_e)",
          {t["total Milnor number"] for t in table} == {18, 19, 20})
    res["cubic fourfolds with ADE singularities with the periods e^perp / e"] = table
    print("    the periods e^perp_L / e are those of cubic fourfolds V_e with ADE singularities (Laza's theorem), of "
          "the types:")
    for mu in (20, 19, 18):
        print(f"      total Milnor number {mu}: " + ", ".join(t["singularities of the cubic fourfold"].replace(" ", "")
                                                               for t in table if t["total Milnor number"] == mu))
    print("    => the Lagrangian fibrations of the models of X are expected to compactify the intermediate Jacobian "
          "fibrations\n       of these 18 singular cubic fourfolds (a single D_20 point for the chamber of step 4)")
    return res


# =====================================================================================================================
# Step 10: the cusps of one Kähler-type chamber
# =====================================================================================================================

def orbit_vectors(v, mats) -> np.ndarray:
    """The orbit of the integer vector v under the group generated by the matrices mats, acting on rows (as rows)."""
    def keys(A):
        A = np.ascontiguousarray(A)
        return A.view(np.dtype((np.void, A.dtype.itemsize * A.shape[1]))).ravel()

    seen = I64([v])
    frontier = seen
    while len(frontier):
        new = np.unique(np.concatenate([frontier @ M for M in mats]), axis=0)
        frontier = new[~np.isin(keys(new), keys(seen))]
        seen = np.concatenate([seen, frontier])
    return seen


def cusp_frame(S: Setup, e, f=None):
    """(f, B) for a primitive isotropic e in R: an isotropic f in R with (e, f) = 1 (the given one, or any), and an
    LLL-reduced basis B (rows) of N = <e, f>^perp, isometric to e^perp / e; R = <e, f> + N."""
    e = I64(e)
    if f is None:
        dual, a = S.R.dual_vec(imat(e.tolist()))
        f = I64([int(x) for x in dual])
        f = f - (int(f @ S.G @ f) // 2) * e
    f = I64(f)
    if (int(e @ S.G @ e), int(f @ S.G @ f), int(e @ S.G @ f)) != (0, 0, 1):
        raise ValueError("e and f must be isotropic with (e, f) = 1")
    B = lll_negative_definite(S.R, S.R.complement([imat(e.tolist()), imat(f.tolist())]))
    return f, I64([[int(x) for x in row] for row in B])


def nearest_plane(Q: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Babai's rounding: for each row y of Y (coordinates in a basis with the positive definite Gram matrix Q) an
    integer vector close to y (not always the closest one)."""
    n = len(Q)
    T = np.linalg.cholesky(Q).T  # Q = T^t T, T upper triangular
    U = np.zeros_like(Y)
    for i in range(n - 1, -1, -1):
        U[:, i] = np.round(Y[:, i] + (Y[:, i + 1:] - U[:, i + 1:]) @ T[i, i + 1:] / T[i, i])
    return U


def separating_vectors(S: Setup, e, X: np.ndarray) -> np.ndarray:
    """For a cusp e and the rows x of X, primitive isotropic vectors of the closed future cone with (e, x) >= 2:
    for each x a vector r of square -4 or -2 (as rows) that is a candidate for (r, e) > 0 > (r, x); the caller
    verifies it.

    R = <e, f> + N (cusp_frame), x = alpha e + m f + v with m = (e, x) and v in N, and r = k e + f + u, u in N, has
    square -4 iff k = (|u|^2 - 4) / 2 (| | is the norm of N with the sign changed); then (r, e) = 1 and
    (r, x) = m (|u - v / m|^2 - 4) / 2. So r separates e from x iff u is at a distance < 2 from the point v / m of
    N x Q. The vector u is found by Babai's rounding, improved while possible by the vectors of norm 2 and 4 of N.
    For m = 2, r = x - e has square -4, (r, e) = 2 and (r, x) = -2."""
    e, G = I64(e), S.G
    f, B = cusp_frame(S, e)
    Q = -(B @ G @ B.T)
    Qf = Q.astype(float)
    m = X @ G @ e
    V = X - np.outer(X @ G @ f, e) - np.outer(m, f)
    C = np.round((V @ G @ B.T) @ np.linalg.inv(-Qf)).astype(np.int64)  # the coordinates of v in the basis B
    if not (C @ B == V).all():
        raise ArithmeticError("the coordinates in the frame of the cusp are not integers")
    Y = C / np.maximum(m, 1)[:, None]
    U = nearest_plane(Qf, Y).astype(np.int64)
    D = Y - U
    far = np.flatnonzero(np.einsum('ij,jk,ik->i', D, Qf, D) >= 4 - 1e-6)
    if len(far):
        N = Lattice(len(B), (-Q).tolist())
        short = np.concatenate([short_vectors(N, 2), short_vectors(N, 4)])
        norms = np.einsum('ij,jk,ik->i', short, Q, short).astype(float)
        for start in range(0, len(far), 256):
            rows = far[start:start + 256]
            while len(rows):
                D = Y[rows] - U[rows]
                change = norms[None, :] - 2 * (D @ Qf) @ short.T  # |D - s|^2 - |D|^2 for the short vectors s
                best = change.argmin(axis=1)
                gain = change[np.arange(len(rows)), best] < -1e-9
                U[rows[gain]] += short[best[gain]]
                D = Y[rows] - U[rows]
                rows = rows[gain & (np.einsum('ij,jk,ik->i', D, Qf, D) >= 4 - 1e-6)]
    R = np.outer((np.einsum('ij,jk,ik->i', U, Q, U) - 4) // 2, e) + f[None, :] + U @ B
    R[m == 2] = X[m == 2] - e[None, :]
    return R


def fibrations(S: Setup, ordered: bool = False) -> dict:
    """Two cusps of C never lie in the closure of one Kähler-type chamber: every birational model of X has at most
    one Lagrangian fibration.

    A Kähler-type chamber K in C is convex, so two cusps e, e' of C lie in its closure iff the segment between
    them does: iff no MBM hyperplane r^perp separates them strictly, (r, e) > 0 > (r, e'). The isotropic classes in
    the closure of K are cusps of C, and the nef isotropic classes of the model X_K are the classes of its
    Lagrangian fibrations (step 7). The condition is invariant under Sym(C), so it is enough to take for e the
    representatives of the 18 orbits, and for e' the cusps of its orbit and of the later ones (with ordered=True:
    all the cusps, which shows that r can be chosen with (r, e) = 1 for every e, and takes three times longer).

    For every such pair a separating vector r is found (separating_vectors) and verified in integers:
    (e, e') >= 2; for (e, e') = 2, r = e' - e has square -4; for (e, e') >= 3 there is r of square -4 with
    (r, e) = 1 and (r, e') < 0. In the half-space model at e (see cusp_chambers) this says that every cusp of C
    other than e is a point of N_e x Q at a distance < 2 from the lattice N_e. Should the search fail for a pair,
    all the vectors crossing the segment are computed (edge_crossing_vectors), which decides the question."""
    print("\nStep 10. The cusps of one Kähler-type chamber")
    res = {}
    G, R = S.G, S.R
    mats = [M for _, M in S.raw_generators]
    reps = [I64(r["vector"]) for r in S.reps if r["ideal"]]
    orbits = [orbit_vectors(e, mats) for e in reps]
    total = sum(len(o) for o in orbits)
    check(f"the orbits of the {len(reps)} representatives are the {total} cusps of C",
          total == S.counts["cusps"] and [len(o) for o in orbits] == [r["orbit"] for r in S.reps if r["ideal"]])
    pairs = lowest = 0
    ok_product = ok_unit = True
    free, squares, table = [], collections.Counter(), []
    for k, e in enumerate(reps):
        X = np.concatenate(orbits if ordered else orbits[k:])
        m = X @ G @ e
        ok_product &= int((m == 0).sum()) == 1 and int(m[m != 0].min()) >= 2
        X, m = X[m != 0], m[m != 0]
        Rs = separating_vectors(S, e, X)
        RG = Rs @ G
        sq, a, b = np.einsum('ij,ij->i', RG, Rs), RG @ e, np.einsum('ij,ij->i', RG, X)
        good = ((sq == -4) | (sq == -2)) & (a > 0) & (b < 0)
        ok_unit &= bool(((a == 1) | (m == 2))[good].all())
        for i in np.flatnonzero(~good):  # not found by the rounding: the complete search
            crossing = edge_crossing_vectors(R, imat(e.tolist()), imat(X[i].tolist()), [2, 4])
            if not crossing:
                free.append({"cusp": e.tolist(), "other cusp": X[i].tolist(), "product": int(m[i])})
        squares.update(int(x) for x in np.unique(sq[good]))
        pairs += len(X)
        lowest += int((m == 2).sum())
        table.append({"cusp": e.tolist(), "pairs": len(X), "with (e, e') = 2": int((m == 2).sum()),
                      "largest (e, e')": int(m.max()), "found by the rounding": int(good.sum())})
    res.update({"pairs of cusps tested": pairs, "pairs with (e, e') = 2": lowest, "classes": table,
                "pairs not separated by an MBM hyperplane": free})
    check("(e, e') >= 2 for any two cusps e, e' of C", ok_product)
    check(f"any two cusps of C are strictly separated by an MBM hyperplane ({pairs} pairs: all "
          f"{'the ordered pairs ' if ordered else ''}up to Sym(C))", not free)
    check("the separating vector: e' - e if (e, e') = 2, and a vector r of square -4 with (r, e) = 1, (r, e') < 0 "
          "otherwise", ok_unit and sum(t["found by the rounding"] for t in table) == pairs and set(squares) == {-4})
    largest = max(t["largest (e, e')"] for t in table)
    res["largest (e, e')"] = largest
    print(f"    {pairs} pairs of cusps (e a representative of an orbit, e' "
          f"{'any other cusp' if ordered else 'in the same or in a later orbit'}): "
          f"{lowest} with (e, e') = 2,\n    the largest product is {largest}; a separating vector of square -4 "
          f"is found for each of them")
    print("    => the closure of a Kähler-type chamber contains at most one cusp:\n"
          "       every birational model of X has at most one Lagrangian fibration")
    return res


# =====================================================================================================================
# Step 11: a Kähler-type chamber at every cusp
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
    the affine diagram of step 7). So there are finitely many of them, as many as the cells of A_e in P_e.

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
    step 8: a separate run with 2000 samples for each class is recorded in CUSP_ESTIMATES and used in the table
    (w_20 = 10^65 to 10^66, with standard errors of 3 to 7%; w_18 / w_20 is about 0.004), and a few samples are
    taken here for comparison (the order of magnitude only). These are the chambers at one vertex of the alcove,
    a part of the chambers at the cusp; the birational models they give are pairwise non-isomorphic up to the
    stabilizer of e in Gamma_C, of order at most 2880."""
    print("\nStep 11. A Kähler-type chamber at every cusp")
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


# =====================================================================================================================
# Step 12: the lattice of the centre of C
# =====================================================================================================================
S_GRAM = [[6, 4, 4], [4, 6, 4], [4, 4, 6]]      # the lattice S of centre_lattice()


def discriminant_matrix(D: DiscForm, T) -> tuple:
    """The action on the discriminant group of the isometry of the lattice with the matrix T (on row vectors): the
    images of the nontrivial generators in their coordinates, modulo the orders (as in DiscForm.automorphisms)."""
    n, m = D.rank, len(D.ord)
    X = D.dual * fl.fmpq_mat(fl.fmpz_mat([[int(x) for x in row] for row in T])) * D.dual.inv()
    assert all(x.denom() == 1 for x in X.entries())
    return tuple(tuple(int(X[i, j].numer()) % D.ord[j - n + m] for j in range(n - m, n)) for i in range(n - m, n))


def centre_lattice(S: Setup) -> dict:
    """The lattice M = (c^perp in R)(-1) of the centre c of C: positive definite of rank 21, spanned by its 20832
    vectors of norm 4 (the MBM classes of A_c, models()).

    1. M is the orthogonal complement in the Leech lattice of a sublattice S with the Gram matrix S_GRAM (6 on the
       diagonal, 4 off it). Here: M + S has an even unimodular overlattice N in which M and S are primitive, and N
       has no vectors of norm 2, so N is the Leech lattice (Conway; N has 196560 vectors of norm 4) and M = S^perp.
       This is how R and C appear in Borcherds, Automorphism groups of Lorentzian lattices, Example 5: R(-1) is the
       orthogonal complement of a root lattice D_4 in II_(25,1) = Leech + U spanned by 4 Leech roots
       (lambda_i, 1, |lambda_i|^2 / 2 - 1), c is the projection of the Weyl vector w = (0, 0, 1) (of norm
       |rho(D_4)|^2 = 14), and c^perp = D_4^perp in w^perp = {(v, 0, (v, lambda_0)): v orthogonal to the
       lambda_i - lambda_0}; the differences mu_i = lambda_i - lambda_0 (lambda_0 the central node) have norm 6
       and products (6 + 6 - 4) / 2 = 4.
    2. O(M) = Sym(C) x {+-1}, of order 483840. R is the overlattice of M(-1) + <c> with the glue subgroup of order
       14 generated by (h, c / 14), h the class in A_M of the projection of a vector x with (x, c) = 1. Every
       element of O(q_M) (there are 12) maps h to +-h, so every isometry g of M extends, together with +-1 on
       <c>, to an isometry of R mapping c to +-c; the isometries of R fixing c are in O^+(R) = W x| Sym(C) and
       preserve C, as c is inside it. So (R, c) is determined by M, and O(M) -> O(q_M) is onto with the kernel
       Sym_0(C) = L_3(4).2 (the generators of Sym(C) and -1 generate O(q_M); those of Sym_0(C) act trivially).
    3. O(S) has order 12 and maps isomorphically onto O(q_S). As the Leech lattice is the graph of an anti-isometry
       of A_M and A_S, its isometries preserving S are the pairs (g, g') in O(M) x O(S) with the same action on
       the discriminant group: the stabilizer of S in Co_0 is O(M), the pointwise stabilizer G is Sym_0(C), of
       order 40320, and S is the lattice of the vectors fixed by G (Sym_0(C) fixes no vector of M,
       hodge_monodromy()). In the classification of such lattices by Höhn and Mason (The 290 fixed-point
       sublattices of the Leech lattice, Table 1) S is no. 171: rank 3, |G| = 40320, G = L_3(4).2, A_S of order 56
       not cyclic (the others of rank 3 with this order, no. 170 and 172, have A_S of order 84 and A_S = Z/56)."""
    print("\nStep 12. The lattice of the centre of C")
    res = {}
    G, c = S.G, S.centre
    B = lll_negative_definite(S.R, S.R.complement([imat(c.tolist())]))
    B = I64([[int(x) for x in row] for row in B])
    Q = -(B @ G @ B.T)
    M = Lattice(21, Q.tolist())
    D = DiscForm(M)
    m = len(D.ord)
    short = I64(FPSearch(Q.astype(float).tolist(), [0.0] * 21, 1.5, 6.5).search_all())
    theta = collections.Counter(((short @ Q) * short).sum(axis=1).tolist())
    with_walls = sorted(collections.Counter((int(S.gram_walls[i, i]), int(S.walls[i] @ G @ c))
                                            for i in range(len(S.walls))).items())
    res.update({"centre": c.tolist(), "square of the centre": int(c @ G @ c), "Gram matrix of M": Q.tolist(),
                "det M": M.disc, "A_M": D.ord, "vectors of M of norm 2, 4, 6": [theta[2], theta[4], theta[6]]})
    print(f"    M = (c^perp)(-1): det {res['det M']}, A_M = {' x '.join(f'Z/{d}' for d in D.ord)}, "
          f"{theta[4]} vectors of norm 4, {theta[6]} of norm 6")
    check("(c, c) = 14, (c, r) = 1 for the 42 walls of square -2 and 8 for the 168 walls of square -4",
          int(c @ G @ c) == 14 and with_walls == [((-4, 8), 168), ((-2, 1), 42)])
    check("M has determinant 56, A_M = (Z/2)^2 x Z/14, no vectors of norm 2, 20832 of norm 4 and 964364 of norm 6",
          M.disc == 56 and D.ord == [2, 2, 14] and (theta[2], theta[4], theta[6]) == (0, 20832, 964364)
          and fl.fmpz_mat(short[((short @ Q) * short).sum(axis=1) == 4].tolist()).snf()[20, 20] == 1)

    # --- the glue of M and <c>, and O(q_M) ---
    Qinv, Vinv = fl.fmpq_mat(fl.fmpz_mat(Q.tolist())).inv(), D.dual.inv()

    def glue_class(x):
        """The class in A_M of the projection of the vector x of R."""
        y = fl.fmpq_mat(fl.fmpz_mat([[-int(t) for t in B @ G @ x]])) * Qinv * Vinv
        assert all(t.denom() == 1 for t in y.entries())
        return tuple(int(y[0, 21 - m + j].numer()) % D.ord[j] for j in range(m))

    def times(k, u):
        return tuple((k * a) % d for a, d in zip(u, D.ord))

    def apply(u, U):
        return tuple(sum(u[i] * U[i][j] for i in range(m)) % D.ord[j] for j in range(m))

    def compose(U, V):
        return tuple(apply(row, V) for row in U)
    x1, d = S.R.dual_vec(imat(c.tolist()))
    h = glue_class(I64([int(t) for t in x1]))
    check("the image of R in A_M is generated by an element h of order 14: the class of x is (x, c) h",
          d == 1 and len({times(k, h) for k in range(14)}) == 14
          and all(glue_class(e) == times(int(e @ G @ c), h) for e in np.eye(22, dtype=np.int64)))
    auts = [tuple(tuple(int(x) % d for x, d in zip(row, D.ord)) for row in U.tolist()) for U in D.automorphisms()]
    res["|O(q_M)|"] = len(auts)
    check("O(q_M) has order 12, and its elements map h to +-h: O(M) = Sym(C) x {+-1}, of order 483840",
          len(auts) == 12 and all(apply(h, U) in (h, times(-1, h)) for U in auts))

    def on_M(mat):
        T = fl.fmpq_mat(fl.fmpz_mat((-(B @ mat @ G @ B.T)).tolist())) * Qinv
        assert all(t.denom() == 1 for t in T.entries())
        return [[int(t.numer()) for t in row] for row in T.tolist()]
    one = tuple(tuple(int(i == j) for j in range(m)) for i in range(m))
    images = [discriminant_matrix(D, on_M(g.mat)) for g in S.gens]

    def closure(gens):
        seen, queue = {one}, [one]
        while queue:
            U = queue.pop()
            for V in gens:
                W = compose(U, V)
                if W not in seen:
                    seen.add(W)
                    queue.append(W)
        return seen
    image, full = closure(images), closure(images + [tuple(times(-1, row) for row in one)])
    res["the image of Sym(C) in O(q_M)"] = len(image)
    check("Sym(C) and -1 generate O(q_M), the image of Sym(C) has order 6, and Sym_0(C) acts trivially on A_M",
          full == set(auts) and len(image) == 6
          and all(discriminant_matrix(D, on_M(g.mat)) == one for g in S.triv))

    # --- the lattice S ---
    gram = I64(S_GRAM)
    SL = Lattice(3, S_GRAM)
    DS = DiscForm(SL)
    box = [I64(v) for v in product(range(-3, 4), repeat=3)]
    six, four = [v for v in box if v @ gram @ v == 6], [v for v in box if v @ gram @ v == 4]
    OS = [np.array([a, b, e]) for a in six for b in six for e in six
          if a @ gram @ b == 4 and a @ gram @ e == 4 and b @ gram @ e == 4]
    res.update({"Gram matrix of S": S_GRAM, "A_S": DS.ord, "|O(S)|": len(OS),
                "vectors of S of norm 4, 6": [len(four), len(six)]})
    check("S: A_S = (Z/2)^2 x Z/14, and O(S), of order 12, maps isomorphically onto O(q_S)",
          DS.ord == [2, 2, 14] and len(OS) == 12 and len(DS.automorphisms()) == 12
          and len({discriminant_matrix(DS, A) for A in OS}) == 12)

    # --- the gluing of M and S ---
    DT = DiscForm(M + SL)
    leech = None
    for sub in DT.iter_max_isospaces("q"):
        if len(sub) + 1 != 56:
            continue
        N, E = DT.overlattice(sub, embedding=True, form="q")
        if Lattice.index(E[:21]) == 1 and Lattice.index(E[21:]) == 1:
            leech = N
            break
    ok = leech is not None
    if ok:
        A = np.array(leech.A.tolist(), dtype=object)
        P = lll_negative_definite(leech(-1), imat(np.eye(24, dtype=np.int64).tolist()))
        P = np.array([[int(x) for x in row] for row in P], dtype=object)
        A = (P @ A @ P.T).astype(np.int64)
        X = I64(FPSearch(A.astype(float).tolist(), [0.0] * 24, 1.5, 4.5).search_all())
        norms = collections.Counter(((X @ A) * X).sum(axis=1).tolist())
        res.update({"Gram matrix of the Leech lattice": A.tolist(),
                    "vectors of the overlattice of norm 2, 4": [norms[2], norms[4]]})
        ok = (leech.disc == 1 and all(int(A[i, i]) % 2 == 0 for i in range(24))
              and (norms[2], norms[4]) == (0, 196560))
    check("M + S has an even unimodular overlattice with M and S primitive, no vectors of norm 2 and 196560 of "
          "norm 4: the Leech lattice", ok)
    print("    => M is the orthogonal complement in the Leech lattice of S = [[6, 4, 4], [4, 6, 4], [4, 4, 6]], "
          "the lattice\n       of the vectors fixed by Sym_0(C) = L_3(4).2 (no. 171 of Höhn-Mason); "
          "O(M) = Sym(C) x {+-1}, of order 483840,\n       is the stabilizer of S in Co_0")
    return res


def main():
    t0 = time.time()
    S = setup()
    results = {"hodge monodromy": hodge_monodromy(S), "MBM classes": mbm_orbits(S), "birational": birational(S),
               "automorphisms": automorphisms(S), "cusps": cusps(S)}
    d20 = [c["vector"] for c in results["cusps"]["cusps"] if c["roots of N_e"] == "D_20"]
    results["chamber at the D_20 cusp"] = chamber_d20(S, d20[0])
    results["number of models"] = models(S)
    results["known constructions"] = known_constructions(S, results["cusps"]["cusps"])
    results["cusps of one chamber"] = fibrations(S, ordered="--ordered" in sys.argv)
    results["chambers at the cusps"] = cusp_chambers(S, results["cusps"]["cusps"], trace="--trace" in sys.argv)
    results["lattice of the centre"] = centre_lattice(S)
    results["checks"] = [{"check": name, "ok": ok} for name, ok in CHECKS]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "og10.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    failed = [name for name, ok in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)} of {len(CHECKS)} checks passed"
          + ("" if not failed else "; FAILED:\n  " + "\n  ".join(failed))
          + f"\nResults saved to {os.path.normpath(path)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
