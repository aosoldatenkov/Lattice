#!/usr/bin/env python3

"""Step 0: the lattices R = D_20(-1) + U, T = A_2(2), L (the second cohomology of OG10) and the chamber C.

The class Setup reads the certificate of the reflectivity of R (output/Reflective/D20U_cert.json, produced by
CertBorcherds22() in experiments/reflective_tests.py): the 210 walls of the fundamental chamber C of the reflection
group W of R, generators of Sym(C), representatives of the orbits of its vertices; and it constructs L as an
overlattice of R + T. setup() prints and checks the basic facts. The other functions find vectors and sublattices of R
needed in several steps: the vectors of a given square orthogonal to a point, the lattice e^perp / e of a cusp e."""

import json
import math
import os

import flint as fl
import numpy as np

from lattice import D_lat, DiscForm, FPSearch, Genus, Lattice, U_lat, imat
from lattice.vinberg.edges import lll_negative_definite

from embeddings import OG10_lat
from util import I64, check, div

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
CERT = os.path.join(ROOT, "output", "Reflective", "D20U_cert.json")     # the certificate of the chamber C
OUT = os.path.join(ROOT, "output", "OG10")                              # the results are saved here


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


# --- Vectors and sublattices of R ---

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


def cusp_lattice(S: Setup, e):
    """N = e^perp / e for a primitive isotropic e in R: (the lattice N in an LLL-reduced basis, the vectors of
    e^perp lifting its basis)."""
    e = imat([int(x) for x in e])
    Q = S.R.subquotient(S.R.complement([e]))
    Q = lll_negative_definite(S.R, Q)
    Qn = I64([[int(x) for x in row] for row in Q])
    return Lattice(len(Qn), (Qn @ S.G @ Qn.T).tolist()), Qn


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
