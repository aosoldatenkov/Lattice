#!/usr/bin/env python3

"""Steps 1 and 2: the Hodge isometries of X and the MBM classes in NS(X) = R.

  1  hodge_monodromy(): O(T), the actions of Sym(C) and of O(T) on the discriminant groups, the pairs (g, h)
     extending to L, the subgroups Gamma_C (even on A_R) and Sym_0(C) (trivial on A_R) of Sym(C);
  2  mbm_orbits(): the MBM classes in NS(X) are the vectors of R of square -2 and -4; their orbits under O^+(R)
     and under Gamma; the MBM hyperplanes through the centre of C.
Both steps store data in the Setup object S for the later steps (S.gens, S.even, S.triv, S.AR, ...; S.centre4)."""

import collections
import math
from itertools import product

import flint as fl
import numpy as np

from lattice import D_lat, DiscForm, Genus, Lattice, imat
from lattice.vinberg.coxeter import WallDiagram

from embeddings import disc_coordinates, disc_element
from setting import Setup, vectors_through
from util import (Elt, I64, check, class_action, cls, div, group_order, kernel_generators, nonzero_classes,
                  orbit_stabilizer, p_closure, p_sign, perm_orbits, reflection, s3_name)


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
