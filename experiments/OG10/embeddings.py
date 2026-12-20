#!/usr/bin/env python3

"""Verification of the existence of primitive embeddings of Borcherds's
lattices into the H^2 of OG10 IHS manifold with the BBF form"""

import math
from itertools import product
import numpy as np
import flint as fl
from lattice import *
from lattice._matrix import *
from lattice.binary import list_bin_lattices
from lattice.vinberg import trace_chamber

def OG10_lat():
    """The second cohomology lattice of OG10"""
    return U_lat() * 3 + E_lat(8)(-1) * 2 + A_lat(2)(-1)

def D20U_lat():
    """Borcherds's rank 22 reflective lattice"""
    return U_lat() + D_lat(20)(-1)

def Bor18_lat():
    G = imat([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
              [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
              [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
              [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
              [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
    gens = [[2 * int(i == j) for i in range(16)] for j in range(16)]
    for v in product(range(2), repeat=5):
        gens.append([x % 2 for x in (imat(v) @ G).tolist()])
    basis = Lattice.image(imat(gens))
    K = Lattice(16, basis @ basis.transpose() // 2)
    return U_lat() + K(-1)

def list_complements():
    """Lists all rank 2 positive-definite lattices that can potentially
    occur as orthogonal complements of D20U in OG10. Such complements L
    must have discriminant 12, because
    disc(D20U) * disc(OG10) = c^2 * disc(L),
    where c divides disc(OG10) (see Kneser's book).
    Since disc(D20U) = 4 and disc(OG10) = 3, we have c = 1 and disc(L) = 12"""
    return list_bin_lattices(12, signature=(2, 0), parity=0)[12]

def disc_element(D, c):
    """The element of the discriminant group of D (a DiscForm) with the coordinates c
    in its nontrivial generators, as the vector x of L^∨ (in the standard basis of L)
    reduced modulo L = Z^n: a tuple of rationals in [0, 1)."""
    n0 = D.rank - len(D.ord)
    x = fl.fmpq_mat([[0] * n0 + [int(t) for t in c]]) * D.dual
    return tuple(fl.fmpq(int(y.p) % int(y.q), int(y.q)) for y in x.entries())


def disc_coordinates(D, x):
    """The coordinates in the nontrivial generators of D of the element x + L of L^∨/L
    (x in the standard basis of L, as in disc_element)."""
    n0 = D.rank - len(D.ord)
    c = fl.fmpq_mat([list(x)]) * fl.fmpq_mat(imat2flz(D.embedding))
    if any(y.q != 1 for y in c.entries()):
        raise ValueError("Not an element of the dual lattice")
    return [int(c[0, n0 + i]) % d for i, d in enumerate(D.ord)]


def act_on_S(DS, U, x):
    """The image of the element x of A_S + A_T (a vector of (S + T)^∨ modulo S + T, as in
    disc_element) under gamma + id, gamma in O(A_S) given by the matrix U of
    DS.automorphisms(): x = (x_S, x_T) with x_S the first rank(S) coordinates."""
    k = DS.rank
    c = disc_coordinates(DS, x[:k])
    image = [sum(c[i] * int(U[i, j]) for i in range(len(c))) % d for j, d in enumerate(DS.ord)]
    return disc_element(DS, image) + tuple(x[k:])


def glue_orbits(D, DS, subspaces):
    """The orbits of O(A_S) (acting by gamma + id on A_S + A_T) on the given isotropic
    subgroups of A_S + A_T (sets of indices in D.iso_q, as returned by
    D.iter_max_isospaces("q")).
    Raises RuntimeError if O(A_S) does not map the set of these subgroups to itself.
    Returns the orbits as lists of positions in subspaces."""
    groups = [frozenset(disc_element(D, D.iso_q[i]) for i in s) for s in subspaces]
    index = {H: t for t, H in enumerate(groups)}
    parent = list(range(len(groups)))

    def find(t):
        while parent[t] != t:
            t = parent[t]
        return t
    for U in DS.automorphisms():
        for t, H in enumerate(groups):
            image = frozenset(act_on_S(DS, U, x) for x in H)
            if image not in index:
                raise RuntimeError("O(A_S) maps a glue subgroup outside the list")
            a, b = find(t), find(index[image])
            parent[max(a, b)] = min(a, b)
    orbits = {}
    for t in range(len(groups)):
        orbits.setdefault(find(t), []).append(t)
    return list(orbits.values())


def embed_D20U_OG10():
    """Lists all overlattices of D20U + L that are in the same genus as,
    hence isomorphic to, OG10, where L runs through all positive rank 2
    lattices of discriminant 12, and in which D20U and L are primitive.
    The glue subgroups H are then sorted into orbits under O(A_S), S = D20U,
    acting on A_S + A_L by gamma + id. Since S is indefinite with
    rank(S) >= 2 + l(A_S), the map O(S) -> O(A_S) is surjective (Nikulin,
    Thm. 1.14.2), so the embeddings given by the subgroups of one orbit differ
    by automorphisms of S (extended by the identity on L)."""
    OG10 = OG10_lat()
    D20U = D20U_lat()
    G = Genus(OG10)
    DS = DiscForm(D20U)
    k = D20U.rank
    print(f"O(A_S) for S = D20U: {len(DS.automorphisms())} elements")
    embeddings = []
    for l in list_complements():
        D = DiscForm(D20U + Lattice(2, [[l.a, l.h], [l.h, l.b]]))
        print("Considering embeddings with complement:", l.info(), end='')
        print("Discriminant form:")
        print(D.Aq)
        found = []
        # The maximal q-isotropic subgroups (even overlattices): enough here, as the
        # discriminant form Z/3 of OG10 is anisotropic, so its glue subgroup is maximal
        for s in D.iter_max_isospaces("q"):
            # |A_S + A_T| = |H|^2 |A_OG10|: skip the subgroups of another order
            if (len(s) + 1) ** 2 * OG10.disc != math.prod(D.ord):
                continue
            M, E = D.overlattice(s, embedding=True, form="q")
            if Genus(M) != G:
                continue
            if Lattice.index(E[:k]) != 1 or Lattice.index(E[k:]) != 1:
                print("Not primitive:", [D.iso_q[i] for i in sorted(s)])
                continue
            print("Found an overlattice isomorphic to OG10, glue subgroup:")
            print([D.iso_q[i] for i in sorted(s)])
            found.append(s)
            embeddings.append((M, E))
        if found:
            orbits = glue_orbits(D, DS, found)
            print(f"{len(found)} glue subgroups in {len(orbits)} orbit(s) of O(A_S):",
                  [len(o) for o in orbits])
        print()
    return embeddings

def check_divisibility_one(M, E, k):
    """(r, M) = Z for every primitive r in S = span(E[:k]), i.e. M -> S* is onto."""
    return Lattice.index(E[:k] @ M.A) == 1

if __name__ == "__main__":
    emb = embed_D20U_OG10()
    if len(emb) > 0:
        print("All roots have divisibility one:", check_divisibility_one(*emb[0], 22))