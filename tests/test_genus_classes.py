"""Tests of lattice.neighbours that need nauty: the isometry test, the orders of the groups O(L) and the
enumeration of the classes of a genus."""
import random
from fractions import Fraction
import pytest
from lattice._matrix import imat_diag
from lattice.lattice import Lattice
from lattice.genus import Genus
from lattice.catalogue import A_lat, D_lat, E_lat, U_lat, I_lat
from lattice.neighbours import genus_classes, is_isometric, aut_order, neighbours
from _lattice_samples import random_definite, unimodular, conjugate
from test_genus import binary_genera

pytest.importorskip("pynauty")

POSITIVE = random_definite(11, 40, range(1, 6), 3)


def diag(*d):
    return Lattice(len(d), imat_diag(list(d)))


# The three classes of the genus I(3^{-1}5^{-1}) (Turkalj, Reflective Lorentzian lattices of signature (5, 1),
# Section 4.3)
TURKALJ = [diag(1, 1, 1, 15),
           Lattice(4, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 4, 1], [0, 0, 1, 4]]),
           Lattice(4, [[2, -1, 0, 0], [-1, 2, 0, 0], [0, 0, 2, -1], [0, 0, -1, 3]])]


@pytest.mark.parametrize("L, order", [
    (diag(7), 2), (I_lat(4, 0), 384), (A_lat(4), 240), (D_lat(4), 1152), (E_lat(6), 103680), (E_lat(7), 2903040),
    (E_lat(8), 696729600), (E_lat(6)(-1), 103680), (D_lat(4)(5), 1152),
    (diag(1, 1, 1, 15), 96),                      # (2^3 3!) * 2
    (diag(1, 1, 1, 1, 792), 768),                 # (2^4 4!) * 2: the vectors of norm up to 792 are not listed
    (D_lat(4) + diag(1000), 2304),
    (E_lat(8) + E_lat(8), 2 * 696729600 ** 2),    # more than 10^10: nauty gives the order as a float
])
def test_aut_order(L, order):
    assert aut_order(L) == order


def test_is_isometric():
    assert is_isometric(A_lat(3), D_lat(3))
    assert is_isometric(E_lat(8), Lattice(8, E_lat(8).lll()))
    assert not is_isometric(diag(1, 6), diag(2, 3))
    assert not is_isometric(diag(1, 1), diag(1, 1, 1))
    assert not is_isometric(A_lat(2), A_lat(2)(-1))
    assert is_isometric(A_lat(2)(-1), Lattice(2, [[-2, -1], [-1, -2]]))
    # Lattices of the same genus
    for i, L in enumerate(TURKALJ):
        for j, M in enumerate(TURKALJ):
            assert Genus(L) == Genus(M) and is_isometric(L, M) == (i == j)
    with pytest.raises(ValueError):
        is_isometric(U_lat(), U_lat())


@pytest.mark.parametrize("A", POSITIVE)
def test_isometric_after_base_change(A):
    rng = random.Random(len(A) + A[0][0])
    L = Lattice(len(A), A)
    M = Lattice(len(A), conjugate(A, unimodular(rng, len(A))))
    assert is_isometric(L, M) and aut_order(L) == aut_order(M)


def test_against_pari():
    """The orders of the groups and the isometry classes agree with qfauto and qfisom."""
    cypari2 = pytest.importorskip("cypari2")
    pari = cypari2.Pari()

    def pmat(L):
        return pari.matrix(L.rank, L.rank, [int(x) for row in L.lll().tolist() for x in row])

    for A in POSITIVE:
        L = Lattice(len(A), A)
        assert aut_order(L) == int(pari.qfauto(pmat(L))[0])
    for L in [diag(1, 1, 3), diag(1, 2, 14), A_lat(2) + diag(5, 7), diag(1, 3, 3, 5)]:
        classes = genus_classes(L)
        assert sum(Fraction(1, int(pari.qfauto(pmat(M))[0])) for M in classes) == Genus(L).mass()
        for i, M in enumerate(classes):
            assert all((pari.qfisom(pmat(M), pmat(N)) != 0) == (i == j) for j, N in enumerate(classes))
            # Every neighbour is in one of the classes
            for N in list(neighbours(M, 3 if L.disc % 3 else 11))[:6]:
                assert sum(pari.qfisom(pmat(N), pmat(K)) != 0 for K in classes) == 1


def test_genus_classes_known():
    # Z^n for n <= 8, E8: one class; Z^9 and E8 + Z
    assert len(genus_classes(Genus.from_string("I_{5, 0}"))) == 1
    assert len(genus_classes(Genus.from_string("II_{8, 0}"))) == 1
    classes = genus_classes(Genus.from_string("I_{9, 0}"))
    assert sorted(aut_order(L) for L in classes) == [2 ** 9 * 362880, 2 * 696729600]
    assert genus_classes(diag(6))[0].A.tolist() == [[6]]


def test_genus_classes_turkalj():
    for G in (Genus.from_string("I_{4, 0}(3^{-1}5^{-1})"), TURKALJ[2]):
        classes = genus_classes(G)
        assert len(classes) == 3
        assert all(sum(is_isometric(L, M) for M in classes) == 1 for L in TURKALJ)
    # A lattice given is the first one of the list
    assert is_isometric(genus_classes(TURKALJ[1])[0], TURKALJ[1])


def test_genus_classes_binary():
    """The classes of the genera of binary lattices, against the list of the reduced forms."""
    for G, classes in binary_genera(60):
        found = genus_classes(G)
        assert len(found) == len(classes), G.str()
        assert all(sum(is_isometric(L, M) for M in found) == 1 for L, _ in classes)
        assert sorted(aut_order(M) for M in found) == sorted(order for _, order in classes)


def test_genus_classes_small_ranks():
    """The mass is reached (genus_classes checks it) for genera of ranks 3 to 5 with 2-adic symbols of various
    kinds; the number of classes does not depend on the prime of the neighbours."""
    rng = random.Random(5)
    blocks = [[[a]] for a in (1, 1, 2, 3, 4, 5, 6, 7, 8)] + [[[2, 1], [1, 2]], [[4, 2], [2, 4]], [[2, 1], [1, 4]],
                                                              [[1, 0], [0, 3]], [[3, 1], [1, 3]]]
    genera = []
    while len(genera) < 40:
        rank, L = rng.choice([3, 3, 4, 4, 5]), None
        while L is None or L.rank < rank:
            B = rng.choice(blocks)
            if (0 if L is None else L.rank) + len(B) <= rank:
                L = Lattice(len(B), B) if L is None else L + Lattice(len(B), B)
        if L.disc <= 400 and all(Genus(L) != G for G, _ in genera):
            genera.append((Genus(L), L))
    for G, L in genera:
        classes = genus_classes(L)
        assert all(Genus(M) == G for M in classes)
        assert sum(Fraction(1, aut_order(M)) for M in classes) == G.mass()
    for G, L in genera[:8]:
        p = next(q for q in (5, 7, 11, 13) if L.disc % q)
        assert len(genus_classes(L, p=p)) == len(genus_classes(L))


def test_genus_classes_options():
    L = TURKALJ[0]
    negative = genus_classes(L(-1))
    assert len(negative) == 3 and all(M.signature == (0, 4) for M in negative)
    # Without the mass, the classes joined to L by the neighbours at one prime
    assert 1 <= len(genus_classes(L, check_mass=False)) <= 3
    with pytest.raises(ValueError):
        genus_classes(U_lat() + A_lat(2))
    with pytest.raises(ValueError):
        genus_classes(L, p=3)       # 3 divides the determinant
