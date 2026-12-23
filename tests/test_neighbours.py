"""Tests of lattice.neighbours: the Hilbert symbol, the sublattices and overlattices of index p, and the
construction of a lattice of a given genus."""
from itertools import product
import pytest
from sympy import factorint
from lattice._matrix import imat_diag, imat2flz
from lattice.lattice import Lattice
from lattice.genus import Genus
from lattice.catalogue import A_lat, D_lat, E_lat, U_lat
from lattice.neighbours import (hilbert_symbol, sublattices, overlattices, change_at_prime,
                                genus_representative)
from test_genus import SAMPLES

PRIMES = (2, 3, 5, 7)
NUMBERS = [a for a in range(-12, 13) if a != 0]


def det(A):
    return int(imat2flz(A).det())


class TestHilbertSymbol:
    def test_symmetric_and_bimultiplicative(self):
        for p in PRIMES:
            for a, b, c in product(NUMBERS[::3], NUMBERS[::2], NUMBERS[::4]):
                assert hilbert_symbol(a, b, p) == hilbert_symbol(b, a, p)
                assert hilbert_symbol(a * c, b, p) == hilbert_symbol(a, b, p) * hilbert_symbol(c, b, p)

    def test_relations(self):
        """(a, -a) = 1, (a, 1 - a) = 1, and squares are trivial."""
        for p in PRIMES:
            for a in NUMBERS:
                assert hilbert_symbol(a, -a, p) == 1
                if a != 1:
                    assert hilbert_symbol(a, 1 - a, p) == 1
                assert hilbert_symbol(a * a, 3, p) == 1

    def test_product_formula(self):
        """The product of (a, b)_p over all primes is 1 if a or b is positive, and -1 otherwise."""
        for a, b in product(NUMBERS, repeat=2):
            primes = factorint(2 * abs(a * b))
            sign = 1
            for p in primes:
                sign *= hilbert_symbol(a, b, p)
            assert sign == (-1 if a < 0 and b < 0 else 1)

    def test_zero(self):
        with pytest.raises(ValueError):
            hilbert_symbol(0, 1, 3)


@pytest.mark.parametrize("L", [A_lat(3), D_lat(4), U_lat() + A_lat(2), Lattice(3, imat_diag([1, -2, 6]))])
@pytest.mark.parametrize("p", [2, 3])
def test_sublattices_and_overlattices(L, p):
    subs = list(sublattices(L.A, p))
    assert len(subs) == (p ** L.rank - 1) // (p - 1)
    G = Genus(L)
    for B in subs:
        assert det(B) == p * p * det(L.A)
        overs = list(overlattices(B, p))
        assert all(det(C) * p * p == det(B) for C in overs)
        # L itself is one of the overlattices of index p of its sublattice
        assert any(Genus(Lattice(L.rank, C)) == G for C in overs)
    assert all(det(C) * p * p == det(L.A) for C in overlattices(L.A, p))


def test_no_overlattices_of_unimodular():
    assert list(overlattices(E_lat(8).A, 2)) == []
    assert list(overlattices(imat_diag([1, 3]), 3)) == []


def test_change_at_prime():
    # From Z^4 to D4 at p = 2, and back
    D4 = Genus(D_lat(4))
    A = change_at_prime(imat_diag([1, 1, 1, 1]), 2, D4.local_symbol(2))
    assert Genus(Lattice(4, A)) == D4
    A = change_at_prime(A, 2, Genus(Lattice(4, imat_diag([1, 1, 1, 1]))).local_symbol(2))
    assert det(A) == 1 and any(A[i, i] % 2 for i in range(4))
    # The hyperbolic plane and <1, -1> are unimodular lattices of the same rational space
    A = change_at_prime(U_lat().A, 2, Genus(Lattice(2, imat_diag([1, -1]))).local_symbol(2))
    assert det(A) == -1 and any(A[i, i] % 2 for i in range(2))


def test_change_at_prime_wrong_space():
    # <1, 1> and <1, 3> have different determinants modulo squares
    with pytest.raises(ValueError):
        change_at_prime(imat_diag([1, 1]), 3, Genus(Lattice(2, imat_diag([1, 3]))).local_symbol(3))
    # <1, 1, 1> and <1, 3, 3> have different Hasse invariants at 3
    with pytest.raises(ValueError):
        change_at_prime(imat_diag([1, 1, 9]), 3, Genus(Lattice(3, imat_diag([1, 3, 3]))).local_symbol(3))


@pytest.mark.parametrize("max_diagonal", [1000, 0])
def test_genus_representative_samples(max_diagonal):
    """A lattice is found in the genus of every sample, also without the search over the diagonal lattices."""
    for A in SAMPLES:
        G = Genus(Lattice(len(A), A))
        L = genus_representative(G, max_diagonal=max_diagonal)
        assert Genus(L) == G and L.signature == G.signature


@pytest.mark.parametrize("symbol, roots", [
    ("II_{4, 0}(5^{+1})", 20),            # A4
    ("II_{4, 0}(2_II^{-2})", 24),         # D4
])
def test_single_class_genera(symbol, roots):
    """Indecomposable root lattices that are alone in their genera: the representative has their number of
    vectors of norm 2."""
    L = genus_representative(Genus.from_string(symbol))
    assert sum(1 for v in product(range(-3, 4), repeat=4) if L.square(list(v)) == 2) == roots


def test_unimodular():
    assert genus_representative(Genus.from_string("II_{8, 0}")).disc == 1
    L = genus_representative(Genus.from_string("II_{1, 9}"))
    assert Genus(L) == Genus(U_lat() + E_lat(8)(-1))


def test_diagonal_representative_preferred():
    assert genus_representative(Genus.from_string("I_{4, 0}(3^{-1}5^{-1})")).A.tolist() == \
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 15]]
    # Indefinite: the negative entries come first
    G = Genus(Lattice(3, imat_diag([1, -2, -1])))
    assert genus_representative(G).A.tolist() == [[-1, 0, 0], [0, -1, 0], [0, 0, 2]]


# ---------------------------------------------------------------------------------------------
# Neighbours
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("L, p, count", [
    (E_lat(8), 2, 135),                             # the isotropic classes of E8 / 2 E8
    (Lattice(4, imat_diag([1, 1, 1, 1])), 3, 16),   # the isotropic lines of x^2 + y^2 + z^2 + t^2 over F_3
    (Lattice(3, imat_diag([1, 1, 1])), 3, 4),       # a conic over F_3
    (Lattice(4, imat_diag([1, 1, 1, 15])), 2, None),
    (A_lat(4), 2, None),
    (A_lat(4), 3, None),
    (U_lat() + A_lat(2), 5, None),
    (Lattice(3, imat_diag([-1, -1, -7])), 3, None),
])
def test_neighbours_in_genus(L, p, count):
    from lattice.neighbours import neighbours
    G = Genus(L)
    found = list(neighbours(L, p))
    assert found and all(Genus(N) == G for N in found)
    assert count is None or len(found) == count


def test_no_neighbours():
    from lattice.neighbours import neighbours
    # x^2 + y^2 + z^2 is anisotropic over Q_2: no class of Z^3 / 2 Z^3 has the norm 0 mod 4
    assert list(neighbours(Lattice(3, imat_diag([1, 1, 1])), 2)) == []
    with pytest.raises(ValueError):
        list(neighbours(A_lat(2), 3))
