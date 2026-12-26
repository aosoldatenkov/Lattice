"""Tests of lattice.vinberg.edges against a brute-force enumeration of the roots in a box."""
import math
import itertools
import random
from fractions import Fraction
import pytest
from lattice._matrix import imat, imat_diag
from lattice.lattice import Lattice
from lattice.catalogue import A_lat, U_lat, I_lat
from lattice.vinberg.edges import (edge_crossing_roots, edge_crossing_vectors, divisors, div_sublattice,
                                   _crossing_roots, _crossing_vectors, _root_mask)

LATTICES = [I_lat(1, 2), I_lat(1, 3), U_lat(4) + Lattice(1, [[-2]]), Lattice(3, imat_diag([1, -3, -1])),
            U_lat(2) + Lattice(1, [[-1]]) + Lattice(1, [[-2]]), U_lat(3) + A_lat(2)(-1),
            Lattice(3, imat_diag([2, -1, -6]))]


def diag_lat(*d):
    return Lattice(len(d), imat_diag(list(d)))


# Lattices whose exponent has several divisors, for the search divisor by divisor
DIV_LATTICES = [diag_lat(1, -1, -2), diag_lat(1, -2, -3), diag_lat(1, -1, -2, -3), diag_lat(3, -1, -2, -6),
                diag_lat(1, -2, -3, -5), diag_lat(7, -1, -1, -1), diag_lat(1, -4, -6), diag_lat(2, -3, -12),
                U_lat(4) + Lattice(1, [[-2]]), U_lat(2) + Lattice(1, [[-2]]) + Lattice(1, [[-6]]),
                U_lat(3) + A_lat(2)(-1), U_lat() + A_lat(2)(-1) + A_lat(1)(-1), U_lat() + A_lat(3)(-1),
                U_lat(6) + A_lat(1)(-1), diag_lat(1, -2), diag_lat(3, -2), diag_lat(2, -3), U_lat(5),
                Lattice(3, [[-516, 36, 72], [36, -2, -5], [72, -5, -10]])(-1),
                U_lat() + A_lat(2)(-1) + A_lat(3)(-1), diag_lat(1, -1, -1, -2, -6, -3)]


def random_segments(L, seed, count):
    """Pairs of non-proportional vectors a, b of the closed future light cone with small coordinates."""
    rng = random.Random(seed)
    box = 3 if L.rank <= 4 else (2 if L.rank <= 5 else 1)
    points = [imat(list(x)) for x in itertools.product(range(-box, box + 1), repeat=L.rank)
              if any(x) and L.square(list(x)) >= 0]
    segments = []
    while len(segments) < count:
        a, b = rng.sample(points, 2)
        p, q, c = L.square(a), L.square(b), L.product(a, b)
        if c > 0 and c * c > p * q:
            segments.append((a, b))
    return segments


def box_roots(L, box):
    return [imat(list(x)) for x in itertools.product(range(-box, box + 1), repeat=L.rank)
            if any(x) and L.is_root(list(x))]


def check(L, a, b, roots, box):
    """The roots in the box crossing the segment are found, and the roots found in the box cross it."""
    found = edge_crossing_roots(L, a, b)
    keys = {tuple(int(x) for x in r) for r, _ in found}
    expected = {tuple(r.tolist()) for r in roots if L.product(r, a) > 0 > L.product(r, b)}
    assert expected <= keys
    assert {k for k in keys if max(abs(x) for x in k) <= box} == expected
    for r, t in found:
        assert L.is_root(r) and t == Fraction(L.product(r, a), -L.product(r, b))
    assert [t for _, t in found] == sorted(t for _, t in found)
    return found


@pytest.mark.parametrize("L, a, b, count", [
    (I_lat(1, 2), [1, 0, 0], [3, -2, -2], 1),         # two finite vertices
    (I_lat(1, 3), [1, -1, 0, 0], [1, 0, -1, 0], 1),   # two ideal vertices
    (U_lat(4) + Lattice(1, [[-2]]), [1, 1, 0], [1, 1, 2], 2),
    (Lattice(3, imat_diag([1, -3, -1])), [2, 1, 0], [7, 4, 1], 1),
])
def test_edges(L, a, b, count):
    a, b = imat(a), imat(b)
    box = 6 if L.rank == 3 else 4
    assert len(check(L, a, b, box_roots(L, box), box)) == count


@pytest.mark.parametrize("index", range(len(LATTICES)))
def test_random_segments(index):
    L = LATTICES[index]
    rng = random.Random(index)
    box = 6 if L.rank == 3 else 3
    roots = box_roots(L, box)
    points = [imat(list(x)) for x in itertools.product(range(-3, 4), repeat=L.rank)
              if any(x) and L.square(list(x)) >= 0]
    tested = 0
    while tested < 10:
        a, b = rng.sample(points, 2)
        p, q, c = L.square(a), L.square(b), L.product(a, b)
        if c <= 0 or c * c <= p * q:
            continue
        check(L, a, b, roots, box)
        tested += 1


def test_invalid_segments():
    L = I_lat(1, 2)
    with pytest.raises(ValueError):
        edge_crossing_roots(L, imat([1, 0, 0]), imat([0, 1, 0]))  # b outside the light cone
    with pytest.raises(ValueError):
        edge_crossing_roots(L, imat([1, 0, 0]), imat([2, 0, 0]))  # proportional


@pytest.mark.parametrize("index", range(len(LATTICES)))
@pytest.mark.parametrize("norms", [[2, 4], [1, 3], [4]])
def test_crossing_vectors(index, norms):
    """edge_crossing_vectors against the primitive vectors of the given norms in a box."""
    L = LATTICES[index]
    rng = random.Random(100 + index)
    box = 6 if L.rank == 3 else 3
    vectors = [imat(list(x)) for x in itertools.product(range(-box, box + 1), repeat=L.rank)
               if -L.square(list(x)) in norms and math.gcd(*x) == 1]
    points = [imat(list(x)) for x in itertools.product(range(-2, 3), repeat=L.rank)
              if any(x) and L.square(list(x)) >= 0]
    tested = 0
    while tested < 6:
        a, b = rng.sample(points, 2)
        p, q, c = L.square(a), L.square(b), L.product(a, b)
        if c <= 0 or c * c <= p * q:
            continue
        found = edge_crossing_vectors(L, a, b, norms)
        keys = {tuple(int(x) for x in r) for r, _ in found}
        expected = {tuple(r.tolist()) for r in vectors if L.product(r, a) > 0 > L.product(r, b)}
        assert expected <= keys and len(keys) == len(found)
        assert {k for k in keys if max(abs(x) for x in k) <= box} == expected
        for r, t in found:
            assert -L.square(r) in norms and math.gcd(*[int(x) for x in r]) == 1
            assert t == Fraction(L.product(r, a), -L.product(r, b))
        assert [t for _, t in found] == sorted(t for _, t in found)
        tested += 1


def test_crossing_vectors_options():
    L = I_lat(1, 3)
    a, b = imat([3, 1, 1, 0]), imat([3, -1, -2, 1])
    # With the bound of the roots (norms 1 and 2 for an odd unimodular lattice) and select = is_root: the roots
    roots = edge_crossing_roots(L, a, b, use_cpp=False)
    same = edge_crossing_vectors(L, a, b, [1, 2], select=lambda L, R: [L.is_root(list(r)) for r in R])
    assert [(tuple(r.tolist()), t) for r, t in roots] == [(tuple(r.tolist()), t) for r, t in same]
    # Non-primitive vectors on request: 2 r of norm 4 for r of norm 1
    prim = {tuple(r.tolist()) for r, _ in edge_crossing_vectors(L, a, b, [4])}
    every = {tuple(r.tolist()) for r, _ in edge_crossing_vectors(L, a, b, [4], primitive=False)}
    ones = {tuple(2 * int(x) for x in r) for r, _ in edge_crossing_vectors(L, a, b, [1])}
    assert prim < every and every - prim == ones and ones
    with pytest.raises(ValueError):
        edge_crossing_vectors(L, a, b, [0, 2])


def test_divisors():
    assert divisors(1) == [1] and divisors(7) == [1, 7]
    assert divisors(60) == [1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60]


@pytest.mark.parametrize("index", [1, 4, 7, 9, 18])
def test_div_sublattice(index):
    """div_sublattice(L, k) is a basis of {x : (x, L) in k Z}: it lies there, with the right index."""
    L = DIV_LATTICES[index]
    box = 5 if L.rank == 3 else 3
    for k in divisors(L.exp):
        B = div_sublattice(L, k)
        assert all(int(x) % k == 0 for x in (B @ L.A).flat)
        inside = sum(1 for x in itertools.product(range(box), repeat=L.rank)
                     if all(int(y) % k == 0 for y in (imat([list(x)]) @ L.A).flat))
        # The points of a box with sides divisible by the index are equidistributed among the cosets
        index_k = Lattice.index(B)
        if all(box % d == 0 for d in [index_k]):
            assert inside * index_k == box ** L.rank
        assert index_k == math.prod(k // math.gcd(k, d) for d in L.dgroup)


def compare_by_divisor(index):
    """Compares _crossing_roots with _crossing_vectors on random segments; returns the number of the searches
    answered by the roots through the end."""
    L = DIV_LATTICES[index]
    ends = 0
    for a, b in random_segments(L, index, 20 if L.rank <= 4 else 6):
        for include_end in ((False, True) if L.square(b) > 0 else (False,)):
            old = {(tuple(int(x) for x in r), t)
                   for r, t in _crossing_vectors(L, a, b, 2 * L.exp, 0, _root_mask, include_end, None)}
            assert {(tuple(int(x) for x in r), t) for r, t in _crossing_roots(L, a, b, include_end, None)} == old
            ends += any(t is None for _, t in old)
    return ends


@pytest.mark.parametrize("index", range(len(DIV_LATTICES)))
def test_crossing_roots_by_divisor(index):
    """The search divisor by divisor (_crossing_roots) finds the same roots as the search of all the vectors with
    -(r, r) <= 2 exp(L) followed by the root test (_crossing_vectors), also for the roots through the end."""
    compare_by_divisor(index)


def test_crossing_roots_by_divisor_ends():
    assert sum(compare_by_divisor(index) for index in range(6)) >= 10


def test_crossing_roots_large_exponent():
    """exp(L) = 60 in rank 11: the search of all the vectors with -(r, r) <= 120 is out of reach."""
    L = U_lat() + A_lat(2)(-1) + A_lat(3)(-1) + A_lat(4)(-1)
    a = imat([2, 1] + [0] * 9)
    b = imat([1, 9, 2, 2, -1, 1, 0, 0, 1, 0, 0])
    found = edge_crossing_roots(L, a, b, use_cpp=False)
    assert all(L.is_root(r) and L.product(r, a) > 0 > L.product(r, b) for r, _ in found)
    assert sorted(-L.square(r) for r, _ in found) == [2] * 12 + [4, 6, 6]
    assert (-1, 1) + (0,) * 9 in {tuple(int(x) for x in r) for r, _ in found}
    assert {tuple(int(x) for x in r) for r, _ in found} == {tuple(int(x) for x in r)
                                                            for r, _ in edge_crossing_roots(L, a, b)}
