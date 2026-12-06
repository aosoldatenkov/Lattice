"""Tests of lattice.vinberg.arrangement and of edges.segment_vectors, against brute-force enumerations in a box and
against the exact search edge_crossing_vectors."""
import collections
import itertools
import math
import random
import pytest
import flint as fl
from lattice._matrix import imat, imat_diag
from lattice.lattice import Lattice
from lattice.catalogue import A_lat, U_lat, I_lat
from lattice.roots import get_extremal_rays
from lattice.vinberg.edges import edge_crossing_vectors, segment_vectors, segment_points
from lattice.vinberg.arrangement import (Arrangement, ArrangementChamber, arrangement_chamber, local_cone,
                                         whitney_numbers, whitney_samples)

LATTICES = [I_lat(1, 2), I_lat(1, 3), U_lat(4) + Lattice(1, [[-2]]), Lattice(3, imat_diag([1, -3, -1])),
            U_lat(3) + A_lat(2)(-1), U_lat() + Lattice(2, [[-2, 0], [0, -4]])]


def box_vectors(L, box, norms):
    return [x for x in itertools.product(range(-box, box + 1), repeat=L.rank)
            if -L.square(list(x)) in norms and math.gcd(*x) == 1]


def finite_points(L, size):
    return [imat(list(x)) for x in itertools.product(range(-size, size + 1), repeat=L.rank)
            if L.square(list(x)) > 0]


def segments(L, rng, count, size=3):
    points = finite_points(L, size)
    out = []
    while len(out) < count:
        a, b = rng.sample(points, 2)
        c = L.product(a, b)
        if c > 0 and c * c > L.square(a) * L.square(b):
            out.append((a, b))
    return out


@pytest.mark.parametrize("index", range(len(LATTICES)))
@pytest.mark.parametrize("norms", [[2, 4], [1, 3]])
def test_segment_vectors(index, norms):
    L = LATTICES[index]
    box = 6 if L.rank == 3 else 3
    vectors = box_vectors(L, box, norms)
    for a, b in segments(L, random.Random(index), 5):
        R, A, B = segment_vectors(L, a, b, norms)
        found = {tuple(int(x) for x in r) for r in R}
        assert len(found) == len(R)
        for r, x, y in zip(R, A, B):
            assert -L.square(r) in norms and math.gcd(*[int(t) for t in r]) == 1
            assert (x, y) == (L.product(r, a), L.product(r, b)) and x >= 0 >= y and (x > 0 or y < 0)
        # The vectors of the box meeting the closed segment without containing it, with the orientation chosen
        expected = set()
        for r in vectors:
            x, y = L.product(r, a), L.product(r, b)
            if x >= 0 >= y and (x > 0 or y < 0):
                expected.add(r)
        assert expected <= found
        assert {r for r in found if max(abs(t) for t in r) <= box} == expected
        # The strict crossings are those of the exact search by the products with the plane of the segment
        strict = {tuple(int(x) for x in r) for r, x, y in zip(R, A, B) if x > 0 > y}
        assert strict == {tuple(int(x) for x in r) for r, _ in edge_crossing_vectors(L, a, b, norms)}
        # Without the hyperplanes through the ends
        for ta, tb in ((False, True), (True, False), (False, False)):
            R2, A2, B2 = segment_vectors(L, a, b, norms, through_a=ta, through_b=tb)
            assert {tuple(int(x) for x in r) for r in R2} == {tuple(int(x) for x in r) for r, x, y in zip(R, A, B)
                                                              if (ta or x > 0) and (tb or y < 0)}
            assert all((x, y) == (L.product(r, a), L.product(r, b)) for r, x, y in zip(R2, A2, B2))


def test_segment_vectors_far_points():
    """Points with large coordinates: the cost of the search depends on the length of the segment only."""
    L = U_lat() + A_lat(2)(-1)
    a = imat([1000003, 999999, 1234, -777])
    b = a + imat([3, 1, 0, 2])
    assert L.square(a) > 0 and L.square(b) > 0
    R, A, B = segment_vectors(L, a, b, [2, 6])
    strict = {tuple(int(x) for x in r) for r, x, y in zip(R, A, B) if x > 0 > y}
    assert strict == {tuple(int(x) for x in r) for r, _ in edge_crossing_vectors(L, a, b, [2, 6])}
    # A long segment is subdivided, with the same result for any step
    c, d = imat([5, 1, 1, 0]), imat([2000, 1, 5, 3])
    assert len(segment_points(L, c, d, 0.5)) > 5
    exact = {tuple(int(x) for x in r) for r, _ in edge_crossing_vectors(L, c, d, [2])}
    for step in (0.3, 1.0):
        R, A, B = segment_vectors(L, c, d, [2], step=step)
        assert exact == {tuple(int(x) for x in r) for r, x, y in zip(R, A, B) if x > 0 > y}
    with pytest.raises(ValueError):
        segment_vectors(L, a, 2 * a, [2])
    with pytest.raises(ValueError):
        segment_vectors(L, a, imat([1, 0, 0, 0]), [2])  # an ideal end


@pytest.mark.parametrize("index", range(len(LATTICES)))
def test_through_and_cusps(index):
    L = LATTICES[index]
    norms = [1, 2, 4]
    arr = Arrangement(L, norms)
    box = 6 if L.rank == 3 else 3
    vectors = box_vectors(L, box, norms)
    rng = random.Random(index)
    for v in rng.sample(finite_points(L, 3), 5):
        found = {tuple(int(x) for x in r) for r in arr.through(v)}
        assert all(L.product(r, v) == 0 and -L.square(r) in norms for r in found)
        assert {r for r in found if max(abs(t) for t in r) <= box} == {r for r in vectors if L.product(r, v) == 0}
    assert arr.contains(vectors).all() and not arr.contains([[2 * t for t in vectors[0]]]).any()
    # The hyperplanes through a cusp nearest to a point p: every vector of the box orthogonal to the cusp and
    # positive on p is r + k e for one of them and some k >= 0
    cusps = [x for x in itertools.product(range(-3, 4), repeat=L.rank)
             if any(x) and L.square(list(x)) == 0 and math.gcd(*x) == 1]
    points = finite_points(L, 3)
    done = 0
    for e in cusps:
        p = rng.choice(points)
        if L.product(e, p) <= 0:
            continue
        near = {tuple(int(x) for x in r) for r in arr.cusp_vectors(e, p)}
        assert all(L.product(r, e) == 0 and L.product(r, p) > 0 and -L.square(r) in norms for r in near)
        for r in vectors:
            if L.product(r, e) == 0 and L.product(r, p) > 0:
                multiples = [k for k in range(0, 4 * box + 1) if tuple(t - k * s for t, s in zip(r, e)) in near]
                assert len(multiples) == 1
        done += 1
        if done == 4:
            break
    assert done > 0


def test_cusp_classes_large_entries():
    """The classes of the vectors orthogonal to a cusp do not depend on the basis: a basis with large coordinates
    (where the products are computed with Python integers) gives the same classes and periods as a small one."""
    L = U_lat() + A_lat(2)(-1) + Lattice(1, [[-4]])
    n = L.rank
    # P is unipotent: the new basis is the rows of P, and a vector x of L has the coordinates x P^(-1) in it
    P = [[int(i == j) + (2 ** 31 + 7 * i) * int(j == i + 1) for j in range(n)] for i in range(n)]
    Pinv = [[int(x.p) for x in row] for row in fl.fmpz_mat(P).inv().tolist()]
    gram = fl.fmpz_mat(P) * fl.fmpz_mat(L.A.tolist()) * fl.fmpz_mat(P).transpose()
    M = Lattice(n, [[int(x) for x in row] for row in gram.tolist()])
    e = [1, 0, 0, 0, 0]
    e2 = [sum(e[i] * Pinv[i][j] for i in range(n)) for j in range(n)]
    assert L.square(e) == 0 and M.square(e2) == 0

    def classes(W, period, back):
        out = collections.Counter()
        for w, k in zip(W, period):
            w = [int(x) for x in w]
            if back is not None:
                w = [sum(w[i] * back[i][j] for i in range(n)) for j in range(n)]
            w = [x - w[0] * t for x, t in zip(w, e)]  # e has the coordinate 1 at the place 0: the canonical lift
            out[(tuple(w), int(k))] += 1
        return out

    W, period = Arrangement(L, [2, 4]).cusp_classes(e)
    W2, period2 = Arrangement(M, [2, 4]).cusp_classes(e2)
    small, large = classes(W, period, None), classes(W2, period2, P)
    assert len(W) > 0 and small == large and set(small.values()) == {1}
    assert all(L.product(list(w), e) == 0 and -L.square(list(w)) in (2, 4) for w, _ in small)


@pytest.mark.parametrize("index", range(len(LATTICES)))
def test_visible(index):
    L = LATTICES[index]
    norms = [2, 3]
    arr = Arrangement(L, norms)
    rng = random.Random(index)
    targets = [imat(list(x)) for x in itertools.product(range(-3, 4), repeat=L.rank)
               if any(x) and L.square(list(x)) >= 0]
    results = collections.Counter()
    for p in rng.sample(finite_points(L, 3), 4):
        # Far targets (finite or ideal), and targets close to p
        for x in rng.sample(targets, 6) + [20 * p + x for x in rng.sample(targets, 6)]:
            c = L.product(p, x)
            if c <= 0 or L.square(x) < 0 or c * c == L.square(p) * L.square(x):
                continue
            visible = arr.visible(p, x)
            assert visible == (not edge_crossing_vectors(L, p, x, norms))
            results[visible] += 1
    assert results[True] > 0 and results[False] > 0


# The fundamental chambers of the reflection groups of I_{1,n} (all the primitive vectors of square -1 and -2 are roots)
WEYL = {2: [[0, 1, -1], [0, 0, 1], [1, -1, -1]],
        3: [[0, 1, -1, 0], [0, 0, 1, -1], [0, 0, 0, 1], [1, -1, -1, -1]],
        4: [[0, 1, -1, 0, 0], [0, 0, 1, -1, 0], [0, 0, 0, 1, -1], [0, 0, 0, 0, 1], [1, -1, -1, -1, 0]]}


@pytest.mark.parametrize("n", [2, 3, 4])
def test_weyl_chamber(n):
    """For the arrangement of the mirrors, the chamber is that of the reflection group."""
    L = I_lat(1, n)
    rays, lin = get_extremal_rays(WEYL[n], L.A)
    assert not lin
    vertices = [tuple(int(x) for x in r.numer_denom()[0].entries()) for r in rays]
    vertices = [tuple(x // math.gcd(*v) for x in v) for v in vertices]
    p = [sum(k * v[i] for k, v in enumerate(vertices, 1)) for i in range(n + 1)]
    for start in vertices:
        chamber = arrangement_chamber(L, [1, 2], p, start)
        assert chamber.closed and chamber.check()
        assert set(chamber.vertices) == set(vertices)
        assert set(chamber.facets) == {tuple(w) for w in WEYL[n]}
        assert set(chamber.cusps) == {v for v in vertices if L.square(list(v)) == 0}
    # The same with the mirrors selected among the vectors of more squares
    arr = Arrangement(L, [1, 2, 3, 4], select=lambda L, R: [L.is_root(list(r)) for r in R])
    chamber = ArrangementChamber(arr, p, vertices[0])
    assert chamber.run() and set(chamber.facets) == {tuple(w) for w in WEYL[n]}


def verify_chamber(L, norms, chamber, box):
    """A closed trace is the chamber of its base point: the polytope of its facets has the vertices found (check),
    they lie in the closure of the chamber of p (exact search), and no hyperplane of the box cuts the polytope."""
    assert chamber.closed and chamber.check()
    p = imat(list(chamber.p))
    for v, record in chamber.vertices.items():
        assert not edge_crossing_vectors(L, p, imat(list(v)), norms)
        assert all(L.product(r, v) == 0 and L.product(r, p) > 0 for r in record["facets"])
        assert len(record["neighbours"]) == len(record["rays"]) >= L.rank - 1
    for r in box_vectors(L, box, norms):
        signs = {(x > 0) - (x < 0) for x in (L.product(r, v) for v in chamber.vertices)}
        assert not {1, -1} <= signs
    data = chamber.to_dict()
    assert len(data["vertices"]) == len(chamber.vertices) and len(data["facets"]) == len(chamber.facets)
    assert sum(len(x) for x in data["neighbours"]) == 2 * len(chamber.edges)


@pytest.mark.parametrize("L, norms, e, p", [
    (I_lat(1, 2), [1, 2, 3], [1, 1, 0], [41, 21, 3]),
    (I_lat(1, 3), [1, 2, 3], [1, 1, 0, 0], [41, 21, 3, 1]),
    (I_lat(1, 3), [2, 4], [1, 1, 0, 0], [61, 41, 3, 1]),
    (U_lat() + A_lat(2)(-1), [2, 4], [1, 0, 0, 0], [40, 3, 5, 2]),
    (I_lat(1, 3), [2], [1, 1, 0, 0], [61, 41, 3, 1]),   # a pyramid: its apex is not a simple vertex
    (I_lat(1, 3), [1], [1, 1, 0, 0], [61, 41, 3, 1]),   # 5 vertices (3 cusps), 6 facets
    (I_lat(1, 4), [1, 3], [1, 1, 0, 0, 0], [61, 41, 3, 1, 7]),
])
def test_chamber(L, norms, e, p):
    """Chambers of arrangements that are not reflection arrangements, traced from a cusp and from the other
    vertices."""
    arr = Arrangement(L, norms)
    assert arr.in_horoball(p, e)
    chamber = ArrangementChamber(arr, p, e)
    assert chamber.run()
    verify_chamber(L, norms, chamber, 6 if L.rank == 3 else 4 if L.rank == 4 else 3)
    assert tuple(e) in chamber.cusps
    for start in list(chamber.vertices)[1:4]:
        other = ArrangementChamber(arr, p, start)
        assert other.run() and set(other.vertices) == set(chamber.vertices)
        assert set(other.facets) == set(chamber.facets) and other.edges == chamber.edges
    # A partial trace can be continued
    partial = ArrangementChamber(arr, p, e)
    assert not partial.run(max_vertices=1) and not partial.check()
    assert partial.run() and set(partial.vertices) == set(chamber.vertices)


def test_invalid_input():
    L = I_lat(1, 2)
    arr = Arrangement(L, [1, 2])
    with pytest.raises(ValueError):
        Arrangement(L, [0, 1])
    with pytest.raises(ValueError):
        Arrangement(Lattice(2, [[2, 0], [0, 2]]), [1])
    with pytest.raises(ValueError):
        ArrangementChamber(arr, [3, 1, 1], [1, 0, 0]).run()     # the base point lies on a mirror
    with pytest.raises(ValueError):
        ArrangementChamber(arr, [10, 3, 1], [3, 2, -2])         # the vertex of another chamber
    with pytest.raises(ValueError):
        ArrangementChamber(arr, [10, 3, 1], [5, 1, 0]).run()    # in the closure of the chamber, but not a vertex
    with pytest.raises(ValueError):
        local_cone(arr, [[0, 1, -1]], [10, 3, 1], [1, 0, 0], initial=[[0, 0, 1]])


# ---------------------------------------------------------------------------------------------------------------
# The Whitney numbers of a central arrangement

def braid_arrangement(n, signs=(-1,)):
    rows = []
    for i, j in itertools.combinations(range(n), 2):
        for sign in signs:
            rows.append([1 if k == i else sign if k == j else 0 for k in range(n)])
    return rows


def type_b_arrangement(n):
    return braid_arrangement(n, (-1, 1)) + [[int(k == i) for k in range(n)] for i in range(n)]


def stirling(n):
    """The coefficients of t (t + 1) ... (t + n - 1), from the top one."""
    c = [1]
    for k in range(n):
        c = [a + k * b for a, b in zip(c + [0], [0] + c)]
    return c


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_whitney_numbers(n):
    # the braid arrangement: the characteristic polynomial t (t - 1) ... (t - n + 1), n! regions
    w = whitney_numbers(braid_arrangement(n))
    assert w == stirling(n)[:n] and sum(w) == math.factorial(n)
    # type B_n: (t - 1) (t - 3) ... (t - 2 n + 1), 2^n n! regions
    w = whitney_numbers(type_b_arrangement(n))
    expected = [1]
    for k in range(n):
        expected = [a + (2 * k + 1) * b for a, b in zip(expected + [0], [0] + expected)]
    assert w == expected and sum(w) == 2 ** n * math.factorial(n)
    assert sum(w[0::2]) == sum(w[1::2]) and w[1] == n * n
    # another prime; proportional rows and the order do not matter
    rows = type_b_arrangement(n)
    more = rows + [[-3 * x for x in r] for r in rows[::2]]
    random.Random(n).shuffle(more)
    assert whitney_numbers(more, prime=1000003) == w


def test_whitney_numbers_generic():
    rng = random.Random(7)
    N, n = 11, 4
    rows = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(N)]
    w = whitney_numbers(rows)       # the rows are in general position
    assert w == [math.comb(N, j) for j in range(n)] + [math.comb(N - 1, n - 1)]
    # in general position the estimates are exact
    for level in range(n + 2):
        x = whitney_samples(rows, level, 5, seed=level)
        assert x == pytest.approx([w[level] if level <= n else 0] * 5)
    # not essential: 6 lines through a point in a plane of the 3-space, 12 regions
    plane = [[a, b, a + b] for a, b in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2))]
    assert whitney_numbers(plane) == [1, 6, 5]


@pytest.mark.parametrize("n, samples", [(5, 300), (7, 300)])
def test_whitney_samples(n, samples):
    rows = type_b_arrangement(n)
    exact = whitney_numbers(rows) if n <= 5 else None
    expected = [1]
    for k in range(n):
        expected = [a + (2 * k + 1) * b for a, b in zip(expected + [0], [0] + expected)]
    assert exact is None or exact == expected
    for level in range(n + 2):
        x = whitney_samples(rows, level, samples, seed=10 * n + level)
        w = expected[level] if level <= n else 0
        error = x.std() / math.sqrt(samples)
        assert len(x) == samples and abs(x.mean() - w) <= 4 * error + 1e-9 and error <= 0.2 * max(w, 1)
        if level <= 1:
            assert (x == w).all()
    # the same seed gives the same samples
    assert (whitney_samples(rows, 3, 5, seed=1) == whitney_samples(rows, 3, 5, seed=1)).all()


def test_whitney_invalid_input():
    with pytest.raises(ValueError):
        whitney_numbers([[1, 0], [0, 0]])
    with pytest.raises(ValueError):
        whitney_numbers([])
    with pytest.raises(ValueError):
        whitney_numbers([[1, 2]], prime=2 ** 31 + 11)
    with pytest.raises(ValueError):
        whitney_numbers([[1, 2]], prime=15)
    with pytest.raises(ValueError):
        whitney_samples([[1, 2]], -1, 5)
    with pytest.raises(ValueError):
        whitney_samples([[1, 2]], 1, 0)
