"""Tests of lattice.vinberg.walls (cusp_walls, geodesic_walls, RunTest) and of the helpers in lattice.roots."""
import io
import contextlib
import itertools
import math
import random
from fractions import Fraction
import flint as fl
import pytest
from lattice._matrix import imat, imat_diag, flz2imat
from lattice.lattice import Lattice
from lattice.catalogue import A_lat, D_lat, E_lat, U_lat, I_lat
from lattice.roots import Coxeter_graph, simple_roots
from lattice.vinberg import Vinberg
from lattice.vinberg.certify import roots_by_height
from lattice.vinberg.walls import cusp_walls, geodesic_walls, point_roots, RunTest


def oriented(L, roots, base):
    return {tuple(int(x) for x in (r if L.product(r, base) > 0 else -r)) for r in roots if L.product(r, base) != 0}


def diag_lat(*d):
    return Lattice(len(d), [[d[i] if i == j else 0 for j in range(len(d))] for i in range(len(d))])


POINT_CASES = [
    (I_lat(1, 1), [1, 0]),
    (U_lat(), [1, 1]),
    (I_lat(1, 3), [1, 0, 0, 0]),
    (I_lat(1, 3), [3, 1, 1, 0]),
    # 2 e_1 has (r, L) = 2 Z and (r, r) = -4, but is not primitive
    (diag_lat(1, -1, -2), [1, 0, 0]),
    (diag_lat(1, -1, -2), [2, 0, 1]),
    (diag_lat(1, -1, -2, -3, -5), [1, 0, 0, 0, 0]),
    (diag_lat(1, -1, -2, -3, -5), [3, 1, 1, 0, 0]),
    (diag_lat(3, -1, -1, -2, -6), [1, 0, 0, 0, 0]),
    (diag_lat(7, -1, -1, -1), [1, 1, 0, 0]),
    (U_lat(4) + Lattice(1, [[-2]]), [1, 1, 0]),
    (U_lat(2) + Lattice(1, [[-2]]) + Lattice(1, [[-6]]), [1, 1, 0, 0]),
    (U_lat(3) + A_lat(2)(-1), [1, 1, 0, 0]),
    (U_lat() + A_lat(2)(-1) + A_lat(3)(-1), [1, 1, 0, 0, 0, 0, 0]),
    (U_lat() + A_lat(2)(-1) + A_lat(3)(-1), [2, 3, 0, 0, 0, 0, 0]),
    (U_lat() + D_lat(4)(-1) + A_lat(2)(-1), [1, 1, 0, 0, 0, 0, 0, 0]),
    (U_lat() + E_lat(6)(-1) + A_lat(1)(-1), [1, 1, 0, 0, 0, 0, 0, 0, 0]),
    (U_lat() + D_lat(5)(-1) + A_lat(1)(-1), [1, 2, 0, 0, 0, 0, 1, 0]),
]


@pytest.mark.parametrize("L, q", POINT_CASES)
def test_point_roots(L, q):
    """point_roots lists the same roots as the search at height 0 (all the vectors of norm at most 2 exp(L)
    orthogonal to q, filtered), each once."""
    found = [tuple(int(x) for x in r) for r in point_roots(L, q)]
    assert len(found) == len(set(found))
    assert all(L.is_root(list(r)) and L.product(list(r), q) == 0 for r in found)
    assert set(found) == {tuple(int(x) for x in r) for r in roots_by_height(L, imat(q), 0)}


@pytest.mark.parametrize("L, q", [c for c in POINT_CASES if c[0].rank <= 4])
def test_point_roots_bruteforce(L, q):
    box = range(-6, 7)
    roots = {x for x in itertools.product(box, repeat=L.rank) if L.is_root(list(x)) and L.product(list(x), q) == 0}
    found = {tuple(int(x) for x in r) for r in point_roots(L, q)}
    assert roots <= found and all(L.is_root(list(r)) for r in found)


def test_point_roots_large_exponent():
    """exp(L) = 60 in rank 11: the search at height 0 would list about 6 * 10^9 vectors of norm at most 120."""
    L = U_lat() + A_lat(2)(-1) + A_lat(3)(-1) + A_lat(4)(-1)
    q = [1, 1] + [0] * 9
    roots = point_roots(L, q)
    norms = sorted(-L.square(r) for r in roots)
    # The roots of A_2 + A_3 + A_4 and +-(e - f), and 12 more of the norms 6, 8, 10 (not in the brute-force range)
    assert norms.count(2) == 6 + 12 + 20 + 2 and len(roots) == 52
    assert all(L.is_root(r) and L.product(r, q) == 0 for r in roots)


def test_point_roots_rejects():
    with pytest.raises(ValueError):
        point_roots(I_lat(1, 2), [1, 1, 0])
    with pytest.raises(ValueError):
        point_roots(I_lat(1, 2), [0, 1, 0])


CUSP_CASES = [
    # exp(v^perp / v) = 2 < exp(L) = 4: the roots of norm -8 used to be missed
    (U_lat(4) + Lattice(1, [[-2]]), [1, 1, 2], [1, 1, 0]),
    (U_lat(2) + Lattice(1, [[-2]]) + Lattice(1, [[-6]]), [1, 0, 0, 0], [1, 1, 0, 0]),
    (U_lat(3) + A_lat(2)(-1), [1, 0, 0, 0], [1, 1, 0, 0]),
    (U_lat() + Lattice(1, [[-4]]) + Lattice(1, [[-4]]), [1, 0, 0, 0], [1, 1, 0, 0]),
    (Lattice(3, [[2, 0, 0], [0, -2, 0], [0, 0, -4]]), [1, 1, 0], [1, 0, 0]),
    # The root e_1 + 2 e_3 has the non-primitive image 2 e_3 in v^perp / v
    (U_lat(2) + Lattice(1, [[-1]]) + Lattice(1, [[-2]]), [1, 0, 0, 0], [1, 1, 0, 0]),
]


@pytest.mark.parametrize("L, v, base", CUSP_CASES)
def test_cusp_walls(L, v, base):
    """For each root r orthogonal to v with (r, base) > 0 and r - t v (t > 0) not such a root, r is found."""
    v, base = imat(v), imat(base)
    found = oriented(L, cusp_walls(L, v, base), base)
    box = range(-5, 6)
    roots = {x for x in itertools.product(box, repeat=L.rank)
             if any(x) and L.product(list(x), v) == 0 and L.product(list(x), base) > 0 and L.is_root(list(x))}
    minimal = [r for r in roots if not any(tuple(c - t * w for c, w in zip(r, v)) in roots for t in range(1, 11))]
    assert minimal and all(r in found for r in minimal)
    assert all(L.is_root(list(r)) and L.product(list(r), v) == 0 for r in found)


def test_cusp_walls_non_primitive_image():
    L = U_lat(2) + Lattice(1, [[-1]]) + Lattice(1, [[-2]])
    found = oriented(L, cusp_walls(L, imat([1, 0, 0, 0]), imat([1, 1, 0, 0])), imat([1, 1, 0, 0]))
    assert (1, 0, 2, 0) in found or (1, 0, -2, 0) in found


def plane_roots(L, base):
    """The roots (x, y, 0) of L = diag(1, -3, -1) with (r, base) != 0, oriented by base, sorted by distance."""
    roots = []
    for y in range(-3000, 3001):
        for s in (-1, -2, -3, -6):
            x2 = 3 * y * y + s
            x = math.isqrt(x2) if x2 >= 0 else -1
            if x < 0 or x * x != x2:
                continue
            for r in {(x, y, 0), (-x, y, 0)}:
                d = L.product(list(r), base)
                if d != 0 and L.is_root(list(r)):
                    r = r if d > 0 else tuple(-c for c in r)
                    roots.append((Fraction(d * d, -s), r))
    return sorted(roots)


@pytest.mark.parametrize("base", [[2, 1, 0], [7, 4, 0], [97, 56, 0], [1351, 780, 0]])
def test_geodesic_walls_far_base(base):
    """The closest mirrors on both sides of the projection of the base point, also far along the river
    (the window of shifts used to be fixed around the given basis)."""
    L = Lattice(3, imat_diag([1, -3, -1]))
    base = imat(base)
    roots = plane_roots(L, base)
    first = roots[0][1]
    second = next(r for _, r in roots if L.product(list(r), list(first)) > 0)
    found = {tuple(int(x) for x in w) for w in geodesic_walls(L, imat([[1, 0, 0], [0, 1, 0]]), base)}
    assert found == {first, second}


def run_quietly(*args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return RunTest(*args, **kwargs)


@pytest.mark.parametrize("n", range(2, 10))
def test_run_test_small(n):
    # Vinberg: the chamber of I_{1,n} has n + 1 walls for n <= 9; the refinement starts from the base walls
    L = I_lat(1, n)
    walls = run_quietly(L, base=[1] + [0] * n, chamber=[(n + 1) ** 2 - i ** 2 for i in range(n + 1)], n_iter=0)
    assert len(walls) == n + 1


@pytest.mark.parametrize("n", [10, 11])
def test_run_test_matches_certified(n):
    L = I_lat(1, n)
    base, chamber = [1] + [0] * n, [(n + 1) ** 2 - i ** 2 for i in range(n + 1)]
    with contextlib.redirect_stdout(io.StringIO()):
        V = Vinberg(L, base=base, chamber=chamber, h_batch=4)
        certified = V.run(iterations=10 ** 5, certify=True)
    assert V.certified
    walls = run_quietly(L, base=base, chamber=chamber, n_iter=0)
    assert {tuple(int(x) for x in w) for w in walls} == {tuple(int(x) for x in w) for w in certified}


def test_update_rays_without_walls():
    V = Vinberg(I_lat(1, 3), base=[1, 0, 0, 0])
    V.active_walls = []
    assert V.update_rays() is False and V.rays == [] and V.lines == []


class TestRoots:
    def test_coxeter_graph_indices(self):
        # The walls of I_{1,3} in a scrambled order: the keys are the indices in the list
        L = I_lat(1, 3)
        walls = [[0, 0, 0, 1], [1, -1, -1, -1], [0, 1, -1, 0], [0, 0, 1, -1]]
        assert Coxeter_graph(L, walls) == {(0, 1): 4, (0, 2): 2, (0, 3): 4, (1, 2): 2, (1, 3): 2, (2, 3): 3}

    def test_coxeter_graph_ultraparallel(self):
        # Two roots of norm -2 with product 3: cos^2 = 9/4
        L = Lattice(2, [[-2, 3], [3, -2]])
        assert Coxeter_graph(L, [[1, 0], [0, 1]]) == {(0, 1): Fraction(9, 4)}

    def test_simple_roots_keeps_global_random_state(self):
        L = A_lat(2)
        random.seed(0)
        a = random.random()
        random.seed(0)
        simple_roots(L, [[1, 0], [0, 1], [1, 1], [-1, 0], [0, -1], [-1, -1]])
        assert random.random() == a

    def test_simple_roots_fmpz_entries(self):
        # Roots coming from flint matrices have fmpz entries
        L = A_lat(2)
        roots = list(flz2imat(fl.fmpz_mat([[1, 0], [0, 1], [1, 1], [-1, 0], [0, -1], [-1, -1]])))
        simple = simple_roots(L, roots)
        assert len(simple) == 2 and Coxeter_graph(L, simple) == {(0, 1): 3}


@pytest.mark.parametrize("L, v", [(L, v) for L, v, _ in CUSP_CASES] + [
    (U_lat() + Lattice(20, (-imat_diag([1] * 20)).tolist()), [1] + [0] * 21),
])
def test_cusp_root_classes_nonempty(L, v):
    """Every class contains roots: some t among m + 1 consecutive values gives a root (the norms of the classes
    divide 2 exp(L); the sublattices M_k only keep the vectors u with d | 2 (u, M))."""
    from lattice.vinberg.walls import cusp_root_classes
    classes = cusp_root_classes(L, imat(v))
    assert classes
    for w, step, m in classes:
        assert (2 * L.exp) % (-L.square(w)) == 0
        assert any(L.is_root(w + t * step) for t in range(m + 1))
