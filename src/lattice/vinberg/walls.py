import math
from fractions import Fraction
from typing import List
import numpy as np
from lattice._matrix import IMat, imat, imat_diag, imat2flz, nrows, flq2imat, inv2x2, euclid
from lattice.lattice import Lattice
from lattice.binary import BinLattice
from lattice.enumeration import FPSearch, _budget_arg
from lattice.vinberg.edges import lll_negative_definite, divisors
from lattice.vinberg.algorithm import Vinberg


def point_roots(L: Lattice, q: IMat) -> List[IMat]:
    """The roots of L orthogonal to the vector q with (q, q) > 0, both signs: the roots whose mirrors pass
    through the point q of the hyperbolic space. They form a finite root system.

    A root r with -(r, r) = b has (r, L) = k Z with k = b or k = b / 2: b divides 2 (r, L), and (r, L)
    contains (r, r). As r is primitive, r / k has order k in the discriminant group, so k divides exp(L).
    Hence r lies in L_k = {x in L : (x, L) in k Z}, and for each divisor k of exp(L) the vectors x of the
    negative definite lattice L_k cap q^perp with k <= -(x, x) <= 2k are enumerated; a root is kept for
    the k that generates (r, L). The search at height 0 of VSearchCpp (certify.roots_by_height) lists
    instead all the vectors of q^perp of norm at most 2 exp(L), whose number grows as
    (2 exp(L))^((n - 1) / 2): e.g. about 6 * 10^9 vectors for U + A_2 + A_3 + A_4 (rank 11, exp 60) at
    q = e + f, against the 52 vectors (all of them roots) listed here. The bounds keep a margin of 0.5
    from the integer values of -(x, x)."""
    if L.signature[0] != 1:
        raise ValueError("The lattice must be of signature (1, n)")
    q = imat([int(x) for x in q])
    if L.square(q) <= 0:
        raise ValueError("The vector q must have a positive square")
    n = L.rank
    N = L.complement([q])
    if nrows(N) != n - 1:
        raise ValueError("Error constructing the orthogonal complement")
    N = lll_negative_definite(L, imat([[int(x) for x in row] for row in N]))
    A = np.array(L.A.tolist(), dtype=object)
    NA = N @ L.A  # the products of the basis of q^perp with the basis of L
    roots = []
    for k in divisors(L.exp):
        if k == 1:
            Bk = N
        else:
            # The x in Z^(n-1) with (x N, e_i) in k Z for all i
            C, _ = Lattice.fibre_product(NA, k * imat_diag([1] * n))
            Bk = lll_negative_definite(L, imat([[int(x) for x in row] for row in C]) @ N)
        Gk = L.batch_prod(Bk, Bk)
        fps = FPSearch(np.array(-Gk, dtype=float), np.zeros(n - 1, dtype=float), k - 0.5, 2 * k + 0.5)
        cs = fps.search_all(_budget_arg())
        if not cs:
            continue
        R = np.array(cs, dtype=object) @ np.array(Bk.tolist(), dtype=object)
        RA = R @ A
        norms = -(RA * R).sum(axis=1)
        for i in range(len(cs)):
            # (r, L) = k Z exactly (a larger divisor of exp(L) finds r again), so -(r, r) in {k, 2k} divides
            # 2 (r, L); a non-primitive vector can pass these tests (twice a root with (r, r) = -(r, L))
            if int(norms[i]) not in (k, 2 * k) or math.gcd(*[int(x) for x in RA[i]]) != k:
                continue
            if math.gcd(*[int(x) for x in R[i]]) != 1:
                continue
            roots.append(imat([int(x) for x in R[i]]))
    return roots


def cusp_root_classes(L: Lattice, v: IMat) -> List[tuple]:
    """The roots of L orthogonal to the primitive isotropic vector v, as a list of classes (w, step, m): the
    roots of a class are the primitive vectors among w + t step, t in Z, where step is a multiple of v,
    and primitivity depends only on t modulo divisors of m (so it holds for some t in any m consecutive
    values, or for none).

    The roots orthogonal to v are r = w + k v, where w lifts a vector u of the negative definite
    lattice M = v^perp / v with (u, u) = (r, r), so 1 <= -(u, u) <= 2 exp(L) (exp(M) may be smaller).
    For x in v^perp, (r, x) = (u, x mod v), so (u, u) must divide 2 (u, M); u need not be primitive in
    M (e.g. r = 2 w' + v). For the vector dual with (dual, v) = div(v), (u, u) must divide
    2 ((w, dual) + k div(v)), which holds for k in a residue class modulo delta, and step = delta v.
    A prime dividing r divides the content m of u, and divides w + t step for t in one residue class
    modulo it at most."""
    if L.signature[0] != 1:
        raise ValueError("The lattice must be of signature (1, n)")
    if L.square(v) != 0:
        raise ValueError("The vector v must be isotropic")
    v = imat(v) // math.gcd(*[int(x) for x in v])
    basis = L.subquotient(L.complement([v]))
    dual, a = L.dual_vec(v)
    if nrows(basis) != L.rank - 2:
        raise ValueError("Error constructing subquotient")
    M = Lattice(nrows(basis), L.batch_prod(basis, basis))
    A, T = M.lll(transform=True)
    basis = T @ basis
    M = Lattice(M.rank, A)
    # A root of norm -d (d | 2 exp(L)) maps to u in M with -(u, u) = d and d | 2 (u, M), i.e. (u, M) in k Z with
    # k = d / 2 (d even) or k = d (d odd): u lies in the sublattice M_k = {u : (u, M) in k Z}. Enumerating the
    # vectors of norm d in M_k instead of all the vectors of norm at most 2 exp(L) in M avoids most of the vectors
    # that cannot be roots (e.g. for M = D_20 and d = 4, the 40 vectors +-2 e_i instead of about 78000).
    # The bounds keep a margin of 0.5 from the integer values of -(u, u).
    m = M.rank
    G = M.A
    vecs = []
    for d in range(1, 2 * L.exp + 1):
        if (2 * L.exp) % d != 0:
            continue
        k = d // 2 if d % 2 == 0 else d
        if k == 1:
            Bk = imat_diag([1] * m)
        else:
            Bk, _ = Lattice.fibre_product(G, k * imat_diag([1] * m))
            Bk = lll_negative_definite(M, imat([[int(x) for x in row] for row in Bk]))
        Gk = M.batch_prod(Bk, Bk)
        fps = FPSearch(np.array(-Gk, dtype=float), np.zeros(m, dtype=float), d - 0.5, d + 0.5)
        for c in fps.search_all(_budget_arg()):
            vecs.append([int(x) for x in imat([int(x) for x in c]) @ Bk])
    if not vecs:
        return []
    # All the products at once: the norms b = -(u, u), the contents of the rows (u, M), the lifts w and 2 (w, dual)
    U = np.array(vecs, dtype=object)
    UA = U @ np.array(M.A.tolist(), dtype=object)
    norms = -(UA * U).sum(axis=1)
    W = U @ np.array(basis.tolist(), dtype=object)
    Y = 2 * (W @ (np.array(L.A.tolist(), dtype=object) @ np.array([int(x) for x in dual], dtype=object)))
    classes = []
    for k in range(len(vecs)):
        b = int(norms[k])
        if (2 * math.gcd(*[int(x) for x in UA[k]])) % b != 0:
            continue
        # Solve 2 div(v) k = -2 (w, dual) mod b
        c, x, _, _, _ = euclid(2 * a, b)
        y = int(Y[k])
        if y % c != 0:
            continue
        w = imat([int(z) for z in W[k]]) - (y // c) * x * v
        classes.append((w, (b // c) * v, math.gcd(*[int(z) for z in U[k]])))
    return classes


def cusp_walls(L: Lattice, v: IMat, base: IMat) -> List[IMat]:
    """Candidate walls through the cusp v: roots of L orthogonal to the isotropic vector v, near the
    hyperplane of the base point. For each class of cusp_root_classes(), the roots r = w + t step closest
    to the hyperplane base^perp are returned: the one with the smallest (r, base) >= 0 (and the next one if
    (r, base) = 0) and the one with the largest (r, base) < 0. Primitivity of r depends on t, so several t
    may be tried."""
    if L.square(base) <= 0:
        raise ValueError("The base vector must be positive")
    v = imat(v) // math.gcd(*[int(x) for x in v])
    if L.product(v, base) < 0:
        v = -v
    roots = []
    classes = cusp_root_classes(L, v)
    if not classes:
        return roots
    base_A = np.array(L.A.tolist(), dtype=object) @ np.array([int(x) for x in base], dtype=object)
    pw = np.array([[int(x) for x in w] for w, _, _ in classes], dtype=object) @ base_A
    ps = np.array([[int(x) for x in st] for _, st, _ in classes], dtype=object) @ base_A
    for k, (w, step, m) in enumerate(classes):
        wb, sb = int(pw[k]), int(ps[k])
        if sb < 0:
            step, sb = -step, -sb
        # r_t = w + t step has (r_t, base) = (w, base) + t (step, base); t0 is the smallest t with a nonnegative value
        t0 = -(wb // sb)
        if m == 1:
            # u is primitive in v^perp / v, so all the r_t are primitive, hence roots (the divisibility
            # conditions hold by the construction of the class)
            roots.append(w + t0 * step)
            if wb + t0 * sb == 0:
                roots.append(w + (t0 + 1) * step)
            roots.append(w + (t0 - 1) * step)
            continue
        for direction in (1, -1):
            t = t0 if direction == 1 else t0 - 1
            for _ in range(m + 1):
                r = w + t * step
                if L.is_root(r):
                    roots.append(r)
                    if L.product(r, base) != 0:
                        break
                t += direction
    return roots


def geodesic_walls(L: Lattice, basis: IMat, base: IMat, nshifts: int = 1) -> List[IMat]:
    """Candidate walls crossing an edge perpendicularly: the roots of L in the rank 2 sublattice spanned
    by basis, of signature (1, 1), whose mirrors cut the geodesic of this plane closest to the projection
    of the base point on either side. Returns the closest one and the closest one on the other side
    (at most two roots), or [] if the sublattice is not of signature (1, 1).

    The negative vectors of the binary lattice are listed up to its automorphism (the shift along the
    river) by BinLattice.list_negative. For each orbit, the shift k bringing its mirror closest to the
    base point is found by walking along the orbit (|(r, base)| is unimodal in k), and the shifts within
    nshifts of it are taken: the closest mirrors of an orbit on either side are among them for nshifts >= 1."""
    if nrows(basis) != 2:
        raise ValueError("The sublattice has to be of rank 2")
    M = L.batch_prod(basis, basis)
    B = BinLattice(M[0, 0], M[1, 1], M[0, 1])
    if B.signature != (1, 1):
        return []
    vecs = B.list_negative(2 * L.exp)
    if B.shift is not None:
        S = imat(B.shift)
        S_inv, _ = inv2x2(B.shift)

    def orbit(v):
        """The vectors v S^k (in the coordinates of L) for the shifts k near the base point."""
        if B.shift is None:
            return [imat(v) @ basis]
        cur, prev = imat(v), None
        # Walk in the direction in which |(v S^k, base)| decreases
        d0 = abs(L.product(cur @ basis, base))
        U = S if abs(L.product((cur @ S) @ basis, base)) < d0 else S_inv
        while True:
            nxt = cur @ U
            if abs(L.product(nxt @ basis, base)) >= abs(L.product(cur @ basis, base)):
                break
            cur = nxt
        result = [cur @ basis]
        for T in (S, S_inv):
            w = cur
            for _ in range(nshifts):
                w = w @ T
                result.append(w @ basis)
        return result

    roots = []
    for s in vecs.keys():
        # The norm of a root divides 2 exp
        if (2 * L.exp) % s != 0:
            continue
        for v in vecs[s]:
            for w in orbit(v):
                if L.square(w) >= 0:
                    raise ValueError("Positive root!")
                if not L.is_root(w):
                    continue
                d = L.product(w, base)
                if d == 0:
                    continue
                if d < 0:
                    w = -w
                roots.append((w, Fraction(d * d, abs(int(s)))))
    roots.sort(key=lambda x: x[1])
    if len(roots) == 0:
        return []
    walls = [roots[0][0]]
    for r in roots:
        # Mirrors on opposite sides of the projection of the base point have a positive product
        if L.product(r[0], walls[0]) > 0:
            walls.append(r[0])
            break
    return walls


def RunTest(L: Lattice, base: IMat = None, chamber: IMat = None, h_batch: int = 1, fps_batch: int = 10 ** 3,
            n_iter: int = 1, max_passes: int = 1000) -> List[IMat]:
    """Vinberg's algorithm with wall refinement: runs n_iter iterations of the search, then, while the active
    walls do not bound a polyhedron of finite volume, looks for further walls near the extremal rays of their
    cone. For an isotropic ray (a cusp), the candidates are the roots through it (cusp_walls). For a ray outside
    the light cone, they are the ray itself if it is a root, and for each edge through the ray (spanned with an
    adjacent ray), the roots of the rank 2 lattice of the edge crossing it perpendicularly (geodesic_walls) and
    the roots through the cusps at its ends. If a pass adds no walls, or the cone is not pointed, the root search
    is continued. Returns the active walls.

    The candidates are not found in the order of their distance from the base point, so the result is not
    certified: the active walls bound a polyhedron of finite volume containing the chamber, which may be a
    union of several chambers."""
    V = Vinberg(L, base=base, chamber=chamber, h_batch=h_batch, fps_batch=fps_batch)
    V.run(iterations=n_iter)
    passes = 0
    while not V.update_rays():
        passes += 1
        if passes > max_passes:
            print(f"Stopped after {max_passes} passes")
            break
        before = {tuple(int(x) for x in w[0]) for w in V.active_walls}
        if len(V.lines) > 0 or not V.rays:
            # The walls do not bound a pointed cone yet
            V.run(iterations=max(n_iter, 1))
            continue
        print(len(V.active_walls), "active walls")
        print(len(V.rays), "rays")
        # The walls and rays of this pass: the walls added below do not change them
        walls = [w[0] for w in V.active_walls]
        rays = []
        for r in V.rays:
            ray = flq2imat(r)[0][0]
            rays.append(ray // math.gcd(*[int(x) for x in ray]))
        incidence, adjacency = V.incidence, V.adjacency
        for a, ray in enumerate(rays):
            s = L.square(ray)
            if s > 0:
                continue
            # Skip the rays cut off by the walls added in this pass
            if any(L.product(ray, w[0]) < 0 for w in V.active_walls):
                continue
            new_walls = []
            if s == 0:
                new_walls.extend(cusp_walls(L, ray, V.base))
            else:
                if L.is_root(ray):
                    new_walls.append(ray)
                # The edges through the ray: the 2-faces spanned with the adjacent rays (from cdd)
                for b in adjacency[a]:
                    common = [walls[j] for j in incidence[a] & incidence[b]]
                    compl = L.complement(common)
                    if nrows(compl) != 2:
                        continue
                    M = L.batch_prod(compl, compl)
                    Lcompl = BinLattice(M[0, 0], M[1, 1], M[0, 1])
                    for z in Lcompl.zero:
                        w = imat(z) @ compl
                        if L.product(w, V.base) < 0:
                            continue
                        new_walls.extend(cusp_walls(L, w, V.base))
                    new_walls.extend(geodesic_walls(L, compl, V.base))
            V.update_walls(new_walls)
            print(f"{a}-th ray of {len(rays)}; {len(V.active_walls)} active walls", end='\r')
        print()
        if {tuple(int(x) for x in w[0]) for w in V.active_walls} == before:
            # No new walls near the rays: continue the root search
            V.run(iterations=max(n_iter, 1))
        print("Updating rays...")
    print(len(V.active_walls), "walls")
    print(len(V.rays), "rays")
    if V.update_rays():
        print("Finite volume")
        ncusps = sum([1 for ray in V.rays if (ray * L.A_fl * ray.transpose())[0, 0] == 0])
        print(ncusps, "cusps")
    print("Walls:")
    for v in V.active_walls:
        print(v[0], v[1])
    return [w[0] for w in V.active_walls]
