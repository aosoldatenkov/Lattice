import math
from lattice._matrix import imat, imat2flz
from lattice.lattice import Lattice
from lattice.enumeration import int_seq
from lattice.roots import simple_roots, order_vert


# The simple roots of the classical root systems, as the rows of a matrix in the standard
# coordinates of Z^(n+1) (type A) or Z^n (types B, C, D). They form the bases of A_lat, ..., D_lat.

def _chain(n, m):
    """The vectors e_j - e_(j+1), 0 <= j < n, in Z^m."""
    return [[int(i == j) - int(i == j + 1) for i in range(m)] for j in range(n)]

def _A_roots(n):
    return imat(_chain(n, n + 1))

def _B_roots(n):
    return imat(_chain(n - 1, n) + [[int(i == n - 1) for i in range(n)]])

def _C_roots(n):
    return imat(_chain(n - 1, n) + [[2 * int(i == n - 1) for i in range(n)]])

def _D_roots(n):
    return imat(_chain(n - 1, n) + [[int(i == n - 1 or i == n - 2) for i in range(n)]])


def _gram(E):
    return imat(E) @ imat(E).T

def _base_from_products(A, w):
    """The primitive integer vector x (in the basis with Gram matrix A) that is a positive multiple
    of the vector with (x, e_i) = w_i for all basis vectors e_i."""
    c, _ = imat2flz(A).solve(imat2flz([w]).transpose()).numer_denom()
    c = [int(x) for x in c.entries()]
    g = math.gcd(*c)
    return [x // g for x in c]

def _base_from_ambient(E, b):
    """The primitive integer coordinates, in the basis given by the rows of E, of a positive multiple
    of the vector b, which lies in the span of these rows (all vectors in standard coordinates)."""
    return _base_from_products(_gram(E), [int(x) for x in imat(E) @ imat(b)])


def A_lat(n):
    if n < 1:
        raise ValueError("n must be at least 1")
    return Lattice(n, _gram(_A_roots(n)))

def B_lat(n):
    if n < 1:
        raise ValueError("n must be at least 1")
    return Lattice(n, _gram(_B_roots(n)))

def C_lat(n):
    if n < 1:
        raise ValueError("n must be at least 1")
    return Lattice(n, _gram(_C_roots(n)))

def D_lat(n):
    if n < 2:
        raise ValueError("n must be at least 2")
    return Lattice(n, _gram(_D_roots(n)))


# Base vectors of the standard chambers. The basis of X_lat(n) is a set of simple roots, and the
# standard (Weyl) chamber is {x : (x, e_i) > 0 for all i}. X_base(n) returns a primitive integer
# vector in its interior, in the coordinates of X_lat(n).

def A_base(n):
    """The Weyl vector rho of A_n: (rho, e_i) = 1. In Z^(n+1) it is (n, n - 2, ..., -n) / 2."""
    if n < 1:
        raise ValueError("n must be at least 1")
    return _base_from_ambient(_A_roots(n), [n - 2 * i for i in range(n + 1)])

def B_base(n):
    """The vector x = (n, n - 1, ..., 1) of Z^n, with (x, a) = 1 for the simple roots a = e_i - e_(i+1)
    and a = e_n of B_n (standard basis e_i of Z^n)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    return _base_from_ambient(_B_roots(n), [n - i for i in range(n)])

def C_base(n):
    """The vector x = (n, n - 1, ..., 1) of Z^n, with (x, e_i - e_(i+1)) = 1 and (x, 2 e_n) = 2
    (standard basis e_i of Z^n)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    return _base_from_ambient(_C_roots(n), [n - i for i in range(n)])

def D_base(n):
    """The vector x = (n, n - 1, ..., 1) of Z^n, with (x, e_i - e_(i+1)) = 1 and (x, e_(n-1) + e_n) = 3
    (standard basis e_i of Z^n)."""
    if n < 2:
        raise ValueError("n must be at least 2")
    return _base_from_ambient(_D_roots(n), [n - i for i in range(n)])

def E_base(n):
    """The Weyl vector rho of E_n, n = 6, 7, 8: (rho, e_i) = 1. As E_lat(4) = A_lat(4) and
    E_lat(5) = D_lat(5), E_base(4) = A_base(4) and E_base(5) = D_base(5)."""
    if n == 4:
        return A_base(4)
    elif n == 5:
        return D_base(5)
    elif n not in [6, 7, 8]:
        raise ValueError("n must be 4, 5, 6, 7 or 8")
    return _base_from_products(E_lat(n).A, [1] * n)

def E_lat(n):
    if n == 4:
        return A_lat(4)
    elif n == 5:
        return D_lat(5)
    elif n not in [6, 7, 8]:
        raise ValueError("n must be 4, 5, 6, 7 or 8")
    A = A_lat(n - 1).A.tolist()
    A = [[2, 0, 0, -1] + [0] * (n - 4)] + [[-int(i == 2)] + A[i] for i in range(n - 1)]
    return Lattice(n, A)

def U_lat(n = 1):
    return Lattice(2, [[0, n], [n, 0]])

def I_lat(p, q):
    if p < 0 or q < 0:
        raise ValueError("p and q must be nonnegative.")
    if p > 0 and q > 0:
        return Lattice(1, [[1]]) * p + Lattice(1, [[-1]]) * q
    elif p > 0 and  q <= 0:
        return Lattice(1, [[1]]) * p
    elif q > 0:
        return Lattice(1, [[-1]]) * q
    else:
        raise ValueError("At least one of p or q must be positive.")


def II_lat_n_1(n):
    if (n - 1) % 8 != 0:
        raise ValueError("n - 1 must be divisible by 8")
    L = I_lat(n, 1)
    basis = [[int(i == j) for j in range(n)] + [-1] for i in range(1, n)]
    basis += [[0] * n + [2]]
    basis += [[1] * n + [-1]]
    A = L.batch_prod(imat(basis), imat(basis))
    A[n][n - 1] //= 2
    A[n - 1][n] //= 2
    A[n][n] //= 4
    return Lattice(n + 1, A)

def Leech_lat():
    M = II_lat_n_1(25)
    v = [i + 1 for i in range(24)] + [185, 0]
    compl = M.complement([v])
    basis = M.subquotient(compl)
    return Lattice(basis.shape[0], M.batch_prod(basis, basis))

def Leech_lat_alt():
    M = I_lat(24, 1)
    v = [2 * i + 1 for i in range(1, 24)] + [51, 145]
    basis = M.complement([v])
    return Lattice(basis.shape[0], M.batch_prod(basis, basis))


def E_lat_test(n):
    if n == 4:
        return A_lat(4)
    elif n == 5:
        return D_lat(5)
    elif n not in [6, 7, 8]:
        raise ValueError("n must be 4, 5, 6, 7 or 8")
    n_roots = {6: 72, 7: 126, 8: 240}
    I = Lattice(1, [[1]])
    L = I(-1) + I * n
    v = [-3] + [1] * n
    compl = L.complement([v])
    A = L.batch_prod(compl, compl)
    M = Lattice(compl.shape[0], A)
    M = Lattice(compl.shape[0], M.lll())
    roots = []
    for v in int_seq(n, nonzero=True):
        if M.is_root(v):
            roots.append(v)
        if len(roots) == n_roots[n]:
            break
    for v in int_seq(n, nonzero=True):
        if all(M.product([n + v[i] for i in range(n)], r) != 0 for r in roots):
            dir = [n + v[i] for i in range(n)]
            break
    sim = imat(simple_roots(M, roots, dir))
    A = M.batch_prod(sim, sim)
    graph = {i: [j for j in range(len(sim)) if A[i][j] != 0] for i in range(len(sim))}
    order = order_vert(graph, list(graph.keys()))
    sim = imat([sim[i] for i in order])
    A = M.batch_prod(sim, sim)
    return Lattice(sim.shape[0], A)
