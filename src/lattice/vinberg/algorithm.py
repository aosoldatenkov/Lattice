import math
from fractions import Fraction
import flint as fl
from lattice._matrix import IMat, imat, imat_zero, imat_diag, imat2flz, flz2imat, nrows, concat_rows, list_rows
from lattice.lattice import Lattice
from lattice.roots import cone_structure
from lattice.enumeration import int_seq
from lattice.vinberg.edges import divisors, lll_negative_definite
try:
    from lattice import vsearch_cpp
except ImportError:  # the C++ extension is not built
    vsearch_cpp = None

def list_bases(L: Lattice, n: int) -> list[tuple[tuple, IMat, IMat]]:
    """Lists up to n candidate base points, best first, as triples (key, base, basis), where basis is
    the given basis for its base point and None for the others (then reduced_basis(base) is used).

    The candidates are the base point of the given basis, if e_1, ..., e_{n-1} span the complement of a
    positive vector (then its basis is kept), and the short primitive positive vectors, enumerated by
    their coordinates in an LLL-reduced basis of L. The key is the square (base, base) / d^2 of the
    primitive vector base / d of the dual lattice (d generates the ideal (base, L)), then (base, base).
    A root r at height h has (r, base) = h d, so the walls at distance at most D from the base point
    have heights h <= sqrt(2 exp (base, base)) sinh(D) / d: the smaller the key, the fewer heights
    are searched. On Allcock's rank 3 lattices this choice is within 6% of the best of the candidates
    (see docs/Vinberg.md)."""
    candidates = []
    seen = set()

    def add(base, basis):
        key = tuple(int(x) for x in base)
        if key in seen or tuple(-x for x in key) in seen:
            return
        seen.add(key)
        _, d = L.dual_vec(base)
        norm = L.square(base)
        candidates.append(((Fraction(norm, d * d), norm), base, basis))

    # Check if the given basis is suitable
    compl = imat_diag([1] * L.rank)[1:, :]
    base = L.complement(compl)
    if nrows(base) == 1 and L.square(base) > 0:
        base = base.flatten()
        axis = imat([1] + [0] * (L.rank - 1))
        # The sign of the complement is arbitrary; the search needs (e_0, base) > 0
        if L.product(axis, base) < 0:
            base = -base
        add(base, concat_rows(axis, compl))
    # Short positive vectors: small coefficients in an LLL-reduced basis
    try:
        _, T = L.lll(transform=True)
    except Exception:  # the floating-point majorant may fail for huge entries
        T = imat_diag([1] * L.rank)
    for u in int_seq(L.rank, nonzero=True):
        if len(candidates) >= n:
            break
        if math.gcd(*u) != 1:
            continue
        v = imat(u) @ T
        if L.square(v) > 0:
            add(v, None)
    candidates.sort(key=lambda c: c[0])
    return candidates


def default_base(L: Lattice, n_candidates: int = 50) -> IMat:
    """The base point chosen by Vinberg(L) when none is given: the best of n_candidates candidates of
    list_bases(). It is found without setting up the search, which already lists the roots of height 0."""
    return list_bases(L, n_candidates)[0][1]


def divisor_sublattices(M: Lattice, beta: list[int]) -> list[tuple[int, list[list[int]], list[int]]]:
    """The sublattices for the search by divisor of VSearchCpp. M is the lattice in a basis e_0, ..., e_{n-1}
    with e_1, ..., e_{n-1} spanning the orthogonal complement of the base point, whose coordinates are beta.

    A root r with (r, M) = k Z, k a divisor of exp(M), lies in M_k = {x : (x, M) in k Z} and has
    -(r, r) = k or 2k. For each k the result has a triple (k, T, b): the rows of T form a basis
    t_0, ..., t_{n-1} of M_k, in the coordinates of M, with t_1, ..., t_{n-1} an LLL-reduced basis of
    M_k cap base^perp (the vectors of M_k with first coordinate 0) and t_0 of positive first coordinate,
    its projection to the complement reduced; b gives the coordinates in this basis of a positive multiple
    of the base point (k base lies in k M, hence in M_k)."""
    n = M.rank
    result = []
    for k in divisors(M.exp):
        if k == 1:
            T = imat_diag([1] * n)
        else:
            B, _ = Lattice.fibre_product(M.A, k * imat_diag([1] * n))
            # Hermite normal form: upper triangular, so the rows 1, ... have first coordinate 0
            H = imat([[int(x) for x in row] for row in imat2flz(B).hnf().tolist()])
            t0, C = H[0], H[1:]
            if t0[0] <= 0 or any(row[0] != 0 for row in C):
                raise RuntimeError("Unexpected Hermite normal form of a sublattice")
            C = lll_negative_definite(M, C)
            if nrows(C):
                # Subtract the rounding of the projection of t_0 to the complement, as in reduced_basis
                Gq = fl.fmpq_mat(imat2flz(M.batch_prod(C, C)))
                x = Gq.solve(fl.fmpq_mat(imat2flz(M.batch_prod(C, imat([t0.tolist()])))))
                shift = imat([(2 * x[i, 0].p + x[i, 0].q) // (2 * x[i, 0].q) for i in range(x.nrows())])
                t0 = t0 - shift @ C
            T = concat_rows(t0, C)
        b = fl.fmpq_mat(imat2flz(imat([[k * int(x) for x in beta]]))) * fl.fmpq_mat(imat2flz(T)).inv()
        if any(b[0, j].q != 1 for j in range(n)):
            raise RuntimeError("The base point does not lie in a sublattice of the search")
        b = [int(b[0, j].p) for j in range(n)]
        g = math.gcd(*b)
        result.append((k, [[int(x) for x in row] for row in T.tolist()], [x // g for x in b]))
    return result


class Vinberg:

    def __init__(self, L: Lattice, base: list[int] | IMat = None, chamber: list[int] | IMat = None, h_batch: int = 3,
                 fps_batch: int = 10 ** 3, n_candidates: int = 50, by_divisor: bool = True):
        """Prepares Vinberg's algorithm for the lattice L of signature (1, n), n > 0.

        Args:
            base: the base point, a vector with (base, base) > 0; if None, the best of n_candidates
                short positive vectors is chosen by list_bases().
            chamber: a vector choosing the chamber at the base point (see docs/Vinberg.md).
            h_batch: the number of heights searched in parallel (the worker threads of the search).
            fps_batch: the batch size of the Fincke-Pohst search of each worker.
            n_candidates: the number of candidate base points compared by list_bases().
            by_divisor: search the roots divisor by divisor of exp(L) (see divisor_sublattices and
                docs/Vinberg.md); False runs the plain search of all the vectors with
                1 <= -(v, v) <= 2 exp(L), which lists about (2 exp(L))^((n - 1) / 2) vectors at the low
                heights (the reference for the tests).
        """

        if vsearch_cpp is None:
            raise ImportError("Vinberg's algorithm requires the vsearch_cpp extension; run `uv sync` to build it")
        if L.signature[0] != 1 or L.signature[1] == 0:
            raise ValueError("The lattice should be of signature (1, n) with n > 0")
        self.L = L
        self.h_batch = h_batch
        self.fps_batch = fps_batch
        self.by_divisor = by_divisor

        # The plain search covers the vectors v with 1 <= -(v, v) <= bound_factor * exp.
        # All roots satisfy -(v, v) <= 2 exp, so the default 2 finds all of them; a larger
        # factor only slows the search down, and a smaller one may miss roots (then the
        # walls cannot be certified). A factor other than 2 selects the plain search.
        self.bound_factor = 2
        
        if base is not None and L.square(base) <= 0:
            raise ValueError("The base point must have a positive square")
        if base is not None:
            base = imat(base)
            gcd = math.gcd(*base.tolist())
            self.base = base // gcd
            self.basis = self.reduced_basis(self.base)
        else:
            _, self.base, self.basis = self.list_bases(n_candidates)[0]
            if self.basis is None:
                self.basis = self.reduced_basis(self.base)
        self.chamber = imat(chamber) if chamber is not None else imat_zero(1, L.rank)
        self._init_basis()

    def _init_basis(self):
        # The search orients the roots of positive height by (v, base) = h (e_0, base) > 0
        if self.L.product(self.basis[0], self.base) <= 0:
            raise ValueError("The first basis vector must have a positive product with the base point")
        B, _ = imat2flz(self.basis).inv().numer_denom()
        self.M = Lattice(self.L.rank, self.L.batch_prod(self.basis, self.basis))
        # The values -(v, v) are integers; the bound keeps a margin of 0.5 from them (docs/Vinberg.md, 3.3)
        bound = math.floor(self.bound_factor * self.M.exp) + 0.5
        beta = [int(x) for x in (imat2flz(self.base) * B).tolist()[0]]
        # The streams of the search by divisor (empty: the plain search)
        self.sublattices = divisor_sublattices(self.M, beta) if self.by_divisor and self.bound_factor == 2 else []
        self.VS = vsearch_cpp.VSearchCpp(self.M.A.tolist(), beta, (imat2flz(self.chamber) * B).tolist()[0],
                                         bound, self.h_batch, True, True, self.sublattices)
        self.base_walls = [imat(w) @ self.basis for w in self.VS.get_walls()]
        self.base_walls.sort(key = lambda x: self.L.product(x, self.chamber))
        self.active_walls = [(w, 0) for w in self.base_walls]
        # self.VS = VSearch(self.M.A, self.M.exp, h_batch=self.h_batch, fps_batch=self.fps_batch)

    def reduced_basis(self, base: IMat) -> IMat:
        """A basis (e_0, e_1, ..., e_{n-1}) of L adapted to the primitive vector base with (base, base) > 0:
        e_1, ..., e_{n-1} is an LLL-reduced basis of the (negative definite) orthogonal complement of base,
        and e_0 satisfies (e_0, base) = d, the generator of the ideal (base, L), and is shifted by a vector of
        the complement to be as short as possible (its projection to the complement is reduced)."""
        axis, _ = self.L.dual_vec(base)
        compl = self.L.complement([base])
        G = self.L.batch_prod(compl, compl)
        _, U = Lattice(nrows(compl), G).lll(transform=True)
        compl = U @ compl
        # The projection of axis to the complement has coordinates G^{-1} (compl, axis); subtract its rounding
        Gq = fl.fmpq_mat(imat2flz(self.L.batch_prod(compl, compl)))
        x = Gq.solve(fl.fmpq_mat(imat2flz(self.L.batch_prod(compl, imat([axis]))))) if nrows(compl) else None
        if x is not None:
            shift = imat([(2 * x[i, 0].p + x[i, 0].q) // (2 * x[i, 0].q) for i in range(x.nrows())])
            axis = axis - shift @ compl
        return concat_rows(axis, compl)

    def list_bases(self, n: int) -> list[tuple[tuple, IMat, IMat]]:
        """Lists up to n candidate base points, best first; see list_bases() of the module."""
        return list_bases(self.L, n)

    def print_info(self):
        print(f"Using {self.base} as the base point")
        print(f"Using the basis\n{self.basis}")
        print("The Gram matrix in this basis:")
        print(self.M.A)
        # print(f"Root system at the base point: {len(self.VS.R.pos_roots)} positive roots")
        # B = fl.fmpz_mat(self.basis)
        # print(f"{len(self.VS.R.sroots)} walls passing through the base point: {[r * B for r in self.VS.R.sroots]}")

    def run(self, root_batch = 1000, iterations = 1, certify = False):
        """Runs at most the given number of iterations of the search, and returns the active walls.
        Stops when the polyhedron bounded by the active walls has finite volume. Rejected roots are
        never walls of the chamber, but an accepted root is only certain to be a wall once all the
        roots closer to the base point are known (see docs/Vinberg.md). With certify = True, the run
        only stops once the search is also complete up to the required heights (search_complete());
        then the active walls are exactly the walls of the chamber, and self.certified is set.
        Certification requires bound_factor >= 2, so that the search finds all the roots."""
        if certify and self.bound_factor < 2:
            raise ValueError("Certification requires bound_factor >= 2")
        self.certified = False
        count = 0
        while True:
            count += 1
            if count > iterations:
                print("\nReached the maximal number of iterations")
                return [w[0] for w in self.active_walls]
            self.VS.run(root_batch, self.fps_batch)
            self.VS.update_walls()
            walls = self.VS.get_walls()
            # imat([]) has shape (0,), not (0, n); see the shape conventions in _matrix.py
            walls = imat(walls) if walls else imat_zero(0, self.L.rank)
            self.update_walls(list_rows(walls @ self.basis))
            print(f"Iteration {count}; {len(self.active_walls)} active walls", end='\r')
            if self.update_rays():
                if not certify:
                    print("\nThe fundamental domain has finite volume")
                    return [w[0] for w in self.active_walls]
                if self.search_complete():
                    self.certified = True
                    print("\nThe fundamental domain has finite volume; all the walls are certified")
                    return [w[0] for w in self.active_walls]

    def required_height(self, max_norm: int = None) -> int:
        """The height up to which the search must be complete for all the roots r with |(r, r)| <= max_norm
        (by default 2 exp, i.e. all the roots) at most as far from the base point as the active walls to be
        known. A root r at height h (the first coordinate in self.basis) has (r, base) = h (e_0, base), so
        its key (r, base)^2 / |(r, r)| is at least h^2 (e_0, base)^2 / max_norm."""
        if max_norm is None:
            max_norm = 2 * self.L.exp
        keys = [w[1] for w in self.active_walls if w[1] > 0]
        if not keys:
            return 0
        d0 = self.L.product(self.basis[0], self.base)
        bound = Fraction(max_norm) * max(keys) / (d0 * d0)
        return math.isqrt(bound.numerator // bound.denominator)

    def search_complete(self) -> bool:
        """Whether all the roots at most as far from the base point as the active walls have been listed.
        The plain search must be complete up to required_height(). In the search by divisor, the roots
        of the stream of k have |(r, r)| <= 2k, so this stream must be complete up to required_height(2k)
        only: the streams of the small divisors stop much earlier."""
        return all(done >= self.required_height(2 * k if k else None) for k, done in self.VS.searched_heights())

    def update_rays(self):
        if len(self.active_walls) == 0:
            self.rays, self.lines, self.incidence, self.adjacency = [], [], [], []
            return False
        # The rays of the cone of the active walls, the walls through them (indices in active_walls) and the
        # adjacent rays (the edges)
        cone = cone_structure([w[0] for w in self.active_walls], self.L.A)
        self.rays, self.lines = cone["rays"], cone["lin_set"]
        self.incidence, self.adjacency = cone["incidence"], cone["adjacency"]
        if len(self.lines) == 0:
            squares = [(ray * self.L.A_fl * ray.transpose())[0, 0] for ray in self.rays]
            if all(x >= 0 for x in squares):
                return True
        return False
                
    def update_walls(self, new_walls):
        wall_list = []
        for w in new_walls:
            if not self.L.is_root(w):
                continue
            p = self.L.product(w, self.base)
            if p == 0:
                continue
            if p < 0:
                w, p = -w, -p
            q = self.L.square(w)
            if q >= 0:
                continue
            wall_list.append((imat(w), Fraction(p * p, -q)))
        wall_list.extend([w for w in self.active_walls if w[1] > 0])
        wall_list.sort(key=lambda w: w[1])
        self.active_walls = [(w, 0) for w in self.base_walls]
        for w in wall_list:
            active = True
            for v in self.active_walls:
                if self.L.product(w[0], v[0]) < 0:
                    active = False
                    break
            if active:
                self.active_walls.append(w)
