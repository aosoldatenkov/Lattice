"""Genus symbols of integral lattices in the notation of Conway-Sloane.

Reference: [CS] J. H. Conway, N. J. A. Sloane, Sphere Packings, Lattices and Groups, Chapter 15.

Two lattices are in the same genus iff they have the same signature and are isomorphic over
Z_p for every prime p. For p not dividing the discriminant, the p-adic form is unimodular and
determined by the rank, the determinant and (for p = 2) the parity, so only the primes p
dividing the discriminant are stored.

Over Z_p, a form has a Jordan decomposition f = ⊕_q f_q, where f_q = q * (unimodular form)
is the constituent of scale q = p^e. The p-adic symbol records for each scale:
  * p odd: the dimension n_q and the sign ε_q = (u_q / p), the Legendre symbol of the unit part
    u_q = det(f_q) / q^{n_q};
  * p = 2: in addition, the type (I if f_q / q is odd, II if it is even) and, for type I,
    the oddity t_q (the trace of a diagonalization of f_q / q, taken mod 8);
    the sign is ε_q = (2 / u_q), which is +1 iff u_q = ±1 mod 8.
For p odd, (n_q, ε_q) are invariants of the form. For p = 2, the dimensions and types are
invariants, but the signs and oddities depend on the choice of the decomposition; see
Genus.__eq__ for the comparison of 2-adic symbols.
"""
from __future__ import annotations
import re
from fractions import Fraction
from itertools import product
from collections import namedtuple
from math import comb, factorial, isqrt, prod
from typing import Dict, List, Tuple
from sympy.ntheory import factorint, isprime
from sympy.functions.combinatorial.numbers import legendre_symbol, kronecker_symbol
from lattice._matrix import IMat, imat, nrows, euclid
from lattice.lattice import Lattice

# A Jordan constituent for p odd: the sign ε_q = ±1 and the dimension n_q
ComPAdic = namedtuple('ComPAdic', ['sign', 'dim'])
# A Jordan constituent for p = 2: the type 'I' or 'II', the oddity t_q mod 8 (0 for type II),
# the sign ε_q = ±1 and the dimension n_q
Com2Adic = namedtuple('Com2Adic', ['type', 'tr', 'sign', 'dim'])


def _sign2(u: int) -> int:
    """The sign of a 2-adic unit u: the Kronecker symbol (2 / u), which is +1 iff u = ±1 mod 8."""
    return 1 if u % 8 in (1, 7) else -1


def _excess(p: int, sym: Dict[int, ComPAdic]) -> int:
    """The p-excess (mod 8) of a p-adic symbol, p odd [CS, Ch. 15, Sec. 5.1]: the sum of n_q (q - 1) over the
    constituents, plus 4 for each constituent of sign -1 whose scale q is an odd power of p."""
    return sum(c.dim * (p ** e - 1) + (4 if e % 2 and c.sign == -1 else 0) for e, c in sym.items()) % 8


def _oddity(sym: Dict[int, Com2Adic]) -> int:
    """The oddity (mod 8) of a 2-adic symbol [CS, Ch. 15, Sec. 5.1]: the sum of the oddities t_q of the
    constituents, plus 4 for each constituent of sign -1 whose scale q is an odd power of 2."""
    return sum(c.tr + (4 if e % 2 and c.sign == -1 else 0) for e, c in sym.items()) % 8


def _exists_2adic(c: Com2Adic) -> bool:
    """Checks whether there is a unimodular 2-adic form with the invariants of the constituent c
    [CS, Ch. 15, Sec. 7.7]: for the type II, the dimension is even and the oddity is 0; for the type I, the oddity
    is congruent to the dimension mod 2, and in the dimensions 1 and 2 it is restricted by the sign (the forms are
    <a> and <a, b> with a, b odd, of sign (2 / a) or (2 / ab) and oddity a or a + b)."""
    if c.type == 'II':
        return c.dim % 2 == 0 and c.tr == 0
    if c.type != 'I' or (c.tr - c.dim) % 2:
        return False
    if c.dim == 1:
        return c.tr in ((1, 7) if c.sign == 1 else (3, 5))
    if c.dim == 2:
        return c.tr in ((0, 2, 6) if c.sign == 1 else (2, 4, 6))
    return True


def _bernoulli(n: int) -> List[Fraction]:
    """The Bernoulli numbers B_0, ..., B_n (with B_1 = -1/2)."""
    B = [Fraction(1)]
    for m in range(1, n + 1):
        B.append(-sum(comb(m + 1, k) * B[k] for k in range(m)) / (m + 1))
    return B


def _generalized_bernoulli(s: int, D: int) -> Fraction:
    """The generalized Bernoulli number B_{s, chi} = f^{s - 1} sum_{a = 1}^{f} chi(a) B_s(a / f) of the quadratic
    character chi = (D / .) (the Kronecker symbol) of a fundamental discriminant D or D = 1, of conductor
    f = |D|; B_s(x) = sum_k C(s, k) B_k x^{s - k} is the Bernoulli polynomial."""
    f, B = abs(D), _bernoulli(s)
    return f ** (s - 1) * sum(kronecker_symbol(D, a) * comb(s, k) * B[k] * Fraction(a, f) ** (s - k)
                              for a in range(1, f + 1) for k in range(s + 1))


def _diagonal_factor(p: int, species: int) -> Fraction:
    """The diagonal factor M_p of a Jordan constituent of the given species in the mass formula
    [CS4, (5) and Table 2]: 1 for the species 0+, 1 / (2 prod_{i=1}^{s} (1 - p^{-2i})) for the species 2s + 1,
    and 1 / (2 prod_{i=1}^{s-1} (1 - p^{-2i}) (1 - ε p^{-s})) for the species 2s of sign ε (given as ε 2s). Up
    to a power of p it is the reciprocal of the order of the orthogonal group of that species over F_p."""
    if species == 0:
        return Fraction(1)
    n = abs(species)
    f = Fraction(2)
    for i in range(2, n, 2):
        f *= 1 - Fraction(1, p ** i)
    if n % 2 == 0:
        f *= 1 - Fraction(1 if species > 0 else -1, p ** (n // 2))
    return 1 / f


def _p_mass(p: int, sym: Dict[int, ComPAdic | Com2Adic]) -> Tuple[Fraction, int]:
    """The p-mass m_p of a positive definite form with the p-adic symbol sym [CS4, (3)], as the pair (r, h)
    with m_p = r p^{h / 2}:
        m_p = prod_q M_p(f_q) * prod_{q < q'} (q' / q)^{n_q n_q' / 2} * 2^{n(I,I) - n(II)}
    (the diagonal product, the cross-product and the type factor). The last factor is present for p = 2 only:
    n(II) is the sum of the dimensions of the constituents of type II, and n(I,I) is the number of pairs of
    constituents f_q, f_2q that are both of type I. The species of a constituent f_q = q g of dimension n and
    sign ε [CS4, Sec. 5, Table 1]:
      * p odd: n for n odd, and n with the sign ((-1)^{n/2} det g / p) = (-1 / p)^{n/2} ε for n even;
      * p = 2: let 2t = n for the type II, and the largest even number less than n for the type I. The
        constituent is bound if f_{q/2} or f_{2q} is of type I, and free otherwise. Its octane value is 0 or 4
        for the type II with ε = 1 or -1, and for the type I the number of entries = 1 mod 4 minus the number
        of entries = 3 mod 4 of a diagonalization of g, which is the oddity plus 4 for ε = -1. The species is
        2t + 1 if the constituent is bound or its octane value is ±2 mod 8, 2t with the sign + if the octane
        value is 0 or ±1, and with the sign - if it is 4 or ±3. The constituents of dimension zero ("love
        forms", of type II and octane value 0) are taken into account as well [CS4, Sec. 6]: a bound one has
        the species 1 and contributes the factor 1/2, a free one the factor 1 (for an odd unimodular form the
        bound ones are f_{1/2} and f_2).
    The octane value of a free constituent does not depend on the Jordan decomposition: no oddity fusion
    applies to it, and sign walking changes its oddity by 4 together with its sign."""
    r = Fraction(1)
    # For p = 2, also the love forms next to the nonzero constituents: a bound one has the species 1
    zero = Com2Adic('II', 0, 1, 0)
    scales = sym.items() if p > 2 else [(e, sym.get(e, zero)) for e in range(min(sym) - 1, max(sym) + 2)]
    for e, c in scales:
        if p > 2:
            species = c.dim if c.dim % 2 else c.dim * c.sign * legendre_symbol(-1, p) ** (c.dim // 2)
        else:
            bound = any(k in sym and sym[k].type == 'I' for k in (e - 1, e + 1))
            even = c.dim if c.type == 'II' else 2 * ((c.dim - 1) // 2)
            octane = (c.tr + (4 if c.sign == -1 else 0)) % 8
            species = even + 1 if bound or octane in (2, 6) else (even if octane in (0, 1, 7) else -even)
        r *= _diagonal_factor(p, species)
    if p == 2:
        n_II = sum(c.dim for c in sym.values() if c.type == 'II')
        n_I_I = sum(1 for e, c in sym.items() if c.type == 'I' and e + 1 in sym and sym[e + 1].type == 'I')
        r *= Fraction(2) ** (n_I_I - n_II)
    h = sum((e2 - e1) * sym[e1].dim * sym[e2].dim for e1 in sym for e2 in sym if e1 < e2)
    return r, h


class Genus:
    """The genus of an integral lattice.

    Attributes:
        sym: a dictionary {p: {e: constituent}} over the primes p dividing the discriminant
            (equivalently, the exponent of the discriminant group), where e runs over the
            exponents of the scales p^e of the nonzero Jordan constituents, starting from
            e = 0 for the unimodular part; the constituents are ComPAdic for p odd and
            Com2Adic for p = 2.
        signature: the signature (n_+, n_-).
        parity: True if the lattice is odd, False if it is even.
    """

    def __init__(self, L: Lattice):
        primes = factorint(L.exp)
        # The largest scale of a Jordan constituent is the p-part of the exponent of L^∨/L
        self.sym = {p: self.symbol(L.A, p, primes[p]) for p in primes}
        self.signature = L.signature
        self.parity = L.parity

    @classmethod
    def from_symbol(cls, signature: Tuple[int, int], parity: bool, sym: Dict[int, Dict[int, tuple]]) -> Genus:
        """Creates the genus with the given signature (n_+, n_-), parity (True for odd) and p-adic symbols
        sym = {p: {e: constituent}}, in the format of the attribute sym (plain tuples are accepted for the
        constituents). The unimodular constituents (e = 0) can be omitted, as in the notation of Conway-Sloane:
        they are then recovered from the rank, the determinant d = (-1)^{n_-} prod_p p^{sum_e e n_e} and the
        oddity formula. Namely [CS, Ch. 15, Thm. 11], the symbols are those of a lattice iff
          (a) for every p, the product of the signs of the constituents is (u / p) for p odd and (2 / u) for
              p = 2, where u = d / p^{v_p(d)} (this gives the sign of the unimodular constituent);
          (b) the oddity formula holds: n_+ - n_- + sum_{p odd} (p-excess) = oddity mod 8 (this gives the oddity
              of the unimodular 2-adic constituent, when it is of type I);
          (c) every 2-adic constituent exists (see _exists_2adic); the unimodular one is of type I iff the
              lattice is odd.
        Raises ValueError if the conditions do not hold. The 2-adic symbol is the symbol of any Jordan
        decomposition (see __eq__). It can also be a formal symbol obtained from such a symbol by sign walking,
        with constituents that do not exist themselves, as it happens for the canonical symbols of Conway-Sloane
        written with the oddities of the individual constituents: e.g. 1_{0}^{-2}2_{2}^{2} for <1, 7> + <2, 10>,
        which is 1_{0}^{2}2_{6}^{-2}. It is then replaced by an equivalent symbol of a Jordan decomposition."""
        n_pos, n_neg = signature
        n = n_pos + n_neg
        if n_pos < 0 or n_neg < 0 or n == 0:
            raise ValueError(f"Invalid signature {signature}")
        loc = {2: {}}
        for p, cs in sym.items():
            if not isprime(p):
                raise ValueError(f"{p} is not a prime")
            loc[p] = {e: (Com2Adic(*c) if p == 2 else ComPAdic(*c)) for e, c in cs.items()}
            if any(e < 0 or c.dim < 1 or c.sign not in (1, -1) for e, c in loc[p].items()):
                raise ValueError(f"Invalid constituent in the {p}-adic symbol")
        det = (-1) ** n_neg * prod(p ** sum(e * c.dim for e, c in cs.items()) for p, cs in loc.items())
        # The dimension and the sign of the unimodular constituent that makes condition (a) hold
        missing = {}
        for p, cs in loc.items():
            dim = n - sum(c.dim for c in cs.values())
            if dim < 0 or (dim > 0 and 0 in cs):
                raise ValueError(f"The dimensions of the {p}-adic constituents do not sum up to the rank {n}")
            u = det // p ** sum(e * c.dim for e, c in cs.items())
            sign = (_sign2(u) if p == 2 else legendre_symbol(u % p, p)) * prod(c.sign for c in cs.values())
            if dim > 0:
                missing[p] = (sign, dim)
            elif sign != 1:
                raise ValueError(f"The signs of the {p}-adic symbol do not agree with the determinant {det}")
        for p, (sign, dim) in missing.items():
            if p > 2:
                loc[p][0] = ComPAdic(sign, dim)
        oddity = (n_pos - n_neg + sum(_excess(p, cs) for p, cs in loc.items() if p > 2)) % 8
        if 2 in missing:
            sign, dim = missing[2]
            loc[2][0] = Com2Adic('I', (oddity - _oddity(loc[2])) % 8, sign, dim) if parity \
                else Com2Adic('II', 0, sign, dim)
        if _oddity(loc[2]) != oddity:
            raise ValueError("The oddity formula does not hold")
        if not all(_exists_2adic(c) for c in loc[2].values()):
            loc[2] = cls._realize_2adic(loc[2])
        if parity != (0 in loc[2] and loc[2][0].type == 'I'):
            raise ValueError("The type of the unimodular 2-adic constituent does not agree with the parity")
        G = cls.__new__(cls)
        G.sym = {p: dict(sorted(cs.items())) for p, cs in sorted(loc.items()) if any(e > 0 for e in cs)}
        G.signature = (n_pos, n_neg)
        G.parity = bool(parity)
        return G

    @classmethod
    def _realize_2adic(cls, sym: Dict[int, Com2Adic]) -> Dict[int, Com2Adic]:
        """Returns a 2-adic symbol with existing constituents (see _exists_2adic) that is equivalent to the formal
        symbol sym, i.e. has the same dimensions, types and invariants (a), (b) of __eq__; raises ValueError if
        there is none. The signs and oddities closest to the given ones are tried first."""
        options = []
        for e, c in sorted(sym.items()):
            cands = [Com2Adic(c.type, t, sign, c.dim) for sign in (c.sign, -c.sign)
                     for t in ([(c.tr + k) % 8 for k in range(0, 8, 2)] if c.type == 'I' else [0])]
            options.append([(e, x) for x in cands if _exists_2adic(x)])
        for choice in product(*options):
            if cls.same_symbol(2, dict(choice), sym):
                return dict(choice)
        raise ValueError("There is no 2-adic form with these constituents")

    @classmethod
    def from_string(cls, s: str) -> Genus:
        """Creates the genus from its symbol, e.g. "I_{4, 0}(2_1^{+1}3^{-1})" or "II_{1, 9}": the parity I or II
        with the signature, and in the brackets the constituents q^{ε n} (p odd, or p = 2 and type II; the latter
        also as q_{II}^{ε n}) and q_{t}^{ε n} (p = 2 and type I), where q = p^e is the scale; the exponent is in
        braces, the braces of the subscripts and the spaces are optional. This is the notation of str(), which is
        parsed back to the same genus, and the one of Conway-Sloane with the oddities of the individual
        constituents: the unimodular constituents can be omitted (see from_symbol), and the p-adic symbols can be
        separated by colons. A unimodular constituent 1^{...} belongs to the prime of the other constituents
        between the same colons if there is only one such prime, and otherwise to p = 2 if it has a subscript.
        Raises ValueError if the string is not of this form or if there is no such genus."""
        head = re.fullmatch(r"\s*(II|I)_\{?\s*(\d+)\s*,\s*(\d+)\s*\}?\s*(?:\((.*)\))?\s*", s)
        if head is None:
            raise ValueError(f"Invalid genus symbol: {s}")
        constituent = r"(\d+)(?:_\{?(II|\d+)\}?)?\^\{([+-]?\d+)\}"
        sym = {}
        for group in (head.group(4) or "").split(":"):
            if re.fullmatch(rf"(?:\s*{constituent})*\s*", group) is None:
                raise ValueError(f"Invalid genus symbol: {s}")
            items = [(int(q), t, int(m)) for q, t, m in re.findall(constituent, group)]
            scales = {q: factorint(q) for q, _, _ in items}
            if any(len(f) > 1 for f in scales.values()):
                raise ValueError(f"The scale of a constituent is not a prime power: {s}")
            primes = {p for f in scales.values() for p in f}
            for q, t, m in items:
                if q > 1:
                    (p, e), = scales[q].items()
                elif len(primes) == 1:
                    (p,), e = primes, 0
                elif t:
                    p, e = 2, 0
                else:
                    raise ValueError(f"The prime of a unimodular constituent is not determined: {s}")
                if m == 0 or e in sym.setdefault(p, {}) or (t and p > 2):
                    raise ValueError(f"Invalid genus symbol: {s}")
                sign, dim = (1 if m > 0 else -1), abs(m)
                if p > 2:
                    sym[p][e] = ComPAdic(sign, dim)
                elif t in ("", "II"):
                    sym[p][e] = Com2Adic('II', 0, sign, dim)
                else:
                    sym[p][e] = Com2Adic('I', int(t) % 8, sign, dim)
        return cls.from_symbol((int(head.group(2)), int(head.group(3))), head.group(1) == "I", sym)

    @property
    def rank(self) -> int:
        """The rank n_+ + n_-."""
        return sum(self.signature)

    @property
    def det(self) -> int:
        """The determinant: (-1)^{n_-} times the product of the scales of the Jordan constituents (with their
        dimensions as multiplicities) over the primes p dividing the discriminant."""
        scales = prod(p ** sum(e * c.dim for e, c in cs.items()) for p, cs in self.sym.items())
        return (-1) ** self.signature[1] * scales

    def local_symbol(self, p: int) -> Dict[int, ComPAdic | Com2Adic]:
        """Returns the p-adic symbol {e: constituent} for any prime p, including the primes not dividing the
        discriminant, for which sym has no entry: the form is then unimodular of rank n, with the sign
        (det / p) for p odd; for p = 2 its sign is (2 / det), its type is I iff the lattice is odd, and then
        its oddity is given by the oddity formula (see from_symbol)."""
        if p in self.sym:
            return dict(self.sym[p])
        if p > 2:
            return {0: ComPAdic(legendre_symbol(self.det % p, p), self.rank)}
        if not self.parity:
            return {0: Com2Adic('II', 0, _sign2(self.det), self.rank)}
        oddity = self.signature[0] - self.signature[1] + sum(_excess(q, cs) for q, cs in self.sym.items())
        return {0: Com2Adic('I', oddity % 8, _sign2(self.det), self.rank)}

    def mass(self) -> Fraction:
        """The mass of the genus of definite lattices: the sum of 1 / |O(L)| over the classes L of the genus,
        by the mass formula of Smith-Minkowski-Siegel in the form of Conway-Sloane [CS4, (2)]. For n >= 2 and
        the determinant d > 0 (a negative definite genus has the mass of its negative),
            mass = 2 pi^{-n(n+1)/4} prod_{j=1}^{n} Gamma(j / 2) * prod_p 2 m_p,
        where m_p is the p-mass (see _p_mass); for n = 1 the leading factor 2 is replaced by 1 [CS4, Sec. 6],
        and the mass is 1/2. For p not dividing 2d the p-mass takes the standard value [CS4, (6)]
            std_p = 1 / (2 prod_{k=1}^{s-1} (1 - p^{-2k}) (1 - chi(p) p^{-s})),   s = ceil(n / 2),
        where the last factor is present for n even only, and chi = (D / .) is the quadratic character of
        Q(sqrt((-1)^s d)), of fundamental discriminant D (chi = 1 and D = 1 if (-1)^s d is a square). So
            mass = 2 pi^{-n(n+1)/4} prod_j Gamma(j / 2) * zeta(2) zeta(4) ... zeta(2s - 2) L(s, chi)
                   * prod_{p | 2d} m_p / std_p,
        and with zeta(2k) = |B_2k| (2 pi)^{2k} / (2 (2k)!) and L(s, chi) = |B_{s,chi}| (2 pi)^s sqrt(|D|) /
        (2 s! |D|^s) all powers of pi cancel; the square roots (of |D| and of the cross-terms
        (q' / q)^{n_q n_q' / 2} of the p-masses) multiply to a rational number.
        Raises ValueError for an indefinite genus.

        This is the standard mass of [CS4, (7)] times prod_{p | 2d} m_p / std_p, with one difference of
        convention: the series zeta_D(s) of [CS4, (8), (9)] is the sum over the odd m of the Jacobi symbols
        ((-1)^s d / m) m^{-s}, that is, L(s, chi) without its Euler factors at the primes dividing 2d
        [CS4, (10)], and the standard p-mass of [CS4] has chi(p) = 0 for these primes accordingly.

        [CS4] J. H. Conway, N. J. A. Sloane, Low-dimensional lattices. IV. The mass formula,
        Proc. R. Soc. Lond. A 419 (1988), 259-286."""
        n = self.rank
        if 0 not in self.signature:
            raise ValueError("The mass is defined for definite lattices")
        d = abs(self.det)
        s = (n + 1) // 2
        B = _bernoulli(2 * s)
        mass = Fraction(2 if n >= 2 else 1)
        for j in range(1, n + 1):
            # Gamma(k) = (k - 1)!, Gamma(k + 1/2) = (2k)! sqrt(pi) / (4^k k!)
            k = j // 2
            mass *= factorial(k - 1) if j % 2 == 0 else Fraction(factorial(2 * k), 4 ** k * factorial(k))
        for k in range(1, s):
            mass *= abs(B[2 * k]) * 2 ** (2 * k - 1) / factorial(2 * k)
        square = 1  # the mass is multiplied by the square root of this number
        if n % 2 == 0:
            m = (-1) ** s * prod(p for p, e in factorint(d).items() if e % 2)
            D = m if m % 4 == 1 else 4 * m
            mass *= 2 ** (s - 1) * abs(_generalized_bernoulli(s, D)) / (factorial(s) * abs(D) ** s)
            square *= abs(D)
        for p in factorint(2 * d):
            sym = self.local_symbol(p)
            if self.signature[0] == 0:
                # The symbol of the negative of the form
                sym = {e: Com2Adic(c.type, -c.tr % 8, c.sign, c.dim) if p == 2
                       else ComPAdic(c.sign * legendre_symbol(-1, p) ** c.dim, c.dim) for e, c in sym.items()}
            r, h = _p_mass(p, sym)
            mass *= 2 * r
            square *= p ** h
            for k in range(1, s):
                mass *= 1 - Fraction(1, p ** (2 * k))
            if n % 2 == 0:
                mass *= 1 - Fraction(kronecker_symbol(D, p), p ** s)
        root = isqrt(square)
        if root * root != square:
            raise RuntimeError("The mass is not rational")
        return mass * root

    def __eq__(self, other: Genus) -> bool:
        """Checks whether the genera coincide.

        For p odd, the p-adic forms are isomorphic iff the dimensions and the signs agree
        for all scales. For p = 2, the comparison does not use the canonical 2-adic symbol
        of [CS, Ch. 15, Sec. 7.6] (its classical definition has problems pointed out by
        Allcock), but the criterion for the equivalence of two Jordan decompositions
        f = ⊕ f_{2^e}, f' = ⊕ f'_{2^e} of [CS, Ch. 15, Thm. 10]. In the form implemented
        here, if the constituents of f and f' have the same dimensions and types, then
        f and f' are isomorphic iff
          (a) prod_e ε_e = prod_e ε'_e, and
          (b) for every m such that f_{2^m} is of type II or zero (a zero constituent
              counts as type II), the quantity
                  O_m(f) = sum_{e < m} t_e + 4 * sum_{e: ε_e = -1} min(e, m)   (mod 8)
              coincides with O_m(f').
        Condition (a) holds automatically for lattices of the same determinant. For m
        larger than all scales, O_m(f) = sum_e t_e + 4 * #{e odd: ε_e = -1} is the oddity
        of f, and the conditions for larger m coincide with that for m = max(e) + 1.
        If f_{2^m} and f_{2^{m+1}} are both of type II, then (b) for m and m + 1 says that
        the product of the signs ε_e for e > m is the same for f and f' (signs cannot walk
        between different trains).

        The quantities in (a) and (b) are invariant under the moves relating Jordan
        decompositions of the same form [CS, Ch. 15, Sec. 7.5]: oddity fusion (only the total
        oddity of a compartment, a maximal run of type I constituents of consecutive scales,
        is an invariant; a compartment never contains m, so it lies entirely below or above
        m), and sign walking (changing the signs of f_{2^e} and f_{2^{e+1}}, one of which is
        of type I, together with the total oddity of a compartment containing one of them
        by 4; this changes O_m(f) by 4 (min(e, m) + min(e + 1, m)) + 4 [the compartment lies
        below m], which is 0 mod 8 in all cases)."""
        if not isinstance(other, Genus):
            return NotImplemented
        if self.signature != other.signature or self.parity != other.parity:
            return False
        if sorted(self.sym.keys()) != sorted(other.sym.keys()):
            return False
        return all(self.same_symbol(p, self.sym[p], other.sym[p]) for p in self.sym.keys())

    @staticmethod
    def same_symbol(p: int, a: Dict[int, ComPAdic | Com2Adic], b: Dict[int, ComPAdic | Com2Adic]) -> bool:
        """Checks whether two p-adic symbols (dictionaries {e: constituent}, as returned by symbol()) are symbols
        of isomorphic p-adic forms; see __eq__ for the criterion."""
        # The scales and dimensions of the constituents are invariants for all p
        if sorted(a.keys()) != sorted(b.keys()):
            return False
        if any([a[e].dim != b[e].dim for e in a.keys()]):
            return False
        signdiff = [e for e in a.keys() if a[e].sign != b[e].sign]
        if p > 2:
            return len(signdiff) == 0
        # Condition (a)
        if len(signdiff) % 2 != 0:
            return False
        # The types are invariants
        if any([a[e].type != b[e].type for e in a.keys()]):
            return False
        # Condition (b) for the scales m of type II, including the zero constituents
        # up to max(e) + 1. The sign terms enter with a factor 4, so the difference
        # O_m(f) - O_m(f') only depends on the parity of the sum over the scales
        # with different signs.
        typeII = [e for e in a.keys() if a[e].type == 'II'] + [e for e in range(max(a.keys()) + 2) if e not in a.keys()]
        for m in typeII:
            lhs = sum([a[e].tr - b[e].tr for e in range(m) if e in a.keys()])
            rhs = 4 * sum([min(x, m) for x in signdiff], start=0)
            if (rhs - lhs) % 8 != 0:
                return False
        return True

    def str(self, p = None):
        """Returns the genus symbol in LaTeX notation, e.g. II_{1, 9} for U + E8(-1) (no brackets for a
        unimodular lattice), or I_{2, 1}(1_{4}^{-2}4_{7}^{1}:1^{-2}3^{1}) for diag(1, -4, 3), or the p-adic symbol if p is given
        (the empty string if p does not divide the discriminant). Each constituent is written
        as q^{ε n} for p odd, q_{t}^{ε n} for p = 2 and type I, and q^{ε n} for p = 2 and
        type II, including the unimodular constituent q = 1. The 2-adic part is written for
        the Jordan decomposition found by symbol(), not in a canonical form, so lattices of
        the same genus can have different strings."""
        if p is None:
            s = "I_{"  if self.parity else "II_{"
            s += f"{self.signature[0]}, {self.signature[1]}" + "}("
            s += ":".join([self.str(p) for p in sorted(self.sym.keys())]) + ")"
            return s if len(self.sym.keys()) > 0 else s[:-2]
        if p not in self.sym:
            return ""
        if p > 2:
            return "".join([f"{p ** e}^" + "{" + f"{self.sym[p][e].sign * self.sym[p][e].dim}" + "}" for e in sorted(self.sym[p].keys())])
        s = ""
        for e in sorted(self.sym[2].keys()):
            if self.sym[2][e].type == 'I':
                s += f"{2 ** e}_" + "{" + f"{self.sym[2][e].tr}" + "}^{" + f"{self.sym[2][e].sign * self.sym[2][e].dim}" + "}"
            else:
                s += f"{2 ** e}" + "^{" + f"{self.sym[2][e].sign * self.sym[2][e].dim}" + "}"
        return s

    @staticmethod
    def symbol(A: IMat, p: int, e: int) -> Dict[int, ComPAdic | Com2Adic]:
        """Computes the p-adic symbol of the nondegenerate form with Gram matrix A, given
        that the scales of its Jordan constituents are at most p^e (e.g. p^e is the p-part
        of the exponent of the discriminant group). Returns the dictionary {k: constituent}
        over the exponents k of the scales p^k of the nonzero constituents.

        The Jordan decomposition is found recursively: after dividing A by the largest
        power p^s dividing all its entries, a 1 x 1 block with a unit entry (type I), or for
        p = 2 an even 2 x 2 block with a unit determinant (type II), is split off by taking
        the Schur complement, and the constituent of scale p^s of the result is updated.
        The computations are done modulo q = p^{e+1} (p odd) or 2^{e+3}: a form is determined
        up to isomorphism by its Gram matrix modulo q. Each division by p loses one p-adic
        digit, but the total scale never exceeds p^e, so at least one (p odd) or three (p = 2)
        digits remain for the unit parts, enough to determine their square classes."""
        M = A.copy()
        r = nrows(M)
        if r == 0:
            return {}
        if p == 2:
            q = p ** (e + 3)
        else:
            q = p ** (e + 1)
        # The scale of the next constituent, relative to the scale of A
        scale = 0
        R = M % p
        while not any(R.flatten().tolist()):
            scale += 1
            if scale > e:
                raise ValueError("The exponent is too small or the matrix is singular")
            M = M // p
            R = M % p

        def p_invert(n, q):
            _, m, _, _, _ = euclid(n, q)
            if (m * n) % q != 1:
                raise ValueError("p-adic inversion failed")
            return m

        def sign(n, p):
            """The sign of a p-adic unit n: the Legendre symbol (n / p) for p odd,
            and the Kronecker symbol (2 / n) for p = 2."""
            if p > 2:
                return legendre_symbol(n, p)
            return 1 if n % 8 in [1, 7] else -1

        def exch(M, i, j):
            """Swaps the basis vectors i and j."""
            x = M[i, :].copy()
            M[i, :] = M[j, :]
            M[j, :] = x
            x = M[:, i].copy()
            M[:, i] = M[:, j]
            M[:, j] = x

        def type_I(M, i0):
            """Splits off the 1 x 1 block M[i0, i0], a p-adic unit."""
            exch(M, 0, i0)
            M %= q
            a = p_invert(M[0, 0], q)
            M[1:, 1:] -= a * (M[1:, 0:1] @ M[0:1, 1:])
            s = Genus.symbol(M[1:, 1:], p, e)
            s = {x + scale: s[x] for x in s.keys()}
            if p > 2:
                if scale in s:
                    s[scale] = ComPAdic(s[scale].sign * sign(M[0, 0], p), s[scale].dim + 1)
                else:
                    s[scale] = ComPAdic(sign(M[0, 0], p), 1)
            else:
                # Adding an odd 1 x 1 block makes the constituent odd
                if scale in s and s[scale].type == 'I':
                    s[scale] = Com2Adic('I', (M[0, 0] + s[scale].tr) % 8, s[scale].sign * sign(M[0, 0], 2), s[scale].dim + 1)
                elif scale in s and s[scale].type == 'II':
                    s[scale] = Com2Adic('I', M[0, 0] % 8, s[scale].sign * sign(M[0, 0], 2), s[scale].dim + 1)
                else:
                    s[scale] = Com2Adic('I', M[0, 0] % 8, sign(M[0, 0], 2), 1)
            return s

        def type_II(M, i0, j0):
            """For p = 2, splits off the 2 x 2 block on the basis vectors i0, j0, with even
            diagonal and odd off-diagonal entries (so its determinant is a 2-adic unit)."""
            exch(M, 0, i0)
            exch(M, 1, j0)
            M %= q
            det = M[0, 0] * M[1, 1] - M[0, 1] ** 2
            B = p_invert(det % q, q) * imat([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]])
            M[2:, 2:] -= M[2:, 0:2] @ B @ M[0:2, 2:]
            s = Genus.symbol(M[2:, 2:], p, e)
            s = {x + scale: s[x] for x in s.keys()}
            # An even block does not change the type or the oddity of the constituent
            if scale in s and s[scale].type == 'I':
                s[scale] = Com2Adic('I', s[scale].tr, sign(det, 2) * s[scale].sign, s[scale].dim + 2)
            elif scale in s and s[scale].type == 'II':
                s[scale] = Com2Adic('II', 0, sign(det, 2) * s[scale].sign, s[scale].dim + 2)
            else:
                s[scale] = Com2Adic('II', 0, sign(det, 2), 2)
            return s

        if r == 1:
            return {scale: ComPAdic(sign(M[0, 0], p), 1)} if p > 2 else {scale: Com2Adic('I', M[0, 0] % 8, sign(M[0, 0], 2), 1)}
        # A diagonal entry that is a unit gives a 1 x 1 block
        i0 = min([r] + [i for i in range(r) if R[i, i] != 0])
        if i0 < r:
            return type_I(M, i0)
        # All diagonal entries are divisible by p, so some off-diagonal entry M[i0, j0]
        # with i0 < j0 is a unit
        i0, j0 = min([(i, j) for i, j in product(range(r), repeat=2) if R[i, j] != 0])
        if p > 2:
            # Replacing the basis vector i0 by the sum of the vectors i0 and j0 gives the
            # diagonal entry M[i0, i0] + 2 M[i0, j0] + M[j0, j0] = 2 M[i0, j0], a unit
            M[i0, :] += M[j0, :]
            M[:, i0] += M[:, j0]
            return type_I(M, i0)
        else:
            return type_II(M, i0, j0)
