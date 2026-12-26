"""A database of positive definite lattices, built from the Catalogue of Lattices of G. Nebe and
N. J. A. Sloane (https://www.math.rwth-aachen.de/~Gabriele.Nebe/LATTICES/).

The catalogue is one text file (data/union by default): the records of all lattices, one after another. It was
written by hand over many years, so the names of the fields, the layouts of the matrices and the stated
invariants vary and are not always right. The database is built from it once (build(), or
`python -m lattice.database build`) and written as JSON lines (data/nebe_sloane.jsonl by default), one lattice
per line; its invariants are computed from the Gram matrix, and the invariants stated in the catalogue are kept
next to them for comparison.

    from lattice.database import Database
    db = Database()
    db.select(rank=8, det=1)                  # the entries with these invariants
    db.select(rank=range(2, 9), parity="even", where=lambda e: e.det % 3 == 0)
    db["E8"].lattice()                        # the entry with this id (or name), as a Lattice
    db.find(D_lat(4))                         # the entries isometric to a given lattice

The catalogue
-------------
A record is a sequence of fields. A field starts with a line "%KEY", possibly followed on the same line by a
comment, as in "%BASIS (multiplied by 2)", and consists of the lines up to the next such line. A record starts
with the field NAME and normally ends with the empty field LAST_LINE. parse_catalogue() reads the records as
they are, only bringing the keys to a common spelling (DIM is DIMENSION, DETERMINANT is DET, and so on).

The Gram matrix of a record
---------------------------
It is read from the field GRAM: the entries row by row, as a full matrix or as its lower (or upper) triangle,
possibly after a header ("n n", "n 0", "n", "nxn", "n^2"), and possibly in the syntax of Magma, Maple or PARI.
The layout is found from the number of entries and the dimension, and the matrix has to be symmetric and
positive definite. Entries written as decimal numbers are replaced by the nearest fractions with small
denominators, and the record is dropped if they are not such fractions up to the precision they are written
with (the lattices with irrational Gram matrices).

If there is no field GRAM, the Gram matrix is B B^T / c, where B is the integer matrix of the field BASIS and
c is the square of the factor that the basis is stated to be multiplied by. If the factor is not stated, it is
found from the stated determinant.

A rational Gram matrix G is replaced by the integral matrix s G with the smallest positive integer s, the
scale of the entry: the lattice of the catalogue is then L(1/s) for the lattice L of the database (D_n^* is
stored with the scale 4 for n odd and 2 for n even). The invariants of the entry are those of L.

The records for which no Gram matrix is obtained in this way are not in the database; they are listed with
the reasons in the metadata file written next to the database.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from fractions import Fraction
from math import isqrt, lcm
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

import flint as fl
import numpy as np
from sympy import factorint

from lattice.enumeration import FPSearch
from lattice.genus import Genus
from lattice.lattice import Lattice

DATA = Path(__file__).resolve().parents[2] / "data"
SOURCE = DATA / "union"
DATABASE = DATA / "nebe_sloane.jsonl"

# ---------------------------------------------------------------------------------------------
# The records of the catalogue

# The other spellings of the keys
_ALIASES = {
    "NAMB": "NAME", "DIM": "DIMENSION", "DETERMINANT": "DET", "MINIMUM": "MINIMAL_NORM",
    "KISS": "KISSING_NUMBER", "KISSING_NUMBEWR": "KISSING_NUMBER", "LASTLINE": "LAST_LINE",
    "REFERENCE": "REFERENCES", "GRAM_MATRIX": "GRAM", "GRAM_MAPLE": "GRAM", "MAGMA": "GRAM", "BASE": "BASIS",
    "DENS": "DENSITY", "THETA": "THETA_SERIES", "REMARKS": "NOTES", "COMMENTS": "NOTES",
}
# The keys written as two words
_TWO_WORDS = {"GRAM MATRIX", "LAST LINE", "KISSING NUMBER", "GROUP ORDER", "GROUP GENERATORS", "MINIMAL NORM"}
_KEY_LINE = re.compile(r"^\s*%\s*([A-Z_]+)(.*)$")


def _key_line(line: str) -> Tuple[str, str] | None:
    """Splits a line "%KEY comment" into the key, in the common spelling, and the comment; None for a line
    of another kind."""
    m = _KEY_LINE.match(line)
    if m is None:
        return None
    key, rest = m.group(1), m.group(2)
    second = re.match(r"\s+([A-Z]+)\b(.*)$", rest)
    if second is not None and f"{key} {second.group(1)}" in _TWO_WORDS:
        key, rest = f"{key}_{second.group(1)}", second.group(2)
    return _ALIASES.get(key, key), rest.strip()


def parse_catalogue(path: str | Path = SOURCE) -> List[Dict[str, Any]]:
    """The records of the catalogue, in the order of the file, as dictionaries with
        name: the name of the lattice,
        lines: the numbers [first, last] of the lines of the record in the file (1-based, inclusive),
        fields: the list of the fields (key, comment, text) in the order of the record; a key can be repeated.
    """
    lines = Path(path).read_text(errors="replace").splitlines()
    return _parse_lines(lines, 1)


def _parse_lines(lines: List[str], first: int) -> List[Dict[str, Any]]:
    """parse_catalogue() for a list of lines, the first of which has the given number in the file."""
    records = []
    record = None
    closed = False
    for number, line in enumerate(lines, start=first):
        split = _key_line(line)
        if split is not None and split[0] == "NAME":
            record = {"lines": [number, number], "fields": []}
            records.append(record)
            closed = False
        if record is None:
            continue
        if split is not None:
            record["fields"].append([split[0], split[1], []])
        else:
            record["fields"][-1][2].append(line)
        # The lines after LAST_LINE are not a part of the record
        if not closed:
            record["lines"][1] = number
        closed = closed or (split is not None and split[0] == "LAST_LINE")
    for record in records:
        record["fields"] = [(key, comment, "\n".join(text).strip("\n")) for key, comment, text in record["fields"]]
        record["name"] = " ".join(record["fields"][0][2].split())
    return records


def _fields(record: Dict[str, Any], key: str) -> List[Tuple[str, str]]:
    """The fields of a record with the given key, as pairs (comment, text)."""
    return [(comment, text) for k, comment, text in record["fields"] if k == key]


def _text(record: Dict[str, Any], *keys: str) -> str:
    """The texts of the fields with the given keys, joined."""
    parts = [text.strip("\n") for key in keys for _, text in _fields(record, key)]
    return "\n".join(p for p in parts if p.strip())


# ---------------------------------------------------------------------------------------------
# Numbers and matrices

_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][-+]?\d+)?(?:/\d+)?")
# The words of the syntax of Magma, Maple and PARI around the entries of a matrix
_SYNTAX = re.compile(r"\b(?:LatticeWithGram|LatticeWithBasis|Lattice|MatrixAlgebra|MatrixRing|KMatrixSpace|"
                     r"RMatrixSpace|IntegerRing|Integers|Rationals|RationalField|Matrix|matrix|array|Mat|ZZ|QQ)\b")


def _fraction(token: str) -> Fraction:
    """The value of a number written as an integer, a decimal number or a fraction."""
    return Fraction(token.replace("d", "e").replace("D", "e"))


def _numbers(text: str) -> List[Fraction]:
    """The numbers of a block of text with a matrix, in the order they are written. The names, brackets and
    separators of Magma, Maple and PARI are skipped. Raises ValueError if anything else is left."""
    text = re.sub(r"\d+\s*\.\.\s*\d+", " ", text)          # the ranges 1..n of Maple
    text = re.sub(r"\b(\d+)\s*x\s*(\d+)\b", r"\1 \2", text)  # the header n x n
    text = re.sub(r"[A-Za-z_]\w*\s*:=", " ", text)         # the assignment of Magma and Maple
    text = _SYNTAX.sub(" ", text)
    tokens = re.sub(r"[\[\](){},;:\\!|]", " ", text).split()
    for token in tokens:
        if _NUMBER.fullmatch(token) is None:
            raise ValueError(f"not a number: {token[:20]!r}")
    return [_fraction(token) for token in tokens]


def _rationalize(values: List[Fraction], decimal: bool, max_denominator: int = 1000) -> List[Fraction]:
    """Replaces the numbers that were written as decimal numbers by the nearest fractions with denominators at
    most max_denominator. Raises ValueError if a number is farther than 10^-8 (relatively) from such a
    fraction: the precision of the catalogue is 12 digits."""
    if not decimal:
        return values
    result = []
    for x in values:
        r = x.limit_denominator(max_denominator)
        if abs(x - r) > Fraction(1, 10 ** 8) * max(1, abs(x)):
            raise ValueError(f"irrational entry {float(x)!r}")
        result.append(r)
    return result


def _is_integer(x: Fraction, *values: int) -> bool:
    return x.denominator == 1 and (not values or x.numerator in values)


def _symmetric_matrices(T: List[Fraction], n: int, row_lengths: List[int]) -> List[List[List[Fraction]]]:
    """The symmetric n x n matrices with positive diagonals that the list of numbers T can be read as: the full
    matrix or its lower (or upper, by the lengths of the lines) triangle, after a header of at most two
    numbers: "n n", "n 0", "n", or "n^2" for the full matrix."""
    found = []
    tri = n * (n + 1) // 2
    for h in (0, 1, 2):
        if len(T) < h or (h == 1 and not _is_integer(T[0], n, n * n)):
            continue
        if h == 2 and not (_is_integer(T[0], n) and _is_integer(T[1], n, 0)):
            continue
        body = T[h:]
        if len(body) == n * n:
            M = [body[i * n:(i + 1) * n] for i in range(n)]
        elif len(body) == tri and not (h == 1 and n > 1 and _is_integer(T[0], n * n)):
            # The upper triangle, if the lines of the block have the lengths n, n - 1, ..., 1
            upper = n > 1 and row_lengths[-n:] == list(range(n, 0, -1))
            M = [[Fraction(0)] * n for _ in range(n)]
            k = 0
            for i in range(n):
                for j in (range(i, n) if upper else range(i + 1)):
                    M[i][j] = M[j][i] = body[k]
                    k += 1
        else:
            continue
        if all(M[i][i] > 0 for i in range(n)) and all(M[i][j] == M[j][i] for i in range(n) for j in range(i)):
            if M not in found:
                found.append(M)
    return found


def _is_positive_definite(M: List[List[Fraction]]) -> bool:
    n = len(M)
    s = lcm(*[x.denominator for row in M for x in row])
    A = fl.fmpz_mat(n, n, [int(x * s) for row in M for x in row])
    if A.det() <= 0:
        return False
    coeffs = [c for c in A.charpoly().coeffs() if c != 0]
    return sum(1 for a, b in zip(coeffs, coeffs[1:]) if (a > 0) != (b > 0)) == n


def _numeric_prefix(text: str) -> str:
    """The lines of a block up to the first line that is not a line of a matrix (some matrices are followed by
    the output of the program that found them)."""
    lines = text.splitlines()
    for k, line in enumerate(lines):
        try:
            _numbers(line)
        except ValueError:
            return "\n".join(lines[:k])
    return text


def _read_gram(text: str, dimension: int | None) -> List[List[Fraction]]:
    """The Gram matrix written in a block of text (see the module docstring), for a lattice of the given
    dimension, if it is stated. Raises ValueError if the block is not read as exactly one symmetric positive
    definite matrix."""
    # A header "n n /d" or "n 0 /d": the entries are to be divided by d
    divisor = 1
    lines = text.strip("\n").split("\n")
    m = re.fullmatch(r"(\s*\d+(?:\s+|\s*x\s*)\d+)\s*/\s*(\d+)\s*", lines[0])
    if m is not None:
        divisor = int(m.group(2))
        text = "\n".join([m.group(1)] + lines[1:])
    try:
        T = _numbers(text)
    except ValueError:
        text = _numeric_prefix(text)
        if not text.strip():
            raise
        T = _numbers(text)
    if not T:
        raise ValueError("no entries")
    decimal = re.search(r"\d\.\d|(?<!\d)\.\d|\d[eEdD][-+]?\d", text) is not None
    row_lengths = [len(line.split()) for line in text.splitlines() if line.strip()]
    sizes = [dimension] if dimension is not None else []
    # The dimension can also be read from the header, or from the number of entries
    if _is_integer(T[0]) and T[0] > 0:
        sizes += [int(T[0]), isqrt(int(T[0]))]
    sizes += [isqrt(len(T)), (isqrt(8 * len(T) + 1) - 1) // 2]
    for n in dict.fromkeys(sizes):
        if n <= 0:
            continue
        found = [M for M in _symmetric_matrices(T, n, row_lengths)]
        if not found:
            continue
        found = [[[x / divisor for x in _rationalize(row, decimal)] for row in M] for M in found]
        found = [M for M in found if _is_positive_definite(M)]
        if len(found) == 1:
            return found[0]
        raise ValueError("not positive definite" if not found else "ambiguous layout")
    raise ValueError(f"{len(T)} entries do not form a symmetric matrix with a positive diagonal"
                     + (f" of dimension {dimension}" if dimension is not None else ""))


def _basis_factor(comment: str, text: str) -> Fraction | None:
    """The number c such that the Gram matrix is B B^T / c, from the comment of the field BASIS (or the header
    of its text): the square of the factor that the basis is multiplied by. None if it is not stated."""
    s = comment.lower() + " " + text.lstrip()[:40].lower().split("\n")[0]
    m = re.search(r"(?:multiplied by|times|divided by)\s*(sqrt\s*\(\s*|(?:the )?square root of\s*)?(\d+)", s)
    if m is None:
        m = re.search(r"/\s*()(\d+)\s*$", text.lstrip().split("\n")[0])
        if m is None:
            return None
        return Fraction(int(m.group(2)) ** 2)
    c = int(m.group(2))
    return Fraction(c if m.group(1) else c * c)


def _read_basis(text: str, dimension: int | None) -> List[List[int]]:
    """The integer matrix of a field BASIS, with the basis vectors as rows: rows of digits without spaces, or
    numbers row by row, possibly after a header "r c" (or "rxc /d", or r alone in the syntax of Magma)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # Rows of digits: every line is one or two strings of digits, of the same total length
    digits = ["".join(line.split()) for line in lines]
    if lines and all(d.isdigit() for d in digits) and len(set(map(len, digits))) == 1 \
            and all(len(line.split()) <= 2 for line in lines) and len(digits[0]) >= max(len(lines), 8):
        return [[int(ch) for ch in d] for d in digits]
    first = re.sub(r"/\s*\d+\s*$", "", lines[0]) if lines else ""
    T = _numbers("\n".join([first] + lines[1:]))
    if any(x.denominator != 1 for x in T):
        raise ValueError("the basis is not integral")
    T = [int(x) for x in T]
    candidates = []
    if len(T) >= 2 and T[0] * T[1] == len(T) - 2:
        candidates.append((T[0], T[1], T[2:]))
    if len(T) >= 1 and T[0] > 0 and (len(T) - 1) % T[0] == 0:
        candidates.append((T[0], (len(T) - 1) // T[0], T[1:]))
    if dimension and len(T) % dimension == 0:
        candidates.append((dimension, len(T) // dimension, T))
    for r, c, body in candidates:
        if c >= r and (dimension is None or r == dimension):
            return [body[i * c:(i + 1) * c] for i in range(r)]
    raise ValueError(f"{len(T)} entries do not form a basis")


# ---------------------------------------------------------------------------------------------
# The stated invariants

def _value(text: str) -> Tuple[Fraction, bool] | None:
    """The number stated in a field such as DET or GROUP_ORDER, with the flag telling whether it is written as
    a decimal number (and so is approximate): an integer, a decimal number, a fraction, a product of prime
    powers such as "2^14 * 3^2 * 5" or "<2 14> <3 2> <5 1>", or two of these with "=" between them. None if
    the text is not of this form."""
    text = " ".join(text.split())
    for part in text.split("="):
        part = part.strip().rstrip(".")
        pairs = re.fullmatch(r"(?:<\s*\d+\s+\d+\s*>\s*)+", part)
        if pairs is not None:
            value = Fraction(1)
            for p, e in re.findall(r"<\s*(\d+)\s+(\d+)\s*>", part):
                value *= int(p) ** int(e)
            return value, False
        factors = re.split(r"\s*[*.x]\s*(?=\d)|\s+(?=\d+\^)", part) if "^" in part else [part]
        value, decimal = Fraction(1), False
        for factor in factors:
            m = re.fullmatch(r"(" + _NUMBER.pattern + r")(?:\s*\^\s*(\d+))?", factor.strip())
            if m is None:
                break
            decimal = decimal or re.search(r"[.eEdD]", m.group(1)) is not None
            value *= _fraction(m.group(1)) ** int(m.group(2) or 1)
        else:
            return value, decimal
    return None


def _dimension(record: Dict[str, Any]) -> int | None:
    """The stated dimension."""
    for _, text in _fields(record, "DIMENSION"):
        m = re.match(r"\s*(\d+)\b", text)
        if m is not None:
            return int(m.group(1))
    return None


def _stated(record: Dict[str, Any], key: str) -> Tuple[Fraction, bool] | None:
    """The number stated in the first field with the given key that has one."""
    for _, text in _fields(record, key):
        value = _value(text.strip().split("\n")[0]) if text.strip() else None
        if value is not None:
            return value
    return None


def _agree(stated: Tuple[Fraction, bool] | None, computed: Fraction) -> bool:
    """Whether a stated number agrees with the computed one: exactly, or up to 10^-5 (relatively) for a
    number written in decimals (the determinants are stated in single precision). A missing number agrees
    with anything."""
    if stated is None:
        return True
    value, decimal = stated
    return value == computed or (decimal and abs(value - computed) <= Fraction(1, 10 ** 5) * abs(computed))


def _record_gram(record: Dict[str, Any]) -> Tuple[List[List[Fraction]], str]:
    """The rational Gram matrix of a record and where it comes from ("gram" or "basis"); see the module
    docstring. Raises ValueError with the reasons if neither field gives a matrix."""
    n = _dimension(record)
    reasons = []
    for _, text in _fields(record, "GRAM"):
        try:
            return _read_gram(text, n), "gram"
        except ValueError as e:
            reasons.append(f"GRAM: {e}")
    det = _stated(record, "DET")
    for comment, text in _fields(record, "BASIS"):
        try:
            B = _read_basis(text, n)
            r = len(B)
            G = [[Fraction(sum(x * y for x, y in zip(u, v))) for v in B] for u in B]
            d = int(fl.fmpz_mat(r, r, [int(x) for row in G for x in row]).det())
            if d <= 0:
                raise ValueError("the rows of the basis are dependent")
            c = _basis_factor(comment, text)
            if c is None and "scale" in comment.lower() and det is None:
                raise ValueError("the scale of the basis is not known")
            if c is None and det is not None and not det[1]:
                # The factor from the determinant: det(B B^T) = c^r det
                q = Fraction(d) / det[0]
                root = Fraction(round(q.numerator ** (1 / r)), round(q.denominator ** (1 / r)))
                if root ** r != q:
                    raise ValueError("the determinant of the basis does not match the stated one")
                c = root
            G = [[x / (c or 1) for x in row] for row in G]
            if not _is_positive_definite(G):
                raise ValueError("not positive definite")
            if not _agree(det, Fraction(d) / (c or 1) ** r):
                raise ValueError("the determinant of the basis does not match the stated one")
            return G, "basis"
        except ValueError as e:
            reasons.append(f"BASIS: {e}")
    raise ValueError("; ".join(reasons) if reasons else "no Gram matrix and no basis")


def _number(stated: Tuple[Fraction, bool] | None) -> int | float | str | None:
    """A stated number for the JSON record: an integer, a float for a number written in decimals, and a
    string "p/q" for a fraction."""
    if stated is None:
        return None
    value, decimal = stated
    if value.denominator == 1:
        return int(value)
    return float(value) if decimal else str(value)


def _divisors(record: Dict[str, Any]) -> List[int] | None:
    """The stated elementary divisors other than 1, in the increasing order: the field DIVISORS is a list of
    numbers d or d^k. None if there is no such field or it is not of this form."""
    for _, text in _fields(record, "DIVISORS"):
        tokens = re.sub(r"[*,]", " ", text).split()
        if tokens and all(re.fullmatch(r"\d+(\^\d+)?", t) for t in tokens):
            divisors = []
            for t in tokens:
                d, _, k = t.partition("^")
                divisors += [int(d)] * int(k or 1)
            return sorted(d for d in divisors if d != 1)
    return None


def _prime_powers(divisors: List[int]) -> List[int]:
    """The prime powers p^k exactly dividing the given numbers, sorted: the catalogue lists the elementary
    divisors of the discriminant group either as the invariant factors or as these prime powers."""
    return sorted(p ** k for d in divisors for p, k in factorint(d).items())


_PROPERTY_NAMES = {"uniodular": "unimodular", "hermitianunimodular": "unimodularhermitian"}


def _properties(record: Dict[str, Any]) -> Dict[str, Any]:
    """The stated properties, from the lines "NAME = value" of the field PROPERTIES and the fields INTEGRAL,
    MODULAR and UNIMODULAR, with the names in lower case (integral, modular, unimodular, extremal, ...); the
    lines of another form are listed under the name "other"."""
    properties: Dict[str, Any] = {}
    other = []

    def add(name: str, value: str) -> None:
        name = name.lower()
        properties[_PROPERTY_NAMES.get(name, name)] = int(value) if re.fullmatch(r"-?\d+", value) else value

    for _, text in _fields(record, "PROPERTIES"):
        for line in text.splitlines():
            pairs = re.findall(r"([A-Za-z_]+)\s*=\s*([-\w]+)", line)
            for name, value in pairs:
                add(name, value)
            rest = re.sub(r"([A-Za-z_]+)\s*=\s*([-\w]+)", "", line).strip(" ,;.")
            if rest:
                other.append(line.strip())
    for key in ("INTEGRAL", "MODULAR", "UNIMODULAR"):
        for comment, text in _fields(record, key):
            value = (comment.lstrip("= ") or text).strip()
            if value:
                add(key, value.split()[0])
    if other:
        properties["other"] = other
    return properties


# ---------------------------------------------------------------------------------------------
# The computed invariants

def _minimum(A: fl.fmpz_mat, limit: int) -> Tuple[int, int | None]:
    """The minimal norm of the positive definite lattice with the Gram matrix A and the number of its minimal
    vectors (the kissing number); the number is None if there are more than limit of them. The vectors of norm
    at most the smallest diagonal entry of an LLL-reduced Gram matrix are listed; if there are too many, the
    bound is lowered to the smallest norm found so far."""
    n = A.nrows()
    G = np.array(A.lll(rep="gram").tolist(), dtype=object)
    bound = min(int(G[i, i]) for i in range(n))
    # The entries of a reduced Gram matrix are at most its largest diagonal entry
    dtype = np.int64 if max(int(G[i, i]) for i in range(n)) < 2 ** 40 else object
    while True:
        found = FPSearch(G.astype(float), np.zeros(n), 0.5, bound + 0.5).batch_search(limit + 1)
        X = np.array([[int(x) for x in v] for v in found], dtype=dtype).reshape(len(found), n)
        # The norms of the vectors found are at most bound, up to the rounding of the search
        norms = np.einsum("ij,ij->i", X @ G.astype(dtype), X)
        smallest = int(norms.min())
        if len(found) <= limit:
            return smallest, int((norms == smallest).sum())
        if smallest == bound:
            return smallest, None
        bound = smallest


def _entry(record: Dict[str, Any], min_rank: int, min_limit: int) -> Dict[str, Any]:
    """The record of the database for a record of the catalogue (without the id). The minimal norm and the
    kissing number are computed for the ranks up to min_rank. Raises ValueError if the record has no Gram
    matrix (see _record_gram)."""
    G, source = _record_gram(record)
    n = len(G)
    scale = lcm(*[x.denominator for row in G for x in row])
    gram = [[int(x * scale) for x in row] for row in G]
    L = Lattice(n, gram)
    det = int(L.A_fl.det())
    minimum, kissing = _minimum(L.A_fl, min_limit) if n <= min_rank else (None, None)
    stated = {"dimension": _dimension(record), "det": _stated(record, "DET"),
              "min": _stated(record, "MINIMAL_NORM"), "kissing": _stated(record, "KISSING_NUMBER"),
              "group_order": _stated(record, "GROUP_ORDER")}
    dgroup = [int(d) for d in L.dgroup if d != 1]
    divisors = _divisors(record)
    mismatch = []
    if stated["dimension"] not in (None, n):
        mismatch.append("dimension")
    if not _agree(stated["det"], Fraction(det, scale ** n)):
        mismatch.append("det")
    if minimum is not None and not _agree(stated["min"], Fraction(minimum, scale)):
        mismatch.append("min")
    if kissing is not None and not _agree(stated["kissing"], Fraction(kissing)):
        mismatch.append("kissing")
    if divisors is not None and scale == 1 and _prime_powers(divisors) != _prime_powers(dgroup):
        mismatch.append("divisors")
    entry = {
        "name": record["name"], "lines": record["lines"],
        "rank": n, "det": det, "parity": "odd" if L.parity else "even", "dgroup": dgroup, "exp": int(L.exp),
        "genus": Genus(L).str(), "min": minimum, "kissing": kissing, "scale": scale, "source": source,
        "stated": {key: (value if key == "dimension" else _number(value)) for key, value in stated.items()
                   if value is not None},
        "mismatch": mismatch,
        "properties": _properties(record),
        "group_name": " ".join(_text(record, "GROUP_NAME").split()) or None,
        "notes": _text(record, "NOTES") or None,
        "references": _text(record, "REFERENCES") or None,
        "gram": gram,
    }
    if divisors is not None:
        entry["stated"]["divisors"] = divisors
    return entry


def build(source: str | Path = SOURCE, out: str | Path = DATABASE, min_rank: int = 32,
          min_limit: int = 500000, verbose: bool = False) -> Dict[str, Any]:
    """Builds the database from the catalogue: writes the entries to out as JSON lines, in the order of the
    catalogue, and the metadata to out + ".meta.json" (also returned): the source and its SHA-256, the numbers
    of records and entries, the records left out with the reasons ("excluded"), the repeated records
    ("duplicates") and the entries whose stated invariants differ from the computed ones ("mismatches").

    A record that repeats the name and the Gram matrix of an earlier one is left out. The id of an entry is its
    name; if several entries with different Gram matrices have the same name, the later ones get the ids
    "name#2", "name#3", ... The minimal norm and the kissing number are computed for the ranks up to min_rank,
    if there are at most min_limit minimal vectors."""
    source, out = Path(source), Path(out)
    t0 = time.perf_counter()
    records = parse_catalogue(source)
    entries, excluded, duplicates = [], [], []
    seen: Dict[str, List[Dict[str, Any]]] = {}
    for index, record in enumerate(records, start=1):
        try:
            entry = _entry(record, min_rank, min_limit)
        except ValueError as e:
            excluded.append({"name": record["name"], "lines": record["lines"], "reason": str(e)})
            continue
        same = seen.setdefault(entry["name"], [])
        if any(other["gram"] == entry["gram"] and other["scale"] == entry["scale"] for other in same):
            duplicates.append({"name": record["name"], "lines": record["lines"]})
            continue
        same.append(entry)
        entry = {"id": entry["name"] if len(same) == 1 else f"{entry['name']}#{len(same)}", **entry}
        entries.append(entry)
        if verbose:
            print(f"{index}/{len(records)}  {entry['id'][:40]:40}", end="\r", flush=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry, separators=(",", ":")) + "\n")
    os.replace(tmp, out)
    meta = {"source": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "records": len(records), "entries": len(entries), "excluded": excluded, "duplicates": duplicates,
            "mismatches": {entry["id"]: entry["mismatch"] for entry in entries if entry["mismatch"]},
            "min_rank": min_rank, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seconds": round(time.perf_counter() - t0, 1)}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    if verbose:
        print(f"Wrote {len(entries)} entries of {len(records)} records to {out} in {meta['seconds']} s; "
              f"{len(excluded)} excluded, {len(duplicates)} duplicates, {len(meta['mismatches'])} with mismatches")
    return meta


# ---------------------------------------------------------------------------------------------
# Access

class Entry:
    """A lattice of the database.

    Attributes:
        id: the unique id (the name, with "#k" added to a repeated name).
        name: the name in the catalogue.
        rank, det: the rank and the determinant.
        parity: "even" or "odd".
        dgroup: the invariant factors other than 1 of the discriminant group, each dividing the next.
        exp: the exponent of the discriminant group (1 for a unimodular lattice).
        genus: the genus symbol, in the notation of Genus.str() (read by Genus.from_string).
        min, kissing: the minimal norm and the number of the minimal vectors; None if not computed (in high
            rank, see build()). The stated values are in `stated`.
        scale: the positive integer s such that the lattice of the catalogue is L(1/s), with the Gram matrix
            gram / s; 1 unless the Gram matrix of the catalogue is not integral.
        gram: the Gram matrix, as a list of rows.
        source: "gram" or "basis", the field of the catalogue that the Gram matrix comes from.
        stated: the invariants stated in the catalogue, in its scale: dimension, det, min, kissing,
            group_order, divisors (those that are present and are numbers). The divisors are the elementary
            divisors other than 1, as invariant factors or as prime powers.
        mismatch: the names of the stated invariants that differ from the computed ones.
        properties: the stated properties, e.g. {"integral": 1, "modular": 2}.
        group_name, notes, references: text of the catalogue, or None.
        lines: the numbers [first, last] of the lines of the record in the catalogue.
    """
    _KEYS = ("id", "name", "rank", "det", "parity", "dgroup", "exp", "genus", "min", "kissing", "scale", "gram",
             "source", "stated", "mismatch", "properties", "group_name", "notes", "references", "lines")

    def __init__(self, record: Dict[str, Any]):
        for key in self._KEYS:
            setattr(self, key, record.get(key))

    def lattice(self) -> Lattice:
        """The lattice with the Gram matrix of the entry."""
        return Lattice(self.rank, self.gram)

    def __repr__(self) -> str:
        minimum = "" if self.min is None else f", min {self.min}"
        scale = "" if self.scale == 1 else f", scale {self.scale}"
        return f"<{self.id}: rank {self.rank}, det {self.det}, {self.parity}{minimum}{scale}>"


class Database:
    """The database of lattices: the list of its entries (see Entry), in the order of the catalogue.

    len(db), iteration and db[i] work as for a list; db[id] is the entry with the given id, or with the given
    name if exactly one entry has it. See select() and find() for the search."""

    def __init__(self, path: str | Path = DATABASE):
        """Loads the database written by build(). Raises FileNotFoundError if it has not been built."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No database at {path}: build it with `python -m lattice.database build` "
                                    "(from the catalogue data/union) or lattice.database.build()")
        with open(path) as f:
            self.entries = [Entry(json.loads(line)) for line in f]
        self.path = path
        self._by_id = {e.id: e for e in self.entries}
        self._genera: Dict[str, Genus] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[Entry]:
        return iter(self.entries)

    def __getitem__(self, key: int | str) -> Entry:
        if isinstance(key, int):
            return self.entries[key]
        if key in self._by_id:
            return self._by_id[key]
        named = [e for e in self.entries if e.name == key]
        if len(named) != 1:
            raise KeyError(key)
        return named[0]

    def __contains__(self, key: str) -> bool:
        return key in self._by_id

    def _genus(self, entry: Entry) -> Genus:
        if entry.genus not in self._genera:
            self._genera[entry.genus] = Genus.from_string(entry.genus)
        return self._genera[entry.genus]

    def select(self, where: Callable[[Entry], bool] | None = None, **criteria: Any) -> List[Entry]:
        """The entries that satisfy all the criteria, in the order of the database. A criterion is
        attribute=condition for an attribute of Entry (rank, det, parity, exp, min, kissing, scale, name, ...);
        the condition is a value (the attribute is equal to it), a range, list, tuple or set (the attribute is
        in it), or a function of the attribute. For example,
            select(rank=8, det=1), select(rank=range(2, 9), det=lambda d: d <= 100, parity="even").
        The criterion genus=G takes a Genus, a Lattice (its genus) or a symbol, and compares the genera, not
        the symbols. The function where, if given, is applied to the entry. An entry whose attribute is None
        (min and kissing in high rank) does not satisfy a criterion on it."""
        tests = []
        genus = criteria.pop("genus", None)
        for key, condition in criteria.items():
            if key not in Entry._KEYS:
                raise TypeError(f"Unknown attribute {key!r}; the attributes are {', '.join(Entry._KEYS)}")
            if callable(condition):
                test = condition
            elif isinstance(condition, (range, list, tuple, set, frozenset)) and key not in ("dgroup", "gram"):
                test = condition.__contains__
            else:
                test = condition.__eq__
            tests.append((key, test))
        if genus is not None:
            G = Genus(genus) if isinstance(genus, Lattice) else genus
            G = Genus.from_string(G) if isinstance(G, str) else G
            n = G.signature[0] if G.signature[1] == 0 else -1
            tests.append(("rank", n.__eq__))
        result = []
        for e in self.entries:
            if all(getattr(e, key) is not None and test(getattr(e, key)) is True for key, test in tests) \
                    and (genus is None or self._genus(e) == G) and (where is None or where(e)):
                result.append(e)
        return result

    def find(self, L: Lattice) -> List[Entry]:
        """The entries isometric to the positive definite lattice L (as they are stored: an entry with a
        scale s is compared as the rescaled lattice). The entries of the genus of L are compared with L by
        is_isometric, which needs the package pynauty."""
        from lattice.neighbours import is_isometric
        if L.signature != (L.rank, 0):
            raise ValueError("The lattices of the database are positive definite")
        candidates = self.select(rank=L.rank, det=int(L.disc), parity="odd" if L.parity else "even", genus=L)
        return [e for e in candidates if e.gram == L.A.tolist() or is_isometric(e.lattice(), L)]

    def raw(self, entry: Entry | str, source: str | Path = SOURCE) -> Dict[str, List[str]]:
        """The record of an entry (or of the entry with the given id) in the catalogue: the dictionary of its
        fields, {key: [text, ...]}, including those that are not in the database (the generators of the
        group, the minimal vectors, the theta series, ...). Needs the catalogue file."""
        entry = self[entry] if isinstance(entry, str) else entry
        first, last = entry.lines
        lines = Path(source).read_text(errors="replace").splitlines()[first - 1:last]
        fields: Dict[str, List[str]] = {}
        for key, comment, text in _parse_lines(lines, first)[0]["fields"]:
            fields.setdefault(key, []).append(text if not comment else f"({comment.strip('()')})\n{text}")
        return fields


# ---------------------------------------------------------------------------------------------
# Command line

def main(argv: List[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(prog="python -m lattice.database", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the database from the catalogue")
    b.add_argument("--source", default=SOURCE, help="the catalogue file (default: data/union)")
    b.add_argument("--out", default=DATABASE, help="the database file (default: data/nebe_sloane.jsonl)")
    b.add_argument("--min-rank", type=int, default=32,
                   help="compute the minimal norm and the kissing number up to this rank (default: 32)")
    ls = sub.add_parser("list", help="list the entries with the given invariants")
    ls.add_argument("--db", default=DATABASE, help="the database file")
    ls.add_argument("--rank", type=int)
    ls.add_argument("--det", type=int)
    ls.add_argument("--parity", choices=["even", "odd"])
    ls.add_argument("--min", type=int)
    ls.add_argument("--exp", type=int)
    ls.add_argument("--name", help="a part of the name")
    sh = sub.add_parser("show", help="show an entry")
    sh.add_argument("--db", default=DATABASE, help="the database file")
    sh.add_argument("id", help="the id or the name of the entry")
    args = parser.parse_args(argv)
    if args.command == "build":
        meta = build(args.source, args.out, min_rank=args.min_rank, verbose=True)
        for record in meta["excluded"]:
            print(f"  excluded: {record['name']} (line {record['lines'][0]}): {record['reason']}")
        return
    db = Database(args.db)
    if args.command == "list":
        criteria = {key: getattr(args, key) for key in ("rank", "det", "parity", "min", "exp")
                    if getattr(args, key) is not None}
        part = args.name
        entries = db.select(where=(lambda e: part.lower() in e.name.lower()) if part else None, **criteria)
        for e in entries:
            minimum = "-" if e.min is None else e.min
            print(f"{e.id:32} rank {e.rank:3}  det {e.det:<12} {e.parity:4}  min {minimum!s:3} {e.genus}")
        print(f"{len(entries)} of {len(db)} entries")
    else:
        e = db[args.id]
        print(e)
        for key in ("name", "genus", "dgroup", "exp", "min", "kissing", "scale", "source", "stated", "mismatch",
                    "properties", "group_name", "lines"):
            print(f"{key:>12}: {getattr(e, key)}")
        for key in ("notes", "references"):
            if getattr(e, key):
                print(f"{key:>12}: " + getattr(e, key).replace("\n", "\n" + " " * 14))
        width = max(len(str(x)) for row in e.gram for x in row)
        print("\n".join(" ".join(f"{x:{width}}" for x in row) for row in e.gram))


if __name__ == "__main__":
    main()
