"""Tests of lattice.database: reading the records of a catalogue in the format of Nebe-Sloane, the Gram
matrices in their various layouts, building the database and searching it.

The tests use a small catalogue written here. The last tests run on the database built from the real
catalogue, and are skipped if it has not been built.
"""
from fractions import Fraction

import pytest

from lattice import Lattice, Genus
from lattice.catalogue import A_lat, D_lat, E_lat
from lattice import database
from lattice.database import Database, build, parse_catalogue

E8 = "\n".join(" ".join(map(str, row)) for row in E_lat(8).A.tolist())

CATALOGUE = f"""%NAME
E8
%DIMENSION
         8
%DET
1
%MINIMAL_NORM
2
%KISSING_NUMBER
240
%GROUP_ORDER
 696729600 = 2^14 * 3^5 * 5^2 * 7
%GROUP_NAME
W(E8)
%GRAM
8 8
{E8}
%PROPERTIES
INTEGRAL=1
Unimodular = 1
%NOTES
The root lattice.
%REFERENCES
SPLAG
%LAST_LINE
%NAME (required)
A2
%DIM
2
%GRAM (floating point or integer Gram matrix)
2 0
2
-1 2
%DIVISORS           (elementary divisors)
1 3
%MINIMUM
2
%KISS
6
%LASTLINE
%NAME
D3*
%DIMENSION
3
%DET
.250000000000E+00
%MINIMAL_NORM
.750000000000E+00
%GRAM
3         3
 .100000000000E+01  .000000000000E+00  .500000000000E+00
 .000000000000E+00  .100000000000E+01  .500000000000E+00
 .500000000000E+00  .500000000000E+00  .750000000000E+00
%LAST_LINE
%NAME
P3
%DIMENSION
3
%DET
.400000000000E+01
%GRAM
3 3
 .200000000000E+01 -.100000000000E+01  .000000000000E+00
-.100000000000E+01  .200000000000E+01 -.100000000000E+01
 .000000000000E+00 -.100000000000E+01  .200000000000E+01
%LAST_LINE
%NAME
irrational
%DIMENSION
2
%GRAM
2 2
 .141421356237E+01  .000000000000E+00
 .000000000000E+00  .100000000000E+01
%PROPERTIES
INTEGRAL=0
%LAST_LINE
%NAME
Z2 from a basis
%DIMENSION
2
%DET
1
%BASIS (multiplied by 2)
2 2
2 0
0 2
%LAST_LINE
%NAME
Z2 from a basis, sqrt
%DIMENSION
2
%DETERMINANT
1
%BASIS (in Magma; multiplied by sqrt(2))
L:=LatticeWithBasis(2, \\[ 1, 1,
1, -1 ]);
%LAST_LINE
%NAME
A2 from a basis
%DIMENSION
2
%DET
3
%BASIS (on a different scale)
2 3
5 -5 0
0 5 -5
%LAST_LINE
%NAME
Z9 from digits
%DIMENSION
9
%BASIS (TIMES 3)
30000  0000
03000  0000
00300  0000
00030  0000
00003  0000
00000  3000
00000  0300
00000  0030
00000  0003
%LAST_LINE
%NAME
magma
%DIMENSION
3
%GRAM (in Magma)
G:=MatrixAlgebra(IntegerRing(), 3) ! \\[ 2, 1, 0,
1, 4, 1, 0, 1, 2 ]);
%LAST_LINE
%NAME
no header
%DIMENSION
2
%GRAM
4 1
1 4
Success, min =  4
Human version:
Standard Lattice of rank 2 and degree 2
%LAST_LINE
%NAME
upper
%GRAM
3
2 1 0
2 1
2
%LAST_LINE
%NAME
halved
%DIMENSION
2
%GRAM
2 0  /2
4
2 8
%LAST_LINE
%NAME
wrong det
%DIMENSION
2
%DET
7
%MINIMAL_NORM
1
%KISSING_NUMBER
2
%GRAM
2 2
1 0
0 5
%LAST_LINE
%NAME
E8
%DIMENSION
8
%GRAM
8 8
{E8}
%LAST_LINE
%NAME
E8
%DIMENSION
8
%GRAM
8 8
{E8.replace("2 ", "4 ", 1)}
%LAST_LINE
%NAME
nothing
%DIMENSION
40
%MINIMAL_NORM
4
%NOTES
Known to exist.
%LAST_LINE
%NAME
indefinite
%DIMENSION
2
%GRAM
2 2
1 2
2 1
%LAST_LINE
"""


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    folder = tmp_path_factory.mktemp("database")
    source, out = folder / "catalogue", folder / "db.jsonl"
    source.write_text(CATALOGUE)
    meta = build(source, out)
    return source, out, meta


@pytest.fixture(scope="module")
def db(paths):
    return Database(paths[1])


def test_parse_catalogue(paths):
    records = parse_catalogue(paths[0])
    assert len(records) == 18
    assert [r["name"] for r in records[:3]] == ["E8", "A2", "D3*"]
    first = records[0]
    assert first["lines"][0] == 1
    assert [key for key, _, _ in first["fields"]][:4] == ["NAME", "DIMENSION", "DET", "MINIMAL_NORM"]
    # The other spellings of the keys, and the comments after them
    keys = {key: comment for key, comment, _ in records[1]["fields"]}
    assert set(keys) == {"NAME", "DIMENSION", "GRAM", "DIVISORS", "MINIMAL_NORM", "KISSING_NUMBER", "LAST_LINE"}
    assert keys["DIVISORS"] == "(elementary divisors)"
    # The lines of a record are its lines in the file
    lines = paths[0].read_text().splitlines()
    for r in records:
        assert lines[r["lines"][0] - 1].startswith("%NAME")
        assert lines[r["lines"][1] - 1].startswith("%LAST")


@pytest.mark.parametrize("text, value", [
    ("32", 32), (" 11^24", 11 ** 24), ("2^16 * 3^6 * 5 * 7", 2 ** 16 * 3 ** 6 * 35),
    ("737280 = 2^14 * 3^2 * 5", 737280), ("<2 10> <3 4> <5 3> <7 1>", 2 ** 10 * 3 ** 4 * 5 ** 3 * 7),
    (".250000000000E+00", Fraction(1, 4)), ("1/4", Fraction(1, 4)), ("3^13", 3 ** 13),
])
def test_stated_values(text, value):
    assert database._value(text)[0] == value


@pytest.mark.parametrize("text", ["", "unknown", "about 100", "2^10.S_6"])
def test_stated_values_not_numbers(text):
    assert database._value(text) is None


def test_build(paths, db):
    meta = paths[2]
    assert meta["records"] == 18 and meta["entries"] == 14 == len(db)
    assert {r["name"] for r in meta["excluded"]} == {"irrational", "nothing", "indefinite"}
    reasons = {r["name"]: r["reason"] for r in meta["excluded"]}
    assert "irrational" in reasons["irrational"]
    assert "no Gram matrix" in reasons["nothing"]
    assert "positive definite" in reasons["indefinite"]
    # The record repeating the name and the Gram matrix is dropped; a different matrix gets another id
    assert [r["name"] for r in meta["duplicates"]] == ["E8"]
    assert "E8" in db and "E8#2" in db and db["E8#2"].name == "E8"
    assert meta["mismatches"] == {"wrong det": ["det"]}


def test_gram_layouts(db):
    assert db["E8"].gram == E_lat(8).A.tolist()
    assert db["A2"].gram == [[2, -1], [-1, 2]]
    assert db["P3"].gram == [[2, -1, 0], [-1, 2, -1], [0, -1, 2]]
    assert db["magma"].gram == [[2, 1, 0], [1, 4, 1], [0, 1, 2]]
    assert db["no header"].gram == [[4, 1], [1, 4]]
    assert db["upper"].gram == [[2, 1, 0], [1, 2, 1], [0, 1, 2]]
    assert db["halved"].gram == [[2, 1], [1, 4]]
    assert all(e.source == "gram" for e in db.select(name=["E8", "A2", "P3", "magma", "upper", "halved"]))


def test_gram_from_basis(db):
    assert db["Z2 from a basis"].gram == [[1, 0], [0, 1]]
    assert db["Z2 from a basis, sqrt"].gram == [[1, 0], [0, 1]]
    # The factor of the basis is found from the stated determinant
    assert db["A2 from a basis"].gram == [[2, -1], [-1, 2]]
    assert db["Z9 from digits"].gram == [[int(i == j) for j in range(9)] for i in range(9)]
    assert all(e.source == "basis" for e in db.select(name=lambda s: "basis" in s or "digits" in s))


def test_rational_gram(db):
    e = db["D3*"]
    assert e.scale == 4 and e.gram == [[4, 0, 2], [0, 4, 2], [2, 2, 3]]
    assert e.det == 16 and e.min == 3 and e.mismatch == []
    assert e.stated["det"] == 0.25 and e.stated["min"] == 0.75
    assert [x.id for x in db.select(scale=lambda s: s > 1)] == ["D3*"]


def test_invariants(db):
    e = db["E8"]
    assert (e.rank, e.det, e.parity, e.dgroup, e.exp, e.min, e.kissing) == (8, 1, "even", [], 1, 2, 240)
    assert Genus.from_string(e.genus) == Genus(E_lat(8))
    assert e.stated == {"dimension": 8, "det": 1, "min": 2, "kissing": 240, "group_order": 696729600}
    assert e.properties == {"integral": 1, "unimodular": 1}
    assert e.group_name == "W(E8)" and e.notes == "The root lattice." and e.references == "SPLAG"
    a = db["A2"]
    assert (a.rank, a.det, a.dgroup, a.exp, a.min, a.kissing) == (2, 3, [3], 3, 2, 6)
    assert a.stated == {"dimension": 2, "min": 2, "kissing": 6, "divisors": [3]} and a.mismatch == []
    for e in db:
        L = e.lattice()
        assert isinstance(L, Lattice) and L.rank == e.rank and L.signature == (e.rank, 0)
        assert int(L.disc) == e.det and Genus(L).str() == e.genus


def test_select(db):
    assert [e.id for e in db.select(rank=8)] == ["E8", "E8#2"]
    assert [e.id for e in db.select(rank=8, det=1)] == ["E8"]
    assert {e.id for e in db.select(rank=2, parity="even")} == {"A2", "A2 from a basis", "no header", "halved"}
    assert {e.id for e in db.select(rank=range(3, 9), det=lambda d: d <= 4)} == {"E8", "P3", "upper"}
    assert [e.id for e in db.select(det=[3, 4], rank=2)] == ["A2", "A2 from a basis"]
    assert [e.id for e in db.select(where=lambda e: e.properties.get("unimodular") == 1)] == ["E8"]
    assert [e.id for e in db.select(min=1, rank=9)] == ["Z9 from digits"]
    assert db.select(rank=100) == []
    with pytest.raises(TypeError):
        db.select(dimension=8)


def test_select_genus(db):
    ids = ["A2", "A2 from a basis"]
    assert [e.id for e in db.select(genus=A_lat(2))] == ids
    assert [e.id for e in db.select(genus=Genus(A_lat(2)))] == ids
    assert [e.id for e in db.select(genus=Genus(A_lat(2)).str())] == ids
    assert db.select(genus=A_lat(2)(-1)) == []


def test_access(db, paths):
    assert db[0].id == "E8" and db["A2"].name == "A2"
    assert len(list(db)) == len(db)
    # A name shared by two entries is not an id of the second one
    assert db["E8"].det == 1
    with pytest.raises(KeyError):
        db["E7"]
    assert "rank 8, det 1, even, min 2" in repr(db["E8"])
    raw = db.raw("E8", source=paths[0])
    assert raw["GROUP_ORDER"] == [" 696729600 = 2^14 * 3^5 * 5^2 * 7"]
    assert raw["GRAM"][0].startswith("8 8")
    with pytest.raises(FileNotFoundError):
        Database(paths[1].with_name("missing.jsonl"))


def test_find(db):
    pytest.importorskip("pynauty")
    assert [e.id for e in db.find(E_lat(8))] == ["E8"]
    assert [e.id for e in db.find(A_lat(3))] == ["P3", "upper"]
    # In another basis
    L = Lattice(2, [[2, 1], [1, 2]])
    assert [e.id for e in db.find(L)] == ["A2", "A2 from a basis"]
    assert db.find(D_lat(4)) == []
    with pytest.raises(ValueError):
        db.find(A_lat(2)(-1))


def test_command_line(paths, capsys):
    database.main(["list", "--db", str(paths[1]), "--rank", "8"])
    out = capsys.readouterr().out
    assert "E8#2" in out and "2 of 14 entries" in out
    database.main(["show", "--db", str(paths[1]), "D3*"])
    out = capsys.readouterr().out
    assert "scale" in out and "4 0 2" in out


# ---------------------------------------------------------------------------------------------
# The database of the catalogue of Nebe-Sloane

real = pytest.mark.skipif(not database.DATABASE.exists(), reason="the database has not been built")


@real
def test_real_database():
    db = Database()
    assert len(db) > 800
    assert len({e.id for e in db}) == len(db)
    for e in db:
        assert e.rank == len(e.gram) and e.det > 0 and e.scale >= 1
    # The even unimodular lattices of rank 24 without roots: the Leech lattice
    leech = db.select(rank=24, det=1, parity="even", min=4)
    assert leech and all(e.kissing == 196560 for e in leech)
    assert all(e.min == 2 and e.kissing == 240 for e in db.select(rank=8, det=1, parity="even"))
    assert db.select(genus=E_lat(8))


@real
def test_real_database_find():
    pytest.importorskip("pynauty")
    db = Database()
    assert db.find(E_lat(8)) == db.select(rank=8, det=1, parity="even")
    assert any(e.name == "E6" for e in db.find(E_lat(6)))
