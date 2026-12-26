# Data

Data files used by the scripts in `experiments/` and `notebooks/`, and by the database of lattices `lattice.database` (the last section). Only Allcock's list `allcock` is tracked, with this README. The data set `allcock.jsonl` (about 12 MB) and its metadata are rebuilt from the list by `python experiments/allcock.py build` (about 5 minutes); the run results and the older files are local.

The lattices come from the preprint of D. Allcock, *The reflective Lorentzian lattices of rank 3* (arXiv 2010; Mem. AMS 2012), which lists 8595 reflective lattices. The TeX source `docs/rk3monolithic.tex` is also a Perl script that prints the list: `perl docs/rk3monolithic.tex all > data/allcock`.

| File | Contents |
|------|----------|
| `allcock` | The list as printed by the Perl script: one lattice per line, `[IP, EDs, roots, W, L]` in PARI syntax (see below). |
| `allcock.jsonl` | The data set: one JSON record per lattice, written by `python experiments/allcock.py build`. |
| `allcock.jsonl.meta.json` | How the data set was built: source file and its SHA-256, date, git commit, failures. |
| `allcock_runs/*.jsonl` | Results of Vinberg's algorithm, one JSON record per lattice and run, written by `python experiments/allcock.py run`. |
| `in`, `out` | Older outputs (Gram matrices after LLL; `[Gram matrix, number of walls, W, L]`), superseded by `allcock.jsonl`. |

JSON is used because the entries of Allcock's Gram matrices reach 10^21, beyond 64-bit integers; Python's `json` reads and writes integers of any size. JSON lines can be appended to, read one record at a time, and inspected with `grep` or `jq`.

## Allcock's format

`[IP, EDs, roots, W, L]`: `IP` is the inner product matrix, of signature (2, 1); `EDs = [a, b, c]` are the elementary divisors (c | b | a), the dual lattice being spanned by (1/a, 0, 0), (0, 1/b, 0), (0, 0, 1/c); the columns of `roots` are the simple roots; `W` is the number of the Weyl group and `L` the number of the lattice among those with that Weyl group (the lattice L_{W.L} of the paper).

## The data set `allcock.jsonl`

Records are in the order of Allcock's list. The library's convention is signature (1, 2), so the Gram matrices of the forms below are the negatives of Allcock's (in particular, the roots have negative squares).

| Field | Contents |
|-------|----------|
| `id` | `"W.L"`, unique |
| `index` | the line number in `allcock` (1-based) |
| `weyl`, `number`, `nwalls` | W, L, and the number of simple roots |
| `allcock` | the original data: `gram` (Allcock's, signature (2, 1)), `eds`, `roots` (as rows), `weyl`, `number` |
| `chamber` | the cyclic sequence `[n_0, m_01, n_1, m_12, ...]` of the norms n_i of the simple roots and the angles π/m between consecutive walls (m = 0 for parallel walls), in a canonical form up to rotations and reflections of the polygon |
| `invariants` | `det`, `dgroup`, `parity`, `genus` (Conway-Sloane symbol, not canonical at 2) |
| `forms` | the lattice in three bases: `allcock` (Allcock's basis), `lll` (after repeated LLL reduction), `reduced` (a Lorentzian basis: e_1, e_2 span the complement of a positive vector; equal to `lll` if none was found) |

Each form has `gram` (the Gram matrix T (−A) T^T), `basis` (the matrix T: its rows are the new basis vectors in Allcock's coordinates), `roots` (Allcock's simple roots in the new coordinates, i.e. roots · T^{−1}) and `size` (the largest |entry| of `gram`); `lll` also has `rounds`, and `reduced` has `lorentzian`. All of this is verified exactly when the data set is built.

## Vinberg runs `allcock_runs/*.jsonl`

One file per run (`<form>-<timestamp>.jsonl` by default), appended line by line, so an interrupted run loses nothing and can be continued (`--out` with the same file skips the lattices already done). A record has `id`, `index`, `form`, `params`, `timestamp`, `commit`, `seconds`, and `status`:

| Status | Meaning |
|--------|---------|
| `ok` | finite volume, and the walls have the same `chamber` as Allcock's simple roots |
| `mismatch` | finite volume, but a different number of walls or a different `chamber` |
| `unfinished` | the iterations ran out (or, with `--certify`, the walls were not certified) |
| `overflow` | the search raised `OverflowError` (64-bit bounds; typically for the `allcock` form) |
| `error` | any other exception, in `error` |

When the run finishes, the record also has `walls` (in the coordinates of the form), `walls_allcock` (in Allcock's coordinates), `nwalls`, `chamber`, `matches`, `certified`, `searched_height`, `base` (the base point, in the coordinates of the form), `base_norm` (its square) and `base_walls` (the number of walls through it). The walls generally bound a different chamber than Allcock's roots (one conjugate under the Weyl group), so they are compared through `chamber`, not directly.

In Python: `load_dataset()`, `select(...)`, `run_vinberg(...)`, `load_results()`, `latest(...)` and `summary(...)` in `experiments/allcock.py`.

## The catalogue of Nebe–Sloane: `union` and `nebe_sloane.jsonl`

`union` is the Catalogue of Lattices of G. Nebe and N. J. A. Sloane (https://www.math.rwth-aachen.de/~Gabriele.Nebe/LATTICES/) as one text file: 870 records, one per lattice, each a sequence of fields `%KEY` (`%NAME`, `%DIMENSION`, `%GRAM`, `%DET`, `%MINIMAL_NORM`, ..., `%LAST_LINE`). The database `nebe_sloane.jsonl` is built from it by `python -m lattice.database build` (about 2 minutes) and read by `lattice.database.Database`; both files are local (git-ignored).

| File | Contents |
|------|----------|
| `union` | The catalogue, as downloaded. |
| `nebe_sloane.jsonl` | The database: one JSON record per lattice, 858 positive definite lattices of ranks 1 to 248. |
| `nebe_sloane.jsonl.meta.json` | How it was built: the SHA-256 of the source, the records left out with the reasons, the repeated records, and the entries whose stated invariants differ from the computed ones. |

The catalogue was written by hand, so the database does not rely on its stated invariants: the Gram matrix is read from the record (a full matrix or a triangle, with several kinds of headers, in decimals, or in the syntax of Magma, Maple or PARI; for 13 records, from an integer basis with a stated factor), and the invariants are computed from it. Of the 870 records, 2 are left out because their Gram matrices are irrational (`Bring8`, `mcc`), and 10 repeat the name and the Gram matrix of an earlier record. The 23 lattices `D_n^*` have half-integral Gram matrices and are stored rescaled, with the factor in `scale`. For 20 entries a stated invariant differs from the computed one (`mismatch`): wrong or differently scaled determinants and minimal norms, misprinted kissing numbers, and lists of elementary divisors that do not match the matrix.

| Field | Contents |
|-------|----------|
| `id` | the name; `name#2`, `name#3`, ... for the later entries with the same name and another Gram matrix |
| `name`, `lines` | the name in the catalogue, and the lines `[first, last]` of the record in `union` |
| `rank`, `det`, `parity`, `dgroup`, `exp` | computed: the rank, the determinant, `"even"` or `"odd"`, the invariant factors other than 1 of the discriminant group, and its exponent |
| `genus` | the Conway–Sloane symbol, read back by `Genus.from_string` |
| `min`, `kissing` | computed for the ranks up to 32: the minimal norm and the number of minimal vectors; `null` in higher ranks |
| `scale` | the integer s such that the Gram matrix of the catalogue is `gram` / s (1 for an integral lattice) |
| `source` | `"gram"` or `"basis"`: the field that the Gram matrix was read from |
| `stated` | the invariants as stated in the catalogue, in its scale: `dimension`, `det`, `min`, `kissing`, `group_order`, `divisors` |
| `mismatch` | the names of the stated invariants that differ from the computed ones |
| `properties` | the stated properties, e.g. `{"integral": 1, "modular": 2}` |
| `group_name`, `notes`, `references` | text of the catalogue |
| `gram` | the Gram matrix |

The other fields of the catalogue (generators of the automorphism group, minimal vectors, theta series, ...) are not copied to the database; `Database.raw(entry)` reads them from `union`.

In Python:

```python
from lattice.database import Database
db = Database()
db.select(rank=8, det=1)                       # a value, a range or list, or a function per attribute
db.select(rank=range(20, 25), parity="even", min=4)
db.select(genus=E_lat(6))                      # the entries of a genus
db["Leech"].lattice()                          # a Lattice
db.find(D_lat(4))                              # the entries isometric to a lattice (needs pynauty)
```

On the command line: `python -m lattice.database list --rank 24 --det 1` and `python -m lattice.database show E8`.
