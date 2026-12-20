# OG10: the hyperkähler manifold with Néron–Severi lattice D_20(−1) ⊕ U

The scripts of this folder study one particular hyperkähler manifold X OG10 deformation: the one whose Néron–Severi lattice is R = D_20(−1) ⊕ U. This lattice is reflective (its reflection
group has a fundamental chamber of finite volume), and 22 is the largest rank of a reflective hyperbolic lattice,
so X has the largest possible Picard number and its birational geometry can be computed explicitly. The scripts
determine the embedding of R into the second cohomology lattice, the classes of the walls of the Kähler cones,
the groups Bir(X) and Aut of all the birational models, the Lagrangian fibrations, the Kähler cones at the cusps,
bounds for the number of the birational models, and the relation of X to the known constructions.

## Contents

1. [The problem and the facts used](#the-problem-and-the-facts-used)
2. [Files](#files)
3. [Requirements](#requirements)
4. [Running](#running)
5. [The steps](#the-steps)
6. [Helpers and library modules](#helpers-and-library-modules)
7. [What is exact, and what is not](#what-is-exact-and-what-is-not)
8. [References](#references)

## The problem and the facts used

Notation:

| symbol | meaning |
|---|---|
| L | U³ ⊕ E_8(−1)² ⊕ A_2(−1), the second cohomology of a manifold of OG10 type with the Beauville–Bogomolov–Fujiki form; signature (3, 21), discriminant 3 |
| R | D_20(−1) ⊕ U, hyperbolic of signature (1, 21) and discriminant 4; up to sign, the even sublattice of I_{21,1} |
| T | the orthogonal complement of R in L (it turns out to be A_2(2)) |
| X | a hyperkähler manifold of OG10 type with NS(X) = R and transcendental lattice T |
| A_M, q_M | the discriminant group M^∨ / M of an even lattice M and its quadratic form with values in Q/2Z |
| W, C | the reflection group of R and its fundamental chamber |
| Sym(C) | the group of the symmetries of C, so that O⁺(R) = W ⋊ Sym(C) |
| c | the centre of C: the primitive vector proportional to the sum of the walls |
| cusp | a primitive isotropic vector in the closure of C |

Matrices of isometries act on row vectors throughout, and a chamber is given by its walls w as {x : (x, w) ≥ 0}.

The computation rests on the following results from the literature.

- *Torelli and monodromy.* The monodromy group of the OG10 type is Mon² = O⁺(L) (Onorati). By the Torelli theorem
  (Verbitsky, Markman) a Hodge isometry in Mon² is induced by a birational map iff it preserves the movable cone,
  and by an automorphism iff it preserves the Kähler cone. The action of Aut on H² is faithful for the OG10 type
  (Mongardi–Wandel).
- *MBM classes.* The Kähler cones of the birational models of X are the chambers cut out in the positive cone
  by the hyperplanes orthogonal to the MBM classes (Amerik–Verbitsky); we call them *Kähler-type chambers*. For
  the OG10 type the MBM classes are the primitive classes D with (D², div_L(D)) = (−2, 1), (−4, 1), (−6, 3) or
  (−24, 3), the first and the third kinds being divisorial (Mongardi–Onorati). The movable cone is the chamber
  of the divisorial classes containing a Kähler class (the *fundamental exceptional chamber*).
- *Lagrangian fibrations.* A primitive isotropic nef class on a manifold of OG10 type is the class of a
  Lagrangian fibration (Matsushita; Mongardi–Onorati for this type).
- *Lattices.* Nikulin's theory of discriminant forms: overlattices and glue subgroups, the uniqueness of a
  lattice in its genus and the surjectivity of O(M) → O(q_M) for indefinite lattices of large rank.

So the birational models of X correspond to the Kähler-type chambers in the movable cone up to Bir(X), and the
whole question becomes one about the arrangement of the MBM hyperplanes in the hyperbolic space of R.

## Files

| file | steps | content |
|---|---|---|
| `embeddings.py` | – | the primitive embedding R → L and its uniqueness (run separately) |
| `og10.py` | – | the main script: runs the steps below, prints and saves the results |
| `setting.py` | 0 | the lattices R, T, L and the chamber C (class `Setup`) |
| `hodge.py` | 1, 2 | the Hodge isometries; the MBM classes of NS(X) and their orbits |
| `birational.py` | 3, 4 | Bir(X); Aut of every birational model |
| `cusps.py` | 5, 6 | the 18 classes of cusps; a Kähler-type chamber has at most one cusp |
| `cusp_chambers.py` | 7, 8 | a simplicial Kähler-type chamber at a cusp of each class |
| `centre.py` | 9, 10 | the lattice c^⊥ and the Leech lattice; the chambers at c and the number of models |
| `constructions.py` | 11 | X and the known constructions of manifolds of OG10 type |
| `util.py` | – | helpers: checks, permutations, elements of Sym(C), discriminant groups, short vectors |

## Requirements

- The `lattice` package of this repository, installed in the active environment (see the README of the
  repository), with its dependencies (`python-flint`, `numpy`, `sympy`, `pycddlib`). If `pynauty` is installed,
  step 3 also computes the automorphism group of an incidence graph with it.
- For `og10.py`: the certificate of the chamber C, `output/Reflective/D20U_cert.json` (see
  [The input](#the-input-the-chamber-c)). `embeddings.py` does not need it.

## Running

All the scripts can be run from any directory.

```
python experiments/OG10/embeddings.py                 # the embedding R -> L (under a second)
python experiments/OG10/og10.py                       # all the steps -> output/OG10/og10.json (about 3 minutes)
python experiments/OG10/og10.py centre                # steps 0, 1, 2 and one part -> output/OG10/og10_centre.json
python experiments/OG10/og10.py cusps cusp_chambers   # several parts
python experiments/OG10/og10.py --trace --ordered     # with the two longer verifications (about 13 minutes)
```

The parts are named after the modules. Steps 0, 1 and 2 are always run, since the later steps use the groups and
the vectors they find, and step 5 is also run for the parts `cusp_chambers` and `constructions`, which need its
list of cusps.

| part | steps | time | checks |
|---|---|---|---|
| (always) | 0, 1, 2 | 1 s | 4 + 13 + 6 |
| `birational` | 3, 4 | 0 + 10 s | 8 + 7 |
| `cusps` | 5, 6 | 22 + 29 s | 7 + 4 |
| `cusp_chambers` | 7, 8 | 34 + 42 s | 10 + 6 |
| `centre` | 9, 10 | 3 + 47 s | 7 + 7 |
| `constructions` | 11 | under a second | 3 |

(Times on the machine the results were obtained on.)

Options:

- `--trace` (step 8): each of the 18 chambers is also traced edge by edge, independently of the lemma used
  otherwise (about half a minute for each).
- `--ordered` (step 6): all the 19 727 802 ordered pairs (a representative of a class of cusps, a cusp) are
  tested instead of the 5 443 728 pairs that suffice (three times longer).

Every claim that is verified is registered as a named *check* (`util.check`) and printed as `[ok]` or
`[FAILED]`; the full run has 82 checks, and the last line of the output reports how many passed. Each step
returns a dictionary of results, and these are saved, together with the list of the checks, as JSON:

| key of the JSON file | step | function |
|---|---|---|
| `hodge monodromy` | 1 | `hodge.hodge_monodromy` |
| `MBM classes` | 2 | `hodge.mbm_orbits` |
| `birational` | 3 | `birational.birational` |
| `automorphisms` | 4 | `birational.automorphisms` |
| `cusps` | 5 | `cusps.cusps` |
| `cusps of one chamber` | 6 | `cusps.fibrations` |
| `chamber at the D_20 cusp` | 7 | `cusp_chambers.chamber_d20` |
| `chambers at the cusps` | 8 | `cusp_chambers.cusp_chambers` |
| `lattice of the centre` | 9 | `centre.centre_lattice` |
| `number of models` | 10 | `centre.models` |
| `known constructions` | 11 | `constructions.known_constructions` |
| `checks` | – | the names and the results of all the checks |

To use the modules from another script or a notebook, add this folder to `sys.path`:

```python
import sys
sys.path.insert(0, "experiments/OG10")
from setting import setup
from hodge import hodge_monodromy, mbm_orbits
from centre import centre_lattice

S = setup()
hodge_monodromy(S)       # stores the groups in S
mbm_orbits(S)            # stores the vectors of square -4 orthogonal to the centre in S
result = centre_lattice(S)
```

## The steps

The steps are numbered in the order of the computation. Each of them is one function taking the object `S` of
step 0; its docstring contains the mathematical argument in full, and the summary below says what is computed,
how, and what comes out.

### The input: the chamber C

The chamber C is not computed here: it is read from a *certificate* produced by `CertBorcherds22()` in
`experiments/reflective_tests.py`. That function must be run from the folder `experiments/` (it writes to
`../output/Reflective/`), and it is a long computation, run with 24 threads.

It finds the walls of C by following the edges of C from vertex to vertex, starting from the standard Weyl
chamber of D_20 at a cusp (`trace_chamber`), and then writes the certificate (`trace_chamber_by_orbits`): the 210
walls, generators of Sym(C) (found as symmetries of the Coxeter diagram that are isometries of R), one
representative of each of the 395 orbits of vertices with the walls through it, and the numbers of vertices,
cusps and edges. The certificate is verified independently: for each representative all the edges of C at this
vertex are traced again and their other ends are identified with a representative by an element of the group.
This proves that the polyhedron bounded by the 210 walls has finite volume, and it gives |Sym(C)|.

### The embedding R → L (`embeddings.py`)

*Question.* Does R embed primitively into L, with which orthogonal complement, and is the embedding unique?

*Method.* The complement must be an even positive definite lattice T′ of rank 2 and discriminant 12. The script
lists these lattices, enumerates the maximal isotropic subgroups of the discriminant form of R ⊕ T′
(`DiscForm`), constructs the corresponding overlattices, compares their genus symbols with that of L (`Genus`;
the genus of L has one class), tests that R and T′ are primitive, and computes the orbits of O(q_R) on the glue
subgroups found.

*Result.* Only T′ = A_2(2) occurs, with 6 glue subgroups forming one orbit of O(q_R). As O(R) → O(q_R) is onto,
the primitive embedding R → L exists and is unique up to O(L). Every primitive vector of R has divisibility 1 in
L. By the surjectivity of the period map there is a manifold X with NS(X) = R, unique up to birational
equivalence.

The functions `OG10_lat`, `disc_element` and `disc_coordinates` of this script are also used by the modules
below.

### Step 0. The lattices and the chamber — `setting.setup` (4 checks)

*What.* Reads the certificate and sets up everything the later steps share, in an object `S` of the class
`Setup`: the Gram matrix of R, the 210 walls of C and their Gram matrix, the generators of Sym(C) as
permutations of the walls and as matrices, the representatives of the vertices, the centre c, the lattice T, and
L constructed as the even overlattice of R ⊕ T in the genus of the OG10 lattice in which R and T are primitive
(the first of the 6 glue subgroups; the choice does not matter by the uniqueness of the embedding).

*Checks.* C has 42 walls of square −2 (divisibility 1 in R) and 168 walls of square −4 (divisibility 2, so that
they are roots); |Sym(C)| = 241920; c is fixed by Sym(C) and lies inside C; L is in the genus of the OG10
lattice.

*Also in the module.* The methods `S.extends(g, h)`, `S.is_isometry(g)` and `S.in_cone(g)` test whether a pair
of isometries of R and T preserves L, and whether a matrix is an isometry of R preserving the future cone.
`vectors_through(S, point, norm)` finds the vectors of R of a given square orthogonal to a point of positive
square; `cusp_lattice(S, e)` and `cusp_frame(S, e)` give the lattice N_e = e^⊥ / e of a cusp e and a
decomposition R = ⟨e, f⟩ ⊕ N_e with f isotropic, (e, f) = 1.

### Step 1. The Hodge isometries — `hodge.hodge_monodromy` (13 checks)

*Question.* Which isometries of R = NS(X) are restrictions of Hodge isometries of H²(X) lying in the monodromy
group?

*Method.* T has rank 2, so its Hodge isometries are the rotations SO(T), a cyclic group of order 6 acting on the
symplectic form σ by a faithful character. A pair (g, h) ∈ O(R) × O(T) preserves L iff it preserves the glue
subgroup L / (R ⊕ T). Here A_R = (Z/2)² with three non-zero elements of q = 1, so O(q_R) = S_3, and the glue
subgroup is the graph of a bijection between these elements and the elements of order 2 of A_T. The function
computes O(T) (12 elements) and the permutations of A_R induced by the generators of Sym(C), by the reflections
in the walls, and (through the glue) by the elements of O(T); it then verifies directly which pairs preserve L.

*Result.*
- g ∈ O⁺(R) extends to a Hodge isometry in Mon² iff it acts on A_R by an even permutation. The rotations of T
  induce the even permutations, with the kernel {±1}.
- ι = id_R ⊕ (−id_T) is a Hodge isometry acting trivially on NS(X) and by −1 on σ. It preserves every
  Kähler-type chamber, so it is a non-symplectic involution in the automorphism group of every birational model.
- The group of the Hodge isometries in Mon² is ⟨ι⟩ × Γ, Γ = {g ∈ O⁺(R) even on A_R}; g is symplectic iff it is
  trivial on A_R.
- The reflections in the walls of square −2 act trivially on A_R, those in the walls of square −4 by
  transpositions.
- Sym(C) → S_3 is onto. Its subgroups Γ_C (even on A_R) and Sym_0(C) (trivial on A_R) have orders 120960 and
  40320, and the vectors fixed by each of the three groups are the multiples of c.

*Stored in `S`.* Generators of Sym(C), Γ_C and Sym_0(C) as `util.Elt` objects (`S.gens`, `S.even`, `S.triv`),
the discriminant group and the action of the rotations (`S.AR`, `S.phi`, `S.powers`). `lift(S, g)` returns the
rotation of T that extends an even g.

### Step 2. The MBM classes — `hodge.mbm_orbits` (6 checks)

*Question.* Which classes of NS(X) are MBM, and what are their orbits?

*Method.* Every primitive vector of R has divisibility 1 in L, so only the first two kinds of MBM classes occur.
The vectors of square −4 are the roots of R (divisibility 2 in R) and the others. For a non-root r the
complement K = r^⊥ is in the genus of ⟨4⟩ ⊕ D_20(−1), and the orbits of such r are the orbits of
O(q_⟨r⟩) × O(q_K) on the glue subgroups of ⟨−4⟩ ⊕ K giving R (`glue_orbits`). The roots are W-equivalent to
walls of C, and two walls are W-equivalent iff they are joined by a path of odd labels in the Coxeter diagram.
Explicit elements (reflections, elements of the stabilizers) then compare the orbits of O(R), O⁺(R) and Γ.

*Result.* The MBM classes of NS(X) are **all the vectors of square −2** (divisorial) **and all the vectors of
square −4** (not divisorial). They form three orbits of O⁺(R), which are also orbits of Γ: the (−2)-vectors, the
(−4)-roots, and the (−4)-vectors that are not roots.

*The hyperplanes through the centre.* No vector of square −2 is orthogonal to c, and 20832 vectors of square −4
are (5 orbits of Sym(C)): 10416 MBM hyperplanes pass through c. These vectors are stored as `S.centre4`.

### Step 3. Birational automorphisms — `birational.birational` (8 checks)

*Question.* What is the movable cone, and what is Bir(X)?

*Method.* The Gram matrix of the walls of C is analysed. The 42 walls of square −2 form the incidence graph of
the projective plane P²(F_4): 21 "points" and 21 "lines", a point and a line having product 1 iff they are
incident. Sym(C) acts faithfully on them as the full automorphism group of the graph: the group
PΓL_3(F_4) ⋊ Z/2 = M_21 ⋊ D_12 of the collineations and correlations of the plane (its structure is examined in
step 4). Each wall of square −4 has product 2 with the 6 points of a hyperoval (6 points, no three on a line)
and the 6 lines of a dual hyperoval (6 lines, no three through a point), which identifies the 168 walls of
square −4 with the 168 hyperovals. The labels of
the Coxeter diagram between walls of the two kinds are even, so W = W_2 ⋊ W_4, where W_4 is the Coxeter group
generated by the reflections in the 168 walls of square −4 and W_2 is generated by all the reflections in
(−2)-vectors.

*Result.* The movable cone is the union of the chambers wC, w ∈ W_4, and its stabilizer in O⁺(R) is
W_4 ⋊ Sym(C). By step 1,

    Bir(X) = ⟨ι⟩ × (W_4 ⋊ Sym(C))_even,

where "even" refers to the action on A_R. W_4 is infinite: two walls of square −4 are never orthogonal, each
meets 40 others at the angle π/3 and is parallel or ultraparallel to the remaining 127. The function produces 12
generators of Bir(X) with their lifts to L and their action on σ: Bir(X) acts on σ through all the sixth roots
of unity. The symplectic birational automorphisms are the elements trivial on A_R.

### Step 4. Automorphisms of all the models — `birational.automorphisms` (7 checks)

*Question.* What is Aut(X′) for a birational model X′ of X?

*Method.* Aut(X′) consists of the Hodge isometries (g, h) with g preserving the Kähler cone K of X′. Up to
Bir(X), K lies in C; then g ∈ Sym(C), and g fixes an interior point of K, so the fixed subspace Fix(g) lies in
no MBM hyperplane. Fix(g) contains c, so only the 10416 hyperplanes through c matter. The function enumerates
the 241920 elements of Sym(C) by a breadth-first search (`sym_elements`: permutations of the 42 walls, matrices,
images in S_3), finds the 28 conjugacy classes (`conjugacy_classes`), and for each class computes Fix(g) and the
number of the hyperplanes containing it.

The list of the elements is also used to describe the structure of Sym(C) (`sym_structure`, 4 checks). An
element is a *collineation* of P²(F_4) if it maps points to points and a *correlation* if it exchanges points
and lines; the collineations form the group PΓL_3(F_4) = PGL_3(F_4) ⋊ Gal(F_4/F_2) of order 120960, which
contains M_21 = PSL_3(F_4) of order 20160. The function checks that

- the map Sym(C) → Z/2 × S_3, g ↦ (whether g is a correlation, the action of g on A_R), is onto with kernel
  M_21; so Sym(C)/M_21 = Z/2 × S_3 = D_12 and PΓL_3(F_4)/M_21 = O(A_R);
- the extension splits, Sym(C) = M_21 ⋊ D_12: there is a subgroup ⟨d, φ, π⟩ of order 12 mapped isomorphically
  onto Z/2 × S_3, where π is a polarity (a correlation of order 2), φ a collineation of order 2 commuting with
  π, and d a collineation of order 3 inverted by both (in coordinates: π: (a : b : c) ↔ the line
  ax + by + cz = 0, φ the Frobenius map, d = diag(ω, 1, 1));
- there are 280 polarities with 9 absolute points (the unitary ones), acting trivially on A_R, and 1008
  polarities with 5 absolute points on a line, acting on A_R by transpositions; hence
  Sym_0(C) = M_21 ⋊ ⟨u⟩ and Γ_C = PGL_3(F_4) ⋊ ⟨u⟩ for a unitary polarity u;
- M_21 has three orbits of 56 on the 168 hyperovals: the three classes of the walls of square −4 in A_R
  (step 1).

*Result.* For every g ≠ 1 in Sym(C) some MBM hyperplane contains Fix(g). Hence no Kähler-type chamber has a
non-trivial stabilizer in O⁺(R), and **Aut(X′) = ⟨ι⟩ ≅ Z/2 for every birational model X′**: no model has a
non-trivial symplectic automorphism. Also Γ_C acts freely on the Kähler-type chambers in C, so the number of the
birational models up to isomorphism is n_C / 120960, where n_C is the number of these chambers.

### Step 5. The cusps and the Lagrangian fibrations — `cusps.cusps` (7 checks)

*Question.* Which isotropic classes lie in the closure of the movable cone, and what are their orbits?

*Method.* The cusps of C up to Sym(C) are the orbits of O⁺(R) on the primitive isotropic vectors; the
certificate lists 18 of them. For each representative e the function computes the lattice N_e = e^⊥ / e, which
is in the genus of D_20(−1), and its root system (`root_type`). The lattices of this genus are the orthogonal
complements of D_4 in the Niemeier lattices, which gives the expected list `NIEMEIER_D4` of 18 root systems.
The stabilizer of e in Sym(C) and its image in S_3 (`orbit_stabilizer`) decide how the orbit splits under Γ_C
and Bir(X). The lattice e^⊥_L / e is compared with the primitive cohomology of a cubic fourfold. Finally the MBM
hyperplanes separating e from the centre are counted (`edge_crossing_vectors`).

*Result.*
- 18 classes of cusps, 1 095 990 cusps of C in all, with root systems from D_20 to 5 D_4; they are in bijection
  with the 18 lattices of the genus of D_20. The walls of C through e form the affine Coxeter diagram of N_e.
- The cusps form 22 orbits of Γ_C, and the primitive isotropic classes in the closure of the movable cone form
  **18 orbits of Bir(X)**: the Lagrangian fibrations of the birational models up to Bir(X).
- e^⊥_L / e is in the genus of U² ⊕ E_8(−1)² ⊕ A_2(−1), and every N_e contains vectors of square −2.
- Every cusp is separated from c by MBM hyperplanes (2952 to 25207 of them), so the Kähler-type chambers
  adjacent to c are compact: their models have no Lagrangian fibration.

The list of the 18 cusps with their data is the entry `cusps` of the result, used by steps 7, 8 and 11.

### Step 6. One fibration at most — `cusps.fibrations` (4 checks)

*Question.* Can a birational model have two Lagrangian fibrations?

*Method.* A Kähler-type chamber is convex, so two cusps e, e′ of C lie in its closure iff no MBM hyperplane
separates them. The function enumerates all the cusps as the orbits of the 18 representatives
(`orbit_vectors`), and for each pair (a representative e, a cusp e′ of the same or a later class) looks for a
vector r of square −4 with (r, e) > 0 > (r, e′) (`separating_vectors`): r = e′ − e if (e, e′) = 2, and otherwise
r with (r, e) = 1, proposed by Babai's nearest-plane rounding in N_e followed by a descent by short vectors.
Every r is then verified in integer arithmetic. Should the search fail for a pair, all the vectors whose
hyperplanes cross the segment would be computed, which decides the question.

*Result.* (e, e′) ≥ 2 for any two cusps, and a separating vector exists for each of the 5 443 728 pairs (953 of
them with (e, e′) = 2; the largest product is 246). So the closure of a Kähler-type chamber contains at most one
cusp, and **every birational model of X has at most one Lagrangian fibration**. With `--ordered` all the ordered
pairs are tested, which shows that r can always be chosen with (r, e) = 1.

### Step 7. A Kähler cone at the cusp D_20 — `cusp_chambers.chamber_d20` (10 checks)

*Question.* What does a Kähler cone with a Lagrangian fibration look like?

*Method.* At the cusp e with N_e = D_20(−1), `cusp_coordinates` finds orthonormal coordinates y_1, …, y_20 and an
isotropic f with (e, f) = 1; a point of the positive cone is x = f + s e − y. In these coordinates the MBM
hyperplanes through e form an explicit affine arrangement (y_i ± y_j = k, y_i = k, y_i = k + 1/2,
± y_i ± y_j ± y_k ± y_l = k), and the chambers with the cusp e correspond to its cells; those in C are the cells
in the alcove 0 < y_1 < … < y_20, y_19 + y_20 < 1. The function takes the cell Δ at the vertex y = 0 containing
the points with y_1 ≪ y_2 ≪ … ≪ y_20 and traces the chamber K over it with `ArrangementChamber`; the result is
verified by an independent double description.

*Result.* K = {y ∈ Δ, s ≥ 2} is a simplex with 22 facets and 22 vertices, and e is its only cusp. Two of its
facets are divisorial (walls of C of square −2), the other 20 have square −4. So this birational model has a
simplicial nef cone with 22 extremal rays: the class of its unique Lagrangian fibration and 21 big and nef
classes.

### Step 8. Kähler cones at all the cusps — `cusp_chambers.cusp_chambers` (6 checks)

*Question.* Is there such a chamber at every class of cusps, and how many chambers are there at a cusp?

*Method.* In the half-space model at a cusp e, R = ⟨e, f⟩ ⊕ N_e and x = f + s e − y with y ∈ N_e ⊗ R. The MBM
hyperplanes through e are "vertical": they form the affine arrangement A_e of the hyperplanes u·y = k, for the
vectors u of norm 2 and 4 of N_e and the integers k. The other hyperplanes are hemispheres. The chambers with
the cusp e correspond to the cells of A_e, and those in C to the cells in the alcove of the walls of C through
e. A lemma (proved in the docstring) says: if 0 is in the closure of a cell Δ and |y|² ≤ 3/2 on Δ, then the
chamber over Δ is {y ∈ Δ, s ≥ 2}, cut off by the single hyperplane of f − 2e, and e is its only cusp. For each
class the function
- finds an isotropic f lying on 20 independent walls through e, i.e. a vertex of the alcove (`alcove_vertex`);
- chooses the cell of a point whose products with these walls increase rapidly, the walls being ordered along
  their Coxeter diagram (`flag_point`);
- computes the cone of this cell exactly (`local_cone`) and verifies the conditions of the lemma at its
  vertices (`cusp_chamber`).

*Result.* At every one of the 18 classes of cusps there is a Kähler-type chamber K_e that is a **simplex with 22
facets and 22 vertices**, with 1 or 2 divisorial facets. With `--trace` the 18 chambers are also traced edge by
edge, without the lemma, and the same facets and vertices are found.

*The number of the chambers at a cusp.* The cells with the vertex of the alcove in the closure are the regions
of a central arrangement of 34000 to 39000 hyperplanes in R²⁰, counted up to the Weyl group of the 20 walls.
The function takes a few samples of its Whitney number w_20 (see step 10) and prints, for each class, the
estimate of a separate run with 2000 samples (the table `CUSP_ESTIMATES`): at least 8 · 10⁴¹ chambers at each
cusp. This is a statistical estimate.

### Step 9. The lattice at the centre — `centre.centre_lattice` (7 checks)

*Question.* Which lattice is M = (c^⊥ ∩ R)(−1), whose 20832 minimal vectors are the MBM classes through c?

*Method.*
- Invariants: an LLL-reduced basis of c^⊥, the Smith form of the Gram matrix, the short vectors.
- Isometries: R is an overlattice of M(−1) ⊕ ⟨c⟩ with a glue subgroup of order 14 generated by a class h ∈ A_M.
  The group O(q_M) is enumerated, and each of its elements maps h to ± h; so every isometry of M extends to an
  isometry of R mapping c to ± c, and such an isometry is ± an element of Sym(C). The images of the generators
  of Sym(C) in O(q_M) are computed as well (`discriminant_matrix`).
- Gluing: let S be the lattice of rank 3 with the Gram matrix `S_GRAM` (6 on the diagonal, 4 off it). The
  function finds an even unimodular overlattice of M ⊕ S in which M and S are primitive and enumerates its
  short vectors.

*Result.*
- M has determinant 56, A_M = (Z/2)² × Z/14, minimum 4, 20832 vectors of norm 4 (which span it) and 964 364
  vectors of norm 6.
- The overlattice has no vectors of norm 2 and 196560 of norm 4, so it is the Leech lattice Λ, and **M is the
  orthogonal complement in Λ of the sublattice S**.
- **O(M) = Sym(C) × {±1}**, of order 483840; O(M) → O(q_M) is onto (|O(q_M)| = 12) with the kernel Sym_0(C), a
  group L_3(4).2. Hence S is the lattice of the vectors of Λ fixed by a group L_3(4).2 of order 40320: no. 171
  in the table of Höhn and Mason.

This agrees with Borcherds' description of R as the orthogonal complement of a root lattice D_4, spanned by
four Leech roots, in the even unimodular lattice Λ ⊕ U of signature (25, 1): c is then the projection of the
Weyl vector, and S is spanned by the differences of the four vectors of Λ.

### Step 10. The number of birational models — `centre.models` (7 checks)

*Question.* How many birational models does X have up to isomorphism?

*Method.* By step 4 the number is n_C / 120960, and n_C is finite. Lower bounds come from the chambers adjacent
to c, which are the regions of the central arrangement A_c of the N = 10416 hyperplanes of step 2 in R²¹. By
Zaslavsky's theorem their number N_c is the sum of the Whitney numbers w_0, …, w_21 of A_c (the absolute values
of the coefficients of its characteristic polynomial), and the section of A_c by a generic subspace of dimension
k has 2 (w_{k−1} + w_{k−3} + …) regions, which is a lower bound for N_c.
- *Exactly.* The products of two of the vectors are 0, ±1, ±2, and a flat of rank 2 lies in two hyperplanes or,
  if the product is ±2, in three; counting the pairs gives w_2. The flats of rank 3 are counted with the help of
  Sym(C) (`rank3_flats`): the group permutes the hyperplanes (`row_permutations`, `orbit_labels`), the pairs
  (a hyperplane, a flat of rank 2 in it) are reduced to 854 representatives by the stabilizers
  (`stabilizer_permutations`), and for each representative the flats of rank 3 through it are found by an exact
  integer elimination (`flats_over`, `flag_types`). Three identities test the count.
- *Statistically.* `whitney_samples` estimates w_j by random descents in the tree of the sets without broken
  circuits (the numbers of samples are in `SAMPLES`). The estimates are tested against the exact w_2 and w_3 and
  against the identity w_21 − w_20 + w_19 − … = 0.

*Result.*
- w_1 = 10416, w_2 = 53 025 420, w_3 = 175 718 769 240; there are 163 740 348 100 flats of rank 3, of four
  types (in 3, 4, 5 or 6 hyperplanes).
- N_c ≥ 2 (w_1 + w_3) = 351 437 559 312, so **X has at least 2 905 404 birational models** up to isomorphism.
- The characteristic polynomial of A_c has non-real roots, so A_c is not a free arrangement, and N_c is not
  given by a product formula.
- Statistically N_c is about 2.7 · 10⁵⁸ (a separate run with 40000 samples for each level, quoted in the
  docstring), i.e. about 2.3 · 10⁵³ models with Kähler cones adjacent to c. This is an estimate of a lower
  bound: the chambers with cusps are not counted, and no upper bound of comparable size is known.

### Step 11. The known constructions — `constructions.known_constructions` (3 checks)

*Question.* Is some birational model of X one of the known manifolds of OG10 type?

*Method.* A birational map induces a Hodge isometry of H² preserving the divisibilities, so the following
lattice conditions do not depend on the model; the function checks them.

*Result.*
- NS(X) has no class of square −6 and divisibility 3 in L. The exceptional divisor of the symplectic resolution
  of a moduli space of sheaves on a K3 surface (O'Grady's examples), or of the moduli space of objects in the
  Kuznetsov component of a cubic fourfold (Li–Pertusi–Zhao), is such a class. So no birational model of X is
  one of these, nor a twisted intermediate Jacobian fibration of a smooth cubic fourfold.
- For the intermediate Jacobian fibration J(V) of a smooth cubic fourfold V (Laza–Saccà–Voisin, Saccà) one has
  H²(J(V), Z) ≅ U ⊕ H⁴(V, Z)_prim(−1) as Hodge lattices, with U spanned by the class of the fibration and the
  relative theta divisor (Dutta–Mattei–Shinder, Thm. 4.6). If X were birational to J(V), the algebraic part of
  the primitive cohomology of V would be N_e up to sign for an isotropic e, a cusp of C up to O(R). Every N_e
  contains vectors of square −2, and the algebraic primitive classes of a smooth cubic fourfold never have
  square 2 (Laza, Prop. 2.15, after Voisin and Hassett). So no birational model of X is J(V) with V smooth.
- The lattices e^⊥_L / e are those of the periods of cubic fourfolds with ADE singularities of the types of the
  root systems of step 5 (total Milnor number 18, 19 or 20). The Lagrangian fibrations of the models of X are
  therefore expected to compactify the intermediate Jacobian fibrations of these singular cubics. This is a
  prediction, not a proven statement.

The two facts about cubic fourfolds used here were checked against the sources quoted in the docstring; the
first one is taken from a preprint. The last item is a prediction.

## Helpers and library modules

`util.py`:

- `check`, `CHECKS`: the record of the verifications.
- `p_mul`, `p_inv`, `p_sign`, `p_closure`, `s3_name`: permutations of a small set (the images in O(q_R) = S_3).
- `Elt`: an element of Sym(C) as the permutation of the walls, the matrix and the image in O(q_R);
  `kernel_generators` (Schreier generators of a subgroup of finite index), `group_order`, `perm_orbits`,
  `orbit_stabilizer`.
- `cls`, `nonzero_classes`, `class_action`: classes of rational vectors modulo a lattice and the action of an
  isometry on a small discriminant group.
- `reflection`, `div`, `short_vectors`, `type_string`.

The general tools come from the `lattice` library: exact integer and rational arithmetic (Python integers,
FLINT), Fincke–Pohst enumeration of short vectors (`FPSearch`), genus symbols (`Genus`), discriminant forms
(`DiscForm`), Coxeter diagrams (`WallDiagram`), and exact polyhedral computations by the double description
method (cddlib). Two parts of the library were written for this project:

- `lattice.vinberg.arrangement`, chambers of an arrangement. `ArrangementChamber` computes the chamber of the
  hyperplanes orthogonal to the vectors of given squares that contains a given point, by following its edges
  from a starting vertex. Unlike a Coxeter chamber, such a chamber has no symmetry to use.
  - The hyperplanes through a finite vertex are the short vectors of a definite lattice; at a cusp e they are
    lifts of the short vectors of e^⊥ / e.
  - The cone at a vertex is found by a cutting-plane method with exact double descriptions (`local_cone`): only
    facets are ever added, so the computation stays small even with tens of thousands of hyperplanes through the
    vertex.
  - The hyperplanes meeting a segment are found by one Fincke–Pohst search, whose cost depends on the
    hyperbolic length of the segment and not on the size of the coordinates.
  - No hyperplane that misses a cusp meets a small horoball at it, so an edge entering the horoball ends in the
    cusp.
  - The trace is complete when no unexplored edge remains, and the result is verified by an independent double
    description. Chambers through points taken at random are out of reach: their vertices have 20 to 30 facets
    more than the dimension.
- The same module computes Whitney numbers of a central arrangement given by its normal vectors. For a fixed
  order of the hyperplanes, the sets without broken circuits form a tree; `whitney_numbers` walks the whole tree
  (small arrangements), and `whitney_samples` estimates the size of a level by random descents with importance
  weights (Knuth's estimator: unbiased, exact for arrangements in general position, with a heavy tail
  otherwise). The flats are compared by Gaussian elimination modulo the prime 2³¹ − 1.
- `lattice.vinberg.edges.edge_crossing_vectors`: the vectors of given squares whose hyperplanes meet a segment.

Their tests are `tests/test_arrangement.py` and `tests/test_edges.py`.

## What is exact, and what is not

- Lattice arithmetic, genus symbols, discriminant forms, group computations, the double descriptions and all
  the conditions on the vectors found are exact.
- The *enumerations* of lattice vectors are Fincke–Pohst searches driven by floating point arithmetic with
  safety margins (after an exact LLL reduction). Every vector found is checked exactly, but the completeness of
  an enumeration is not certified beyond the margins. This concerns the 10416 hyperplanes through the centre
  (steps 2, 4, 10), the hyperplanes separating the cusps from the centre (step 5), the vectors of norm 2 and 4
  of N_e (steps 7, 8), and the short vectors of M and of the overlattice (step 9).
- Step 6 is exact, given the certificate: every separating vector is verified in integer arithmetic, and the
  floating point search only proposes it.
- The counts w_2, w_3 and the bound of step 10 are exact, given the list of the 10416 hyperplanes: the flats are
  compared in integer arithmetic. The sampled Whitney numbers (steps 8 and 10) are statistical, their flats are
  compared modulo a prime, and the heavy tail of the estimator typically leads to underestimation.
- The conclusions of step 11 about cubic fourfolds, and the identification of the lattice S of step 9 in the
  table of Höhn and Mason, rely on the literature.

## References

- E. Amerik, M. Verbitsky, *Rational curves on hyperkähler manifolds* (MBM classes).
- R. Borcherds, *Automorphism groups of Lorentzian lattices* (the reflectivity of R; R as the complement of D_4).
- J. H. Conway, N. J. A. Sloane, *Sphere packings, lattices and groups* (the Leech and Niemeier lattices, genus
  symbols).
- I. Dolgachev, S. Kondō, *A supersingular K3 surface in characteristic 2 and the Leech lattice* (the same
  lattice R and its 42 + 168 walls).
- Y. Dutta, D. Mattei, E. Shinder, *Twists of intermediate Jacobian fibrations*, arXiv:2411.01953 (the Hodge
  lattice of the intermediate Jacobian fibration).
- F. Esselmann, *Über die maximale Dimension von Lorentz-Gittern mit coendlicher Spiegelungsgruppe*.
- B. Hassett, *Special cubic fourfolds*.
- G. Höhn, G. Mason, *The 290 fixed-point sublattices of the Leech lattice*.
- R. Laza, *The moduli space of cubic fourfolds via the period map* (the image of the period map).
- R. Laza, G. Saccà, C. Voisin, *A hyper-Kähler compactification of the intermediate Jacobian fibration
  associated with a cubic 4-fold*.
- E. Markman, *A survey of Torelli and monodromy results for holomorphic-symplectic varieties*.
- G. Mongardi, C. Onorati, *Birational geometry of irreducible holomorphic symplectic tenfolds of O'Grady type*.
- G. Mongardi, M. Wandel, *Automorphisms of O'Grady's manifolds acting trivially on cohomology*.
- V. V. Nikulin, *Integral symmetric bilinear forms and some of their applications*.
- C. Onorati, *On the monodromy group of desingularised moduli spaces of sheaves on K3 surfaces*.
- G. Saccà, *Birational geometry of the intermediate Jacobian fibration of a cubic fourfold*.
- È. B. Vinberg, *The two most algebraic K3 surfaces*.
