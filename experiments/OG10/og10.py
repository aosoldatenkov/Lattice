#!/usr/bin/env python3

"""The hyperkähler manifold X of OG10 type with NS(X) = R = D_20(-1) + U: the main script.

README.md in this folder states the problem and describes the steps, the modules and how to run them.

Notation: L = U^3 + E_8(-1)^2 + A_2(-1) is the second cohomology of OG10 with the BBF form, R = D_20(-1) + U the
reflective lattice of rank 22, T = A_2(2) its orthogonal complement in L (embeddings.py), C the fundamental chamber
of the reflection group W of R with its 210 walls, and Sym(C) the group of its symmetries, O^+(R) = W x| Sym(C)
(the certificate of reflective_tests.CertBorcherds22).

The facts used (Mongardi-Onorati = [MO], Markman's survey = [M], Vinberg, The two most algebraic K3 surfaces = [V]):
  - Mon^2(X) = O^+(L) (Onorati; [MO], Thm. 1.7);
  - the MBM classes (wall divisors) of X are the primitive D in NS(X) with (D^2, div_L(D)) = (-2, 1), (-4, 1),
    (-6, 3), (-24, 3); the first and the third kinds are divisorial ([MO], Prop. 3.1 and 5.4);
  - a Hodge isometry in Mon^2 is induced by a birational map iff it preserves the fundamental exceptional chamber
    (the chamber of the divisorial classes), and by an automorphism iff it preserves the Kähler cone ([M], Thm. 1.3
    and 6.18); the Kähler cone is a chamber of the hyperplanes orthogonal to the MBM classes.
T has rank 2, so the Hodge isometries of T are the rotations SO(T) = mu_6, which act on the symplectic form sigma by
a character, and the Hodge isometries of L in Mon^2 are the pairs (g, h), g in O^+(R), h in SO(T), preserving
L (i.e. the glue subgroup L / (R + T) of A_R + A_T).

The steps, in the order of the computation, and their modules:
  setting.py         0  setup(): the chamber C from the certificate, the overlattice L of R + T;
  hodge.py           1  hodge_monodromy(): the Hodge isometries, the subgroups Gamma_C and Sym_0(C) of Sym(C);
                     2  mbm_orbits(): the MBM classes of NS(X) are the vectors of R of square -2 and -4; their orbits;
  birational.py      3  birational(): the walls of C, the fundamental exceptional chamber, and Bir(X);
                     4  automorphisms(): the conjugacy classes of Sym(C); Aut of every birational model;
  cusps.py           5  cusps(): the cusps of C, the lattices e^perp / e, the orbits of the isotropic classes;
                     6  fibrations(): a Kähler-type chamber has at most one cusp (one Lagrangian fibration);
  cusp_chambers.py   7  chamber_d20(): a Kähler-type chamber at the cusp of type D_20, a simplex with one cusp;
                     8  cusp_chambers(): a simplicial Kähler-type chamber at a cusp of each of the 18 classes;
  centre.py          9  centre_lattice(): the lattice of the centre of C and the Leech lattice;
                    10  models(): bounds for the number of the birational models from the chambers at the centre of C;
  constructions.py  11  known_constructions(): X and the known constructions of manifolds of OG10 type.
util.py contains the helpers, and embeddings.py (run separately) the embedding of R into L.

Usage (from any directory):
    python experiments/OG10/og10.py [part ...] [--trace] [--ordered]
Without arguments all the steps are run, and the results are printed and saved to output/OG10/og10.json. The parts
are birational, cusps, cusp_chambers, centre, constructions (the names of the modules): then steps 0, 1, 2 and the
steps of these parts are run (and step 5, whose list of cusps the parts cusp_chambers and constructions need), and
the results are saved to output/OG10/og10_<parts>.json. Options: --trace: the chambers of step 8 are also traced
by lattice.vinberg.arrangement (about half a minute for each of them); --ordered: step 6 tests all the ordered
pairs (a representative, a cusp).
"""

import argparse
import json
import os
import time

from birational import automorphisms, birational
from centre import centre_lattice, models
from constructions import known_constructions
from cusp_chambers import chamber_d20, cusp_chambers
from cusps import cusps, fibrations
from hodge import hodge_monodromy, mbm_orbits
from setting import OUT, setup
from util import CHECKS

PARTS = ("birational", "cusps", "cusp_chambers", "centre", "constructions")


def run(parts=PARTS, trace: bool = False, ordered: bool = False) -> dict:
    """Runs steps 0, 1, 2 and the steps of the given parts; returns the results of the steps and the list of the
    checks."""
    parts = set(parts)
    S = setup()
    results = {}

    def step(key, function, *args, **kwargs):
        t = time.time()
        results[key] = function(S, *args, **kwargs)
        print(f"    ({time.time() - t:.0f} s)")
    step("hodge monodromy", hodge_monodromy)
    step("MBM classes", mbm_orbits)
    if "birational" in parts:
        step("birational", birational)
        step("automorphisms", automorphisms)
    if parts & {"cusps", "cusp_chambers", "constructions"}:
        step("cusps", cusps)
        cusp_list = results["cusps"]["cusps"]
    if "cusps" in parts:
        step("cusps of one chamber", fibrations, ordered=ordered)
    if "cusp_chambers" in parts:
        d20 = next(c["vector"] for c in cusp_list if c["roots of N_e"] == "D_20")
        step("chamber at the D_20 cusp", chamber_d20, d20)
        step("chambers at the cusps", cusp_chambers, cusp_list, trace=trace)
    if "centre" in parts:
        step("lattice of the centre", centre_lattice)
        step("number of models", models)
    if "constructions" in parts:
        step("known constructions", known_constructions, cusp_list)
    results["checks"] = [{"check": name, "ok": ok} for name, ok in CHECKS]
    return results


def main():
    parser = argparse.ArgumentParser(description="The manifold X of OG10 type with NS(X) = D_20(-1) + U.")
    parser.add_argument("parts", nargs="*", metavar="part",
                        help="the parts to run, of " + ", ".join(PARTS) + " (default: all)")
    parser.add_argument("--trace", action="store_true", help="step 8: also trace the 18 chambers")
    parser.add_argument("--ordered", action="store_true", help="step 6: test all the ordered pairs of cusps")
    args = parser.parse_args()
    if set(args.parts) - set(PARTS):
        parser.error("unknown part: " + ", ".join(sorted(set(args.parts) - set(PARTS))))
    parts = [p for p in PARTS if p in args.parts] or list(PARTS)
    t0 = time.time()
    results = run(parts, trace=args.trace, ordered=args.ordered)
    os.makedirs(OUT, exist_ok=True)
    name = "og10.json" if len(parts) == len(PARTS) else f"og10_{'_'.join(parts)}.json"
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(results, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    failed = [name for name, ok in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)} of {len(CHECKS)} checks passed"
          + ("" if not failed else "; FAILED:\n  " + "\n  ".join(failed))
          + f"\nResults saved to {os.path.normpath(path)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
