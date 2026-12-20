#!/usr/bin/env python3

"""Step 11: the relation of X to the known constructions of manifolds of OG10 type.

  11 known_constructions(): no birational model of X is a moduli space of sheaves on a K3 surface or the
     intermediate Jacobian fibration of a smooth cubic fourfold ([LSV] = Laza-Saccà-Voisin, [B] = Bottini); the
     cubic fourfolds with ADE singularities whose periods the cusps give."""

import flint as fl

from setting import Setup
from util import check


def known_constructions(S: Setup, cusp_list) -> dict:
    """Is a birational model of X one of the known manifolds of OG10 type?

    A birational map of hyperkähler manifolds induces a Hodge isometry of H^2 preserving the divisibilities, so the
    following properties of NS do not depend on the model.

    (a) Moduli spaces. Let X' be the symplectic resolution of a moduli space M_v(S, H) of sheaves on a K3 surface
    (v = 2 w, w^2 = 2: O'Grady's examples; [MO], Thm. 1.1, Ex. 1.3 and 1.4), or of Bridgeland stable objects of the
    class 2 lambda_0 in the Kuznetsov component of a smooth cubic fourfold V (Li-Pertusi-Zhao; [MO], Sect. 6.2).
    The class of the exceptional divisor is algebraic of square -6 and divisibility 3 ([MO], Ex. 1.3 and the proof
    of Prop. 6.4). A primitive class of NS(X) = R has divisibility 1 in L (step 2; simply: its divisibility in L
    divides that in R, which divides the exponent 2 of A_R). So no birational model of X is such a resolution, nor
       - the manifold M~_S(0, 2H, -4), which is birational to the component of the moduli space of atomic sheaves
         on a manifold of K3^[2] type studied in [B], Thm. 1.3 (for any K3 surface S of degree 2);
       - a twisted intermediate Jacobian fibration X_V^t of a smooth cubic fourfold V: it is birational to the
         manifold of Li-Pertusi-Zhao ([MO], Sect. 6.2; NS contains U(3) = <T, b>, [MO], Lemma 6.2).

    (b) The intermediate Jacobian fibration J(V) -> P^5 of a smooth cubic fourfold V ([LSV], Main Theorem, for a
    general V; Saccà, Thm. 1.6, for every smooth V). NS(J(V)) contains U = <Theta, b>, b the class of the fibration
    and Theta the relative theta divisor (Saccà, Lemma 3.5 and Prop. 3.6; [MO], Lemma 6.2), and U^perp = b^perp / b is
    Hodge isometric to H^4(V, Z)_prim with the sign changed (Dutta-Mattei-Shinder, Twists of intermediate Jacobian
    fibrations, arXiv:2411.01953, Thm. 4.6 and Cor. 4.7; before that the isometry was known only over Q: Saccà,
    Lemma 3.2, and Onorati, Prop. 4.1). If X were birational to J(V), then NS(X) = U + A with A the lattice of the
    algebraic classes of H^4(V, Z)_prim with the sign changed, and A = e^perp / e = N_e for a primitive isotropic e
    in U: up to O(R), one of the cusps of C (step 5). Every N_e contains vectors of square -2, but the primitive
    algebraic lattice of a smooth cubic fourfold has no vectors of square 2 (Laza, The moduli space of cubic
    fourfolds via the period map, Prop. 2.15 (i), after Voisin and Hassett: the periods of the smooth cubics avoid
    the hyperplanes orthogonal to the vectors of square 2, which contain the periods of the nodal cubics). So no
    birational model of X is J(V) with V smooth. Both facts were checked against these sources (the report, the
    remark after Theorem "X is not birational to J(V)").
    The same excludes the moduli component of [B] over the variety of lines F(V), expected to be birational to J(V).

    (c) Singular cubics. For each of the 18 classes of cusps, M_e = e^perp_L / e is isometric to H^4(V, Z)_prim(-1)
    with the algebraic part N_e and the transcendental part T, and N_e has no vectors of square -6 and divisibility
    3 (the 'long roots' of Laza, the divisor C_2 of the determinantal cubic). By Laza's description of the image of
    the period map (Thm. 1.1), such a period is that of a unique cubic fourfold V_e with ADE singularities, of
    the types of the root system of N_e; its total Milnor number is 18, 19 or 20, and 20 is the maximum for a
    cubic fourfold with a period (the rank of the algebraic part). So the Lagrangian fibration of the models of X
    at the cusp e is expected to be a compactification of the intermediate Jacobian fibration of the hyperplane
    sections of V_e, and X is a limit of the manifolds of [LSV]; this is a prediction of the Hodge structures, not
    a proven statement."""
    print("\nStep 11. The known constructions")
    res = {}
    detR, detT = abs(int(fl.fmpz_mat(S.R.A.tolist()).det())), abs(int(fl.fmpz_mat(S.T.A.tolist()).det()))
    check("|A_R| = 4 is prime to 3: no primitive class of NS(X) has divisibility 3 in L (while |A_T| = 12)",
          (detR, detT) == (4, 12))
    res["an algebraic class of divisibility 3"] = False
    print("    => no birational model of X is a resolution of a moduli space of sheaves on a K3 surface or of objects "
          "of the\n       Kuznetsov component of a cubic fourfold (these have an algebraic class of square -6 and "
          "divisibility 3):\n       neither O'Grady's examples, nor the model of Bottini's Thm. 1.3, nor a twisted "
          "intermediate Jacobian fibration")
    check("for every isotropic class e of the movable cone, e^perp / e has vectors of square -2: U^perp is not the "
          "primitive algebraic lattice of a smooth cubic fourfold for any U in NS(X)",
          len(cusp_list) == 18 and all(c["number of roots"] > 0 for c in cusp_list))
    res["the intermediate Jacobian fibration of a smooth cubic fourfold"] = False
    print("    => no birational model of X is the Laza-Saccà-Voisin compactification J(V) of a smooth cubic fourfold V")
    table = [{"cusp": c["vector"], "singularities of the cubic fourfold": c["roots of N_e"],
              "total Milnor number": c["rank of the roots"], "orbits of Bir(X)": c["orbits of Bir(X)"]}
             for c in cusp_list]
    check("the root systems of the N_e have ranks 18, 19, 20 (the total Milnor numbers of the cubics V_e)",
          {t["total Milnor number"] for t in table} == {18, 19, 20})
    res["cubic fourfolds with ADE singularities with the periods e^perp / e"] = table
    print("    the periods e^perp_L / e are those of cubic fourfolds V_e with ADE singularities (Laza's theorem), of "
          "the types:")
    for mu in (20, 19, 18):
        print(f"      total Milnor number {mu}: " + ", ".join(t["singularities of the cubic fourfold"].replace(" ", "")
                                                               for t in table if t["total Milnor number"] == mu))
    print("    => the Lagrangian fibrations of the models of X are expected to compactify the intermediate Jacobian "
          "fibrations\n       of these 18 singular cubic fourfolds (a single D_20 point for the chamber of step 7)")
    return res
