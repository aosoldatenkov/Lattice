"""Vinberg's algorithm with wall refinement (RunTest) on a few higher-rank lattices.
Edge tracing with chamber certification for the known families
of reflective lattices of rank greater than 3"""

from itertools import product
from lattice import *
from lattice.catalogue import *
from lattice.neighbours import genus_representative
from lattice.vinberg import certify_polytope, trace_chamber
from lattice.vinberg.orbits import trace_chamber_by_orbits
from lattice.vinberg.quotient import quotient_chamber, verify_quotient
from lattice.draw import CoxeterDiagram, draw_Coxeter_diagram, draw_Coxeter_diagram_3d

def TestDiagLat(rank, d = 1):
    L = I_lat(1, 0)(d) + I_lat(0, rank - 1)
    print(L.info())
    RunTest(L, base=[1] + [0] * (rank - 1), chamber=[rank ** 2 - i ** 2 for i in range(rank)], h_batch=1, fps_batch=10000, n_iter=3)

def TestEvenUnimod():
    L = U_lat() + E_lat(8)(-1) + E_lat(8)(-1)
    print(L.info())
    RunTest(L, base=[1, 1] + [0] * 16, h_batch=1, fps_batch=10000, n_iter=3)

def TestVLat():
    L = E_lat(8)(-1) + E_lat(8)(-1) + A_lat(2)(-1) + U_lat()
    print(L.info())
    RunTest(L, base=[0] * 18 + [1, 1], chamber=[101 - i ** 2 for i in range(20)], h_batch=1, fps_batch=10000, n_iter=3)

def print_walls(L, walls):
    for w in walls:
        print(w, L.square(w))

def CertDiag(rank, d = 1, max_walls = None):
    L = I_lat(1, 0)(d) + I_lat(0, rank - 1)
    print(L.info())
    fname = "../output/Reflective/Diag(" + str(d) + ",-1x" + str(rank - 1) +")"
    res = trace_chamber(L, base=[1] + [0] * (rank - 1),
                        chamber=[rank ** 2 - i ** 2 for i in range(rank)],
                        symmetry=True,
                        progress=True,
                        threads=24,
                        walls_file=fname + "_walls.json",
                        max_walls=max_walls)
    print_walls(L, res['walls'])
    trace_chamber_by_orbits(L, fname + "_walls.json",
                            certificate = fname + "_cert.json",
                            threads=24,
                            progress=True)

def CertAllDiag():
    dr = sum([[(1, r) for r in range(3, 21)],
            [(2, r) for r in range(3, 16)],
            [(3, r) for r in range(3, 15)],
            [(5, r) for r in range(3, 10)],
            [(6, 3), (7, 3), (7, 4), (10, 3), (10, 4),
            (11, 3), (11, 4), (11, 5), (13, 3),
            (14, 3), (15, 3), (15, 4), (17,3), (17, 4),
            (19, 3), (23, 3), (30, 3), (33, 3), (39, 3), (51, 3)]], start=[])
    for d, r in dr:
        CertDiag(r, d)

def CertBorcherds22():
    # D20(-1) + U
    L = D_lat(20)(-1) + U_lat()
    print(L.info())
    fname = "../output/Reflective/D20U"
    ch = D_base(20) + [1, -1]
    res = trace_chamber(L, base=[0] * 20 + [1, 1],
                        chamber=[-x for x in ch],
                        symmetry=True,
                        progress=True,
                        threads=24,
                        max_walls=210,
                        walls_file=fname + "_walls.json")
    print_walls(L, res['walls'])
    trace_chamber_by_orbits(L, fname + "_walls.json",
                            certificate = fname + "_cert.json",
                            threads=24,
                            progress=True)

def CertBorcherds18():
    # Borcherds rank 18
    G = imat([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
              [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
              [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
              [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
              [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
    gens = [[2 * int(i == j) for i in range(16)] for j in range(16)]
    for v in product(range(2), repeat=5):
        gens.append([x % 2 for x in (imat(v) @ G).tolist()])
    basis = Lattice.image(imat(gens))
    K = Lattice(16, basis @ basis.transpose() // 2)
    L = K(-1) + U_lat()
    print(L.info())
    fname = "../output/Reflective/Borcherds18"
    res = trace_chamber(L, base=[0] * 16 + [1, 1],
                        chamber=[18 ** 3 - i ** 3 for i in range(18)],
                        symmetry=True,
                        progress=True,
                        threads=24,
                        max_walls=960,
                        walls_file=fname + "_walls.json")
    print_walls(L, res['walls'])
    trace_chamber_by_orbits(L, fname + "_walls.json",
                            certificate = fname + "_cert.json",
                            threads=24,
                            progress=True)

def CertVinberg():
    L = E_lat(8)(-1) + E_lat(8)(-1) + A_lat(2)(-1) + U_lat()
    print(L.info())
    fname = "../output/Reflective/Vinberg20"
    res = trace_chamber(L, base=[0] * 18 + [1, 1],
                        chamber=[101 - i ** 2 for i in range(20)],
                        symmetry=True,
                        progress=True,
                        threads=24,
                        walls_file=fname + "_walls.json",
                        max_walls=36)
    trace_chamber_by_orbits(L, fname + "_walls.json",
                            certificate = fname + "_cert.json",
                            threads=24,
                            progress=True)

def CertApollonian(rank):
    L = Lattice(rank, [[1 - 2 * int(i == j) for j in range(rank)] for i in range(rank)])
    print(L.info())
    fname = "../output/Reflective/Apollonian" + str(rank)
    res = trace_chamber(L, base=[1] * rank,
                        symmetry=True,
                        progress=True,
                        threads=24,
                        walls_file=fname + "_walls.json")
    trace_chamber_by_orbits(L, fname + "_walls.json",
                            certificate = fname + "_cert.json",
                            threads=24,
                            progress=True)

def CertAllApollonian():
    for r in range(3, 9):
        CertApollonian(r)

def CertGLMWY(rank):
    L = Lattice(rank, [[1 - (rank - 2) * int(i == j) for j in range(rank)] for i in range(rank)])
    print(L.info())
    fname = "../output/Reflective/GLMWY" + str(rank)
    res = trace_chamber(L, base=[1] * rank,
                        symmetry=True,
                        progress=True,
                        threads=24,
                        walls_file=fname + "_walls.json")
    trace_chamber_by_orbits(L, fname + "_walls.json",
                            certificate = fname + "_cert.json",
                            threads=24,
                            progress=True)

def CertAllGLMWY():
    for r in range(3, 9):
        CertGLMWY(r)

def CertLattice(L, fname, expected=None, threads=24, **kwargs):
    """Traces the chamber of L (saving the walls), certifies it by orbits (saving the certificate), and compares the
    number of walls with the expected one; returns the result of the certification."""
    print(L.info())
    trace_chamber(L, symmetry=True, progress=True, threads=threads, walls_file=fname + "_walls.json", **kwargs)
    res = trace_chamber_by_orbits(L, fname + "_walls.json", certificate=fname + "_cert.json", threads=threads,
                                  progress=True)
    if expected is not None:
        print(f"{res['walls']} walls, expected {expected}: " + ("agrees" if res["walls"] == expected else "DISAGREES"))
    return res

def CertBogachevPerepechko(threads=24):
    """The reflective lattices of Table 1 of Bogachev, Perepechko, Vinberg's algorithm for hyperbolic lattices
    (Mat. Zametki 103:5, 2018), with their numbers of walls. The paper uses the signature (n, 1): [-k] + A_3 there is
    <k> + A_3(-1) here, [1] is <-1>, and U + [36] + [6] is U + <-36> + <-6>.
    The computations here agree with the table except for [-8] + A_3 (5 walls, the table has 7) and [-10] + A_3 (7 walls,
    the table has 12); in both cases the walls are also certified by certify_polytope and found by Vinberg's algorithm."""
    A3, A2 = A_lat(3)(-1), A_lat(2)(-1)
    diag = lambda *v: Lattice(len(v), [[v[i] if i == j else 0 for j in range(len(v))] for i in range(len(v))])
    table = [(f"[-{k}]+A3", diag(k) + A3, n) for k, n in
             [(1, 4), (2, 5), (3, 5), (4, 4), (5, 6), (6, 6), (8, 7), (9, 9), (10, 12), (12, 5), (15, 12)]]
    table += [("U+[36]+[6]", U_lat() + diag(-36, -6), 15)]
    table += [(f"[-{k}]+[1]+A2", diag(k, -1) + A2, n) for k, n in
              [(1, 4), (2, 6), (3, 5), (4, 5), (5, 7), (6, 8), (7, 11), (8, 6), (9, 5), (10, 11), (15, 15), (30, 20)]]
    # Also stated reflective in the paper (without the numbers of walls): [-2] + A_2 + [1] + ... + [1], n <= 6
    # (signature (n, 1)); here also n = 7
    for m in range(0, 6):
        table.append((f"[-2]+A2+[1]x{m}", diag(2, *([-1] * m)) + A2, None))
    summary = []
    for name, L, n in table:
        res = CertLattice(L, "../output/Reflective/BogachevPerepechko " + name, n, threads=threads)
        summary.append((name, n, res["walls"]))
    print("\nlattice              paper  certified")
    for name, n, w in summary:
        print(f"{name:20s} {'-' if n is None else n:>5}  {w:>9}" + ("" if n is None or n == w else "   <- differs"))

def CertTable(prefix, table, threads=24):
    """Certifies the lattices of a table of (name, lattice, expected number of walls or None) by CertLattice, saving
    the files as prefix + name, and prints the comparison with the expected numbers of walls; returns the list of
    (name, expected, certified)."""
    summary = []
    for name, L, n in table:
        res = CertLattice(L, "../output/Reflective/" + prefix + name, n, threads=threads)
        summary.append((name, n, res["walls"]))
    width = max(len(name) for name, _, _ in summary)
    print(f"\n{'lattice':{width}s}  paper  certified")
    for name, n, w in summary:
        print(f"{name:{width}s}  {'-' if n is None else n:>5}  {w:>9}" + ("" if n is None or n == w else "   <- differs"))
    return summary

def CertScharlauWalhorn4(threads=24):
    """The 49 reflective lattices of rank 4 of Table 1 of Scharlau, Walhorn, Integral lattices and hyperbolic
    reflection groups (Astérisque 209, 1992), with their numbers of fundamental roots. The paper uses the signature
    (3, 1): H + s[a, b, c] there, with the quadratic form x0 x1 + s (a x2^2 + b x2 x3 + c x3^2) = (v, v) / 2, is
    U + B(-s) here, where B is the binary lattice with the Gram matrix [[2a, b], [b, 2c]]; D = s^2 (4ac - b^2) is the
    discriminant."""
    # (D, s, [a, b, c], number of fundamental roots), in the order of the table
    data = [(3, 1, [1, 1, 1], 4), (4, 1, [1, 0, 1], 4), (7, 1, [1, 1, 2], 6), (8, 1, [1, 0, 2], 5),
            (11, 1, [1, 1, 3], 6), (12, 2, [1, 1, 1], 4), (15, 1, [1, 1, 4], 8), (15, 1, [2, 1, 2], 6),
            (19, 1, [1, 1, 5], 7), (20, 1, [1, 0, 5], 6), (20, 1, [2, 2, 3], 6), (24, 1, [1, 0, 6], 6),
            (24, 1, [2, 0, 3], 6), (28, 2, [1, 1, 2], 8), (35, 1, [3, 1, 3], 8), (36, 3, [1, 0, 1], 5),
            (39, 1, [1, 1, 10], 10), (40, 1, [1, 0, 10], 9), (40, 1, [2, 0, 5], 7), (44, 2, [1, 1, 3], 7),
            (52, 1, [1, 0, 13], 10), (56, 1, [1, 0, 14], 9), (60, 2, [1, 1, 4], 10), (63, 3, [1, 1, 2], 10),
            (68, 1, [1, 0, 17], 13), (72, 3, [1, 0, 2], 8), (75, 5, [1, 1, 1], 6), (84, 1, [1, 0, 21], 11),
            (84, 1, [3, 0, 7], 8), (84, 1, [5, 4, 5], 11), (100, 5, [1, 0, 1], 6), (120, 1, [1, 0, 30], 11),
            (120, 1, [2, 0, 15], 14), (120, 1, [3, 0, 10], 13), (120, 1, [5, 0, 6], 14), (132, 1, [1, 0, 33], 15),
            (140, 2, [3, 1, 3], 11), (147, 7, [1, 1, 1], 6), (168, 1, [3, 0, 14], 18), (168, 1, [6, 0, 7], 18),
            (180, 3, [1, 0, 5], 15), (196, 7, [1, 0, 1], 9), (200, 5, [1, 0, 2], 13), (300, 10, [1, 1, 1], 7),
            (360, 3, [1, 0, 10], 20), (360, 3, [2, 0, 5], 20), (507, 13, [1, 1, 1], 12), (588, 14, [1, 1, 1], 12),
            (900, 15, [1, 0, 1], 18)]
    table = []
    for no, (D, s, (a, b, c), r) in enumerate(data, start=1):
        L = U_lat() + Lattice(2, [[2 * a, b], [b, 2 * c]])(-s)
        assert L.signature == (1, 3) and abs(L.disc) == D, f"Table 1, No. {no}: wrong discriminant"
        table.append((f"{no:02d} U+{'' if s == 1 else s}[{a},{b},{c}]", L, r))
    return CertTable("ScharlauWalhorn4 ", table, threads=threads)

def CertScharlauWalhorn5(threads=24):
    """The 42 reflective lattices of rank 5 of Table 2 of Scharlau, Walhorn, Integral lattices and hyperbolic
    reflection groups (Astérisque 209, 1992), with their numbers of fundamental roots. The paper uses the signature
    (4, 1): sH + <a1, ..., ak> + t<a_b c> there, where <a_b c> is the binary lattice with the Gram matrix
    [[a, b], [b, c]], is U(s) + <-a1, ..., -ak> + [[a, b], [b, c]](-t) here; -D is the determinant."""
    # (D, s, [a1, ..., ak], (t, [a, b, c]) or None, number of fundamental roots), in the order of the table
    data = [(1, 1, [1, 1, 1], None, 5), (3, 1, [1], (1, [2, 1, 2]), 6), (3, 1, [1, 1, 3], None, 7),
            (4, 2, [1, 1, 1], None, 5), (5, 1, [1, 1, 5], None, 7), (5, 1, [1], (1, [2, 1, 3]), 8),
            (6, 1, [1, 1, 6], None, 7), (6, 1, [2], (1, [2, 1, 2]), 6), (7, 1, [1, 1, 7], None, 10),
            (9, 1, [3], (1, [2, 1, 2]), 7), (9, 1, [1, 3, 3], None, 7), (11, 1, [1], (1, [2, 1, 6]), 9),
            (12, 2, [1], (1, [2, 1, 2]), 6), (14, 1, [1, 2, 7], None, 13), (14, 1, [2], (1, [2, 1, 4]), 8),
            (15, 1, [3], (1, [2, 1, 3]), 10), (15, 1, [1, 3, 5], None, 15), (15, 1, [1, 1, 15], None, 12),
            (15, 1, [5], (1, [2, 1, 2]), 10), (18, 1, [2, 3, 3], None, 8), (18, 1, [6], (1, [2, 1, 2]), 7),
            (20, 2, [1, 1, 5], None, 7), (21, 1, [7], (1, [2, 1, 2]), 14), (21, 1, [1, 3, 7], None, 18),
            (25, 1, [1, 5, 5], None, 9), (25, 1, [5], (1, [2, 1, 3]), 14), (30, 1, [1, 2, 15], None, 19),
            (30, 1, [2], (1, [2, 1, 8]), 11), (30, 1, [10], (1, [2, 1, 2]), 10), (36, 2, [3], (1, [2, 1, 2]), 7),
            (42, 1, [14], (1, [2, 1, 2]), 11), (45, 1, [15], (1, [2, 1, 2]), 16), (45, 1, [3], (1, [2, 1, 8]), 21),
            (60, 2, [3], (1, [2, 1, 3]), 11), (60, 2, [5], (1, [2, 1, 2]), 12), (75, 1, [1], (1, [10, 5, 10]), 14),
            (75, 1, [1, 5, 15], None, 51), (84, 2, [7], (1, [2, 1, 2]), 15), (100, 2, [1, 5, 5], None, 11),
            (150, 1, [10], (1, [2, 1, 8]), 33), (180, 2, [15], (1, [2, 1, 2]), 17), (300, 2, [1], (5, [2, 1, 2]), 19)]
    table = []
    for no, (D, s, diag, binary, r) in enumerate(data, start=1):
        L = U_lat(s) + Lattice(len(diag), [[-x if i == j else 0 for j in range(len(diag))] for i, x in enumerate(diag)])
        name = f"{no:02d} {'U' if s == 1 else f'U({s})'}+<{','.join(map(str, diag))}>"
        if binary is not None:
            t, (a, b, c) = binary
            L += Lattice(2, [[a, b], [b, c]])(-t)
            name += f"+{'' if t == 1 else t}<{a}_{b} {c}>"
        assert L.signature == (1, 4) and abs(L.disc) == D, f"Table 2, No. {no}: wrong determinant"
        table.append((name, L, r))
    return CertTable("ScharlauWalhorn5 ", table, threads=threads)

# Table 1 (Section 4.2) of Turkalj, Reflective Lorentzian lattices of signature (5, 1): the lattices sH + L, as
# (det L, s, parity of L, genus symbol of L without the unimodular constituents, (r, e, v, c)), in the order of
# the table; r, e, v, c are the numbers of walls, edges, vertices and cusps of the chamber
TURKALJ = [(5, 1, "II", "5^{+1}", (6, 15, 5, 1)), (9, 1, "II", "3^{+2}", (7, 27, 9, 1)),
           (21, 1, "II", "3^{-1}7^{+1}", (9, 51, 18, 1)), (25, 1, "II", "5^{-2}", (9, 57, 21, 1)),
           (45, 1, "II", "3^{-2}5^{+1}", (12, 92, 30, 4)), (49, 1, "II", "7^{+2}", (16, 176, 64, 2)),
           (125, 1, "II", "5^{+3}", (10, 80, 30, 2)), (1, 1, "I", "1_4^{+4}", (6, 15, 5, 1)),
           (3, 1, "I", "3^{-1}", (7, 27, 9, 1)), (3, 1, "I", "3^{+1}", (8, 34, 12, 1)),
           (5, 1, "I", "5^{+1}", (8, 34, 11, 2)), (5, 1, "I", "5^{-1}", (9, 51, 18, 1)),
           (7, 1, "I", "7^{+1}", (11, 70, 24, 2)), (9, 1, "I", "3^{+2}", (8, 44, 14, 2)),
           (9, 1, "I", "3^{-2}", (9, 51, 16, 3)), (15, 1, "I", "3^{+1}5^{+1}", (16, 148, 52, 3)),
           (15, 1, "I", "3^{-1}5^{-1}", (15, 122, 40, 4)), (15, 1, "I", "3^{+1}5^{-1}", (12, 113, 42, 1)),
           (25, 1, "I", "5^{-2}", (21, 288, 102, 5)), (25, 1, "I", "5^{+2}", (14, 142, 46, 7)),
           (27, 1, "I", "3^{+3}", (9, 58, 18, 3)), (27, 1, "I", "3^{-3}", (9, 58, 18, 3)),
           (75, 1, "I", "3^{+1}5^{-2}", (86, 1902, 660, 42)), (125, 1, "I", "5^{+3}", (20, 295, 100, 12)),
           (2, 1, "I", "2_1^{+1}", (7, 24, 8, 1)), (6, 1, "I", "2_1^{+1}3^{+1}", (9, 51, 18, 1)),
           (6, 1, "I", "2_1^{+1}3^{-1}", (9, 45, 14, 2)), (10, 1, "I", "2_1^{+1}5^{-1}", (12, 86, 28, 3)),
           (14, 1, "I", "2_1^{+1}7^{+1}", (15, 127, 42, 4)), (18, 1, "I", "2_1^{+1}3^{-2}", (14, 116, 36, 5)),
           (18, 1, "I", "2_1^{+1}3^{+2}", (12, 93, 30, 3)), (54, 1, "I", "2_1^{+1}3^{+3}", (16, 145, 42, 8)),
           (54, 1, "I", "2_1^{+1}3^{-3}", (18, 231, 78, 6)), (4, 1, "II", "2_II^{-2}", (6, 15, 5, 1)),
           (20, 1, "II", "2_II^{+2}5^{+1}", (8, 34, 11, 2)), (20, 1, "II", "2_II^{-2}5^{-1}", (8, 34, 12, 1)),
           (36, 1, "II", "2_II^{-2}3^{-2}", (7, 27, 8, 2)), (36, 1, "II", "2_II^{+2}3^{+2}", (8, 44, 14, 2)),
           (84, 1, "II", "2_II^{-2}3^{+1}7^{+1}", (16, 148, 52, 3)), (100, 1, "II", "2_II^{-2}5^{+2}", (9, 57, 19, 3)),
           (100, 1, "II", "2_II^{+2}5^{-2}", (21, 288, 102, 5)),
           (180, 1, "II", "2_II^{-2}3^{+2}5^{+1}", (16, 178, 64, 3)),
           (196, 1, "II", "2_II^{-2}7^{-2}", (15, 159, 54, 8)), (500, 1, "II", "2_II^{+2}5^{+3}", (20, 295, 100, 12)),
           (500, 1, "II", "2_II^{-2}5^{-3}", (12, 126, 44, 4)), (12, 1, "II", "2_2^{+2}3^{-1}", (7, 27, 9, 1)),
           (12, 1, "II", "2_6^{+2}3^{+1}", (8, 34, 12, 1)), (28, 1, "II", "2_2^{+2}7^{+1}", (11, 70, 24, 2)),
           (36, 1, "II", "2_0^{+2}3^{+2}", (10, 59, 17, 3)), (60, 1, "II", "2_2^{+2}3^{+1}5^{+1}", (16, 148, 52, 3)),
           (60, 1, "II", "2_2^{+2}3^{-1}5^{-1}", (15, 122, 40, 4)),
           (60, 1, "II", "2_6^{+2}3^{+1}5^{-1}", (12, 113, 42, 1)), (108, 1, "II", "2_6^{+2}3^{-3}", (9, 58, 18, 3)),
           (108, 1, "II", "2_2^{+2}3^{+3}", (9, 58, 18, 3)),
           (300, 1, "II", "2_2^{+2}3^{+1}5^{-2}", (86, 1902, 660, 42)), (1, 2, "I", "1_4^{+4}", (6, 15, 4, 2)),
           (3, 2, "I", "3^{-1}", (8, 36, 11, 2)), (3, 2, "I", "3^{+1}", (8, 36, 11, 2)),
           (5, 2, "I", "5^{+1}", (11, 62, 20, 3)), (7, 2, "I", "7^{+1}", (16, 128, 40, 6)),
           (9, 2, "I", "3^{+2}", (11, 87, 27, 4)), (9, 2, "I", "3^{-2}", (9, 53, 15, 4)),
           (25, 2, "I", "5^{+2}", (29, 432, 132, 29)), (27, 2, "I", "3^{+3}", (10, 77, 24, 4)),
           (27, 2, "I", "3^{-3}", (10, 77, 24, 4)), (4, 1, "I", "2_2^{+2}", (7, 27, 8, 2)),
           (12, 1, "I", "2_2^{+2}3^{-1}", (9, 50, 14, 3)), (12, 1, "I", "2_2^{+2}3^{+1}", (11, 68, 20, 4)),
           (20, 1, "I", "2_2^{+2}5^{-1}", (16, 140, 44, 5)), (36, 1, "I", "2_2^{+2}3^{-2}", (16, 177, 54, 8)),
           (36, 1, "I", "2_2^{+2}3^{+2}", (11, 87, 27, 4)), (108, 1, "I", "2_2^{+2}3^{+3}", (16, 188, 56, 10)),
           (108, 1, "I", "2_2^{+2}3^{-3}", (16, 188, 56, 10)), (8, 1, "I", "2_3^{+3}", (8, 33, 10, 2)),
           (24, 1, "I", "2_3^{+3}3^{+1}", (11, 71, 22, 3)), (24, 1, "I", "2_3^{+3}3^{-1}", (11, 71, 22, 3)),
           (72, 1, "I", "2_3^{+3}3^{-2}", (24, 274, 84, 12)), (72, 1, "I", "2_3^{+3}3^{+2}", (14, 134, 44, 4)),
           (216, 1, "I", "2_3^{+3}3^{+3}", (24, 324, 104, 12)), (216, 1, "I", "2_3^{+3}3^{-3}", (24, 324, 104, 12))]

def CertTurkalj(threads=24):
    """The 80 strongly square-free reflective lattices of rank 6 of Table 1 (Section 4.2) of Turkalj, Reflective
    Lorentzian lattices of signature (5, 1) (dissertation, TU Dortmund, 2017), with the numbers of walls, edges,
    vertices and cusps of their chambers (the columns r, e, v, c; the vertices do not include the cusps). The
    dissertation uses the signature (5, 1) and gives the lattices as sH + L, where L is any lattice of a genus of
    positive definite lattices of rank 4 (the result does not depend on the choice of L: sH + L is alone in its
    genus). Here it is U(s) + L(-1), where L is found by genus_representative. The genera are written as in the
    table: I or II for the parity, and the constituents without the unimodular ones."""
    summary = []
    for no, (d, s, parity, sym, expected) in enumerate(TURKALJ, start=1):
        L = genus_representative(Genus.from_string(f"{parity}_{{4, 0}}({sym})"))
        assert L.disc == d, f"Table 1, No. {no}: wrong determinant"
        name = f"{no:02d} {'U' if s == 1 else f'U({s})'}+{parity}({sym.replace('{', '').replace('}', '')})"
        res = CertLattice(U_lat(s) + L(-1), "../output/Reflective/Turkalj " + name, expected[0], threads=threads)
        summary.append((name, L.A.tolist(), expected, (res["walls"], res["edges"], res["vertices"], res["cusps"])))
    width = max(len(name) for name, _, _, _ in summary)
    print(f"\n{'lattice':{width}s}  paper (r, e, v, c)     certified              L")
    for name, gram, expected, found in summary:
        print(f"{name:{width}s}  {str(expected):21s}  {str(found):21s}  {gram}" + ("" if expected == found else "   <- differs"))
    return summary

def TurkaljGenera():
    """The classes of the genera of positive definite lattices L of rank 4 of the table of Turkalj (see CertTurkalj),
    by genus_classes: the number of classes, the mass, the orders of the groups O(L), and whether the genus is
    totally reflective, i.e. the roots of every lattice of the genus span a sublattice of full rank (a necessary
    condition for sH + L to be reflective, Theorem 4.3 of the dissertation). The roots of L have norms dividing
    2 exp(L)."""
    import numpy as np
    from lattice.neighbours import genus_classes, aut_order
    print("genus                      classes  mass        totally reflective  |O(L)|")
    result = []
    for parity, sym in dict.fromkeys((parity, sym) for _, _, parity, sym, _ in TURKALJ):
        G = Genus.from_string(f"{parity}_{{4, 0}}({sym})")
        classes = genus_classes(G)
        full_rank = []
        for L in classes:
            vectors = FPSearch(np.array(L.A.tolist(), dtype=float), np.zeros(4), 0.5, 2 * L.exp + 0.5).search_all()
            roots = [v for v in vectors if L.is_root(v)]
            full_rank.append(len(Lattice.saturate(roots)) == 4)
        name = f"{parity}({sym.replace('{', '').replace('}', '')})"
        orders = [aut_order(L) for L in classes]
        print(f"{name:26s} {len(classes):7d}  {str(G.mass()):10s}  {'yes' if all(full_rank) else 'NO':18s}  {orders}")
        result.append((name, classes, all(full_rank)))
    return result

def CertQuotient(L, fname, expected=None, threads=24, **kwargs):
    """Traces the chamber of L modulo its symmetries (saving the certificate), verifies the certificate, and compares
    the result with the expected values (a dict of keys of the result); returns the result of the traversal."""
    print(L.info())
    res = quotient_chamber(L, progress=True, threads=threads, certificate=fname + "_quotient.json", **kwargs)
    v = verify_quotient(fname + "_quotient.json", threads=threads)
    print(f"certificate verified: {v['verified']}, structure {v['structure']}")
    if expected is not None:
        for key, value in expected.items():
            print(f"{key}: {res.get(key)}, expected {value}: " + ("agrees" if res.get(key) == value else "DISAGREES"))
    return res

def CertConway(threads=24):
    """II_{1,25} = U + E_8(-1)^3 (Conway, The automorphism group of the 26-dimensional even unimodular Lorentzian
    lattice, J. Algebra 80, 1983): the walls of C are the Leech roots, of height 1 with respect to the Weyl vector rho
    of norm 0, and Sym(C) is the group Lambda.Co_0 of the affine automorphisms of the Leech lattice, fixing rho
    (parabolic). The vertices of C correspond to the holes of the Leech lattice: the 23 cusps to the deep holes (the
    23 Niemeier lattices with roots, their affine diagrams), the 284 finite vertices to the shallow holes (Borcherds,
    Conway, Queen, Sloane; SPLAG chapter 25). The cusp A_1~^24 (2^24 edges) has 5 orbits of edges under its
    stabilizer 2^12.M_24 (the Golay cosets of weights 0, ..., 4 under M_24)."""
    L = U_lat() + E_lat(8)(-1) * 3
    expected = {"structure": "parabolic", "representatives": 307, "cusps": 23, "heights": [(2, 1)],
                "rank of the walls through the cusp": 0}
    res = CertQuotient(L, "../output/Reflective/II_1_25", expected, threads=threads, base=[1, 1] + [0] * 24)
    rho = [int(x) for x in res["Weyl vector"]]
    print(f"Weyl vector {rho}, norm {L.square(rho)}")
    cusp = next(r["local"] for r in res["tracer"].representatives
                if r["ideal"] and sorted(len(c) for c in r["local"].comps) == [2] * 24)
    print(f"orbits of edges at the cusp A_1~^24: {len(cusp.edges)}, expected 5: " +
          ("agrees" if len(cusp.edges) == 5 else "DISAGREES"))
    return res
