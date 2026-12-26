"""Tests of lattice.vinberg.trace (edge tracing), against RunTest + cdd, certify_polytope and Allcock's list."""
import io
import contextlib
import pytest
from lattice._matrix import imat
from lattice.lattice import Lattice
from lattice.catalogue import A_lat, E_lat, U_lat, I_lat
from lattice.roots import cone_structure
from lattice.vinberg import RunTest
from lattice.vinberg.certify import certify_polytope
from lattice.vinberg.trace import ChamberTracer, trace_chamber


def keys(walls):
    return {tuple(int(x) for x in w) for w in walls}


@pytest.mark.parametrize("n", range(2, 12))
def test_vinberg_lattices(n):
    """Same walls as RunTest, and the same numbers of vertices, cusps and edges as cdd."""
    L = I_lat(1, n)
    base, chamber = [1] + [0] * n, [(n + 1) ** 2 - i ** 2 for i in range(n + 1)]
    res = trace_chamber(L, base=base, chamber=chamber)
    with contextlib.redirect_stdout(io.StringIO()):
        walls = RunTest(L, base=base, chamber=chamber, n_iter=0)
    assert keys(res["walls"]) == keys(walls)
    cone = cone_structure(walls, L.A)
    squares = [(r * L.A_fl * r.transpose())[0, 0] for r in cone["rays"]]
    assert res["vertices"] == sum(1 for s in squares if s > 0)
    assert res["cusps"] == sum(1 for s in squares if s == 0)
    assert res["edges"] == sum(len(a) for a in cone["adjacency"]) // 2


@pytest.mark.parametrize("L, base, nwalls", [
    (I_lat(1, 3), [5, 1, 2, 3], 4),
    (I_lat(1, 7), [9, 1, 2, 3, 0, 1, 4, 2], 8),
    (U_lat() + E_lat(8)(-1), [3, 2, 1, 0, 0, 0, 0, 0, 0, 0], 10),  # the E_10 diagram
    (Lattice(3, [[1, 0, 0], [0, -3, 1], [0, 1, -3]]), [3, 1, 1], 3),
    (U_lat(2) + A_lat(2)(-1), [2, 3, 1, 0], 4),
])
def test_descent_from_interior(L, base, nwalls):
    """The base point lies on no mirror: the tracing starts by descending to a vertex."""
    res = trace_chamber(L, base=base)
    assert len(res["walls"]) == nwalls
    assert certify_polytope(L, res["walls"])["certified"] is True


# Lattices of Allcock's list (the reduced forms of experiments/allcock.py) with their numbers of walls and cusps;
# the edges of the compact polygons have irrational ideal ends
ALLCOCK = [
    ("0.1", [[0, 1, 0], [1, 0, 0], [0, 0, -4]], 3, 1),
    ("2.1", [[4, 0, 0], [0, -2, 1], [0, 1, -2]], 3, 0),
    ("3.9", [[3, 0, 0], [0, -1, 0], [0, 0, -8]], 4, 1),
    ("12.3", [[-1, 0, 0], [0, 4, -2], [0, -2, -25]], 8, 2),
    ("40.1", [[2, 2, -1], [2, -4, 2], [-1, 2, -14]], 4, 0),
    ("104.11", [[2, 1, 60], [1, -2, 0], [60, 0, -120]], 16, 0),
    ("118.40", [[1, 0, 0], [0, -1155, 0], [0, 0, -1155]], 18, 0),
    ("300.2", [[2, -2, 1], [-2, -8, 4], [1, 4, -182]], 8, 0),
]


@pytest.mark.parametrize("name, gram, nwalls, ncusps", ALLCOCK, ids=[x[0] for x in ALLCOCK])
def test_allcock(name, gram, nwalls, ncusps):
    L = Lattice(3, gram)
    res = trace_chamber(L)
    # A polygon: as many vertices (finite and ideal) as walls and edges
    assert len(res["walls"]) == nwalls == res["vertices"] + res["cusps"] == res["edges"]
    assert res["cusps"] == ncusps
    assert certify_polytope(L, res["walls"])["certified"] is True


def test_structure():
    """Each edge has two ends, whose walls contain the walls of the edge; finite vertices have n - 1 walls."""
    L = I_lat(1, 9)
    tracer = ChamberTracer(L, base=[1] + [0] * 9, chamber=[100 - i ** 2 for i in range(10)])
    tracer.run()
    for edge, ends in tracer.edges.items():
        assert len(ends) == 2 and len(edge) == L.rank - 2
        assert all(edge <= tracer.vertices[e]["walls"] for e in ends)
    for v in tracer.vertices.values():
        assert v["ideal"] == (L.square(v["vector"]) == 0)
        assert all(L.product(v["vector"], tracer.walls[i]) == 0 for i in v["walls"])
        if not v["ideal"]:
            assert len(v["walls"]) == L.rank - 1


def test_check_detects_missing_edges():
    """The final check fails if an edge at a vertex is not marked, or if the edges do not pair up."""
    tracer = ChamberTracer(I_lat(1, 5), base=[1] + [0] * 5)
    tracer.run()
    tracer._check()
    done = tracer._done[0]
    tracer._done[0] = done & (done - 1)
    with pytest.raises(RuntimeError):
        tracer._check()
    tracer._done[0] = done
    tracer._parity ^= 1
    with pytest.raises(RuntimeError):
        tracer._check()


def test_max_vertices():
    """More than max_vertices vertices: a partial result with the reason, not an error."""
    L, base = I_lat(1, 9), [1] + [0] * 9
    full = trace_chamber(L, base=base)
    assert full["complete"] is True and full["stopped"] is None
    res = trace_chamber(L, base=base, max_vertices=2)
    assert res["complete"] is False and res["stopped"] == "max_vertices" and res["edges"] is None
    assert 2 < res["vertices"] + res["cusps"] <= 4 and keys(res["walls"]) <= keys(full["walls"])
    # As many vertices as allowed: a complete run
    res = trace_chamber(L, base=base, max_vertices=full["vertices"] + full["cusps"])
    assert res["complete"] is True and res["edges"] == full["edges"]


@pytest.mark.parametrize("threads", [1, 3])
def test_max_seconds(threads):
    """The time limit stops the run with a partial result."""
    L = I_lat(1, 14)
    res = trace_chamber(L, base=[1] + [0] * 14, threads=threads, max_seconds=0)
    assert res["complete"] is False and res["stopped"] == "max_seconds" and res["edges"] is None
    assert res["vertices"] + res["cusps"] >= 1 and res["seconds"] < 20
    res = trace_chamber(I_lat(1, 5), base=[1] + [0] * 5, threads=threads, max_seconds=600)
    assert res["complete"] is True and res["stopped"] is None


def test_worker_pool():
    """The pool of ChamberTracer: results and exceptions through the futures, more tasks than workers; closing it
    kills the workers at once, and a dead worker is an error."""
    import multiprocessing
    import time
    from lattice.vinberg import trace
    L = I_lat(1, 4)
    gram = [[int(x) for x in row] for row in L.A.tolist()]
    part = trace_chamber(L, base=[1, 0, 0, 0, 0], max_vertices=2)["tracer"]
    tasks = []
    for vid in range(len(part._keys)):
        for j, E in part._local_edges(vid):
            D = part._drops[vid][j] if part._ideal[vid] else 1 << j
            tasks.append((part._vector(vid), [part.wall_keys[i] for i in trace._bits(E)],
                          [part.wall_keys[i] for i in trace._bits(D)], list(part.wall_keys)))
    tasks = tasks * 5
    inline = trace._InlineExecutor(gram, None)
    expected = [inline.submit(trace._run_task, "edge", args).result() for args in tasks]
    pool = trace._WorkerPool(2, gram, None)
    try:
        futures = [pool.submit(trace._run_task, "edge", args) for args in tasks]
        bad = pool.submit(trace._run_task, "edge", ("not a task",))
        while not all(f.done() for f in futures + [bad]):
            pool.wait()
        assert [f.result() for f in futures] == expected
        with pytest.raises(Exception):
            bad.result()
        with pytest.raises(ValueError):
            pool.submit(len, "edge", tasks[0])
        # A worker which dies: an error, not a wait for ever
        pool._workers[0][0].kill()
        pool._workers[0][0].join()
        with pytest.raises(RuntimeError, match="has died"):
            for _ in range(10):
                pool.submit(trace._run_task, "edge", tasks[0])
                pool.wait(1)
    finally:
        start = time.perf_counter()
        pool.shutdown()
        pool.shutdown()
    assert time.perf_counter() - start < 5 and not multiprocessing.active_children()


def test_stop_does_not_wait_for_the_workers(monkeypatch):
    """With threads > 1 the time limit acts while the workers are busy: they are killed, not waited for."""
    import multiprocessing
    import time
    from lattice.vinberg import trace
    if multiprocessing.get_start_method() != "fork":
        pytest.skip("the slow task is passed to the workers by fork")
    task_edge = trace._task_edge

    def slow(*args, **kwargs):
        time.sleep(60)
        return task_edge(*args, **kwargs)

    monkeypatch.setattr(trace, "_task_edge", slow)
    start = time.perf_counter()
    res = trace_chamber(I_lat(1, 6), base=[1] + [0] * 6, threads=3, max_seconds=0.5)
    assert res["stopped"] == "max_seconds" and res["traced"] == 0 and time.perf_counter() - start < 10
    assert not multiprocessing.active_children()


def test_cusp_edges():
    """The edges at a cusp from the components of its diagram: the masks in the order of itertools.product."""
    from itertools import product
    from lattice.vinberg.trace import _CuspEdges
    comps = [[5, 0, 9], [2, 70], [3], [1, 4, 6, 8]]
    edges = _CuspEdges(comps)
    masks = [sum(1 << i for i in d) for d in product(*comps)]
    assert len(edges) == 24 and list(edges) == masks and [edges[j] for j in range(24)] == masks
    assert [edges.position(D) for D in masks] == list(range(24))
    for D in (0, masks[0] | 1 << 9, masks[0] ^ 1 << 3, masks[0] | 1 << 7, (masks[0] ^ 1 << 3) | 1 << 7):
        assert edges.position(D) is None
    with pytest.raises(IndexError):
        edges[24]
    # In a traversal with cusps: the same chamber in Python and in C++, and all the edges at a cusp traced
    L = U_lat() + A_lat(2)(-1) + A_lat(2)(-1) + A_lat(2)(-1)
    res = [trace_chamber(L, cpp=cpp) for cpp in (True, False)]
    assert res[0]["cusps"] > 0 and all(r["complete"] for r in res)
    assert [res[0][k] for k in ("vertices", "cusps", "edges")] == [res[1][k] for k in ("vertices", "cusps", "edges")]
    tracer = res[0]["tracer"]
    cusp = next(vid for vid in range(len(tracer._keys)) if tracer._ideal[vid])
    assert tracer._done[cusp] == (1 << len(tracer._drops[cusp])) - 1


def test_stopped_by_callback_and_max_walls():
    L = U_lat() + A_lat(2)(-1) + A_lat(2)(-1) + A_lat(2)(-1)
    res = ChamberTracer(L).run(callback=lambda tracer: len(tracer.walls) >= 7, callback_interval=0)
    assert res["complete"] is False and res["stopped"] == "callback"
    assert trace_chamber(L, max_walls=8)["stopped"] == "max_walls"


def test_max_walls_counted_after_every_result():
    """The wall limit is checked after each result, so it is exceeded by the walls of one vertex at most (the
    results of a whole batch of workers were added before)."""
    L = U_lat() + A_lat(2)(-1) * 7   # not reflective... with cusps of 21 walls
    for threads in (1, 4):
        res = trace_chamber(L, threads=threads, max_walls=40)
        assert res["stopped"] == "max_walls" and 40 <= len(res["walls"]) < 40 + 21


def test_lazy_diagram():
    """The Gram matrix of the walls is only built when the diagram is used, and extended at the next use."""
    L = U_lat() + A_lat(2)(-1) + A_lat(2)(-1) + A_lat(2)(-1)
    tracer = ChamberTracer(L, max_walls=6)
    tracer.run()
    assert tracer._diagram is None
    k = len(tracer.walls)
    assert len(tracer.diagram) == k and tracer._diagram is not None
    tracer.max_walls = None
    full = trace_chamber(L)
    tracer._add_walls([w for w in full["walls"]])
    D = tracer.diagram
    assert len(D) == len(tracer.walls) == 10 and D.walls == tracer.wall_keys
    G = L.batch_prod(imat(tracer.walls), imat(tracer.walls))
    assert D.gram == [[int(G[i, j]) for j in range(10)] for i in range(10)]


def test_task_walls():
    """The known walls sent with an edge only predict its end: the same chamber for any bound on their number."""
    from lattice.vinberg.trace import _Predictors
    P = _Predictors(3)
    for S in (0b00111, 0b01110, 0b11001):
        P.add_vertex(S)
    walls = ["a", "b", "c", "d", "e"]
    assert _Predictors(None).select(walls, 0b00111, 0b00110) == walls
    assert _Predictors(5).select(walls, 0b00111, 0b00110) == walls
    # The walls of the vertex first, then the walls sharing a vertex with both walls of the edge, up to the bound
    assert P.adjacent == [0b11111, 0b01111, 0b01111, 0b11111, 0b11001]
    assert P.select(walls, 0b00111, 0b00110) == ["a", "b", "c"]
    P.limit = 4
    assert P.select(walls, 0b00111, 0b00110) == ["a", "b", "c", "d"]
    assert P.select(walls, 0b00111, 0) == ["a", "b", "c"]
    for L, base in [(I_lat(1, 9), [1] + [0] * 9), (U_lat() + A_lat(2)(-1) + A_lat(2)(-1) + A_lat(2)(-1), None),
                    (Lattice(4, [[7, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]]), None),
                    (U_lat(2) + A_lat(2)(-1), [2, 3, 1, 0])]:
        ref = trace_chamber(L, base=base, task_walls=None)
        for task_walls, cpp in [(0, True), (3, True), (3, False), (256, True)]:
            res = trace_chamber(L, base=base, task_walls=task_walls, cpp=cpp)
            assert keys(res["walls"]) == keys(ref["walls"])
            assert [res[k] for k in ("vertices", "cusps", "edges")] == [ref[k] for k in ("vertices", "cusps", "edges")]


def test_search_budget(monkeypatch):
    """A root search over its budget: SearchBudgetExceeded from the descent, a partial result from an edge."""
    from lattice import enumeration
    from lattice.vinberg import trace
    L = U_lat() + E_lat(8)(-1)
    old = enumeration.root_search_budget()
    try:
        enumeration.set_root_search_budget(100)   # the root system E_8 at the base point has 240 roots
        for kwargs in ({}, {"cpp": False}, {"threads": 2}):
            with pytest.raises(enumeration.SearchBudgetExceeded):
                trace_chamber(L, base=[1, 1] + [0] * 8, **kwargs)
    finally:
        enumeration.set_root_search_budget(old)
    assert trace_chamber(L, base=[1, 1] + [0] * 8)["complete"] is True
    calls = []
    task_edge = trace._task_edge

    def limited(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise enumeration.SearchBudgetExceeded("more than 100 vectors in a search")
        return task_edge(*args, **kwargs)

    monkeypatch.setattr(trace, "_task_edge", limited)
    res = trace_chamber(L, base=[1, 1] + [0] * 8)
    assert res["complete"] is False and res["stopped"] == "search_budget" and res["traced"] == 3


def test_progress(capsys):
    trace_chamber(I_lat(1, 4), base=[1, 0, 0, 0, 0], progress=True)
    assert "done: 5 walls, 4 vertices, 1 cusps, 10 edges" in capsys.readouterr().out


@pytest.mark.parametrize("L, base, chamber", [
    (I_lat(1, 10), [1] + [0] * 10, [121 - i ** 2 for i in range(11)]),
    (I_lat(1, 7), [9, 1, 2, 3, 0, 1, 4, 2], None),
    (Lattice(3, [[2, 1, 60], [1, -2, 0], [60, 0, -120]]), None, None),
])
def test_parallel(L, base, chamber):
    """Worker processes give the same chamber, vertices and edges as the main process alone."""
    serial = trace_chamber(L, base=base, chamber=chamber)
    parallel = trace_chamber(L, base=base, chamber=chamber, threads=3)
    assert keys(parallel["walls"]) == keys(serial["walls"])
    for key in ("vertices", "cusps", "edges"):
        assert parallel[key] == serial[key]
    s, p = serial["tracer"], parallel["tracer"]
    assert set(s.vertices) == set(p.vertices)
    assert {frozenset(e) for e in s.edges.values()} == {frozenset(e) for e in p.edges.values()}


def test_cpp_error_falls_back_to_python(monkeypatch):
    """A failed consistency check in C++ is recorded, and the edge is traced again in Python."""
    import lattice.vinberg.trace as trace
    if trace.edge_cpp is None:
        pytest.skip("no edge_cpp")
    calls = []

    class Failing:
        def __getattr__(self, name):
            return getattr(trace.edge_cpp_module, name)

        def trace_edge(self, *args):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("simulated failure")
            return trace.edge_cpp_module.trace_edge(*args)

    monkeypatch.setattr(trace, "edge_cpp_module", trace.edge_cpp, raising=False)
    monkeypatch.setattr(trace, "edge_cpp", Failing())
    L, base = I_lat(1, 7), [1] + [0] * 7
    res = trace_chamber(L, base=base)
    assert res["cpp_errors"] == 1 and res["tracer"].cpp_errors[0]["error"] == "simulated failure"
    monkeypatch.undo()
    ref = trace_chamber(L, base=base)
    assert keys(res["walls"]) == keys(ref["walls"]) and res["edges"] == ref["edges"]


def test_failed_task_input_saved(monkeypatch):
    """The input of a failed task is saved to a JSON file named in the error."""
    import json
    import os
    import re
    import lattice.vinberg.trace as trace

    def failing(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(trace, "_task_edge", failing)
    with pytest.raises(RuntimeError, match="simulated failure") as info:
        trace_chamber(I_lat(1, 4), base=[1, 0, 0, 0, 0])
    path = re.search(r"saved in (\S+\.json)", str(info.value)).group(1)
    with open(path) as f:
        saved = json.load(f)
    os.remove(path)
    assert saved["kind"] == "edge" and len(saved["args"][0]) == 5 and saved["gram"][0][0] == 1


@pytest.mark.parametrize("order", ["random", "dfs", "bfs"])
def test_orders(order):
    """The order of the queue changes when the walls are found, not the result; the random order is reproducible."""
    L, base, chamber = I_lat(1, 10), [1] + [0] * 10, [121 - i ** 2 for i in range(11)]
    ref = trace_chamber(L, base=base, chamber=chamber, order="dfs")
    res = trace_chamber(L, base=base, chamber=chamber, order=order)
    assert keys(res["walls"]) == keys(ref["walls"])
    assert (res["vertices"], res["cusps"], res["edges"]) == (ref["vertices"], ref["cusps"], ref["edges"])
    again = trace_chamber(L, base=base, chamber=chamber, order=order)
    assert [tuple(int(x) for x in w) for w in again["walls"]] == [tuple(int(x) for x in w) for w in res["walls"]]


def test_bad_order():
    with pytest.raises(ValueError):
        ChamberTracer(I_lat(1, 4), base=[1, 0, 0, 0, 0], order="lifo")


def test_max_walls(tmp_path, capsys):
    """The tracing stops once max_walls walls are found, with a partial result; the walls are saved."""
    L, base = U_lat() + A_lat(2)(-1) + A_lat(2)(-1) + A_lat(2)(-1), None
    full = trace_chamber(L)
    assert full["complete"] is True and len(full["walls"]) == 10
    path = str(tmp_path / "walls.json")
    res = trace_chamber(L, max_walls=8, walls_file=path, progress=True)
    assert res["complete"] is False and res["edges"] is None
    assert 8 <= len(res["walls"]) < 10 and res["traced"] < full["traced"]
    assert keys(res["walls"]) <= keys(full["walls"])
    from lattice.vinberg.trace import load_walls
    assert len(load_walls(path)["walls"]) == len(res["walls"])
    assert "stopped at" in capsys.readouterr().out
    # A bound at least the number of walls: a complete run
    res = trace_chamber(L, max_walls=10)
    assert len(res["walls"]) == 10
    assert trace_chamber(L, max_walls=11)["complete"] is True


def test_max_walls_then_orbits():
    """Stop at all the walls, then certify by orbits: the same chamber as the full traversal."""
    pytest.importorskip("pynauty")
    from lattice.vinberg.orbits import trace_chamber_by_orbits
    L = U_lat() + A_lat(2)(-1) + A_lat(2)(-1) + A_lat(2)(-1)
    full = trace_chamber(L)
    part = trace_chamber(L, max_walls=10)
    res = trace_chamber_by_orbits(L, part["walls"])
    assert (res["walls"], res["vertices"], res["cusps"], res["edges"]) == (10, full["vertices"], full["cusps"], full["edges"])


def _irrational_edges(L, tracer):
    """The edges (v, u, end) of a traced chamber from a finite vertex whose line has irrational ideal ends."""
    import math
    from lattice.vinberg.trace import finite_vertex_edges
    ends = {}
    for E, (e1, e2) in tracer.edges.items():
        ends.setdefault(e1, {})[E] = e2
        ends.setdefault(e2, {})[E] = e1
    for vk, vert in tracer.vertices.items():
        if vert["ideal"]:
            continue
        S = sorted(vert["walls"])
        for j, u in finite_vertex_edges(L, vert["vector"], [tracer.walls[i] for i in S])[1]:
            p, c, q = L.square(vert["vector"]), L.product(vert["vector"], u), L.square(u)
            if math.isqrt(c * c - p * q) ** 2 != c * c - p * q:
                yield vert["vector"], u, ends[vk][frozenset(S[i] for i in range(len(S)) if i != j)]


@pytest.mark.parametrize("L, base", [
    (I_lat(1, 9), [1] + [0] * 9),
    (Lattice(3, [[2, 1, 60], [1, -2, 0], [60, 0, -120]]), None),  # Allcock 104.11, a compact polygon
])
def test_river_period(L, base):
    """The translation g of the line of an edge (a power of the fundamental automorphism of its binary lattice)
    extends to L by the identity on the orthogonal complement, and the edge ends at g(a) at the latest."""
    import flint as fl
    import numpy as np
    from lattice.vinberg.trace import _river
    tracer = trace_chamber(L, base=base)["tracer"]
    A = fl.fmpq_mat(fl.fmpz_mat(L.A.tolist()))
    checked = 0
    for v, u, w in _irrational_edges(L, tracer):
        R = _river(L, v, u)
        assert R["position"](imat(list(w))) <= R["period_end"]
        basis = [[int(x) for x in r] for r in R["basis"]]
        N = [[int(x) for x in r] for r in L.complement(basis)]
        image = (np.array(R["g"], dtype=object) @ np.array(basis, dtype=object)).tolist()
        M = fl.fmpq_mat(basis + N).inv() * fl.fmpq_mat([[int(x) for x in r] for r in image] + N)
        assert all(x.q == 1 for x in M.entries()) and M * A * M.transpose() == A
        checked += 1
    assert checked > 0


def test_infinite_geodesic(monkeypatch):
    """Without any mirror crossing the line, the walk along the river stops after one period of its stabilizer
    with InfiniteGeodesic (instead of a fixed number of steps)."""
    import lattice.vinberg.trace as trace
    L = I_lat(1, 9)
    tracer = trace_chamber(L, base=[1] + [0] * 9)["tracer"]
    v, u, _ = next(_irrational_edges(L, tracer))
    monkeypatch.setattr(trace, "edge_crossing_roots", lambda *args, **kwargs: [])
    with pytest.raises(trace.InfiniteGeodesic) as info:
        trace.trace_ray(L, v, u, [], use_cpp=False)
    e = info.value
    assert e.k >= 1 and len(e.g) == 2 and "infinite volume" in str(e)
