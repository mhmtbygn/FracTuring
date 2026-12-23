"""The information bound for longer records and for machines that are built to come close to it.

random     500 machines with six past and six future steps and 100 machines with eight and eight, at each of four orders; the law of machines is that of e7
searched   machines that a local search has improved: one entry of the action table is changed at a time and kept if the information, divided by the bound,
           does not fall (six and six steps). The best machines are then enumerated with eight and eight and with ten and ten steps.
turning    a head that writes n bits and turns back, up to ten and ten steps; it attains the capacity sum
All values are exact enumerations. Past records with the same configuration at the cut are merged, and csrc/cut.c walks over all future records.
`visited` counts the nodes of that walk.
`adaptive` says whether the path of the head after the cut depends on the bits that it reads."""
import sys, pathlib, ctypes as C; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
from fracturing import theory as th
from fracturing._c import lib
from experiments.e7_exact_cut import machine, turning, capacity_bound
D = 12; ORDERS = (.9, .75, .5, .4)
def past(M, beta, T):
    """Law of (state, ((distance, bit, time since the last access), ...)) after T steps; equal configurations are merged after every step."""
    L = {(0, ()): 1.}; ro = [float(th.rho(h, beta)) for h in range(T + 2)]
    for _ in range(T):
        N = {}
        for (q, c), p in L.items():
            here = next(((b, a) for d, b, a in c if d == 0), None)
            for u in (0, 1):
                ok = M["access"][q, u]
                for b in (0, 1) if ok else (0,):
                    k = ro[here[1] + 1] if ok and here else 0.; pr = p / 2 * (.5 * (1 + (k if here and b == here[0] else -k)) if ok else 1.)
                    if pr <= 0: continue
                    m = int(M["move"][q, u, b]); e = [(d - m, w, a + 1) for d, w, a in c if not (ok and d == 0)]
                    if ok: e.append((-m, int(M["write"][q, u, b]), 0))
                    key = int(M["nxt"][q, u, b]), tuple(sorted(e)); N[key] = N.get(key, 0.) + pr
        L = N
    return L
def information(M, beta, T1, T2):
    """The record begins with the control state at the cut, so the groups below have no record in common and the information in the state is included."""
    G = past(M, beta, T1); f = lib("cut").cut; f.restype = C.c_double; I = 0.; lv = 0; P = lambda a, t: a.ctypes.data_as(C.POINTER(t)); A = [np.ascontiguousarray(np.asarray(M[k], np.int32)) for k in ("access", "move", "write", "nxt")]
    for q in sorted({k[0] for k in G}):
        J = {}                                                           # cells out of reach of the future are dropped, which merges more configurations
        for (s, c), p in G.items():
            if s == q: key = tuple(x for x in c if abs(x[0]) < T2); J[key] = J.get(key, 0.) + p
        p = np.array(list(J.values())); b = np.zeros((len(J), 2 * D + 1), np.int8); a = np.full((len(J), 2 * D + 1), -1, np.int16)
        for i, c in enumerate(J):
            for d, w, s in c: b[i, d + D] = w; a[i, d + D] = s
        n = C.c_int64(); I += f(q, len(p), P(p, C.c_double), P(b, C.c_int8), P(a, C.c_int16), T2, C.c_double(beta), *(P(x, C.c_int32) for x in A), C.byref(n)); lv += n.value
    return I, max(len(k[1]) for k in G), len(G), lv
def adaptive(M): return bool((M["access"] & ((M["move"][..., 0] != M["move"][..., 1]) | (M["nxt"][..., 0] != M["nxt"][..., 1]))).any())
def record(kind, M, nq, a, T, i, free=False):
    I, n, g, lv = information(M, 1 - a, T, T); b = capacity_bound(1 if free else nq, 1 - a, n); return dict(kind=kind, machine=i, alpha=a, states=nq, past=T, future=T, cells=n, configurations=g, visited=lv, adaptive=adaptive(M), information=I, bound_capacity=b, ratio_capacity=I / b if b > 0 else 0.)
def one(a): al, T, i = a; g = np.random.default_rng([23, T, i, round(100 * al)]); nq = int(g.integers(1, 5)); return record("random", machine(g, nq), nq, al, T, i)
def search(a):
    """Local search from a random machine with 6 + 6 steps, then the same machine with 8 + 8 and 10 + 10 steps."""
    al, i, tries = a; g = np.random.default_rng([230, i, round(100 * al)]); nq = 1 + i % 3; M = machine(g, nq); best = record("searched", M, nq, al, 6, i)
    for _ in range(tries):
        N = {k: v.copy() for k, v in M.items()}; q, u, b = int(g.integers(nq)), int(g.integers(2)), int(g.integers(2)); k = ("access", "move", "write", "nxt")[int(g.integers(4))]
        if k == "access": N[k][q, u] ^= True
        else: N[k][q, u, b] = {"move": g.integers(-1, 2), "write": g.integers(2), "nxt": g.integers(nq)}[k]
        r = record("searched", N, nq, al, 6, i)
        if r["ratio_capacity"] >= best["ratio_capacity"] and r["cells"] > 1: M, best = N, r
    return [best] + [record("searched", M, nq, al, T, i) for T in (8, 10)]
if __name__ == "__main__":
    with Pool(4) as pool:
        rows = pool.map(one, [(a, T, i) for T, n in ((8, 100), (6, 500)) for a in ORDERS for i in range(n)], chunksize=2); print("random done", flush=True)
        rows += [r for x in pool.imap_unordered(search, [(a, i, 250) for a in ORDERS for i in range(12)], chunksize=1) for r in x]
    rows += [record("turning", turning(n), 1, a, n, n, True) for a in ORDERS for n in (6, 8, 10)]
    d = pd.DataFrame(rows).sort_values(["kind", "past", "alpha", "machine"]); assert (d.information <= d.bound_capacity + 1e-9).all(); d.to_csv(R / "results/e23_deep_cut.csv", index=False)
    print(d.groupby(["kind", "past", "alpha"]).agg(n=("machine", "size"), median=("ratio_capacity", "median"), largest=("ratio_capacity", "max"), adaptive=("adaptive", "sum"), cells=("cells", "max"), visited=("visited", "sum")).to_string())
