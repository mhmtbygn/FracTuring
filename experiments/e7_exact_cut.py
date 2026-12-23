"""Exact test of the cut theorem: the mutual information between past and future is enumerated for random small machines.

A machine has nq control states and one track. In a step it either reads the scanned cell and writes a bit, or passes, and moves by -1, 0 or 1; the
action depends on the state and on the input bit of the step, the written bit and the next state also on the bit read. All input bits are fair. The
past has T1 steps and the future T2 steps. Every past record and every future record is enumerated with its exact probability. The
record of a step holds the state in which it is made, the input bit, the bit read (2 if the cell is passed), the bit written, the move and the next state."""
import sys, pathlib, itertools; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
from fracturing import theory as th
def machine(g, nq): return dict(access=g.random((nq, 2)) < .85, move=g.integers(-1, 2, (nq, 2, 2)), write=g.integers(0, 2, (nq, 2, 2)), nxt=g.integers(0, nq, (nq, 2, 2)))
def turning(n):                                                          # writes n input bits to the right, then reads them back
    q = 2 * n; a = np.ones((q, 2), bool); mv = np.zeros((q, 2, 2), int); wr = np.zeros((q, 2, 2), int); nx = np.zeros((q, 2, 2), int)
    for s in range(q): mv[s] = 1 if s < n - 1 else 0 if s == n - 1 else -1; nx[s] = min(s + 1, q - 1); wr[s, 0], wr[s, 1] = 0, (1 if s < n else 0)
    return dict(access=a, move=mv, write=wr, nxt=nx)
def grow(M, beta, start, T, t0):
    """All records of T steps from a list of (record, probability, state, position, cells); cells maps a position to (bit, time)."""
    L = start
    for t in range(t0 + 1, t0 + T + 1):
        N = []
        for rec, p, q, x, c in L:
            for u in (0, 1):
                if not M["access"][q, u]: n_, m_ = int(M["nxt"][q, u, 0]), int(M["move"][q, u, 0]); N.append((rec + ((q, u, 2, 2, m_, n_),), p / 2, n_, x + m_, c)); continue
                k = 0. if x not in c else float(th.rho(t - c[x][1], beta)); w = c[x][0] if x in c else 0
                for b in (0, 1):
                    pr = .5 * (1 + (k if b == w else -k))
                    if pr <= 0: continue
                    w_, m_, n_ = int(M["write"][q, u, b]), int(M["move"][q, u, b]), int(M["nxt"][q, u, b]); d = dict(c); d[x] = (w_, t); N.append((rec + ((q, u, b, w_, m_, n_),), p / 2 * pr, n_, x + m_, d))
        L = N
    return L
def information(M, beta, T1, T2):
    P = grow(M, beta, [((), 1., 0, 0, {})], T1, 0); G = {}; tot = {}; I = 0.
    for rec, p, q, x, c in P: key = (q, tuple(sorted((a - x, b, s) for a, (b, s) in c.items()))); G[key] = G.get(key, 0.) + p
    D = {}
    for key, p in G.items():
        f = {}
        for r in grow(M, beta, [((), 1., key[0], 0, {a: (b, s) for a, b, s in key[1]})], T2, T1): f[r[0]] = f.get(r[0], 0.) + r[1]
        D[key] = f
        for r, v in f.items(): tot[r] = tot.get(r, 0.) + p * v
    for key, p in G.items(): I += p * sum(v * np.log2(v / tot[r]) for r, v in D[key].items() if v > 0)
    return I, max(len(k[1]) for k in G)
def capacity_bound(states, beta, n): return np.log2(states) + float(th.cell_capacity(th.rho(1 + 2. * np.arange(n), beta)).sum())
def one(a):
    i, beta = a; g = np.random.default_rng([7, i, int(100 * beta)]); nq = int(g.integers(1, 5)); I, n = information(machine(g, nq), beta, 4, 4); return dict(kind="random", alpha=round(1 - beta, 3), states=nq, cells=n, information=I, bound=np.log2(nq) + th.cut_bound(beta, n) if n else np.log2(nq))
if __name__ == "__main__":
    with Pool(2) as pool: rows = pool.map(one, [(i, b) for b in (.1, .25, .5, .6) for i in range(2500)], chunksize=20)
    for b in (.1, .25, .5, .6):
        for n in (2, 3, 4): I, m = information(turning(n), b, n, n); rows.append(dict(kind="turning", alpha=round(1 - b, 3), states=1, cells=n, information=I, bound=th.cut_bound(b, n)))
    d = pd.DataFrame(rows); d["ratio"] = d.information / d.bound.clip(lower=1e-12); d["bound_capacity"] = [capacity_bound(s, 1 - a, n) for s, a, n in zip(d.states, d.alpha, d.cells)]; d["ratio_capacity"] = d.information / d.bound_capacity.clip(lower=1e-12); d.to_csv(R / "results/e7_exact_cut.csv", index=False); print(d.groupby(["kind", "alpha"]).ratio.describe()[["count", "50%", "max"]]); print("violations", int((d.information > d.bound + 1e-9).sum()))
