"""Two parts of the theory that the other scripts do not run.

biased  the sweeping memory at order 0.9 when a lost bit is replaced by a biased coin, decoded with the threshold rule
halves  the machine with r copies of every mark: exact error, and step-by-step runs in which every read draws its loss at the age of the cell"""
import sys, pathlib, math, ctypes as C; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing._c import lib
from fracturing.theory import rho
from fracturing.loss import count_law, wilson
from experiments.sweeping import ages
def run_biased(nu, S, r, beta, sweeps, runs, seed):
    f = lib("biased").biased; f.restype = C.c_int64; w, t = (C.c_int64 * 2)(), (C.c_int64 * 2)(); n = f(C.c_double(nu), C.c_int64(S), C.c_int64(r), C.c_double(beta), C.c_int64(sweeps), C.c_int64(runs), C.c_uint64(seed), w, t); return n, list(w), list(t)
def predicted_biased(nu, S, r, beta, sweeps):
    """Exact probability that all decodings are right. A bit keeps its value until the first error, so the two values are treated separately for each block."""
    a = ages(S, r); lim = math.floor(nu * r + 1e-9); l = np.zeros((2, 2, S))
    for k in (0, 1):
        for s in range(S):
            u = rho(a[k, s], beta); l[k, 0, s] = count_law(nu * (1 - u))[lim + 1:].sum(); l[k, 1, s] = count_law(u + nu * (1 - u))[:lim + 1].sum()
    out = 1.
    for s in range(S): out *= .5 * sum(math.prod(1 - l[min(k, 1), b, S - 1 - s if k % 2 == 0 else s] for k in range(sweeps)) for b in (0, 1))
    return out
def exact_halves(kind, beta, n, m, r):
    """Probabilities of YES, NO and no answer. Step (x+n)r+j+1 writes copy j of cell x, the letters B take m steps, the end marker one, then 2r reads per cell: right tracks first."""
    x = np.arange(n - m, -n - 1, -1.); t0 = 2 * n * r + m + 1; k = np.arange(len(x))[:, None]; j = np.arange(r)[None, :]; w = (x[:, None] + n) * r + j + 1
    A = np.concatenate([t0 + 2 * r * k + j + 1 - w, t0 + 2 * r * k + r + j + 1 - w], 1); mark = np.concatenate([np.repeat(((x >= 0) & (x < n))[:, None], r, 1), np.repeat((x < 0)[:, None], r, 1)], 1)
    q = np.where(mark, rho(np.where(mark, A, 1.), beta), 0.); assert kind == "onesided"
    with np.errstate(divide="ignore"): b = np.exp(np.r_[0., np.cumsum(np.log1p(-q.ravel()))])
    h = (b[:-1] * q.ravel()).reshape(q.shape); return float(h[:, :r].sum()), float(h[:, r:].sum()), float(b[-1])
def simulate_halves(beta, n, m, r, g):
    """One run of the transition function with 2r tracks; the head writes the r copies of a mark in r steps and moves with the last one."""
    T, x, t = {}, -n, 0
    for sym in "L" * n + "R" * n:
        for j in range(r): t += 1; T[(sym, j, x)] = t
        x += 1
    t += m + 1; x -= m
    while x >= -n:
        for side, ans in (("R", "YES"), ("L", "NO")):
            for j in range(r):
                t += 1; w = T.get((side, j, x))
                if w is not None and g.random() < (1. + t - w) ** -beta: return ans
        x -= 1
    return "none"
if __name__ == "__main__":
    rows = []; S, sweeps, runs = 8, 100, 2000
    for i, (nu, r) in enumerate((nu, r) for nu, C_ in ((.7, (21, 41, 61, 81, 101, 121)), (.9, (41, 81, 121, 161, 201, 241))) for r in C_):
        n, w, t = run_biased(nu, S, r, .1, sweeps, runs, 200001 + 2 * i); lo, hi = wilson(runs - n, runs); rows.append(dict(chance_of_one=nu, alpha=.9, S=S, sweeps=sweeps, copies=r, runs=runs, failed=runs - n, failure=1 - n / runs, lo=lo, hi=hi, predicted=1 - predicted_biased(nu, S, r, .1, sweeps), wrong_zero=w[0], decodings_zero=t[0], wrong_one=w[1], decodings_one=t[1])); print(rows[-1], flush=True)
    d = pd.DataFrame(rows); d.to_csv(R / "results/e20_biased.csv", index=False); print("inside", ((d.predicted >= d.lo) & (d.predicted <= d.hi)).sum(), len(d)); rows = []
    W = lambda n: (("YES", 0), ("YES", n // 2), ("NO", 3 * n // 2), ("NO", 7 * n // 4))
    for a in (.4, .25):
        for r in (1, 2, 4, 8, 16):
            for n in (2, 16, 64, 256, 1024, 16384):
                for w, m in W(n): y, o, z = exact_halves("onesided", 1 - a, n, m, r); rows.append(dict(alpha=a, copies=r, n=n, word=w, m=m, error=o + z if w == "YES" else y + z, says_yes=y, says_no=o, no_answer=z))
    e = pd.DataFrame(rows); e.to_csv(R / "results/e20_halves_exact.csv", index=False); print(e.pivot_table(index=["alpha", "copies"], columns="n", values="error", aggfunc="max").to_string(), flush=True); E = e[e.n > 2].set_index(["alpha", "copies", "n", "m"]).error.sort_index(); rows = []
    for i, (a, r, n) in enumerate(((.4, 2, 64), (.4, 4, 64), (.4, 8, 64), (.25, 4, 64), (.25, 8, 64))):
        for w, m in W(n): g = np.random.default_rng([20, i, m]); X = [simulate_halves(1 - a, n, m, r, g) for _ in range(2000)]; k = sum(x != w for x in X); lo, hi = wilson(k, 2000); rows.append(dict(alpha=a, copies=r, n=n, word=w, m=m, runs=2000, wrong=k, opposite_answer=sum(x not in (w, "none") for x in X), error=k / 2000, lo=lo, hi=hi, exact=E[a, r, n, m]))
    h = pd.DataFrame(rows); h.to_csv(R / "results/e20_halves_runs.csv", index=False); print(h.to_string(), "inside", ((h.exact >= h.lo - 1e-9) & (h.exact <= h.hi)).sum(), len(h))
