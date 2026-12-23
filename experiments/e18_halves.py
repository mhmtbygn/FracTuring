"""The halves problem c^n a^n b^m with a finite control: YES if m <= n/2, NO if 3n/2 <= m <= 7n/4.

The machine writes a one on the left track for every c and on the right track for every a and moves to the right each time, moves to the left for every b without
an access, and after the end marker walks to the left and reads the right and then the left track of every cell. The first one that is seen gives the answer: right
track YES, left track NO. One copy of each mark is used. e18_exact.csv holds the exact probabilities of the three outcomes, e18_runs.csv step-by-step runs of the
transition function, in which every read draws the loss at the age of the cell. Under silent loss the same machine meets false ones. A silent machine that has left
the marks behind keeps reading fair coins and is followed until it answers."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing.theory import rho
from fracturing.loss import wilson
def exact(kind, beta, n, m):
    """Probabilities of YES, NO and no answer. Step i (from 1) writes cell i-1-n; the letters b take m steps and the end marker one step; then two reads per cell."""
    x = np.arange(n - m, -n - 1, -1); t0 = 2 * n + m + 1; k = np.arange(len(x)); w = x + n + 1.                  # w: step of writing, valid for x < n
    ages = [t0 + 1 + 2 * k - w, t0 + 2 + 2 * k - w]; mark = [(x >= 0) & (x < n), x < 0]; p = []
    for a, s in zip(ages, mark): r = np.where(s, rho(np.where(s, a, 1.), beta), 0.); p.append(r if kind == "onesided" else (1 + r) / 2)
    with np.errstate(divide="ignore"): q = np.stack(p, 1).ravel(); before = np.exp(np.r_[0., np.cumsum(np.log1p(-q))])
    h = before[:-1] * q; yes, no, none = h[::2].sum(), h[1::2].sum(), before[-1]
    if kind == "silent": yes, no, none = yes + none * 2 / 3, no + none / 3, 0.                                      # fair coins beyond the marks
    return float(yes), float(no), float(none)
def delta(state, sym, bit):
    """Transition function: track to access (None: no access), bit to write, move, next state. States: 'w' (input), 'R', 'L' (reading the right or the left track)."""
    if state == "w": return {"c": ("left", 1, 1, "w"), "a": ("right", 1, 1, "w"), "b": (None, None, -1, "w"), "$": (None, None, 0, "R")}[sym]
    if state == "R": return ("right", 0, 0, "YES" if bit else "L")
    return ("left", 0, -1, "NO" if bit else "R")
def simulate(kind, beta, n, m, g, rt):
    T = {"left": {}, "right": {}}; x, t, st = -n, 0, "w"; word = "c" * n + "a" * n + "b" * m + "$"; U = g.random(4 * n + 4 * m + 64).tolist(); u = 0
    while st not in ("YES", "NO"):
        sym = word[t] if t < len(word) else None; t += 1
        if st == "w": tr, wr, mv, st = delta(st, sym, 0); bit = None
        else:
            if kind == "onesided" and x < -n: return "none", t
            tr = "right" if st == "R" else "left"; c = T[tr].get(x); r = 0. if c is None else rt[t - c[1]]; v = 0 if c is None else c[0]
            if u >= len(U): U = g.random(4096).tolist(); u = 0
            bit = int(v == 1 and U[u] < r) if kind == "onesided" else (v if U[u] < .5 * (1 + r) else 1 - v); u += 1; tr, wr, mv, st = delta(st, sym, bit)
        if tr is not None: T[tr][x] = (wr, t)
        x += mv
    return st, t
if __name__ == "__main__":
    W = lambda n: (("YES", 0), ("YES", n // 2), ("NO", 3 * n // 2), ("NO", 7 * n // 4)); rows = []
    for kind, N_ in (("onesided", (64, 1024, 16384, 262144)), ("silent", (64, 1024, 16384, 262144))):
        for a in (.25, .4):
            for n in N_:
                for w, m in W(n): y, o, z = exact(kind, 1 - a, n, m); rows.append(dict(loss=kind, alpha=a, n=n, m=m, word=w, says_yes=y, says_no=o, no_answer=z, error=o + z if w == "YES" else y + z, opposite_answer=o if w == "YES" else y))
    d = pd.DataFrame(rows); d.to_csv(R / "results/e18_exact.csv", index=False); print(d.pivot_table(index=["loss", "alpha"], columns="n", values="error", aggfunc="max").to_string(), flush=True); E = d.set_index(["loss", "alpha", "n", "m"]).error; rows = []
    for kind, a, n, runs in (("onesided", .4, 64, 2000), ("onesided", .4, 1024, 1000), ("onesided", .25, 1024, 1000), ("silent", .4, 1024, 1000), ("silent", .25, 1024, 1000)):
        g = np.random.default_rng([18, n, int(100 * a), len(kind)]); rt = rho(np.arange(12 * n + 5000), 1 - a).tolist()
        for w, m in W(n):
            X = [simulate(kind, 1 - a, n, m, g, rt) for _ in range(runs)]; k = sum(x[0] != w for x in X); lo, hi = wilson(k, runs); rows.append(dict(loss=kind, alpha=a, n=n, m=m, word=w, runs=runs, wrong=k, no_answer=sum(x[0] == "none" for x in X), opposite_answer=sum(x[0] not in (w, "none") for x in X), error=k / runs, lo=lo, hi=hi, exact=E[kind, a, n, m], mean_steps=np.mean([x[1] for x in X]))); print({q: rows[-1][q] for q in ("loss", "alpha", "n", "word", "m", "error", "lo", "hi", "exact", "opposite_answer")}, flush=True)
    pd.DataFrame(rows).to_csv(R / "results/e18_runs.csv", index=False)
