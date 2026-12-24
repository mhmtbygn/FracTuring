"""From a biased silent loss to a loss that leaves a trace, at finite size (order 0.4).

A lost bit is replaced by a zero with probability p and by a one with probability 1 - p. For p < 1 the loss is silent and the tape carries a bounded amount;
at p = 1 it is the one-sided decay. e22_information.csv: `turning` is the information that a head carries which writes N independent bits and turns back
(the sum of the exact channel capacities at the ages 1, 3, 5, ..., which some machine attains) and `upper` is the information bound with the exact
divergence of one read in place of c_nu rho^2. e22_limits.csv: the limits for N -> infinity, and the age and number of cells at which the retention falls to 1 - p.
e22_copies.csv: exact error of one decoding in the sweeping memory with 4 blocks (best threshold on the count of ones, blocks that are not fresh)."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
from fracturing.theory import rho
from fracturing.loss import count_law, z_capacity
from experiments.sweeping import ages
A = .4; PROB = (.5, .7, .9, .95, .99, .999, 1.)
def kl(a, b):
    with np.errstate(divide="ignore", invalid="ignore"): f = lambda x, y: np.where(x > 0, x * np.log2(np.where(x > 0, x, 1) / y), 0.); return f(a, b) + f(1 - a, 1 - b)
def capacity(u, nu):
    """Capacity of the channel that keeps a bit with probability u and otherwise draws a one with probability nu. Golden-section search over the input law."""
    u = np.asarray(u, float)
    if nu == 0: return z_capacity(u)
    one, zero = u + (1 - u) * nu, (1 - u) * nu; I = lambda q: (lambda m: q * kl(one, m) + (1 - q) * kl(zero, m))(q * one + (1 - q) * zero); g = (math.sqrt(5) - 1) / 2; a, b = np.zeros_like(u), np.ones_like(u)
    for _ in range(60): c, d = b - g * (b - a), a + g * (b - a); w = I(c) > I(d); a, b = np.where(w, a, c), np.where(w, d, b)
    v = I((a + b) / 2); s = u * u / (8 * math.log(2) * nu * (1 - nu)); return np.where(u < 1e-4 * nu, s, v)          # the quadratic term alone when u is tiny
def divergence(u, nu): return np.where(u < 1e-4 * nu, u * u * (1 - nu) / (2 * math.log(2) * nu), kl(u + (1 - u) * nu, np.full_like(u, nu)))          # the rare symbol was written
def curve(f, n):
    """Cumulative sum of f(rho(1+2i)) at the points n: term by term up to 1e5, then by the trapezoidal rule in ln x."""
    m = 10 ** 5; c = np.cumsum(f(rho(1 + 2. * np.arange(m), 1 - A))); y = np.linspace(math.log(m), math.log(n[-1]) + 1e-9, 40001); v = f(rho(2 * np.exp(y), 1 - A)) * np.exp(y); t = np.r_[0., np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(y))]
    return np.where(n <= m, c[np.minimum(n, m).astype(int) - 1], c[-1] + np.interp(np.log(np.maximum(n, m)), y, t))
def block(a):
    p, r = a; g = ages(4, r)[1]; e = []
    for s in (1, 2, 3):                                                   # the first block after a turn is fresh
        u = rho(g[s], 1 - A); one, zero = count_law(u + (1 - u) * (1 - p)), count_law((1 - u) * (1 - p)); e.append(.5 * float(np.minimum(1., np.min(np.cumsum(one) + np.r_[np.cumsum(zero[::-1])[::-1][1:], 0.]))))
    return dict(p=p, copies=r, error=float(np.mean(e)))
if __name__ == "__main__":
    n = np.unique(np.round(np.logspace(0, 12, 97))); rows, lim = [], []
    for p in PROB:
        t = curve(lambda u: capacity(u, 1 - p), n); up = curve(lambda u: divergence(np.asarray(u), 1 - p), n) if p < 1 else curve(lambda u: u, n); rows += [dict(p=p, cells=x, turning=a, upper=b) for x, a, b in zip(n, t, up)]
        if p < 1:
            big = np.array([1e40]); h = (1 - p) ** (-1 / (1 - A)) - 1; k = 1 / (2 * math.log(2)); lim.append(dict(p=p, c_nu=(1 / (1 - p) - 1) / math.log(2), turning_limit=float(curve(lambda u: capacity(u, 1 - p), big)[0]), upper_limit=float(curve(lambda u: divergence(u, 1 - p), big)[0]), age_where_retention_equals_1_minus_p=h, cells_at_that_age=h / 2))
            L = lim[-1]["turning_limit"]; lim[-1]["cells_for_half_of_the_limit"] = float(np.exp(np.interp(L / 2, t, np.log(n))))
    pd.DataFrame(rows).to_csv(R / "results/e22_information.csv", index=False); d = pd.DataFrame(lim); d.to_csv(R / "results/e22_limits.csv", index=False); print(d.to_string(), flush=True)
    C_ = sorted({*range(1, 101), *(int(x) for x in np.round(np.logspace(1, 5, 33)))})          # every number up to 100, then eight per decade
    with Pool(4) as pool: e = pd.DataFrame(pool.map(block, [(p, r) for r in C_[::-1] for p in PROB], chunksize=1))
    e = e.sort_values(["p", "copies"]); e.to_csv(R / "results/e22_copies.csv", index=False); print(e.pivot_table(index="copies", columns="p", values="error").iloc[::4].to_string()); print(e.loc[e.groupby("p").error.idxmin()].to_string())
