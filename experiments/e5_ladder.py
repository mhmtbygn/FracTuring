"""A cell built from exponential stores with doubling lifetimes.

The retention (1+h)^(-beta) is an exact mixture of exponentials: it is the mean of exp(-x h) over a gamma law of the rate x with shape beta and rate 1. Two
finite mixtures of 61 stores are compared with it.
gamma weights   rates x_j = 2^(5-j), weights proportional to x_j^beta exp(-x_j) (the gamma density on a logarithmic grid); the rest of the mass goes to the
                longest store, so that the weights sum to one. `largest_error_percent` is the largest relative error against (1+h)^(-beta) for ages 0 to 1e6.
power weights   lifetimes 2^j, weights proportional to 2^(-j beta). Only the slope of the law is reproduced:
                `half_spread_percent` measures how constant the ratio to h^(-beta) is for ages 10 to 1e6, and the error against (1+h)^(-beta) itself is large."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from scipy.special import gamma, gammainc
def gamma_mixture(b, n=61, top=5):
    x = 2. ** (top - np.arange(n)); w = np.log(2) * x ** b * np.exp(-x) / gamma(b); w[-1] += gammainc(b, x[-1] / 2 ** .5); return x, w / w.sum()
def power_mixture(b, n=61): J = np.arange(n); w = 2. ** (-J * b); return 2. ** -J, w / w.sum()
def keep(x, w, h): return (w[:, None] * np.exp(-np.outer(x, h))).sum(0)
if __name__ == "__main__":
    rows = []; h0 = np.r_[0., np.logspace(-1, 6, 7001)]; h = np.logspace(1, 6, 5001)
    for b in (.05, .1, .25, .4, .5, .6):
        for nm, f in (("gamma", gamma_mixture), ("power", power_mixture)):
            x, w = f(b); q = keep(x, w, h) * h ** b; g = h0 if nm == "gamma" else h; e = np.abs(keep(x, w, g) * (1 + g) ** b - 1)
            rows.append(dict(alpha=round(1 - b, 3), weights=nm, stores=len(x), youngest_age=g[0], oldest_age=g[-1], fitted_exponent=np.polyfit(np.log(h), np.log(q * h ** -b), 1)[0], half_spread_percent=100 * (q.max() / q.min() - 1) / 2, largest_error_percent=100 * e.max(), age_of_largest_error=g[e.argmax()]))
    d = pd.DataFrame(rows); d.to_csv(R / "results/e5_ladder.csv", index=False); print(d.to_string())
