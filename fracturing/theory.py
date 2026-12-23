"""Closed forms. Retention rho(h) = (1 + h)^(-beta), memory order alpha = 1 - beta."""
import numpy as np
from scipy.special import zeta
from scipy.stats import binom, norm
def rho(h, beta): return (1.0 + np.asarray(h, float)) ** (-beta)
def cell_capacity(r):
    """Bits carried by one binary cell read with bias r; never larger than r^2."""
    p = (1 - np.asarray(r, float)) / 2; p = np.clip(p, 1e-300, .5); return 1 + p * np.log2(p) + (1 - p) * np.log2(1 - p)
def cut_bound(beta, n=None):
    """Tape term of the cut theorem: sum_{i<n} rho(1+2i)^2; n=None gives 4^(-beta) zeta(2 beta)."""
    if n is None: return 4.0 ** -beta * zeta(2 * beta) if beta > .5 else np.inf
    n = int(n); m = min(n, 10 ** 6); s = float(np.sum((2.0 + 2 * np.arange(m)) ** (-2 * beta)))
    if n > m: a, b = 2.0 * m + 1, 2.0 * n + 1; s += .5 * np.log(b / a) if abs(beta - .5) < 1e-12 else .5 * (b ** (1 - 2 * beta) - a ** (1 - 2 * beta)) / (1 - 2 * beta)
    return s
def majority_error(r, p):
    """Probability that the majority of r copies (r odd), each kept with bias p, is wrong."""
    q = (1 + p) / 2; return float(binom.cdf((r - 1) // 2, r, q)) if r < 2e6 else float(norm.cdf(-(r * p / 2) / np.sqrt(r * q * (1 - q))))
def odd(x): x = int(np.ceil(x)); return x + 1 - x % 2
def sweep_bits(N, beta, sweeps=1000, eps=.01):
    """Largest number of bits kept by a head that sweeps N cells, with a revisit time of at most 6N."""
    ok = lambda S: (lambda r: r >= 1 and S * sweeps * majority_error(r, rho(6 * N, beta)) <= eps)(N // S - (1 - (N // S) % 2)); lo, hi = 0, N
    while hi - lo > 1:
        m = (lo + hi) // 2
        if ok(m): lo = m
        else: hi = m
    return lo
