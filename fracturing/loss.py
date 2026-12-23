"""Three ways in which a cell can lose its bit, with the same retention rho(h) = (1 + h)^(-beta).

silent    a lost bit is replaced by a fair coin and the reader does not notice (the reference model)
erasure   the reader sees that the bit is lost (symbol 2); a cell that was never written also reads as lost
onesided  a one decays to zero and a zero stays zero; a cell that was never written reads as zero
"""
import math, numpy as np
from scipy.special import zeta, bdtrc
from scipy.signal import fftconvolve
from scipy.stats import norm
from .theory import rho, cell_capacity
KINDS = ("silent", "erasure", "onesided")
def read_law(kind, x, k):
    """Law of the symbol that is read from a cell with last written bit x (None if never written) that is kept with probability k."""
    if kind == "silent": return {0: .5, 1: .5} if x is None else {x: .5 * (1 + k), 1 - x: .5 * (1 - k)}
    if kind == "erasure": return {2: 1.} if x is None else {x: k, 2: 1 - k}
    return {1: k, 0: 1 - k} if x == 1 else {0: 1.}
def z_capacity(k):
    """Capacity in bits of a cell in which a one survives with probability k and a zero always survives."""
    k = np.asarray(k, float); p = 1 - k
    with np.errstate(divide="ignore", invalid="ignore"): return np.where(k >= 1, 1., np.log2(1 + k * np.exp(p / np.where(k > 0, k, 1) * np.log(np.where(p > 0, p, 1)))))
def ternary_capacity(k):
    """Capacity of a binary erasure cell in which "never written" serves as a third symbol; it exceeds k and is at most k log2(3)."""
    k = np.asarray(k, float); p = 1 - k
    with np.errstate(divide="ignore", invalid="ignore"): return np.where(k >= 1, math.log2(3), np.log2(1 + 2 * k * np.exp(p / np.where(k > 0, k, 1) * np.log(np.where(p > 0, p, 1)))))
def nearest_bound(kind, beta, N, capacity=False):
    """Tape term of the message for N accessed cells: the N cells nearest to the head, at the distances 0, 1, 1, 2, 2, ..., each read at the least age max(2d, 1).
    One cell counts rho^2 (silent), rho log2(3) (erasure) or rho (one-sided), or with capacity=True the capacity of its channel."""
    f = {"silent": lambda k: cell_capacity(k) if capacity else k * k, "erasure": lambda k: ternary_capacity(k) if capacity else k * math.log2(3), "onesided": lambda k: z_capacity(k) if capacity else k}[kind]
    N = int(N); full, half = (N - 1) // 2, (N - 1) % 2; m = min(full, 10 ** 6); v = float(f(rho(1, beta))) + 2 * float(f(rho(2. * np.arange(1, m + 1), beta)).sum()) + (float(f(rho(2. * (full + 1), beta))) if half else 0.)
    if full > m: y = np.linspace(math.log(m + .5), math.log(full + .5), 20001); g = f(rho(2 * np.exp(y), beta)) * np.exp(y) if not capacity or kind != "silent" else None; v += 2 * float(np.trapezoid(rho(2 * np.exp(y), beta) ** 2 / (2 * math.log(2)) * np.exp(y) if g is None else g, y))
    return v
def tape_bound(kind, beta, N, capacity=False):
    """Tape term of the message for a head that has visited at most N cells in any run (passed or accessed, the cell under the head at the cut included). For silent loss a cell that was not accessed carries nothing, so the N nearest cells are
    counted (N may then be the number of accessed cells). When the loss leaves a trace, a cell that was passed or never reached also tells the reader something,
    and the visited cells may lie on either side, so all 2N-1 cells at distances below N are counted."""
    return nearest_bound(kind, beta, N if kind == "silent" else 2 * N - 1, capacity)
def one_mark_information(beta, M):
    """One-sided loss: a single one is written in one of M cells, chosen at random, and the head then turns back. Bits about the place that are read."""
    k = rho(1 + 2. * np.arange(M), beta); p = np.append(k / M, 1 - k.mean()); return float(-(p * np.log2(p)).sum() + ((k * np.log2(k) + (1 - k) * np.log2(1 - k))).mean())
def message_bound(kind, beta, n):
    """Bits about the past carried by the one-symbol-per-cell message: rho(1) + 2 sum_{d<=n} rho(2d) with squares for silent loss and the factor log2(3) for erasures.
    The infinite sums use the Hurwitz zeta function: sum_{d>=1} (1+2d)^(-s) = 2^(-s) zeta(s, 3/2)."""
    s = 2 * beta if kind == "silent" else beta; f = math.log2(3) if kind == "erasure" else 1.
    if n is None: return f * (2. ** -s + 2 * 2. ** -s * zeta(s, 1.5)) if s > 1 else math.inf
    return f * (2. ** -s + 2 * odd_power_sum(s, n))
def odd_power_sum(s, n):
    """sum_{d=1..n} (1+2d)^(-s), summed directly up to 1e6 and by the midpoint rule above."""
    n = int(n); m = min(n, 10 ** 6); v = float(((1. + 2 * np.arange(1, m + 1)) ** -s).sum())
    if n > m: a, b = 2. * m + 2, 2. * n + 2; v += .5 * math.log(b / a) if abs(s - 1) < 1e-12 else .5 * (b ** (1 - s) - a ** (1 - s)) / (1 - s)
    return v
def message_bound_capacity(beta, n=None):
    """As message_bound for silent loss, with the capacity C(rho) of each cell in place of rho^2. C(u) = sum_j u^(2j) / (2j (2j-1) ln 2)."""
    c0 = float(cell_capacity(rho(1, beta)))
    if n is None:
        if beta <= .5: return math.inf
        j = np.arange(1, 400); return c0 + 2 * float((2. ** (-2 * j * beta) * zeta(2 * j * beta, 1.5) / (2 * j * (2 * j - 1) * math.log(2))).sum())
    m = min(int(n), 10 ** 6); v = float(cell_capacity(rho(2. * np.arange(1, m + 1), beta)).sum())
    return c0 + 2 * (v + (odd_power_sum(2 * beta, n) - odd_power_sum(2 * beta, m)) / (2 * math.log(2)))
def cut_sum(kind, beta, n):
    """Pairing sum over ages 1, 3, 5, ...: rho^2 for silent loss, rho for loss that leaves a trace."""
    s = 2 * beta if kind == "silent" else beta; return 2. ** -s + odd_shift_sum(s, n)
def odd_shift_sum(s, n):
    n = int(n); m = min(n, 10 ** 6); v = float(((2. + 2 * np.arange(1, m)) ** -s).sum())
    if n > m: a, b = 2. * m + 1, 2. * n + 1; v += .5 * math.log(b / a) if abs(s - 1) < 1e-12 else .5 * (b ** (1 - s) - a ** (1 - s)) / (1 - s)
    return v
def copies_needed(kind, beta, S, L, cap=1e300):
    """Smallest r of the sweeping design: r >= 2L (1+6Sr)^(2 beta) for silent loss, r >= L (1+6Sr)^beta for the other two. None if there is no solution."""
    f = (lambda r: 2 * L * (1 + 6 * S * r) ** (2 * beta)) if kind == "silent" else (lambda r: L * (1 + 6 * S * r) ** beta)
    if kind == "silent" and beta >= .5: return None if 2 * L * 6 * S >= 1 else 1.
    r = 1.
    for _ in range(10 ** 6):
        q = f(r)
        if q <= r * (1 + 1e-13): return math.ceil(r) if r < 1e15 else r
        r = q
        if r > cap: return None
    return None
def count_law(p):
    """Law of the number of successes among independent trials with probabilities p (exact, by pairwise convolution)."""
    L = [np.array([1 - x, x]) for x in np.atleast_1d(p)]
    while len(L) > 1: L = [np.clip(fftconvolve(L[i], L[i + 1]) if len(L[i]) > 60 else np.convolve(L[i], L[i + 1]), 0, None) if i + 1 < len(L) else L[i] for i in range(0, len(L), 2)]
    return L[0]
def block_error(kind, ages, beta):
    """Probability that one block is decoded wrongly, averaged over its bit, when its copies have the given ages (majority; any survivor, else a guess; OR)."""
    k = rho(ages, beta); r = len(k)
    if kind == "silent":
        assert r % 2; q = (1 + k) / 2
        if np.ptp(k) < 1e-12: return float(bdtrc(r // 2, r, (1 - k[0]) / 2))
        if r <= 60000: return float(count_law(1 - q)[r // 2 + 1:].sum())
        m, v = q.sum(), (q * (1 - q)).sum(); return float(norm.cdf((r / 2 - m) / math.sqrt(v)))
    return .5 * float(np.exp(np.log1p(-k).sum()))
def wilson(k, n, z=1.959963984540054): p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return max(0., c - h) if k else 0., min(1., c + h) if k < n else 1.
