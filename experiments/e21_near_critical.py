"""How fast the critical order shows at finite size: the sum of squared retentions for orders between 0.45 and 0.55.

B_N = sum_{i<N} (2+2i)^(-2 beta) = 4^(-beta) H(N, 2 beta) with the generalized harmonic number H, evaluated by direct summation up to 1e6 and by the
Euler-Maclaurin formula beyond, in terms of ln N, so that N may be far larger than any computer tape. e21_curves.csv holds B_N and B_N / ln N;
e21_resolution.csv holds, for each order, the limit of B_N, the number of cells at which B_N differs from the value at order 1/2 by a factor of
two, and the copies and cells of the sweeping design for 16 bits with L = 20 (fair silent loss)."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from scipy.optimize import brentq
from fracturing import theory as th
ORDERS = (.45, .48, .49, .5, .51, .52, .55); M = 10 ** 6
HEAD = {a: np.cumsum(np.arange(1., M + 1) ** (-2 * (1 - a))) for a in ORDERS}
def bound(a, y):
    """B_N for ln N = y."""
    s = 2 * (1 - a); f = 4. ** (a - 1)
    if y <= math.log(M): return f * float(HEAD[a][max(int(round(math.exp(y))), 1) - 1])
    m = math.log(M); e = lambda v: math.exp((1 - s) * v) if abs(1 - s) > 1e-12 else 0.
    tail = y - m if abs(1 - s) < 1e-12 else (e(y) - e(m)) / (1 - s); return f * (float(HEAD[a][-1]) + tail + .5 * (math.exp(-s * y) - math.exp(-s * m)))
def size(a, factor):
    """log10 of the number of cells at which the sum at order a and the sum at order 1/2 differ by the given factor."""
    g = lambda y: bound(max(a, .5), y) / bound(min(a, .5), y) - factor; return brentq(g, math.log(4), 1000) / math.log(10)
if __name__ == "__main__":
    rows = []
    for a in ORDERS:
        for x in np.arange(1, 30.01, .25): y = round(10 ** x) if x < 6 else None; y = math.log(y) if y else x * math.log(10); b = bound(a, y); rows.append(dict(alpha=a, log10_cells=x, bound=b, bound_over_log=b / y, local_exponent=(math.log(bound(a, y + .5)) - math.log(bound(a, y - .5)))))
        assert abs(bound(a, math.log(1e12)) / th.cut_bound(1 - a, 10 ** 12) - 1) < 1e-6
    pd.DataFrame(rows).to_csv(R / "results/e21_curves.csv", index=False); rows = []
    for a in ORDERS:
        r = dict(alpha=a, limit=th.cut_bound(1 - a) if a < .5 else math.inf, bound_1e6=bound(a, math.log(1e6)), bound_1e12=bound(a, math.log(1e12)), log10_cells_factor_2=size(a, 2.) if a != .5 else np.nan)
        r["log10_cells_design"] = math.log10(2 * 7 ** (2 * (1 - a)) * 16 * 20) / (2 * a - 1) if a > .5 else np.nan; rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(R / "results/e21_resolution.csv", index=False); print(d.to_string())
