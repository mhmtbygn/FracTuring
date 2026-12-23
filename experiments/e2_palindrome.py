"""A palindrome program on one forgetting tape. Every logical step is one sweep; each bit has r copies and is read by majority. The number of kept
copies is drawn from its binomial law (normal approximation above 1e9 copies), with the largest revisit time 6N for every cell."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from scipy.stats import binomtest
from fracturing.theory import rho
from fracturing.programs import PAL
def decide(w, r, b, g):
    n = len(w); C = np.array([0] + list(w) + [0]); L = n + 2; p = float(rho(6 * 2.0 * L * r, b)); B = np.array([C & 1, C >> 1]); q, pos = "A", 1
    for _ in range(5000):
        ok = g.binomial(int(r), (1 + p) / 2, B.shape) * 2 > r if r <= 1e9 else g.standard_normal(B.shape) < p * np.sqrt(r) / np.sqrt(1 - p * p)
        B = np.where(ok, B, 1 - B); s = int(B[0, pos] + 2 * B[1, pos])
        if (q, s) not in PAL: return None
        a, d, q = PAL[q, s]; B[:, pos] = a & 1, a >> 1; pos += d
        if q in ("Y", "N"): return q == "Y"
        if not 0 <= pos < L: return None
if __name__ == "__main__":
    n, M, rows = 12, 400, []
    for b in (.1, .25, .4, .5, .6):
        g = np.random.default_rng([2, int(100 * b)])
        for k in range(2, 20):
            r = 10 ** k + 1 if k <= 9 else 10.0 ** k; c = 0
            for i in range(M):
                w = g.integers(1, 3, n)
                if i % 2 == 0: w[n // 2:] = w[:n // 2][::-1]
                c += decide(w, r, b, g) == bool((w == w[::-1]).all())
            ci = binomtest(c, M).proportion_ci(); rows.append(dict(alpha=round(1 - b, 3), copies=float(r), runs=M, correct=c / M, lo=ci.low, hi=ci.high))
        print(b, [x["correct"] for x in rows[-18:]], flush=True)
    pd.DataFrame(rows).to_csv(R / "results/e2_palindrome.csv", index=False)
