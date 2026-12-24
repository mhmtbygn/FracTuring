"""Why the repetition design keeps fewer bits than the bound at 1e12 cells: an exact product of four factors.

bound          sum over i < N of rho(1+2i)^2                                         (silent loss)
capacity       the same sum with the capacity C(rho) of each cell                    -> factor 1, square against capacity
ideal code     N C(rho(6N)): a code at capacity, every cell read at the sweep age 6N  -> factor 2, sweep age
repetition     N / r0, where r0 copies give the information of the ideal code per bit, r0 = 1/C(rho(6N)); the design needs r copies instead
               -> factor 3 = r C(rho(6N)) with r = N / S from the exact error target of e1 (1,000 sweeps, total error 0.01)
Factor 3 is split at a single-decoding error of 0.11, where a repetition block carries about half a bit: copies for that error, and the rest, which is the
price of the error target. The product of the factors is the whole gap."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from scipy.stats import norm
from fracturing import theory as th, loss as ls
def capacity_sum(beta, N): m = 10 ** 6; s = float(th.cell_capacity(th.rho(1 + 2. * np.arange(m), beta)).sum()); return s + (th.cut_bound(beta, N) - th.cut_bound(beta, m)) / (2 * math.log(2))
def factors(N=10 ** 12):
    rows = []
    for a in (.95, .9, .85, .8, .75, .6):
        b = 1 - a; B = th.cut_bound(b, N); A = th.sweep_bits(N, b); c = capacity_sum(b, N); k = float(th.rho(6 * N, b)); C6 = float(th.cell_capacity(k)) if k > 1e-6 else k * k / (2 * math.log(2)); I = N * C6; r = N / A
        z = -norm.ppf(.01 / (A * 1000)); r_half = (norm.ppf(.89) / k) ** 2 * (1 - k * k); rows.append(dict(alpha=a, cells=N, bound=B, capacity_sum=c, ideal_code=I, repetition=A, gap=B / A, square_against_capacity=B / c, sweep_age=c / I, repetition_factor=I / A, repetition_at_error_011=r_half * C6, error_target=I / A / (r_half * C6), copies=r, error_of_one_decoding=.01 / (A * 1000), quantile=z, bound_over_ideal=B / I, bound_over_ideal_formula=4. ** -b / (2 * a - 1) / (6. ** (-2 * b) / (2 * math.log(2)))))
        x = rows[-1]; assert abs(x["square_against_capacity"] * x["sweep_age"] * x["repetition_at_error_011"] * x["error_target"] / x["gap"] - 1) < 1e-9
    return pd.DataFrame(rows)
if __name__ == "__main__":
    d = factors(); old = pd.read_csv(R / "results/e1_capacity.csv"); assert all(float(old[(old.alpha == a) & (old.cells == n)].achieved.iloc[0]) == s for a, n, s in zip(d.alpha, d.cells, d.repetition))
    d.to_csv(R / "results/e16_gap.csv", index=False); print(d.T.to_string())
