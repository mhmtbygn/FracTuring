"""Bits that can cross a time cut (upper bound) and bits kept by the sweeping design (achieved)."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing import theory as th
if __name__ == "__main__":
    rows = [dict(alpha=round(1 - b, 3), cells=10 ** k, upper=th.cut_bound(b, 10 ** k), achieved=th.sweep_bits(10 ** k, b)) for b in (.05, .1, .15, .2, .25, .4, .5, .6, .75) for k in range(1, 13)]
    d = pd.DataFrame(rows); d.to_csv(R / "results/e1_capacity.csv", index=False)
    s = []
    for a, q in d.groupby("alpha"):
        z = q[(q.achieved >= 20)].tail(4); s.append(dict(alpha=a, theory=2 * a - 1, slope_achieved=np.polyfit(np.log(z.cells.astype(float)), np.log(z.achieved.astype(float)), 1)[0] if len(z) == 4 else np.nan, slope_upper=np.polyfit(np.log(q.cells.astype(float).tail(4)), np.log(q.upper.tail(4)), 1)[0], limit=th.cut_bound(1 - a) if a < .5 else np.inf))
    s = pd.DataFrame(s); s.to_csv(R / "results/e1_slopes.csv", index=False); print(s.to_string())
