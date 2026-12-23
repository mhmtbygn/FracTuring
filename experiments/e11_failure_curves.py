"""Failure rate of the sweeping memory when the redundancy is lowered: cell-level runs against the exact prediction.

Every cell of the tape is simulated with its own age. The prediction uses no fit: the ages follow from the schedule, the number of kept copies of a block has a
Poisson-binomial law, and a run fails if any of its S * sweeps decodings is wrong."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing import loss as ls
from experiments import sweeping as sw
def grid(S=8, T=100):
    """Prediction on a finer grid of copies, for the lines of the figure."""
    pd.DataFrame([dict(alpha=a, copies=r, predicted=1 - sw.predicted_success("silent", S, r, 1 - a, T)) for a, C in ((.9, np.logspace(np.log10(9), np.log10(125), 30)), (.75, np.logspace(np.log10(500), 4, 24))) for r in sorted({int(c) | 1 for c in C})]).to_csv(R / "results/e11_prediction.csv", index=False)
if __name__ == "__main__":
    grid(); rows = []; S, T = 8, 100
    for a, C, runs in ((.9, (15, 21, 29, 37, 45, 55, 65, 81, 101), 4000), (.75, (801, 1201, 1601, 2201, 2801, 3601, 4601, 6001, 8001), 1000)):
        for r in C:
            n, bad, st = sw.run("silent", S, r, 1 - a, T, runs, 7 * r); lo, hi = ls.wilson(runs - n, runs); p = 1 - sw.predicted_success("silent", S, r, 1 - a, T); D = runs * S * T; dl, dh = ls.wilson(bad, D)
            worst = float(ls.block_error("silent", np.full(r, 6 * S * r), 1 - a)); hoeff = math.exp(-r * (1 + 6. * S * r) ** (-2 * (1 - a)) / 2)
            rows.append(dict(alpha=a, S=S, sweeps=T, copies=r, runs=runs, failed=runs - n, failure=(runs - n) / runs, lo=lo, hi=hi, predicted=p, wrong_decodings=bad, decodings=D, wrong_share=bad / D, wrong_lo=dl, wrong_hi=dh, wrong_at_age_6N=worst, hoeffding=hoeff, design_copies_eps001=ls.copies_needed("silent", 1 - a, S, math.log(S * T / .01)), head_steps=st)); print({k: rows[-1][k] for k in ("alpha", "copies", "failure", "lo", "hi", "predicted")}, flush=True)
    d = pd.DataFrame(rows); d.to_csv(R / "results/e11_sweep_failure.csv", index=False); print("prediction inside the interval", ((d.predicted >= d.lo) & (d.predicted <= d.hi)).sum(), "of", len(d), d.design_copies_eps001.unique())
