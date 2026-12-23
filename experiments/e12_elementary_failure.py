"""The complete machine with too few copies: share of correct runs against the redundancy.

The three-state busy beaver is run on 8 simulated cells from two random tracks, first with few copies r1 of the register bits on the cart, then with few
copies r of the tape bits. Two exact numbers are given for comparison. `all_right` is the probability that every majority decision of the run is right; it
uses the ages of the schedule, which are logged in one run without decay, and no fit. `without_count` leaves out the decisions on the count of ones, because
a wrong low bit of the count rarely changes a majority, so the observed share is expected between the two."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from multiprocessing import Pool
from fracturing import loss as ls, complete as cm
from fracturing.theory import rho
NM, SB, START = "BB3", 3, 4
def schedule(k, r1):
    """Every majority decision of a run without decay: class (0 to 3 place, count, block, head; 4 tape), true bit, ages as an arithmetic sequence, number."""
    d, _, L = cm.compiled(NM, SB, START, k, r1, 0., 1, decisions=10 ** 6); assert d["correct"]
    return pd.DataFrame(L, columns=["kind", "bit", "age", "slope", "n"]).groupby(["kind", "bit", "age", "slope"], as_index=False).n.sum(), d["head_steps"]
def wrong(kind, bit, ages, beta):
    """Error of one decision; a tape block has an even number of copies and a tie counts as zero."""
    q = (1 - rho(ages, beta)) / 2; n = len(q); lim = n // 2 + (1 if kind < 4 or bit == 0 else 0)             # number of flipped copies that makes the decision wrong
    return float(ls.count_law(q)[lim:].sum())
def prediction(k, r1, beta):
    s, st = schedule(k, r1); l = {j: 0. for j in range(5)}
    for z in s.itertuples(): m = 2 ** k if z.kind == 4 else r1; p = wrong(z.kind, z.bit, z.age + z.slope * np.arange(m, dtype=float), beta); l[z.kind] += z.n * math.log1p(-min(p, 1 - 1e-15))
    a = sum(l.values()); return math.exp(a), math.exp(a - l[1]), int(s.n.sum()), st
def curve(name, J, a, pool, runs=1000):
    rows = []
    for (k, r1), (lo_, hi_, D, st) in zip(J, pool.starmap(prediction, [(k, r1, 1 - a) for k, r1 in J], chunksize=1)):
        X = pool.starmap(cm.compiled, [(NM, SB, START, k, r1, 1 - a, 100001 + 2 * (1000 * (100 * k + r1) + i)) for i in range(runs)], chunksize=10); n = sum(x["correct"] for x in X); lo, hi = ls.wilson(n, runs)
        rows.append(dict(alpha=a, tape_copies=2 ** k, register_copies=r1, runs=runs, correct=n, share=n / runs, lo=lo, hi=hi, all_right=lo_, without_count=hi_, decisions=D, head_steps_of_a_right_run=st, left_the_tape=sum(x["halted"] == 2 for x in X), did_not_halt=sum(x["halted"] == 0 for x in X), head_steps_total=sum(x["head_steps"] for x in X))); print({q: rows[-1][q] for q in ("tape_copies", "register_copies", "correct", "all_right", "without_count", "head_steps_of_a_right_run")}, flush=True)
        pd.DataFrame(rows).to_csv(R / f"results/e12_{name}.csv", index=False)
def grid(pool):
    """Exact comparison values for all odd numbers of register copies, for the band of the figure."""
    J = list(range(19, 60, 2)); pd.DataFrame([dict(tape_copies=64, register_copies=r, all_right=x[0], without_count=x[1]) for r, x in zip(J, pool.starmap(prediction, [(6, r, .05) for r in J], chunksize=1))]).to_csv(R / "results/e12_prediction.csv", index=False)
if __name__ == "__main__":
    with Pool(4) as pool: grid(pool); curve("register_copies", [(6, r) for r in (21, 25, 29, 33, 37, 43, 49, 55)], .95, pool); curve("tape_copies", [(k, 61) for k in (3, 4, 5, 6, 7)], .95, pool)
