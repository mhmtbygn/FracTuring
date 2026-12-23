"""Small tables for the text: partial sums of the squared retention, a store of three cells, and the five levels of the memory unit."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing import theory as th, loss as ls
from fracturing.memory import solve_level
from experiments.e3_memory import L
if __name__ == "__main__":
    n = np.unique(np.round(np.logspace(0, 6, 61)).astype(int)); rows = []
    for a in (.4, .5, .6): c = np.cumsum(th.rho(1 + 2. * np.arange(10 ** 6), 1 - a) ** 2); rows += [dict(alpha=a, cells=int(k), partial_sum=c[k - 1], limit=th.cut_bound(1 - a) if a < .5 else np.inf) for k in n]
    pd.DataFrame(rows).to_csv(R / "results/e15_partial_sums.csv", index=False)
    rows = []
    for a in (.9, .75, .5, .4):
        for h in (1, 3, 5): k = float(th.rho(h, 1 - a)); rows.append(dict(alpha=a, age=h, retention=k, right_read=(1 + k) / 2, squared=k * k, capacity=float(th.cell_capacity(k))))
        z = rows[-3:]; rows.append(dict(alpha=a, age="sum", squared=sum(x["squared"] for x in z), capacity=sum(x["capacity"] for x in z)))
    d = pd.DataFrame(rows); d.to_csv(R / "results/e15_three_cells.csv", index=False); print(d.to_string())
    rows = []
    for w in (32, 50):                                                   # value only, and value with address and two marks as in e3
        for lg in (0, 4, 8, 12, 16): r, G = solve_level(2 ** lg, 5, w, .25, L(1e12)); rows.append(dict(alpha=.75, word_bits=w, words=2 ** lg, copies=r, refresh_period=G, retention_at_2G=float(th.rho(2 * G, .25)), error_of_one_bit=th.majority_error(r, float(th.rho(2 * G, .25))), hoeffding=1e-3 / 1e12, port_steps_of_a_read=4 * w * r, L=L(1e12)))
    d = pd.DataFrame(rows); d.to_csv(R / "results/e15_levels.csv", index=False); print(d.to_string())
    rows = []; r = 1.                                                    # the circular conditions solved by iteration: more copies take longer to refresh, longer waits need more copies
    for i in range(100):
        G = 4 * 5 * 32 * 16 * r; q = th.odd(2 * L(1e12) * (1 + 2 * G) ** .5); rows.append(dict(iteration=i, copies=r, refresh_period=G, copies_needed=q))
        if q <= r: break
        r = float(q)
    pd.DataFrame(rows).to_csv(R / "results/e15_iteration.csv", index=False); print(rows[:4], len(rows), rows[-1])
