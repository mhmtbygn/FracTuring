"""Silent loss, erasure and one-sided decay: copies and cells that the sweeping design needs, the bound on the tape, and a cell-level simulation.

e10_copies.csv   design inequalities r >= 2L(1+6Sr)^(2 beta) (silent) and r >= L(1+6Sr)^beta (erasure, one-sided) for S = 16, L = 20
e10_bounds.csv   bound on the bits that the tape carries past a cut, for N visited cells: terms rho^2 (silent), rho log2(3)
                 (erasure: the mark of a lost bit also shows whether a cell was used) or rho (one-sided), and the same with the exact capacity of each cell
e10_sweep.csv    cell-level runs of the sweeping memory below the order 1/2: every cell is simulated and every read draws the loss at the actual age; the three
                 kinds of loss get the same number of cells, sweeps and runs
e10_ternary.csv  a store that uses "never written" as a third symbol: the sum of the retentions along the ages 1, 3, 5, ... is exceeded for erasures
e10_one_mark.csv one accessed cell among M visited ones: with a trace the bound must count the visited cells and not only the accessed ones"""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing import loss as ls
from fracturing.theory import rho
from experiments import sweeping as sw
def sweeps():
    rows = []; T, runs = 20, 400
    for a, S, L in ((.4, 2, 7.), (.4, 4, 8.), (.45, 2, 7.), (.45, 4, 8.)):
        r0 = ls.copies_needed("erasure", 1 - a, S, L)
        for f in (1, 4, 16, 64):
            r = int(r0 / f) | 1
            for k in ls.KINDS:
                n, bad, st = sw.run(k, S, r, 1 - a, T, runs, 1000 * f + S); lo, hi = ls.wilson(n, runs); dl, dh = ls.wilson(bad, runs * S * T)
                rows.append(dict(loss=k, alpha=a, S=S, L=L, copies=r, cells=S * r, share_of_design=1 / f, sweeps=T, runs=runs, all_right=n, share=n / runs, lo=lo, hi=hi, predicted=sw.predicted_success(k, S, r, 1 - a, T), wrong_decodings=bad, decodings=runs * S * T, wrong_lo=dl, wrong_hi=dh, head_steps=st)); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(R / "results/e10_sweep.csv", index=False)
if __name__ == "__main__":
    rows = []; S, L = 16, 20.
    for a in np.round(np.r_[np.arange(.1, 1, .02), .25, .45, .51, .55, .75, .95], 3):
        for k in ls.KINDS: r = ls.copies_needed(k, 1 - a, S, L); rows.append(dict(loss=k, alpha=a, S=S, L=L, copies=np.nan if r is None else float(r), cells=np.nan if r is None else float(S * r)))
    d = pd.DataFrame(rows).drop_duplicates(["loss", "alpha"]).sort_values(["loss", "alpha"]); d.to_csv(R / "results/e10_copies.csv", index=False); print(d.pivot_table(index="alpha", columns="loss", values="copies").to_string())
    d = pd.DataFrame([dict(loss=k, alpha=a, cells=10 ** n, bound_bits=ls.tape_bound(k, 1 - a, 10 ** n), bound_bits_capacity=ls.tape_bound(k, 1 - a, 10 ** n, True)) for k in ls.KINDS for a in (.1, .25, .4, .45, .5, .6, .75, .9) for n in range(1, 13)]); d.to_csv(R / "results/e10_bounds.csv", index=False)
    print(d[d.cells == 10 ** 12].pivot_table(index="alpha", columns="loss", values="bound_bits").to_string())
    if "tables" not in sys.argv: sweeps()
    rows = []; H = lambda u: 0. if u <= 0 or u >= 1 else -u * math.log2(u) - (1 - u) * math.log2(1 - u)
    for a in (.9, .75, .4):
        for n in (64, 1024, 10 ** 5):
            k = rho(1 + 2. * np.arange(n), 1 - a); p = .7; I = float(sum(H(p * x) + p * x - p * H(x) for x in k)); rows.append(dict(alpha=a, cells=n, share_written=p, information=I, sum_of_retentions=float(k.sum()), ratio=I / k.sum(), control_bits_for_a_clock=math.log2(2 * n), message_bound=ls.tape_bound("erasure", 1 - a, n), message_bound_capacity=ls.tape_bound("erasure", 1 - a, n, True)))
    d = pd.DataFrame(rows); d.to_csv(R / "results/e10_ternary.csv", index=False); print(d.to_string())
    d = pd.DataFrame([dict(alpha=a, visited_cells=M, accessed_cells=1, information=ls.one_mark_information(1 - a, M), retention_of_one_cell=float(rho(1, 1 - a)), control_bits=2., bound_for_accessed_cells=2 + float(rho(1, 1 - a)), bound_for_visited_cells=2 + ls.tape_bound("onesided", 1 - a, M)) for a in (.9, .75, .4) for M in (16, 256, 4096, 65536)]); d.to_csv(R / "results/e10_one_mark.csv", index=False); print(d.to_string())
