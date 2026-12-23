"""The memory unit: port steps per access against the working set, and complete programs, on the flat and on the fractal memory."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing import machine as mc, programs as pg
EPS = 1e-3; L = lambda bits: math.log(bits / EPS)
def both(K, b, lv, bits): return {"flat": mc.design(K, b, L(bits)), "fractal": mc.design(K, b, L(bits), lv)}
if __name__ == "__main__":
    rows, dz = [], []; lv = [0, 4, 8, 12, 16]
    for b in (.1, .2, .25):
        D = both(16, b, lv, 1e12)
        for nm, d in D.items():
            for k, r, G in zip(d["lg"], d["r"], d["G"]): dz.append(dict(alpha=round(1 - b, 3), memory=nm, words=2 ** int(k), word_bits=d["w"], copies=r, refresh_period=G))
            for u in [2 ** k for k in range(0, 17)]:
                bad, c, h = mc.work(d, u, 20000, seed=u + 7); rows.append(dict(alpha=round(1 - b, 3), memory=nm, working_set=u, wrong=bad, accesses=20000, port_steps=c))
    pd.DataFrame(rows).to_csv(R / "results/e3_working_set.csv", index=False); pd.DataFrame(dz).to_csv(R / "results/e3_design.csv", index=False)
    g = np.random.default_rng(3); rows = []; T = {}
    w = g.integers(1, 3, 64); pal = np.r_[w, w[::-1]]; npal = pal.copy(); npal[100] = 3 - npal[100]
    J = [("palindrome, 128 letters", pg.PAL, "A", pal, 100, 0), ("near palindrome, 128 letters", pg.PAL, "A", npal, 100, 0), ("binary counter, 16 bits", pg.CNT, "I", pg.counter_tape(16), 100, 1), ("busy beaver, 4 states", pg.BB4, "A", [], 100, 0), ("busy beaver, 5 states", pg.BB5, "A", [], 12300, 0)]
    for b in (.1, .25):
        D = both(10, b, [0, 5, 10], 1e13)
        for nm, tab, q0, tape, off, shift in J:
            tab2 = tab
            ref = mc.run(tab2, q0, tape, D["flat"], off=off, ideal=True, want_tape=True) if not shift else None
            for kind, d in D.items():
                if shift:                                                        # the head starts one cell to the right of the first mark
                    tab2 = dict(tab); tab2[("S", 3)] = (3, 1, "I"); q0 = "S"; ref = ref or mc.run(tab2, q0, tape, d, off=off, ideal=True, want_tape=True)
                r = mc.run(tab2, q0, tape, d, off=off, want_tape=True); same = r["steps"] == ref["steps"] and r["halt"] == ref["halt"] and bool((r["tape"] == ref["tape"]).all())
                rows.append(dict(alpha=round(1 - b, 3), program=nm, memory=kind, steps=r["steps"], halt=r["halt"], identical=same, port_per_step=r["port"] / r["steps"], ones=int((r["tape"] == 1).sum()), level0=r["hits"][0] / r["hits"].sum())); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(R / "results/e3_programs.csv", index=False)
