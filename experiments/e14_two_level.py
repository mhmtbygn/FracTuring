"""The memory unit against two baselines, the flat memory and a two-level memory, and the size of its controller.

The runs are EVENT-LEVEL, as in e3: the unit is not simulated cell by cell. The program is executed step by step, and each word that it reads is decoded by
one draw from the binomial error law of its level. The law is taken at the largest age that the design allows, 2 G_k, and an error may be added once for
every refresh period that has passed since the last access; the actual age of the word enters only through this number of periods, so the error is not
underestimated. Port steps are counted from the design (4 w r_k for a read with restoration, 2 w r_k for a write). Column `port_steps_total` gives the number
of port steps that a run stands for. The cell-level tests are e10, e11, e4, e6 and e12.

The unit is an addressed memory with one port and a reliable controller. Its registers are counted by controller_bits():
  program engine     address K, value v, one word w that is found or displaced, bit place log2 w, copy place log2 r_max, count of ones log2(r_max+1), operation and phase 3, level log2 n
  refresh engine k   word lg m_k, bit place log2 w, copy place log2 r_k, count of ones log2(r_k+1), decoded bit and phase 2, cancel flag 1
  scheduler          log2(2n)
each logarithm rounded up."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing import machine as mc, programs as pg
from experiments.e3_memory import L
c2 = lambda x: math.ceil(math.log2(x)) if x > 1 else 0
def controller_bits(D):
    n, w, r = len(D["lg"]), D["w"], D["r"]; e = D["K"] + D["v"] + w + c2(w) + c2(r.max()) + c2(r.max() + 1) + 3 + c2(n); return e + sum(int(l) + c2(w) + c2(x) + c2(x + 1) + 3 for l, x in zip(D["lg"], r)) + c2(2 * n)
if __name__ == "__main__":
    old = pd.read_csv(R / "results/e3_working_set.csv"); rows = [dict(alpha=x.alpha, memory=x.memory, middle=0, working_set=x.working_set, wrong=x.wrong, accesses=x.accesses, port_steps=x.port_steps) for x in old.itertuples()]; ctl = []; ladder = [0, 4, 8, 12, 16]
    for b in (.1, .2, .25):
        for m in (4, 8, 12):
            D = mc.design(16, b, L(1e12), [m, 16])
            for u in [2 ** k for k in range(17)]: bad, c, h = mc.work(D, u, 20000, seed=u + 7); rows.append(dict(alpha=round(1 - b, 3), memory="two-level", middle=2 ** m, working_set=u, wrong=bad, accesses=20000, port_steps=c))
        for nm, lv in (("flat", None), ("two-level", [8, 16]), ("fractal", ladder)): D = mc.design(16, b, L(1e12), lv); ctl.append(dict(alpha=round(1 - b, 3), memory=nm, words=2 ** 16, controller_bits=controller_bits(D), stored_bits=2 ** 16 * 32, cells=D["cells"]))
    d = pd.DataFrame(rows); d["port_steps_total"] = d.port_steps * d.accesses; d.to_csv(R / "results/e14_working_set.csv", index=False); pd.DataFrame(ctl).to_csv(R / "results/e14_controller.csv", index=False); print(pd.DataFrame(ctl).to_string(), flush=True)
    p = d[(d.middle == 0) | (d.middle == 256)].pivot_table(index=["alpha", "working_set"], columns="memory", values="port_steps"); print((p.div(p.flat, axis=0)).to_string(), "\nwrong", d.wrong.sum(), flush=True)
    g = np.random.default_rng(3); w = g.integers(1, 3, 64); pal = np.r_[w, w[::-1]]; npal = pal.copy(); npal[100] = 3 - npal[100]; old = pd.read_csv(R / "results/e3_programs.csv"); rows = [dict(alpha=x.alpha, program=x.program, memory=x.memory, steps=x.steps, identical=x.identical, port_per_step=x.port_per_step) for x in old.itertuples()]
    J = [("palindrome, 128 letters", pg.PAL, "A", pal, 100, 0), ("near palindrome, 128 letters", pg.PAL, "A", npal, 100, 0), ("binary counter, 16 bits", pg.CNT, "I", pg.counter_tape(16), 100, 1), ("busy beaver, 4 states", pg.BB4, "A", [], 100, 0), ("busy beaver, 5 states", pg.BB5, "A", [], 12300, 0)]
    for b in (.1, .25):
        D = mc.design(10, b, L(1e13), [5, 10])
        for nm, tab, q0, tape, off, shift in J:
            if shift: tab = dict(tab); tab[("S", 3)] = (3, 1, "I"); q0 = "S"
            ref = mc.run(tab, q0, tape, D, off=off, ideal=True, want_tape=True); r = mc.run(tab, q0, tape, D, off=off, want_tape=True); same = r["steps"] == ref["steps"] and r["halt"] == ref["halt"] and bool((r["tape"] == ref["tape"]).all())
            rows.append(dict(alpha=round(1 - b, 3), program=nm, memory="two-level", steps=r["steps"], identical=same, port_per_step=r["port"] / r["steps"])); print(rows[-1], flush=True)
    d = pd.DataFrame(rows); d["port_steps_total"] = d.steps * d.port_per_step; d.to_csv(R / "results/e14_programs.csv", index=False); p = d.pivot_table(index="program", columns=["alpha", "memory"], values="port_per_step"); print(p.to_string(), d.port_steps_total.sum(), d.identical.all())
