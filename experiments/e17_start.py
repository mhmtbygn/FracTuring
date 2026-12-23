"""The complete machine with the copies that the two design inequalities ask for, as compiled code and as a transition function.

Both tracks hold random bits at the beginning. The machine writes its cart, blanks its tape, simulates the program and reports the result in an output sweep
that uses the same registers. A run is correct if it halts, if the number of simulated steps is right and if all reported bits are right; the criterion is
the same for both versions. The runs below order 0.9 use the copies designed for order 0.9 (compiled) or 0.99 (transition function)."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import pandas as pd
from multiprocessing import Pool
from fracturing import complete as cm
from fracturing.loss import wilson
def job(a): return getattr(cm, a[0])(*a[1:])
if __name__ == "__main__":
    J = []; dz = []
    for nm, sb, start, T, b, runs in (("BB3", 3, 4, 21, .1, 20), ("BB4", 4, 10, 107, .05, 100), ("BB3", 3, 4, 21, .05, 1000)):
        k, r1, w = cm.sizes(T, sb, b); S, r = 2 ** sb, 2 ** k; dz.append(dict(program=nm, alpha=1 - b, S=S, T=T, copies=r, cart_copies=r1, register_bits=w, cart_side=cm.cart_rhs(T, S, r, w, r1, b, .01), tape_side=cm.tape_rhs(T, S, r, w, r1, b, .01), pass_bound=cm.pass_bound(w, r1)))
        J += [("compiled", nm, sb, start, k, r1, b, z) for z in cm.distinct([7001 + 2 * i for i in range(runs)])]
    k, r1, w = cm.sizes(21, 3, .1); J += [("compiled", "BB3", 3, 4, k, r1, b, z) for b in (.2, .25, .4, .5, .6) for z in cm.distinct([9001 + 2 * i for i in range(20)])]
    k, r1, w = cm.sizes(21, 3, .01); dz.append(dict(program="BB3", alpha=.99, S=8, T=21, copies=2 ** k, cart_copies=r1, register_bits=w, cart_side=cm.cart_rhs(21, 8, 2 ** k, w, r1, .01, .01), tape_side=cm.tape_rhs(21, 8, 2 ** k, w, r1, .01, .01), pass_bound=cm.pass_bound(w, r1)))
    J += [("interpret", "BB3", 3, 4, k, r1, b, 70 + i + 100 * (b > .1)) for b in (.01, .5) for i in range(20)]
    with Pool(4) as pool: d = pd.DataFrame(pool.map(job, J, chunksize=1))
    z = pd.DataFrame(dz); assert (z.copies >= z.tape_side).all() and (z.cart_copies >= z.cart_side).all(); z.to_csv(R / "results/e17_design.csv", index=False); print(z.to_string())
    d.to_csv(R / "results/e17_start.csv", index=False); q = d.groupby(["version", "program", "alpha", "S", "copies", "cart_copies"], as_index=False).agg(runs=("correct", "size"), halted=("halted", lambda v: int((v == 1).sum())), steps_right=("steps_right", "sum"), tape_right=("tape_right", "sum"), correct=("correct", "sum"), head_steps=("head_steps", "mean"), start_steps=("start_steps", "mean"))
    q["lo"], q["hi"] = zip(*[wilson(x.correct, x.runs) for x in q.itertuples()]); q.to_csv(R / "results/e17_summary.csv", index=False); print(q.to_string())
