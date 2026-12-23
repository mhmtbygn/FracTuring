"""A counter carried on the forgetting tape: share of exact counts against the number of copies."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd, ctypes as C
from fracturing._c import lib
c = lib("cart"); c.cart.restype = C.c_int64
def one(d, w, r, b, sd): s = C.c_double(); return c.cart(len(d), d.ctypes.data_as(C.POINTER(C.c_int8)), w, r, C.c_double(b), C.c_uint64(sd), C.byref(s)), s.value
if __name__ == "__main__":
    n, w, M, rows = 200, 8, 40, []
    for b in (.05, .1, .15, .2, .3, .5, .6):
        for r in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
            g = np.random.default_rng([4, int(100 * b), r]); m = M if r <= 1000 else 10; ok = st = 0
            for i in range(m): d = g.integers(0, 2, n).astype(np.int8); v, s = one(d, w, r, b, int(g.integers(1, 2 ** 62))); ok += v == d.sum(); st += s
            rows.append(dict(beta=b, copies=r, runs=m, exact=ok / m, steps_per_cell=st / m / n))
        print(b, [x["exact"] for x in rows[-9:]], flush=True)
    pd.DataFrame(rows).to_csv(R / "results/e4_cart.csv", index=False)
