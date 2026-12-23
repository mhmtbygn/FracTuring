"""Bits of the control against the number S of simulated tape cells, for three ways of keeping the counters.

cart        place, count, block number and head on the tape. The number of control states is computed exactly for every design by
            complete.state_count, which is compared with a complete search on small machines (e13_state_check.csv). For k >= 2 and
            log2 S >= 2 the number is a polynomial A(r1) + B(r1) k + C(r1) log2 S with A, B, C quadratic in r1 (e13_coefficients.csv); `stationary` carries
            out the finite check behind this statement.
counters    the same sweep with all numbers in the control, |Q0| * 2 * S * S * (r(r+1)/2 + 4r) states: program state, direction, block, head, and
            the place in the block with the count of ones (reading), or with the new bit (going back, writing).
whole tape  the simulated tape in the control, |Q0| * S * 2^S states.
The copies r and r1 follow from the design inequalities with T = S^2 simulated steps and a total error of 0.01. The cart needs powers of two,
so a computation on S cells uses the design for the next power of two; the two other designs are not rounded, which favours them. e13_crossover.csv gives
the smallest integer S from which on the cart needs fewer bits; it is found by checking every S up to 4096 and every power of two up to 2^100."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from multiprocessing import Pool
import numpy as np, pandas as pd
from fracturing import complete as cm
EPS, Q0, ORDERS = .01, 3, (.95, .9, .75)
CHECK = ((2, 2, 3), (3, 2, 3), (2, 3, 3), (2, 2, 5), (3, 2, 5), (2, 3, 5), (2, 2, 7), (3, 2, 7), (2, 3, 7), (4, 2, 5), (3, 3, 9), (5, 4, 5), (8, 4, 3), (16, 4, 3), (32, 4, 3), (4, 2, 11), (4, 2, 15), (6, 5, 7))
def coefficients():
    """Exact integers or halves: value at (2, 2) and the increments in k and log2 S, each a quadratic in r1 through three points."""
    from fractions import Fraction as F
    def quad(v): a, b, c = map(F, v); q = (c - 2 * b + a) / 8; p = (b - a) / 2 - q * 8; return [a - 3 * p - 9 * q, p, q]              # through r1 = 3, 5, 7
    n = {(k, s, r): cm.state_count(k, s, r) for r in (3, 5, 7) for k, s in ((2, 2), (3, 2), (2, 3))}; at = lambda k, s: [n[k, s, r] for r in (3, 5, 7)]
    B = quad([x - y for x, y in zip(at(3, 2), at(2, 2))]); D = quad([x - y for x, y in zip(at(2, 3), at(2, 2))]); A = [x - 2 * y - 2 * z for x, y, z in zip(quad(at(2, 2)), B, D)]; return A + B + D
def formula(cf, k, sb, r1): return sum(c * u * v for c, (u, v) in zip(cf, [(u, v) for u in (1, k, sb) for v in (1, r1, r1 * r1)]))
def stationary(nm="BB3"):
    """Largest number of bits of a run (place bits, low count bits, pairs of block and head bits) after which the set of flag values stays the same, over all
    operations. A set that is mapped to itself once stays the same for the rest of the run, because the map does not depend on the place in the run. The set of
    operations is closed under the runs of any length, since only the stationary sets reach the end."""
    p = cm.Program(cm.table(getattr(cm.pg, nm)).tolist(), 2, 2, 3); seen = {(0, 1, 5, 0, 0, 0, None)}; st = list(seen); calls = set(); worst = dict(place=0, low=0, pair=0)
    def image(F, kinds, call):
        for k in kinds: F = frozenset(f for x in F for v in (0, 1) for f in [p.bit(k, v, call, x)[1]])
        return F
    def run(F, kinds, call, name):
        n = 0
        while True:
            G = image(F, kinds, call)
            if G == F: worst[name] = max(worst[name], n); return F
            F = G; n += 1; assert n < 50
    while st:
        o = st.pop()
        for b in (0, 1):
            c = p.main(o, b)[3]; key = c[1], c[2]
            if key in calls: continue
            calls.add(key); F = run(frozenset({c[6]}), ("place",), c[2], "place"); F = run(image(F, ("first low",), c[2]), ("low",), c[2], "low"); F = run(image(F, ("second", "top"), c[2]), ("block", "head"), c[2], "pair")
            for f in F:
                d = p.after(c[1], c[2], f)
                if d[0] != "H" and d[1] not in seen: seen.add(d[1]); st.append(d[1])
    return worst, len(calls), len(seen)
def fixed(f, x=1.):
    for _ in range(10 ** 5):
        y = f(x)
        if y <= x * (1 + 1e-12): return x
        x = y
def cart_bits(sb, b, T): k, r1, w = cm.sizes(T, sb, b, EPS); return math.log2(cm.state_count(k, sb, r1)), k, r1, w
def counter_bits(S, b, T): L = math.log(2 * S * T / EPS); r = fixed(lambda r: 2 * L * (1 + 6 * S * r) ** (2 * b)); return math.log2(Q0 * 2 * (r * (r + 1) / 2 + 4 * r)) + 2 * math.log2(S), r
def tape_bits(S): return S + math.log2(S) + math.log2(Q0)
def row(a):
    al, sb = a; S = 2 ** sb; c, k, r1, w = cart_bits(sb, 1 - al, S * S); q, r = counter_bits(S, 1 - al, S * S); return dict(alpha=al, log2_S=sb, S=float(S), k=k, r1=r1, register_bits=w, cart_bits=c, copies_counters=r, counter_bits=q, whole_tape_bits=tape_bits(S))
def small(a): al, S, cf = a; sb = math.ceil(math.log2(S)); k, r1, w = cm.sizes(S * S, sb, 1 - al, EPS); return dict(alpha=al, S=S, cart_bits=math.log2(formula(cf, k, sb, r1)), counter_bits=counter_bits(S, 1 - al, S * S)[0], whole_tape_bits=tape_bits(S))
if __name__ == "__main__":
    w, n, m = stationary(); print("stationary after", w, "operations", n, "main states", m); assert max(w.values()) <= 2
    cf = coefficients(); pd.DataFrame(dict(term=[f"{a}*{b}" for a in ("1", "k", "log2S") for b in ("1", "r1", "r1^2")], coefficient=[str(c) for c in cf])).to_csv(R / "results/e13_coefficients.csv", index=False); print("coefficients", [str(c) for c in cf], flush=True)
    with Pool(4) as pool:
        X = pool.starmap(cm.search, CHECK, chunksize=1); rows = [dict(k=j[0], log2_S=j[1], r1=j[2], searched=x, counted=cm.state_count(*j), formula=int(formula(cf, *j))) for j, x in zip(CHECK, X)]; assert all(x["searched"] == x["counted"] == x["formula"] for x in rows); pd.DataFrame(rows).to_csv(R / "results/e13_state_check.csv", index=False); print(len(rows), "searches agree", flush=True)
        d = pd.DataFrame(pool.map(row, [(a, sb) for a in ORDERS for sb in range(2, 101)], chunksize=4)); assert all(int(formula(cf, x.k, x.log2_S, x.r1)) == cm.state_count(x.k, x.log2_S, x.r1) for x in d.itertuples()); d.to_csv(R / "results/e13_control_bits.csv", index=False)
        e = pd.DataFrame(pool.map(small, [(a, S, cf) for a in ORDERS for S in range(4, 4097)], chunksize=64))
    rows = []
    for a in ORDERS:
        q, z = e[e.alpha == a], d[d.alpha == a].set_index("log2_S"); r = dict(alpha=a)
        for n in ("whole_tape_bits", "counter_bits"):
            r["S_cart_below_" + n[:-5]] = int(q[q.cart_bits >= q[n]].S.max()) + 1
            assert all(z.cart_bits[j] < z[n][j - 1] for j in range(12, 101))       # beyond 4096: the cart for 2^j against the other design for 2^(j-1)
        r.update({f"{n}_2_{j}": z[n + "_bits"][j] for n in ("cart", "counter") for j in (20, 100)}); rows.append(r)
    c = pd.DataFrame(rows); c.to_csv(R / "results/e13_crossover.csv", index=False); print(c.to_string())
