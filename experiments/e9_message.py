"""Message lemma: the law of the future of random small machines with the real decaying tape and with one noisy symbol per cell, exact and by literal runs.

Part 1 (e9_lemma.csv) enumerates every future record of every configuration that a random machine can reach and compares its exact probability under both
processes; the Gamma variable of each cell is integrated by quadrature. It also gives the exact information I(past; future), the information of the message
(exact for each draw of the public variables, mean over 40 draws) and the bound log2|Q| + K_N with K_N the sum of
the cell capacities at the least ages (loss.tape_bound). Column accessed_bound counts only as many cells as were accessed; it holds for silent loss and is
exceeded when the loss leaves a trace. Part 2 (e9_protocol.csv) runs the protocol literally, with all
public variables and message symbols drawn before the future starts, and tests the counts against the exact law. Part 3 (e9_constants.csv, e9_growth.csv)
tabulates the constants. The three kinds of loss are treated in the same way."""
import sys, pathlib, math; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from scipy.stats import chi2
from fracturing import message as ms, loss as ls, theory as th
def information(G, F):
    tot, I = {}, 0.
    for k, p in G.items():
        for r, v in F[k].items(): tot[r] = tot.get(r, 0.) + p * v
    for k, p in G.items(): I += p * sum(v * math.log2(v / tot[r]) for r, v in F[k].items() if v > 0)
    return I
def lemma(kind, beta, nq, T1, T2, g, mf, draws=40):
    M = ms.random_machine(g, nq); G = ms.past(M, kind, beta, T1); rf = ms.real_first(kind, beta); A = {k: ms.future(M, kind, beta, k, T2, rf) for k in G}; gap = tv = 0.; nrec = 0
    for k in G: B = ms.future(M, kind, beta, k, T2, mf); s = set(A[k]) | set(B); e = [abs(A[k].get(r, 0.) - B.get(r, 0.)) for r in s]; gap = max(gap, max(e)); tv = max(tv, .5 * sum(e)); nrec += len(s)
    V = ms.message_information(G, kind, beta, g, draws); n = max(len(k[1]) for k in G); ctl = math.log2(nq)
    return dict(loss=kind, alpha=round(1 - beta, 3), states=nq, past=T1, future=T2, configurations=len(G), records=nrec, largest_gap=gap, largest_tv=tv, information=information(G, A), message_information=V.mean(), message_se=V.std(ddof=1) / math.sqrt(draws), message_largest=V.max(), bound=ctl + (ls.tape_bound(kind, beta, n, True) if kind == "silent" else ls.tape_bound(kind, beta, T1 + 1, True)), accessed_bound=ctl + (ls.nearest_bound(kind, beta, n, True) if n else 0.), pairing_sum=ctl + (ls.cut_sum(kind, beta, n) if n else 0.), cells=n)
def protocol(kind, beta, nq, T, runs, g):
    M = ms.random_machine(g, nq); M["access"][:] = True; G = ms.past(M, kind, beta, T); K = list(G); P = np.array([G[k] for k in K]); rf = ms.real_first(kind, beta); F = [ms.future(M, kind, beta, k, T, rf) for k in K]; cnt = {}
    for i in g.choice(len(K), runs, p=P / P.sum()): r = (int(i), ms.run_protocol(M, kind, beta, K[i], T, g)); cnt[r] = cnt.get(r, 0) + 1
    ex = {(i, r): runs * P[i] * v for i, f in enumerate(F) for r, v in f.items()}; bad = sum(c for r, c in cnt.items() if ex.get(r, 0) <= 0); big = [r for r in ex if ex[r] >= 5]; e = [ex[r] for r in big]; o = [cnt.get(r, 0) for r in big]; re, ro = runs - sum(e), runs - sum(o)
    if re >= 5: e.append(re); o.append(ro)
    x = sum((a - b) ** 2 / b for a, b in zip(o, e)); df = len(e) - 1; tv = .5 * sum(abs(cnt.get(r, 0) - ex[r]) for r in ex) / runs; noise = .5 * sum(math.sqrt(2 * v * (1 - v / runs) / math.pi) for v in ex.values() if v >= 5) / runs
    return dict(loss=kind, alpha=round(1 - beta, 3), states=nq, steps=T, runs=runs, outcomes=len(e), impossible=bad, chi2=x, dof=df, p_value=float(chi2.sf(x, df)) if df > 0 else 1., tv=tv, tv_expected_from_sampling=noise)
if __name__ == "__main__":
    rows = []
    for kind in ls.KINDS:
        for beta in (.6, .5, .25):
            g = np.random.default_rng([9, ls.KINDS.index(kind), int(100 * beta)]); mf = ms.message_first(kind, beta)
            for T1, T2 in ((1, 4), (2, 3), (3, 3), (4, 2), (4, 4)):
                for i in range(15 if T1 * T2 < 16 else 24): rows.append(lemma(kind, beta, 1 + i % 3, T1, T2, g, mf))
    d = pd.DataFrame(rows); d.to_csv(R / "results/e9_lemma.csv", index=False); assert (d.message_largest <= d.bound + 1e-9).all() and (d.information <= d.message_information + 4 * d.message_se + 1e-9).all()
    print(d.assign(a=d.message_information / d.bound, m=d.message_largest / d.bound, p=d.information / d.pairing_sum).groupby(["loss", "alpha"])[["largest_gap", "largest_tv", "a", "m", "p"]].max(), len(d), d.records.sum(), flush=True)
    rows = []
    for kind, n in (("silent", 6), ("erasure", 3), ("onesided", 3)):
        for beta in (.6, .5, .25):
            g = np.random.default_rng([99, ls.KINDS.index(kind), int(100 * beta)]); rows += [protocol(kind, beta, 1 + i % 3, 3, 20000, g) for i in range(n)]
    d = pd.DataFrame(rows); d.to_csv(R / "results/e9_protocol.csv", index=False); print(d.to_string(), flush=True)
    pd.DataFrame([dict(alpha=a, K=ls.message_bound("silent", 1 - a, None), K_capacity=ls.message_bound_capacity(1 - a), pairing_bound=th.cut_bound(1 - a)) for a in (.1, .2, .25, .3, .35, .4, .45, .49)]).to_csv(R / "results/e9_constants.csv", index=False)
    pd.DataFrame([dict(cells=10 ** k, K_N=ls.nearest_bound("silent", .5, 10 ** k), K_N_capacity=ls.nearest_bound("silent", .5, 10 ** k, True), closed_form=.5 + math.log((10. ** k + 1) / 2)) for k in range(3, 13)]).to_csv(R / "results/e9_growth.csv", index=False)
