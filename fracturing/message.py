"""The tape as a message: one noisy symbol per cell replaces the whole past (message lemma), for the three kinds of loss.

Geometry of a cut between step T and step T+1, with the head over cell p at step T+1. A cell at distance d from p was last accessed a >= d-1 steps before
T and is first accessed again at step T+b with b >= d+1, so its age a+b is at least D = 2d (for d = 0: a >= 0, b >= 1, D = 1). With
L ~ Gamma(shape beta, rate 1+D), E[exp(-L(a-A0)) exp(-L(b-B0))] rho(D) = rho(a+b), where A0+B0 = D. The past therefore sends, for each cell, its bit with
probability rho(D) exp(-L(a-A0)) and a lost symbol otherwise; the future keeps the symbol at its first access with probability exp(-L(b-B0))."""
import math, numpy as np
from scipy.special import roots_genlaguerre
from .theory import rho
from .loss import read_law
def corner(d): d = abs(d); return (d - 1, d + 1, 2 * d) if d else (0, 1, 1)                      # A0, B0, D
def random_machine(g, nq, nu=2): return dict(nu=nu, access=g.random((nq, nu)) < .85, move=g.integers(-1, 2, (nq, nu, 4)), write=g.integers(0, 2, (nq, nu, 3)), nxt=g.integers(0, nq, (nq, nu, 4)))
def step(M, law, L):
    """One step of every branch in L = [(record, probability, state, position, cells)]; cells maps a position to (bit, time). law(x, cells) is the law of a read."""
    N = []
    for rec, p, q, x, c, t in L:
        for u in range(M["nu"]):
            if not M["access"][q, u]: N.append((rec + ((u, 3),), p / M["nu"], int(M["nxt"][q, u, 3]), x + int(M["move"][q, u, 3]), c, t + 1)); continue
            for b, pr in law(x, c, t + 1).items():
                if pr > 0: d = dict(c); d[x] = (int(M["write"][q, u, b]), t + 1); N.append((rec + ((u, b),), p / M["nu"] * pr, int(M["nxt"][q, u, b]), x + int(M["move"][q, u, b]), d, t + 1))
    return N
def past(M, kind, beta, T):
    """Law of the configuration (state, ((distance, bit, a), ...)) after T steps from an unwritten tape."""
    law = lambda x, c, t: read_law(kind, *((c[x][0], float(rho(t - c[x][1], beta))) if x in c else (None, 0.))); L = [((), 1., 0, 0, {}, 0)]
    for _ in range(T): L = step(M, law, L)
    G = {}
    for rec, p, q, x, c, t in L: k = (q, tuple(sorted((y - x, b, T - s) for y, (b, s) in c.items()))); G[k] = G.get(k, 0.) + p
    return G
def future(M, kind, beta, conf, T, first):
    """Law of the future record. first(d, x, a, b) is the law of the first read of a cell that was written before the cut."""
    old = {d: (x, a) for d, x, a in conf[1]}
    def law(x, c, t):
        if x in c: return read_law(kind, c[x][0], float(rho(t - c[x][1], beta)))
        return first(x, *old.get(x, (None, 0)), t)
    L = [((), 1., conf[0], 0, {}, 0)]
    for _ in range(T): L = step(M, law, L)
    f = {}
    for r in L: f[r[0]] = f.get(r[0], 0.) + r[1]
    return f
def lost(kind): return {"silent": {0: .5, 1: .5}, "erasure": {2: 1.}, "onesided": {0: 1.}}[kind]
def real_first(kind, beta): return lambda d, x, a, b: read_law(kind, x, float(rho(a + b, beta)) if x is not None else 0.)
def message_first(kind, beta, nodes=60, memo=None):
    """First read through the message, integrated over the public Gamma variable by Gauss-Laguerre quadrature and summed over the transmitted symbol."""
    u, w = roots_genlaguerre(nodes, beta - 1); w = w / w.sum(); memo = {}
    def f(d, x, a, b):
        k = (abs(d), x, a, b)
        if k not in memo:
            A0, B0, D = corner(d); assert a >= A0 or x is None; assert b >= B0; out = {}
            for l, wt in zip(u / (1 + D), w):
                sent = lost(kind) if x is None else read_law(kind, x, float(rho(D, beta)) * math.exp(-l * (a - A0))); keep = math.exp(-l * (b - B0))
                for y, py in sent.items():
                    for v, pv in lost(kind).items(): out[v] = out.get(v, 0.) + wt * py * (1 - keep) * pv
                    out[y] = out.get(y, 0.) + wt * py * keep
            memo[k] = out
        return memo[k]
    return f
def message_information(G, kind, beta, g, draws):
    """I(past ; state, message | public randomness) in bits: exact for each draw of the Gamma variables; returns the values for all draws."""
    K = list(G); P = np.array([G[k] for k in K]); D = sorted({c[0] for k in K for c in k[1]}); base = 3 if kind == "erasure" else 2; nq = max(k[0] for k in K) + 1; V = []
    h = lambda p: -float((p[p > 0] * np.log2(p[p > 0])).sum())
    for _ in range(draws):
        l = {d: g.gamma(beta) / (1 + corner(d)[2]) for d in D}; J = np.zeros((nq, base ** len(D))); hc = 0.
        for k, p in zip(K, P):
            c = {d: (x, a) for d, x, a in k[1]}; v = np.ones(1)
            for d in D:
                w = lost(kind)
                if d in c: A0, B0, Dd = corner(d); w = read_law(kind, c[d][0], float(rho(Dd, beta)) * math.exp(-l[d] * (c[d][1] - A0)))
                w = np.array([w.get(s, 0.) for s in range(base)]); v = np.multiply.outer(v, w).ravel(); hc += p * h(w)
            J[k[0]] += p * v
        V.append(h(J.ravel()) - hc)
    return np.array(V)
def run_protocol(M, kind, beta, conf, T, g):
    """One literal run of the protocol: all Gamma variables and all message symbols are drawn before the future starts; the future sees only state, message and public randomness."""
    pick = lambda w: list(w)[int(np.searchsorted(np.cumsum(list(w.values())), g.random()))] if len(w) > 1 else next(iter(w)); c = {d: (x, a) for d, x, a in conf[1]}; Y, l = {}, {}
    for d in range(-T, T + 1):
        A0, B0, D = corner(d); l[d] = g.gamma(beta) / (1 + D); Y[d] = pick(read_law(kind, c[d][0], float(rho(D, beta)) * math.exp(-l[d] * (c[d][1] - A0))) if d in c else lost(kind))
    q, x, new, rec = conf[0], 0, {}, ()
    for t in range(1, T + 1):
        u = int(g.integers(M["nu"]))
        if not M["access"][q, u]: b = 3
        elif x in new: b = pick(read_law(kind, new[x][0], float(rho(t - new[x][1], beta))))
        else: b = Y[x] if g.random() < math.exp(-l[x] * (t - corner(x)[1])) else pick(lost(kind))
        if b != 3: new[x] = (int(M["write"][q, u, b]), t)
        rec += ((u, b),); x += int(M["move"][q, u, b]); q = int(M["nxt"][q, u, b])
    return rec
