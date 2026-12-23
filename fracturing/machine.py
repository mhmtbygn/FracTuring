"""Runs a program on a perfect tape, on a flat memory or on the fractal memory (compiled core)."""
import ctypes as C, numpy as np
from ._c import lib
from .memory import solve_level
from .theory import rho, majority_error
L_ = lib("machine"); L_.run.restype = L_.work.restype = C.c_int64
P = lambda a, t: a.ctypes.data_as(C.POINTER(t)) if a is not None else None
def design(K, beta, L, levels=None, v=32):
    """levels: log2 sizes, last one K; None gives the flat memory. Returns None when no finite redundancy exists."""
    fr = levels is not None; lg = np.array(levels if fr else [K], np.int32); w = v + (K + 2 if fr else 0); s = [solve_level(2 ** int(k), len(lg), w, beta, L) for k in lg]
    if None in s: return None
    r, G = [np.array(z, float) for z in zip(*s)]; pe = np.array([majority_error(int(a), rho(2 * b, beta)) for a, b in zip(r, G)])
    return dict(K=K, v=v, w=w, fr=int(fr), lg=lg, r=r, G=G, pe=pe, cells=float(np.sum(2.0 ** lg * w * r)))
def _head(D): return [D["K"], D["v"], D["w"], D["fr"], len(D["lg"]), P(D["lg"], C.c_int32), P(D["r"], C.c_double), P(D["G"], C.c_double), P(D["pe"], C.c_double)]
def compile_(tab, start):
    halts = {"H": -1, "Y": -2, "N": -3}; ns = 1 + max(max(s, a[0]) for (q, s), a in tab.items()); Q = [start] + sorted({q for q, s in tab} - {start}); ix = {q: i for i, q in enumerate(Q)}; T = np.full((len(Q), ns, 3), 999, np.int32)
    for (q, s), (a, d, n) in tab.items(): T[ix[q], s] = a, d, halts[n] if n in halts else ix[n]
    return T, ns
def run(tab, start, tape, D, off=0, max_steps=10 ** 9, seed=1, ideal=False, want_tape=False):
    T, ns = compile_(tab, start); T = np.ascontiguousarray(T); tp = np.asarray(tape if len(tape) else [0], np.int32); t = C.c_double(); b = C.c_int64(); h = C.c_int32(); hits = np.zeros(len(D["lg"]), np.int64); out = np.zeros(2 ** D["K"] * D["v"] // 2, np.int32) if want_tape else None
    st = L_.run(*_head(D), ns, P(T, C.c_int32), P(tp, C.c_int32), len(tape), C.c_int64(off), C.c_int64(max_steps), C.c_uint64(seed), int(ideal), C.byref(t), C.byref(b), P(hits, C.c_int64), P(out, C.c_int32), C.byref(h))
    return dict(steps=st, port=t.value, bad=b.value, halt={-1: "H", -2: "Y", -3: "N"}.get(h.value, "crash"), hits=hits, tape=out)
def work(D, u, nop=20000, pw=.5, seed=1):
    t = C.c_double(); hits = np.zeros(len(D["lg"]), np.int64); bad = L_.work(*_head(D), C.c_int64(u), C.c_int64(nop), C.c_double(pw), C.c_uint64(seed), C.byref(t), P(hits, C.c_int64)); return bad, t.value / nop, hits
