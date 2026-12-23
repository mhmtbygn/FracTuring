"""Runs of the compiled sweeping memory and its exact failure probability."""
import ctypes as C, math, numpy as np
from fracturing._c import lib
from fracturing.loss import KINDS, block_error, wilson
def run(kind, S, r, beta, sweeps, runs, seed):
    f = lib("sweep").sweep; f.restype = C.c_int64; bad, st = C.c_int64(), C.c_double(); n = f(KINDS.index(kind), C.c_int64(S), C.c_int64(r), C.c_double(beta), C.c_int64(sweeps), C.c_int64(runs), C.c_uint64(seed), None, C.byref(bad), C.byref(st)); return n, bad.value, st.value
def ages(S, r):
    f = lib("sweep").sweep; f.restype = C.c_int64; a = np.zeros(2 * S * r, np.int64); f(0, C.c_int64(S), C.c_int64(r), C.c_double(.1), C.c_int64(2), C.c_int64(1), C.c_uint64(1), a.ctypes.data_as(C.POINTER(C.c_int64)), C.byref(C.c_int64()), C.byref(C.c_double())); return a.reshape(2, S, r)
def predicted_success(kind, S, r, beta, sweeps):
    """Probability that all S * sweeps decodings are right. The ages are fixed by the schedule and the losses are independent; every sweep after the first has the same ages."""
    a = ages(S, r); p = [[block_error(kind, a[k, s], beta) for s in range(S)] for k in (0, 1)]
    if kind == "onesided":                                               # a stored zero is never lost, a stored one must survive every sweep; the turn alternates between the ends
        out = 1.
        for s in range(S):
            q = math.prod(1 - 2 * p[min(k, 1)][S - 1 - s if k % 2 == 0 else s] for k in range(sweeps)); out *= .5 * (1 + q)
        return out
    l = lambda v: sum(math.log1p(-x) if x < 1 else -math.inf for x in v); return math.exp(l(p[0]) + (sweeps - 1) * l(p[1]))
def evidence(kind, S, r, beta, sweeps, runs, seed):
    """Evidence of every decoding, in the order of time; see record() in csrc/sweep.c. The runs are those of run() with the same arguments."""
    a = np.zeros(S * sweeps * runs, np.int32); l = lib("sweep"); l.record.restype = None; l.record(a.ctypes.data_as(C.POINTER(C.c_int32)))
    try: bad = run(kind, S, r, beta, sweeps, runs, seed)[1]
    finally: l.record(None)
    return a, bad
