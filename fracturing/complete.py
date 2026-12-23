"""The complete machine: design inequalities, transition function, interpreter, compiled runs and the exact number of control states.

`Program.delta(c, b)` maps a control state c (a tuple of small integers) and the bit b that is read to (track, bit to write, move, next control state).
`Program.report(c)` is the output of the control: None, or ("step",) when a simulated step has been carried out, or ("bit", direction, value) in the output
sweep. The interpreter knows nothing else about the algorithm: it holds two forgetting tracks and one control state, and accesses at most one cell of one
track in a step. Everything that is larger than the control lives on the cart track. csrc/complete.c carries out the same steps; tests/test_complete.py
compares the two access by access."""
import ctypes as C, math, numpy as np
from ._c import lib
from . import programs as pg
MAIN, CART, PASS = 0, 1, 2
FOLLOW = 2                                                               # request: the block number takes the overflow of the place in the same pass
P = lambda a, t: a.ctypes.data_as(C.POINTER(t))
# ---------------------------------------------------------------- programs and design
def table(p):
    Q = sorted({q for q, s in p}); T = np.zeros((len(Q), 2, 3), np.int32)
    for (q, s), (a, d, n) in p.items(): T[Q.index(q), s] = a, d, -1 if n == "H" else Q.index(n)
    return T
def perfect(T, S, start, cap=10 ** 6):
    """Number of steps and final tape on a perfect tape of S cells."""
    x = np.zeros(S, int); h, q, n = start, 0, 0
    while n < cap:
        a, d, m = T[q, x[h]]; x[h] = a; n += 1
        if m < 0: return n, x
        h += d; assert 0 <= h < S; q = m
def register_bits(k, sb): return 2 * k + 1 + 2 * sb
def pass_bound(w, r1): return 4 * w * (r1 + 1)                           # g: steps of one pass, and largest age of a copy on the cart
def decodings(T, S, r, w): return w * ((3 * T + 4) * S * r + T + 1)      # M: majority decisions on the cart
def cart_rhs(T, S, r, w, r1, beta, eps): return 2 * math.log(2 * decodings(T, S, r, w) / eps) * (1 + pass_bound(w, r1)) ** (2 * beta)
def tape_rhs(T, S, r, w, r1, beta, eps): return 2 * math.log(2 * (T + 1) * S / eps) * (1 + 6 * S * r * pass_bound(w, r1)) ** (2 * beta)
def sizes(T, sb, beta, eps=.01):
    """Smallest k (r = 2^k, k >= 2) and odd r1 >= 3 that satisfy the two design inequalities."""
    S = 2 ** sb; k = 2
    while True:
        w = register_bits(k, sb); r = 2 ** k; q = 3.
        while True:                                                      # least fixed point from below, then the next odd number
            y = max(3., cart_rhs(T, S, r, w, q, beta, eps))
            if y <= q * (1 + 1e-13): break
            q = y
        r1 = 2 * math.ceil((q - 1) / 2 - 1e-9) + 1
        while r1 < cart_rhs(T, S, r, w, r1, beta, eps): r1 += 2
        if r >= tape_rhs(T, S, r, w, r1, beta, eps): return k, r1, w
        k += 1
def distinct(seeds):
    """The generator of the C code is xorshift64* and starts from seed | 1, so the seeds 2m and 2m + 1 give the same run."""
    assert len({s | 1 for s in seeds}) == len(seeds), "two seeds give the same stream"; return seeds
# ---------------------------------------------------------------- transition function
class Program:
    """Control states: ("S",) first step; ("I", j, i) writes copy i of register bit j; ("J", j, i) walks back; ("M", outer) one step on the main track;
    ("R" / "W" / "T" / "B", outer, call, j, i, m, f) reading, writing, walking to the next group, walking back during a pass; ("H",) halted.
    outer = (q, direction, phase, new bit, head move, overflow flag, report); q >= 0 state of the simulated machine, -1 halted, -2 output sweep.
    phase: 0 reading, 1 first pass of the return, 2 other passes of the return, 3 writing, 4 turning, 5 blank sweep, 6 turning after the blank sweep.
    call = (dl, pinc, cinc, crst, bd, hd); f = running flags of one pass."""
    def __init__(s, tab, k, sb, r1, start=0): s.tab, s.k, s.sb, s.r1, s.w, s.start = tab, k, sb, r1, register_bits(k, sb), start
    def value(s, j): return s.start >> ((j - 2 * s.k - 1) // 2) & 1 if j > 2 * s.k and (j - 2 * s.k - 1) % 2 else 0
    def kind(s, j):
        """Class of register bit j. The update of the flags depends on j only through this class."""
        k = s.k
        if j < k: return "place"
        if j <= 2 * k: q = j - k; return ("first " if q == 0 else "") + ("low" if q < k - 1 else "second" if q == k - 1 else "top")
        return "head" if (j - 2 * k - 1) % 2 else "block"
    @staticmethod
    def bit(kind, v, call, f):
        dl, pinc, cinc, crst, bd, hd = call; ca, cc, cb, ch, low, sec, top, e, lb = f
        if kind.startswith("first ") and bd == FOLLOW: cb = ca
        kind = kind.removeprefix("first ")
        if kind == "place": y = v ^ ca; ca &= v
        elif kind in ("low", "second", "top"):
            y = 0 if crst else v ^ cc; cc = 0 if crst else cc & v
            if kind == "low": low |= y
            elif kind == "second": sec = y
            else: top = y
        elif kind == "block": y = v ^ cb; cb &= v if bd > 0 else 1 - v; lb = y
        else: y = v ^ ch; ch &= v if hd > 0 else 1 - v; e &= int(y == lb)
        return y, (ca, cc, cb, ch, low, sec, top, e, lb)
    @staticmethod
    def call(outer, dl, pinc=0, cinc=0, crst=0, bd=0, hd=0): return ("R", outer[:4] + (0, outer[5], None), (dl, pinc, cinc, crst, bd, hd), 0, 0, 0, (pinc, cinc, int(bd not in (0, FOLLOW)), int(hd != 0), 0, 0, 0, 1, 0))
    @staticmethod
    def report(c): return c[1][6] if c[0] == "M" else None
    def main(s, outer, b):
        q, d, ph, nb, hd, wr, _ = outer
        if ph == 0: return MAIN, b, 1, s.call(outer, d, 1, b)
        if ph == 1: return PASS, None, 1, s.call(outer, -d, 1, 0, 1, d, hd)
        if ph == 2: return PASS, None, 1, s.call(outer, -d, 1)
        if ph == 3: return MAIN, nb, 1, s.call(outer, d, 1)
        if ph == 5: return MAIN, 0, 1, s.call(outer, d, 1, 0, 0, FOLLOW)
        return PASS, None, 1, s.call(outer, -d, 0, 0, 0, -d)             # the two turning passes
    def delta(s, c, b):
        kind, r1 = c[0], s.r1
        if kind == "S": return PASS, None, 1, ("I", 0, 0)
        if kind == "I":
            _, j, i = c
            if i == r1: return PASS, None, 1, ("I", j + 1, 0)
            return CART, s.value(j), 1, ("I", j, i + 1) if i < r1 - 1 or j < s.w - 1 else ("J", s.w - 1, r1)
        if kind == "J": _, j, i = c; return PASS, None, -1, ("J", j, i - 1) if i else ("J", j - 1, r1) if j else ("M", (0, 1, 5, 0, 0, 0, None))
        if kind == "M": return s.main(c[1], b)
        _, outer, call, j, i, m, f = c; dl = call[0]
        if kind == "R":
            m += b
            if i < r1 - 1: return CART, b, 1, ("R", outer, call, j, i + 1, m, f)
            y, f = s.bit(s.kind(j), int(2 * m > r1), call, f); return CART, b, dl, ("W", outer, call, j, r1 - 1, y, f)
        if kind == "W":
            if i > 0: return CART, m, -1, ("W", outer, call, j, i - 1, m, f)
            if j < s.w - 1: return CART, m, 1, ("T", outer, call, j, r1 - 1 - dl, 0, f)
            return CART, m, -1, ("B", outer, call, j - 1, r1, 0, f)
        if kind == "T": return PASS, None, 1, ("T", outer, call, j, i - 1, 0, f) if i > 0 else ("R", outer, call, j + 1, 0, 0, f)
        if i > 0: return PASS, None, -1, ("B", outer, call, j, i - 1, 0, f)
        if j > 0: return PASS, None, -1, ("B", outer, call, j - 1, r1, 0, f)
        return PASS, None, -1, s.after(outer, call, f)
    def after(s, outer, call, f):
        """The pass is complete: choose the next operation from the flags."""
        q, d, ph, nb, hd, wr, _ = outer; over, cb = f[0], f[2]; new = lambda *a: ("M", a)
        if ph == 5: return new(0, 1, 6, 0, 0, 0, None) if cb else new(*outer)
        if ph == 6: return new(0, -1, 0, 0, 0, 0, None)
        if ph == 0:
            if not over: return new(*outer)
            maj = int(f[6] or (f[5] and f[4])); rep = None; hd = 0; nb = maj
            if q == -2: rep = ("bit", d, maj)
            elif q >= 0 and f[7]: a, mv, nx = (int(v) for v in s.tab[q][maj]); nb, hd, q, rep = a, mv if nx >= 0 else 0, nx, ("step",)
            return new(q, d, 1, nb, hd, 0, rep)
        if ph in (1, 2): wr = cb if ph == 1 else wr; return new(q, d, 3 if over else 2, nb, 0, wr, None)
        if ph == 3:
            if not over: return new(*outer)
            if not wr: return new(q, d, 0, 0, 0, 0, None)
            return ("H",) if q == -2 else new(q, d, 4, 0, 0, 0, None)
        return new(-2 if q == -1 else q, -d, 0, 0, 0, 0, None)
def interpret(nm, sb, start, k, r1, beta, seed, cap=6 * 10 ** 8, log=None):
    """Runs the transition function on two decaying tracks with random first contents. The observer counts the reported steps and notes the reported bits."""
    T = table(getattr(pg, nm)); p = Program(T.tolist(), k, sb, r1, start); S, r = 2 ** sb, 2 ** k; N = S * r; g = np.random.default_rng(seed); size = N + p.w * (r1 + 1) + 16; off = 4; X = [[0] * size, [0] * size]; Z = [[None] * size, [None] * size]
    c, x, t, memo, U, ui = ("S",), 0, 0, {}, g.random(1 << 20).tolist(), 0; tb = [(1. + h) ** -beta for h in range(400000)]; steps = 0; bits = []; first = None
    while c[0] != "H" and t < cap and -3 <= x < size - off:
        z = memo.get(c)
        if z is None: z = memo[c] = (p.delta(c, 0), p.delta(c, 1), p.report(c))
        k0 = z[0][0]; b = 0; t += 1
        if z[2]:
            if z[2][0] == "step": steps += 1
            else: bits.append(z[2][1:])
        if k0 != PASS:
            ui += 1
            if ui == 1 << 20: U = g.random(1 << 20).tolist(); ui = 0
            s, v = Z[k0][x + off], X[k0][x + off]; kp = 0. if s is None else tb[t - s] if t - s < 400000 else (1. + t - s) ** -beta; b = v if U[ui] < .5 * (1 + kp) else 1 - v
        _, wr, mv, c = z[b]
        if wr is not None:
            X[k0][x + off] = wr; Z[k0][x + off] = t
            if log is not None: log.append((t, k0, x, b, wr))
        x += mv
    n, y = perfect(T, S, start); out = [b for d, b in bits]; out = out if bits and bits[0][0] > 0 else out[::-1]
    return dict(version="transition function", program=nm, alpha=round(1 - beta, 3), S=S, copies=r, cart_copies=r1, seed=seed, simulated_steps=steps, true_steps=n, halted=int(c[0] == "H"), steps_right=steps == n, tape_right=out == y.tolist(), correct=c[0] == "H" and steps == n and out == y.tolist(), head_steps=t, start_steps=np.nan, visited_states=len(memo))
def compiled(nm, sb, start, k, r1, beta, seed, sweeps=None, accesses=0, decisions=0):
    """One compiled run; the criterion of a correct run is that of `interpret`. With accesses or decisions > 0 the logs are returned as well."""
    T = np.ascontiguousarray(table(getattr(pg, nm))); S = 2 ** sb; m, x = perfect(T, S, start); f = lib("complete").complete; f.restype = None; out = np.full(S, -1, np.int32); I, D = C.c_int64, C.c_double
    no, n, an, dn, st, ac, ss, h = I(), I(), I(), I(), D(), D(), D(), C.c_int32(); A = np.zeros((max(accesses, 1), 5), np.int64); B = np.zeros((max(decisions, 1), 5), np.int64)
    f(k, sb, r1, D(beta), P(T, C.c_int32), start, I(sweeps or 2 * m + 5), C.c_uint64(seed), P(out, C.c_int32), C.byref(no), C.byref(n), C.byref(st), C.byref(ac), C.byref(h), C.byref(ss), P(A, I) if accesses else None, I(accesses), C.byref(an), P(B, I) if decisions else None, I(decisions), C.byref(dn))
    sr, tr = n.value == m, bool(no.value == S and (out == x).all())
    d = dict(version="compiled", program=nm, alpha=round(1 - beta, 3), S=S, copies=2 ** k, cart_copies=r1, seed=seed, simulated_steps=n.value, true_steps=m, halted=h.value, steps_right=sr, tape_right=tr, correct=h.value == 1 and sr and tr, head_steps=st.value, start_steps=ss.value, visited_states=0)
    if accesses or decisions: assert an.value < max(accesses, 1) or not accesses; assert dn.value < max(decisions, 1) or not decisions; return d, A[:an.value], B[:dn.value]
    return d
# ---------------------------------------------------------------- number of control states
def search(k, sb, r1, nm="BB3", start=None):
    """Number of control states that can be reached for some sequence of read bits, by a complete search."""
    p = Program(table(getattr(pg, nm)).tolist(), k, sb, r1, 2 ** sb // 2 if start is None else start); seen = {("S",)}; st = [("S",)]
    while st:
        c = st.pop()
        if c[0] == "H": continue
        for b in (0, 1):
            d = p.delta(c, b)[3]
            if d not in seen: seen.add(d); st.append(d)
    return len(seen)
def state_count(k, sb, r1, nm="BB3", parts=False):
    """The same number without a search over the places on the cart, for every k >= 1, sb >= 1 and odd r1.

    For one operation (outer, call), let F_j be the set of flag values with which group j can be entered. Both majority values are possible in every group, so
    F_{j+1} follows from F_j by one step of a fixed map that depends only on the class of the bit. With j fixed, the states of the pass are
      reading  |F_j| r1 (r1+1)/2,   writing  |G_j| r1 with G_j the pairs (new bit, flags),   walking on  |F_{j+1}| (r1-dl) for j < w-1,
    and walking back takes |F_w| (w-1)(r1+1) states. The set of operations is closed under `after`, which sees only F_w."""
    p = Program(table(getattr(pg, nm)).tolist(), k, sb, r1); w = p.w; seen = {(0, 1, 5, 0, 0, 0, None)}; st = list(seen); calls = {}; H = 0; kinds = [p.kind(j) for j in range(w)]
    while st:
        o = st.pop()
        for b in (0, 1):
            _, _, _, c = p.main(o, b); key = c[1], c[2]
            if key in calls: continue
            F = frozenset({c[6]}); R = G_ = T_ = 0; memo = {}              # the map of a class is evaluated once for each set
            for j in range(w):
                a = kinds[j], F; R += len(F)
                if a not in memo: G = {p.bit(a[0], v, c[2], f) for f in F for v in (0, 1)}; memo[a] = frozenset(f for y, f in G), len(G)
                F, n = memo[a]; G_ += n; T_ += len(F) if j < w - 1 else 0
            calls[key] = R, G_, T_, len(F), c[2][0]
            for f in F:
                d = p.after(c[1], c[2], f)
                if d[0] == "H": H = 1
                elif d[1] not in seen: seen.add(d[1]); st.append(d[1])
    if parts: return dict(operations=len(calls), main=len(seen), R=sum(v[0] for v in calls.values()), W=sum(v[1] for v in calls.values()), T=[sum(v[2] for v in calls.values() if v[4] == d) for d in (1, -1)], B=sum(v[3] for v in calls.values()), H=H)
    n = 1 + w * r1 + w - 1 + w * (r1 + 1) + len(seen) + H                # start: first step, writing, gaps, way back
    return n + sum(R * r1 * (r1 + 1) // 2 + G_ * r1 + T_ * (r1 - dl) + B * (w - 1) * (r1 + 1) for R, G_, T_, B, dl in calls.values())
