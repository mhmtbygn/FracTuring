"""Design equations of the memory unit with one access port.

Even port slots serve the program, odd slots serve refresh and are shared equally by the n levels, so a level of m words of w bits with r copies is
refreshed every G = 4 n w m r steps. A design needs r >= 2 L (1 + 2 G)^(2 beta), where exp(-L) is the wanted error of one bit read. The two conditions
have a finite solution for every m only if beta < 1/2. All copies of a bit are written and read in the same order, so they share one age.
"""
import numpy as np
from .theory import odd
def solve_level(m, n, w, beta, L, cap=1e15):
    r = 1.0
    for _ in range(100000):
        G = 4 * n * w * m * r; q = odd(2 * L * (1 + 2 * G) ** (2 * beta))
        if q <= r: return int(r), G
        r = float(q)
        if r > cap: return None
    return None
