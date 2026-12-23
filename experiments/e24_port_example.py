"""A small memory unit with two levels, simulated cell by cell with its port schedule.

Words hold four data bits, two address bits, a valid and a dirty bit. Level 0 has one word, level 1 has four. The copies are the smallest odd numbers that
satisfy both design conditions. The port serves the program in even steps and the two refresh engines in turn in odd steps, so no step is asked
for twice. Reported are the refresh periods, the largest age that was read, the port steps of each kind of operation and the number of wrong words."""
import sys, pathlib, ctypes as C; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing._c import lib
from fracturing.memory import solve_level
V, K, M, BETA, LL = 4, 2, (1, 4), .1, 12.
def run(ops=2000, seed=5, copies=None):
    w = V + K + 2; r = np.array(copies or [solve_level(m, len(M), w, BETA, LL)[0] for m in M], np.int64); G = [4 * len(M) * w * m * int(x) for m, x in zip(M, r)]; P = lambda a: a.ctypes.data_as(C.POINTER(C.c_int64)); f = lib("port").port; f.restype = C.c_int64
    ages, refs, prog, log, T, m = np.zeros(len(M), np.int64), np.zeros(len(M), np.int64), np.zeros(1, np.int64), np.zeros((ops, 5), np.int64), C.c_double(), np.array(M, np.int64)
    bad = f(len(M), V, K, P(m), P(r), C.c_double(BETA), C.c_int64(ops), C.c_double(.5), C.c_uint64(seed), P(ages), P(refs), P(prog), P(log), C.byref(T)); return w, r, G, ages, refs, int(prog[0]), int(T.value), int(bad), pd.DataFrame(log, columns=["address", "write", "level", "written_back", "port_steps"])
if __name__ == "__main__":
    w, r, G, ages, refs, prog, T, bad, L = run(); pd.DataFrame([dict(level=k, words=M[k], word_bits=w, copies=r[k], need=2 * LL * (1 + 2 * G[k]) ** (2 * BETA), refresh_period=G[k], largest_age=ages[k], refresh_steps=refs[k], periods=refs[k] / (2 * w * M[k] * r[k])) for k in range(2)]).to_csv(R / "results/e24_levels.csv", index=False)
    q = L.groupby(["write", "level", "written_back"]).port_steps.agg(["size", "min", "max"]).reset_index(); q["from_design"] = [4 * w * r[0] + (4 * w * r[1] + 4 * w * r[0] + 2 * w * r[0] if x.level else 0) + x.written_back * 2 * w * r[1] + x.write * 2 * w * r[0] for x in q.itertuples()]
    q.to_csv(R / "results/e24_operations.csv", index=False); print(pd.read_csv(R / "results/e24_levels.csv").to_string()); print(q.to_string()); print("steps", T, "program", prog, "refresh", refs.sum(), "wrong", bad); assert abs(prog + refs.sum() - T) <= 1 and (ages <= 2 * np.array(G)).all()
    pd.DataFrame([dict(operations=len(L), port_steps=T, program_steps=prog, refresh_steps=int(refs.sum()), wrong_words=bad)]).to_csv(R / "results/e24_total.csv", index=False)
