import ctypes as C, pathlib, subprocess, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]
def lib(n):
    o = R / "csrc" / f"{n}.so"; s = R / "csrc" / f"{n}.c"
    if not o.exists() or o.stat().st_mtime < s.stat().st_mtime: subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(o), str(s), "-lm"])
    return C.CDLL(str(o))
