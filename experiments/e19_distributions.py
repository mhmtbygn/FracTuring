"""Values behind the violin plots: one number per machine and one number per decoding.

Machines: information over the capacity bound, stored by e7 for each of the 10,000 random machines. Machines that carry no information at all (ratio zero, or no
bound at all: one state and no cell) are counted and left out of the violins. Decodings: the sweeping memory of e10 at alpha = 0.4, S = 4, at the size designed for
a loss with a trace; every cell is simulated. The evidence is the number of votes for the stored bit minus the votes against it (silent loss) or the number of
copies seen to have survived (erasure; one-sided loss with a stored one). A silent decoding is wrong when the evidence is negative; the other two can only fail when
it is zero. The first block after each turn of
the head has only just been written and is left out in the same way for all three losses, so 3 of the 4 blocks of every sweep are shown."""
import sys, pathlib; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import numpy as np, pandas as pd
from fracturing import loss as ls
from experiments import sweeping as sw
def summary(v, **k): q = np.percentile(v, [25, 50, 75]); return dict(k, n=len(v), lowest=v.min(), q1=q[0], median=q[1], q3=q[2], highest=v.max())
if __name__ == "__main__":
    d = pd.read_csv(R / "results/e7_exact_cut.csv"); d = d[d.kind == "random"]; rows = []
    for a in (.9, .75, .5, .4): z = d[d.alpha == a]; v = z[z.information > 1e-12].ratio_capacity.to_numpy(); rows.append(summary(v, panel="machines", group=f"{a:g}", left_out=len(z) - len(v), wrong=np.nan))
    S, T, runs, r = 4, 20, 200, ls.copies_needed("erasure", .6, 4, 8.) | 1; out = []
    for i, k in enumerate(ls.KINDS):
        v, bad = sw.evidence(k, S, r, .6, T, runs, 1900 + i); every = v; v = v.reshape(-1, S)[:, 1:].ravel(); w = v[v >= 0] if k == "onesided" else v
        if k == "silent": assert (every < 0).sum() == bad; bad = int((v < 0).sum())
        else: assert bad <= (every == 0).sum()
        rows.append(summary(w, panel="decodings", group=k, left_out=len(every) - len(w), wrong=bad)); out.append(pd.DataFrame(dict(loss=k, evidence=w)))
    pd.concat(out).to_csv(R / "results/e19_evidence.csv", index=False); d = pd.DataFrame(rows); d["copies"] = np.where(d.panel == "decodings", r, 0); d.to_csv(R / "results/e19_quartiles.csv", index=False); print(d.to_string())
