import sys, pathlib, math; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
import numpy as np, itertools
from fracturing import theory as th, memory as me, machine as mc, programs as pg
from experiments import e4_cart
def test_capacity_below_square(): r = np.linspace(0, 1, 1001); c = th.cell_capacity(r); assert (c <= r ** 2 + 1e-12).all() and (c >= r ** 2 / (2 * math.log(2)) - 1e-12).all()
def test_cut_bound_closed_form(): assert all(abs(th.cut_bound(b, 10 ** 12) - th.cut_bound(b)) < 1e-2 for b in (.75, 1., 2.))
def test_sorted_pairing_is_extreme():
    f = lambda x: (1. + x) ** -1.2; a, b = [0, 1, 4, 7], [1, 2, 3, 9]; s = sum(f(x + y) for x, y in zip(a, b)); assert all(sum(f(x + y) for x, y in zip(a, p)) <= s + 1e-12 for p in itertools.permutations(b))
def test_information_bound_small_memory():
    """Exact information kept by one bit in r copies under the best case ages 1, 3, 5, ... stays below the bound."""
    for beta in (.3, .5, .8):
        for r in (1, 3, 7):
            q = [(1 + float(th.rho(1 + 2 * i, beta))) / 2 for i in range(r)]; I = 0
            for y in itertools.product((0, 1), repeat=r): p1 = np.prod([a if v else 1 - a for a, v in zip(q, y)]); p0 = np.prod([1 - a if v else a for a, v in zip(q, y)]); m = (p0 + p1) / 2; I += .5 * (p1 * math.log2(p1 / m) + p0 * math.log2(p0 / m))
            assert I <= th.cut_bound(beta, r)
def test_majority_hoeffding(): assert all(th.majority_error(r, p) <= math.exp(-r * p * p / 2) + 1e-300 for r in (1, 11, 101, 1001) for p in (.05, .2, .7))
def test_design_equation():
    for b in (.1, .25): r, G = me.solve_level(256, 3, 50, b, 30.); assert r >= 2 * 30 * (1 + 2 * G) ** (2 * b) and G >= 4 * 3 * 50 * 256 * r * .99
def test_no_design_at_critical_order(): assert me.solve_level(256, 1, 32, .5, 30.) is None and me.solve_level(256, 1, 32, .6, 30.) is None
def test_programs_on_perfect_tape():
    D = mc.design(6, .1, 30.); r = mc.run(pg.BB4, "A", [], D, off=100, ideal=True, want_tape=True); assert (r["steps"], r["halt"], int((r["tape"] == 1).sum())) == (107, "H", 13)
def test_palindromes_on_forgetting_memory():
    g = np.random.default_rng(1); D = [mc.design(6, .2, 40.), mc.design(6, .2, 40., [0, 3, 6])]
    for i in range(40):
        w = g.integers(1, 3, 20)
        if i % 2: w[10:] = w[:10][::-1]
        for d in D: assert (mc.run(pg.PAL, "A", w, d, off=50, seed=i)["halt"] == "Y") == bool((w == w[::-1]).all())
def test_counter_value(): 
    D = mc.design(6, .1, 40., [0, 3, 6]); t = dict(pg.CNT); t["S", 3] = (3, 1, "I"); r = mc.run(t, "S", pg.counter_tape(6), D, off=30, want_tape=True); s = mc.run(t, "S", pg.counter_tape(6), D, off=30, want_tape=True, ideal=True); assert r["halt"] == "H" and r["steps"] == s["steps"] and (r["tape"] == s["tape"]).all()
def test_memory_reads_back(): D = mc.design(12, .2, 40., [0, 4, 8, 12]); assert mc.work(D, 4096, 20000)[0] == 0
def test_noise_reaches_the_program():
    D = mc.design(8, .2, 40., [0, 4, 8]); D["pe"] = np.full(3, .01); assert mc.work(D, 256, 5000)[0] > 0
def test_cart_counts_exactly(): d = np.random.default_rng(2).integers(0, 2, 100).astype(np.int8); assert e4_cart.one(d, 7, 101, .02, 5)[0] == d.sum()
def test_lower_bound_of_cut_theorem():
    for b in (.1, .5, .8): s = th.cell_capacity(th.rho(1 + 2 * np.arange(1000), b)).sum(); assert th.cut_bound(b, 1000) / (2 * math.log(2)) <= s <= th.cut_bound(b, 1000)
def test_exact_information_below_bound():
    from experiments import e7_exact_cut as e
    g = np.random.default_rng(3)
    for i in range(20): nq = int(g.integers(1, 5)); I, n = e.information(e.machine(g, nq), .3, 3, 3); assert I <= math.log2(nq) + (th.cut_bound(.3, n) if n else 0) + 1e-9
def test_turning_head_reaches_capacity_sum():
    from experiments import e7_exact_cut as e
    I, n = e.information(e.turning(3), .3, 3, 3); assert n == 3 and abs(I - th.cell_capacity(th.rho(1 + 2 * np.arange(3), .3)).sum()) < 1e-9
def test_exponential_store(): t = 50.; assert abs(np.exp(-2 * (1 + 2 * np.arange(10 ** 4)) / t).sum() - 1 / (2 * math.sinh(2 / t))) < 1e-9 < t / 4
def test_message_identity_against_retention():
    """One noisy symbol per cell, integrated over the Gamma variable, gives the retention at the full age for all admissible a, b, d."""
    from fracturing import message as ms, loss as ls
    for beta in (.25, .5, .6):
        for kind in ls.KINDS:
            f = ms.message_first(kind, beta)
            for d in (0, 1, 3):
                A0, B0, D = ms.corner(d)
                for a in range(A0, A0 + 4):
                    for b in range(B0, B0 + 4):
                        for x in (0, 1): r = ls.read_law(kind, x, float(th.rho(a + b, beta))); m = f(d, x, a, b); assert all(abs(r.get(s, 0) - m.get(s, 0)) < 1e-12 for s in set(r) | set(m))
def test_message_lemma_on_random_machines():
    from experiments import e9_message as e
    from fracturing import message as ms
    g = np.random.default_rng(11)
    for kind in ("silent", "erasure", "onesided"): r = e.lemma(kind, .6, 2, 3, 3, g, ms.message_first(kind, .6), 10); assert r["largest_tv"] < 1e-12 and r["message_largest"] <= r["bound"] + 1e-9
def test_message_constants():
    from fracturing import loss as ls
    s = lambda a, n: float(th.rho(1, 1 - a)) ** 2 + 2 * sum(float(th.rho(2 * d, 1 - a)) ** 2 for d in range(1, n + 1)); assert abs(ls.message_bound("silent", .6, 500) - s(.4, 500)) < 1e-9 and abs(ls.message_bound("silent", .6, None) - 4.7507) < 1e-3
    c = float(th.cell_capacity(th.rho(1, .6))) + 2 * float(th.cell_capacity(th.rho(2. * np.arange(1, 2001), .6)).sum()); assert abs(c - ls.message_bound_capacity(.6, 2000)) < 1e-9; assert abs(ls.message_bound_capacity(.9) - ls.message_bound_capacity(.9, 10 ** 7)) < 1e-4
def test_capacities_of_other_losses():
    from fracturing import loss as ls
    for k in (.001, .1, .5, .93):
        p = np.linspace(1e-6, 1 - 1e-6, 20001); H = lambda u: -u * np.log2(u) - (1 - u) * np.log2(1 - u); assert abs(float(ls.z_capacity(k)) - (H(p * k) - p * H(k)).max()) < 1e-6; assert k < ls.ternary_capacity(k) <= k * math.log2(3)
def test_loss_that_leaves_a_trace_has_a_design_below_one_half():
    from fracturing import loss as ls
    r = ls.copies_needed("erasure", .6, 16, 20.); assert 1.6e6 < r < 1.8e6 and r >= 20 * (1 + 96 * r) ** .6 and ls.copies_needed("silent", .6, 16, 20.) is None
def test_sweeping_memory_matches_prediction():
    from experiments import sweeping as sw
    from fracturing import loss as ls
    for kind, S, r, b, T in (("silent", 8, 37, .1, 100), ("erasure", 2, 337, .6, 20), ("onesided", 2, 85, .6, 20)): n = sw.run(kind, S, r, b, T, 2000, 5)[0]; p = sw.predicted_success(kind, S, r, b, T); assert abs(n / 2000 - p) < 4 * math.sqrt(p * (1 - p) / 2000)
    a = sw.ages(4, 5); assert a.max() < 6 * 20 and (a[1, 0] == [1, 3, 5, 7, 9]).all()
def test_count_law():
    from fracturing import loss as ls
    from scipy.stats import binom
    assert np.abs(ls.count_law(np.full(301, .3)) - binom.pmf(np.arange(302), 301, .3)).max() < 1e-12; lo, hi = ls.wilson(8, 10); assert abs(lo - .4902) < 1e-3 and abs(hi - .9433) < 1e-3
def test_two_level_memory(): D = mc.design(12, .2, 40., [6, 12]); assert mc.work(D, 4096, 5000)[0] == 0
def test_gap_factors_multiply():
    import pandas as pd
    f = pathlib.Path(__file__).resolve().parents[1] / "results/e16_gap.csv"
    if not f.exists(): pytest.skip("run experiments/e16_gap.py first")
    d = pd.read_csv(f); assert np.allclose(d.square_against_capacity * d.sweep_age * d.repetition_factor, d.gap)
def test_nearest_bound():
    from fracturing import loss as ls
    for kind, e, f in (("silent", 2, 1.), ("onesided", 1, 1.), ("erasure", 1, math.log2(3))):
        for N in (1, 2, 5, 100): d = [math.ceil(i / 2) for i in range(N)]; assert abs(ls.nearest_bound(kind, .6, N) - f * sum(float(th.rho(max(2 * x, 1), .6)) ** e for x in d)) < 1e-9
        assert ls.nearest_bound(kind, .3, 5001, True) <= ls.nearest_bound(kind, .3, 5001)
    F = lambda a, N: 4 ** (a - 1) + ((N + 1) ** (2 * a - 1) - 2 ** (2 * a - 1)) / (2 * a - 1)
    for a in (.4, .75, .9): x = ls.nearest_bound("silent", 1 - a, 10 ** 9); assert .97 * F(a, 10 ** 9) < x <= F(a, 10 ** 9) * (1 + 1e-6)
def test_cut_bound_in_capacity_form():
    from experiments import e7_exact_cut as e
    I, n = e.information(e.turning(3), .5, 3, 3); assert abs(I - e.capacity_bound(1, .5, n)) < 1e-9
    g = np.random.default_rng(5)
    for i in range(10): nq = int(g.integers(1, 5)); I, n = e.information(e.machine(g, nq), .5, 3, 3); assert I <= e.capacity_bound(nq, .5, n) + 1e-9
def test_halves_problem():
    """Exact outcome probabilities agree with step-by-step runs, and a loss with a trace never turns a NO word into YES."""
    from experiments import e18_halves as e
    g = np.random.default_rng(1); rt = th.rho(np.arange(9000), .6).tolist()
    for kind in ("onesided", "silent"):
        for m in (0, 16, 48, 56):
            p = e.exact(kind, .6, 32, m); assert abs(sum(p) - 1) < 1e-12; X = [e.simulate(kind, .6, 32, m, g, rt)[0] for _ in range(1500)]; assert abs(X.count("YES") / 1500 - p[0]) < 4.5 * math.sqrt(p[0] * (1 - p[0]) / 1500) + 1e-12
            if kind == "onesided" and m > 32: assert p[0] == 0
def test_recorded_evidence_agrees_with_the_decodings():
    from experiments import sweeping as sw
    for k in ("silent", "erasure", "onesided"):
        a, bad = sw.evidence(k, 2, 337, .6, 20, 100, 4); assert len(a) == 4000 and bad == sw.run(k, 2, 337, .6, 20, 100, 4)[1]
        if k == "silent": assert (a < 0).sum() == bad and (a % 2 == 1).all()
        if k == "erasure": assert a.min() >= 0 and 0 < bad <= (a == 0).sum()
        if k == "onesided": assert (a == 0).sum() >= bad and (a == -1).sum() > 1000
def test_future_record_is_complete():
    """The enumerated record holds state, input, read bit, written bit, move and next state, so it determines the path of the machine."""
    from experiments import e7_exact_cut as e
    M = e.machine(np.random.default_rng(4), 3); L = e.grow(M, .3, [((), 1., 0, 0, {})], 3, 0); assert abs(sum(x[1] for x in L) - 1) < 1e-12
    for rec, p, q, x, c in L: assert rec[-1][5] == q and sum(s[4] for s in rec) == x and all(a[5] == b[0] for a, b in zip(rec, rec[1:]))
def test_biased_coin_and_copies_of_the_marks():
    from experiments import e20_other_losses as e, e18_halves as h
    n = e.run_biased(.7, 4, 41, .1, 20, 2000, 77)[0]; p = e.predicted_biased(.7, 4, 41, .1, 20); assert abs(n / 2000 - p) < 4 * math.sqrt(p * (1 - p) / 2000)
    for m in (0, 32, 96, 112):
        a, b = e.exact_halves("onesided", .6, 64, m, 1), h.exact("onesided", .6, 64, m); assert max(abs(x - y) for x, y in zip(a, b)) < 1e-12
        a = e.exact_halves("onesided", .6, 64, m, 4); assert abs(sum(a) - 1) < 1e-12 and (m <= 32 or a[0] == 0)
