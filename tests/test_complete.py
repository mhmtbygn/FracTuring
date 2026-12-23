"""Tests of the complete machine: compiled code and transition function access by access, design inequalities, ages, control states, criterion."""
import sys, pathlib, math; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from fracturing import complete as cm
def test_both_versions_make_the_same_accesses():
    """Step, track, cell, bit read and bit written agree in every access; the cart starts one cell to the right of the main head."""
    log = []; a = cm.interpret("BB3", 3, 4, 2, 3, 0., 1, log=log); b, A, _ = cm.compiled("BB3", 3, 4, 2, 3, 0., 1, accesses=10 ** 6); L = np.array(log); w = cm.register_bits(2, 3)
    assert a["correct"] and b["correct"] and a["head_steps"] == b["head_steps"] and L.shape == A.shape; assert (L[:, [0, 1, 2, 4]] == A[:, [0, 1, 2, 4]]).all()
    first = L[:w * 3]; assert (first[:, 1] == cm.CART).all() and first[:, 2].tolist() == [1 + 4 * j + i for j in range(w) for i in range(3)] and first[0, 0] == 2
    main = L[L[:, 1] == cm.MAIN]; assert main[0, 2] == 0; q = L[(L[:, 0] > main[0, 0]) & (L[:, 1] == cm.CART)]; assert q[:3, 2].tolist() == [1, 2, 3]              # the first pass reads the cells that the start has written
def test_every_read_of_the_cart_finds_a_written_cell():
    log = []; cm.interpret("BB3", 3, 4, 2, 5, 0., 3, log=log); w = cm.register_bits(2, 3); L = np.array(log); c = L[L[:, 1] == cm.CART]; start, rest = c[:w * 5], c[w * 5:]; seen = set(start[:, 2])
    for group in np.split(rest, len(rest) // 10): r, v = group[:5], group[5:]; assert set(r[:, 2]) <= seen; seen |= set(v[:, 2])
def test_designs_satisfy_both_inequalities():
    for T, sb, b in ((21, 3, .01), (21, 3, .05), (107, 4, .05), (21, 3, .1), (2 ** 20, 10, .25)):
        k, r1, w = cm.sizes(T, sb, b); S, r = 2 ** sb, 2 ** k; assert w == 2 * k + 1 + 2 * sb and r1 % 2 == 1 and r1 >= cm.cart_rhs(T, S, r, w, r1, b, .01) and r >= cm.tape_rhs(T, S, r, w, r1, b, .01)
def test_ages_and_decisions_stay_below_the_bounds():
    for nm, sb, st, T, k, r1 in (("BB3", 3, 4, 21, 3, 5), ("BB4", 4, 10, 107, 4, 3)):
        d, _, L = cm.compiled(nm, sb, st, k, r1, 0., 5, decisions=10 ** 7); w = cm.register_bits(k, sb); g = cm.pass_bound(w, r1); S, r = 2 ** sb, 2 ** k; assert d["correct"]
        kind, age, slope, n = L[:, 0], L[:, 2], L[:, 3], L[:, 4]; m = np.where(kind == 4, r, r1); old = np.maximum(age, age + slope * (m - 1)); cart = kind < 4
        assert old[cart].max() < g and old[~cart].max() < 6 * S * r * g and n[cart].sum() <= cm.decodings(T, S, r, w) and n[~cart].sum() <= (T + 1) * S
def test_number_of_control_states():
    from experiments import e13_control_size as e
    cf = e.coefficients(); assert max(e.stationary()[0].values()) <= 2
    for k, sb, r1 in ((2, 2, 3), (3, 2, 5), (4, 2, 9)): assert cm.search(k, sb, r1) == cm.state_count(k, sb, r1) == e.formula(cf, k, sb, r1)
    assert e.formula(cf, 9, 13, 101) == cm.state_count(9, 13, 101)
def test_criterion_checks_steps_and_reported_bits():
    """A run with a wrong number of steps or a wrong bit is not correct, in both versions."""
    a = cm.compiled("BB3", 3, 4, 7, 97, .05, 3); assert a["correct"] and a["halted"] == 1 and a["steps_right"] and a["tape_right"]
    for f in (cm.compiled, cm.interpret): x = f("BB3", 3, 4, 3, 3, .3, 5); assert x["correct"] == (x["halted"] == 1 and x["steps_right"] and x["tape_right"]) and not x["correct"]
def test_seeds_give_different_runs():
    """The seeds 2m and 2m + 1 give one stream, so the scripts use odd seeds only."""
    a = [cm.compiled("BB3", 3, 4, 6, 25, .05, s) for s in (7000, 7001, 7003, 7005, 7007, 7009, 7011)]; k = [(x["head_steps"], x["simulated_steps"]) for x in a]; assert k[0] == k[1] and len(set(k)) > 2
    try: cm.distinct([4, 5]); assert False
    except AssertionError as x: assert "same stream" in str(x)
def test_gamma_mixture_follows_the_power_law():
    from experiments import e5_ladder as e
    h = np.r_[0., np.logspace(-1, 6, 500)]
    for b in (.05, .25, .6): x, w = e.gamma_mixture(b); assert abs(w.sum() - 1) < 1e-12 and len(x) == 61 and np.abs(e.keep(x, w, h) * (1 + h) ** b - 1).max() < 2e-5
    x, w = e.power_mixture(.1); h = np.logspace(1, 6, 500); assert .12 < np.abs(e.keep(x, w, h) * (1 + h) ** .1 - 1).max() < .13                                   # the slope alone does not give the law
def test_merged_enumeration_agrees_with_the_full_one():
    from experiments import e23_deep_cut as d, e7_exact_cut as e
    g = np.random.default_rng(8)
    for i in range(8): nq = 1 + i % 4; M = e.machine(g, nq); I, n = e.information(M, .4, 4, 4); J = d.information(M, .4, 4, 4); assert abs(I - J[0]) < 1e-9
    I, n, _, _ = d.information(e.turning(6), .25, 6, 6); assert n == 6 and abs(I - e.capacity_bound(1, .25, 6)) < 1e-9
def test_bound_near_the_critical_order():
    from experiments import e21_near_critical as e
    from fracturing import theory as th
    for a in (.45, .49, .5, .51, .55): assert abs(e.bound(a, math.log(1e6)) / float((th.rho(1 + 2 * np.arange(10 ** 6), 1 - a) ** 2).sum()) - 1) < 1e-6
def test_small_unit_with_one_port():
    """The port schedule needs the steps of the design, no word is wrong and no copy is read at an age above two refresh periods."""
    from experiments import e24_port_example as e
    w, r, G, ages, refs, prog, T, bad, L = e.run(ops=60, seed=9)
    assert bad == 0 and abs(prog + refs.sum() - T) <= 1 and (ages <= 2 * np.array(G)).all(); h = L[(L.level == 0) & (L.write == 0)]
    assert len(h) and (abs(h.port_steps - 4 * w * r[0]) <= 1).all()
