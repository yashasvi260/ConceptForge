import numpy as np
runs = DATA["scaling"]["runs"]
budgets = sorted({r["budget"] for r in runs})

def per_budget(C):
    rs = [r for r in runs if r["budget"] == C]
    return [r["params"] for r in rs], [r["val"] for r in rs]

def reference_min(params, losses):
    c2, c1, _ = np.polyfit(np.log10(params), losses, 2)
    return 10 ** (-c1 / (2 * c2))

def check_parabola_in_log_n(ns):
    toy_n = [1e3, 1e4, 1e5, 1e6, 1e7]
    toy_loss = [(np.log10(n) - 5.3) ** 2 + 1 for n in toy_n]        # a toy U with its minimum at 10^5.3
    got = ns["isoflop_minimum"](toy_n, toy_loss)
    assert abs(np.log10(got) - 5.3) < 1e-6, f"a U-shaped toy curve with its minimum at 10^5.3 = 199,526 parameters gave {got:,.0f}: fit the parabola in log10(N), not N"

def check_real_minima(ns):
    for C in budgets:
        p, l = per_budget(C)
        want = reference_min(p, l)
        got = ns["isoflop_minimum"](p, l)
        assert abs(np.log10(got / want)) < 1e-6, f"budget {C:.0e}: the parabola's minimum is at {want:,.0f} parameters; got {got:,.0f}"

def check_exponent(ns):
    n_opt = [reference_min(*per_budget(C)) for C in budgets]
    want = float(np.polyfit(np.log10(budgets), np.log10(n_opt), 1)[0])
    got = ns["power_law_exponent"](budgets, n_opt)
    assert abs(got - want) < 1e-9, f"the slope of log10(N_opt) against log10(C) is {want:.3f}; got {got:.3f}"
    assert abs(ns["power_law_exponent"]([1e20, 1e22], [1e9, 1e10]) - 0.5) < 1e-9, "N_opt growing 10× when C grows 100× is an exponent of 0.5"
