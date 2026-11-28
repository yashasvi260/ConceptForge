import numpy as np
runs = DATA["scaling"]["runs"]          # real: tiny GPTs trained at fixed compute budgets (scripts/record-m05-scaling.mjs)

def isoflop_minimum(params, losses):
    """Fit loss = c2·x² + c1·x + c0 with x = log10(params); return the parameter count at the parabola's minimum."""
    # TODO: np.polyfit(x, losses, 2), then x* = -c1 / (2·c2), and return 10 ** x*
    return 1.0

def power_law_exponent(budgets, n_opts):
    """Fit log10(n_opt) = a·log10(C) + b; return a (N_opt ∝ C^a)."""
    # TODO: a straight line through the log–log points
    return 0.0

budgets = sorted({r["budget"] for r in runs})
n_opt = [isoflop_minimum([r["params"] for r in runs if r["budget"] == C], [r["val"] for r in runs if r["budget"] == C]) for C in budgets]
for C, N in zip(budgets, n_opt):
    print(f"C = {C:.0e}: N_opt ≈ {N:,.0f}, {C / (6 * N) / N:,.0f} characters per parameter")
print("a =", power_law_exponent(budgets, n_opt))
