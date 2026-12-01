def check_wilson(ns):
    lo, hi = ns["wilson"](351, 400)
    assert abs(lo - 0.8417) < 5e-4 and abs(hi - 0.9061) < 5e-4, f"351 of 400 gives [0.842, 0.906], got [{lo:.4f}, {hi:.4f}]"

def check_wilson_perfect(ns):
    lo, hi = ns["wilson"](20, 20)
    assert 0.83 < lo < 0.85 and hi <= 1.0000001, f"20 of 20 is not certainty: the interval starts near 0.839, got {lo:.3f}"

def check_base_rate(ns):
    assert abs(ns["precision_at_rate"](0.8, 0.02, 0.5) - 0.4 / 0.41) < 1e-9
    got = ns["precision_at_rate"](0.8, 0.02, 0.01)
    assert abs(got - 0.008 / 0.0278) < 1e-9, f"at 1% traffic the same classifier's precision is 0.288, got {got:.3f}"
