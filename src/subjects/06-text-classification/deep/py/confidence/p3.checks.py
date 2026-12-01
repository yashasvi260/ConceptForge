import numpy as np

def check_curve(ns):
    cov, acc = ns["risk_coverage"]([0.2, 0.9, 0.6], [0, 1, 1])
    assert np.allclose(cov, [1 / 3, 2 / 3, 1]), f"coverage goes 1/3, 2/3, 1, got {cov}"
    assert np.allclose(acc, [1, 1, 2 / 3]), f"most confident first: accuracy 1, 1, 0.667, got {acc}"

def check_threshold(ns):
    got = ns["threshold_for"]([0.2, 0.9, 0.6, 0.5], [0, 1, 1, 0], 0.9)
    assert got == 0.6, f"answering 0.6 and above gives 100%; 0.5 and above only 67%: expected 0.6, got {got}"
    assert ns["threshold_for"]([0.9, 0.8], [0, 0], 0.5) is None, "return None when no threshold reaches the target"
