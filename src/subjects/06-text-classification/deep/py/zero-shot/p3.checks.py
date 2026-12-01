import numpy as np

def check_endpoints(ns):
    L, C = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    assert np.allclose(ns["blend"](L, C, 0), L), "with no examples the prototype is the label vector"
    assert np.allclose(ns["blend"](L, C, 10**9), C, atol=1e-6), "with endless examples it is the centroid"

def check_middle(ns):
    got = ns["blend"](np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]), 4)
    assert np.allclose(got, 0.70711, atol=1e-4), f"at n = k both count equally, and the result has length 1, got {got}"

def check_pairs(ns):
    assert ns["nli_pairs"](400, 10) == 4000 and ns["nli_pairs"](400, 77) == 30800
