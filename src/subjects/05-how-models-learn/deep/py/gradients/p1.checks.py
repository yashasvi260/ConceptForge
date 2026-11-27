import numpy as np

def check_square(ns):
    g = ns["numeric_grad"](lambda w: float((w ** 2).sum()), [1.0, -2.0, 3.0])
    assert np.allclose(g, [2.0, -4.0, 6.0], rtol=0, atol=1e-6), f"the slope of w² is 2w: [2, -4, 6], got {g}"

def check_central(ns):
    g = ns["numeric_grad"](lambda w: float((w ** 3).sum()), [1.0, 2.0])
    assert np.allclose(g, [3.0, 12.0], rtol=0, atol=1e-7), f"the slope of w³ is 3w²: [3, 12] to 1e-7; a one-sided difference is off by about 3w·h, so use the central one (got {g})"

def check_shape_and_input(ns):
    w = np.array([[1.0, 2.0], [3.0, 4.0]])
    g = ns["numeric_grad"](lambda m: float(m[0, 1] * m[1, 0]), w)
    assert np.shape(g) == (2, 2), "one partial derivative per entry, same shape as w"
    assert np.allclose(g, [[0, 3], [2, 0]], rtol=0, atol=1e-6), f"d(w01·w10) = [[0, w10], [w01, 0]] = [[0, 3], [2, 0]], got {g}"
    assert np.array_equal(w, [[1.0, 2.0], [3.0, 4.0]]), "leave the caller's array unchanged"
