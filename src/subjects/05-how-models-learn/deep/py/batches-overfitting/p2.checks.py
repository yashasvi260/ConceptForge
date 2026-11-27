import numpy as np
acc = DATA["runs"]["groups"]["accum"]

def check_equal(ns):
    rng = np.random.default_rng(3)
    X, y, w = rng.normal(size=(32, 5)), rng.normal(size=32), rng.normal(size=5)
    full = ns["grad_mse"](X, y, w)
    for k in (1, 2, 4, 8):
        got = ns["accumulated_grad"](X, y, w, k)
        assert np.allclose(got, full, rtol=0, atol=1e-12), f"{k} micro-batches must give exactly the full-batch gradient; off by {np.abs(got - full).max():.2e}"

def check_real_run(ns):
    # The recorder trained the tiny GPT both ways for 200 steps (float64): one batch of 32, and 4 micro-batches of 8.
    assert acc["max_weight_diff"] < 1e-9, "the real runs ended with the same weights"
    rng = np.random.default_rng(5)
    X, y, w = rng.normal(size=(30, 3)), rng.normal(size=30), rng.normal(size=3)
    assert np.allclose(ns["accumulated_grad"](X, y, w, 3), ns["grad_mse"](X, y, w), rtol=0, atol=1e-12), "30 rows in 3 micro-batches of 10: still the full gradient"
