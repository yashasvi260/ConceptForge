import numpy as np
streams = DATA["runs"]["groups"]["streams"]

def check_first_step(ns):
    for g in (0.002, -50.0):
        w, m, v = ns["adam_step"](np.array([1.0]), np.array([g]), np.zeros(1), np.zeros(1), 1, 0.01)
        assert np.allclose(w, [1.0 - 0.01 * np.sign(g)], atol=1e-6), f"with bias correction the first step is lr · sign(g) = 0.01 whatever the size of g ({g}); got a step of {1 - w[0]:.6f}"

def check_running_averages(ns):
    w, m, v = np.array([0.0]), np.zeros(1), np.zeros(1)
    for t, g in enumerate([1.0, 3.0], start=1):
        w, m, v = ns["adam_step"](w, np.array([g]), m, v, t, 0.1)
    assert np.allclose(m, [0.9 * 0.1 + 0.3]) and np.allclose(v, [0.999 * 0.001 + 0.009]), f"m = 0.39, v = 0.009999 after gradients 1 then 3; got m={m}, v={v}"

def check_real_stream(ns):
    # The real gradients of the output bias of 'e' over 200 steps of the tiny GPT: steps stay near lr in size.
    gs = np.array(streams["output bias of 'e'"], dtype=float)
    w, m, v = np.zeros(1), np.zeros(1), np.zeros(1)
    steps = []
    for t, g in enumerate(gs, start=1):
        new, m, v = ns["adam_step"](w, np.array([g]), m, v, t, 0.003)
        steps.append(abs(float(new[0] - w[0]))); w = new
    assert max(steps) <= 0.003 * 3.2, f"Adam's steps stay within a few × lr; the largest was {max(steps):.5f}"
