import numpy as np
ravine = np.array([1.0, 20.0])
grad = lambda w: ravine * w

def check_step(ns):
    w = ns["gd_step"]([1.0, 2.0], [0.5, -1.0], 0.1)
    assert np.allclose(w, [0.95, 2.1]), f"w − lr·g = [1 − 0.05, 2 + 0.1] = [0.95, 2.1], got {w}"

def check_path(ns):
    path = ns["run_gd"](grad, [4.0, 1.0], 0.05, 3)
    assert np.shape(path) == (4, 2), f"3 steps from w0 visit 4 points, shape (4, 2); got {np.shape(path)}"
    assert np.allclose(path[1], [3.8, 0.0]), f"first step: [4 − 0.05·4, 1 − 0.05·20] = [3.8, 0], got {path[1]}"

def check_stability(ns):
    lr = ns["max_stable_lr"](ravine)
    assert abs(lr - 0.1) < 1e-12, f"2 / 20 = 0.1, got {lr}"
    below = ns["run_gd"](grad, [4.0, 1.0], 0.095, 300)[-1]
    above = ns["run_gd"](grad, [4.0, 1.0], 0.105, 300)[-1]
    assert np.linalg.norm(below) < 1e-3, "just below 2/c the path still reaches the minimum"
    assert np.linalg.norm(above) > 1e3, "just above 2/c the steep direction overshoots more each step and blows up"
