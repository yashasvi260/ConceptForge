import numpy as np

def gd_step(w, grad, lr):
    """One gradient-descent step: move against the gradient."""
    # TODO
    return np.asarray(w, dtype=float)

def run_gd(grad_fn, w0, lr, steps):
    """Repeat gd_step from w0; return every point visited, w0 first (steps + 1 rows)."""
    path = [np.asarray(w0, dtype=float)]
    # TODO
    return np.array(path)

def max_stable_lr(curvatures):
    """On L = 1/2 Σ cᵢ wᵢ², plain gradient descent converges only if lr < 2 / (largest curvature)."""
    # TODO
    return 0.0

ravine = np.array([1.0, 20.0])                  # a ravine: 20× steeper across than along
grad = lambda w: ravine * w                      # gradient of 1/2 Σ cᵢ wᵢ²
print(run_gd(grad, [4.0, 1.0], 0.05, 3), max_stable_lr(ravine))
