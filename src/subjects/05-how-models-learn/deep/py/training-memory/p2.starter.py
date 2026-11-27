import numpy as np
acts = DATA["memory"]["activations"]        # measured: MB saved for the backward pass, GPT-2 small, batch 1

def fit_linear_quadratic(T1, m1, T2, m2):
    """Solve m = a·T + b·T² from two measurements. Returns (a, b) in MB per token and MB per token²."""
    # TODO: two equations, two unknowns (np.linalg.solve)
    return 0.0, 0.0

def predict(a, b, T):
    """Activation memory in MB at sequence length T."""
    # TODO
    return 0.0

row = {r["tokens"]: r["eager_mb"] for r in acts}
a, b = fit_linear_quadratic(128, row[128], 256, row[256])
print(a, b, predict(a, b, 1024), row[1024])
