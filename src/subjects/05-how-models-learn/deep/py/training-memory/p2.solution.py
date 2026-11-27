import numpy as np
acts = DATA["memory"]["activations"]        # measured: MB saved for the backward pass, GPT-2 small, batch 1

def fit_linear_quadratic(T1, m1, T2, m2):
    """Solve m = a·T + b·T² from two measurements. Returns (a, b) in MB per token and MB per token²."""
    A = np.array([[T1, T1 ** 2], [T2, T2 ** 2]], dtype=float)
    a, b = np.linalg.solve(A, np.array([m1, m2], dtype=float))
    return float(a), float(b)

def predict(a, b, T):
    """Activation memory in MB at sequence length T."""
    return a * T + b * T ** 2

row = {r["tokens"]: r["eager_mb"] for r in acts}
a, b = fit_linear_quadratic(128, row[128], 256, row[256])
print(a, b, predict(a, b, 1024), row[1024])
