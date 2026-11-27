import numpy as np

def numeric_grad(f, w, h=1e-5):
    """Central finite differences: one partial derivative of f per entry of the array w (any shape)."""
    w = np.array(w, dtype=float)
    g = np.zeros_like(w)
    # TODO: for each entry i, (f(w with w[i] + h) - f(w with w[i] - h)) / (2h)
    return g

print(numeric_grad(lambda w: float((w ** 2).sum()), [1.0, -2.0, 3.0]))
