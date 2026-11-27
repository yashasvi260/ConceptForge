import numpy as np

def numeric_grad(f, w, h=1e-5):
    """Central finite differences: one partial derivative of f per entry of the array w (any shape)."""
    w = np.array(w, dtype=float)
    g = np.zeros_like(w)
    for i in np.ndindex(w.shape):
        old = w[i]
        w[i] = old + h
        up = f(w)
        w[i] = old - h
        down = f(w)
        w[i] = old
        g[i] = (up - down) / (2 * h)
    return g

print(numeric_grad(lambda w: float((w ** 2).sum()), [1.0, -2.0, 3.0]))
