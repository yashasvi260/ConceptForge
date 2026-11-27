import numpy as np

def adam_step(w, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam update at step t (t starts at 1). Returns (w, m, v).
    m and v are running averages of g and g²; divide by (1 − b1^t) and (1 − b2^t) to remove their start-at-zero bias."""
    # TODO
    return w, m, v

w, m, v = adam_step(np.array([1.0]), np.array([0.002]), np.zeros(1), np.zeros(1), 1, 0.01)
print(w)
