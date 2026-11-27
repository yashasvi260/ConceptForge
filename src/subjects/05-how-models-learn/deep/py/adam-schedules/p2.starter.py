import numpy as np

def adamw_step(w, g, m, v, t, lr, weight_decay, b1=0.9, b2=0.999, eps=1e-8):
    """AdamW (PyTorch's version): shrink w by lr · weight_decay · w, then the ordinary Adam update.
    The decay never enters m or v. Returns (w, m, v)."""
    # TODO
    return w, m, v

def adam_l2_step(w, g, m, v, t, lr, l2, b1=0.9, b2=0.999, eps=1e-8):
    """Adam with L2 in the loss: the gradient becomes g + l2 · w BEFORE Adam's averages. Returns (w, m, v)."""
    # TODO
    return w, m, v

print(adamw_step(np.array([2.0]), np.array([0.0]), np.zeros(1), np.zeros(1), 1, 0.1, 0.5)[0])
