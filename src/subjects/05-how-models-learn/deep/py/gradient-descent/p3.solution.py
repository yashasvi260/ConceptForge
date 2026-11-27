import numpy as np

def momentum_step(w, v, grad, lr, beta):
    """PyTorch's SGD momentum: v ← β·v + grad, then w ← w − lr·v. Returns (w, v)."""
    v = beta * v + grad
    return w - lr * v, v

def clip_by_global_norm(grads, max_norm):
    """Scale a list of gradient arrays together so their combined L2 norm is at most max_norm.
    Returns (clipped list, the norm before clipping)."""
    norm = float(np.sqrt(sum(float((g ** 2).sum()) for g in grads)))
    scale = min(1.0, max_norm / (norm + 1e-12))
    return [g * scale for g in grads], norm

print(momentum_step(np.array([1.0]), np.array([0.0]), np.array([2.0]), 0.1, 0.9))
print(clip_by_global_norm([np.array([3.0]), np.array([4.0])], 1.0))
