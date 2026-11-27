import numpy as np

def grad_mse(X, y, w):
    """Gradient of mean((X w − y)²) with respect to w."""
    return 2 * X.T @ (X @ w - y) / len(X)

def accumulated_grad(X, y, w, micro_batches):
    """Split X, y into `micro_batches` equal parts, compute each part's gradient as if it were the whole batch,
    and accumulate them so the total equals the full-batch gradient."""
    # TODO
    return np.zeros_like(w)

rng = np.random.default_rng(0)
X, y, w = rng.normal(size=(32, 4)), rng.normal(size=32), rng.normal(size=4)
print(np.abs(accumulated_grad(X, y, w, 4) - grad_mse(X, y, w)).max())
