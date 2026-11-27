import numpy as np

def sgd(X, y, lr, batch_size, epochs, rng):
    """Mini-batch SGD for least squares, loss = mean((X w − y)²).
    Each epoch: shuffle the rows with rng.permutation, then step on consecutive batches.
    Returns the final w and the full-data loss after every epoch."""
    w = np.zeros(X.shape[1])
    losses = []
    # TODO
    return w, losses

rng = np.random.default_rng(0)
X = rng.normal(size=(512, 3)); y = X @ np.array([2.0, -1.0, 0.5]) + 0.1 * rng.normal(size=512)
w, losses = sgd(X, y, 0.05, 32, 5, np.random.default_rng(1))
print(w, losses)
