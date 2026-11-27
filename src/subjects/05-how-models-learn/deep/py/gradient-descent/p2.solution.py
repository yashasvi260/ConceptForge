import numpy as np

def sgd(X, y, lr, batch_size, epochs, rng):
    """Mini-batch SGD for least squares, loss = mean((X w − y)²).
    Each epoch: shuffle the rows with rng.permutation, then step on consecutive batches.
    Returns the final w and the full-data loss after every epoch."""
    w = np.zeros(X.shape[1])
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch_size):
            b = order[i:i + batch_size]
            grad = 2 * X[b].T @ (X[b] @ w - y[b]) / len(b)
            w = w - lr * grad
        losses.append(float(np.mean((X @ w - y) ** 2)))
    return w, losses

rng = np.random.default_rng(0)
X = rng.normal(size=(512, 3)); y = X @ np.array([2.0, -1.0, 0.5]) + 0.1 * rng.normal(size=512)
w, losses = sgd(X, y, 0.05, 32, 5, np.random.default_rng(1))
print(w, losses)
