import numpy as np

def pdist(Z):
    s = (Z ** 2).sum(axis=1)
    return np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None, :], 0))

def knn(Z, k=10):
    """Indices of each point's k nearest OTHER points."""
    D = pdist(Z)
    # TODO: make sure a point is never its own neighbour, then take the k smallest per row
    return np.argsort(D, axis=1, kind="stable")[:, :k]

def kept(X, Z, k=10):
    """Mean share of each point's k nearest neighbours in X that are still among its k nearest in Z."""
    # TODO: compare knn(X, k) and knn(Z, k) row by row
    return 0.0

def agreement(Z, y, k=10):
    """Share of each point's k nearest neighbours in Z that have its label."""
    nn = knn(Z, k)
    return float((y[nn] == y[:, None]).mean())

pts = np.array([[0.0, 0], [1, 0], [0, 5], [3, 5]])
print(kept(pts, pts[:, :1], k=1), agreement(pts, np.array([0, 0, 1, 1]), k=1))  # drop the second coordinate
