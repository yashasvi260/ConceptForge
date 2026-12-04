import numpy as np

def sq_dist(X, C):
    """Squared Euclidean distance from every row of X to every centre in C."""
    d = (X ** 2).sum(axis=1)[:, None] - 2 * X @ C.T + (C ** 2).sum(axis=1)[None, :]
    return np.maximum(d, 0)

def update(X, labels, C):
    """Move each centre to the mean of its points; a centre with no points stays where it is."""
    C = C.copy()
    for c in range(len(C)):
        if (labels == c).any():
            C[c] = X[labels == c].mean(axis=0)
    return C

def lloyd(X, C, max_iter=100):
    """Assign, average, repeat until no point changes cluster. Returns labels, centres, inertia, iterations."""
    X, C = np.asarray(X, dtype=float), np.asarray(C, dtype=float)
    labels = sq_dist(X, C).argmin(axis=1)
    for it in range(1, max_iter + 1):
        C = update(X, labels, C)
        new = sq_dist(X, C).argmin(axis=1)
        if (new == labels).all():
            break
        labels = new
    inertia = sq_dist(X, C)[np.arange(len(X)), labels].sum()
    return labels, C, float(inertia), it

pts = np.array([[0, 0], [0, 1], [5, 5], [5, 6]])
print(lloyd(pts, pts[[0, 1]]))
