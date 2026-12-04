import numpy as np

def sq_dist(X, C):
    """Squared Euclidean distance from every row of X to every centre in C."""
    d = (X ** 2).sum(axis=1)[:, None] - 2 * X @ C.T + (C ** 2).sum(axis=1)[None, :]
    return np.maximum(d, 0)

def update(X, labels, C):
    """Move each centre to the mean of its points; a centre with no points stays where it is."""
    C = C.copy()
    # TODO: for each centre that has points, set it to the mean of those points
    return C

def lloyd(X, C, max_iter=100):
    """Assign, average, repeat until no point changes cluster. Returns labels, centres, inertia, iterations."""
    X, C = np.asarray(X, dtype=float), np.asarray(C, dtype=float)
    labels = sq_dist(X, C).argmin(axis=1)
    it = 0
    # TODO: repeat up to max_iter times: move the centres (update), reassign every point,
    #       and stop as soon as no label changes. Count the iterations in `it`.
    inertia = sq_dist(X, C)[np.arange(len(X)), labels].sum()
    return labels, C, float(inertia), it

pts = np.array([[0, 0], [0, 1], [5, 5], [5, 6]])
print(lloyd(pts, pts[[0, 1]]))
