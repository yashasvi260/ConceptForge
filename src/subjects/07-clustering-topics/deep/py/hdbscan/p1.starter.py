import numpy as np

def pdist(Z):
    s = (Z ** 2).sum(axis=1)
    return np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None, :], 0))

def core_distances(Z, min_samples=10):
    """Distance from each point to its min_samples-th nearest OTHER point (the hdbscan library's convention)."""
    # TODO: sort each row of the distance matrix; remember column 0 is the point itself
    return np.zeros(len(Z))

def mutual_reachability(Z, min_samples=10):
    """max(core_a, core_b, d(a, b)) for every pair; 0 on the diagonal."""
    core = core_distances(Z, min_samples)
    # TODO: the elementwise max of the distance and both points' core distances
    M = pdist(Z)
    np.fill_diagonal(M, 0)
    return M

pts = np.array([[0.0], [1], [2], [10]])
print(core_distances(pts, 2), mutual_reachability(pts, 2), sep="\n")
