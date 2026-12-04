import numpy as np

def knn(X, k):
    """Each point's k nearest points by cosine distance, itself first: (indices, distances), both n × k."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    D = 1 - Xn @ Xn.T
    idx = np.argsort(D, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(D, idx, axis=1)

def smooth_knn(d, n_iter=64, tol=1e-5):
    """For each row of neighbour distances (itself first): rho = distance to the nearest other point, and sigma
    such that the sum over the other neighbours of exp(-max(0, d - rho) / sigma) equals log2(k)."""
    target = np.log2(d.shape[1])
    rho, sigma = np.zeros(len(d)), np.zeros(len(d))
    for i, row in enumerate(d):
        others = row[1:]
        rho[i] = others[others > 0].min()
        lo, hi, s = 0.0, np.inf, 1.0
        for _ in range(n_iter):
            total = np.exp(-np.maximum(others - rho[i], 0) / s).sum()
            if abs(total - target) < tol:
                break
            if total > target:  # weights too big: shrink sigma
                hi = s
                s = (lo + hi) / 2
            else:
                lo = s
                s = s * 2 if hi == np.inf else (lo + hi) / 2
        sigma[i] = s
    return rho, sigma

print(smooth_knn(np.array([[0.0, 1, 2, 3]])))
