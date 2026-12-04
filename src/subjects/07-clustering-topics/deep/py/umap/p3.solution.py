import numpy as np

def ranks(D):
    """R[i, j] = rank of j among i's neighbours by distance D (1 = nearest); i itself is ranked last."""
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="stable")
    R = np.empty_like(order)
    R[np.arange(len(D))[:, None], order] = np.arange(1, len(D) + 1)
    return R

def trustworthiness(X, Z, k=10):
    """1 − 2 / (n k (2n − 3k − 1)) × the sum, over every point i and each of its k nearest neighbours j in Z,
    of how far j's rank in X is beyond k. X uses cosine distance, Z Euclidean."""
    n = len(X)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    Rx = ranks(1 - Xn @ Xn.T)
    Dz = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=-1)
    nz = np.argsort(Dz + np.diag(np.full(n, np.inf)), axis=1, kind="stable")[:, :k]
    penalty = np.maximum(Rx[np.arange(n)[:, None], nz] - k, 0).sum()
    return float(1 - 2 / (n * k * (2 * n - 3 * k - 1)) * penalty)

theta = np.arange(8) * 0.2  # 8 points along an arc: cosine distance grows with the angle between them
arc = np.c_[np.cos(theta), np.sin(theta)]
print(trustworthiness(arc, theta[:, None], k=2), trustworthiness(arc, theta[[0, 4, 1, 5, 2, 6, 3, 7], None], k=2))
