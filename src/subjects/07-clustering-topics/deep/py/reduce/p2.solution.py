import numpy as np

def pca(X, k):
    """Project X onto its first k principal components.
    Returns (Z, ratio): the n × k projection and every component's share of the variance."""
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ratio = S ** 2 / (S ** 2).sum()
    return Xc @ Vt[:k].T, ratio

rng = np.random.default_rng(0)
t = rng.normal(size=200)
line = np.c_[t, 2 * t + rng.normal(scale=0.1, size=200)]
Z, ratio = pca(line, 1)
print(Z.shape, np.round(ratio, 4))
