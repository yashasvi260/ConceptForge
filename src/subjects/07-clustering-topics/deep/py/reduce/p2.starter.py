import numpy as np

def pca(X, k):
    """Project X onto its first k principal components.
    Returns (Z, ratio): the n × k projection and every component's share of the variance."""
    # TODO: centre X, take its SVD (np.linalg.svd with full_matrices=False),
    #       turn the singular values into variance shares, and project onto the first k directions
    return X[:, :k], np.ones(X.shape[1]) / X.shape[1]

rng = np.random.default_rng(0)
t = rng.normal(size=200)
line = np.c_[t, 2 * t + rng.normal(scale=0.1, size=200)]
Z, ratio = pca(line, 1)
print(Z.shape, np.round(ratio, 4))
