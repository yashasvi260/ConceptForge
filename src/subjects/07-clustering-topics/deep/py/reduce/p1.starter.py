import numpy as np

def pdist(Z):
    """Euclidean distance between every pair of rows of Z."""
    s = (Z ** 2).sum(axis=1)
    return np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None, :], 0))

def contrast(Z, m=200):
    """Mean, over the first m points, of (farthest - nearest) / nearest distance to the other points."""
    D = pdist(Z)
    out = []
    # TODO: for each of the first m points, drop its distance to itself,
    #       then append (farthest - nearest) / nearest
    return float(np.mean(out))

def core_ratio(Z, k=10):
    """Mean distance to the k-th nearest OTHER point, divided by the median distance between pairs."""
    D = pdist(Z)
    # TODO: the k-th nearest other point's distance for every row (row i's smallest entry is i itself),
    #       and the median over the distinct pairs i < j
    return 0.0

for d in (2, 10, 384):
    U = np.random.default_rng(1).random((540, d))
    print(d, round(contrast(U), 3), round(core_ratio(U), 3))
