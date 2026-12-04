import numpy as np

def pdist(Z):
    """Euclidean distance between every pair of rows of Z."""
    s = (Z ** 2).sum(axis=1)
    return np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None, :], 0))

def contrast(Z, m=200):
    """Mean, over the first m points, of (farthest - nearest) / nearest distance to the other points."""
    D = pdist(Z)
    out = []
    for i in range(min(m, len(Z))):
        d = np.delete(D[i], i)
        out.append((d.max() - d.min()) / d.min())
    return float(np.mean(out))

def core_ratio(Z, k=10):
    """Mean distance to the k-th nearest OTHER point, divided by the median distance between pairs."""
    D = pdist(Z)
    core = np.sort(D, axis=1)[:, k]  # column 0 is the point itself
    pairs = D[np.triu_indices(len(Z), 1)]
    return float(core.mean() / np.median(pairs))

for d in (2, 10, 384):
    U = np.random.default_rng(1).random((540, d))
    print(d, round(contrast(U), 3), round(core_ratio(U), 3))
