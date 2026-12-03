import numpy as np

def pairs(n):
    """How many pairs can be made from n items: n(n-1)/2."""
    n = np.asarray(n, dtype=float)
    return n * (n - 1) / 2

def ari(clusters, truth):
    """Adjusted Rand index. Noise (-1) is treated as one more cluster, as scikit-learn does."""
    clusters, truth = np.asarray(clusters), np.asarray(truth)
    _, c = np.unique(clusters, return_inverse=True)
    t = truth
    table = np.zeros((c.max() + 1, t.max() + 1))
    np.add.at(table, (c, t), 1)
    index = pairs(table).sum()
    a, b = pairs(table.sum(axis=1)).sum(), pairs(table.sum(axis=0)).sum()
    expected = a * b / pairs(len(t))
    best = (a + b) / 2
    return float((index - expected) / (best - expected))

print(round(ari([0, 0, 1, 1], [0, 0, 1, 1]), 3), round(ari([0, 1, 0, 1], [0, 0, 1, 1]), 3))
