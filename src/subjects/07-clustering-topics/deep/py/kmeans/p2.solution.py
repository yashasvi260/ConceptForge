import numpy as np

def d2_weights(X, C):
    """k-means++ odds: each point's squared distance to its NEAREST chosen centre, scaled to sum to 1."""
    d = sq_dist(np.asarray(X, dtype=float), np.asarray(C, dtype=float)).min(axis=1)
    return d / d.sum()

def kmeanspp(X, k, rng):
    """First centre: a uniformly random point. Each next one: a point drawn with d2_weights."""
    X = np.asarray(X, dtype=float)
    C = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        C.append(X[rng.choice(len(X), p=d2_weights(X, np.array(C)))])
    return np.array(C)

print(d2_weights([[0], [1], [3]], [[0]]))
