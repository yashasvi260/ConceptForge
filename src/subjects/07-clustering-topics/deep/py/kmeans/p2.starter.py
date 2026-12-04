import numpy as np

def d2_weights(X, C):
    """k-means++ odds: each point's squared distance to its NEAREST chosen centre, scaled to sum to 1."""
    X = np.asarray(X, dtype=float)
    return np.full(len(X), 1 / len(X))  # TODO: squared distance to the nearest centre, divided by the total

def kmeanspp(X, k, rng):
    """First centre: a uniformly random point. Each next one: a point drawn with d2_weights."""
    X = np.asarray(X, dtype=float)
    return X[rng.choice(len(X), k, replace=False)]  # TODO: this is a plain random start; draw centres one by one instead

print(d2_weights([[0], [1], [3]], [[0]]))
