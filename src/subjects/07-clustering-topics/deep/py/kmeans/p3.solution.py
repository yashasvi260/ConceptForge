import numpy as np

def greedy_kmeanspp(X, k, rng, trials=None):
    """k-means++, but each step draws `trials` candidates and keeps the one that lowers the total d² most."""
    X = np.asarray(X, dtype=float)
    trials = trials or 2 + int(np.log(k))         # scikit-learn's default
    C = [X[rng.integers(len(X))]]
    d = sq_dist(X, C[0][None]).ravel()           # squared distance to the nearest centre so far
    for _ in range(k - 1):
        cand = rng.choice(len(X), trials, p=d / d.sum())
        options = [np.minimum(d, sq_dist(X, X[c][None]).ravel()) for c in cand]
        best = int(np.argmin([o.sum() for o in options]))
        C.append(X[cand[best]])
        d = options[best]
    return np.array(C)

print(greedy_kmeanspp([[0], [1], [10], [11]], 2, np.random.default_rng(0)).ravel())
