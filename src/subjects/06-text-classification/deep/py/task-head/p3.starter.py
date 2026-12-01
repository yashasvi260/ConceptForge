def centroids(X, y, n):
    """The average vector of each class, scaled back to length 1. Shape (n, features)."""
    # TODO
    return np.zeros((n, X.shape[1]))

def nearest(X, C):
    """Index of the most similar centroid for each row of X (all vectors have length 1)."""
    # TODO
    return np.zeros(len(X), dtype=int)

C = centroids(X_train, DATA["y"]["train"], 10)
print((nearest(X_test, C) == np.array(DATA["y"]["test"])).mean())
