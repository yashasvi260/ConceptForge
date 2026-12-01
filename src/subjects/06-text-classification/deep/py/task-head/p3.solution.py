def centroids(X, y, n):
    """The average vector of each class, scaled back to length 1. Shape (n, features)."""
    C = np.stack([X[np.asarray(y) == k].mean(axis=0) for k in range(n)])
    return C / np.linalg.norm(C, axis=1, keepdims=True)

def nearest(X, C):
    """Index of the most similar centroid for each row of X (all vectors have length 1)."""
    return (X @ C.T).argmax(axis=1)

C = centroids(X_train, DATA["y"]["train"], 10)
print((nearest(X_test, C) == np.array(DATA["y"]["test"])).mean())
