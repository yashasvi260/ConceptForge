import numpy as np

def normalize(X):
    """Scale every row to length 1, so a dot product becomes the cosine."""
    X = np.asarray(X, dtype=float)
    return X  # TODO: divide each row by its length (guard against 0)

def knn(X, k=10):
    """Indices of each row's k most cosine-similar OTHER rows, most similar first."""
    U = normalize(X)
    S = U @ U.T
    # TODO: stop each row from finding itself, then take the k largest similarities per row
    return np.zeros((len(U), k), dtype=int)

pts = [[0, 1], [10, 1], [0.1, 0.5]]
print(knn(pts, 1).ravel())
