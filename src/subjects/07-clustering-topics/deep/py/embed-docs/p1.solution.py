import numpy as np

def normalize(X):
    """Scale every row to length 1, so a dot product becomes the cosine."""
    X = np.asarray(X, dtype=float)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

def knn(X, k=10):
    """Indices of each row's k most cosine-similar OTHER rows, most similar first."""
    U = normalize(X)
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)          # a query is not its own neighbour
    return np.argsort(-S, axis=1, kind="stable")[:, :k]

pts = [[0, 1], [10, 1], [0.1, 0.5]]
print(knn(pts, 1).ravel())
