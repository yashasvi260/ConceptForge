import numpy as np

def silhouette(X, labels):
    """Mean silhouette with cosine distance (rows of X are unit vectors). Needs no true labels."""
    X, labels = np.asarray(X, dtype=float), np.asarray(labels)
    D = 1 - X @ X.T
    s = np.zeros(len(X))
    for i in range(len(X)):
        same = labels == labels[i]
        if same.sum() == 1:
            continue  # a point alone in its cluster scores 0
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, labels == c].mean() for c in set(labels.tolist()) if c != labels[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())

pts = np.array([[1, 0], [0.99, 0.141], [0, 1], [0.141, 0.99]])
print(round(silhouette(pts, [0, 0, 1, 1]), 3))
