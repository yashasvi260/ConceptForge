def blend(label_vectors, centroids, n, k=4):
    """Prototype = (k · label vector + n · centroid) / (k + n), scaled to length 1. n = labelled examples per class."""
    P = (k * np.asarray(label_vectors, dtype=float) + n * np.asarray(centroids, dtype=float)) / (k + n)
    return P / np.linalg.norm(P, axis=1, keepdims=True)

def nli_pairs(queries, labels):
    """Forward passes an NLI classifier needs: one per (query, label) pair."""
    return queries * labels

print(nli_pairs(400, 10), nli_pairs(400, 77))
