def blend(label_vectors, centroids, n, k=4):
    """Prototype = (k · label vector + n · centroid) / (k + n), scaled to length 1. n = labelled examples per class."""
    # TODO
    return np.asarray(label_vectors, dtype=float)

def nli_pairs(queries, labels):
    """Forward passes an NLI classifier needs: one per (query, label) pair."""
    # TODO
    return 0

print(nli_pairs(400, 10), nli_pairs(400, 77))
