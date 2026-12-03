import numpy as np

def contingency(clusters, truth):
    """Rows = clusters (noise, -1, left out), columns = true labels; cell = how many points share both."""
    clusters, truth = np.asarray(clusters), np.asarray(truth)
    ids = sorted(set(clusters.tolist()) - {-1})
    table = np.zeros((len(ids), truth.max() + 1), dtype=int)
    for row, c in enumerate(ids):
        table[row] = np.bincount(truth[clusters == c], minlength=truth.max() + 1)
    return table

def purity(clusters, truth):
    """Share of ALL points that sit in a cluster whose majority label is their own. Noise counts as wrong."""
    return contingency(clusters, truth).max(axis=1).sum() / len(truth)

print(contingency([0, 0, 1, 1, -1], [0, 0, 0, 1, 1]))
print(purity([0, 0, 1, 1, -1], [0, 0, 0, 1, 1]))
