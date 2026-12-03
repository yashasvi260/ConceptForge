import numpy as np

def contingency(clusters, truth):
    """Rows = clusters (noise, -1, left out), columns = true labels; cell = how many points share both."""
    clusters, truth = np.asarray(clusters), np.asarray(truth)
    ids = sorted(set(clusters.tolist()) - {-1})
    table = np.zeros((len(ids), truth.max() + 1), dtype=int)
    # TODO: fill row `row` with the label counts of the points in cluster `c`
    return table

def purity(clusters, truth):
    """Share of ALL points that sit in a cluster whose majority label is their own. Noise counts as wrong."""
    return 0.0  # TODO

print(contingency([0, 0, 1, 1, -1], [0, 0, 0, 1, 1]))
print(purity([0, 0, 1, 1, -1], [0, 0, 0, 1, 1]))
