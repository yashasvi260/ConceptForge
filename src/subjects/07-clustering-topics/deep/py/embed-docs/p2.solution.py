import numpy as np

def agreement(nn, y):
    """For each query, the share of its neighbours that have its own label."""
    nn, y = np.asarray(nn), np.asarray(y)
    return (y[nn] == y[:, None]).mean(axis=1)

def by_label(nn, y):
    """Mean agreement of the queries of each label (index = label number)."""
    y = np.asarray(y)
    per = agreement(nn, y)
    return np.array([per[y == c].mean() for c in range(y.max() + 1)])

def confused_with(nn, y, label):
    """The OTHER label that turns up most often among the neighbours of this label's queries."""
    nn, y = np.asarray(nn), np.asarray(y)
    found = y[nn[y == label]].ravel()
    counts = np.bincount(found[found != label], minlength=y.max() + 1)
    return int(counts.argmax())

nn = np.array([[1, 2], [0, 3], [3, 0], [2, 1]])
print(agreement(nn, [0, 0, 1, 1]), by_label(nn, [0, 0, 1, 1]), confused_with(nn, [0, 0, 1, 1], 0))
