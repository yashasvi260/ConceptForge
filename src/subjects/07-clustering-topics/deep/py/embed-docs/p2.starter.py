import numpy as np

def agreement(nn, y):
    """For each query, the share of its neighbours that have its own label."""
    nn, y = np.asarray(nn), np.asarray(y)
    return np.zeros(len(y))  # TODO: compare y[nn] with each query's own label, row by row

def by_label(nn, y):
    """Mean agreement of the queries of each label (index = label number)."""
    y = np.asarray(y)
    per = agreement(nn, y)
    return np.zeros(y.max() + 1)  # TODO: average `per` over the queries of each label

def confused_with(nn, y, label):
    """The OTHER label that turns up most often among the neighbours of this label's queries."""
    nn, y = np.asarray(nn), np.asarray(y)
    # TODO: collect the labels of this label's neighbours, drop the label itself, return the most common
    return label

nn = np.array([[1, 2], [0, 3], [3, 0], [2, 1]])
print(agreement(nn, [0, 0, 1, 1]), by_label(nn, [0, 0, 1, 1]), confused_with(nn, [0, 0, 1, 1], 0))
