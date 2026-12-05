import numpy as np

def spread(values):
    """Mean, standard deviation (over the runs themselves), lowest and highest."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std()), float(v.min()), float(v.max())

def verdict(a, b):
    """Compare two settings by their per-seed scores: 'better' or 'worse' only when every run of one beats every run
    of the other; otherwise the ranges overlap and one seed could reverse the order."""
    if min(a) > max(b):
        return "better"
    if max(a) < min(b):
        return "worse"
    return "overlap"

print(spread([0.87, 0.86, 0.87, 0.83, 0.88]), verdict([0.9, 0.92], [0.8, 0.85]), verdict([0.9, 0.8], [0.85, 0.86]))
