import numpy as np

def ece(conf, correct, bins=10):
    """Expected calibration error: the average |accuracy − confidence| over equal-width bins, weighted by bin size."""
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    which = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for k in range(bins):
        m = which == k
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)

P = np.array(DATA["minilm"]["test_probs"])
print(ece(P.max(axis=1), P.argmax(axis=1) == np.array(DATA["y"]["test"])))
