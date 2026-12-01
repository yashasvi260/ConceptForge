import numpy as np

def ece(conf, correct, bins=10):
    """Expected calibration error: the average |accuracy − confidence| over equal-width bins, weighted by bin size."""
    # TODO
    return 0.0

P = np.array(DATA["minilm"]["test_probs"])
print(ece(P.max(axis=1), P.argmax(axis=1) == np.array(DATA["y"]["test"])))
