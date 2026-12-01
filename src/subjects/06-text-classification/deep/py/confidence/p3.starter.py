def risk_coverage(conf, correct):
    """Answer the most confident queries first. Returns (coverage, accuracy so far), one value per query."""
    # TODO
    return np.zeros(len(conf)), np.zeros(len(conf))

def threshold_for(conf, correct, target):
    """The lowest threshold t with accuracy >= target among queries with conf >= t, or None."""
    # TODO
    return None

P = np.array(DATA["minilm"]["val_probs"])
print(threshold_for(P.max(axis=1), P.argmax(axis=1) == np.array(DATA["y"]["val"]), 0.97))
