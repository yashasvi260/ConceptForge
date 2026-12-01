def risk_coverage(conf, correct):
    """Answer the most confident queries first. Returns (coverage, accuracy so far), one value per query."""
    order = np.argsort(-np.asarray(conf), kind="stable")
    ok = np.asarray(correct, dtype=float)[order]
    n = np.arange(1, len(ok) + 1)
    return n / len(ok), np.cumsum(ok) / n

def threshold_for(conf, correct, target):
    """The lowest threshold t with accuracy >= target among queries with conf >= t, or None."""
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    good = [t for t in np.unique(conf) if correct[conf >= t].mean() >= target]
    return float(min(good)) if good else None

P = np.array(DATA["minilm"]["val_probs"])
print(threshold_for(P.max(axis=1), P.argmax(axis=1) == np.array(DATA["y"]["val"]), 0.97))
