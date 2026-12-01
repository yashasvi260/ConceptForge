def precision_recall_f1(cm):
    """Per-class precision, recall and F1 from a confusion matrix; 0 where a denominator is 0."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    predicted, actual = cm.sum(axis=0), cm.sum(axis=1)
    p = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    r = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f

def macro_and_weighted(scores, support):
    """(macro average, support-weighted average) of per-class scores."""
    scores, support = np.asarray(scores, dtype=float), np.asarray(support, dtype=float)
    return float(scores.mean()), float((scores * support).sum() / support.sum())

print(precision_recall_f1([[8, 2], [4, 6]]))
