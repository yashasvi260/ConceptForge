def precision_recall_f1(cm):
    """Per-class precision, recall and F1 from a confusion matrix; 0 where a denominator is 0."""
    cm = np.asarray(cm, dtype=float)
    n = len(cm)
    # TODO
    return np.zeros(n), np.zeros(n), np.zeros(n)

def macro_and_weighted(scores, support):
    """(macro average, support-weighted average) of per-class scores."""
    # TODO
    return 0.0, 0.0

print(precision_recall_f1([[8, 2], [4, 6]]))
