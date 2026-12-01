import math

def report(y, pred, classes=10):
    """{'accuracy', 'low', 'high' (95% Wilson), 'macro_f1', 'worst_class' (index of the lowest F1)}."""
    y, pred = np.asarray(y), np.asarray(pred)
    # TODO: F1 of class k is 2·TP / (2·TP + FP + FN)
    return {"accuracy": 0.0, "low": 0.0, "high": 1.0, "macro_f1": 0.0, "worst_class": 0}

print(report(Y["val"], proba(X["val"], W, b).argmax(axis=1)))
