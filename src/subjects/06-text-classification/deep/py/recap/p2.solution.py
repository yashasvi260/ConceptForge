import math

def report(y, pred, classes=10):
    """{'accuracy', 'low', 'high' (95% Wilson), 'macro_f1', 'worst_class' (index of the lowest F1)}."""
    y, pred = np.asarray(y), np.asarray(pred)
    n, acc, z2 = len(y), float((y == pred).mean()), 1.96 ** 2
    mid = (acc + z2 / (2 * n)) / (1 + z2 / n)
    half = 1.96 * math.sqrt(acc * (1 - acc) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    f1 = []
    for k in range(classes):
        tp = ((y == k) & (pred == k)).sum()
        wrong = ((y == k) ^ (pred == k)).sum()
        f1.append(2 * tp / (2 * tp + wrong) if tp else 0.0)
    return {"accuracy": acc, "low": mid - half, "high": mid + half, "macro_f1": float(np.mean(f1)), "worst_class": int(np.argmin(f1))}

print(report(Y["val"], proba(X["val"], W, b).argmax(axis=1)))
