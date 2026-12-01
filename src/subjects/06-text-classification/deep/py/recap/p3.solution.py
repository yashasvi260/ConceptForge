def choose_policy(P_val, y_val, target=0.97):
    """Lowest confidence threshold whose auto-answered validation queries reach the target accuracy (1.01 if none)."""
    conf, ok = P_val.max(axis=1), P_val.argmax(axis=1) == y_val
    good = [t for t in np.unique(conf) if ok[conf >= t].mean() >= target]
    return float(min(good)) if good else 1.01

def final_test(P_test, y_test, t):
    """(share answered automatically, accuracy on those, queries sent to a person)."""
    k = P_test.max(axis=1) >= t
    acc = float((P_test.argmax(axis=1) == y_test)[k].mean()) if k.any() else float("nan")
    return float(k.mean()), acc, int((~k).sum())

t = choose_policy(proba(X["val"], W, b), Y["val"])
print(t, final_test(proba(X["test"], W, b), Y["test"], t))
