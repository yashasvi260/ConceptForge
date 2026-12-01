def choose_policy(P_val, y_val, target=0.97):
    """Lowest confidence threshold whose auto-answered validation queries reach the target accuracy (1.01 if none)."""
    # TODO
    return 1.01

def final_test(P_test, y_test, t):
    """(share answered automatically, accuracy on those, queries sent to a person)."""
    # TODO
    return 0.0, 0.0, 0

t = choose_policy(proba(X["val"], W, b), Y["val"])
print(t, final_test(proba(X["test"], W, b), Y["test"], t))
