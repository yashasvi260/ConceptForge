def balanced_nearest(sims, y_pool, per_category=1):
    """The per_category most similar pool items of every category, ordered from least to most similar,
    so the nearest example comes last, just before the query."""
    # TODO: walk the pool from most to least similar (np.argsort, kind="stable"), keep an item while its
    # category has fewer than per_category picked, then reverse
    return []

Xn = X_test / np.linalg.norm(X_test, axis=1, keepdims=True)
Pn = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
for j in balanced_nearest(Xn[0] @ Pn.T, DATA["m06"]["train"]["y"])[-3:]:
    print(DATA["m06"]["labels"][DATA["m06"]["train"]["y"][j]], "|", DATA["m06"]["train"]["texts"][j])
