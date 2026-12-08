def balanced_nearest(sims, y_pool, per_category=1):
    """The per_category most similar pool items of every category, ordered from least to most similar,
    so the nearest example comes last, just before the query."""
    picked, count = [], {}
    for j in np.argsort(-np.asarray(sims), kind="stable"):
        c = y_pool[j]
        if count.get(c, 0) < per_category:
            picked.append(int(j))
            count[c] = count.get(c, 0) + 1
    return picked[::-1]

Xn = X_test / np.linalg.norm(X_test, axis=1, keepdims=True)
Pn = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
for j in balanced_nearest(Xn[0] @ Pn.T, DATA["m06"]["train"]["y"])[-3:]:
    print(DATA["m06"]["labels"][DATA["m06"]["train"]["y"][j]], "|", DATA["m06"]["train"]["texts"][j])
