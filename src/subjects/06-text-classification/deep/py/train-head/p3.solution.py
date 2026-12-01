def select_l2(X_tr, y_tr, X_va, y_va, grid):
    """The l2 with the best validation accuracy (ties: the larger l2). Returns (l2, validation accuracy)."""
    best = None
    for l2 in sorted(grid, reverse=True):
        W, b, _ = train(X_tr, y_tr, 10, l2=l2)
        acc = accuracy(W, b, X_va, y_va)
        if best is None or acc > best[1]:
            best = (l2, acc)
    return best

print(select_l2(X_train, DATA["y"]["train"], X_val, DATA["y"]["val"], [0.0, 1e-4, 1e-3, 1e-2, 1e-1]))
