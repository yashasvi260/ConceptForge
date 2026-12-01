def select_l2(X_tr, y_tr, X_va, y_va, grid):
    """The l2 with the best validation accuracy (ties: the larger l2). Returns (l2, validation accuracy)."""
    # TODO: train once per value; score on the validation set only
    return grid[0], 0.0

print(select_l2(X_train, DATA["y"]["train"], X_val, DATA["y"]["val"], [0.0, 1e-4, 1e-3, 1e-2, 1e-1]))
