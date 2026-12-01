grid = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]

def check_choice(ns):
    l2, acc = ns["select_l2"](ns["X_train"], DATA["y"]["train"], ns["X_val"], DATA["y"]["val"], grid)
    assert l2 == 1e-4, f"0 and 1e-4 tie on validation (0.89), and the tie goes to the larger l2: 1e-4, got {l2}"
    assert abs(acc - 0.89) < 1e-9, f"return the validation accuracy, 0.89, got {acc}"

def check_uses_validation(ns):
    # With the labels of the validation set shuffled, a choice based on training accuracy would not change.
    yv = DATA["y"]["val"]
    bad = [(k + 1) % 10 for k in yv]
    _, acc = ns["select_l2"](ns["X_train"], DATA["y"]["train"], ns["X_val"], bad, grid[-2:])
    assert acc < 0.3, f"the returned accuracy must be measured on the validation labels you were given, got {acc}"
