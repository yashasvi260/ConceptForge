import numpy as np
y = DATA["y"]["test"]
pred = np.argmax(DATA["minilm"]["test_probs"], axis=1)

def check_small_case(ns):
    got = np.asarray(ns["confusion_matrix"]([0, 0, 1, 1], [0, 1, 1, -1], 2))
    assert got.tolist() == [[1, 1], [0, 1]], f"rows are the true class and -1 is not counted: expected [[1, 1], [0, 1]], got {got.tolist()}"

def check_real_head(ns):
    cm = np.asarray(ns["confusion_matrix"](y, pred, 10))
    assert cm.sum() == 400, f"all 400 test queries are counted, got {cm.sum()}"
    assert (cm.sum(axis=1) == 40).all(), "every row adds up to 40: each label has 40 test queries"
    assert cm[4, 3] == 8, f"8 unknown_payment queries were predicted as compromised, got {cm[4, 3]}"
