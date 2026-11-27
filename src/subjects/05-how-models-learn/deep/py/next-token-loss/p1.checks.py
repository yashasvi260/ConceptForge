import numpy as np
ids = DATA["train"]["objective"]["ids"]

def check_shifted(ns):
    x, y = ns["make_examples"](ids)
    assert len(x) == len(y) == len(ids) - 1, f"26 tokens give 25 examples; got {len(x)} inputs and {len(y)} targets"
    assert list(x) == ids[:-1], "the inputs are every token except the last"
    assert list(y) == ids[1:], "the target at each position is the NEXT token: ids[1:]"
    assert all(y[i] == x[i + 1] for i in range(len(x) - 1)), "each target is the following input"

def check_batch(ns):
    batch = np.arange(12).reshape(2, 6)
    X, Y = ns["batch_inputs_targets"](batch)
    assert np.shape(X) == np.shape(Y) == (2, 5), f"a (2, 6) batch gives (2, 5) inputs and targets; got {np.shape(X)}, {np.shape(Y)}"
    assert np.array_equal(Y, batch[:, 1:]) and np.array_equal(X, batch[:, :-1]), "shift along the sequence axis (axis 1), never across rows"

def check_count(ns):
    assert ns["predictions_per_step"](8, 1024) == 8184, "8 sequences of 1,024 tokens: 8 × 1,023 = 8,184 predictions"
    assert ns["predictions_per_step"](1, 26) == 25, "one 26-token sentence: 25 predictions"
