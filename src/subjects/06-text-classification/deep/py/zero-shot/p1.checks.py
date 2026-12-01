import numpy as np
y = np.array(DATA["y"]["test"])

def check_real(ns):
    got = float((ns["zero_shot"](ns["X_test"], DATA["label_vectors"]["descriptions"]) == y).mean())
    assert abs(got - 0.76) < 1e-9, f"descriptions get 304 of 400 right (0.76), got {got}"

def check_length_does_not_matter(ns):
    L = np.array([[1.0, 0.0], [10.0, 10.0]])
    got = ns["zero_shot"](np.array([[1.0, 0.1]]), L)
    assert got[0] == 0, "cosine ignores length: the long label vector must not win just because it is long"
