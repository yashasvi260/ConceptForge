import numpy as np

def check_unit_centroids(ns):
    C = ns["centroids"](np.array([[1.0, 0], [0, 1.0], [0, 1.0]]), [0, 0, 1], 2)
    assert np.allclose(C, [[0.70711, 0.70711], [0, 1]], atol=1e-4), f"average the class's rows, then divide by the length, got {np.round(C, 3).tolist()}"

def check_real(ns):
    Xtr, Xte = ns["X_train"], ns["X_test"]
    C = ns["centroids"](Xtr, DATA["y"]["train"], 10)
    acc = float((ns["nearest"](Xte, C) == np.array(DATA["y"]["test"])).mean())
    assert abs(acc - 0.8625) < 1e-9, f"the nearest centroid gets 345 of 400 test queries right (0.8625), got {acc:.4f}"
