import numpy as np

def check_proba(ns):
    p = ns["proba"](np.array([[1.0, 0.0]]), np.array([[1.0, 3.0], [0.0, 0.0]]), np.array([0.0, 0.5]))
    assert np.allclose(p, [[1 / (1 + np.exp(2.5)), 1 / (1 + np.exp(-2.5))]]), f"softmax of [1, 3.5], got {p}"

def check_val(ns):
    W, b = ns["fit"](ns["X"]["train"], ns["Y"]["train"])
    acc = float((ns["proba"](ns["X"]["val"], W, b).argmax(axis=1) == ns["Y"]["val"]).mean())
    assert abs(acc - 0.89) < 0.011, f"validation accuracy is about 0.89, got {acc}"

def check_regularised(ns):
    big = np.abs(ns["fit"](ns["X"]["train"], ns["Y"]["train"], l2=0.0)[0]).sum()
    small = np.abs(ns["fit"](ns["X"]["train"], ns["Y"]["train"], l2=0.05)[0]).sum()
    assert small < 0.7 * big, "a larger l2 must shrink the weights"
