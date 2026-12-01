import numpy as np

def check_descends(ns):
    W, b, losses = ns["train"](ns["X_train"], DATA["y"]["train"], 10)
    assert len(losses) == 300, f"one loss per step: 300, got {len(losses)}"
    assert abs(losses[0] - np.log(10)) < 1e-6, f"the first loss is ln 10 = 2.3026, got {losses[0]:.4f}"
    assert abs(losses[-1] - 0.3673) < 2e-3, f"after 300 steps the loss is 0.367, got {losses[-1]:.4f}"

def check_accuracy(ns):
    W, b, _ = ns["train"](ns["X_train"], DATA["y"]["train"], 10)
    got = ns["accuracy"](W, b, ns["X_val"], DATA["y"]["val"])
    assert abs(got - 0.89) < 0.011, f"validation accuracy is about 0.89, got {got}"
