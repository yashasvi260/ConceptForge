import numpy as np
rng = np.random.default_rng(1)
X, y = rng.normal(size=(6, 4)), [0, 1, 2, 0, 1, 2]
W, b = rng.normal(size=(4, 3)), rng.normal(size=3)

def check_start_loss(ns):
    loss = ns["loss_and_grad"](np.zeros((4, 3)), np.zeros(3), X, y, 0.0)[0]
    assert abs(loss - np.log(3)) < 1e-9, f"with zero weights every class gets 1/3, so the loss is ln 3 = 1.0986, got {loss}"

def check_gradient(ns):
    f = lambda W, b: ns["loss_and_grad"](W, b, X, y, 0.1)[0]
    _, gW, gb = ns["loss_and_grad"](W, b, X, y, 0.1)
    for i in np.ndindex(W.shape):
        d = np.zeros_like(W); d[i] = 1e-5
        assert abs((f(W + d, b) - f(W - d, b)) / 2e-5 - gW[i]) < 1e-6, f"W gradient at {i} disagrees with the numerical gradient"
    for k in range(3):
        d = np.zeros(3); d[k] = 1e-5
        assert abs((f(W, b + d) - f(W, b - d)) / 2e-5 - gb[k]) < 1e-6, "b gradient disagrees with the numerical gradient (the bias is not regularised)"
