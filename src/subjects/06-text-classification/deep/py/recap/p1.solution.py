import base64
import numpy as np
X = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384) * DATA["vectors"]["scale"]
Y = {s: np.array(DATA["y"][s]) for s in ("train", "val", "test")}
X = {"train": X[:400], "val": X[400:600], "test": X[600:]}

def fit(X, y, classes=10, l2=1e-4, lr=2.0, steps=300):
    W, b, n = np.zeros((X.shape[1], classes)), np.zeros(classes), len(X)
    T = np.eye(classes)[y]
    for _ in range(steps):
        d = proba(X, W, b) - T
        W, b = W - lr * (X.T @ d / n + l2 * W), b - lr * d.mean(axis=0)
    return W, b

def proba(X, W, b):
    z = X @ W + b
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

W, b = fit(X["train"], Y["train"])
print((proba(X["val"], W, b).argmax(axis=1) == Y["val"]).mean())
