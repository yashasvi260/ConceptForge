import base64
import numpy as np
X = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384) * DATA["vectors"]["scale"]
X_train, X_val, X_test = X[:400], X[400:600], X[600:]

def loss_and_grad(W, b, X, y, l2):
    """Mean cross-entropy + (l2 / 2) · sum(W²), and its gradients for W (features, classes) and b (classes,)."""
    # TODO: softmax, the loss, then d = p − onehot(y)
    return 0.0, np.zeros_like(W), np.zeros_like(b)

print(loss_and_grad(np.zeros((384, 10)), np.zeros(10), X_train, DATA["y"]["train"], 0.0)[0])
