import numpy as np

def forward_backward(P, X, y):
    """Mean cross-entropy of the next character, and the gradient of every parameter, written by hand.
    Forward: e = E[X] flattened (B × k·d); a = e @ W1 + b1; h = tanh(a); z = h @ W2 + b2; p = softmax(z)."""
    B = len(y)
    e = P["E"][X].reshape(B, -1)
    h = np.tanh(e @ P["W1"] + P["b1"])
    z = h @ P["W2"] + P["b2"]
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    loss = float(-np.log(p[np.arange(B), y]).mean())
    dz = p.copy()
    dz[np.arange(B), y] -= 1                       # p − y, step 2
    dz /= B                                        # the loss is a mean over the batch
    grads = {"W2": h.T @ dz, "b2": dz.sum(axis=0)}
    da = (dz @ P["W2"].T) * (1 - h ** 2)           # back through tanh
    grads["W1"] = e.T @ da
    grads["b1"] = da.sum(axis=0)
    de = (da @ P["W1"].T).reshape(X.shape[0], X.shape[1], -1)
    gE = np.zeros_like(P["E"])
    np.add.at(gE, X, de)                           # a character used twice gets both contributions
    grads["E"] = gE
    return loss, grads

P = init_params(len(chars), K, 16, 128, np.random.default_rng(0))
X, y = make_batch(tr, K, 64, np.random.default_rng(1))
loss, g = forward_backward(P, X, y)
print("loss at start", round(loss, 4), "vs ln V =", round(np.log(len(chars)), 4))
