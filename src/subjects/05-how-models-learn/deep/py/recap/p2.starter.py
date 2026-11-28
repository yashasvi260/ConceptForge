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
    # TODO backward (step 2): dz = (p - onehot(y)) / B; then W2, b2; dh; da = dh·(1 - h²); W1, b1;
    # de, reshaped to (B, k, d) and added into E's rows with np.add.at
    grads = {k: np.zeros_like(v) for k, v in P.items()}
    return loss, grads

P = init_params(len(chars), K, 16, 128, np.random.default_rng(0))
X, y = make_batch(tr, K, 64, np.random.default_rng(1))
loss, g = forward_backward(P, X, y)
print("loss at start", round(loss, 4), "vs ln V =", round(np.log(len(chars)), 4))
