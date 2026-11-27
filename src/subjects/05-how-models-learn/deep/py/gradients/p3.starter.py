import numpy as np

def two_layer(x, y, W1, b1, W2, b2):
    """h = tanh(x W1 + b1); z = h W2 + b2; loss = cross-entropy(z, y).
    Returns the loss and a dict of gradients with the same shapes as W1, b1, W2, b2."""
    h = np.tanh(x @ W1 + b1)
    z = h @ W2 + b2
    loss, dz = softmax_ce_grad(z, y)
    # TODO: backwards from dz: dW2, db2, then through tanh to dW1, db1
    grads = {"W1": np.zeros_like(W1), "b1": np.zeros_like(b1), "W2": np.zeros_like(W2), "b2": np.zeros_like(b2)}
    return loss, grads

rng = np.random.default_rng(0)
P = dict(W1=rng.normal(size=(2, 3)), b1=np.zeros(3), W2=rng.normal(size=(3, 2)), b2=np.zeros(2))
print(two_layer(np.array([1.0, -0.5]), 1, **P)[0])
