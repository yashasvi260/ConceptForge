def train(X, y, classes, l2=0.0, lr=2.0, steps=300):
    """Full-batch gradient descent from zero weights. Returns (W, b, losses)."""
    W, b, losses = np.zeros((X.shape[1], classes)), np.zeros(classes), [0.0]
    # TODO
    return W, b, losses

def accuracy(W, b, X, y):
    return float(((X @ W + b).argmax(axis=1) == np.asarray(y)).mean())

W, b, losses = train(X_train, DATA["y"]["train"], 10)
print(losses[0], losses[-1], accuracy(W, b, X_val, DATA["y"]["val"]))
