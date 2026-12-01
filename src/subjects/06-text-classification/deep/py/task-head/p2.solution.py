def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def head(X, W, b):
    """Class probabilities for each row of X. W is (features, classes), b is (classes,)."""
    return softmax(X @ W + b)

def head_params(features, classes):
    """How many weights a linear head has, with one bias per class."""
    return features * classes + classes

print(head_params(384, 10), head_params(768, 77))
