def softmax(z):
    # TODO: subtract the row maximum first, so exp() cannot overflow
    return z

def head(X, W, b):
    """Class probabilities for each row of X. W is (features, classes), b is (classes,)."""
    # TODO
    return np.zeros((len(X), len(b)))

def head_params(features, classes):
    """How many weights a linear head has, with one bias per class."""
    # TODO
    return 0

print(head_params(384, 10), head_params(768, 77))
