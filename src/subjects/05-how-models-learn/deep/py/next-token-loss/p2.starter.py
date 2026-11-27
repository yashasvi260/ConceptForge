import numpy as np

def cross_entropy(logits, targets, ignore_index=-100):
    """Mean of -log softmax(logits)[target] over the positions whose target isn't ignore_index.
    logits: (N, V) scores; targets: (N,) token ids."""
    logits = np.asarray(logits, dtype=float)
    targets = np.asarray(targets)
    # TODO: a stable log-softmax per row, pick each row's target, drop ignored rows, average
    return 0.0

print(cross_entropy([[2.0, 1.0, 0.0]], [0]), cross_entropy(np.zeros((2, 50257)), [5, 7]))
