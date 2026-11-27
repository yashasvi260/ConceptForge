import numpy as np

def cross_entropy(logits, targets, ignore_index=-100):
    """Mean of -log softmax(logits)[target] over the positions whose target isn't ignore_index.
    logits: (N, V) scores; targets: (N,) token ids."""
    logits = np.asarray(logits, dtype=float)
    targets = np.asarray(targets)
    s = logits - logits.max(axis=1, keepdims=True)
    logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    keep = targets != ignore_index
    picked = logp[np.arange(len(targets))[keep], targets[keep]]
    return float(-picked.mean())

print(cross_entropy([[2.0, 1.0, 0.0]], [0]), cross_entropy(np.zeros((2, 50257)), [5, 7]))
