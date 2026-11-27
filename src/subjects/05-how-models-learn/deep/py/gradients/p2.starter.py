import numpy as np

def softmax_ce_grad(z, y):
    """Cross-entropy loss for logits z (1-D) and target index y, and its gradient with respect to z."""
    z = np.asarray(z, dtype=float)
    s = z - z.max()
    p = np.exp(s) / np.exp(s).sum()
    loss = float(-np.log(p[y]))
    # TODO: the gradient of the loss with respect to every logit
    grad = np.zeros_like(z)
    return loss, grad

print(softmax_ce_grad([2.0, 1.0, 0.0], 0))
