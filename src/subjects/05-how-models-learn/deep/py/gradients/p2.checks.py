import math
import numpy as np
g = DATA["train"]["grad_at_logits"]

def check_matches_numeric(ns):
    z = np.array([0.3, -1.2, 2.0, 0.7])
    _, grad = ns["softmax_ce_grad"](z, 1)
    num = ns["numeric_grad"](lambda v: ns["softmax_ce_grad"](v, 1)[0], z)
    assert np.allclose(grad, num, rtol=0, atol=1e-6), f"your gradient should match finite differences {np.round(num, 4)}, got {np.round(grad, 4)}"

def check_p_minus_y(ns):
    _, grad = ns["softmax_ce_grad"]([2.0, 1.0, 0.0], 0)
    p = np.exp([2.0, 1.0, 0.0]); p /= p.sum()
    assert np.allclose(grad, p - [1, 0, 0]), f"p − y = {np.round(p - [1, 0, 0], 4)}, got {np.round(grad, 4)}"
    assert abs(float(np.sum(grad))) < 1e-12, "the gradient sums to 0: the push up on the right token equals the push down on the rest"

def check_gpt2(ns):
    # GPT-2's real top-8 probabilities after "...of a good", plus one bucket holding the other 50,249 tokens.
    p = [r["p"] for r in g["rows"]]
    z = np.log(p + [1 - sum(p)])
    y = next(i for i, r in enumerate(g["rows"]) if r["y"] == 1)
    loss, grad = ns["softmax_ce_grad"](z, y)
    assert abs(grad[y] - g["rows"][y]["autograd"]) < 1e-5, f"PyTorch's autograd gave {g['rows'][y]['autograd']} at ' fortune'; got {grad[y]:.6f}"
    assert abs(loss + math.log(p[y])) < 1e-9, "the loss is -ln p(' fortune')"
