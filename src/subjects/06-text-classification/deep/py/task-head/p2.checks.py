import numpy as np

def check_probabilities(ns):
    rng = np.random.default_rng(0)
    X, W, b = rng.normal(size=(5, 4)), rng.normal(size=(4, 3)), np.array([0.1, -0.2, 0.3])
    p = ns["head"](X, W, b)
    assert p.shape == (5, 3) and np.allclose(p.sum(axis=1), 1), "each row of probabilities adds up to 1"
    z = X @ W + b
    e = np.exp(z)
    assert np.allclose(p, e / e.sum(axis=1, keepdims=True)), "p = softmax(X W + b)"

def check_large_logits(ns):
    p = ns["softmax"](np.array([[1000.0, 1001.0]]))
    assert np.isfinite(p).all(), "logits of 1000 must not overflow: subtract the maximum first"
    assert abs(p[0, 1] - 0.731) < 1e-3

def check_params(ns):
    assert ns["head_params"](384, 10) == DATA["minilm"]["head_params"], "MiniLM head: 384 × 10 + 10 = 3,850"
    assert ns["head_params"](768, 77) == DATA["bert"]["head_params"], "BERT-Banking77's head: 768 × 77 + 77 = 59,213"
