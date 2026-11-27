import numpy as np

def _params(seed, d_in=4, d_h=5, d_out=3):
    rng = np.random.default_rng(seed)
    return rng.normal(size=d_in), dict(W1=rng.normal(size=(d_in, d_h)), b1=rng.normal(size=d_h), W2=rng.normal(size=(d_h, d_out)), b2=rng.normal(size=d_out))

def check_shapes(ns):
    x, P = _params(1)
    _, g = ns["two_layer"](x, 2, **P)
    for k in P:
        assert np.shape(g[k]) == np.shape(P[k]), f"grads['{k}'] must have the shape of {k} {np.shape(P[k])}, got {np.shape(g[k])}"

def check_gradient_check(ns):
    for seed in (1, 2):
        x, P = _params(seed)
        _, g = ns["two_layer"](x, 0, **P)
        for k in P:
            def f(v, k=k):
                Q = dict(P); Q[k] = v
                return ns["two_layer"](x, 0, **Q)[0]
            num = ns["numeric_grad"](f, P[k])
            assert np.allclose(g[k], num, rtol=0, atol=1e-6), f"gradient check failed for {k}: backprop {np.round(g[k], 4).tolist()} vs finite differences {np.round(num, 4).tolist()}"
