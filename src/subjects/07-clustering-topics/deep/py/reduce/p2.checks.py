import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]

def check_line(ns):
    rng = np.random.default_rng(0)
    t = rng.normal(size=200)
    Z, ratio = ns["pca"](np.c_[t, 2 * t + rng.normal(scale=0.1, size=200)], 1)
    assert np.shape(Z) == (200, 1), f"k = 1 should give one column per point, got shape {np.shape(Z)}"
    assert abs(ratio.sum() - 1) < 1e-9, f"the variance shares should add up to 1, got {ratio.sum():.4f}"
    assert ratio[0] > 0.999, f"points along a line: the first component holds over 99.9% of the variance, got {ratio[0]:.4f}"

def check_queries(ns):
    Z, ratio = ns["pca"](V, 5)
    assert abs(ratio[0] - 0.0991) < 0.0005, f"the first component holds 9.9% of the queries' variance, got {ratio[0]:.4f} (did you centre? use S², not S?)"
    assert abs(np.cumsum(ratio)[4] - 0.3638) < 0.0005, f"five components hold 36.4%, got {np.cumsum(ratio)[4]:.4f}"
    assert int(np.searchsorted(np.cumsum(ratio), 0.8) + 1) == 37, "37 components are needed for 80% of the variance"

def check_projection(ns):
    Z, ratio = ns["pca"](V, 5)
    assert np.allclose(np.asarray(Z).mean(axis=0), 0, atol=1e-9), "the projection should be centred: project the CENTRED data"
    var = (np.asarray(Z) ** 2).sum(axis=0) / ((V - V.mean(axis=0)) ** 2).sum()
    assert np.allclose(var, ratio[:5], atol=1e-6), f"column j's variance should be component j's share; got {np.round(var, 4).tolist()} (rows of Vt are the directions)"
