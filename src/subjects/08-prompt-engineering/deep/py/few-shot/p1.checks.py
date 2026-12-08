import base64
import numpy as np
V = DATA["m06"]["vectors"]
X = np.frombuffer(base64.b64decode(V["int8_b64"]), dtype=np.int8).reshape(-1, V["dim"]) * V["scale"]
YTR, YTE = np.array(DATA["m06"]["train"]["y"]), np.array(DATA["m06"]["test"]["y"])

def check_toy(ns):
    pool = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    got = np.asarray(ns["nearest"](np.array([[3.0, 0.1]]), pool, 3)).tolist()
    assert got == [[0, 3, 2]], f"cosine, not distance: [1, 0] and [2, 0] point the same way (tie: lower index first), then [1, 1]; got {got}"

def check_shape(ns):
    got = np.asarray(ns["nearest"](X[400:410], X[:400], 4))
    assert got.shape == (10, 4), f"one row of k indices per query: shape {got.shape}"

def check_real(ns):
    idx = np.asarray(ns["nearest"](X[400:], X[:400], 1))[:, 0]
    right = int((YTR[idx] == YTE).sum())
    assert right == 359, f"the nearest training query has the test query's category for 359 of 400 test queries; got {right}"
    sims = (X[400:] / np.linalg.norm(X[400:], axis=1, keepdims=True)) @ (X[:400] / np.linalg.norm(X[:400], axis=1, keepdims=True)).T
    idx8 = np.asarray(ns["nearest"](X[400:], X[:400], 8))
    s = np.take_along_axis(sims, idx8, axis=1)
    assert (np.diff(s, axis=1) <= 1e-12).all(), "most similar first"
