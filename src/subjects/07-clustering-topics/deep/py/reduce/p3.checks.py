import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]
U5 = np.array(DATA["umap5"])

def pca5():
    Xc = V - V.mean(axis=0)
    return Xc @ np.linalg.svd(Xc, full_matrices=False)[2][:5].T

def check_toy(ns):
    pts = np.array([[0.0, 0], [1, 0], [0, 5], [3, 5]])
    got = ns["kept"](pts, pts[:, :1], k=1)
    assert abs(got - 0.25) < 1e-9, f"dropping the second coordinate keeps 1 of 4 nearest neighbours, got {got}"
    assert ns["kept"](V, V) == 1.0, "a space compared with itself keeps every neighbour"

def check_pca(ns):
    got = ns["kept"](V, pca5())
    assert abs(got - 0.5483) < 0.001, f"PCA to 5 dimensions keeps 54.8% of each query's 10 nearest neighbours, got {got:.4f}"

def check_umap(ns):
    k, a = ns["kept"](V, U5), ns["agreement"](U5, y)
    assert abs(k - 0.635) < 0.001, f"UMAP to 5 dimensions keeps 63.5% of the 10 nearest neighbours, got {k:.4f}"
    assert abs(a - 0.9472) < 0.001, f"yet 94.7% of its neighbours share the query's intent (93.7% in 384-D), got {a:.4f}"
