import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]
G = DATA["umap_graph"]

def check_toy(ns):
    idx = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]])
    d = np.array([[0.0, 1, 3], [0, 1, 2], [0, 2, 3]])
    W = ns["membership"](idx, d, np.array([1.0, 1, 2]), np.array([1.0, 1, 1]))
    want = [[0, 1, np.exp(-2)], [1, 0, np.exp(-1)], [np.exp(-1), 1, 0]]
    assert np.allclose(W, want), f"each point's nearest neighbour gets weight 1, the rest exp(−(d − ρ)/σ); got {np.round(W, 3).tolist()}"
    U = ns["fuzzy_union"](W)
    assert abs(U[0, 2] - (np.exp(-2) + np.exp(-1) - np.exp(-3))) < 1e-9, f"0–2: e^−2 one way, e^−1 the other, union a + b − ab = 0.450; got {U[0, 2]:.3f}"

def check_graph(ns):
    idx, d = ns["knn"](V, 15)
    U = ns["fuzzy_union"](ns["membership"](idx, d, np.array(G["rho"]), np.array(G["sigma"])))
    assert np.allclose(U, U.T), "the union should be symmetric"
    assert U.max() <= 1 + 1e-9, f"weights are probabilities: none above 1, got {U.max():.3f}"
    assert abs(U.sum() - G["sum"]) < 0.1, f"the 540-query graph's weights add up to {G['sum']} in umap-learn, got {U.sum():.2f}"
