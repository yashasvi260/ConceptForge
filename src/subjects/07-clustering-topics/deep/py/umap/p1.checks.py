import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]
G = DATA["umap_graph"]

def check_toy(ns):
    rho, sigma = ns["smooth_knn"](np.array([[0.0, 1, 2, 3]]))
    assert abs(rho[0] - 1) < 1e-9, f"rho is the distance to the nearest OTHER point (1 here), got {rho[0]}"
    assert abs(sigma[0] - 2.0781) < 1e-3, f"weights 1, e^(−1/σ), e^(−2/σ) must add to log2(4) = 2, so σ = 2.078; got {sigma[0]:.4f}"

def check_target(ns):
    idx, d = ns["knn"](V, 15)
    rho, sigma = ns["smooth_knn"](d)
    sums = np.exp(-np.maximum(d[:, 1:] - rho[:, None], 0) / sigma[:, None]).sum(axis=1)
    assert np.allclose(sums, np.log2(15), atol=1e-4), f"every query's weights should add up to log2(15) = 3.907; got {sums.min():.3f} to {sums.max():.3f}"

def check_umap_learn(ns):
    idx, d = ns["knn"](V, 15)
    rho, sigma = ns["smooth_knn"](d)
    assert np.allclose(rho, G["rho"], atol=1e-5), "rho should equal umap-learn's for every query (n_neighbors = 15, cosine)"
    worst = np.abs(sigma - np.array(G["sigma"])).max()
    assert worst < 1e-4, f"sigma should equal umap-learn's for every query; largest difference {worst:.6f}"
