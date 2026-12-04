import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]
G = DATA["umap_graph"]

def check_arc(ns):
    theta = np.arange(8) * 0.2
    arc = np.c_[np.cos(theta), np.sin(theta)]
    same = ns["trustworthiness"](arc, theta[:, None], k=2)
    assert abs(same - 1) < 1e-9, f"unrolling the arc onto a line keeps every neighbour: trustworthiness 1, got {same:.4f}"
    mixed = ns["trustworthiness"](arc, theta[[0, 4, 1, 5, 2, 6, 3, 7], None], k=2)
    assert abs(mixed - 23 / 36) < 1e-9, f"interleaving the points brings in far-away neighbours: 0.639, got {mixed:.4f}"

def check_umap(ns):
    t = ns["trustworthiness"](V, np.array(DATA["umap5"]))
    assert abs(t - G["trust_umap5"]) < 1e-4, f"the recorded UMAP 5-D space scores {G['trust_umap5']} (scikit-learn's value), got {t:.4f}"

def check_random(ns):
    t = ns["trustworthiness"](V, np.random.default_rng(0).normal(size=(540, 5)))
    assert abs(t - 0.5072) < 1e-3, f"random 5-D points score about 0.5, not 0: got {t:.4f}"
