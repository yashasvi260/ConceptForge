import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(__import__("base64").b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]
V = V / np.linalg.norm(V, axis=1, keepdims=True)

def check_small_case(ns):
    pts = np.array([[1, 0], [0.99, 0.141], [0, 1], [0.141, 0.99]])
    got = ns["silhouette"](pts, [0, 0, 1, 1])
    assert got > 0.95, f"two tight, far-apart pairs score close to 1, got {got:.3f}"
    bad = ns["silhouette"](pts, [0, 1, 0, 1])
    assert bad < 0, f"the same points grouped across the gap score below 0, got {bad:.3f}"

def check_true_labels(ns):
    got = ns["silhouette"](V, y)
    want = DATA["silhouette_truth"]
    assert abs(got - want) < 2e-3, f"silhouette of the true intents on the 540 MiniLM vectors is {want} (scikit-learn), got {got:.4f}"
