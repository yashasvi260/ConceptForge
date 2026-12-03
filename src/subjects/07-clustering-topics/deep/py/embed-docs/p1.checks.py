import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]

def check_cosine_not_dot(ns):
    nn = ns["knn"]([[0, 1], [10, 1], [0.1, 0.5]], 1).ravel()
    assert nn[0] == 2, f"[0, 1] points almost the same way as [0.1, 0.5] (cosine 0.98) but has a larger dot product with [10, 1]: nearest should be row 2, got {nn[0]}"

def check_not_itself(ns):
    nn = np.asarray(ns["knn"](V, 10))
    assert nn.shape == (len(y), 10), f"want one row of 10 neighbours per query, got shape {nn.shape}"
    assert not (nn == np.arange(len(y))[:, None]).any(), "a query must not be its own nearest neighbour"

def check_minilm_neighbours(ns):
    nn = np.asarray(ns["knn"](V, 10))
    got = (y[nn] == y[:, None]).mean()
    assert abs(got - 0.9372) < 3e-4, f"on the stored MiniLM vectors, 93.72% of the 10 nearest neighbours share the query's intent; yours give {got:.4f}"
