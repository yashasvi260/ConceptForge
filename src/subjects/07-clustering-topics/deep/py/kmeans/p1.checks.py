import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]

def check_toy(ns):
    pts = np.array([[0, 0], [0, 1], [5, 5], [5, 6]])
    labels, C, inertia, it = ns["lloyd"](pts, pts[[0, 1]])
    assert list(labels) == [0, 0, 1, 1], f"two pairs far apart should end in two clusters, got labels {list(labels)}"
    assert np.allclose(C, [[0, 0.5], [5, 5.5]]), f"each centre should end at its pair's mean, got {np.asarray(C).tolist()}"
    assert abs(inertia - 1.0) < 1e-9, f"inertia is the sum of SQUARED distances to the centres: 4 × 0.5² = 1.0, got {inertia}"

def check_converges(ns):
    labels, C, inertia, it = ns["lloyd"](V, V[:18])
    assert it == 14, f"from the first 18 queries as centres, labels stop changing after 14 iterations; got {it}"
    assert abs(inertia - 230.134) < 0.01, f"final inertia should be 230.134, got {inertia:.3f}"

def check_never_rises(ns):
    seen = [ns["lloyd"](V, V[:18], max_iter=m)[2] for m in range(1, 6)]
    assert all(b <= a + 1e-9 for a, b in zip(seen, seen[1:])), f"each assign-and-average step can only lower inertia, got {np.round(seen, 3).tolist()}"
