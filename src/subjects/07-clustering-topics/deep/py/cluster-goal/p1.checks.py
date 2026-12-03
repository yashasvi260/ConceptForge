import numpy as np
y = np.array(DATA["y"])
topics = np.array(DATA["topics"]["assign"])

def check_small_case(ns):
    got = np.asarray(ns["contingency"]([0, 0, 1, 1, -1], [0, 0, 0, 1, 1]))
    assert got.tolist() == [[2, 0], [1, 1]], f"two clusters, noise left out: expected [[2, 0], [1, 1]], got {got.tolist()}"
    p = ns["purity"]([0, 0, 1, 1, -1], [0, 0, 0, 1, 1])
    assert abs(p - 0.6) < 1e-9, f"3 of 5 points are in a cluster whose majority is their label (the noise point is wrong): expected 0.6, got {p}"

def check_bertopic(ns):
    table = np.asarray(ns["contingency"](topics, y))
    assert table.sum() == (topics != -1).sum(), f"every clustered point is counted once, got {table.sum()}"
    p = ns["purity"](topics, y)
    assert abs(p - DATA["topics"]["score"]["purity"]) < 1e-4, f"purity of the recorded BERTopic run is {DATA['topics']['score']['purity']}, got {p:.4f}"

def check_singletons(ns):
    p = ns["purity"](np.arange(len(y)), y)
    assert abs(p - 1.0) < 1e-9, f"every point alone in its own cluster is perfectly pure: expected 1.0, got {p}"
