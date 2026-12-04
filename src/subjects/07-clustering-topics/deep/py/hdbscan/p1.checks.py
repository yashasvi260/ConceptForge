import numpy as np
Z = np.array(DATA["umap5"])

def check_toy(ns):
    pts = np.array([[0.0], [1], [2], [10]])
    core = ns["core_distances"](pts, 2)
    assert np.allclose(core, [2, 1, 2, 9]), f"2nd nearest OTHER point: 2, 1, 2 and 9; got {np.round(core, 3).tolist()} (is the point itself in column 0?)"
    M = ns["mutual_reachability"](pts, 2)
    assert M[0, 1] == 2 and M[1, 2] == 2 and M[2, 3] == 9, f"0–1 are 1 apart but 0's core is 2, so their mutual reachability is 2; got {M.tolist()}"
    assert np.allclose(np.diag(M), 0), "the diagonal should be 0"

def check_queries(ns):
    core = ns["core_distances"](Z)
    assert abs(core.mean() - 0.2319) < 1e-3, f"in the UMAP 5-D space the mean distance to the 10th other query is 0.232, got {core.mean():.4f}"
    M = ns["mutual_reachability"](Z)
    assert np.allclose(M, M.T), "mutual reachability is symmetric"
    off = ~np.eye(len(Z), dtype=bool)
    assert (M[off] >= core[:, None].repeat(len(Z), 1)[off] - 1e-12).all(), "no pair can be closer than either point's core distance"
