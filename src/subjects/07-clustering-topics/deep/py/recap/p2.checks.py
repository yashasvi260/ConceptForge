import numpy as np
T = DATA["topics"]; F = DATA["fresh"]

def check_toy(ns):
    V = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    new = [int(t) for t in ns["assign_new"](np.array([[0.8, 0.3], [0.2, 0.7]]), V, [0, 0, 1, 1])]
    assert new == [0, 1], f"each new point goes to the nearer topic in angle: got {new}"
    m = ns["majority_match"]([0, -1], [5, 6], [0, 0, 1, 1], [5, 5, 6, 6])
    assert m == 0.5, f"noise counts as a miss, so one of two: got {m}"

def check_recorded(ns):
    m = ns["majority_match"](F["assigned"], F["y"], T["assign"], DATA["y"])
    assert abs(m - F["majority_match"]) < 1e-4, f"BERTopic's own assignments of the held-back queries should score {F['majority_match']}, got {m:.4f}"
