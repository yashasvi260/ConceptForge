import numpy as np
YTR, YTE = DATA["m06"]["train"]["y"], DATA["m06"]["test"]["y"]

def check_toy(ns):
    got = ns["balanced_nearest"]([0.9, 0.8, 0.1, 0.5, 0.7], [0, 0, 1, 1, 2])
    assert got == [3, 4, 0], f"one per category (0: item 0, 1: item 3, 2: item 4), least similar first: {got}"
    got = ns["balanced_nearest"]([0.9, 0.8, 0.1, 0.5, 0.7], [0, 0, 1, 1, 2], per_category=2)
    assert got == [2, 3, 4, 1, 0], f"two per category where there are two: {got}"

def check_real(ns):
    Xn = ns["X_test"] / np.linalg.norm(ns["X_test"], axis=1, keepdims=True)
    Pn = ns["X_train"] / np.linalg.norm(ns["X_train"], axis=1, keepdims=True)
    S = Xn @ Pn.T
    rows = [ns["balanced_nearest"](S[i], YTR) for i in range(len(YTE))]
    assert all(len(r) == 10 and len({YTR[j] for j in r}) == 10 for r in rows), "ten examples, one of each category"
    last = [r[-1] for r in rows]
    assert last == [int(np.argmax(S[i])) for i in range(len(YTE))], "the last example is the nearest of all"
    assert sum(YTR[j] == t for j, t in zip(last, YTE)) == 359, "so the example next to the query has its category for 359 of 400"
