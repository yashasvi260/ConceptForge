import numpy as np
y = np.array(DATA["y"])
topics = np.array(DATA["topics"]["assign"])

def check_small_cases(ns):
    assert abs(ns["ari"]([0, 0, 1, 1], [0, 0, 1, 1]) - 1.0) < 1e-9, "identical groupings score 1"
    assert abs(ns["ari"]([5, 5, 9, 9], [0, 0, 1, 1]) - 1.0) < 1e-9, "cluster numbers are names: renaming them changes nothing"
    got = ns["ari"]([0, 1, 0, 1], [0, 0, 1, 1])
    assert abs(got - (-0.5)) < 1e-9, f"a grouping that splits every true pair scores below chance: expected -0.5, got {got}"

def check_bertopic(ns):
    got = ns["ari"](topics, y)
    want = DATA["topics"]["score"]["ari"]
    assert abs(got - want) < 1e-4, f"scikit-learn's ARI for the recorded BERTopic run is {want}, got {got:.4f}"

def check_purity_trap(ns):
    got = ns["ari"](np.arange(len(y)), y)
    assert abs(got) < 0.01, f"540 singleton clusters are 100% pure but ARI is about 0, got {got:.4f}"
