import base64
import numpy as np
y = np.array(DATA["y"])
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]

def ari(a, b):
    t = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(t, (a, b), 1)
    p = lambda n: (n * (n - 1) / 2).sum()
    i, r, c = p(t), p(t.sum(1)), p(t.sum(0)); e = r * c / p(np.array([len(a)]))
    return (i - e) / ((r + c) / 2 - e)

def check_lower_start(ns):
    start = [ns["sq_dist"](V, np.asarray(ns["greedy_kmeanspp"](V, 18, np.random.default_rng(s)))).min(axis=1).sum() for s in range(20)]
    got = float(np.mean(start))
    assert got < 380, f"keeping the best of 4 candidates should start much lower (plain k-means++: about 419, random: about 444); mean over 20 seeds {got:.1f}"

def check_better_clusters(ns):
    scores = [ari(ns["lloyd"](V, ns["greedy_kmeanspp"](V, 18, np.random.default_rng(s)))[0], y) for s in range(20)]
    got = float(np.mean(scores))
    assert got > 0.76, f"after Lloyd, greedy starts reach ARI about 0.79 on average (plain k-means++: 0.71); got {got:.3f}"
