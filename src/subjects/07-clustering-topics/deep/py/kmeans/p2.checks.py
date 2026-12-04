import numpy as np
rng0 = np.random.default_rng(1)
BLOBS = np.vstack([rng0.normal(c, 0.1, (10, 2)) for c in ([0, 0], [10, 0], [0, 10])])
BLOB = np.repeat([0, 1, 2], 10)

def check_weights(ns):
    got = np.asarray(ns["d2_weights"]([[0], [1], [3]], [[0]]))
    assert np.allclose(got, [0, 0.1, 0.9]), f"squared distances 0, 1, 9 give odds [0, 0.1, 0.9], got {got}"
    got = np.asarray(ns["d2_weights"]([[0], [1], [3], [4]], [[0], [4]]))
    assert np.allclose(got, [0, 0.5, 0.5, 0]), f"use the NEAREST chosen centre: want [0, 0.5, 0.5, 0], got {got}"

def check_spreads_out(ns):
    ok = 0
    for s in range(100):
        C = np.asarray(ns["kmeanspp"](BLOBS, 3, np.random.default_rng(s)))
        assert C.shape == (3, 2), f"want 3 centres of 2 numbers, got shape {C.shape}"
        rows = [int(np.where(np.isclose(BLOBS, c).all(axis=1))[0][0]) for c in C]
        ok += len(set(BLOB[rows])) == 3
    assert ok >= 90, f"three far-apart blobs: k-means++ should start one centre in each blob almost every time (random starts: about 1 in 3); got {ok} of 100"
