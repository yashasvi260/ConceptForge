import numpy as np
HY = DATA["hybrid"]
GOLD = [q["gold"] for q in DATA["queries"]]

def check_minmax(ns):
    got = ns["minmax"](np.array([2.0, 4.0, 10.0]))
    assert np.allclose(got, [0, 0.25, 1]), f"min-max of [2, 4, 10] is [0, 0.25, 1]; got {got}"

def check_zscore(ns):
    got = ns["zscore"](np.array([1.0, 2.0, 3.0, 6.0]))
    assert abs(got.mean()) < 1e-9 and abs(got.std() - 1) < 1e-9, f"z-scores have mean 0 and standard deviation 1; got {got}"

def check_weight_ends(ns):
    for qi in (0, 16, 313):
        assert ns["rank_of"](ns["fuse"](qi, "minmax", 0.0), GOLD[qi]) == HY["ranks"]["bm25"][qi], "alpha = 0 is BM25 alone"
        assert ns["rank_of"](ns["fuse"](qi, "minmax", 1.0), GOLD[qi]) == HY["ranks"]["dense"][qi], "alpha = 1 is dense search alone"

def check_fused_ranks(ns):
    for norm in ("raw", "minmax", "z"):
        got = [ns["rank_of"](ns["fuse"](qi, norm), GOLD[qi]) for qi in range(500)]
        bad = [qi for qi in range(500) if got[qi] != HY["ranks"][norm][qi]]
        assert not bad, f"{norm} at alpha = 0.5: the gold paragraph's rank differs for {len(bad)} questions, e.g. question {bad[0]}: {got[bad[0]]} instead of {HY['ranks'][norm][bad[0]]}"
