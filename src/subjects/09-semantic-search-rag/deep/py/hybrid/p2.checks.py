import numpy as np
HY = DATA["hybrid"]
GOLD = [q["gold"] for q in DATA["queries"]]

def check_ranks(ns):
    s = ns["DENSE"][16]
    r = ns["ranks"](s)
    assert sorted(r) == list(range(1, 344)), "every paragraph gets one rank, from 1 to 343"
    assert r[int(np.argmax(s))] == 1 and r[int(np.argmin(s))] == 343, "the highest score ranks 1, the lowest 343"
    for qi in (0, 16, 313):
        assert ns["ranks"](ns["BM25"][qi])[GOLD[qi]] == HY["ranks"]["bm25"][qi], f"question {qi}: BM25 rank of the gold paragraph"

def check_rrf(ns):
    got = [ns["rank_of"](ns["rrf"](qi), GOLD[qi]) for qi in range(500)]
    bad = [qi for qi in range(500) if got[qi] != HY["ranks"]["rrf"][qi]]
    assert not bad, f"RRF at k = 60 ranks the gold paragraph differently for {len(bad)} questions, e.g. question {bad[0]}"

def check_k0(ns):
    hit1 = sum(ns["rank_of"](ns["rrf"](qi, k=0), GOLD[qi]) == 1 for qi in range(500))
    want = HY["rrfK"][HY["ks"].index(0)]["all"][0]
    assert hit1 == want, f"with k = 0 the gold paragraph is first for {want} questions; got {hit1}"
