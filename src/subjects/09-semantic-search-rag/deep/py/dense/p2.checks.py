R = DATA["dense"]["rows"]
BM = [r["goldRank"] for r in DATA["bm25"]["rows"]]

def check_ranks(ns):
    got = list(ns["gold_ranks"]())
    want = [r["goldRank"] for r in R]
    assert len(got) == 500, f"one rank per answerable question (500), got {len(got)}"
    bad = [i for i in range(500) if got[i] != want[i]]
    assert not bad, f"{len(bad)} ranks differ, e.g. {DATA['queries'][bad[0]]['q']!r}: {want[bad[0]]}, got {got[bad[0]]}"

def check_paired(ns):
    d = [r["goldRank"] for r in R]
    better, worse, a, b, p = ns["paired"](d, BM)
    assert (better, worse) == (62, 107), f"dense ranks the gold paragraph higher in 62 questions and lower in 107; got {better}, {worse}"
    assert (a, b) == (38, 91), f"at rank 1 only dense is right 38 times and only BM25 91 times; got {a}, {b}"
    assert abs(p - 3.5e-06) < 1e-07, f"exact McNemar p should be about 3.5e-06, got {p:.2e}"

def check_symmetric(ns):
    x, y = [1, 1, 3, 2, 1], [1, 2, 1, 2, 5]
    assert ns["paired"](x, y)[2:4] == (2, 1), "rank 1 for one ranker only counts when the other ranker isn't also at rank 1"
