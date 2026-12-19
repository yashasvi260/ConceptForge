IX = DATA["index"]
TITLES = [d["title"] for d in DATA["docs"]]

def check_cost(ns):
    got = ns["cost"](10_000_000, 384)
    assert tuple(got) == (15_360_000_000, 3_840_000_000), f"10 million × 384 float32 numbers: 15,360,000,000 bytes (4 each) and 3,840,000,000 multiply-adds; got {got}"
    assert tuple(ns["cost"](343, 384)) == (526_848, 131_712), "our 343 paragraphs: about half a megabyte"

def check_exact(ns):
    top, n = ns["exact"](0)
    assert n == 343, f"exact search scores every paragraph: 343 comparisons, got {n}"
    assert len(top) == 10, f"ten results, got {len(top)}"
    assert top[0] == DATA["dense"]["rows"][0]["top"][0], "the first result should be lesson 3's top paragraph for this question"
    hits = sum(ns["GOLD"][qi] in ns["exact"](qi)[0] for qi in range(500))
    assert hits == IX["exactGoldHits"], f"exact search puts the gold paragraph in the top 10 for {IX['exactGoldHits']} of 500 questions, got {hits}"

def check_allowed(ns):
    allowed = [j for j, t in enumerate(TITLES) if t == TITLES[ns["GOLD"][0]]]
    top, n = ns["exact"](0, allowed=allowed)
    assert n == len(allowed), f"a filtered exact search scores only the {len(allowed)} allowed paragraphs, got {n}"
    assert set(top) <= set(allowed), "every result must be allowed"
    assert ns["exact"](5, k=3, allowed=[4, 2, 9])[0] == sorted([4, 2, 9], key=lambda j: -ns["SIMS"][5][j]), "best first"

def check_recall(ns):
    r = ns["recall"]
    assert r([1, 2, 3], [3, 2, 1]) == 1.0, "order doesn't matter"
    assert r([1, 2, 7, 8], [1, 2, 3, 4]) == 0.5, "two of four found"
    assert r([], [1, 2]) == 0.0
