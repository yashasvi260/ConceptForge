import numpy as np
R = DATA["dense"]["rows"]

def check_unit_rows(ns):
    n = np.linalg.norm(ns["DOCS"], axis=1)
    assert np.allclose(n, 1), f"every decoded row should have length 1 (a dot product is then a cosine); lengths run {n.min():.3g} to {n.max():.3g}"

def check_top10(ns):
    for i in range(40):
        got = ns["search"](ns["QUESTIONS"][i], 10)
        assert list(got) == R[i]["top"], f"top 10 for {DATA['queries'][i]['q']!r} should be {R[i]['top']}, got {list(got)}"

def check_scores(ns):
    qv = ns["QUESTIONS"][0]
    top = ns["search"](qv, 3)
    got = [round(float(ns["DOCS"][j] @ qv), 4) for j in top]
    assert got == R[0]["topScores"][:3], f"the top three cosines for the first question are {R[0]['topScores'][:3]}, got {got}"
