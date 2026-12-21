import numpy as np
HY = DATA["hybrid"]
GOLD = [q["gold"] for q in DATA["queries"]]
R = HY["ranks"]

def check_tune(ns):
    for norm, want in (("minmax", 0.55), ("z", 0.65)):
        a, on_a, on_b = ns["tune"](norm)
        i = HY["alphas"].index(want)
        assert a == want, f"{norm}: the best alpha on half A is {want}; got {a}"
        assert abs(on_a - HY["sweep"][norm][i]["A"][2] / 250) < 1e-8, f"{norm}: MRR on half A"
        assert abs(on_b - HY["sweep"][norm][i]["B"][2] / 250) < 1e-8, f"{norm}: report the held-out half B, not A"

def check_mcnemar(ns):
    a, c, p = ns["mcnemar"](R["z"], R["bm25"], 1)
    assert (a, c) == (21, 2), f"z-score is right alone at rank 1 on 21 questions, BM25 on 2; got {(a, c)}"
    assert abs(p - 6.604194641113281e-05) < 1e-12, f"exact two-sided p for 21 against 2 is 0.000066; got {p}"
    a, c, p = ns["mcnemar"](R["rrf"], R["bm25"], 1)
    assert (a, c) == (25, 40) and abs(p - 0.08168153394154005) < 1e-9, f"RRF against BM25 at hit@1: 25 against 40, p = 0.082; got {(a, c, p)}"
    assert ns["mcnemar"]([1, 5], [1, 5], 1)[2] == 1.0, "no disagreements: p = 1"
