Q = {q["q"]: q for q in DATA["queries"]}
WARSAW = Q["What year did King Sigismund III Vasa move his court to Warsaw?"]
RANKING = ["d3", "d7", "d1", "d9", "d4"]
REL = {"d7", "d4", "d8"}

def check_recall_precision(ns):
    r = ns["recall_at_k"](RANKING, REL, 3)
    assert abs(r - 1 / 3) < 1e-9, f"top 3 holds d7, one of the 3 relevant documents: recall@3 should be 0.333, got {r}"
    p = ns["precision_at_k"](RANKING, REL, 3)
    assert abs(p - 1 / 3) < 1e-9, f"1 of the top 3 is relevant: precision@3 should be 0.333, got {p}"
    p5 = ns["precision_at_k"](RANKING, REL, 5)
    assert abs(p5 - 0.4) < 1e-9, f"2 of the top 5 are relevant: precision@5 should be 0.4, got {p5}"
    r5 = ns["recall_at_k"](RANKING, REL, 5)
    assert abs(r5 - 2 / 3) < 1e-9, f"d8 was never retrieved, so recall@5 is 2/3, got {r5}"

def check_reciprocal_rank(ns):
    rr = ns["reciprocal_rank"](RANKING, REL)
    assert abs(rr - 0.5) < 1e-9, f"the first relevant document (d7) is at rank 2: expected 0.5, got {rr}"
    assert ns["reciprocal_rank"](RANKING, {"d8"}) == 0, "nothing relevant retrieved: reciprocal rank 0"
    w = ns["reciprocal_rank"](WARSAW["top"], {WARSAW["gold"]})
    assert abs(w - 0.5) < 1e-9, f"the Warsaw question's gold paragraph is ranked 2nd: expected 0.5, got {w}"

def check_average_precision(ns):
    ap = ns["average_precision"](RANKING, REL)
    want = (1 / 2 + 2 / 5) / 3
    assert abs(ap - want) < 1e-9, f"(1/2 + 2/5) / 3 = {want:.4f}: the missed d8 still counts in the denominator, got {ap}"
    one = ns["average_precision"](RANKING, {"d9"})
    assert abs(one - 0.25) < 1e-9, f"with ONE relevant document, AP is its reciprocal rank (1/4), got {one}"
