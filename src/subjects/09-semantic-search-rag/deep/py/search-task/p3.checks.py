Q = {q["q"]: q for q in DATA["queries"]}
WARSAW = Q["What year did King Sigismund III Vasa move his court to Warsaw?"]
N = len(DATA["queries"])

def check_one_question(ns):
    got = list(ns["rank_overlap"](WARSAW["q"])[:10])
    assert got == WARSAW["top"], f"top 10 for the Warsaw question should be {WARSAW['top']}, got {got}"

def check_every_gold_rank(ns):
    wrong = [q["q"] for q in DATA["queries"][:60] if list(ns["rank_overlap"](q["q"])).index(q["gold"]) + 1 != q["goldRank"]]
    assert not wrong, f"{len(wrong)} of the first 60 questions put the gold paragraph at another rank, e.g. {wrong[0]!r}"

def check_evaluate(ns):
    rec, mrr = ns["evaluate"](10)
    want_rec = sum(q["goldRank"] <= 10 for q in DATA["queries"]) / N
    want_mrr = sum(1 / q["goldRank"] for q in DATA["queries"]) / N
    assert abs(rec - want_rec) < 1e-9, f"recall@10 over the 500 questions should be {want_rec:.3f}, got {rec}"
    assert abs(mrr - want_mrr) < 1e-9, f"MRR over the 500 questions should be {want_mrr:.4f}, got {mrr}"
