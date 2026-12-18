R = DATA["dense"]

def check_top_scores(ns):
    a = [round(x, 4) for x in ns["top_scores"](ns["QUESTIONS"])]
    u = [round(x, 4) for x in ns["top_scores"](ns["NOANS"])]
    assert a == [r["topScores"][0] for r in R["rows"]], "each answerable question's top score is its highest cosine over all 343 paragraphs"
    assert u == [r["topScores"][0] for r in R["noAnswer"]], "unanswerable questions get a top score too: dense search always returns something"

def check_auc(ns):
    a = ns["top_scores"](ns["QUESTIONS"])
    u = ns["top_scores"](ns["NOANS"])
    got = ns["auc"](a, u)
    assert abs(got - 0.665) < 0.001, f"the AUC of the top score is about 0.665 (0.5 = no better than a coin), got {got:.3f}"
    assert ns["auc"]([1, 1], [1, 0]) == 0.75, "a tie counts half a win"

def check_refused(ns):
    a = ns["top_scores"](ns["QUESTIONS"])
    u = ns["top_scores"](ns["NOANS"])
    cut = sorted(u)[50]
    assert (ns["refused"](u, cut), ns["refused"](a, cut)) == (50, 135), f"below {cut:.3f}: 50 unanswerable and 135 answerable questions are refused"
