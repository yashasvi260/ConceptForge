S = {s["id"]: s for s in DATA["chunking"]["settings"]}

def check_take(ns):
    t = ns["take"]
    assert t([2, 0, 1], [100, 300, 50], 400) == [2, 0], "in rank order: 50, then 100 (150), then 300 would make 450"
    assert t([0, 1, 2], [100, 300, 50], 400) == [0, 1], "100 + 300 = 400 fits; the 50-word chunk would pass the budget"
    assert t([1, 0], [100, 500], 400) == [], "a first chunk longer than the budget can't be passed on at all"
    assert t([0, 1, 2], [100, 300, 50], 100) == [0], "the budget may be filled exactly"

def check_measures(ns):
    rows = S["fixed-64-25"]["dense"]
    assert abs(ns["hit_at"](rows, 5) - 0.876) < 1e-9, f"hit@5 for 64-word chunks with 25% overlap is 0.876, got {ns['hit_at'](rows, 5)}"
    assert abs(ns["within"](rows, 512) - 0.914) < 1e-9, f"within 512 words it is 0.914, got {ns['within'](rows, 512)}"
    assert ns["hit_at"](S["article"]["dense"], 5) > 0.95 and ns["within"](S["article"]["dense"], 1024) == 0, "whole articles: found, but never within budget"

def check_best(ns):
    assert ns["best"](lambda r: ns["hit_at"](r, 5)) == "article", "by hit@5, whole articles look best: there are only 10 to choose from"
    assert ns["best"](lambda r: ns["within"](r, 512)) == "fixed-32-50", "within 512 words, the smallest overlapping chunks win"
