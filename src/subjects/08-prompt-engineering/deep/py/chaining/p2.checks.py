E = DATA["extraction"]
TEXT = {t["id"]: t["text"] for t in E["task"]["tickets"]}

def check_rules(ns):
    c = ns["check"]
    got = ns["currencies"]("Paid 300 pounds, then $20 and 5 EUR")
    assert got == {"GBP", "USD", "EUR"}, f"pounds, $ and EUR name three currencies: {got}"
    assert c(TEXT["x4"], ("transfer", 50, "EUR", False)) == [], "fifty euros: 50 EUR is in the message"
    assert c(TEXT["x6"], ("transfer", 2500, "INR", False)) == [], "two thousand five hundred rupees: 2500 INR"
    assert c(TEXT["x3"], ("card", 20, "USD", True)) == ["amount not in the message", "currency not in the message"], \
        "x3 names no money at all, so a 20 USD answer made both up"
    assert c(TEXT["x8"], ("card", None, "GBP", False)) == ["amount not in the message"], "x8 asks about 100 GBP: null misses it"
    assert c(TEXT["x7"], ("loan", 1850, None, True)) == ["currency not in the message"], "$1,850 names USD: null misses it"
    assert c(TEXT["x5"], ("account", None, "NULL", False)) == ["currency not in the message"], "the string NULL is not null"
    assert c(TEXT["x1"], None) == ["unreadable"]

def check_real(ns):
    for m, want in (("gemma4:12b", [0, 0]), ("qwen2.5-coder:1.5b", [13, 13])):
        stopped = wrong = 0
        for r in E["runs"][m].values():
            for i, t in enumerate(E["task"]["tickets"]):
                x, g = ns["read"](r["out"][i * 4]), t["gold"]
                if ns["check"](t["text"], x):
                    stopped += 1
                    wrong += x != (g["category"], g["amount"], g["currency"], g["urgent"])
        assert [stopped, wrong] == want, f"{m}: answers stopped, and how many of them were wrong: {[stopped, wrong]}, expected {want}"
