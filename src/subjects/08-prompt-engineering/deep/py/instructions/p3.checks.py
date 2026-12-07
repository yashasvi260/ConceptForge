I, M = DATA["instructions"], DATA["m06"]
L, Y = M["labels"], M["test"]["y"]
ORDERS = ["descriptions", "reversed", "shuffle1", "shuffle2", "shuffle3"]

def answers(ns, model, kind):
    """A run's answers, parsed with your parse_label from part 2."""
    return [ns["parse_label"](o, L) for o in I["runs"][model][f"{kind}/test"]["out"]]

def check_toy(ns):
    got = ns["compare"](["a", "b", "c", "b"], ["a", "c", "a", "a"], ["a", "c", "c", "x"])
    assert got == {"changed": 3, "gained": 1, "lost": 1}, f"changed counts any difference, even wrong to wrong: got {got}"
    s = ns["stability"]([["a", "b", "c"], ["a", "c", "c"]], ["a", "c", "x"])
    assert s == {"accuracy": [1 / 3, 2 / 3], "agree": 2, "all_right": 1, "any_right": 2}, f"got {s}"

def check_recorded(ns):
    y = [L[t] for t in Y]
    got = ns["stability"]([answers(ns, "qwen2.5-coder:1.5b", k) for k in ORDERS], y)
    want = {"agree": 243, "all_right": 191, "any_right": 326}
    assert {k: got[k] for k in want} == want, f"qwen2.5-coder:1.5b over five label orders: got {got}"
    c = ns["compare"](answers(ns, "gemma4:12b", "descriptions"), answers(ns, "gemma4:12b", "message-first"), y)
    assert c == {"changed": 36, "gained": 10, "lost": 20}, f"gemma4:12b, message first: got {c}"
