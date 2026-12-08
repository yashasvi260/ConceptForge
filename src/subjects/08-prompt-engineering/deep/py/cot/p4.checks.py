E = DATA["extraction"]
GOLD = [t["gold"] for t in E["task"]["tickets"]]

def check_toy(ns):
    got = ns["paired"]([True, True, False, False], [True, False, True, False])
    assert got == {"a": 2, "b": 2, "gained": 1, "lost": 1}, f"same totals can hide changes: {got}"
    got = ns["cost"]([10, 30], [80, 80])
    assert (got["a"], got["b"], got["times"]) == (20, 80, 4), got

def check_real(ns):
    def field(model, j):
        runs = E["runs"][model]
        pairs = [(runs[c]["out"][i], runs[c[:4] + "c1s0"]["out"][i], GOLD[i // 4]) for c in sorted(runs) if c.endswith("c0s0") for i in range(32)]
        return ns["paired"]([ns["fields_right"](d, g)[j] for d, _, g in pairs], [ns["fields_right"](r, g)[j] for _, r, g in pairs])
    got = field("qwen2.5-coder:1.5b", 3)
    assert got == {"a": 110, "b": 82, "gained": 10, "lost": 38}, f"qwen, urgent, 128 pairs: {got}"
    got = field("qwen2.5-coder:1.5b", 0)
    assert got == {"a": 81, "b": 79, "gained": 20, "lost": 22}, f"qwen, category: 2 fewer right, 42 changed: {got}"
    assert field("gemma4:12b", 3) == {"a": 128, "b": 128, "gained": 0, "lost": 0}
    runs = E["runs"]["qwen2.5-coder:1.5b"]
    c = ns["cost"]([t for k in runs if k.endswith("c0s0") for t in runs[k]["et"]], [t for k in runs if k.endswith("c1s0") for t in runs[k]["et"]])
    assert round(c["times"], 2) == 5.83, f"qwen writes 5.83 times as many tokens reasoning first: {c}"
