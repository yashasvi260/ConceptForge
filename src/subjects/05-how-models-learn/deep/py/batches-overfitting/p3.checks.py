runs = DATA["runs"]["groups"]["overfit"]

def check_rule(ns):
    v = [3.0, 2.5, 2.2, 2.3, 2.4, 2.1, 2.6, 2.7]
    assert tuple(ns["early_stop"](v, 2)) == (2, 4), f"patience 2: best 2.2 at index 2, two misses (2.3, 2.4) → stop at index 4; got {ns['early_stop'](v, 2)}"
    assert tuple(ns["early_stop"](v, 3)) == (5, 7), "patience 3 survives the bump and finds 2.1 at index 5, then stops at the end"
    assert tuple(ns["early_stop"]([3, 2, 1], 1)) == (2, 2), "never worse: the best is the last, and training runs to the end"

def check_real_overfit(ns):
    r = next(x for x in runs if x["name"] == "20,000 characters")
    vals = [e["val"] for e in r["eval"]]
    best, stop = ns["early_stop"](vals, 3)
    assert vals[best] == min(vals[: stop + 1]), "the best index points at the lowest validation loss seen so far"
    assert stop < len(vals) - 1, "on 20,000 characters the validation loss turns up, so patience 3 stops before the end"
    last = r["eval"][-1]
    gap = ns["generalisation_gap"](last["train"], last["val"])
    assert abs(gap - (last["val"] - last["train"])) < 1e-12 and gap > 0.5, f"after 3,000 steps on 20,000 characters the gap is {last['val'] - last['train']:.2f}"
