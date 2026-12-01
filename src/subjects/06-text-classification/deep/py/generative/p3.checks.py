import math

def check_probs(ns):
    got = ns["letter_probs"]([math.log(0.6), math.log(0.2), None])
    assert len(got) == 3 and abs(sum(got) - 1) < 1e-9, f"they add up to 1, got {got}"
    assert abs(got[0] - 0.75) < 1e-9 and got[2] == 0, f"renormalise over the labels: 0.6 / 0.8 = 0.75, got {got}"

def check_real(ns):
    lp = DATA["llm"]["gemma4:12b"]["letters/test"]["lp"]
    mean = sum(max(ns["letter_probs"](r)) for r in lp) / len(lp)
    assert abs(mean - 0.9945) < 1e-3, f"gemma4's average top probability is 0.9945, got {mean:.4f}"

def check_ambiguous(ns):
    r = DATA["llm"]["gemma4:12b"]["names/test"]
    got = list(ns["ambiguous_first_tokens"](r["first"], r["pred"]))
    assert sorted(got) == ["not", "pending"], f"'not' starts not_working and not_received, 'pending' starts both pending labels; got {got}"
