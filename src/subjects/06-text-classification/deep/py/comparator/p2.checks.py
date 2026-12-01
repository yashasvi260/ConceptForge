import numpy as np
y = np.array(DATA["y"]["test"])
head = np.argmax(DATA["minilm"]["test_probs"], axis=1)

def check_clear_gap(ns):
    lo, hi = ns["bootstrap_diff"](y, DATA["bert"]["pred"], head)
    assert abs(lo - 0.0225) < 0.012 and abs(hi - 0.0875) < 0.012, f"about [0.02, 0.09], got [{lo:.4f}, {hi:.4f}]"
    assert lo > 0, "BERT is ahead, and the interval stays above 0"

def check_no_gap(ns):
    lo, hi = ns["bootstrap_diff"](y, DATA["llm"]["gemma4:12b"]["letters/test"]["pred"], head)
    assert lo < 0 < hi, f"gemma4 against the head: the interval contains 0, got [{lo:.4f}, {hi:.4f}]"

def check_paired(ns):
    lo, hi = ns["bootstrap_diff"](y, head, head)
    assert lo == hi == 0, "a method compared with itself differs by exactly 0: resample the same queries for both"
