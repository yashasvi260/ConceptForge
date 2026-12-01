import numpy as np
y = np.array(DATA["y"]["test"])
head = np.argmax(DATA["minilm"]["test_probs"], axis=1)

def check_counts(ns):
    got = tuple(ns["disagreements"](y, head, DATA["llm"]["gemma4:12b"]["letters/test"]["pred"]))
    assert got == (27, 30), f"the head alone is right on 27, gemma4 alone on 30, got {got}"

def check_coin(ns):
    assert abs(ns["mcnemar_p"](0, 5) - 2 / 32) < 1e-12, "0 against 5: 2 × (1/32) = 0.0625"
    assert ns["mcnemar_p"](5, 5) == 1.0, "an even split is no evidence at all (and p never exceeds 1)"
    assert ns["mcnemar_p"](0, 0) == 1.0

def check_real(ns):
    p = ns["mcnemar_p"](*ns["disagreements"](y, np.array(DATA["bert"]["pred"]), head))
    assert abs(p - 0.00164) < 5e-5, f"BERT-Banking77 against the head: p = 0.0016, got {p}"
