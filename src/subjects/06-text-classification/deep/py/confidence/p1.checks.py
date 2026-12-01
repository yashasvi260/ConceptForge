import numpy as np
y = np.array(DATA["y"]["test"])

def check_hand_case(ns):
    got = ns["ece"]([0.95, 0.95, 0.95, 0.55], [1, 1, 0, 1])
    want = 0.75 * abs(2 / 3 - 0.95) + 0.25 * abs(1 - 0.55)
    assert abs(got - want) < 1e-9, f"two bins, weighted 3/4 and 1/4: {want:.4f}, got {got}"

def check_confidence_of_one(ns):
    assert abs(ns["ece"]([1.0, 1.0], [1, 0]) - 0.5) < 1e-9, "a confidence of exactly 1.0 belongs in the last bin"

def check_head(ns):
    P = np.array(DATA["minilm"]["test_probs"])
    got = ns["ece"](P.max(axis=1), P.argmax(axis=1) == y)
    assert abs(got - 0.0326) < 1e-3, f"the MiniLM head's ECE is 0.033, got {got:.4f}"
