import numpy as np

def check_policy(ns):
    P = np.array([[0.9, 0.1], [0.7, 0.3], [0.6, 0.4], [0.55, 0.45]])
    assert ns["choose_policy"](P, np.array([0, 0, 1, 0]), 0.9) == 0.7, "0.7 keeps two right answers; 0.6 lets a wrong one in"
    assert ns["choose_policy"](P, np.array([1, 1, 1, 1]), 0.9) > 1, "if no threshold reaches the target, answer nothing (1.01)"

def check_final(ns):
    P = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    share, acc, human = ns["final_test"](P, np.array([0, 0, 0]), 0.7)
    assert abs(share - 2 / 3) < 1e-9 and acc == 0.5 and human == 1, f"two answered, one of them right, one to a person; got {(share, acc, human)}"

def check_real(ns):
    P = np.array(DATA["minilm"]["val_probs"])
    t = ns["choose_policy"](P, np.array(DATA["y"]["val"]))
    share, acc, human = ns["final_test"](np.array(DATA["minilm"]["test_probs"]), np.array(DATA["y"]["test"]), t)
    assert human == round(400 * (1 - share)), "every test query is either answered or sent to a person"
    assert 0.5 < share < 1 and acc > 0.9, f"with the recorded head, most queries are answered at over 90% accuracy; got {share:.3f}, {acc:.3f}"
