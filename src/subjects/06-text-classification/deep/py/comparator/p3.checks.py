import numpy as np
V = np.array(DATA["minilm"]["val_probs"])
grid = [round(0.1 * k, 1) for k in range(11)]

def check_cascade(ns):
    pred, up = ns["cascade"]([0.9, 0.5, 0.2], [1, 1, 1], [2, 2, 2], 0.5)
    assert list(pred) == [1, 1, 2], f"0.9 and 0.5 stay with the cheap model, 0.2 goes up: [1, 1, 2], got {list(pred)}"
    assert abs(up - 1 / 3) < 1e-9, f"one of three escalated, got {up}"

def check_choice(ns):
    t = ns["choose_threshold"](V.max(axis=1), V.argmax(axis=1), np.array(DATA["llm"]["gemma4:12b"]["letters/val"]["pred"]), DATA["y"]["val"], grid)
    assert t == 0.4, f"0.4 is best on the validation split (0.92), got {t}"

def check_ties(ns):
    t = ns["choose_threshold"](np.array([0.9, 0.8]), np.array([1, 1]), np.array([1, 1]), [1, 1], [0.95, 0.0, 0.5])
    assert t == 0.0, "when every threshold scores the same, escalate nothing"
