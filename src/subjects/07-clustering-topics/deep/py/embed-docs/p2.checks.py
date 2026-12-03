import base64
import numpy as np
y = np.array(DATA["y"])
ids = [l["id"] for l in DATA["labels"]]
V = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * DATA["vectors"]["scale"]
V = V / np.linalg.norm(V, axis=1, keepdims=True)
S = V @ V.T
np.fill_diagonal(S, -np.inf)
NN = np.argsort(-S, axis=1, kind="stable")[:, :10]

def check_small_case(ns):
    nn = np.array([[1, 2], [0, 3], [3, 0], [2, 1]])
    got = np.asarray(ns["agreement"](nn, [0, 0, 1, 1]))
    assert np.allclose(got, 0.5), f"each query has 1 same-label neighbour out of 2: want [0.5 0.5 0.5 0.5], got {got}"

def check_overall(ns):
    got = float(np.mean(ns["agreement"](NN, y)))
    assert abs(got - 0.9372) < 1e-4, f"MiniLM's 10-NN agreement on the 540 queries is 0.9372, got {got:.4f}"

def check_worst_intent(ns):
    per = np.asarray(ns["by_label"](NN, y))
    assert per.shape == (18,), f"want one value per intent (18), got shape {per.shape}"
    worst = int(per.argmin())
    assert ids[worst] == "delivery_time" and abs(per[worst] - 0.77) < 1e-6, f"the worst intent is delivery_time at 0.770, got {ids[worst]} at {per[worst]:.3f}"
    assert per.max() == 1.0, "age_limit and refund_missing find only their own intent: their mean should be exactly 1"

def check_confusion(ns):
    got = ns["confused_with"](NN, y, ids.index("delivery_time"))
    assert got != ids.index("delivery_time"), "leave the intent itself out: you want the OTHER intent its neighbours come from"
    assert ids[got] == "card_arrival", f"delivery_time's wrong neighbours are mostly card_arrival, got {ids[got]}"
    got = ns["confused_with"](NN, y, ids.index("atm_declined"))
    assert ids[got] == "atm_fee", f"atm_declined's wrong neighbours are mostly atm_fee, got {ids[got]}"
