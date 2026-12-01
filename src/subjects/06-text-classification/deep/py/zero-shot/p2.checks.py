import numpy as np

def check_choice(ns):
    name, acc = ns["choose_wording"](DATA["label_vectors"], ns["X_val"], DATA["y"]["val"])
    assert name == "descriptions", f"descriptions win on validation, got {name!r}"
    assert abs(acc - 0.75) < 1e-9, f"with a validation accuracy of 0.75, got {acc}"

def check_order_free(ns):
    rev = dict(reversed(list(DATA["label_vectors"].items())))
    assert ns["choose_wording"](rev, ns["X_val"], DATA["y"]["val"])[0] == "descriptions", "the answer must not depend on the order of the wordings"
