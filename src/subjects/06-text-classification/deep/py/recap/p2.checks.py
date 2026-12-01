import numpy as np
y = DATA["y"]["test"]
bert = DATA["bert"]["pred"]

def check_real(ns):
    r = ns["report"](y, bert)
    assert abs(r["accuracy"] - 0.9325) < 1e-9, r
    assert abs(r["macro_f1"] - 0.9324) < 5e-4, f"macro F1 of BERT-Banking77 is 0.932, got {r['macro_f1']:.4f}"
    assert abs(r["low"] - 0.9037) < 2e-3 and abs(r["high"] - 0.9531) < 2e-3, f"the Wilson interval is [0.904, 0.953], got [{r['low']:.3f}, {r['high']:.3f}]"

def check_worst(ns):
    r = ns["report"]([0, 0, 1, 1], [0, 0, 0, 0], classes=2)
    assert r["worst_class"] == 1, "class 1 is never predicted, so it has the lowest F1"
    assert abs(r["macro_f1"] - 1 / 3) < 1e-9, f"F1 is 2/3 and 0: macro 0.333, got {r['macro_f1']}"
