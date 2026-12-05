import re
import numpy as np
R = DATA["topics"]["representations"]
DOCS = [set(re.findall(r"\b\w\w+\b", d.lower())) for d in DATA["texts"]]

def check_toy(ns):
    docs = [{"top", "up", "failed"}, {"top", "up", "limit"}, {"card", "arrived"}, {"card", "late"}]
    v = ns["npmi"](["top", "up", "card"], docs, k=3)
    assert abs(v + 1 / 3) < 1e-9, f"top–up always together (1), top–card and up–card never (−1 each): mean −1/3, got {v:.4f}"
    assert ns["diversity"]([["top", "up"], ["card", "up"]], k=2) == 0.75, "3 distinct words out of 4"

def check_recorded(ns):
    for name in ("stopwords", "raw", "keybert"):
        words = list(R[name]["words"].values())
        n = float(np.mean([ns["npmi"](w, DOCS) for w in words]))
        assert abs(n - R[name]["npmi"]) < 1e-3, f"{name}: mean NPMI of the top-5 words should be {R[name]['npmi']}, got {n:.4f}"
        d = ns["diversity"](words)
        assert abs(d - R[name]["diversity"]) < 1e-3, f"{name}: diversity should be {R[name]['diversity']}, got {d:.4f}"
