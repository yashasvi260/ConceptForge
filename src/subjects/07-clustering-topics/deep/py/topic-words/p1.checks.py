import numpy as np
T = DATA["topics"]
stop = set(DATA["stop_words"])

def check_toy(ns):
    classes, vocab, C = ns["class_counts"](["card late", "card here", "rate wrong"], [0, 0, 1])
    assert C.tolist() == [[2, 1, 1, 0, 0], [0, 0, 0, 1, 1]], f"counts per class over vocab {vocab}: got {C.tolist()}"
    W = ns["ctfidf"](C)
    want = 2 / 4 * np.log(1 + 3 / 2)  # 'card': share 2/4 in class 0, A = int(6 / 2) = 3, f = 2
    assert abs(W[0, 0] - want) < 1e-9, f"'card' should weigh (2/4) × log(1 + 3/2) = {want:.4f}, got {W[0, 0]:.4f}"

def check_bertopic(ns):
    classes, vocab, C = ns["class_counts"](DATA["texts"], T["assign"], stop)
    W = ns["ctfidf"](C)
    worst = 0.0
    for t, top in T["ctfidf_top"].items():
        for w, s in top:
            worst = max(worst, abs(W[classes.index(int(t)), vocab.index(w)] - s))
    assert worst < 1e-4, f"every topic's top-10 weights should equal BERTopic's; largest difference {worst:.5f} (noise −1 is a class too)"
