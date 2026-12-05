import numpy as np
T = DATA["topics"]

def check_toy(ns):
    V = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [0.6, 0.5]])
    got = list(ns["reassign"](V, [0, 0, 1, 1, -1]))
    assert got == [0, 0, 1, 1, 0], f"[0.6, 0.5] is closer in angle to topic 0's mean [0.95, 0.05]: got {got}"
    got = list(ns["reassign"](V, [0, 0, 1, 1, -1], threshold=0.99))
    assert got == [0, 0, 1, 1, -1], f"below the threshold a document stays noise: got {got}"

def check_bertopic(ns):
    V = ns["vectors"](DATA["vectors"])[: len(DATA["texts"])]
    got = [int(t) for t in ns["reassign"](V, T["assign"])]
    want = DATA["outliers"]["default"]["after"]["embeddings"]["labels"]
    diff = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
    assert not diff, f"every noise query should join the topic BERTopic's reduce_outliers chose; queries {diff} differ"
