import numpy as np
T = DATA["topics"]
stop = set(DATA["stop_words"])

def check_toy(ns):
    texts = ["card late", "card card", "rate wrong", "wrong rate"]
    sim = ns["doc_similarity"](ns["doc_counts"](texts), [0, 0, 1, 1])
    assert np.allclose(sim[2:], 1), f"a document with exactly its topic's words has similarity 1: got {np.round(sim, 3)}"
    assert 0 < sim[1] < sim[0] < 1, f"'card late' covers topic 0 better than 'card card': got {np.round(sim[:2], 3)}"
    assert ns["representative"](texts, [0, 0, 1, 1], sim, 0, 1) == ["card late"], "representative() should return the most similar documents first"

def check_bertopic(ns):
    texts, topics = DATA["texts"], T["assign"]
    sim = ns["doc_similarity"](ns["doc_counts"](texts, stop), topics)
    bad = []
    for t, docs in T["representative_docs"].items():
        ours = ns["representative"](texts, topics, sim, int(t), len(docs))
        at = lambda doc: sim[[i for i, d in enumerate(texts) if d == doc and topics[i] == int(t)][0]]
        if len(ours) != len(docs) or not np.allclose(sorted(map(at, ours)), sorted(map(at, docs)), atol=1e-9):
            bad.append(t)
    assert not bad, f"topics {bad}: your top documents should be as similar to the topic as BERTopic's (ties may swap which one)"
