import numpy as np
I = DATA["mmr_inputs"]
R = DATA["topics"]["representations"]["mmr"]["words"]

def check_toy(ns):
    words = ["card", "cards", "arrive", "mail"]
    ts = [0.9, 0.85, 0.6, 0.5]
    ws = [[1, 0.95, 0.3, 0.2], [0.95, 1, 0.3, 0.2], [0.3, 0.3, 1, 0.4], [0.2, 0.2, 0.4, 1]]
    a = ns["mmr"](ts, ws, words, 0.0, 2)
    assert a == ["card", "cards"], f"with diversity 0, MMR just takes the most topic-like words: got {a}"
    b = ns["mmr"](ts, ws, words, 0.5, 2)
    assert b == ["card", "arrive"], f"with diversity 0.5, 'cards' (0.95 like 'card') loses to 'arrive': got {b}"

def check_bertopic(ns):
    bad = [t for t, x in I.items() if set(ns["mmr"](x["topic_sim"], x["word_sim"], x["words"], 0.3, 10)) != set(R[t])]
    assert not bad, f"with diversity 0.3 every topic's words should equal BERTopic's MaximalMarginalRelevance; topics {bad} differ"
