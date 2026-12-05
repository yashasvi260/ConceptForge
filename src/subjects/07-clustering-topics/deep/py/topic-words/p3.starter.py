import re
import numpy as np

def npmi(words, doc_tokens, k=5):
    """Mean normalised PMI over all pairs of a topic's top k words, with document co-occurrence:
    log(p(a, b) / (p(a) p(b))) / −log p(a, b); −1 for a pair that never co-occurs."""
    N = len(doc_tokens)
    p = lambda *ws: sum(all(w in t for w in ws) for t in doc_tokens) / N
    vals = []
    # TODO: for every pair of the top k words, append its NPMI (−1 if they never co-occur, 1 if always)
    return float(np.mean(vals)) if vals else 0.0

def diversity(topic_words, k=5):
    """Share of distinct words among all topics' top k words (1 = no word repeats across topics)."""
    # TODO
    return 0.0

docs = [set(re.findall(r"\b\w\w+\b", d.lower())) for d in ["top up failed", "top up limit", "card arrived", "card late"]]
print(npmi(["top", "up", "card"], docs, k=3), diversity([["top", "up"], ["card", "up"]], k=2))
