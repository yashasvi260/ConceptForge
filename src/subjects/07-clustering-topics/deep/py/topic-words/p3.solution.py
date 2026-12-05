import re
import numpy as np

def npmi(words, doc_tokens, k=5):
    """Mean normalised PMI over all pairs of a topic's top k words, with document co-occurrence:
    log(p(a, b) / (p(a) p(b))) / −log p(a, b); −1 for a pair that never co-occurs."""
    N = len(doc_tokens)
    p = lambda *ws: sum(all(w in t for w in ws) for t in doc_tokens) / N
    vals = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = words[i], words[j]
            pab = p(a, b)
            vals.append(-1.0 if pab == 0 else 1.0 if pab == 1 else np.log(pab / (p(a) * p(b))) / -np.log(pab))
    return float(np.mean(vals))

def diversity(topic_words, k=5):
    """Share of distinct words among all topics' top k words (1 = no word repeats across topics)."""
    top = [w for ws in topic_words for w in ws[:k]]
    return len(set(top)) / len(top)

docs = [set(re.findall(r"\b\w\w+\b", d.lower())) for d in ["top up failed", "top up limit", "card arrived", "card late"]]
print(npmi(["top", "up", "card"], docs, k=3), diversity([["top", "up"], ["card", "up"]], k=2))
