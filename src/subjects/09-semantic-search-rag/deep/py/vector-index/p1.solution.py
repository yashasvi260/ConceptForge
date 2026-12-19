import base64
import numpy as np
E, IX = DATA["emb"], DATA["index"]

def decode(b64):
    """int8 codes → one unit-length row per text (lesson 3)."""
    codes = np.frombuffer(base64.b64decode(b64), dtype=np.int8).astype(np.float64).reshape(-1, E["dim"])
    return codes / np.linalg.norm(codes, axis=1, keepdims=True)

DOCS, QUESTIONS = decode(E["docs"]), decode(E["queries"])
SIMS = (QUESTIONS @ DOCS.T).tolist()  # SIMS[q][d]: cosine of question q with paragraph d
GOLD = [q["gold"] for q in DATA["queries"]]
G = {M: IX["graphs"][str(M)] for M in IX["Ms"]}  # the HNSW graphs, by M (parts 2 and 3)

def cost(n, dim):
    """Exact search over n float32 vectors of dim numbers: (bytes to hold them, multiply-adds per question)."""
    return n * dim * 4, n * dim

def exact(qi, k=10, allowed=None):
    """Exact search: (the k most similar allowed paragraphs, best first, a tie broken by the lower id;
    comparisons made, one per paragraph scored). allowed=None means all 343."""
    ids = range(len(DOCS)) if allowed is None else list(allowed)
    s = SIMS[qi]
    return sorted(ids, key=lambda j: (-s[j], j))[:k], len(ids)

def recall(found, truth):
    """Share of the truth list that the found list contains (order doesn't matter)."""
    return len(set(found) & set(truth)) / len(truth)

print("10M vectors:", cost(10_000_000, 384))
top, n = exact(0)
print("question 0:", top, n, "comparisons")
