import base64, math, re
import numpy as np
STOP, E, POS = set(DATA["stop"]), DATA["emb"], np.argsort(DATA["tiebreak"])  # POS[d]: d's place in the tie-break shuffle
GOLD = [q["gold"] for q in DATA["queries"]]
tokens = lambda t: [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]
DOCS = [tokens(d["text"]) for d in DATA["docs"]]
IDX, AVG = {}, sum(map(len, DOCS)) / len(DOCS)
for i, ts in enumerate(DOCS):
    for t in ts:
        IDX.setdefault(t, {})[i] = IDX.get(t, {}).get(i, 0) + 1
def bm25(q, k1=1.2, b=0.75):  # lesson 2
    s = np.zeros(len(DOCS))
    for t in sorted(set(tokens(q))):
        p = IDX.get(t, {})
        w = math.log(1 + (len(DOCS) - len(p) + 0.5) / (len(p) + 0.5))
        for i, tf in p.items():
            s[i] += w * (tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(DOCS[i]) / AVG)))
    return s
vecs = lambda b64: (c := np.frombuffer(base64.b64decode(b64), dtype=np.int8).astype(float).reshape(-1, E["dim"])) / np.linalg.norm(c, axis=1, keepdims=True)
DENSE = vecs(E["queries"]) @ vecs(E["docs"]).T  # DENSE[q]: cosines of question q with the 343 paragraphs (lesson 3)
BM25 = np.array([bm25(q["q"]) for q in DATA["queries"]])  # BM25[q]: its BM25 scores
rank_of = lambda s, g: 1 + int((s > s[g]).sum() + ((s == s[g]) & (POS < POS[g])).sum())  # g's rank under s (1 = best)

def minmax(s):
    """Lowest score → 0, highest → 1."""
    return (s - s.min()) / (s.max() - s.min())
def zscore(s):
    """Mean → 0, one standard deviation → 1 (over all 343 paragraphs)."""
    return (s - s.mean()) / s.std()
NORM = {"raw": lambda s: s, "minmax": minmax, "z": zscore}
def fuse(qi, norm, alpha=0.5):
    """alpha × dense + (1 − alpha) × BM25, each rescaled by NORM[norm] first."""
    return alpha * NORM[norm](DENSE[qi]) + (1 - alpha) * NORM[norm](BM25[qi])
print("Acre question:", {n: rank_of(fuse(16, n), GOLD[16]) for n in NORM})
