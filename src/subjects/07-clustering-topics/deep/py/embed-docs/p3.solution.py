import re
import numpy as np

def tokens(text):
    """Lowercased runs of 2+ letters or digits (scikit-learn's default)."""
    return re.findall(r"\b\w\w+\b", text.lower())

def tfidf(texts):
    """Rows: texts. Columns: the sorted vocabulary. Sublinear tf, smoothed idf, rows of length 1."""
    docs = [tokens(t) for t in texts]
    vocab = sorted({w for d in docs for w in d})
    col = {w: j for j, w in enumerate(vocab)}
    counts = np.zeros((len(docs), len(vocab)))
    for i, d in enumerate(docs):
        for w in d:
            counts[i, col[w]] += 1
    tf = np.where(counts > 0, 1 + np.log(np.maximum(counts, 1)), 0)
    df = (counts > 0).sum(axis=0)
    idf = np.log((1 + len(docs)) / (1 + df)) + 1
    return normalize(tf * idf), vocab

T, vocab = tfidf(["card card arrived", "card fee", "Fee!"])
print(vocab, T.round(3))
