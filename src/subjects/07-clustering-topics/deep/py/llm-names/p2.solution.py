import re
import numpy as np

def tokens(text, stop=()):
    return [t for t in re.findall(r"\b\w\w+\b", text.lower()) if t not in stop]

def doc_counts(texts, stop=()):
    """Document x word counts over the sorted vocabulary."""
    vocab = sorted({t for d in texts for t in tokens(d, stop)})
    col = {w: j for j, w in enumerate(vocab)}
    X = np.zeros((len(texts), len(vocab)))
    for i, d in enumerate(texts):
        for w in tokens(d, stop):
            X[i, col[w]] += 1
    return X

def doc_similarity(X, topics):
    """Each document's cosine similarity to its own topic, both weighted by c-TF-IDF's idf."""
    topics = np.asarray(topics)
    classes = sorted(set(topics.tolist()))
    C = np.array([X[topics == c].sum(axis=0) for c in classes])
    idf = np.log(1 + int(C.sum(axis=1).mean()) / C.sum(axis=0))
    V, W = X * idf, C * idf
    W = W[[classes.index(t) for t in topics]]
    norm = np.linalg.norm(V, axis=1) * np.linalg.norm(W, axis=1)
    return (V * W).sum(axis=1) / np.where(norm > 0, norm, 1)

def representative(texts, topics, sim, topic, n=3):
    """The n documents of a topic most similar to it."""
    idx = [i for i, t in enumerate(topics) if t == topic]
    return [texts[i] for i in sorted(idx, key=lambda i: -sim[i])[:n]]

texts = ["card late", "my card late again", "rate wrong", "wrong rate", "card"]
sim = doc_similarity(doc_counts(texts), [0, 0, 1, 1, 0])
print(np.round(sim, 3), representative(texts, [0, 0, 1, 1, 0], sim, 0, 2))
