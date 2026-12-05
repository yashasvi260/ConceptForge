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
    # TODO: class counts C, idf = log(1 + A / f), then cosine between X * idf and the row of C * idf for each document's topic
    return np.zeros(len(X))

def representative(texts, topics, sim, topic, n=3):
    """The n documents of a topic most similar to it."""
    # TODO
    return []

texts = ["card late", "my card late again", "rate wrong", "wrong rate", "card"]
sim = doc_similarity(doc_counts(texts), [0, 0, 1, 1, 0])
print(np.round(sim, 3), representative(texts, [0, 0, 1, 1, 0], sim, 0, 2))
