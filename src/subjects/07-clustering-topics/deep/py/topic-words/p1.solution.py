import re
import numpy as np

def tokens(text, stop=()):
    """scikit-learn's default tokens: runs of 2+ word characters, lowercased, minus stop words."""
    return [t for t in re.findall(r"\b\w\w+\b", text.lower()) if t not in stop]

def class_counts(texts, topics, stop=()):
    """One row per topic (sorted, noise -1 included): how often each word occurs in that topic's documents."""
    classes = sorted(set(topics))
    vocab = sorted({t for d in texts for t in tokens(d, stop)})
    col = {w: j for j, w in enumerate(vocab)}
    C = np.zeros((len(classes), len(vocab)))
    for d, t in zip(texts, topics):
        for w in tokens(d, stop):
            C[classes.index(t), col[w]] += 1
    return classes, vocab, C

def ctfidf(C):
    """BERTopic's c-TF-IDF: each class's counts as shares (L1), times log(1 + A / f), with A the average
    number of words per class and f each word's count over all classes."""
    tf = C / C.sum(axis=1, keepdims=True)
    A = int(C.sum(axis=1).mean())
    return tf * np.log(1 + A / C.sum(axis=0))

classes, vocab, C = class_counts(["my card is late", "card not here", "rate is wrong", "wrong rate again"], [0, 0, 1, 1])
W = ctfidf(C)
print(vocab, np.round(W, 3), sep="\n")
