import numpy as np

def assign_new(Vnew, V, topics):
    """New documents to the topic whose mean embedding is most cosine-similar (BERTopic's transform when
    clustering is skipped); no UMAP, no HDBSCAN, so no noise."""
    topics = np.asarray(topics)
    classes = sorted(set(topics.tolist()) - {-1})
    T = np.array([V[topics == c].mean(axis=0) for c in classes])
    S = (Vnew / np.linalg.norm(Vnew, axis=1, keepdims=True)) @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T
    return [classes[j] for j in S.argmax(axis=1)]

def majority_match(new_topics, new_y, topics, y):
    """Share of new documents whose topic's majority label (from the training documents) is their own label.
    Noise (−1) has no majority, so it counts as a miss."""
    topics, y = np.asarray(topics), np.asarray(y)
    major = {c: int(np.bincount(y[topics == c]).argmax()) for c in set(topics.tolist()) - {-1}}
    return float(np.mean([major.get(t) == yy for t, yy in zip(new_topics, new_y)]))

V = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
new = assign_new(np.array([[0.8, 0.3], [0.2, 0.7]]), V, [0, 0, 1, 1])
print(new, majority_match(new, [5, 6], [0, 0, 1, 1], [5, 5, 6, 6]))
