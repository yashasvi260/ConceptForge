import numpy as np

def assign_new(Vnew, V, topics):
    """New documents to the topic whose mean embedding is most cosine-similar (BERTopic's transform when
    clustering is skipped); no UMAP, no HDBSCAN, so no noise."""
    # TODO: topic mean vectors, cosine similarity of every new document to each, then the best topic
    return [-1] * len(Vnew)

def majority_match(new_topics, new_y, topics, y):
    """Share of new documents whose topic's majority label (from the training documents) is their own label.
    Noise (−1) has no majority, so it counts as a miss."""
    # TODO
    return 0.0

V = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
new = assign_new(np.array([[0.8, 0.3], [0.2, 0.7]]), V, [0, 0, 1, 1])
print(new, majority_match(new, [5, 6], [0, 0, 1, 1], [5, 5, 6, 6]))
