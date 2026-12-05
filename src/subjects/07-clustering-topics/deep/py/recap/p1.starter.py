import base64
import numpy as np

def vectors(stored):
    """The stored MiniLM vectors (int8, one scale): the 540 queries, then the 180 held back."""
    q = np.frombuffer(base64.b64decode(stored["int8_b64"]), dtype=np.int8).reshape(-1, stored["dim"])
    return q.astype(float) * stored["scale"]

def topic_vectors(V, topics):
    """Each topic's embedding: the mean of its documents' embeddings (noise −1 left out)."""
    # TODO: the sorted topic ids without −1, and one mean vector per topic
    return [], np.zeros((0, V.shape[1]))

def reassign(V, topics, threshold=0.0):
    """BERTopic's reduce_outliers(strategy="embeddings"): each noise document joins the topic whose embedding is most
    cosine-similar, if that similarity reaches the threshold."""
    # TODO: for every −1, the cosine similarity to each topic vector; move it to the best topic if it reaches threshold
    return list(topics)

V = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [0.6, 0.5]])
print(reassign(V, [0, 0, 1, 1, -1]))
