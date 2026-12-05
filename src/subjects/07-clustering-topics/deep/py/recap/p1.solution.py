import base64
import numpy as np

def vectors(stored):
    """The stored MiniLM vectors (int8, one scale): the 540 queries, then the 180 held back."""
    q = np.frombuffer(base64.b64decode(stored["int8_b64"]), dtype=np.int8).reshape(-1, stored["dim"])
    return q.astype(float) * stored["scale"]

def topic_vectors(V, topics):
    """Each topic's embedding: the mean of its documents' embeddings (noise −1 left out)."""
    topics = np.asarray(topics)
    classes = sorted(set(topics.tolist()) - {-1})
    return classes, np.array([V[topics == c].mean(axis=0) for c in classes])

def reassign(V, topics, threshold=0.0):
    """BERTopic's reduce_outliers(strategy="embeddings"): each noise document joins the topic whose embedding is most
    cosine-similar, if that similarity reaches the threshold."""
    classes, T = topic_vectors(V, topics)
    out = list(topics)
    for i, t in enumerate(topics):
        if t == -1:
            sim = T @ V[i] / (np.linalg.norm(T, axis=1) * np.linalg.norm(V[i]))
            if sim.max() >= threshold:
                out[i] = classes[int(sim.argmax())]
    return out

V = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [0.6, 0.5]])
print(reassign(V, [0, 0, 1, 1, -1]))
