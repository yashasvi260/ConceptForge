import base64
import numpy as np
X = np.frombuffer(base64.b64decode(DATA["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384) * DATA["vectors"]["scale"]
X_val, X_test = X[400:600], X[600:]

def zero_shot(X, label_vectors):
    """Index of the label whose vector has the highest cosine similarity to each row of X."""
    # TODO: divide both by their lengths, so long vectors don't win by being long
    return np.zeros(len(X), dtype=int)

print(zero_shot(X_test, DATA["label_vectors"]["descriptions"])[:10])
