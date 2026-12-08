import base64
import numpy as np
V = DATA["m06"]["vectors"]
X = np.frombuffer(base64.b64decode(V["int8_b64"]), dtype=np.int8).reshape(-1, V["dim"]) * V["scale"]
X_train, X_test = X[:400], X[400:]

def nearest(queries, pool, k):
    """For each query row, the indices of the k most similar pool rows by cosine similarity, most similar first
    (equal similarities: the lower index first)."""
    # TODO: normalise both to unit length, take Q @ P.T, sort each row from most to least similar
    # (np.argsort of the negated similarities, kind="stable"), keep the first k columns
    return np.zeros((len(queries), k), dtype=int)

idx = nearest(X_test[:1], X_train, 3)[0]
print(DATA["m06"]["test"]["texts"][0])
for j in idx:
    print("  ", DATA["m06"]["labels"][DATA["m06"]["train"]["y"][j]], "|", DATA["m06"]["train"]["texts"][j])
