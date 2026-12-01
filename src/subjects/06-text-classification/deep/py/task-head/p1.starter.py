import base64
import numpy as np

def load_vectors(v):
    """Decode the int8 sentence vectors: one row of 384 numbers per query (400 train, 200 validation, 400 test)."""
    raw = np.frombuffer(base64.b64decode(v["int8_b64"]), dtype=np.int8)
    # TODO: reshape to rows of v["dim"], convert to float, multiply by v["scale"], split 400 / 200 / 400
    X = np.zeros((1000, v["dim"]))
    return X[:400], X[400:600], X[600:]

X_train, X_val, X_test = load_vectors(DATA["vectors"])
print(X_train.shape, X_val.shape, X_test.shape)
