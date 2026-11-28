import numpy as np
text, val_text = DATA["recap"]["train"], DATA["recap"]["val"]    # real: 200,000 + 20,000 characters of Pride and Prejudice
K = 8                                                            # the model reads the previous 8 characters

def build_vocab(*texts):
    """Every distinct character in the texts, sorted."""
    # TODO
    return []

def encode(s, chars):
    """Characters to integer ids (their index in chars)."""
    # TODO: a dict from character to index, then a NumPy array of ids
    return np.zeros(len(s), dtype=int)

def make_batch(ids, k, batch_size, rng):
    """Pick batch_size random positions i; inputs are ids[i:i+k], the target is the next id, ids[i+k]."""
    # TODO: ix = rng.integers(0, len(ids) - k, batch_size)
    return np.zeros((batch_size, k), dtype=int), np.zeros(batch_size, dtype=int)

def init_params(V, k, d, h, rng):
    """Embedding E (V×d), hidden layer W1 (k·d × h) + b1, output layer W2 (h × V) + b2."""
    return {"E": rng.normal(0, 0.1, (V, d)), "W1": rng.normal(0, 1, (k * d, h)) / np.sqrt(k * d), "b1": np.zeros(h),
            "W2": rng.normal(0, 0.1, (h, V)) / np.sqrt(h), "b2": np.zeros(V)}

chars = build_vocab(text, val_text)
tr, va = encode(text, chars), encode(val_text, chars)
X, y = make_batch(tr, K, 4, np.random.default_rng(0))
print(len(chars), "characters; first window", X[0], "→ target", y[0])
