import numpy as np
text, val_text = DATA["recap"]["train"], DATA["recap"]["val"]

def check_vocab(ns):
    chars = ns["build_vocab"](text, val_text)
    assert list(chars) == sorted(set(text + val_text)), "the vocabulary is every distinct character of both texts, sorted"
    assert len(chars) == 82, f"Pride and Prejudice's slices use 82 distinct characters; got {len(chars)}"

def check_encode(ns):
    chars = ns["build_vocab"](text, val_text)
    ids = ns["encode"]("It is", chars)
    assert "".join(chars[i] for i in ids) == "It is", "decoding the ids must give back the text"

def check_batch_is_next_char(ns):
    ids = np.arange(1000)
    X, y = ns["make_batch"](ids, 8, 16, np.random.default_rng(3))
    assert X.shape == (16, 8) and y.shape == (16,), f"expected X (16, 8) and y (16,); got {X.shape} and {y.shape}"
    assert np.all(X[:, 1:] - X[:, :-1] == 1), "each row of X must be 8 consecutive ids"
    assert np.all(y == X[:, -1] + 1), "each target must be the id right after its row"
