import numpy as np
y = np.array(DATA["y"])

def check_tiny_corpus(ns):
    T, vocab = ns["tfidf"](["card card arrived", "card fee", "Fee!"])
    T = np.asarray(T)
    assert list(vocab) == ["arrived", "card", "fee"], f"vocabulary should be sorted, lowercased, punctuation dropped: got {list(vocab)}"
    want = np.array([[0.613356, 0.789807, 0], [0, 0.707107, 0.707107], [0, 0, 1]])
    assert np.allclose(T, want, atol=1e-5), f"want (scikit-learn, sublinear_tf=True)\n{want}\ngot\n{T.round(6)}"

def check_rows_unit(ns):
    T, _ = ns["tfidf"](DATA["texts"])
    norms = np.linalg.norm(np.asarray(T), axis=1)
    assert np.allclose(norms, 1), f"every row should have length 1, got lengths from {norms.min():.3f} to {norms.max():.3f}"

def check_word_neighbours(ns):
    T, vocab = ns["tfidf"](DATA["texts"])
    assert len(vocab) == 634, f"the 540 queries use 634 distinct tokens, got {len(vocab)}"
    S = np.asarray(T) @ np.asarray(T).T
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1, kind="stable")[:, :10]
    got = (y[nn] == y[:, None]).mean()
    assert abs(got - 0.6598) < 5e-4, f"TF-IDF's 10-NN agreement is 0.6598 (MiniLM: 0.9372), got {got:.4f}"
