def bootstrap_diff(y, a, b, draws=2000, seed=0):
    """95% interval for accuracy(a) − accuracy(b), resampling the SAME queries for both methods."""
    y, a, b = map(np.asarray, (y, a, b))
    rng = np.random.default_rng(seed)
    d = (a == y).astype(float) - (b == y).astype(float)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

print(bootstrap_diff(y, DATA["bert"]["pred"], np.argmax(DATA["minilm"]["test_probs"], axis=1)))
