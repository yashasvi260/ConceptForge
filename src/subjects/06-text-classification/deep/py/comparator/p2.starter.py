def bootstrap_diff(y, a, b, draws=2000, seed=0):
    """95% interval for accuracy(a) − accuracy(b), resampling the SAME queries for both methods."""
    # TODO: per-query difference, resample it with replacement, take the 2.5th and 97.5th percentiles of the means
    return 0.0, 0.0

print(bootstrap_diff(y, DATA["bert"]["pred"], np.argmax(DATA["minilm"]["test_probs"], axis=1)))
