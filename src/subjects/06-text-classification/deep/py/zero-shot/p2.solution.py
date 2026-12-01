def choose_wording(wordings, X_val, y_val):
    """Name of the label wording with the best validation accuracy. wordings maps name -> label vectors."""
    acc = {k: float((zero_shot(X_val, v) == np.asarray(y_val)).mean()) for k, v in wordings.items()}
    best = max(acc, key=acc.get)
    return best, acc[best]

print(choose_wording(DATA["label_vectors"], X_val, DATA["y"]["val"]))
