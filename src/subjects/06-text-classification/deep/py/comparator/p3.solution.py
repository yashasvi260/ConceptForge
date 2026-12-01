def cascade(conf, cheap, strong, t):
    """Use the cheap prediction where conf >= t, otherwise the strong one. Returns (predictions, share escalated)."""
    conf = np.asarray(conf)
    return np.where(conf >= t, cheap, strong), float((conf < t).mean())

def choose_threshold(conf, cheap, strong, y_val, grid):
    """The grid threshold with the best VALIDATION accuracy; ties go to the one that escalates least."""
    return min(grid, key=lambda t: (-(cascade(conf, cheap, strong, t)[0] == np.asarray(y_val)).mean(), t))

V = np.array(DATA["minilm"]["val_probs"])
grid = [round(0.1 * k, 1) for k in range(11)]
print(choose_threshold(V.max(axis=1), V.argmax(axis=1), DATA["llm"]["gemma4:12b"]["letters/val"]["pred"], DATA["y"]["val"], grid))
