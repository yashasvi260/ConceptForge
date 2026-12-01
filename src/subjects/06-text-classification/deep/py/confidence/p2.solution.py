def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def fill(lp):
    """Letter log-probabilities as an array; a letter outside the top 20 gets that query's lowest recorded value."""
    return np.array([[min(x for x in r if x is not None) if v is None else v for v in r] for r in lp])

def nll(z, y, T):
    p = softmax(z / T)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())

def fit_temperature(z_val, y_val):
    """The temperature (from the grid) with the lowest validation negative log-likelihood."""
    grid = np.geomspace(0.2, 20, 400)
    return float(min(grid, key=lambda T: nll(z_val, y_val, T)))

g = DATA["llm"]["gemma4:12b"]
print(fit_temperature(fill(g["letters/val"]["lp"]), np.array(DATA["y"]["val"])))
