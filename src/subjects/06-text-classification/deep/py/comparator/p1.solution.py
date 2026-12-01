from math import comb
import numpy as np

def disagreements(y, a, b):
    """(queries only a got right, queries only b got right)."""
    y, a, b = map(np.asarray, (y, a, b))
    return int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())

def mcnemar_p(x, z):
    """Exact two-sided McNemar p-value: how surprising an x / z split is if both methods are equally good."""
    n = x + z
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(x, z) + 1)) / 2 ** n)

y = DATA["y"]["test"]
pairs = disagreements(y, np.argmax(DATA["minilm"]["test_probs"], axis=1), DATA["llm"]["gemma4:12b"]["letters/test"]["pred"])
print(pairs, mcnemar_p(*pairs))
