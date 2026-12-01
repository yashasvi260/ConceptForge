from math import comb
import numpy as np

def disagreements(y, a, b):
    """(queries only a got right, queries only b got right)."""
    # TODO
    return 0, 0

def mcnemar_p(x, z):
    """Exact two-sided McNemar p-value: how surprising an x / z split is if both methods are equally good."""
    # TODO: twice the chance of min(x, z) or fewer heads in x + z fair coin flips, at most 1
    return 1.0

y = DATA["y"]["test"]
pairs = disagreements(y, np.argmax(DATA["minilm"]["test_probs"], axis=1), DATA["llm"]["gemma4:12b"]["letters/test"]["pred"])
print(pairs, mcnemar_p(*pairs))
