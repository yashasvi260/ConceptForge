import math
from collections import Counter

def vote(labels):
    """The category most examples have; a tie goes to the one that comes first (the most similar)."""
    c = Counter(labels)
    best = max(c.values())
    return next(l for l in labels if c[l] == best)

def example_stats(chosen, y_pool, y):
    """chosen[i]: the pool indices given as examples to query i, most similar first. y: the queries' categories."""
    labels = [[y_pool[j] for j in row] for row in chosen]
    return {
        "covered": sum(t in ls for ls, t in zip(labels, y)),
        "same_category": sum(l == t for ls, t in zip(labels, y) for l in ls) / sum(len(ls) for ls in labels),
        "distinct": sum(len(set(ls)) for ls in labels) / len(y),
        "vote_right": sum(vote(ls) == t for ls, t in zip(labels, y)),
    }

def random_covered(k, pool=400, per_category=40):
    """Chance that k examples drawn at random, without replacement, include a given category."""
    return 1 - math.comb(pool - per_category, k) / math.comb(pool, k)

y_pool, y = DATA["m06"]["train"]["y"], DATA["m06"]["test"]["y"]
print(example_stats(nearest(X_test, X_train, 4), y_pool, y), round(random_covered(4), 4))
