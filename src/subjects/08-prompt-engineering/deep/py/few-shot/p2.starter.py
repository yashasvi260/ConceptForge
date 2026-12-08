import math
from collections import Counter

def vote(labels):
    """The category most examples have; a tie goes to the one that comes first (the most similar)."""
    # TODO
    return labels[0]

def example_stats(chosen, y_pool, y):
    """chosen[i]: the pool indices given as examples to query i, most similar first. y: the queries' categories."""
    # TODO: covered = queries whose category is among their examples' categories (a count);
    # same_category = share of all examples that have their query's category;
    # distinct = mean number of different categories per query; vote_right = queries whose vote is right (a count)
    return {"covered": 0, "same_category": 0.0, "distinct": 0.0, "vote_right": 0}

def random_covered(k, pool=400, per_category=40):
    """Chance that k examples drawn at random, without replacement, include a given category."""
    # TODO: 1 - (ways to draw k from the other categories) / (ways to draw k from the pool); math.comb
    return 0.0

y_pool, y = DATA["m06"]["train"]["y"], DATA["m06"]["test"]["y"]
print(example_stats(nearest(X_test, X_train, 4), y_pool, y), round(random_covered(4), 4))
