import math

def majority(p, k):
    """The chance that more than half of k independent answers are right, each right with probability p.
    With k even, a tie counts as half right (a coin decides it)."""
    total = 0.0
    for r in range(k + 1):                         # r of the k answers are right
        w = math.comb(k, r) * p ** r * (1 - p) ** (k - r)
        # TODO: add w if r is a majority, half of w if it's a tie
    return total

def samples_needed(p, target, most=101):
    """The smallest odd k whose majority is right with at least the target chance; None if no k up to most gets there."""
    # TODO: try k = 1, 3, 5, ...
    return None

for p in (0.4, 0.6, 0.7, 0.9):
    print(p, [round(majority(p, k), 3) for k in (1, 3, 5, 9, 40)])
print("p 0.7, 95%:", samples_needed(0.7, 0.95), "samples")
