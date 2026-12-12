import math

def mcnemar(a, b):
    """McNemar's exact test on two lists of 1 (right) and 0 (wrong) for the same queries:
    (queries only A got right, queries only B got right, two-sided p-value)."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * tail)

def paired_interval(a, b):
    """95% interval of B's accuracy minus A's, from the per-query differences b[i] - a[i]."""
    d = [y - x for x, y in zip(a, b)]
    mean = sum(d) / len(d)
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))
    return mean - Z * se, mean + Z * se

def unpaired_interval(a, b):
    """The same, treating A and B as separate samples: standard error = √(pA(1 - pA)/n + pB(1 - pB)/n)."""
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    se = math.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
    return pb - pa - Z * se, pb - pa + Z * se

a, b = correct("qwen2.5-coder:1.5b", "letters"), correct("qwen2.5-coder:1.5b", "fewshot")
print("letters → fewshot: only letters right, only fewshot right, p =", mcnemar(a, b))
print("paired:  ", [round(100 * x, 1) for x in paired_interval(a, b)], "points")
print("unpaired:", [round(100 * x, 1) for x in unpaired_interval(a, b)], "points")
