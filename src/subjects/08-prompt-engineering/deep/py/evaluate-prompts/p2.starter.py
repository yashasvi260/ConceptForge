import math

def mcnemar(a, b):
    """McNemar's exact test on two lists of 1 (right) and 0 (wrong) for the same queries:
    (queries only A got right, queries only B got right, two-sided p-value)."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    # TODO: if the prompts were equally good, each of the n = only_a + only_b queries that differ would go either way with
    # chance 1/2. p = the chance of a split at least this uneven, on either side (at most 1)
    return only_a, only_b, 1.0

def paired_interval(a, b):
    """95% interval of B's accuracy minus A's, from the per-query differences b[i] - a[i]."""
    # TODO: mean difference ± Z × standard error; standard error = standard deviation (n - 1) / √n
    return 0.0, 0.0

def unpaired_interval(a, b):
    """The same, treating A and B as separate samples: standard error = √(pA(1 - pA)/n + pB(1 - pB)/n)."""
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    se = math.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
    return pb - pa - Z * se, pb - pa + Z * se

a, b = correct("qwen2.5-coder:1.5b", "letters"), correct("qwen2.5-coder:1.5b", "fewshot")
print("letters → fewshot: only letters right, only fewshot right, p =", mcnemar(a, b))
print("paired:  ", [round(100 * x, 1) for x in paired_interval(a, b)], "points")
print("unpaired:", [round(100 * x, 1) for x in unpaired_interval(a, b)], "points")
