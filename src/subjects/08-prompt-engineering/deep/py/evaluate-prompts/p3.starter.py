import random

def bootstrap(a, b, paired=True, reps=1000, seed=0):
    """95% percentile interval of B's accuracy minus A's, from reps new test sets of n queries drawn with replacement.
    Paired: one draw of queries for both prompts. Unpaired: a separate draw for each, as if they were tested apart."""
    rng, n, diffs = random.Random(seed), len(a), []
    for _ in range(reps):
        # TODO: draw n query numbers with replacement (rng.choices); for unpaired, draw B's queries separately
        i = j = range(n)
        diffs.append((sum(b[k] for k in j) - sum(a[k] for k in i)) / n)
    diffs.sort()
    # TODO: the 2.5th and 97.5th percentiles: diffs[int(0.025 × reps)] and diffs[ceil(0.975 × reps) - 1]
    return diffs[0], diffs[-1]

a, b = correct("qwen2.5-coder:1.5b", "letters"), correct("qwen2.5-coder:1.5b", "fewshot")
for paired in (True, False):
    print("paired:  " if paired else "unpaired:", [round(100 * x, 1) for x in bootstrap(a, b, paired)], "points")
