import random

def bootstrap(a, b, paired=True, reps=1000, seed=0):
    """95% percentile interval of B's accuracy minus A's, from reps new test sets of n queries drawn with replacement.
    Paired: one draw of queries for both prompts. Unpaired: a separate draw for each, as if they were tested apart."""
    rng, n, diffs = random.Random(seed), len(a), []
    for _ in range(reps):
        i = rng.choices(range(n), k=n)
        j = i if paired else rng.choices(range(n), k=n)
        diffs.append((sum(b[k] for k in j) - sum(a[k] for k in i)) / n)
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[math.ceil(0.975 * reps) - 1]

a, b = correct("qwen2.5-coder:1.5b", "letters"), correct("qwen2.5-coder:1.5b", "fewshot")
for paired in (True, False):
    print("paired:  " if paired else "unpaired:", [round(100 * x, 1) for x in bootstrap(a, b, paired)], "points")
