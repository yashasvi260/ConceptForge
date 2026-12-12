import collections

def pick_and_check(model, dev, other):
    """The prompt with the most right answers on the queries in dev (a tie goes to the first in PROMPTS), with its
    accuracy on dev and on other."""
    rows = [correct(model, p) for p in PROMPTS]
    # TODO: choose on dev, then measure the chosen prompt on both halves
    return PROMPTS[0], 0.0, 0.0

def holm(ps, alpha=0.05):
    """How many of the m p-values Holm's method rejects: the smallest against alpha / m, the next against
    alpha / (m - 1), and so on, stopping at the first that fails."""
    # TODO
    return sum(p < alpha for p in ps)

def queries_needed(delta, d, z_beta=0.841621):
    """Queries for an 80% chance that McNemar's test (5%, two-sided) finds a true difference delta between prompts that
    disagree on a share d of queries: (Z√d + z_beta√(d - delta²))² / delta², rounded up."""
    # TODO
    return 0

G, Q = "gemma4:12b", "qwen2.5-coder:1.5b"
rng = random.Random(1)
for m in (G, Q):
    picks = [pick_and_check(m, (q := rng.sample(range(400), 400))[:200], q[200:]) for _ in range(100)]
    print(m, "picked", collections.Counter(p for p, _, _ in picks).most_common(2),
          f"where picked {sum(d for _, d, _ in picks) / len(picks):.1%}, other half {sum(o for _, _, o in picks) / len(picks):.1%}")
    ps = [mcnemar(correct(m, x), correct(m, y))[2] for i, x in enumerate(PROMPTS) for y in PROMPTS[i + 1:]]
    print("  55 pairs:", sum(p < 0.05 for p in ps), "at p < 0.05,", holm(ps), "after Holm")
print("queries for 4 points when prompts disagree on 27%:", queries_needed(0.04, 0.27))
