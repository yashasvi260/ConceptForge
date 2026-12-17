def gold_rank(question, gold, k1, b):
    s = bm25_scores(question, k1, b)
    return 1 + sum(1 for i, x in enumerate(s) if x > s[gold] or (x == s[gold] and POS[i] < POS[gold]))

def mrr(questions, k1, b):
    return sum(1 / gold_rank(q["q"], q["gold"], k1, b) for q in questions) / len(questions)

def tune(k1s, bs):
    """Pick (k1, b) by MRR on half A (the first 250 questions) and report that MRR AND the MRR on half B."""
    A, B = DATA["queries"][:250], DATA["queries"][250:]
    return (1.2, 0.75), 0.0, 0.0  # TODO: choose on A only, then measure the choice on B

print(tune([0.5, 1.2, 2.0], [0.25, 0.75]))
