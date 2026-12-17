def gold_rank(question, gold, k1, b):
    s = bm25_scores(question, k1, b)
    return 1 + sum(1 for i, x in enumerate(s) if x > s[gold] or (x == s[gold] and POS[i] < POS[gold]))

def mrr(questions, k1, b):
    return sum(1 / gold_rank(q["q"], q["gold"], k1, b) for q in questions) / len(questions)

def tune(k1s, bs):
    """Pick (k1, b) by MRR on half A (the first 250 questions) and report that MRR AND the MRR on half B."""
    A, B = DATA["queries"][:250], DATA["queries"][250:]
    k1, b = max(((k1, b) for k1 in k1s for b in bs), key=lambda kb: mrr(A, *kb))
    return (k1, b), mrr(A, k1, b), mrr(B, k1, b)

print(tune([0.5, 1.2, 2.0], [0.25, 0.75]))
