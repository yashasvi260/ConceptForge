ALPHAS = [i / 20 for i in range(21)]
A, B = range(250), range(250, 500)

def mrr(norm, alpha, qs):
    """Mean reciprocal rank of the gold paragraph over the questions qs."""
    return sum(1 / rank_of(fuse(qi, norm, alpha), GOLD[qi]) for qi in qs) / len(qs)

def tune(norm):
    """Choose alpha on half A (the first best wins); return (alpha, MRR on A, MRR on B)."""
    best = max(ALPHAS, key=lambda a: mrr(norm, a, A))
    return best, mrr(norm, best, A), mrr(norm, best, B)

def mcnemar(x, y, k):
    """x, y: gold ranks under two rankings. (only x has it in its top k, only y does, exact two-sided p)."""
    a = sum(p <= k < q for p, q in zip(x, y))
    c = sum(q <= k < p for p, q in zip(x, y))
    p = 2 * sum(math.comb(a + c, i) for i in range(min(a, c) + 1)) / 2 ** (a + c)
    return a, c, min(1.0, p)

print("min-max tuned:", tune("minmax"))
z_ranks = [rank_of(fuse(qi, "z"), GOLD[qi]) for qi in range(500)]
bm_ranks = [rank_of(BM25[qi], GOLD[qi]) for qi in range(500)]
print("z-score against BM25 at hit@1:", mcnemar(z_ranks, bm_ranks, 1))
