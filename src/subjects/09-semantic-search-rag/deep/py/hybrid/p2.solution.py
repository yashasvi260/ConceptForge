def ranks(s):
    """Each paragraph's rank under scores s: 1 = best, ties broken by the shuffle."""
    r = np.empty(len(s), dtype=int)
    r[np.lexsort((POS, -s))] = np.arange(1, len(s) + 1)
    return r

def rrf(qi, k=60):
    """Reciprocal rank fusion: 1 / (k + BM25 rank) + 1 / (k + dense rank)."""
    return 1 / (k + ranks(BM25[qi])) + 1 / (k + ranks(DENSE[qi]))

print("Acre question, RRF:", rank_of(rrf(16), GOLD[16]), "| ranks of the gold:", ranks(BM25[16])[GOLD[16]], ranks(DENSE[16])[GOLD[16]])
