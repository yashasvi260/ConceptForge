def ranks(s):
    """Each paragraph's rank under scores s: 1 = best, ties broken by the shuffle."""
    return np.ones(len(s), dtype=int)  # TODO

def rrf(qi, k=60):
    """Reciprocal rank fusion: 1 / (k + BM25 rank) + 1 / (k + dense rank)."""
    return np.zeros(len(DOCS))  # TODO

print("Acre question, RRF:", rank_of(rrf(16), GOLD[16]), "| ranks of the gold:", ranks(BM25[16])[GOLD[16]], ranks(DENSE[16])[GOLD[16]])
