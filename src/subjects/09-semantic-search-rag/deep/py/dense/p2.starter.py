import math
BM25 = [r["goldRank"] for r in DATA["bm25"]["rows"]]
GOLD = [q["gold"] for q in DATA["queries"]]

def gold_ranks():
    """For each of the 500 questions, the dense rank of its gold paragraph (1 = first)."""
    return []  # TODO: 1 + how many paragraphs score higher than the gold one

def paired(a, b):
    """Question by question: (a better, b better, a alone right at rank 1, b alone right at rank 1, exact McNemar p)."""
    a_alone = b_alone = 0  # TODO
    m = a_alone + b_alone
    p = min(1.0, 2 * sum(math.comb(m, j) for j in range(min(a_alone, b_alone) + 1)) / 2 ** m)
    return sum(x < y for x, y in zip(a, b)), sum(y < x for x, y in zip(a, b)), a_alone, b_alone, p

DENSE = gold_ranks()
print("MRR dense", round(sum(1 / r for r in DENSE) / len(DENSE), 3) if DENSE else None, "| BM25", round(sum(1 / r for r in BM25) / 500, 3))
print(paired(DENSE, BM25) if DENSE else None)
