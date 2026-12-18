import math
BM25 = [r["goldRank"] for r in DATA["bm25"]["rows"]]
GOLD = [q["gold"] for q in DATA["queries"]]

def gold_ranks():
    """For each of the 500 questions, the dense rank of its gold paragraph (1 = first)."""
    S = QUESTIONS @ DOCS.T  # 500 × 343 cosines in one product
    return [1 + int((S[i] > S[i, g]).sum()) for i, g in enumerate(GOLD)]

def paired(a, b):
    """Question by question: (a better, b better, a alone right at rank 1, b alone right at rank 1, exact McNemar p)."""
    a_alone = sum(x == 1 and y != 1 for x, y in zip(a, b))
    b_alone = sum(y == 1 and x != 1 for x, y in zip(a, b))
    m = a_alone + b_alone
    p = min(1.0, 2 * sum(math.comb(m, j) for j in range(min(a_alone, b_alone) + 1)) / 2 ** m)
    return sum(x < y for x, y in zip(a, b)), sum(y < x for x, y in zip(a, b)), a_alone, b_alone, p

DENSE = gold_ranks()
print("MRR dense", round(sum(1 / r for r in DENSE) / len(DENSE), 3) if DENSE else None, "| BM25", round(sum(1 / r for r in BM25) / 500, 3))
print(paired(DENSE, BM25) if DENSE else None)
