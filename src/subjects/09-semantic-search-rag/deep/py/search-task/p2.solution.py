import math

def dcg(gains):
    """Discounted cumulative gain: the gain at rank r is divided by log2(r + 1)."""
    return sum(g / math.log2(r + 1) for r, g in enumerate(gains, start=1))

def ndcg_at_k(ranking, grades, k):
    """grades maps every JUDGED document to its grade (missing = 0). The ideal ranking sorts all judged grades,
    including documents the system never retrieved."""
    got = dcg([grades.get(d, 0) for d in ranking[:k]])
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return got / ideal if ideal > 0 else 0.0

print(ndcg_at_k(["d3", "d7", "d1"], {"d7": 2, "d3": 1, "d8": 1}, 3))
