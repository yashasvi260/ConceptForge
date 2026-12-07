def compare(a, b, y):
    """Two runs over the same queries: how many answers changed, and how many became right (gained) or wrong (lost)."""
    changed = sum(p != q for p, q in zip(a, b))
    gained = sum(p != t and q == t for p, q, t in zip(a, b, y))
    lost = sum(p == t and q != t for p, q, t in zip(a, b, y))
    return {"changed": changed, "gained": gained, "lost": lost}

def stability(runs, y):
    """Several runs of the same prompt in different label orders: each run's accuracy, and per query whether all runs
    agree, all are right, or at least one is right."""
    per_query = list(zip(*runs))
    return {
        "accuracy": [sum(p == t for p, t in zip(r, y)) / len(y) for r in runs],
        "agree": sum(len(set(ps)) == 1 for ps in per_query),
        "all_right": sum(all(p == t for p in ps) for ps, t in zip(per_query, y)),
        "any_right": sum(any(p == t for p in ps) for ps, t in zip(per_query, y)),
    }

print(compare(["a", "b", "c"], ["a", "c", "a"], ["a", "c", "c"]))
