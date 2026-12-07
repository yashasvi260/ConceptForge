def compare(a, b, y):
    """Two runs over the same queries: how many answers changed, and how many became right (gained) or wrong (lost)."""
    # TODO: count queries where the answers differ, where a was wrong and b right, and where a was right and b wrong
    return {"changed": 0, "gained": 0, "lost": 0}

def stability(runs, y):
    """Several runs of the same prompt in different label orders: each run's accuracy, and per query whether all runs
    agree, all are right, or at least one is right."""
    # TODO: zip(*runs) gives each query's answers across runs
    return {"accuracy": [], "agree": 0, "all_right": 0, "any_right": 0}

print(compare(["a", "b", "c"], ["a", "c", "a"], ["a", "c", "c"]))
