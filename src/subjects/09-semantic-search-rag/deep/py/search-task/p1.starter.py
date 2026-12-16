def recall_at_k(ranking, relevant, k):
    """Share of ALL relevant documents that appear in the top k."""
    return 0.0  # TODO

def precision_at_k(ranking, relevant, k):
    """Share of the top k that is relevant."""
    return 0.0  # TODO

def reciprocal_rank(ranking, relevant):
    """1 / rank of the first relevant document; 0 if none was retrieved."""
    return 0.0  # TODO: ranks start at 1

def average_precision(ranking, relevant):
    """Precision at each rank that holds a relevant document, summed, divided by ALL relevant documents."""
    return 0.0  # TODO

ranking = ["d3", "d7", "d1", "d9", "d4"]
print(recall_at_k(ranking, {"d7", "d4", "d8"}, 3), precision_at_k(ranking, {"d7", "d4", "d8"}, 3))
print(reciprocal_rank(ranking, {"d7", "d4", "d8"}), average_precision(ranking, {"d7", "d4", "d8"}))
