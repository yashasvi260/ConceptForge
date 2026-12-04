import numpy as np

def prim_mst(M):
    """Minimum spanning tree of a full distance matrix, grown from point 0.
    Returns n − 1 edges (i, j, weight) in the order they were added."""
    n = len(M)
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    best = M[0].astype(float).copy()  # cheapest known link from the tree to each point
    via = np.zeros(n, dtype=int)  # ... and which tree point it comes from
    edges = []
    for _ in range(n - 1):
        j = int(np.where(in_tree, np.inf, best).argmin())
        edges.append((int(via[j]), j, float(best[j])))
        in_tree[j] = True
        closer = (M[j] < best) & ~in_tree
        best[closer] = M[j][closer]
        via[closer] = j
    return edges

M = np.array([[0, 1, 4, 3], [1, 0, 2, 5], [4, 2, 0, 6], [3, 5, 6, 0]])
print(prim_mst(M))
