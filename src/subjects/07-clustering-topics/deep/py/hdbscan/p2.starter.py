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
        # TODO: pick the point outside the tree with the cheapest link, record the edge, add the point,
        #       then update `best` and `via` for points that the new point links to more cheaply
        break
    return edges

M = np.array([[0, 1, 4, 3], [1, 0, 2, 5], [4, 2, 0, 6], [3, 5, 6, 0]])
print(prim_mst(M))
