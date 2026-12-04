import numpy as np

def cut(edges, n, eps, min_size=10):
    """Keep tree edges of weight <= eps; connected groups of at least min_size points become clusters
    numbered 0, 1, ...; points in smaller groups are noise (-1)."""
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, j, w in edges:
        if w <= eps:
            parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(n)])
    _, group, size = np.unique(roots, return_inverse=True, return_counts=True)
    keep = size[group] >= min_size
    labels = np.full(n, -1)
    labels[keep] = np.unique(group[keep], return_inverse=True)[1]
    return labels

edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 5.0), (3, 4, 1.0), (4, 5, 1.0), (5, 6, 9.0)]
print(cut(edges, 7, eps=2, min_size=2), cut(edges, 7, eps=6, min_size=2))
