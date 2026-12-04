import numpy as np
Z = np.array(DATA["umap5"])
y = np.array(DATA["y"])

def tree(Z, k=10):
    s = (Z ** 2).sum(1)
    D = np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None, :], 0))
    core = np.sort(D, axis=1)[:, k]
    M = np.maximum(D, np.maximum(core[:, None], core[None, :]))
    n = len(M); inside = np.zeros(n, bool); inside[0] = True; best = M[0].copy(); via = np.zeros(n, int); out = []
    for _ in range(n - 1):
        j = int(np.where(inside, np.inf, best).argmin()); out.append((int(via[j]), j, float(best[j]))); inside[j] = True
        c = (M[j] < best) & ~inside; best[c] = M[j][c]; via[c] = j
    return out

def check_toy(ns):
    edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 5.0), (3, 4, 1.0), (4, 5, 1.0), (5, 6, 9.0)]
    a = list(ns["cut"](edges, 7, eps=2, min_size=2))
    assert a == [0, 0, 0, 1, 1, 1, -1], f"cutting at 2 leaves {{0,1,2}}, {{3,4,5}} and a lone 6 (noise); got {a}"
    b = list(ns["cut"](edges, 7, eps=6, min_size=2))
    assert b == [0, 0, 0, 0, 0, 0, -1], f"cutting at 6 joins the two groups; got {b}"

def check_queries(ns):
    labels = np.asarray(ns["cut"](tree(Z), len(Z), eps=0.55))
    assert labels.max() + 1 == 17 and abs((labels == -1).mean() - 0.0407) < 1e-3, f"cutting at 0.55 gives 17 clusters and 4.1% noise, got {labels.max() + 1} and {(labels == -1).mean():.1%}"
