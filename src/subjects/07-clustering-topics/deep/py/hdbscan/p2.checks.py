import numpy as np
Z = np.array(DATA["umap5"])
R = DATA["hdbscan_ref"]

def mreach(Z, k=10):
    s = (Z ** 2).sum(1)
    D = np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None, :], 0))
    core = np.sort(D, axis=1)[:, k]
    M = np.maximum(D, np.maximum(core[:, None], core[None, :]))
    np.fill_diagonal(M, 0)
    return M

def check_toy(ns):
    M = np.array([[0, 1, 4, 3], [1, 0, 2, 5], [4, 2, 0, 6], [3, 5, 6, 0]])
    e = ns["prim_mst"](M)
    assert len(e) == 3, f"4 points need 3 edges, got {len(e)}"
    assert sorted(w for *_, w in e) == [1, 2, 3], f"the cheapest tree uses edges 1, 2 and 3 (total 6), got {e}"

def check_queries(ns):
    e = ns["prim_mst"](mreach(Z))
    assert len(e) == len(Z) - 1, f"540 points need 539 edges, got {len(e)}"
    assert len({j for _, j, _ in e} | {0}) == len(Z), "every point should join the tree exactly once"
    total = sum(w for *_, w in e)
    assert abs(total - R["tree_exact"]) < 1e-3, f"the hdbscan library's exact tree weighs {R['tree_exact']}, got {total:.4f}"
