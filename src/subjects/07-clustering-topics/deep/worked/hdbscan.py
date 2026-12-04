# Worked example for "hdbscan": the recorded min_cluster_size sweep (EOM and leaf on the default UMAP space, and EOM
# over five UMAP seeds); single cuts through the mutual-reachability tree, computed here as in the exercises, against
# HDBSCAN's own result; and the least typical queries in 384-D by GLOSH score, before and after UMAP.
import json
import numpy as np
D = DATA["m07"]
y = np.array(D["y"]); ids = [l["id"] for l in D["labels"]]
Z = np.array(D["umap5"]); n = len(Z); H = D["hdbscan_ref"]

sweep = [[r["min_cluster_size"], r["eom"]["clusters"], f'{r["eom"]["noise"] * 100:.1f}%', round(r["eom"]["ari"], 3), round(r["seeds_eom"]["ari"]["mean"], 3),
          r["leaf"]["clusters"], f'{r["leaf"]["noise"] * 100:.1f}%', round(r["leaf"]["ari"], 3)] for r in D["hdbscan_sweep"]]

def ari(a, b):
    _, a = np.unique(a, return_inverse=True); _, b = np.unique(b, return_inverse=True)
    T = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(T, (a, b), 1)
    c2 = lambda x: (x * (x - 1) / 2).sum()
    idx, ra, rb = c2(T), c2(T.sum(1)), c2(T.sum(0)); exp = ra * rb / c2(np.array([n]))
    return (idx - exp) / ((ra + rb) / 2 - exp)
s = (Z ** 2).sum(1); Dm = np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None, :], 0))
core = np.sort(Dm, axis=1)[:, 10]; M = np.maximum(Dm, np.maximum(core[:, None], core[None, :]))
inside = np.zeros(n, bool); inside[0] = True; best = M[0].copy(); via = np.zeros(n, int); edges = []
for _ in range(n - 1):
    j = int(np.where(inside, np.inf, best).argmin()); edges.append((int(via[j]), j, best[j])); inside[j] = True
    c = (M[j] < best) & ~inside; best[c] = M[j][c]; via[c] = j
def cut(eps):
    parent = list(range(n))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, j, w in edges:
        if w <= eps: parent[find(i)] = find(j)
    _, g, size = np.unique([find(i) for i in range(n)], return_inverse=True, return_counts=True)
    lab = np.full(n, -1); keep = size[g] >= 10; lab[keep] = np.unique(g[keep], return_inverse=True)[1]
    return lab
row = lambda name, lab: [name, int(lab.max() + 1), f"{(lab == -1).mean() * 100:.1f}%", round(float(ari(y, lab)), 3)]
cuts = [row(f"one cut at {eps}", cut(eps)) for eps in (0.3, 0.4, 0.5, 0.55, 0.6, 0.8, 1.0)]
cuts.append(row("HDBSCAN (EOM, min_cluster_size 10)", np.array(H["labels"])))

R = D["hdbscan_raw"]
lab, g = np.array(H["labels"]), np.array(H["glosh"])
raw, graw = np.array(R["labels"]), np.array(R["glosh"])
def where(labels, i):
    if labels[i] < 0:
        return "noise"
    return f"cluster ({ids[int(np.bincount(y[labels == labels[i]]).argmax())]})"
odd = [[D["texts"][i], ids[y[i]], round(float(graw[i]), 3), where(raw, i), round(float(g[i]), 3), where(lab, i)] for i in np.argsort(-graw, kind="stable")[:6]]
print(json.dumps({"min_cluster_size: EOM on the default UMAP space (seed 42), EOM over five UMAP seeds, and leaf": sweep,
                  "One cut through the tree vs HDBSCAN choosing each cluster at its own height": cuts,
                  "Outliers before and after UMAP: the six least typical queries in 384-D (HDBSCAN, min_cluster_size 10)": odd}))
