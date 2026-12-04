# Worked example for "umap": one query's row of UMAP's graph (computed here, as in the exercises, n_neighbors = 15,
# cosine), the recorded settings sweep with five seeds each, and the output curve that min_dist sets (umap-learn's a, b).
import base64, json
import numpy as np
D = DATA["m07"]
y = np.array(D["y"]); ids = [l["id"] for l in D["labels"]]
V = np.frombuffer(base64.b64decode(D["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * D["vectors"]["scale"]
G = D["umap_graph"]
Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
dist = 1 - Vn @ Vn.T
idx = np.argsort(dist, axis=1, kind="stable")[:, :15]
rho, sigma = np.array(G["rho"]), np.array(G["sigma"])  # umap-learn's, equal to the exercise's binary search
def w(i, j):
    return float(np.exp(-max(0.0, dist[i, j] - rho[i]) / sigma[i])) if j in idx[i, 1:] else 0.0
q = 13
row = [[r, ids[y[j]], round(float(dist[q, j]), 3), round(w(q, j), 3), round(w(j, q), 3), round(w(q, j) + w(j, q) - w(q, j) * w(j, q), 3), D["texts"][j]]
       for r, j in enumerate(idx[q, 1:], start=1)]

grid = {(g["n_neighbors"], g["min_dist"], g["n_components"]): g for g in D["umap_grid"]}
seeds = [[s["n_neighbors"], s["min_dist"], s["n_components"], round(s["trust10"]["mean"], 4), f'{int(s["clusters"]["min"])}–{int(s["clusters"]["max"])}',
          f'{s["noise"]["mean"] * 100:.1f}%', round(grid[(s["n_neighbors"], s["min_dist"], s["n_components"])]["ari"], 3),
          round(s["ari"]["mean"], 3), f'{s["ari"]["min"]:.3f}–{s["ari"]["max"]:.3f}'] for s in D["umap_seed_spread"]]

curve = [[float(md), a, b] + [round(1 / (1 + a * x ** (2 * b)), 3) for x in (0.1, 0.5, 1.0, 2.0)] for md, (a, b) in D["umap_ab"].items()]
print(json.dumps({f'Inside the graph: "{D["texts"][q]}" ({ids[y[q]]}) and its 14 nearest neighbours': row,
                  "UMAP settings scored by HDBSCAN: seed 42 alone, and five other seeds (0–4)": seeds,
                  "What min_dist sets: similarity 1 / (1 + a·d^2b) between two points d apart in the layout": curve}))
