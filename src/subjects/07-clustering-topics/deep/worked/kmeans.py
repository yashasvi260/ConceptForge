# Worked example for "k-means": recorded runs only. 100 starts of each kind with the exercises' numpy Lloyd (and
# scikit-learn's own), the k sweep (best of 10 runs per k), and the queries farthest from their centre at k = 18.
import json
import numpy as np
D = DATA["m07"]
y = np.array(D["y"])
ids = [l["id"] for l in D["labels"]]
N = D["kmeans_numpy"]
r = lambda s: f'{s["min"]:.3f}–{s["max"]:.3f}'
starts = [[name, "—" if N[key]["start"] is None else round(N[key]["start"]["mean"], 1), round(N[key]["inertia"]["mean"], 1),
           round(N[key]["iters"]["mean"], 1), round(N[key]["ari"]["mean"], 3), r(N[key]["ari"])]
          for name, key in (("18 random queries", "random"), ("k-means++", "k-means++"), ("greedy k-means++ (4 candidates)", "greedy k-means++"),
                            ("scikit-learn KMeans (greedy k-means++)", "scikit-learn"))]

sweep = {row["k"]: row for row in D["kmeans_sweep"]}
choose = [[k, round(sweep[k]["inertia"], 1), round(sweep[k - 2]["inertia"] - sweep[k]["inertia"], 1), round(sweep[k]["silhouette"], 3), round(sweep[k]["ari"], 3)]
          for k in range(10, 31, 2)]

K = D["kmeans18"]
lab, dist = np.array(K["assign"]), np.array(K["dist"])
main = [int(np.bincount(y[lab == c], minlength=len(ids)).argmax()) for c in range(18)]
far = [[round(float(dist[i]), 3), ids[y[i]], ids[main[lab[i]]], D["texts"][i]] for i in np.argsort(-dist, kind="stable")[:5]]
print(json.dumps({"Where k-means starts decides where it ends: 100 runs of k = 18 from each kind of start": starts,
                  "Choosing k: inertia always falls, silhouette and ARI peak (scikit-learn, best of 10 runs per k)": choose,
                  "Forced to belong: the five queries farthest from their k-means centre (k = 18)": far}))
