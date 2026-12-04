# Worked example for "reduce": recorded measurements only. How concentrated distances are in d dimensions (uniform
# random points vs our queries), what PCA and UMAP keep of each query's neighbourhood, and what HDBSCAN and k-means
# make of each space (BERTopic's defaults: HDBSCAN min_cluster_size 10, UMAP 15 neighbours, min_dist 0, cosine).
import json
D = DATA["m07"]
R, B = D["reduce"], D["before_clustering"]
curse = [["uniform random", int(d), round(u["contrast"], 3), round(u["core_ratio"], 3)] for d, u in R["uniform"].items()]
curse.append(["our 540 queries (MiniLM)", 384, round(D["concentration"]["minilm_384"], 3), round(R["spaces"]["raw_384"]["core_ratio"], 3)])

spaces = [("384-D (no reduction)", "—", R["spaces"]["raw_384"], B["raw_384"])]
spaces += [(f"PCA {r['dims']}", f"{r['variance'] * 100:.1f}%", r, r) for r in R["pca_sweep"]]
spaces += [(f"UMAP {k}", "—", R["spaces"][f"umap_{k}"], B[f"umap_{k}"]) for k in (2, 5, 10)]
keep = [[name, var, round(g["keep10"], 3), round(g["agree10"], 3), round(g["core_ratio"], 3)] for name, var, g, _ in spaces]
cluster = [[name, s["hdbscan10"]["clusters"], f"{s['hdbscan10']['noise'] * 100:.1f}%", round(s["hdbscan10"]["ari"], 3), round(s["kmeans18"]["ari"], 3)]
           for name, _, _, s in spaces]
print(json.dumps({"Distances bunch up as dimensions grow: 540 uniform random points in d dimensions, and our queries": curse,
                  "What each reduction keeps of a query's neighbourhood (10 nearest neighbours)": keep,
                  "What the clusterers make of each space (HDBSCAN min_cluster_size 10; k-means k = 18)": cluster}))
