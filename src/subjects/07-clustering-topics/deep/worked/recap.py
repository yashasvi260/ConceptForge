# Worked example for "recap": the recorded pipeline swaps over five seeds (each beside the defaults), the recorded
# reduce_outliers strategies, and the held-back queries assigned two ways (BERTopic's recorded transform, and the
# nearest topic embedding computed here from the stored vectors).
import base64, json
import numpy as np
D = DATA["m07"]
S = D["pipeline_swaps"]
base = [r["ari"] for r in S["default"]["rows"]]

def verdict(a, b):
    return "better" if min(a) > max(b) else "worse" if max(a) < min(b) else "overlap"
rows = []
for k, label in (("default", "BERTopic's defaults: MiniLM → UMAP → HDBSCAN"), ("bge_small", "embedder: bge-small-en-v1.5"), ("mpnet", "embedder: all-mpnet-base-v2"),
                 ("pca5", "reduction: PCA to 5 dimensions"), ("no_reduction", "reduction: none"), ("kmeans18", "clustering: k-means, k = 18")):
    s = S[k]["summary"]; a = [r["ari"] for r in S[k]["rows"]]
    rows.append([label, s["ari"]["mean"], f'{s["ari"]["min"]}–{s["ari"]["max"]}', s["clusters"]["mean"], f'{s["noise"]["mean"] * 100:.1f}%',
                 f'{s["fresh_match"]["mean"] * 100:.1f}%', "—" if k == "default" else verdict(a, base)])

out = []
for k, label in (("default", "default (EOM, min_cluster_size 10)"), ("leaf5", "leaf, min_cluster_size 5")):
    o = D["outliers"][k]
    out.append([label, f'{o["before"]["noise"] * 100:.1f}%', o["before"]["ari"]] + [o["after"][s]["ari"] for s in ("c-tf-idf", "embeddings", "distributions")])

v = D["vectors"]; q = np.frombuffer(base64.b64decode(v["int8_b64"]), dtype=np.int8).reshape(-1, v["dim"]).astype(float) * v["scale"]
n = len(D["texts"]); V, Vn = q[:n], q[n:]
assign = np.array(D["topics"]["assign"]); y = np.array(D["y"]); F = D["fresh"]
classes = sorted(set(assign.tolist()) - {-1})
T = np.array([V[assign == c].mean(axis=0) for c in classes])
near = [classes[j] for j in ((Vn / np.linalg.norm(Vn, axis=1, keepdims=True)) @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T).argmax(axis=1)]
major = {c: int(np.bincount(y[assign == c]).argmax()) for c in classes}
match = lambda ts: f'{np.mean([major.get(t) == yy for t, yy in zip(ts, F["y"])]) * 100:.1f}%'
agree = f'{np.mean([a == b for a, b in zip(near, F["assigned"])]) * 100:.1f}%'
fresh = [["transform(): UMAP, then approximate_predict", match(F["assigned"]), f'{np.mean(np.array(F["assigned"]) == -1) * 100:.1f}%', "—"],
         ["nearest topic embedding, no UMAP or HDBSCAN", match(near), "0.0%", agree]]
print(json.dumps({"Swap one block at a time, five seeds each (ARI against the hidden intents)": rows,
                  "Reassigning outliers with reduce_outliers (ARI after each strategy)": out,
                  "The 180 held-back queries: share placed in a topic of their own intent": fresh}))
