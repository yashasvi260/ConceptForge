# Worked example for "What makes a good clustering": recorded scores of several groupings of the 540 queries, and the
# contingency table of the default BERTopic run (labels were never shown to the pipeline).
import json
import numpy as np
D = DATA["m07"]
B = D["baselines"]
row = lambda name, s: [name, s["clusters"], round(s["purity"], 3), round(s["ari"], 3), round(s["ami"], 3)]
mean = lambda name, s: [name, 18, round(s["purity"]["mean"], 3), round(s["ari"]["mean"], 3), round(s["ami"]["mean"], 3)]
scores = [
    row("everything in one cluster", B["one_cluster"]),
    mean("random, 18 clusters (mean of 20)", B["random18"]),
    row("the 6 broad themes", B["themes_as_clusters"]),
    row("k-means, k = 18", B["kmeans_by_k"]["18"]),
    row("BERTopic defaults", D["topics"]["score"]),
    row("k-means, k = 180", B["kmeans_by_k"]["180"]),
    row("every query alone", B["singletons"]),
]
ids = [l["id"] for l in D["labels"]]
y, t = np.array(D["y"]), np.array(D["topics"]["assign"])
table = []
for c in (0, 17, 2, 16, -1):
    cnt = np.bincount(y[t == c], minlength=len(ids))
    table.append(["outliers" if c == -1 else f"topic {c}", int(cnt.sum()), ", ".join(f"{ids[i]} {cnt[i]}" for i in np.argsort(-cnt, kind="stable") if cnt[i])])
print(json.dumps({"Seven groupings of the 540 queries, scored against the 18 hidden intents": scores,
                  "Where two confusable pairs went (BERTopic defaults)": table}))
