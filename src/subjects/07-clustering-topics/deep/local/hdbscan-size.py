# min_cluster_size on all 3,080 BANKING77 test queries (77 intents of exactly 40 queries each): one UMAP space with
# BERTopic's settings, then HDBSCAN at several sizes. Where does it stop finding the intents?
import csv, io, urllib.request
import numpy as np
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL).read().decode())))
y = np.unique([r["category"] for r in rows], return_inverse=True)[1]
X = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu").encode([r["text"] for r in rows], normalize_embeddings=True)
Z = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42, compatibility_layout=True).fit_transform(X)

print(f"{len(y)} queries, {y.max() + 1} intents, {np.bincount(y).min()}–{np.bincount(y).max()} queries per intent")
for mcs in (5, 10, 20, 30, 40, 60):
    for method in ("eom", "leaf"):
        labels = HDBSCAN(min_cluster_size=mcs, cluster_selection_method=method).fit_predict(Z)
        print(f"min_cluster_size {mcs:2d} {method:4s}  clusters {labels.max() + 1:3d}  noise {np.mean(labels == -1):5.1%}  ARI {adjusted_rand_score(y, labels):.3f}")
