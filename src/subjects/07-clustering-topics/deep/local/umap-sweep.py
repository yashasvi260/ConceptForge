# UMAP settings on all 3,080 BANKING77 test queries (77 intents, MiniLM vectors), each scored by HDBSCAN
# (min_cluster_size 10) over three seeds, with trustworthiness: does the score that measures the map pick the setting
# that clusters best?
import csv, io, urllib.request
import numpy as np
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL).read().decode())))
y = np.unique([r["category"] for r in rows], return_inverse=True)[1]
X = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu").encode([r["text"] for r in rows], normalize_embeddings=True)

print(f"{len(y)} queries, {y.max() + 1} intents")
for nn, md in [(5, 0.0), (15, 0.0), (50, 0.0), (15, 0.5)]:
    aris, trust = [], []
    for seed in (0, 1, 2):
        Z = UMAP(n_neighbors=nn, n_components=5, min_dist=md, metric="cosine", random_state=seed, compatibility_layout=True).fit_transform(X)
        aris.append(adjusted_rand_score(y, HDBSCAN(min_cluster_size=10).fit_predict(Z)))
        trust.append(trustworthiness(X, Z, n_neighbors=10, metric="cosine"))
    print(f"n_neighbors {nn:2d}  min_dist {md}  trustworthiness {np.mean(trust):.4f}  ARI {np.mean(aris):.3f} (seeds: {', '.join(f'{a:.3f}' for a in aris)})")
