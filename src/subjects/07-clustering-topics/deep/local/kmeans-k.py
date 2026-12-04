# k-means on all 3,080 BANKING77 test queries (77 intents, MiniLM vectors): how inertia, the silhouette and ARI move
# with k, and how much the start matters (10 single runs each of random and greedy k-means++ starts at k = 77).
import csv, io, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL).read().decode())))
texts = [r["text"] for r in rows]
y = np.unique([r["category"] for r in rows], return_inverse=True)[1]
X = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu").encode(texts, normalize_embeddings=True)

print(f"{len(texts)} queries, {y.max() + 1} intents")
for k in (40, 60, 77, 100, 120):
    m = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"k={k:3d}  inertia {m.inertia_:7.1f}  silhouette {silhouette_score(X, m.labels_, metric='cosine'):.3f}  ARI {adjusted_rand_score(y, m.labels_):.3f}")

for init in ("random", "k-means++"):
    scores = [adjusted_rand_score(y, KMeans(77, init=init, n_init=1, random_state=s).fit_predict(X)) for s in range(10)]
    print(f"{init:9s} start, 10 single runs at k = 77: ARI mean {np.mean(scores):.3f}, range {min(scores):.3f}–{max(scores):.3f}")
