# Cluster all 3,080 BANKING77 test queries (77 intents) with k-means on MiniLM vectors, then score the clusters
# against the intents the algorithm never saw. Watch purity climb with k while ARI and AMI peak and fall.
import csv, io, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL).read().decode())))
texts, intents = [r["text"] for r in rows], [r["category"] for r in rows]
y = np.unique(intents, return_inverse=True)[1]
X = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu").encode(texts, normalize_embeddings=True)

def purity(labels):
    return sum(np.bincount(y[labels == c]).max() for c in np.unique(labels)) / len(y)

print(len(texts), "queries,", y.max() + 1, "intents")
for k in (20, 77, 300):
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    print(f"k={k:3d}  purity {purity(labels):.3f}  ARI {adjusted_rand_score(y, labels):.3f}  AMI {adjusted_mutual_info_score(y, labels):.3f}  silhouette {silhouette_score(X, labels, metric='cosine'):.3f}")
