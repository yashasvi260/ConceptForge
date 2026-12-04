# Reduce before clustering, on all 3,080 BANKING77 test queries (77 intents, MiniLM vectors): HDBSCAN with BERTopic's
# min_cluster_size 10 on the raw 384-D vectors, on PCA projections, and on UMAP with BERTopic's defaults.
import csv, io, urllib.request
import numpy as np
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL).read().decode())))
y = np.unique([r["category"] for r in rows], return_inverse=True)[1]
X = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu").encode([r["text"] for r in rows], normalize_embeddings=True)

def core_ratio(Z, k=10):
    """HDBSCAN's core distance (10th other point) over the median pairwise distance, on 1,000 points."""
    Z = Z[:1000]; s = (Z ** 2).sum(1); D = np.sqrt(np.maximum(s[:, None] - 2 * Z @ Z.T + s[None], 0))
    return np.sort(D, axis=1)[:, k].mean() / np.median(D[np.triu_indices(len(Z), 1)])

pca = PCA(random_state=0).fit(X)
print(f"{len(y)} queries, {y.max() + 1} intents; PCA needs {np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.8) + 1} components for 80% of the variance")
spaces = {"384-D": X, **{f"PCA {k}": pca.transform(X)[:, :k] for k in (5, 10, 50)},
          **{f"UMAP {k}": UMAP(n_neighbors=15, n_components=k, min_dist=0.0, metric="cosine", random_state=42).fit_transform(X) for k in (2, 5)}}
for name, Z in spaces.items():
    labels = HDBSCAN(min_cluster_size=10).fit_predict(Z)
    print(f"{name:7s} core/median {core_ratio(Z):.3f}  clusters {labels.max() + 1:3d}  noise {np.mean(labels == -1):5.1%}  ARI {adjusted_rand_score(y, labels):.3f}")
