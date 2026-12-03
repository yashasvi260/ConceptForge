# Compare three embeddings of all 3,080 BANKING77 test queries (77 intents) before clustering anything: how many of
# each query's 10 nearest neighbours share its intent, and how well k-means with k = 77 then recovers the intents.
import csv, io, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL).read().decode())))
texts = [r["text"] for r in rows]
y = np.unique([r["category"] for r in rows], return_inverse=True)[1]

def knn_agreement(X, k=10):
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1)[:, :k]
    return (y[nn] == y[:, None]).mean()

def tfidf(texts):
    return TfidfVectorizer(sublinear_tf=True, stop_words="english").fit_transform(texts).toarray()

def model(name):
    st = SentenceTransformer(name, device="cpu")
    return lambda texts: st.encode(texts, normalize_embeddings=True, batch_size=64)

print(f"{len(texts)} queries, {y.max() + 1} intents")
for name, embed in [("TF-IDF", tfidf), ("all-MiniLM-L6-v2", model("sentence-transformers/all-MiniLM-L6-v2")),
                    ("bge-small-en-v1.5", model("BAAI/bge-small-en-v1.5"))]:
    X = embed(texts)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    labels = KMeans(77, n_init=10, random_state=0).fit_predict(X)
    print(f"{name:18s} {X.shape[1]:4d} dims  10-NN agreement {knn_agreement(X):.3f}  k-means ARI {adjusted_rand_score(y, labels):.3f}")
