# The whole pipeline on all 3,080 BANKING77 test queries (77 intents of 40), with BERTopic's default embedder and with
# bge-small, five UMAP seeds each; then reduce_outliers on each run. min_cluster_size 20, as lesson 6's listing chose.
import csv, io, urllib.request
import numpy as np
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL).read().decode())))
docs = [r["text"] for r in rows]
y = np.unique([r["category"] for r in rows], return_inverse=True)[1]

for name in ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"):
    st = SentenceTransformer(name, device="cpu")
    E = st.encode(docs, normalize_embeddings=True, batch_size=64)
    before, after, topics_n, noise = [], [], [], []
    for seed in range(5):
        model = BERTopic(embedding_model=st, vectorizer_model=CountVectorizer(stop_words="english"),
                         umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed, compatibility_layout=True),
                         hdbscan_model=HDBSCAN(min_cluster_size=20, prediction_data=True))
        topics, _ = model.fit_transform(docs, E)
        t = np.array(topics)
        before.append(adjusted_rand_score(y, t)); topics_n.append(t.max() + 1); noise.append(np.mean(t == -1))
        after.append(adjusted_rand_score(y, model.reduce_outliers(docs, topics, strategy="embeddings", embeddings=E)))
    print(f"{name.split('/')[1]:20s} ARI {np.mean(before):.3f} ({min(before):.3f}–{max(before):.3f})  topics {np.mean(topics_n):.1f}  "
          f"noise {np.mean(noise):.1%}  after reduce_outliers {np.mean(after):.3f} ({min(after):.3f}–{max(after):.3f})")
