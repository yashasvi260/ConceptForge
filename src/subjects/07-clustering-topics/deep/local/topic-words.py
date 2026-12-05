# Topic words on all 3,080 BANKING77 test queries (77 intents of 40): one BERTopic clustering, four ways of
# describing its topics. update_topics re-describes the same topics without clustering again.
import csv, io, re, urllib.request
import numpy as np
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(URL).read().decode())))
docs, intents = [r["text"] for r in rows], [r["category"] for r in rows]
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
model = BERTopic(embedding_model=st, umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42, compatibility_layout=True),
                 hdbscan_model=HDBSCAN(min_cluster_size=20, prediction_data=True))
topics, _ = model.fit_transform(docs, st.encode(docs, normalize_embeddings=True))
toks = [set(re.findall(r"\b\w\w+\b", d.lower())) for d in docs]

def npmi(a, b):
    pa, pb = np.mean([a in t for t in toks]), np.mean([b in t for t in toks]); pab = np.mean([a in t and b in t for t in toks])
    return -1.0 if pab == 0 else 1.0 if pab == 1 else np.log(pab / (pa * pb)) / -np.log(pab)

print(f"{len(set(topics)) - 1} topics, {np.mean(np.array(topics) == -1):.1%} noise")
for name, kw in {"stop words kept": {"vectorizer_model": CountVectorizer()},
                 "stop words removed": {"vectorizer_model": CountVectorizer(stop_words="english")},
                 "KeyBERTInspired": {"vectorizer_model": CountVectorizer(stop_words="english"), "representation_model": KeyBERTInspired()},
                 "MMR 0.3": {"vectorizer_model": CountVectorizer(stop_words="english"), "representation_model": MaximalMarginalRelevance(diversity=0.3)}}.items():
    model.update_topics(docs, **kw)
    top = {t: [w for w, _ in model.get_topic(t)[:5]] for t in set(topics) - {-1}}
    coh = np.mean([np.mean([npmi(w[i], w[j]) for i in range(5) for j in range(i + 1, 5)]) for w in top.values()])
    allw = [w for ws in top.values() for w in ws]
    named = sum(any(p in w for p in max(set(i), key=i.count).split("_")) for t, w in top.items()
                for i in [[intents[d] for d in range(len(docs)) if topics[d] == t]])
    print(f"\n{name}: NPMI {coh:.3f}  diversity {len(set(allw)) / len(allw):.3f}  intent word in top 5: {named} of {len(top)}")
    for t in range(3):
        print(f"  topic {t}: {', '.join(top[t])}")
