# Worked example for "Choosing an embedding for clustering": the recorded comparison of four embeddings, then
# pair similarities and nearest-neighbour mistakes computed here from the stored MiniLM vectors and a TF-IDF built
# from the texts (no stop-word list, as in the exercise).
import base64, json, re
import numpy as np
D = DATA["m07"]
E = D["embedders"]
y = np.array(D["y"])
ids = [l["id"] for l in D["labels"]]
names = {"tfidf": "TF-IDF (word counts)", "minilm": "all-MiniLM-L6-v2", "mpnet": "all-mpnet-base-v2", "bge_small": "bge-small-en-v1.5"}
models = [[names[k], E[k]["dim"], round(E[k]["knn10"], 3), round(E[k]["kmeans18"]["ari"]["mean"], 3),
           f'{E[k]["kmeans18"]["ari"]["min"]:.3f}–{E[k]["kmeans18"]["ari"]["max"]:.3f}', round(E[k]["kmeans18"]["ami"]["mean"], 3)]
          for k in ("tfidf", "minilm", "mpnet", "bge_small")]

V = np.frombuffer(base64.b64decode(D["vectors"]["int8_b64"]), dtype=np.int8).reshape(-1, 384)[: len(y)] * D["vectors"]["scale"]
V = V / np.linalg.norm(V, axis=1, keepdims=True)
docs = [re.findall(r"\b\w\w+\b", t.lower()) for t in D["texts"]]
vocab = sorted({w for d in docs for w in d}); col = {w: j for j, w in enumerate(vocab)}
C = np.zeros((len(docs), len(vocab)))
for i, d in enumerate(docs):
    for w in d: C[i, col[w]] += 1
T = np.where(C > 0, 1 + np.log(np.maximum(C, 1)), 0) * (np.log((1 + len(docs)) / (1 + (C > 0).sum(0))) + 1)
T = T / np.linalg.norm(T, axis=1, keepdims=True)

iu = np.triu_indices(len(y), 1)
same = (y[:, None] == y[None, :])[iu]
shared = ((C > 0).astype(float) @ (C > 0).T)[iu]
st, sm = (T @ T.T)[iu], (V @ V.T)[iu]
pairs = [[name, int(m.sum()), f"{(shared[m] == 0).mean():.1%}", round(float(st[m].mean()), 3), round(float(sm[m].mean()), 3)]
         for name, m in (("same intent", same), ("different intents", ~same))]

S = V @ V.T; np.fill_diagonal(S, -np.inf)
nn = np.argsort(-S, axis=1, kind="stable")[:, :10]
per = (y[nn] == y[:, None]).mean(1)
by = np.array([per[y == c].mean() for c in range(len(ids))])
worst = []
for c in np.argsort(by, kind="stable")[:5]:
    found = y[nn[y == c]].ravel(); wrong = found[found != c]; cnt = np.bincount(wrong, minlength=len(ids))
    worst.append([ids[c], round(float(by[c]), 3), int(len(wrong)), f"{ids[cnt.argmax()]} ({cnt.max()})"])
print(json.dumps({"Four ways to embed the 540 queries, scored before and after k-means (k = 18, 5 seeds)": models,
                  "All 145,530 pairs of queries: same intent vs different intents": pairs,
                  "The five intents whose MiniLM neighbours go wrong most": worst}))
